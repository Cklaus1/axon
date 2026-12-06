"""cere/meta — Metacognitive Intelligence Engine."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    from . import spine as _spine  # type: ignore[import-not-found]
except ImportError:
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"

VALID_STRATEGIES = (
    "direct",
    "retrieve_tkg",
    "invoke_url",
    "reactive_bon",
    "escalate_frontier",
    "abstain",
)


def now_et() -> str:
    return datetime.now(_ET).strftime(_TS_FMT)


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


@dataclass
class ComputeBudget:
    max_turns: int
    bon_n: int
    retry_max_tokens: int
    max_usd: float


@dataclass
class ReasoningTraceStep:
    turn: int
    thought: str
    confidence: float
    error_signature: str | None = None
    verifier_passed: bool | None = None


@dataclass
class MetacognitiveSignal:
    prompt_complexity: float
    logit_entropy: float = 0.3
    top1_margin: float = 0.7
    knowledge_staleness: float = 0.1
    domain_familiarity: float = 0.8
    has_executable_verifier: bool = False
    verifier_passed: bool | None = None
    prior_failures: int = 0
    hy4_confidence_head: float | None = None
    safety_uncertainty: float = 0.0


@dataclass
class MetacognitiveRoutingDecision:
    strategy: str
    compute_budget: ComputeBudget
    should_stop: bool
    difficulty: float
    missing_knowledge_prob: float
    confidence: float
    stalled_loop_detected: bool
    reason: str
    timestamp_et: str


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def _ngrams(t: str, n: int = 3) -> set:
    w = t.split()
    if len(w) <= n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 0.0


class MetacognitiveController:
    def __init__(
        self,
        stop_confidence_threshold: float = 0.85,
        high_confidence_threshold: float = 0.92,
        easy_threshold: float = 0.35,
        abstain_confidence: float = 0.15,
        jaccard_threshold: float = 0.8,
        plateau_eps: float = 0.02,
    ) -> None:
        self.stop_confidence_threshold = stop_confidence_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.easy_threshold = easy_threshold
        self.abstain_confidence = abstain_confidence
        self.jaccard_threshold = jaccard_threshold
        self.plateau_eps = plateau_eps

    def estimate_difficulty(self, s: MetacognitiveSignal) -> float:
        d = (0.45 * _clip(s.prompt_complexity) + 0.2 * _clip(s.logit_entropy)
             + 0.15 * (1 - _clip(s.domain_familiarity))
             + 0.1 * (1 - _clip(s.top1_margin))
             + 0.1 * min(s.prior_failures, 4) / 4)
        return _clip(d)

    def estimate_missing_knowledge_prob(self, s: MetacognitiveSignal) -> float:
        p = (0.45 * (1 - _clip(s.domain_familiarity))
             + 0.35 * _clip(s.knowledge_staleness)
             + 0.2 * _clip(s.logit_entropy))
        return _clip(p)

    def estimate_confidence(self, s: MetacognitiveSignal) -> float:
        margin = _clip(s.top1_margin)
        ent = 1 - _clip(s.logit_entropy)
        base = 0.5 * margin + 0.5 * ent
        if s.hy4_confidence_head is not None:
            base = 0.6 * _clip(s.hy4_confidence_head) + 0.4 * base
        base *= 0.85 ** max(0, s.prior_failures)
        base *= 1 - 0.5 * _clip(s.safety_uncertainty)
        if s.verifier_passed is False:
            base *= 0.6
        return _clip(base)

    def detect_stalled_loop(self, steps: Sequence[ReasoningTraceStep]) -> tuple[bool, str]:
        if len(steps) < 2:
            return False, ""
        norms = [_norm(x.thought) for x in steps]
        for i in range(1, len(norms)):
            for j in range(i):
                if norms[i] and norms[i] == norms[j]:
                    return True, f"repeated thought at turns {steps[j].turn} and {steps[i].turn}"
        grams = [_ngrams(n) for n in norms]
        for i in range(1, len(grams)):
            for j in range(i):
                if grams[i] and grams[j] and _jaccard(grams[i], grams[j]) >= self.jaccard_threshold:
                    return True, f"n-gram cycle between turns {steps[j].turn} and {steps[i].turn}"
        errs = [x.error_signature for x in steps if x.error_signature]
        if len(errs) >= 2 and errs[-1] == errs[-2]:
            return True, f"repeated error signature: {errs[-1]}"
        if len(steps) >= 3:
            c = [x.confidence for x in steps[-3:]]
            if max(c) < self.stop_confidence_threshold and max(c) - c[0] <= self.plateau_eps and max(c) - min(c) <= 0.1 \
                    and c[-1] <= c[0] + self.plateau_eps:
                return True, "confidence plateau over last 3 steps"
        return False, ""

    def decide(
        self,
        signal: MetacognitiveSignal,
        steps: Sequence[ReasoningTraceStep] = (),
        step_budget_remaining: int | None = None,
    ) -> MetacognitiveRoutingDecision:
        diff = self.estimate_difficulty(signal)
        mk = self.estimate_missing_knowledge_prob(signal)
        conf = self.estimate_confidence(signal)
        stalled, why = self.detect_stalled_loop(steps)

        def cap(b: ComputeBudget) -> ComputeBudget:
            if step_budget_remaining is not None:
                b.max_turns = max(0, min(b.max_turns, step_budget_remaining))
            return b

        stop = False
        if conf >= self.stop_confidence_threshold and (
            signal.verifier_passed is True
            or (not signal.has_executable_verifier and diff <= self.easy_threshold
                and conf >= self.high_confidence_threshold and mk < 0.25)
        ):
            stop = True
            strat, budget, reason = "direct", ComputeBudget(0, 0, 0, 0.0), "early stop: confident/verified"
        elif step_budget_remaining is not None and step_budget_remaining <= 0:
            strat, budget, reason = "abstain", ComputeBudget(0, 0, 0, 0.0), "step budget exhausted"
            stop = True
        elif signal.safety_uncertainty >= 0.8 or (conf < self.abstain_confidence and diff > 0.8 and mk > 0.7):
            strat, budget, reason = "abstain", ComputeBudget(0, 0, 0, 0.0), "unsafe or hopeless"
            stop = True
        elif stalled or signal.prior_failures >= 3 or (diff >= 0.8 and conf < 0.4):
            strat = "escalate_frontier"
            budget = cap(ComputeBudget(2, 1, 4096, 1.0))
            reason = f"escalate: {why or 'hard/failing'}"
        elif mk >= 0.45:
            strat = "retrieve_tkg"
            budget = cap(ComputeBudget(3, 1, 2048, 0.05))
            reason = "knowledge gap/staleness: retrieve from TKG"
        elif (signal.has_executable_verifier and signal.verifier_passed is None
              and (diff >= 0.35 or conf < self.stop_confidence_threshold)):
            strat = "invoke_url"
            budget = cap(ComputeBudget(3, 1, 2048, 0.1))
            reason = "executable verifier available: invoke URL before BoN"
        elif (signal.verifier_passed is False and signal.prior_failures < 3) or (diff >= 0.5 and conf < 0.75):
            n = 4 if diff < 0.7 else 8
            strat = "reactive_bon"
            budget = cap(ComputeBudget(4, n, 2048 + int(2048 * diff), 0.1 * n))
            reason = "failed or hard unverified: reactive best-of-n"
        else:
            strat = "direct"
            budget = cap(ComputeBudget(2 + int(4 * diff), 1, 1024 + int(2048 * diff), 0.02 + 0.1 * diff))
            reason = "direct answer"
        return MetacognitiveRoutingDecision(
            strategy=strat, compute_budget=budget, should_stop=stop, difficulty=diff,
            missing_knowledge_prob=mk, confidence=conf, stalled_loop_detected=stalled,
            reason=reason, timestamp_et=now_et())


def _validate(conf, out) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(conf, dtype=float).ravel()
    o = np.asarray(out, dtype=float).ravel()
    if c.shape != o.shape:
        raise ValueError("confidences and outcomes must have equal length")
    if c.size == 0:
        raise ValueError("inputs must be non-empty")
    if np.any(~np.isfinite(c)) or np.any(c < 0) or np.any(c > 1):
        raise ValueError("confidences must be in [0, 1]")
    if np.any((o != 0) & (o != 1)):
        raise ValueError("outcomes must be 0/1")
    return c, o


def compute_ece(confidences, outcomes, num_bins: int = 10) -> float:
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1")
    c, o = _validate(confidences, outcomes)
    idx = np.minimum((c * num_bins).astype(int), num_bins - 1)
    ece = 0.0
    for b in range(num_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(c[m].mean() - o[m].mean())
    return _clip(ece)


def compute_brier_score(confidences, outcomes) -> float:
    c, o = _validate(confidences, outcomes)
    return _clip(float(np.mean((c - o) ** 2)))


@dataclass
class SelectiveRiskPoint:
    threshold: float
    coverage: float
    selective_risk: float
    accuracy: float
    accepted_count: int


@dataclass
class SelectiveRiskCurve:
    points: list[SelectiveRiskPoint]
    aurc: float
    total_count: int


def compute_selective_risk_curve(confidences, outcomes, thresholds=None) -> SelectiveRiskCurve:
    c, o = _validate(confidences, outcomes)
    n = c.size
    if thresholds is None:
        ths = np.unique(c)
    else:
        ths = np.unique(np.asarray(thresholds, dtype=float).ravel())
        if ths.size == 0:
            raise ValueError("thresholds must be non-empty")
        if not np.all(np.isfinite(ths)) or np.any(ths < 0) or np.any(ths > 1):
            raise ValueError("thresholds must be finite and in [0, 1]")
    pts: list[SelectiveRiskPoint] = []
    for t in ths:
        m = c >= t
        k = int(m.sum())
        if k == 0:
            continue
        acc = float(o[m].mean())
        pts.append(SelectiveRiskPoint(float(t), k / n, 1 - acc, acc, k))
    pts.sort(key=lambda p: p.coverage)
    if len(pts) == 0:
        aurc = 0.0
    else:
        x = np.array([p.coverage for p in pts])
        y = np.array([p.selective_risk for p in pts])
        if x[0] > 0:
            x = np.concatenate(([0.0], x))
            y = np.concatenate(([y[0]], y))
        aurc = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    return SelectiveRiskCurve(pts, _clip(aurc), n)
