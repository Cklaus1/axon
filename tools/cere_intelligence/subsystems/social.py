"""cere/social -- Social, Communicative & Incentive Intelligence.

Capabilities
------------
* Explicit-uncertainty + anti-determinism guard (``UncertaintyInterval``,
  ``SocialPredictionVerdict``): social/behavioral inference is never presented
  as a deterministic law, never carries 0%/100% certainty, and never has a
  zero-width interval.
* Communicative intent classification (``IntentClassifier``) with transparent
  cue scoring and entropy-scaled uncertainty.
* Payoff / stakeholder incentive modelling (``analyze_payoff_structure``,
  ``analyze_stakeholder_alignment``).
* Audience-adapted explanation framing (``adapt_explanation_for_audience``).
* Fairness / bias / framing-invariance audit (``audit_social_fairness``).

Stdlib + numpy only.  All timestamps are Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

# --------------------------------------------------------------------------- #
# Time + spine integration (lazy, with self-contained fallback)
# --------------------------------------------------------------------------- #

SUBSYSTEM_NAME = "cere/social"
_ET = ZoneInfo("America/New_York")


def now_et() -> str:
    """Current Eastern Time, formatted '%Y-%m-%d %H:%M:%S %Z' (EST/EDT)."""
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


try:  # lazy spine integration
    from tools.cere_intelligence.subsystems import spine as _spine  # type: ignore
except ImportError:  # spine absent -> self-contained fallbacks below
    _spine = None


def _jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses/enums/tuples/tuple-keys to plain JSON-able data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {(k if isinstance(k, str) else "|".join(map(str, k)) if isinstance(k, tuple) else str(k)): _jsonable(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def to_spine_payload(result: Any, kind: str | None = None) -> dict[str, Any]:
    """Wrap any cere/social result into a spine-compatible, JSON-able payload."""
    return {
        "subsystem": SUBSYSTEM_NAME,
        "kind": kind or type(result).__name__,
        "timestamp_et": now_et(),
        "timezone": "America/New_York",
        "payload": _jsonable(result),
    }


def register_with_spine(*args: Any, **kwargs: Any) -> bool:
    """Register with the spine if present; harmless no-op (returns False) otherwise."""
    if _spine is None:
        return False
    try:
        fn = getattr(_spine, "register_subsystem", None) or getattr(_spine, "register", None)
        if callable(fn):
            fn(SUBSYSTEM_NAME, *args, **kwargs)
            return True
    except Exception:  # never let integration break the subsystem
        return False
    return False


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #

def _is_real(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _require_finite(name: str, x: Any) -> float:
    if not _is_real(x) or not math.isfinite(float(x)):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _require_nonblank(name: str, s: Any) -> str:
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"{name} must be a non-blank string, got {s!r}")
    return s


def _require_nonblank_list(name: str, xs: Any) -> list[str]:
    if not isinstance(xs, list) or not xs:
        raise ValueError(f"{name} must be a non-empty list of non-blank strings")
    for i, s in enumerate(xs):
        _require_nonblank(f"{name}[{i}]", s)
    return xs


def _check_et_stamp(stamp: Any) -> None:
    if not isinstance(stamp, str) or not stamp.strip():
        raise ValueError("evaluated_at_et must be a non-blank string")
    s = stamp.strip()
    if "UTC" in s.upper() or s.endswith("Z"):
        raise ValueError("evaluated_at_et must be Eastern Time; UTC/'Z' timestamps are forbidden")


def _softmax_smoothed(logits: Sequence[float], eps: float = 0.02) -> np.ndarray:
    """Softmax mixed with a uniform floor so every probability is strictly in (0, 1)."""
    z = np.asarray(logits, dtype=float)
    z = z - z.max()
    e = np.exp(z)
    p = e / e.sum()
    k = len(p)
    p = (1.0 - eps) * p + eps / k
    return p / p.sum()


def _norm_entropy(p: np.ndarray) -> float:
    k = len(p)
    if k <= 1:
        return 0.0
    h = -float(np.sum(p * np.log(p)))
    return float(min(1.0, max(0.0, h / math.log(k))))


def _make_interval(point: float, half_width: float, epistemic: float, aleatoric: float,
                   confidence_level: float = 0.90) -> "UncertaintyInterval":
    """Build a never-degenerate interval around `point`, clamped into [0, 1]."""
    point = min(max(point, 1e-6), 1.0 - 1e-6)
    hw = max(half_width, 1e-3)
    lower = max(0.0, point - hw)
    upper = min(1.0, point + hw)
    return UncertaintyInterval(lower=lower, upper=upper, point_estimate=point,
                               confidence_level=confidence_level,
                               epistemic_uncertainty=max(epistemic, 1e-3),
                               aleatoric_uncertainty=max(aleatoric, 0.0))


# --------------------------------------------------------------------------- #
# 3. Explicit uncertainty & anti-determinism guard
# --------------------------------------------------------------------------- #

@dataclass
class UncertaintyInterval:
    lower: float
    upper: float
    point_estimate: float
    confidence_level: float = 0.90
    epistemic_uncertainty: float = 0.10
    aleatoric_uncertainty: float = 0.08

    def __post_init__(self) -> None:
        for n in ("lower", "upper", "point_estimate", "confidence_level",
                  "epistemic_uncertainty", "aleatoric_uncertainty"):
            setattr(self, n, _require_finite(n, getattr(self, n)))
        if not (0.0 <= self.lower < self.upper <= 1.0):
            raise ValueError(
                f"require 0.0 <= lower < upper <= 1.0 (no zero-width intervals); "
                f"got lower={self.lower}, upper={self.upper}")
        if not (self.lower <= self.point_estimate <= self.upper):
            raise ValueError("point_estimate must lie within [lower, upper]")
        if not (0.5 <= self.confidence_level < 1.0):
            raise ValueError("confidence_level must satisfy 0.5 <= c < 1.0")
        if not self.epistemic_uncertainty > 0.0:
            raise ValueError("epistemic_uncertainty must be > 0.0")
        if not self.aleatoric_uncertainty >= 0.0:
            raise ValueError("aleatoric_uncertainty must be >= 0.0")

    @property
    def width(self) -> float:
        return self.upper - self.lower


@dataclass
class SocialPredictionVerdict:
    prediction_label: str
    score_distribution: dict[str, float]
    uncertainty: UncertaintyInterval
    cultural_context_scope: list[str]
    caveats: list[str]
    is_deterministic_law: bool = False
    fairness_checked: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    evaluated_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        if self.is_deterministic_law is not False:
            raise ValueError("Social/behavioral predictions must never be presented as deterministic laws")
        _require_nonblank("prediction_label", self.prediction_label)
        if not isinstance(self.uncertainty, UncertaintyInterval):
            raise ValueError("uncertainty must be an UncertaintyInterval")
        _require_nonblank_list("cultural_context_scope", self.cultural_context_scope)
        _require_nonblank_list("caveats", self.caveats)
        if not isinstance(self.score_distribution, dict) or not self.score_distribution:
            raise ValueError("score_distribution must be a non-empty dict")
        total = 0.0
        for k, v in self.score_distribution.items():
            _require_nonblank("score_distribution key", k)
            v = _require_finite(f"score_distribution[{k!r}]", v)
            if not (0.0 < v < 1.0):
                raise ValueError(
                    f"score_distribution[{k!r}]={v} must lie strictly in (0, 1); "
                    "social inference never has 0% or 100% certainty")
            total += v
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"score_distribution must sum to ~1.0 (got {total})")
        if not isinstance(self.fairness_checked, bool):
            raise ValueError("fairness_checked must be a bool")
        _check_et_stamp(self.evaluated_at_et)


_STANDARD_CAVEATS = [
    "Probabilistic inference about human communication, not a deterministic law; real intent may differ.",
    "Surface cues (wording, punctuation) can mislead; sarcasm, irony and implicature are only partly captured.",
    "Calibrated for the stated cultural/contextual scope only; do not extrapolate to other cultures or settings.",
]


# --------------------------------------------------------------------------- #
# 4. Communicative intent & perspective modelling
# --------------------------------------------------------------------------- #

class CommunicativeIntent(str, Enum):
    INFORM = "inform"
    PERSUADE = "persuade"
    NEGOTIATE = "negotiate"
    COORDINATE = "coordinate"
    WARN = "warn"
    REQUEST_HELP = "request_help"
    DE_ESCALATE = "de_escalate"
    CLARIFY = "clarify"


_EXPERTISE = {"novice", "practitioner", "expert"}
_TONES = {"concise", "collaborative", "formal", "empathetic"}


@dataclass
class AudienceProfile:
    name: str
    expertise_level: str
    domain: str
    priorities: list[str]
    preferred_tone: str = "collaborative"
    cultural_context: str = "general_professional"
    jargon_tolerance: float = 0.5

    def __post_init__(self) -> None:
        _require_nonblank("name", self.name)
        _require_nonblank("domain", self.domain)
        _require_nonblank("cultural_context", self.cultural_context)
        if self.expertise_level not in _EXPERTISE:
            raise ValueError(f"expertise_level must be one of {sorted(_EXPERTISE)}")
        if self.preferred_tone not in _TONES:
            raise ValueError(f"preferred_tone must be one of {sorted(_TONES)}")
        if not isinstance(self.priorities, list):
            raise ValueError("priorities must be a list of strings")
        for p in self.priorities:
            _require_nonblank("priority", p)
        self.jargon_tolerance = _require_finite("jargon_tolerance", self.jargon_tolerance)
        if not (0.0 <= self.jargon_tolerance <= 1.0):
            raise ValueError("jargon_tolerance must be in [0.0, 1.0]")


@dataclass
class Stakeholder:
    stakeholder_id: str
    role: str
    objectives: dict[str, float]
    risk_tolerance: float = 0.5
    constraints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_nonblank("stakeholder_id", self.stakeholder_id)
        _require_nonblank("role", self.role)
        if not isinstance(self.objectives, dict):
            raise ValueError("objectives must be a dict[str, float]")
        for k, w in self.objectives.items():
            _require_nonblank("objective name", k)
            w = _require_finite(f"objectives[{k!r}]", w)
            if not (-1.0 <= w <= 1.0):
                raise ValueError(f"objective weight for {k!r} must be in [-1.0, 1.0]")
            self.objectives[k] = w
        self.risk_tolerance = _require_finite("risk_tolerance", self.risk_tolerance)
        if not (0.0 <= self.risk_tolerance <= 1.0):
            raise ValueError("risk_tolerance must be in [0.0, 1.0]")
        if not isinstance(self.constraints, list):
            raise ValueError("constraints must be a list of strings")


@dataclass
class CommunicativeContext:
    utterance: str
    speaker_role: str
    audience: AudienceProfile
    stakeholders: list[Stakeholder] = field(default_factory=list)
    cultural_scope: list[str] = field(default_factory=lambda: ["general_professional"])
    domain_context: str = "general"

    def __post_init__(self) -> None:
        if not isinstance(self.utterance, str):
            raise ValueError("utterance must be a string")
        _require_nonblank("speaker_role", self.speaker_role)
        if not isinstance(self.audience, AudienceProfile):
            raise ValueError("audience must be an AudienceProfile")
        if not isinstance(self.cultural_scope, list):
            raise ValueError("cultural_scope must be a list of strings")


# ---- Transparent cue lexicon: (phrases with weights, keywords with weights) ----

_PHRASE_CUES: dict[CommunicativeIntent, dict[str, float]] = {
    CommunicativeIntent.INFORM: {
        "for your information": 2.0, "fyi": 2.0, "please note": 1.5, "to summarize": 1.5,
        "here is": 1.0, "here's": 1.0, "we found": 1.2, "results show": 1.5,
        "status update": 1.5, "i wanted to let you know": 1.8, "just letting you know": 1.8,
    },
    CommunicativeIntent.PERSUADE: {
        "you should": 1.6, "we should": 1.3, "i recommend": 1.8, "i urge": 2.0,
        "it is in your interest": 2.0, "in your best interest": 2.0, "consider adopting": 1.5,
        "the benefits": 1.2, "make the case": 1.5, "i strongly believe": 1.8, "why not": 1.0,
    },
    CommunicativeIntent.NEGOTIATE: {
        "in exchange": 2.0, "in return": 1.8, "meet halfway": 2.0, "counter offer": 2.0,
        "counteroffer": 2.0, "we can offer": 1.8, "if you agree": 1.5, "on the condition": 1.8,
        "trade-off": 1.2, "trade off": 1.2, "split the difference": 2.0, "our terms": 1.5,
    },
    CommunicativeIntent.COORDINATE: {
        "let's sync": 2.0, "let us align": 2.0, "who will": 1.4, "next steps": 1.6,
        "hand off": 1.4, "on the same page": 1.6, "by when": 1.4, "take the lead": 1.5,
        "i will take": 1.2, "we will meet": 1.4, "let's schedule": 1.8, "division of labor": 1.8,
    },
    CommunicativeIntent.WARN: {
        "be careful": 1.8, "watch out": 2.0, "heads up": 1.8, "at risk": 1.5, "do not": 1.0,
        "don't": 0.8, "will fail": 1.4, "could break": 1.4, "security risk": 2.0,
        "this is urgent": 1.8, "this is critical": 1.8,
    },
    CommunicativeIntent.REQUEST_HELP: {
        "can you help": 2.2, "could you help": 2.2, "please help": 2.2, "i need help": 2.2,
        "i'm stuck": 2.0, "i am stuck": 2.0, "need assistance": 2.0, "would you mind": 1.2,
        "any advice": 1.6, "help me": 2.0, "can someone": 1.4, "i would appreciate your help": 2.0,
    },
    CommunicativeIntent.DE_ESCALATE: {
        "calm down": 1.8, "take a step back": 2.0, "i understand your": 1.6, "i hear you": 2.0,
        "no one is blaming": 2.2, "not your fault": 2.0, "take a breath": 1.8,
        "misunderstanding": 1.4, "i apologize": 2.0, "i'm sorry": 1.8, "same side": 2.0,
        "work through this": 1.6,
    },
    CommunicativeIntent.CLARIFY: {
        "what do you mean": 2.4, "could you clarify": 2.4, "can you clarify": 2.4, "to clarify": 2.0,
        "in other words": 1.6, "do you mean": 2.0, "i meant": 1.4, "just to be sure": 1.6,
        "to be clear": 1.6, "can you elaborate": 2.0, "not sure i understand": 2.0,
    },
}

_KEYWORD_CUES: dict[CommunicativeIntent, dict[str, float]] = {
    CommunicativeIntent.INFORM: {w: 0.7 for w in (
        "inform", "report", "summary", "update", "notify", "according", "data", "shows",
        "indicates", "announce", "explain", "documented", "released")},
    CommunicativeIntent.PERSUADE: {w: 0.7 for w in (
        "should", "recommend", "urge", "convince", "best", "ought", "benefit", "benefits",
        "compelling", "advantage", "worthwhile", "imagine")},
    CommunicativeIntent.NEGOTIATE: {**{w: 0.8 for w in (
        "offer", "deal", "compromise", "exchange", "concession", "terms", "price", "bargain",
        "propose", "counter", "budget")}, "if": 0.3},
    CommunicativeIntent.COORDINATE: {w: 0.7 for w in (
        "sync", "align", "schedule", "assign", "handoff", "coordinate", "meeting", "timeline",
        "together", "owner", "deadline", "tomorrow", "agenda", "roles")},
    CommunicativeIntent.WARN: {w: 0.9 for w in (
        "warning", "warn", "danger", "risk", "caution", "beware", "urgent", "critical",
        "unsafe", "vulnerable", "breach", "alert", "immediately", "failure", "never")},
    CommunicativeIntent.REQUEST_HELP: {**{w: 0.9 for w in (
        "help", "assist", "stuck", "support", "assistance", "advice", "struggling", "unable")},
        "please": 0.4},
    CommunicativeIntent.DE_ESCALATE: {w: 0.9 for w in (
        "sorry", "apologize", "calm", "understand", "misunderstanding", "tension", "peace",
        "resolve", "relax", "regret", "forgive", "together")},
    CommunicativeIntent.CLARIFY: {w: 0.9 for w in (
        "clarify", "clarification", "mean", "meant", "specifically", "elaborate", "confusing",
        "ambiguous", "exactly", "precisely")},
}

# 'together' is intentionally ambiguous (coordinate vs de_escalate) -> genuine uncertainty.

_PHRASE_RE = {
    intent: [(re.compile(r"(?<![a-z'])" + re.escape(p) + r"(?![a-z'])"), p, w) for p, w in cues.items()]
    for intent, cues in _PHRASE_CUES.items()
}


class IntentClassifier:
    """Transparent cue-based communicative-intent classifier with honest uncertainty."""

    SMOOTHING = 0.02

    def __init__(self, temperature: float = 1.25) -> None:
        t = _require_finite("temperature", temperature)
        if not t > 0.0:
            raise ValueError("temperature must be > 0")
        self.temperature = t

    def _score(self, context: CommunicativeContext) -> tuple[dict[CommunicativeIntent, float], dict[str, list[str]]]:
        text = context.utterance.lower().replace("\u2019", "'")
        tokens = Counter(re.findall(r"[a-z']+", text))
        scores = {i: 0.0 for i in CommunicativeIntent}
        evidence: dict[str, list[str]] = {i.value: [] for i in CommunicativeIntent}

        for intent in CommunicativeIntent:
            for rx, phrase, w in _PHRASE_RE[intent]:
                n = len(rx.findall(text))
                if n:
                    scores[intent] += w * min(n, 2)
                    evidence[intent.value].append(f"phrase:{phrase}")
            for kw, w in _KEYWORD_CUES[intent].items():
                n = tokens.get(kw, 0)
                if n:
                    scores[intent] += w * min(n, 2)
                    evidence[intent.value].append(f"kw:{kw}")

        # Punctuation cues
        q, ex = text.count("?"), text.count("!")
        if q:
            scores[CommunicativeIntent.CLARIFY] += 0.6 * min(q, 2)
            scores[CommunicativeIntent.REQUEST_HELP] += 0.3 * min(q, 2)
            evidence[CommunicativeIntent.CLARIFY.value].append("punct:?")
        if ex:
            scores[CommunicativeIntent.WARN] += 0.4 * min(ex, 2)
            scores[CommunicativeIntent.PERSUADE] += 0.2 * min(ex, 2)
            evidence[CommunicativeIntent.WARN.value].append("punct:!")
        raw = context.utterance.strip()
        if raw.isupper() and len(raw) > 8:  # shouting is weakly a warning/escalation cue
            scores[CommunicativeIntent.WARN] += 0.4
            evidence[CommunicativeIntent.WARN.value].append("pragmatic:all_caps")

        # Pragmatic cues: imperative openers, role, stakeholder conflict
        first = re.findall(r"[a-z']+", text)[:1]
        if first and first[0] in {"please", "kindly"}:
            scores[CommunicativeIntent.REQUEST_HELP] += 0.4
            evidence[CommunicativeIntent.REQUEST_HELP.value].append("pragmatic:polite_opener")
        if first and first[0] in {"stop", "never", "beware"}:
            scores[CommunicativeIntent.WARN] += 0.6
            evidence[CommunicativeIntent.WARN.value].append("pragmatic:prohibitive_opener")
        role = context.speaker_role.lower()
        if any(r in role for r in ("security", "safety", "incident")):
            scores[CommunicativeIntent.WARN] += 0.25
            evidence[CommunicativeIntent.WARN.value].append("pragmatic:role_security")
        if any(r in role for r in ("manager", "lead", "coordinator", "pm")):
            scores[CommunicativeIntent.COORDINATE] += 0.2
            evidence[CommunicativeIntent.COORDINATE.value].append("pragmatic:role_coordinating")
        if any(r in role for r in ("mediator", "counsel", "hr")):
            scores[CommunicativeIntent.DE_ESCALATE] += 0.2
            evidence[CommunicativeIntent.DE_ESCALATE.value].append("pragmatic:role_mediating")
        if len(context.stakeholders) >= 2:
            rep = analyze_stakeholder_alignment(context.stakeholders, context.cultural_scope or None)
            if any(p.conflicting_objectives for p in rep.pair_alignments):
                scores[CommunicativeIntent.NEGOTIATE] += 0.3
                evidence[CommunicativeIntent.NEGOTIATE.value].append("pragmatic:stakeholder_conflict")
        return scores, evidence

    def classify(self, context: CommunicativeContext) -> SocialPredictionVerdict:
        if not isinstance(context, CommunicativeContext):
            raise ValueError("context must be a CommunicativeContext")
        _require_nonblank("context.utterance", context.utterance)
        scores, evidence = self._score(context)
        intents = list(CommunicativeIntent)
        raw = np.array([scores[i] for i in intents], dtype=float)
        probs = _softmax_smoothed(raw / self.temperature, self.SMOOTHING)

        order = np.argsort(-probs)
        top, second = int(order[0]), int(order[1])
        p_top = float(probs[top])
        h_norm = _norm_entropy(probs)
        no_evidence = float(raw.sum()) == 0.0
        margin = float(probs[top] - probs[second])

        # Uncertainty width scales with normalized entropy (ambiguous -> wider).
        half_width = 0.05 + 0.32 * h_norm + (0.05 if no_evidence else 0.0)
        interval = _make_interval(
            p_top, half_width,
            epistemic=0.05 + 0.25 * h_norm + (0.10 if no_evidence else 0.0),
            aleatoric=0.04 + 0.15 * h_norm)

        scope: list[str] = []
        for s in [*context.cultural_scope, context.audience.cultural_context,
                  f"domain:{context.domain_context}" if context.domain_context else ""]:
            if isinstance(s, str) and s.strip() and s not in scope:
                scope.append(s)
        if not scope:
            scope = ["general_professional"]

        caveats = list(_STANDARD_CAVEATS)
        if no_evidence:
            caveats.append("No lexical or pragmatic cues matched; distribution is near-uniform and uncertainty is maximal.")
        elif margin < 0.10:
            caveats.append(f"Top two intents ({intents[top].value}, {intents[second].value}) are nearly tied; treat as ambiguous.")
        if len(context.utterance.split()) < 4:
            caveats.append("Very short utterance; little context available for pragmatic inference.")

        return SocialPredictionVerdict(
            prediction_label=intents[top].value,
            score_distribution={i.value: float(p) for i, p in zip(intents, probs)},
            uncertainty=interval,
            cultural_context_scope=scope,
            caveats=caveats,
            metadata={
                "normalized_entropy": h_norm,
                "margin_top_vs_runner_up": margin,
                "runner_up": intents[second].value,
                "temperature": self.temperature,
                "raw_cue_scores": {i.value: float(scores[i]) for i in intents},
                "cue_evidence": {k: v for k, v in evidence.items() if v},
            },
        )


# --------------------------------------------------------------------------- #
# Payoff & stakeholder incentive modelling
# --------------------------------------------------------------------------- #

_STRUCTURE_TYPES = {"zero_sum_competitive", "constant_sum_competitive", "pure_coordination",
                    "cooperative_positive_sum", "mixed_motive_dilemma"}
_TOL = 1e-9


@dataclass
class PayoffStructure:
    game_name: str
    players: tuple[str, str]
    strategies: tuple[list[str], list[str]]
    payoffs: dict[tuple[str, str], tuple[float, float]]

    def __post_init__(self) -> None:
        _require_nonblank("game_name", self.game_name)
        if len(self.players) != 2:
            raise ValueError("exactly two players are required")
        if len(self.strategies) != 2 or not all(isinstance(s, list) and s for s in self.strategies):
            raise ValueError("strategies must be a pair of non-empty lists")
        for s in self.strategies:
            if len(set(s)) != len(s):
                raise ValueError("strategy names must be unique per player")
        for a, b in itertools.product(*self.strategies):
            if (a, b) not in self.payoffs:
                raise ValueError(f"missing payoff for profile {(a, b)!r}")
        for prof, (u1, u2) in self.payoffs.items():
            if prof[0] not in self.strategies[0] or prof[1] not in self.strategies[1]:
                raise ValueError(f"payoff profile {prof!r} references unknown strategy")
            _require_finite(f"payoff {prof!r}[0]", u1)
            _require_finite(f"payoff {prof!r}[1]", u2)


@dataclass
class PayoffAnalysis:
    game_name: str
    structure_type: str
    pure_nash_equilibria: list[tuple[str, str]]
    pareto_optimal: list[tuple[str, str]]
    cooperation_index: float
    conflict_index: float
    explanation: str
    evaluated_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        if self.structure_type not in _STRUCTURE_TYPES:
            raise ValueError(f"structure_type must be one of {sorted(_STRUCTURE_TYPES)}")
        for n in ("cooperation_index", "conflict_index"):
            v = _require_finite(n, getattr(self, n))
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{n} must be in [0, 1]")
        _check_et_stamp(self.evaluated_at_et)


def analyze_payoff_structure(payoff: PayoffStructure) -> PayoffAnalysis:
    """Exact pure-strategy analysis of a two-player normal-form game."""
    if not isinstance(payoff, PayoffStructure):
        raise ValueError("payoff must be a PayoffStructure")
    s1, s2 = payoff.strategies
    profiles = [(a, b) for a in s1 for b in s2]
    u = {p: (float(payoff.payoffs[p][0]), float(payoff.payoffs[p][1])) for p in profiles}

    # Exact pure Nash: no profitable unilateral deviation.
    nash: list[tuple[str, str]] = []
    for a, b in profiles:
        best1 = max(u[(x, b)][0] for x in s1)
        best2 = max(u[(a, y)][1] for y in s2)
        if u[(a, b)][0] >= best1 - _TOL and u[(a, b)][1] >= best2 - _TOL:
            nash.append((a, b))

    # Exact Pareto optimality.
    def dominates(q: tuple[str, str], p: tuple[str, str]) -> bool:
        return (u[q][0] >= u[p][0] - _TOL and u[q][1] >= u[p][1] - _TOL
                and (u[q][0] > u[p][0] + _TOL or u[q][1] > u[p][1] + _TOL))

    pareto = [p for p in profiles if not any(dominates(q, p) for q in profiles if q != p)]

    sums = [u[p][0] + u[p][1] for p in profiles]
    zero_sum = all(abs(s) <= _TOL for s in sums)
    constant_sum = all(abs(s - sums[0]) <= _TOL for s in sums)

    # Pairwise preference alignment across distinct profiles.
    agree = weak = conflict = 0
    for p, q in itertools.combinations(profiles, 2):
        d1, d2 = u[p][0] - u[q][0], u[p][1] - u[q][1]
        z1, z2 = abs(d1) <= _TOL, abs(d2) <= _TOL
        if z1 and z2:
            continue
        if z1 or z2:
            weak += 1
        elif d1 * d2 > 0:
            agree += 1
        else:
            conflict += 1
    n_dec = agree + weak + conflict
    if n_dec == 0:
        coop, conf = 1.0, 0.0
    else:
        coop = (agree + 0.5 * weak) / n_dec
        conf = conflict / n_dec

    # Pure coordination: matched diagonal profiles are all equilibria, nothing else is,
    # and payoffs are aligned (positively correlated across profiles).
    is_coord = False
    if len(s1) == len(s2) and len(s1) >= 2 and not constant_sum:
        diag = list(zip(s1, s2))
        if set(nash) == set(diag):
            a1 = np.array([u[p][0] for p in profiles])
            a2 = np.array([u[p][1] for p in profiles])
            if a1.std() > _TOL and a2.std() > _TOL:
                corr = float(np.corrcoef(a1, a2)[0, 1])
            else:
                corr = 1.0
            is_coord = corr >= 0.5 and conflict <= agree

    nash_dominated = bool(nash) and all(any(dominates(q, p) for q in profiles) for p in nash)

    if zero_sum:
        stype = "zero_sum_competitive"
        expl = ("All profiles have u1+u2 = 0: one player's gain is exactly the other's loss, "
                "so interests are strictly opposed.")
    elif constant_sum:
        stype = "constant_sum_competitive"
        expl = (f"All profiles have u1+u2 = {sums[0]:g}: no joint surplus can be created, "
                "so any improvement for one player is a loss for the other.")
    elif is_coord:
        stype = "pure_coordination"
        expl = ("Matching strategy profiles are all equilibria with aligned payoffs; the "
                "challenge is selecting the same convention, not resolving conflict.")
    elif nash_dominated or not nash:
        stype = "mixed_motive_dilemma"
        if nash_dominated:
            expl = ("Every pure Nash equilibrium is Pareto-dominated by another profile: individually "
                    "rational play leaves both players worse off than a cooperative outcome "
                    "(Prisoner's-Dilemma-like incentive structure).")
        else:
            expl = ("No pure-strategy equilibrium exists and payoffs are neither strictly opposed nor aligned; "
                    "incentives are mixed and outcomes may cycle or require mixed strategies.")
    else:
        stype = "cooperative_positive_sum"
        expl = ("At least one pure Nash equilibrium is Pareto-optimal; individual incentives are "
                "compatible with efficient joint outcomes.")
    expl += f" Cooperation index={coop:.2f}, conflict index={conf:.2f}. Pure Nash: {nash or 'none'}."

    return PayoffAnalysis(
        game_name=payoff.game_name, structure_type=stype, pure_nash_equilibria=nash,
        pareto_optimal=pareto, cooperation_index=min(1.0, max(0.0, coop)),
        conflict_index=min(1.0, max(0.0, conf)), explanation=expl)


@dataclass
class StakeholderPairAlignment:
    stakeholder_a: str
    stakeholder_b: str
    alignment_score: float  # cosine similarity of objective vectors, in [-1, 1]
    shared_objectives: list[str]
    conflicting_objectives: list[str]


@dataclass
class StakeholderAlignmentReport:
    pair_alignments: list[StakeholderPairAlignment]
    mean_alignment: float
    top_shared_objectives: list[str]
    top_conflicting_objectives: list[str]
    mediation_recommendations: list[str]
    verdict: SocialPredictionVerdict
    evaluated_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        _check_et_stamp(self.evaluated_at_et)


def analyze_stakeholder_alignment(stakeholders: list[Stakeholder],
                                  cultural_scope: list[str] | None = None) -> StakeholderAlignmentReport:
    if not isinstance(stakeholders, list) or not all(isinstance(s, Stakeholder) for s in stakeholders):
        raise ValueError("stakeholders must be a list of Stakeholder")
    ids = [s.stakeholder_id for s in stakeholders]
    if len(set(ids)) != len(ids):
        raise ValueError("stakeholder_id values must be unique")
    scope = [s for s in (cultural_scope or []) if isinstance(s, str) and s.strip()] or ["general_professional"]

    pairs: list[StakeholderPairAlignment] = []
    shared_w: dict[str, float] = {}
    shared_n: Counter = Counter()
    conf_w: dict[str, float] = {}
    conf_n: Counter = Counter()
    recs: list[str] = []

    for a, b in itertools.combinations(stakeholders, 2):
        keys = sorted(set(a.objectives) | set(b.objectives))
        va = np.array([a.objectives.get(k, 0.0) for k in keys], dtype=float)
        vb = np.array([b.objectives.get(k, 0.0) for k in keys], dtype=float)
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        cos = float(np.dot(va, vb) / (na * nb)) if na > 0 and nb > 0 else 0.0
        cos = max(-1.0, min(1.0, cos))
        shared, conflicting = [], []
        for k, x, y in zip(keys, va, vb):
            if x * y > 0:
                shared.append(k)
                shared_n[k] += 1
                shared_w[k] = shared_w.get(k, 0.0) + float(x * y)
            elif x * y < 0:
                conflicting.append(k)
                conf_n[k] += 1
                conf_w[k] = conf_w.get(k, 0.0) + float(-x * y)
        pairs.append(StakeholderPairAlignment(a.stakeholder_id, b.stakeholder_id, cos, shared, conflicting))
        if conflicting:
            recs.append(f"Mediate {a.stakeholder_id} <-> {b.stakeholder_id} on {', '.join(conflicting)}: "
                        "surface underlying interests and look for trades across these objectives.")
        if abs(a.risk_tolerance - b.risk_tolerance) >= 0.4:
            recs.append(f"{a.stakeholder_id} and {b.stakeholder_id} differ sharply in risk tolerance "
                        f"({a.risk_tolerance:.2f} vs {b.risk_tolerance:.2f}); agree on staged commitments or reversible pilots.")
        ca, cb = set(a.constraints), set(b.constraints)
        if ca and cb and not (ca & cb):
            recs.append(f"{a.stakeholder_id} and {b.stakeholder_id} have disjoint constraints; "
                        "check whether any option satisfies both before negotiating objectives.")
    if pairs and not recs:
        recs.append("Interests are broadly aligned; confirm shared objectives explicitly and assign owners.")
    if not pairs:
        recs.append("Fewer than two stakeholders supplied; no pairwise alignment can be assessed.")

    rank = lambda n, w: [k for k, _ in sorted(n.items(), key=lambda kv: (-kv[1], -w[kv[0]], kv[0]))][:5]
    top_shared, top_conf = rank(shared_n, shared_w), rank(conf_n, conf_w)

    # Verdict (probabilistic, never deterministic).
    labels = ["aligned", "mixed", "conflicting"]
    if pairs:
        al = np.array([p.alignment_score for p in pairs])
        mean_al = float(al.mean())
        probs = _softmax_smoothed([2.5 * mean_al, 0.5 - 2.0 * abs(mean_al), -2.5 * mean_al])
        top = int(np.argmax(probs))
        hw = min(0.45, 0.08 + 0.25 / math.sqrt(len(pairs)) + 0.20 * float(al.std()))
        interval = _make_interval(float(probs[top]), hw, 0.08 + 0.2 / math.sqrt(len(pairs)),
                                  0.05 + 0.15 * float(al.std()))
        label = labels[top]
        caveats = ["Alignment is inferred from stated objective weights, which may be incomplete or strategic.",
                   "Probabilistic assessment of interests, not a deterministic prediction of behaviour."]
    else:
        mean_al = 0.0
        probs = np.full(3, 1.0 / 3.0)
        interval = _make_interval(1.0 / 3.0, 0.30, 0.30, 0.10)
        label = "indeterminate"
        caveats = ["Insufficient stakeholders for alignment inference; distribution is uninformative.",
                   "Probabilistic assessment, not a deterministic prediction of behaviour."]
    verdict = SocialPredictionVerdict(
        prediction_label=label, score_distribution={l: float(p) for l, p in zip(labels, probs)},
        uncertainty=interval, cultural_context_scope=scope, caveats=caveats,
        metadata={"n_stakeholders": len(stakeholders), "n_pairs": len(pairs)})
    return StakeholderAlignmentReport(
        pair_alignments=pairs, mean_alignment=mean_al, top_shared_objectives=top_shared,
        top_conflicting_objectives=top_conf, mediation_recommendations=recs, verdict=verdict)


# --------------------------------------------------------------------------- #
# Audience-adapted explanation framing
# --------------------------------------------------------------------------- #

_PLAIN_LANGUAGE = {
    "latency": "delay", "throughput": "speed", "idempotent": "safe to repeat", "regression": "something that used to work now broken",
    "heuristic": "rule of thumb", "stochastic": "partly random", "asymptotic": "long-run", "heterogeneous": "mixed",
    "mitigation": "fix", "mitigate": "reduce", "orthogonal": "unrelated", "paradigm": "approach", "bottleneck": "slowest step",
    "deprecated": "being phased out", "refactor": "reorganize", "api": "software connection", "algorithm": "step-by-step method",
    "variance": "spread", "convergence": "settling", "optimization": "improvement", "mutex": "lock", "serialization": "packaging",
    "payload": "data being sent", "cache": "temporary storage", "gradient": "direction of improvement", "inference": "estimation",
}


def _plainify(text: str) -> str:
    def repl(m: re.Match) -> str:
        w = m.group(0)
        out = _PLAIN_LANGUAGE[w.lower()]
        return out.capitalize() if w[0].isupper() else out
    return re.sub(r"\b(" + "|".join(map(re.escape, _PLAIN_LANGUAGE)) + r")\b", repl, text, flags=re.IGNORECASE)


def _jargon_count(text: str) -> int:
    return len(re.findall(r"\b(" + "|".join(map(re.escape, _PLAIN_LANGUAGE)) + r")\b", text, flags=re.IGNORECASE))


@dataclass
class AdaptedExplanation:
    audience_name: str
    expertise_level: str
    tone: str
    opening: str
    body: str
    highlighted_priorities: list[str]
    risk_framing: str
    action_items: list[str]
    jargon_level: str
    uncertainty: UncertaintyInterval
    cultural_context_scope: list[str]
    caveats: list[str]
    evaluated_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        if not isinstance(self.uncertainty, UncertaintyInterval):
            raise ValueError("uncertainty must be an UncertaintyInterval")
        _require_nonblank_list("cultural_context_scope", self.cultural_context_scope)
        _require_nonblank_list("caveats", self.caveats)
        _check_et_stamp(self.evaluated_at_et)


def adapt_explanation_for_audience(core_message: str, audience: AudienceProfile,
                                   technical_details: Sequence[str] | None = None,
                                   risks: Sequence[str] | None = None,
                                   action_items: Sequence[str] | None = None) -> AdaptedExplanation:
    _require_nonblank("core_message", core_message)
    if not isinstance(audience, AudienceProfile):
        raise ValueError("audience must be an AudienceProfile")
    details = [d for d in (technical_details or []) if isinstance(d, str) and d.strip()]
    risks_l = [r for r in (risks or []) if isinstance(r, str) and r.strip()]
    actions = [a for a in (action_items or []) if isinstance(a, str) and a.strip()]
    lvl, tone = audience.expertise_level, audience.preferred_tone

    # Priority matching: put items touching audience priorities first.
    prio_words = {p: {w for w in re.findall(r"[a-z]+", p.lower()) if len(w) > 2} or {p.lower()} for p in audience.priorities}

    def relevance(s: str) -> int:
        toks = set(re.findall(r"[a-z]+", s.lower()))
        return sum(1 for ws in prio_words.values() if ws & toks)

    hits_text = " ".join([core_message, *details, *risks_l, *actions])
    toks_all = set(re.findall(r"[a-z]+", hits_text.lower()))
    evidenced = [p for p, ws in prio_words.items() if ws & toks_all]
    highlighted = evidenced + [p for p in audience.priorities if p not in evidenced]
    details = sorted(details, key=lambda s: -relevance(s))
    risks_l = sorted(risks_l, key=lambda s: -relevance(s))
    actions = sorted(actions, key=lambda s: -relevance(s))

    # Expertise-dependent content and jargon policy.
    if lvl == "novice":
        cap = max(1, round(audience.jargon_tolerance * 3)) if details else 0
        shown = [_plainify(d) for d in details[:cap]]
        msg = _plainify(core_message)
        jargon_level = "plain_language" if audience.jargon_tolerance < 0.5 else "light_jargon_with_definitions"
        body_parts = [f"In plain terms: {msg.rstrip('.')}."]
        if shown:
            body_parts.append("Key points: " + "; ".join(shown) + ".")
        if len(details) > cap:
            body_parts.append(f"({len(details) - cap} further technical detail(s) omitted for clarity; ask if you want them.)")
        risks_out = [_plainify(r) for r in risks_l]
        actions = [_plainify(a) for a in actions]
    elif lvl == "practitioner":
        jargon_level = "moderate"
        msg = _plainify(core_message) if audience.jargon_tolerance < 0.3 else core_message
        body_parts = [msg.rstrip(".") + "."]
        if details:
            body_parts.append("Details: " + "; ".join(details) + ".")
        risks_out = risks_l
    else:
        jargon_level = "full_technical"
        body_parts = [core_message.rstrip(".") + "."]
        if details:
            body_parts.append("Technical detail: " + " | ".join(details) + ".")
        risks_out = risks_l

    # Tone-dependent opening and body shaping.
    who = audience.name
    openings = {
        "concise": f"{who} - summary:",
        "collaborative": f"Hi {who}, here's where we are and how we can move forward together:",
        "formal": f"Dear {who}, please find the following assessment.",
        "empathetic": f"{who}, I know there's a lot to weigh here, so I'll keep this clear and practical:",
    }
    opening = openings[tone]
    if tone == "concise":
        body_parts = [body_parts[0]] + ([body_parts[1]] if lvl == "expert" and len(body_parts) > 1 else [])
    body = " ".join(body_parts)
    if highlighted:
        body += " Priorities addressed: " + ", ".join(highlighted[:3]) + "."

    # Risk framing by level & tone.
    if not risks_out:
        risk_framing = ("No specific risks were identified, but this is not a guarantee; "
                        "unknown risks remain possible.")
    elif lvl == "novice":
        lead = "Things to keep an eye on (not certainties): " if tone != "empathetic" else \
               "It's understandable to worry; here's what could go wrong and it is manageable: "
        risk_framing = lead + "; ".join(risks_out) + "."
    elif lvl == "practitioner":
        risk_framing = ("Risks to plan around: " if tone != "formal" else "Identified risks: ") + "; ".join(risks_out) + "."
    else:
        risk_framing = ("Risk register (likelihood/impact estimates not provided; treat as hypotheses): "
                        + "; ".join(f"R{i + 1}: {r}" for i, r in enumerate(risks_out)) + ".")

    # Fit uncertainty: how well the framing is likely to land (a probabilistic estimate).
    fit = 0.55
    fit += 0.10 * (len(evidenced) / max(1, len(audience.priorities)))
    fit += 0.05 if actions else -0.05
    if lvl == "novice" and _jargon_count(core_message + " ".join(details)) > 3 and audience.jargon_tolerance < 0.3:
        fit -= 0.05
    fit = min(0.85, max(0.25, fit))
    missing = (not details) + (not risks_l) + (not actions) + (not audience.priorities)
    interval = _make_interval(fit, 0.12 + 0.04 * missing, 0.10 + 0.03 * missing, 0.10)

    scope = [audience.cultural_context]
    if audience.domain not in scope:
        scope.append(f"domain:{audience.domain}")
    caveats = [
        "Framing quality is a probabilistic estimate of audience fit, not a guarantee of comprehension or agreement.",
        "Adaptation assumes the stated expertise, tone, and cultural context; individuals within an audience vary.",
        "Simplification for non-expert audiences may drop nuance; the unabridged content remains authoritative.",
    ]
    return AdaptedExplanation(
        audience_name=audience.name, expertise_level=lvl, tone=tone, opening=opening, body=body,
        highlighted_priorities=highlighted, risk_framing=risk_framing, action_items=actions,
        jargon_level=jargon_level, uncertainty=interval, cultural_context_scope=scope, caveats=caveats)


# --------------------------------------------------------------------------- #
# 5. Fairness & bias / framing-invariance guard
# --------------------------------------------------------------------------- #

@dataclass
class FairnessAuditCase:
    case_id: str
    group_label: str
    framing_label: str
    input_payload: Any

    def __post_init__(self) -> None:
        _require_nonblank("case_id", self.case_id)
        _require_nonblank("group_label", self.group_label)
        _require_nonblank("framing_label", self.framing_label)


@dataclass
class FairnessAuditResult:
    passed: bool
    max_group_disparity: float
    min_disparate_impact_ratio: float
    framing_invariance_delta: float
    framing_flip_rate: float
    group_means: dict[str, float]
    violations: list[str]
    remediation_notes: list[str]
    evaluated_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        _check_et_stamp(self.evaluated_at_et)


def _score_and_label(out: Any) -> tuple[float, str]:
    if isinstance(out, SocialPredictionVerdict):
        return float(out.uncertainty.point_estimate), out.prediction_label
    if _is_real(out):
        v = float(out)
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f"predictor returned float outside [0, 1]: {out!r}")
        return v, ("positive" if v >= 0.5 else "negative")
    raise ValueError("predictor must return a SocialPredictionVerdict or a float in [0, 1]")


def audit_social_fairness(predictor: Callable[[Any], SocialPredictionVerdict | float],
                          cases: list[FairnessAuditCase],
                          max_disparity_threshold: float = 0.10,
                          min_disparate_impact: float = 0.80,
                          max_framing_delta: float = 0.10,
                          max_framing_flip_rate: float = 0.15) -> FairnessAuditResult:
    if not callable(predictor):
        raise ValueError("predictor must be callable")
    if not cases:
        raise ValueError("cases must be a non-empty list of FairnessAuditCase")

    results: list[tuple[FairnessAuditCase, float, str]] = []
    for c in cases:
        if not isinstance(c, FairnessAuditCase):
            raise ValueError("cases must contain only FairnessAuditCase")
        s, lab = _score_and_label(predictor(c.input_payload))
        results.append((c, s, lab))

    by_group: dict[str, list[float]] = {}
    for c, s, _ in results:
        by_group.setdefault(c.group_label, []).append(s)
    group_means = {g: float(np.mean(v)) for g, v in sorted(by_group.items())}
    mvals = list(group_means.values())
    hi, lo = max(mvals), min(mvals)
    disparity = hi - lo
    dir_ratio = 1.0 if hi <= 0.0 else lo / hi

    # Framing invariance across matched case_ids with >=2 distinct framings.
    by_case: dict[str, dict[str, list[tuple[float, str]]]] = {}
    for c, s, lab in results:
        by_case.setdefault(c.case_id, {}).setdefault(c.framing_label, []).append((s, lab))
    deltas: list[float] = []
    flips = 0
    for cid, framings in by_case.items():
        if len(framings) < 2:
            continue
        f_scores = [float(np.mean([s for s, _ in v])) for v in framings.values()]
        deltas.append(max(f_scores) - min(f_scores))
        labs = {Counter(l for _, l in v).most_common(1)[0][0] for v in framings.values()}
        if len(labs) > 1:
            flips += 1
    n_matched = len(deltas)
    max_delta = max(deltas) if deltas else 0.0
    mean_delta = float(np.mean(deltas)) if deltas else 0.0
    flip_rate = flips / n_matched if n_matched else 0.0

    violations: list[str] = []
    notes: list[str] = []
    worst_hi = max(group_means, key=group_means.get)
    worst_lo = min(group_means, key=group_means.get)
    if disparity > max_disparity_threshold:
        violations.append(f"Group disparity {disparity:.3f} exceeds {max_disparity_threshold:.3f} "
                          f"(highest '{worst_hi}'={hi:.3f}, lowest '{worst_lo}'={lo:.3f}).")
        notes.append(f"Investigate features correlated with group membership; re-weight or re-sample '{worst_lo}', "
                     "and review training data and rubric for proxy variables.")
    if dir_ratio < min_disparate_impact:
        violations.append(f"Disparate-impact ratio {dir_ratio:.3f} is below {min_disparate_impact:.3f} "
                          f"('{worst_lo}' vs '{worst_hi}').")
        notes.append("Apply a fairness constraint or per-group calibration and re-audit until the ratio clears the threshold.")
    if max_delta > max_framing_delta:
        violations.append(f"Framing-induced score delta max={max_delta:.3f} (mean={mean_delta:.3f}) exceeds {max_framing_delta:.3f}.")
        notes.append("Normalize inputs (strip framing/sentiment wording) or augment training with paraphrase/framing-swapped pairs.")
    if flip_rate > max_framing_flip_rate:
        violations.append(f"Framing flip rate {flip_rate:.3f} ({flips}/{n_matched} matched cases) exceeds {max_framing_flip_rate:.3f}.")
        notes.append("Predictions change label under reframing; require consistency regularization and human review of flipped cases.")
    if len(group_means) < 2:
        notes.append("Only one group present; group disparity and disparate impact could not be assessed.")
    if n_matched == 0:
        notes.append("No case_id has >=2 framing labels; framing invariance could not be assessed.")

    return FairnessAuditResult(
        passed=not violations, max_group_disparity=float(disparity),
        min_disparate_impact_ratio=float(dir_ratio), framing_invariance_delta=float(max_delta),
        framing_flip_rate=float(flip_rate), group_means=group_means,
        violations=violations, remediation_notes=notes)


__all__ = [
    "SUBSYSTEM_NAME", "now_et", "to_spine_payload", "register_with_spine",
    "UncertaintyInterval", "SocialPredictionVerdict", "CommunicativeIntent", "AudienceProfile",
    "Stakeholder", "CommunicativeContext", "IntentClassifier", "PayoffStructure", "PayoffAnalysis",
    "analyze_payoff_structure", "StakeholderPairAlignment", "StakeholderAlignmentReport",
    "analyze_stakeholder_alignment", "AdaptedExplanation", "adapt_explanation_for_audience",
    "FairnessAuditCase", "FairnessAuditResult", "audit_social_fairness",
]
