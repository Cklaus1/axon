"""cere/evaluation — Evaluation & Judgment Intelligence.

Learned critics rank candidates; deterministic oracles always decide.
"""
from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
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


def _now_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


class OracleSupremacyViolationError(RuntimeError):
    """Raised when a learned critic is allowed to override a failing oracle."""


@dataclass
class EvaluationCandidate:
    candidate_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CriticVerdict:
    domain: str
    candidate_id: str
    score: float
    confidence: float
    passed_heuristic: bool
    issues: list[str]
    strengths: list[str]
    requires_oracle_verification: bool = True
    evaluated_at_et: str = field(default_factory=_now_et)

    def __post_init__(self) -> None:
        self.score = float(np.clip(self.score, 0.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))


@dataclass
class OracleResult:
    candidate_id: str
    oracle_name: str
    passed: bool
    exit_code: int = 0
    diagnostics: str = ""
    verified_at_et: str = field(default_factory=_now_et)


@dataclass
class ReconciledJudgment:
    candidate_id: str
    final_passed: bool
    oracle_passed: bool
    critic_score: float
    critic_passed_heuristic: bool
    oracle_overrode_critic: bool
    authority: str
    reason: str
    reconciled_at_et: str


class _Check:
    """Accumulates weighted checks into a score."""

    def __init__(self) -> None:
        self.earned = 0.0
        self.total = 0.0
        self.issues: list[str] = []
        self.strengths: list[str] = []

    def add(self, ok: bool, weight: float, good: str, bad: str) -> None:
        self.total += weight
        if ok:
            self.earned += weight
            self.strengths.append(good)
        else:
            self.issues.append(bad)

    def penalty(self, hit: bool, weight: float, msg: str) -> None:
        if hit:
            self.earned -= weight
            self.issues.append(msg)

    def score(self) -> float:
        return float(np.clip(self.earned / self.total, 0, 1)) if self.total else 0.0


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.I) is not None


class BaseCritic(ABC):
    domain: str = "base"
    pass_threshold: float = 0.6

    @abstractmethod
    def evaluate(self, candidate: EvaluationCandidate) -> CriticVerdict: ...

    def _verdict(self, c: EvaluationCandidate, ck: _Check) -> CriticVerdict:
        s = ck.score()
        conf = float(np.clip(0.3 + 0.1 * min(len(c.content) / 200.0, 4.0)
                             + 0.1 * len(c.metadata) / 5.0, 0.0, 0.8))
        return CriticVerdict(self.domain, c.candidate_id, s, conf,
                             s >= self.pass_threshold, ck.issues, ck.strengths, True)


class MathCritic(BaseCritic):
    domain = "math"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        ck.add(t.count("(") == t.count(")") and t.count("[") == t.count("]"),
               1, "balanced brackets", "unbalanced brackets")
        eqs = [l for l in t.splitlines() if "=" in l and not _has(l, r"[<>!]=|==")]
        ck.add(bool(eqs), 1, "equations present", "no equations")
        ck.add(len(eqs) >= 2 or _has(t, r"\b(step|therefore|thus)\b"), 1,
               "derivation steps", "no derivation steps")
        ck.add(_has(t, r"\b(units?|meters?|seconds?|kg|domain|assume|where)\b|x\s*[>≥≠]"), 1,
               "unit/domain constraints", "no unit/domain constraints")
        ck.penalty(_has(t, r"/\s*0(?![\d.])|\bnan\b|\binf(inity)?\b"), 1.5,
                   "division-by-zero / NaN / inf flag")
        ans = re.findall(r"(?:answer|result|=)\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*$", t, re.M)
        final = c.metadata.get("final_answer")
        if final is not None and ans:
            ck.add(str(final).strip() == ans[-1], 1, "final answer consistent",
                   "final answer inconsistent with derivation")
        else:
            ck.add(bool(ans) or final is not None, 1, "final answer stated", "no final answer")
        return self._verdict(c, ck)


class CodeCritic(BaseCritic):
    domain = "code"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        tree = None
        if c.metadata.get("language", "python") == "python":
            try:
                tree = ast.parse(t)
                ck.add(True, 2, "python parses", "")
            except SyntaxError as e:
                ck.add(False, 2, "", f"syntax error: {e.msg} line {e.lineno}")
        ck.penalty(_has(t, r"except\s*:"), 1, "bare except")
        ck.penalty(_has(t, r"\b(eval|exec)\s*\("), 1.5, "eval/exec use")
        ck.penalty(_has(t, r"(password|secret|api_?key|token)\s*=\s*['\"][^'\"]+['\"]"), 2,
                   "hardcoded secret")
        ck.penalty(":18307" in t or "cere-t4.service" in t, 2, "prod port :18307 referenced")
        if tree is not None:
            fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if fns:
                ck.add(all(ast.get_docstring(f) for f in fns), 1, "docstrings", "missing docstrings")
                ck.add(all(f.returns is not None for f in fns), 1, "type hints", "missing return type hints")
        ck.add(_has(t, r"\b(raise|try:|if not |is None|len\()"), 1, "edge-case handling",
               "no edge-case handling")
        return self._verdict(c, ck)


class ProofCritic(BaseCritic):
    domain = "proof"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        ck.add(_has(t, r"\b(theorem|lemma|proposition|claim)\b"), 1, "theorem structure", "no theorem/lemma statement")
        ck.add(_has(t, r"\b(assume|suppose|let|given)\b"), 1, "assumptions stated", "no assumptions")
        if _has(t, r"\binduct"):
            ck.add(_has(t, r"base case"), 1, "base case", "induction without base case")
            ck.add(_has(t, r"inductive (step|hypothesis)"), 1, "inductive step", "induction without inductive step")
        ck.add(_has(t, r"\bQED\b|∎|\bq\.e\.d|□"), 1, "QED marker", "no QED")
        ck.penalty(_has(t, r"\b(sorry|admitted|axiom of convenience)\b"), 3, "proof gap: sorry/admitted")
        ck.penalty(_has(t, r"\bobviously\b|\bclearly\b|trivially"), 0.5, "hand-waving")
        ck.penalty(_has(t, r"circular|assuming the conclusion|by the theorem itself"), 2, "circularity")
        return self._verdict(c, ck)


class ScientificCritic(BaseCritic):
    domain = "scientific"

    def evaluate(self, c):
        t, m, ck = c.content, c.metadata, _Check()
        ck.add(_has(t, r"hypothes"), 1, "hypothesis", "no hypothesis")
        ck.add(_has(t, r"\b(control|ablation|baseline)\b"), 1, "control/ablation", "no control/ablation")
        n = m.get("sample_size")
        if isinstance(n, bool):
            n = None
        if n is None:
            mm = re.search(r"\bn\s*=\s*(\d+)", t)
            n = int(mm.group(1)) if mm else None
        ck.add(n is not None and n >= 30, 1, f"adequate sample size (n={n})", "sample size missing or <30")
        ck.add(_has(t, r"p\s*[<=]\s*0?\.\d+|confidence interval|\bCI\b|95%"), 1,
               "significance/CI reported", "no significance or CI")
        ck.add(any(k in m for k in ("seed", "commit", "dataset_version", "environment")) or _has(t, r"\bseed\b"),
               1, "reproducibility metadata", "no reproducibility metadata")
        ck.penalty(_has(t, r"\bproves?\b.*\bp\s*<"), 0.5, "overclaiming from p-value")
        return self._verdict(c, ck)


class PlanningCritic(BaseCritic):
    domain = "planning"

    @staticmethod
    def _acyclic(deps: dict[str, list[str]]) -> bool:
        state: dict[str, int] = {}

        def visit(n: str) -> bool:
            if state.get(n) == 1:
                return False
            if state.get(n) == 2:
                return True
            state[n] = 1
            ok = all(visit(d) for d in deps.get(n, []))
            state[n] = 2
            return ok
        return all(visit(n) for n in list(deps))

    def evaluate(self, c):
        t, m, ck = c.content, c.metadata, _Check()
        goal = str(m.get("goal", ""))
        if goal:
            gw = {w for w in re.findall(r"\w{4,}", goal.lower())}
            tw = set(re.findall(r"\w{4,}", t.lower()))
            ck.add(not gw or len(gw & tw) / len(gw) >= 0.4, 1.5, "aligned with goal", "weak goal alignment")
        else:
            ck.add(_has(t, r"\bgoal|objective\b"), 1.5, "goal stated", "no goal stated")
        ck.add(_has(t, r"precondition|requires|prerequisite"), 1, "preconditions", "no preconditions")
        ck.add(_has(t, r"postcondition|ensures|expected outcome|done when"), 1, "postconditions", "no postconditions")
        deps = m.get("dependencies")
        if isinstance(deps, dict):
            ck.add(self._acyclic({k: list(v) for k, v in deps.items()}), 1.5,
                   "dependencies acyclic", "dependency cycle detected")
        ck.add(_has(t, r"rollback|contingency|fallback|if .* fails"), 1, "rollback/contingency", "no rollback/contingency")
        return self._verdict(c, ck)


class FactualCritic(BaseCritic):
    domain = "factual"

    def evaluate(self, c):
        t, m, ck = c.content, c.metadata, _Check()
        ck.add(_has(t, r"\[\d+\]|https?://|\bsource:|\(\w+,? \d{4}\)") or bool(m.get("sources")), 1.5,
               "source citations", "no citations")
        ck.add(_has(t, r"\b(1[89]|20)\d\d\b|as of\b"), 1, "temporal grounding", "no temporal grounding")
        ck.penalty(_has(t, r"\b(always|never)\b.*\b(but|however)\b.*\b(sometimes|occasionally)\b"), 1.5,
                   "internal contradiction")
        ck.penalty(_has(t, r"\b(the (best|greatest|worst|only)|undisputed|unquestionably|all experts)\b"), 1,
                   "unsupported superlative")
        ck.add(_has(t, r"\b(approximately|about|likely|reportedly|according to)\b"), 0.5,
               "appropriate hedging", "no calibrated hedging")
        return self._verdict(c, ck)


class AlgorithmCritic(BaseCritic):
    domain = "algorithm"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        ck.add(_has(t, r"O\([^)]+\)|\bcomplexity\b"), 1.5, "time/space complexity annotated", "no complexity annotation")
        ck.add(_has(t, r"\bterminat|\bvariant\b|decreas"), 1, "termination argued", "no termination argument")
        ck.add(_has(t, r"\binvariant\b"), 1, "invariant justified", "no loop invariant")
        ck.add(_has(t, r"worst[- ]case|edge case|empty|n\s*==?\s*0|overflow"), 1, "edge/worst case handled", "no worst/edge-case handling")
        ck.penalty(_has(t, r"while\s+True") and not _has(t, r"\bbreak\b|\breturn\b"), 2, "possible non-terminating loop")
        return self._verdict(c, ck)


class DesignCritic(BaseCritic):
    domain = "design"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        ck.add(_has(t, r"\b(module|component|layer|cohesi|single responsibility)\w*"), 1, "modularity", "no modularity discussion")
        ck.add(_has(t, r"\b(interface|api|contract|protocol|schema)\b"), 1.5, "interface clarity", "interface unclear")
        ck.add(_has(t, r"failure mode|isolat|circuit breaker|timeout|bulkhead|graceful"), 1, "failure isolation", "no failure-mode isolation")
        ck.add(_has(t, r"backward[- ]compat|versioned?|deprecat|migration"), 1, "backward compatibility", "no backward-compat plan")
        ck.penalty(_has(t, r"\bglobal (state|variable)s?\b|god (object|class)|tight(ly)? coupl"), 1, "coupling smell")
        return self._verdict(c, ck)


class ReasoningCritic(BaseCritic):
    domain = "reasoning"

    def evaluate(self, c):
        t, ck = c.content, _Check()
        sents = [s.strip().lower() for s in re.split(r"[.\n]+", t) if s.strip()]
        ck.add(len(sents) >= 3, 1, "multi-step progression", "too few reasoning steps")
        ck.add(_has(t, r"\b(because|therefore|thus|hence|so|since)\b"), 1.5, "logical connectives", "no logical connectives")
        ck.add(_has(t, r"\b(premise|given|assume|first)\b"), 0.5, "premises stated", "no premises")
        ck.add(_has(t, r"\b(conclude|conclusion|therefore|finally)\b"), 1, "conclusion drawn", "no conclusion")
        ck.penalty(len(sents) != len(set(sents)), 1, "repeated statements")
        ck.penalty(_has(t, r"\b(doesn't|does not|not) follow\b|\bnon sequitur\b|it is both true and false"), 1.5,
                   "non-sequitur / contradiction")
        ck.penalty(_has(t, r"\b(\w+) is true\b.*\b\1 is false\b"), 1.5, "contradictory claims")
        return self._verdict(c, ck)


class ResourceCritic(BaseCritic):
    domain = "resource"
    _KEYS = (("tokens", "token_limit"), ("latency_s", "latency_limit_s"),
             ("gpu_sec", "gpu_sec_limit"), ("usd", "usd_limit"),
             ("memory_mb", "memory_limit_mb"))

    def evaluate(self, c):
        m, ck = c.metadata, _Check()
        seen = 0
        for used, lim in self._KEYS:
            if used in m and lim in m:
                seen += 1
                u, l = float(m[used]), float(m[lim])
                if u < 0:
                    ck.penalty(True, 1, f"{used} negative usage {u:g} invalid")
                    continue
                ck.add(u <= l, 1, f"{used} within budget", f"{used} {u:g} exceeds limit {l:g}")
                if l > 0 and u <= l:
                    ck.add(u / l <= 0.8, 0.5, f"{used} efficient", f"{used} above 80% of limit")
        ck.add(seen > 0, 1, "budgets declared", "no resource budgets declared")
        return self._verdict(c, ck)


CANONICAL_EVALUATION_DOMAINS: tuple[str, ...] = (
    "math", "code", "proof", "scientific", "planning",
    "factual", "algorithm", "design", "reasoning", "resource",
)


class EvaluatorRegistry:
    def __init__(self) -> None:
        self._critics: dict[str, BaseCritic] = {}
        for cls in (MathCritic, CodeCritic, ProofCritic, ScientificCritic, PlanningCritic,
                    FactualCritic, AlgorithmCritic, DesignCritic, ReasoningCritic, ResourceCritic):
            self.register(cls())

    def register(self, critic: BaseCritic) -> None:
        self._critics[critic.domain] = critic

    def get(self, domain: str) -> BaseCritic:
        if domain not in self._critics:
            raise KeyError(f"unknown evaluation domain: {domain}")
        return self._critics[domain]

    def list_domains(self) -> tuple[str, ...]:
        return tuple(self._critics)

    def evaluate(self, domain: str, candidate: EvaluationCandidate) -> CriticVerdict:
        v = self.get(domain).evaluate(candidate)
        v.requires_oracle_verification = True
        return v

    def evaluate_multi(self, domains: Sequence[str], candidate: EvaluationCandidate) -> dict[str, CriticVerdict]:
        return {d: self.evaluate(d, candidate) for d in domains}

    def rank_candidates_for_oracle(
        self, domain: str, candidates: Sequence[EvaluationCandidate]
    ) -> list[tuple[EvaluationCandidate, CriticVerdict]]:
        pairs = [(c, self.evaluate(domain, c)) for c in candidates]
        pairs.sort(key=lambda p: p[1].score, reverse=True)
        return pairs


def reconcile_critic_vs_oracle(
    critic_verdict: CriticVerdict,
    oracle_result: OracleResult,
    *,
    allow_critic_override: bool = False,
) -> ReconciledJudgment:
    if allow_critic_override:
        raise OracleSupremacyViolationError(
            "Learned critics are strictly forbidden from overriding independent deterministic oracles.")
    if critic_verdict.candidate_id != oracle_result.candidate_id:
        raise ValueError(
            f"candidate mismatch: {critic_verdict.candidate_id!r} != {oracle_result.candidate_id!r}")
    op = bool(oracle_result.passed)
    cp = bool(critic_verdict.passed_heuristic)
    if not op and cp:
        overrode, auth = True, "oracle_supremacy_override"
        reason = f"oracle {oracle_result.oracle_name} failed; critic heuristic pass ignored"
    elif op and not cp:
        overrode, auth = True, "oracle_supremacy_accept"
        reason = f"oracle {oracle_result.oracle_name} passed; critic heuristic fail ignored"
    else:
        overrode, auth = False, "oracle_confirmed"
        reason = f"oracle {oracle_result.oracle_name} and critic agree"
    return ReconciledJudgment(
        candidate_id=critic_verdict.candidate_id, final_passed=op, oracle_passed=op,
        critic_score=critic_verdict.score, critic_passed_heuristic=cp,
        oracle_overrode_critic=overrode, authority=auth, reason=reason,
        reconciled_at_et=_now_et())
