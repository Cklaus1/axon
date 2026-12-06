"""cere/intuition — Intuition & Learned Heuristics.

Core axiom: intuition proposes where to look; mathematics/verifiers
determine correctness. Nothing here certifies anything.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    from . import spine as _spine  # type: ignore[import-not-found]
except ImportError:
    _spine = None

_ET = ZoneInfo("America/New_York")
_ORACLE_MSG = ("Intuition proposals MUST have verified_by_oracle=False; "
               "only deterministic oracles certify correctness.")


def _now_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


@dataclass
class BugCandidate:
    candidate_id: str
    location: str
    snippet: str = ""
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class RankedCandidate:
    candidate_id: str
    category: str
    score: float
    prior_probability: float
    rationale: str
    feature_contributions: dict[str, float] = field(default_factory=dict)
    verified_by_oracle: bool = False
    proposed_at_et: str = field(default_factory=_now_et)

    def __post_init__(self) -> None:
        if self.verified_by_oracle is not False:
            raise ValueError(_ORACLE_MSG)


@dataclass
class PrunedCandidateSet:
    kept: list[RankedCandidate]
    dropped_ids: list[str]
    dropped_count: int
    requested_k: int
    min_recall_floor: float
    recall_mass_retained: float
    floor_expanded_k: bool
    verified_by_oracle: bool = False
    pruned_at_et: str = field(default_factory=_now_et)

    def __post_init__(self) -> None:
        if self.verified_by_oracle is not False:
            raise ValueError(_ORACLE_MSG)


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 700)))
    e = math.exp(max(z, -700))
    return e / (1.0 + e)


class CandidateValueFunction:
    def __init__(self, weights: dict[str, float] | None = None,
                 bias: float = 0.0, l2_reg: float = 1e-3) -> None:
        self.weights: dict[str, float] = dict(weights or {})
        self.bias = float(bias)
        self.l2_reg = float(l2_reg)

    def _z(self, f: Mapping[str, float]) -> float:
        return self.bias + sum(self.weights.get(k, 0.0) * float(v) for k, v in f.items())

    def score(self, features: Mapping[str, float]) -> float:
        return _sigmoid(self._z(features))

    def explain(self, features: Mapping[str, float]) -> dict[str, float]:
        return {k: self.weights.get(k, 0.0) * float(v) for k, v in features.items()}

    @staticmethod
    def _loss(p: float, y: float) -> float:
        p = min(max(p, 1e-12), 1 - 1e-12)
        return -(y * math.log(p) + (1 - y) * math.log(1 - p))

    def update(self, features: Mapping[str, float], label: float, lr: float = 0.15) -> float:
        p = self.score(features)
        err = p - float(label)
        for k, v in features.items():
            w = self.weights.get(k, 0.0)
            self.weights[k] = w - lr * (err * float(v) + self.l2_reg * w)
        self.bias -= lr * err
        return self._loss(self.score(features), float(label))

    def fit(self, examples: Sequence[Mapping[str, float]], labels: Sequence[float],
            lr: float = 0.2, epochs: int = 60) -> list[float]:
        if len(examples) != len(labels):
            raise ValueError("examples and labels length mismatch")
        if not examples:
            return []
        names = sorted({k for e in examples for k in e} | set(self.weights))
        X = np.array([[float(e.get(n, 0.0)) for n in names] for e in examples])
        y = np.array(labels, dtype=float)
        w = np.array([self.weights.get(n, 0.0) for n in names])
        b = self.bias
        hist: list[float] = []
        for _ in range(epochs):
            z = np.clip(X @ w + b, -500, 500)
            p = 1.0 / (1.0 + np.exp(-z))
            pc = np.clip(p, 1e-12, 1 - 1e-12)
            loss = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
                         + 0.5 * self.l2_reg * float(w @ w))
            hist.append(loss)
            err = p - y
            w = w - lr * (X.T @ err / len(y) + self.l2_reg * w)
            b -= lr * float(err.mean())
        self.weights = {n: float(v) for n, v in zip(names, w)}
        self.bias = float(b)
        return hist


BUG_FAMILIES = ("race_condition", "off_by_one", "overflow", "injection", "invariant_violation")
ALGORITHM_FAMILIES = ("dynamic_programming", "graph_shortest_path", "greedy",
                      "divide_and_conquer", "smt_backtracking",
                      "numerical_linear_algebra", "streaming_probabilistic")
PROOF_STRATEGIES = ("induction", "contradiction", "direct_algebraic", "case_split",
                    "invariant_monovariant", "combinatorial_pigeonhole",
                    "smt_decision_procedure")

_PATTERNS: dict[str, dict[str, str]] = {
    "race_condition": {
        "pat_thread": r"\b(thread|spawn|async|goroutine|pthread)\w*",
        "pat_shared_state": r"\b(global|static|shared|self\.\w+\s*[+\-]?=)",
        "pat_no_lock": r"\b(?!lock|mutex)\w*(counter|cache|state)\b",
        "pat_check_then_act": r"\bif\b.*\b(exists|is_none|None|in)\b",
        "pat_synchronized": r"\b(lock|mutex|atomic|rlock)\w*",
    },
    "off_by_one": {
        "pat_loop_bound": r"(<=|>=|range\(.*(len|n)\b.*[+-]\s*1)",
        "pat_index_arith": r"\[[^\]]*[+-]\s*1\s*\]",
        "pat_len_index": r"\[\s*len\(",
        "pat_slice": r":\s*\w+\s*[+-]\s*1\b",
    },
    "overflow": {
        "pat_int_cast": r"\b(int32|uint8|u8|i32|u16|i16|as\s+(u|i)\d+|\(int\))",
        "pat_mul": r"\w+\s*\*\s*\w+",
        "pat_shift": r"<<",
        "pat_unchecked": r"\b(wrapping|unchecked|unsafe)\w*",
    },
    "injection": {
        "pat_sql": r"\b(SELECT|INSERT|UPDATE|DELETE)\b",
        "pat_concat_fmt": r"(\+\s*\w+|%s|\.format\(|f\")",
        "pat_exec": r"\b(exec|eval|system|popen|subprocess|shell=True)\b",
        "pat_user_input": r"\b(request|input|argv|params|user)\w*",
    },
    "invariant_violation": {
        "pat_assert": r"\b(assert|invariant|require|ensure|debug_assert)\b",
        "pat_mutation": r"\b(\w+\s*(\+=|-=|\*=)|append|pop|remove|insert)\b",
        "pat_sorted": r"\b(sorted|sort|heap|balanced|monotonic)\w*",
        "pat_null_state": r"\b(None|null|nullptr|NaN)\b",
    },
}
_DOMAIN_FEATURES: dict[str, tuple[str, ...]] = {
    "dynamic_programming": ("overlapping_subproblems", "optimal_substructure"),
    "graph_shortest_path": ("weighted_graph", "shortest_path"),
    "greedy": ("greedy_choice", "matroid"),
    "divide_and_conquer": ("subproblem_independence", "recursive_split"),
    "smt_backtracking": ("boolean_constraints", "sat_clauses"),
    "numerical_linear_algebra": ("matrix_condition", "eigenvalues"),
    "streaming_probabilistic": ("unbounded_stream", "sublinear_memory"),
    "induction": ("natural_number_param", "recursive_def"),
    "contradiction": ("negation_simplifies", "irrationality"),
    "direct_algebraic": ("polynomial_identity", "closed_form"),
    "case_split": ("finite_branching", "parity"),
    "invariant_monovariant": ("state_transition", "termination"),
    "combinatorial_pigeonhole": ("cardinality_bound", "counting"),
    "smt_decision_procedure": ("linear_arithmetic", "bitvector"),
}
_FAM_BIAS = {f: -1.0 for f in BUG_FAMILIES}


def _normalize(scores: Sequence[float]) -> list[float]:
    t = float(sum(scores))
    if t <= 0:
        return [1.0 / len(scores)] * len(scores) if scores else []
    return [s / t for s in scores]


class HeuristicPrioritizer:
    def __init__(self, bug_value_fns: dict[str, CandidateValueFunction] | None = None) -> None:
        self.bug_value_fns: dict[str, CandidateValueFunction] = {}
        for fam in BUG_FAMILIES:
            if bug_value_fns and fam in bug_value_fns:
                self.bug_value_fns[fam] = bug_value_fns[fam]
            else:
                w = {k: 1.2 for k in _PATTERNS[fam]}
                if "pat_synchronized" in w:
                    w["pat_synchronized"] = -1.5
                self.bug_value_fns[fam] = CandidateValueFunction(w, _FAM_BIAS[fam])
        self.algo_fn = CandidateValueFunction()
        self.proof_fn = CandidateValueFunction()

    @staticmethod
    def extract_features(family: str, cand: BugCandidate) -> dict[str, float]:
        text = cand.snippet or ""
        feats: dict[str, float] = {}
        for name, pat in _PATTERNS[family].items():
            n = len(re.findall(pat, text, flags=re.I))
            feats[name] = min(1.0, n / 2.0)
        for k, v in cand.features.items():
            if k.startswith(family + ":"):
                feats[k.split(":", 1)[1]] = float(v)
        return feats

    def prioritize_bug_locations(self, candidates: Sequence[BugCandidate]) -> list[RankedCandidate]:
        raw: list[tuple[BugCandidate, str, float, dict[str, float]]] = []
        for c in candidates:
            best = (-1.0, BUG_FAMILIES[0], {})
            for fam in BUG_FAMILIES:
                f = self.extract_features(fam, c)
                s = self.bug_value_fns[fam].score(f)
                if s > best[0]:
                    best = (s, fam, self.bug_value_fns[fam].explain(f))
            raw.append((c, best[1], best[0], best[2]))
        probs = _normalize([r[2] for r in raw])
        out = []
        for (c, fam, s, contrib), p in zip(raw, probs):
            top = sorted(contrib.items(), key=lambda kv: -kv[1])[:2]
            why = ", ".join(f"{k}={v:.2f}" for k, v in top if v > 0) or "weak signals"
            out.append(RankedCandidate(
                c.candidate_id, fam, s, p,
                f"Look at {c.location}: likely {fam} ({why}); unverified, needs oracle.",
                contrib, False))
        out.sort(key=lambda r: -r.score)
        return out

    def _rank_named(self, names: Sequence[str], feats: Mapping[str, float],
                    fn: CandidateValueFunction, kind: str) -> list[RankedCandidate]:
        raw = []
        for n in names:
            f = {k.split(":", 1)[1]: float(v) for k, v in feats.items()
                 if k.startswith(n + ":")}
            f.update({k: float(v) for k, v in feats.items() if ":" not in k})
            hint = {k: v for k, v in f.items()}
            local = {f"{n}:{k}": v for k, v in hint.items()}
            local[f"{n}:prior"] = 1.0
            raw.append((n, fn.score(local), fn.explain(local)))
        # deterministic prior: explicit "<name>:*" features raise the score
        scored = []
        for n, s, contrib in raw:
            direct = sum(float(v) for k, v in feats.items() if k.startswith(n + ":"))
            direct += sum(float(feats[k]) for k in _DOMAIN_FEATURES.get(n, ()) if k in feats)
            z = math.log(max(s, 1e-9) / max(1 - s, 1e-9)) + direct
            scored.append((n, _sigmoid(z), contrib, direct))
        probs = _normalize([s[1] for s in scored])
        out = [RankedCandidate(n, kind, s, p,
                               f"{kind} '{n}' suggested (direct signal {d:.2f}); unverified.",
                               contrib, False)
               for (n, s, contrib, d), p in zip(scored, probs)]
        out.sort(key=lambda r: -r.score)
        return out

    def select_algorithm_family(self, problem_features: Mapping[str, float]) -> list[RankedCandidate]:
        return self._rank_named(ALGORITHM_FAMILIES, problem_features, self.algo_fn, "algorithm_family")

    def rank_proof_strategies(self, goal_features: Mapping[str, float]) -> list[RankedCandidate]:
        return self._rank_named(PROOF_STRATEGIES, goal_features, self.proof_fn, "proof_strategy")

    def prune_top_k_candidates(self, candidates: Sequence[RankedCandidate], k: int,
                               min_recall_floor: float = 0.85) -> PrunedCandidateSet:
        if not (0.0 <= min_recall_floor <= 1.0):
            raise ValueError("min_recall_floor must be in [0, 1]")
        if any(c.verified_by_oracle is not False for c in candidates):
            raise ValueError(_ORACLE_MSG)
        ordered = sorted(candidates, key=lambda c: -c.score)
        n = len(ordered)
        k = max(0, int(k))
        total = float(sum(max(c.score, 0.0) for c in ordered))
        masses = ([max(c.score, 0.0) / total for c in ordered] if total > 0
                  else [1.0 / n] * n if n else [])
        take = min(k, n)
        while take < n and sum(masses[:take]) < min_recall_floor - 1e-12:
            take += 1
        kept = ordered[:take]
        dropped = ordered[take:]
        return PrunedCandidateSet(
            kept=kept, dropped_ids=[c.candidate_id for c in dropped],
            dropped_count=len(dropped), requested_k=k,
            min_recall_floor=min_recall_floor,
            recall_mass_retained=float(sum(masses[:take])),
            floor_expanded_k=take > min(k, n), verified_by_oracle=False)
