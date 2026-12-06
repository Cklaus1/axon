"""``cere/learning`` - function-vector learning and few-shot rule induction.

Two capabilities, both fail-closed and deterministic:

1. **Function vectors** (after Todd et al., ICLR 2024): find the attention heads
   whose few-shot activations causally encode a task, average their mean
   activation deltas into one compact task vector ``v_task`` and inject it
   (``h' = h + alpha * v_task``) into zero-shot contexts.
2. **Few-shot rule induction**: a structured hypothesis-space search over invented
   binary symbolic operators, using ONLY the supplied demonstrations, plus
   corrective-feedback adaptation measured on held-out examples.

The module is standalone: ``spine`` is imported lazily and every report can be
turned into a plain JSON-safe payload with :func:`to_spine_payload`. All
timestamps are Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional: composes once the spine module lands
    from . import spine as _spine
except ImportError:  # pragma: no cover - exercised via standalone import
    _spine = None

SUBSYSTEM_NAME = "cere/learning"
SCHEMA_VERSION = 1
ET_ZONE = ZoneInfo("America/New_York")
_EPS = 1e-12
_SNR_CAP = 1e6


def et_now_iso() -> str:
    """Current Eastern Time as ISO-8601 with its numeric offset."""
    return datetime.now(ET_ZONE).replace(microsecond=0).isoformat()


def spine_available() -> bool:
    return _spine is not None


# ---------------------------------------------------------------------------
# Function vectors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadCausalScore:
    layer: int
    head: int
    indirect_effect: float
    signal_to_noise: float
    cosine_consistency: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": int(self.layer),
            "head": int(self.head),
            "indirect_effect": float(self.indirect_effect),
            "signal_to_noise": float(self.signal_to_noise),
            "cosine_consistency": float(self.cosine_consistency),
        }


@dataclass
class FunctionVectorAsset:
    task_name: str
    vector: np.ndarray
    top_heads: list[HeadCausalScore]
    n_layers: int
    n_heads: int
    d_head: int
    alpha_default: float
    extraction_metadata: dict[str, Any]
    created_at_et: str

    def __post_init__(self) -> None:
        vec = np.asarray(self.vector, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != self.d_head:
            raise ValueError(f"vector must have shape ({self.d_head},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("vector must be finite")
        if not math.isfinite(float(self.alpha_default)):
            raise ValueError("alpha_default must be finite")
        self.vector = vec

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.vector))

    def sha256_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.task_name.encode("utf-8"))
        h.update(np.ascontiguousarray(self.vector, dtype="<f8").tobytes())
        for hd in self.top_heads:
            h.update(f"|{hd.layer}:{hd.head}".encode("ascii"))
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "vector": [float(x) for x in self.vector],
            "norm": self.norm,
            "top_heads": [h.to_dict() for h in self.top_heads],
            "n_layers": int(self.n_layers),
            "n_heads": int(self.n_heads),
            "d_head": int(self.d_head),
            "alpha_default": float(self.alpha_default),
            "extraction_metadata": _json_safe(self.extraction_metadata),
            "sha256": self.sha256_fingerprint(),
            "created_at_et": self.created_at_et,
        }


@dataclass(frozen=True)
class SteeringEvaluation:
    task_name: str
    alpha: float
    zero_shot_accuracy: float
    steered_accuracy: float
    zero_shot_transfer_lift: float
    ooc_baseline_accuracy: float
    ooc_steered_accuracy: float
    ooc_generalization_lift: float
    mean_cosine_alignment: float
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in self.__dict__.items()}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite float is not JSON-safe")
    return obj


def _as_finite(arr: Any, name: str, ndim: int | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array")
    a = a.astype(np.float64, copy=False)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got {a.ndim}-D")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < _EPS or nb < _EPS:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


InterventionFn = Callable[[int, int, np.ndarray, np.ndarray], Any]


class FunctionVectorExtractor:
    """Extract, inject and evaluate function vectors."""

    # -- validation ---------------------------------------------------------
    @staticmethod
    def _validate_pair(few: Any, zero: Any) -> tuple[np.ndarray, np.ndarray]:
        f = _as_finite(few, "few_shot_acts", 4)
        z = _as_finite(zero, "zero_shot_acts", 4)
        if f.shape != z.shape:
            raise ValueError(f"shape mismatch: few_shot {f.shape} vs zero_shot {z.shape}")
        if min(f.shape) < 1:
            raise ValueError("activation arrays must be non-empty in every dimension")
        return f, z

    @staticmethod
    def _outcome_weights(task_outcomes: Any, n: int) -> tuple[np.ndarray, bool]:
        if task_outcomes is None:
            return np.full(n, 1.0 / n), False
        o = _as_finite(task_outcomes, "task_outcomes", 1)
        if o.shape[0] != n:
            raise ValueError(f"task_outcomes length {o.shape[0]} != n_examples {n}")
        w = np.clip(o, 0.0, None)
        s = float(w.sum())
        if s <= 0.0:
            return np.full(n, 1.0 / n), False
        return w / s, True

    # -- causal scoring -----------------------------------------------------
    def compute_head_causal_effects(
        self,
        few_shot_acts: Any,
        zero_shot_acts: Any,
        task_outcomes: Any = None,
        intervention_fn: InterventionFn | None = None,
    ) -> list[HeadCausalScore]:
        few, zero = self._validate_pair(few_shot_acts, zero_shot_acts)
        n, n_layers, n_heads, _ = few.shape
        weights, _ = self._outcome_weights(task_outcomes, n)
        delta = few - zero
        scores: list[HeadCausalScore] = []
        for layer in range(n_layers):
            for head in range(n_heads):
                d = delta[:, layer, head, :]
                mean_delta = weights @ d
                magnitude = float(np.linalg.norm(mean_delta))
                resid = d - mean_delta
                noise = float(np.sqrt(np.sum(weights * np.sum(resid * resid, axis=1))))
                snr = min(magnitude / (noise + _EPS), _SNR_CAP)
                consistency = self._cosine_consistency(d, weights)
                if intervention_fn is None:
                    cie = magnitude * max(consistency, 0.0) * snr / (1.0 + snr)
                else:
                    raw = np.asarray(
                        intervention_fn(layer, head, few[:, layer, head, :].copy(), zero[:, layer, head, :].copy()),
                        dtype=np.float64,
                    )
                    if not np.all(np.isfinite(raw)):
                        raise ValueError("intervention_fn returned a non-finite effect")
                    if raw.ndim > 1 or (raw.ndim == 1 and raw.shape[0] != n):
                        raise ValueError("intervention_fn must return a scalar or per-example vector")
                    cie = float(raw.mean())
                    if raw.ndim == 1 and n > 1:
                        snr = min(abs(cie) / (float(raw.std()) + _EPS), _SNR_CAP)
                scores.append(
                    HeadCausalScore(layer, head, float(cie), float(snr), float(consistency))
                )
        return scores

    @staticmethod
    def _cosine_consistency(d: np.ndarray, weights: np.ndarray) -> float:
        """Weighted mean pairwise cosine between per-example deltas."""
        norms = np.linalg.norm(d, axis=1)
        keep = (norms > _EPS) & (weights > 0)
        m = int(keep.sum())
        if m == 0:
            return 0.0
        if m == 1:
            return 1.0 if d.shape[0] == 1 else 0.0
        w = weights[keep] / weights[keep].sum()
        unit = d[keep] / norms[keep, None]
        s = (w[:, None] * unit).sum(axis=0)
        sq = float(np.sum(w * w))
        denom = 1.0 - sq
        if denom <= _EPS:  # one example holds ~all the weight: no pairwise evidence
            return 0.0
        return float(np.clip((float(s @ s) - sq) / denom, -1.0, 1.0))

    # -- extraction ---------------------------------------------------------
    def extract(
        self,
        task_name: str,
        few_shot_acts: Any,
        zero_shot_acts: Any,
        top_k: int = 5,
        task_outcomes: Any = None,
        intervention_fn: InterventionFn | None = None,
        alpha_default: float = 1.0,
    ) -> FunctionVectorAsset:
        if not task_name:
            raise ValueError("task_name must be non-empty")
        if not math.isfinite(float(alpha_default)):
            raise ValueError("alpha_default must be finite")
        few, zero = self._validate_pair(few_shot_acts, zero_shot_acts)
        n, n_layers, n_heads, d_head = few.shape
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or not 1 <= top_k <= n_layers * n_heads:
            raise ValueError(f"top_k must be in [1, {n_layers * n_heads}]")
        scores = self.compute_head_causal_effects(few, zero, task_outcomes, intervention_fn)
        ranked = sorted(scores, key=lambda s: (-s.indirect_effect, s.layer, s.head))[: int(top_k)]
        delta = few - zero
        head_means = np.stack([delta[:, s.layer, s.head, :].mean(axis=0) for s in ranked])
        w = np.clip(np.array([s.indirect_effect for s in ranked]), 0.0, None)
        weighted = float(w.sum()) > 0.0
        vec = (w[:, None] * head_means).sum(axis=0) / w.sum() if weighted else head_means.mean(axis=0)
        _, outcome_weighted = self._outcome_weights(task_outcomes, n)
        meta = {
            "n_examples": int(n),
            "top_k": int(top_k),
            "method": "causal_intervention" if intervention_fn is not None else "analytical_cie",
            "outcome_weighted": bool(outcome_weighted),
            "cie_weighted_average": bool(weighted),
        }
        return FunctionVectorAsset(
            task_name=task_name,
            vector=vec,
            top_heads=ranked,
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            d_head=int(d_head),
            alpha_default=float(alpha_default),
            extraction_metadata=meta,
            created_at_et=et_now_iso(),
        )

    # -- injection / evaluation --------------------------------------------
    @staticmethod
    def _resolve_alpha(fv: FunctionVectorAsset, alpha: float | None) -> float:
        a = fv.alpha_default if alpha is None else alpha
        a = float(a)
        if not math.isfinite(a):
            raise ValueError("alpha must be finite")
        return a

    def inject(self, hidden_states: Any, fv_asset: FunctionVectorAsset, alpha: float | None = None) -> np.ndarray:
        h = _as_finite(hidden_states, "hidden_states")
        if h.ndim < 1 or h.shape[-1] != fv_asset.d_head:
            raise ValueError(f"hidden_states last dim must be d_head={fv_asset.d_head}, got shape {h.shape}")
        a = self._resolve_alpha(fv_asset, alpha)
        return h + a * fv_asset.vector

    @staticmethod
    def _accuracy(readout_fn: Callable[[np.ndarray], Any], states: np.ndarray, targets: np.ndarray) -> float:
        pred = np.asarray(readout_fn(states))
        if pred.shape != targets.shape:
            raise ValueError(f"readout_fn output shape {pred.shape} != targets shape {targets.shape}")
        return float(np.mean(pred == targets))

    def evaluate_transfer(
        self,
        fv_asset: FunctionVectorAsset,
        zero_shot_states: Any,
        zero_shot_targets: Any,
        readout_fn: Callable[[np.ndarray], Any],
        alpha: float | None = None,
        ooc_states: Any = None,
        ooc_targets: Any = None,
    ) -> SteeringEvaluation:
        a = self._resolve_alpha(fv_asset, alpha)
        states = _as_finite(zero_shot_states, "zero_shot_states", 2)
        targets = np.asarray(zero_shot_targets)
        if targets.ndim != 1 or targets.shape[0] != states.shape[0]:
            raise ValueError("zero_shot_targets must be 1-D with one target per state")
        if (ooc_states is None) != (ooc_targets is None):
            raise ValueError("ooc_states and ooc_targets must be provided together")
        steered = self.inject(states, fv_asset, a)
        zs_acc = self._accuracy(readout_fn, states, targets)
        st_acc = self._accuracy(readout_fn, steered, targets)
        cos_vals = [_cos(row, fv_asset.vector) for row in steered]
        if ooc_states is None:
            # out-of-context not evaluated: reported as 0.0 / 0.0 / 0.0
            ooc_base = ooc_steer = 0.0
        else:
            o = _as_finite(ooc_states, "ooc_states", 2)
            ot = np.asarray(ooc_targets)
            if ot.ndim != 1 or ot.shape[0] != o.shape[0]:
                raise ValueError("ooc_targets must be 1-D with one target per ooc state")
            ooc_base = self._accuracy(readout_fn, o, ot)
            ooc_steer = self._accuracy(readout_fn, self.inject(o, fv_asset, a), ot)
        return SteeringEvaluation(
            task_name=fv_asset.task_name,
            alpha=a,
            zero_shot_accuracy=zs_acc,
            steered_accuracy=st_acc,
            zero_shot_transfer_lift=st_acc - zs_acc,
            ooc_baseline_accuracy=ooc_base,
            ooc_steered_accuracy=ooc_steer,
            ooc_generalization_lift=ooc_steer - ooc_base,
            mean_cosine_alignment=float(np.mean(cos_vals)),
            evaluated_at_et=et_now_iso(),
        )


# ---------------------------------------------------------------------------
# Few-shot rule induction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolicExample:
    inputs: tuple[int, ...]
    output: int


@dataclass
class SymbolicRuleTask:
    task_id: str
    name: str
    description: str
    rule_fn: Callable[[tuple[int, ...]], int]
    train_pool: list[SymbolicExample]
    test_examples: list[SymbolicExample]
    rule_family: str


@dataclass
class InducedRule:
    expression: str
    family: str
    params: dict[str, Any]
    train_accuracy: float
    exact_match_train: bool
    complexity: int
    evaluate_fn: Callable[[tuple[int, ...]], int]


@dataclass(frozen=True)
class FewShotCurvePoint:
    k: int
    accuracy: float
    exact_rule_found: bool
    induced_expression: str


@dataclass(frozen=True)
class FeedbackAdaptationResult:
    task_id: str
    initial_accuracy: float
    post_feedback_accuracy: float
    delta_after_feedback: float
    corrections_applied: int
    initial_rule: str
    adapted_rule: str
    evaluated_at_et: str


@dataclass
class AdaptationBenchmarkReport:
    k_values: list[int]
    mean_accuracy_by_k: dict[int, float]
    monotonic_gain_0_to_max: float
    mean_feedback_delta: float
    task_results: list[dict[str, Any]]
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_values": [int(k) for k in self.k_values],
            "mean_accuracy_by_k": {str(k): float(v) for k, v in self.mean_accuracy_by_k.items()},
            "monotonic_gain_0_to_max": float(self.monotonic_gain_0_to_max),
            "mean_feedback_delta": float(self.mean_feedback_delta),
            "task_results": _json_safe(self.task_results),
            "evaluated_at_et": self.evaluated_at_et,
        }


def _affine_mod(p: tuple, x: int, y: int) -> int:
    a, b, c, m = p
    return (a * x + b * y + c) % m


def _bilinear_shift(p: tuple, x: int, y: int) -> int:
    a, b, d, c = p
    return a * x + b * y + d * (x * y) + c


def _xor_affine_mod(p: tuple, x: int, y: int) -> int:
    a, b, c, m = p
    return ((a * x) ^ (b * y + c)) % m


def _parity_gated(p: tuple, x: int, y: int) -> int:
    a, b, c, d = p
    return (a * x + b * y) if (x % 2 == 0) else (c * x + d * y)


def _quad_diff_mod(p: tuple, x: int, y: int) -> int:
    a, b, c, m = p
    return ((x - y) ** 2 * a + b * x + c) % m


_FAMILY_FNS: dict[str, Callable[[tuple, int, int], int]] = {
    "affine_mod": _affine_mod,
    "bilinear_shift": _bilinear_shift,
    "xor_affine_mod": _xor_affine_mod,
    "parity_gated": _parity_gated,
    "quad_diff_mod": _quad_diff_mod,
}
_FAMILY_KEYS: dict[str, tuple[str, ...]] = {
    "affine_mod": ("a", "b", "c", "m"),
    "bilinear_shift": ("a", "b", "d", "c"),
    "xor_affine_mod": ("a", "b", "c", "m"),
    "parity_gated": ("a", "b", "c", "d"),
    "quad_diff_mod": ("a", "b", "c", "m"),
}
_FAMILY_BASE_COMPLEXITY = {
    "affine_mod": 2,
    "bilinear_shift": 3,
    "xor_affine_mod": 4,
    "parity_gated": 4,
    "quad_diff_mod": 4,
}
FAMILIES = tuple(_FAMILY_FNS)


def _grid(family: str) -> list[tuple]:
    r = range
    if family == "affine_mod":
        return [(a, b, c, m) for a in r(7) for b in r(7) for c in r(10) for m in (5, 7, 10, 11, 13)]
    if family == "bilinear_shift":
        return [(a, b, d, c) for a in r(-3, 4) for b in r(-3, 4) for d in r(-3, 4) for c in r(-5, 6)]
    if family == "xor_affine_mod":
        return [(a, b, c, m) for a in r(1, 6) for b in r(6) for c in r(8) for m in (7, 10, 11, 13, 16)]
    if family == "parity_gated":
        return [(a, b, c, d) for a in r(-3, 4) for b in r(-3, 4) for c in r(-3, 4) for d in r(-3, 4)]
    if family == "quad_diff_mod":
        return [(a, b, c, m) for a in r(1, 5) for b in r(5) for c in r(7) for m in (7, 10, 11, 13)]
    raise ValueError(f"unknown family {family!r}")


def _expression(family: str, p: tuple) -> str:
    q = dict(zip(_FAMILY_KEYS[family], p))
    if family == "affine_mod":
        return f"({q['a']}*x + {q['b']}*y + {q['c']}) % {q['m']}"
    if family == "bilinear_shift":
        return f"{q['a']}*x + {q['b']}*y + {q['d']}*(x*y) + {q['c']}"
    if family == "xor_affine_mod":
        return f"(({q['a']}*x) ^ ({q['b']}*y + {q['c']})) % {q['m']}"
    if family == "parity_gated":
        return f"({q['a']}*x + {q['b']}*y) if x even else ({q['c']}*x + {q['d']}*y)"
    return f"((x - y)**2 * {q['a']} + {q['b']}*x + {q['c']}) % {q['m']}"


def _check_inputs(inputs: Sequence[int]) -> tuple[int, int]:
    if len(inputs) != 2 or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in inputs):
        raise ValueError(f"binary operator needs exactly two integer inputs, got {inputs!r}")
    return int(inputs[0]), int(inputs[1])


def _make_rule(family: str, p: tuple, demos: Sequence[SymbolicExample]) -> InducedRule:
    fn = _FAMILY_FNS[family]

    def evaluate(inputs: tuple[int, ...]) -> int:
        x, y = _check_inputs(inputs)
        return int(fn(p, x, y))

    hits = sum(1 for d in demos if evaluate(d.inputs) == d.output)
    acc = hits / len(demos) if demos else 0.0
    return InducedRule(
        expression=_expression(family, p),
        family=family,
        params=dict(zip(_FAMILY_KEYS[family], p)),
        train_accuracy=acc,
        exact_match_train=bool(demos) and hits == len(demos),
        complexity=_complexity(family, p),
        evaluate_fn=evaluate,
    )


def _complexity(family: str, p: tuple) -> int:
    keys = _FAMILY_KEYS[family]  # the modulus is a scale, not description length
    return _FAMILY_BASE_COMPLEXITY[family] + sum(abs(v) for k, v in zip(keys, p) if k != "m")


_BASELINE_MOD = 10**9  # large modulus: the baseline is an identity on small operands


def _baseline_params(family: str) -> tuple:
    """Default 0-shot parameters: pass the first operand through where the family allows it."""
    if family == "bilinear_shift":
        return (1, 0, 0, 0)
    if family == "affine_mod":
        return (1, 0, 0, _BASELINE_MOD)
    if family == "xor_affine_mod":
        return (1, 0, 0, _BASELINE_MOD)
    if family == "parity_gated":
        return (1, 0, 1, 0)
    if family == "quad_diff_mod":
        return (0, 1, 0, _BASELINE_MOD)
    raise ValueError(f"unknown family {family!r}")


_CANDIDATES: dict[str, list[tuple]] = {}


def _candidates(family: str) -> list[tuple]:
    if family not in _CANDIDATES:
        _CANDIDATES[family] = _grid(family)
    return _CANDIDATES[family]


def _validate_examples(examples: Sequence[SymbolicExample], name: str) -> None:
    for e in examples:
        _check_inputs(e.inputs)
        if not isinstance(e.output, (int, np.integer)) or isinstance(e.output, bool):
            raise ValueError(f"{name}: output must be an int, got {e.output!r}")


def rule_accuracy(rule: InducedRule, examples: Sequence[SymbolicExample]) -> float:
    if not examples:
        raise ValueError("cannot score a rule on zero examples")
    return sum(1 for e in examples if rule.evaluate_fn(e.inputs) == e.output) / len(examples)


class RuleInductionEngine:
    """Hypothesis-space search over invented binary operators (demos only)."""

    def induce(
        self,
        demos: Sequence[SymbolicExample],
        allowed_families: Sequence[str] | None = None,
    ) -> InducedRule:
        _validate_examples(demos, "demos")
        fams = tuple(allowed_families) if allowed_families is not None else FAMILIES
        if not fams:
            raise ValueError("allowed_families must be non-empty")
        for f in fams:
            if f not in _FAMILY_FNS:
                raise ValueError(f"unknown family {f!r}")
        if not demos:
            # 0-shot: baseline default rule from the first allowed family
            return _make_rule(fams[0], _baseline_params(fams[0]), demos)
        pts = [(d.inputs[0], d.inputs[1], d.output) for d in demos]
        best_key: tuple | None = None
        best: tuple[str, tuple] | None = None
        for family in fams:
            fn = _FAMILY_FNS[family]
            for p in _candidates(family):
                hits = 0
                for x, y, out in pts:
                    if fn(p, x, y) == out:
                        hits += 1
                key = (-hits, _complexity(family, p))
                if best_key is None or key < best_key:
                    best_key, best = key, (family, p)
        assert best is not None
        return _make_rule(best[0], best[1], demos)

    def adapt_with_feedback(
        self,
        task: SymbolicRuleTask,
        initial_rule: InducedRule,
        demos: Sequence[SymbolicExample],
        feedback_example: SymbolicExample | None = None,
        family_hint: str | None = None,
    ) -> FeedbackAdaptationResult:
        if not task.test_examples:
            raise ValueError("task needs held-out test_examples")
        if family_hint is not None and family_hint not in _FAMILY_FNS:
            raise ValueError(f"unknown family_hint {family_hint!r}")
        _validate_examples(demos, "demos")
        counter = feedback_example
        if counter is None:
            counter = next(
                (
                    e
                    for e in task.train_pool
                    if e not in demos and initial_rule.evaluate_fn(e.inputs) != e.output
                ),
                None,
            )
        else:
            _validate_examples([counter], "feedback_example")
        new_demos = list(demos)
        corrections = 0
        if counter is not None and counter not in new_demos:
            new_demos.append(counter)
            corrections = 1
        adapted = self.induce(new_demos, [family_hint] if family_hint else None)
        if family_hint and not adapted.exact_match_train:
            fallback = self.induce(new_demos)
            if (fallback.train_accuracy, -fallback.complexity) > (adapted.train_accuracy, -adapted.complexity):
                adapted = fallback
        if corrections == 0:
            adapted = initial_rule
        init_acc = rule_accuracy(initial_rule, task.test_examples)
        post_acc = rule_accuracy(adapted, task.test_examples)
        return FeedbackAdaptationResult(
            task_id=task.task_id,
            initial_accuracy=init_acc,
            post_feedback_accuracy=post_acc,
            delta_after_feedback=post_acc - init_acc,
            corrections_applied=corrections,
            initial_rule=initial_rule.expression,
            adapted_rule=adapted.expression,
            evaluated_at_et=et_now_iso(),
        )


_BENCH_SPECS: tuple[tuple[str, str, str, tuple, int], ...] = (
    ("sym-01", "zephyr-fold", "affine_mod", (3, 5, 2, 11), 101),
    ("sym-02", "quill-braid", "bilinear_shift", (2, -1, 1, 3), 102),
    ("sym-03", "marrow-twist", "xor_affine_mod", (3, 2, 1, 13), 103),
    ("sym-04", "gate-hinge", "parity_gated", (2, 3, -1, 2), 104),
    ("sym-05", "lattice-gap", "quad_diff_mod", (2, 1, 3, 10), 105),
    ("sym-06", "tarn-weave", "affine_mod", (4, 1, 7, 13), 106),
)


class AdaptationBenchmark:
    """Deterministic suite of invented symbolic operators with held-out tests."""

    def __init__(self, n_train: int = 8, n_test: int = 24, value_range: int = 13) -> None:
        if n_train < 1 or n_test < 1 or value_range < 2:
            raise ValueError("n_train, n_test must be >= 1 and value_range >= 2")
        if n_train + n_test > value_range * value_range:
            raise ValueError("not enough distinct inputs for disjoint train/test")
        self.n_train, self.n_test, self.value_range = n_train, n_test, value_range

    def build_tasks(self) -> list[SymbolicRuleTask]:
        tasks: list[SymbolicRuleTask] = []
        for task_id, name, family, params, seed in _BENCH_SPECS:
            fn = _FAMILY_FNS[family]
            rng = np.random.default_rng(seed)
            grid = [(x, y) for x in range(self.value_range) for y in range(self.value_range)]
            order = rng.permutation(len(grid))
            chosen = [grid[i] for i in order[: self.n_train + self.n_test]]

            def rule_fn(inputs: tuple[int, ...], _fn=fn, _p=params) -> int:
                x, y = _check_inputs(inputs)
                return int(_fn(_p, x, y))

            def mk(pairs: list[tuple[int, int]], _r=rule_fn) -> list[SymbolicExample]:
                return [SymbolicExample((int(x), int(y)), _r((int(x), int(y)))) for x, y in pairs]

            tasks.append(
                SymbolicRuleTask(
                    task_id=task_id,
                    name=name,
                    description=f"invented binary operator '{name}'",
                    rule_fn=rule_fn,
                    train_pool=mk(chosen[: self.n_train]),
                    test_examples=mk(chosen[self.n_train :]),
                    rule_family=family,
                )
            )
        return tasks

    def run(self, k_values: Sequence[int] = (0, 1, 2, 4)) -> AdaptationBenchmarkReport:
        ks = [int(k) for k in k_values]
        if not ks or any(k < 0 for k in ks) or len(set(ks)) != len(ks):
            raise ValueError("k_values must be distinct non-negative ints")
        ks.sort()
        tasks = self.build_tasks()
        if ks[-1] > self.n_train:
            raise ValueError("max k exceeds the training pool size")
        engine = RuleInductionEngine()
        acc_by_k: dict[int, list[float]] = {k: [] for k in ks}
        deltas: list[float] = []
        results: list[dict[str, Any]] = []
        for task in tasks:
            curve: list[FewShotCurvePoint] = []
            for k in ks:
                rule = engine.induce(task.train_pool[:k])
                acc = rule_accuracy(rule, task.test_examples)
                acc_by_k[k].append(acc)
                curve.append(FewShotCurvePoint(k, acc, rule.exact_match_train, rule.expression))
            fb_k = ks[1] if len(ks) > 1 else ks[0]
            demos = task.train_pool[:fb_k]
            init = engine.induce(demos)
            fb = engine.adapt_with_feedback(task, init, demos)
            deltas.append(fb.delta_after_feedback)
            results.append(
                {
                    "task_id": task.task_id,
                    "rule_family": task.rule_family,
                    "curve": [c.__dict__ for c in curve],
                    "feedback": fb.__dict__,
                }
            )
        mean_by_k = {k: float(np.mean(v)) for k, v in acc_by_k.items()}
        return AdaptationBenchmarkReport(
            k_values=ks,
            mean_accuracy_by_k=mean_by_k,
            monotonic_gain_0_to_max=mean_by_k[ks[-1]] - mean_by_k[ks[0]],
            mean_feedback_delta=float(np.mean(deltas)),
            task_results=results,
            evaluated_at_et=et_now_iso(),
        )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def to_spine_payload(report: AdaptationBenchmarkReport | FunctionVectorAsset | SteeringEvaluation) -> dict[str, Any]:
    """JSON-safe payload; stays self-contained whether or not ``spine`` exists."""
    return {
        "subsystem": SUBSYSTEM_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at_et": et_now_iso(),
        "spine_available": spine_available(),
        "kind": type(report).__name__,
        "body": report.to_dict(),
    }


def build_subsystem_report(seed: int = 7) -> dict[str, Any]:
    """Run the self-contained learning checks and return a JSON-safe report."""
    rng = np.random.default_rng(seed)
    n, n_layers, n_heads, d = 12, 3, 4, 8
    task_dir = rng.normal(size=d)
    zero = rng.normal(scale=0.1, size=(n, n_layers, n_heads, d))
    few = zero + rng.normal(scale=0.5, size=zero.shape)
    few[:, 1, 2, :] = zero[:, 1, 2, :] + 2.0 * task_dir + rng.normal(scale=0.05, size=(n, d))
    ex = FunctionVectorExtractor()
    asset = ex.extract("synthetic_task", few, zero, top_k=2)
    bench = AdaptationBenchmark().run()
    return {
        "subsystem": SUBSYSTEM_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at_et": et_now_iso(),
        "spine_available": spine_available(),
        "function_vector": asset.to_dict(),
        "adaptation": bench.to_dict(),
    }
