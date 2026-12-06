"""CERE #16 ``cere/archaeology`` — Intelligence Archaeology.

Reconstructs *when* and *in what order* capabilities appear across a canonical
training lineage (``base -> sft -> dpo -> rl -> instruct -> think``):

* deterministic per-stage fingerprints (SHA-256),
* phase-transition / grokking detection,
* weight-delta vs capability-gain Pearson correlation,
* prerequisite DAG inference (single lineage and cross-lineage support).

Pure stdlib.  All timestamps are US Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

try:  # lazy / optional: spine may be merged in parallel
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - depends on tree state
    _spine = None

ET = ZoneInfo("America/New_York")

STAGE_ORDER: tuple[str, ...] = ("base", "sft", "dpo", "rl", "instruct", "think")
MEAN_CAPABILITY_KEY = "__mean_capability__"
_MAX_RATIO = 1.0e6


def now_et_iso() -> str:
    """Current time as an Eastern-Time ISO-8601 string (never UTC / ``Z``)."""
    return datetime.now(ET).isoformat()


def stage_rank(stage: str) -> int:
    """Rank of a stage in the canonical order; unknown/custom stages sort last."""
    try:
        return STAGE_ORDER.index(str(stage).strip().lower())
    except ValueError:
        return len(STAGE_ORDER)


def _fmt(x: float | None) -> str:
    return "none" if x is None else format(float(x), ".12g")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
def compute_fingerprint_sha256(
    stage: str,
    step: int,
    model_id: str,
    capability_scores: dict[str, float],
    weight_delta_norm: float,
    loss: float | None,
) -> str:
    """Deterministic SHA-256 over the canonical fingerprint payload."""
    payload = {
        "stage": str(stage),
        "step": int(step),
        "model_id": str(model_id),
        "scores": {k: _fmt(capability_scores[k]) for k in sorted(capability_scores)},
        "weight_delta_norm": _fmt(weight_delta_norm),
        "loss": _fmt(loss),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class StageFingerprint:
    stage: str
    step: int
    model_id: str
    capability_scores: dict[str, float]
    weight_delta_norm: float
    layer_delta_norms: dict[str, float] = field(default_factory=dict)
    loss: float | None = None
    timestamp_et: str = field(default_factory=now_et_iso)
    metadata: dict[str, Any] = field(default_factory=dict)
    fingerprint_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint_sha256:
            self.fingerprint_sha256 = compute_fingerprint_sha256(
                self.stage, self.step, self.model_id, self.capability_scores,
                self.weight_delta_norm, self.loss,
            )

    @property
    def sort_key(self) -> tuple[int, int]:
        return (self.step, stage_rank(self.stage))


@dataclass
class PhaseTransition:
    capability: str
    from_stage: str
    to_stage: str
    from_step: int
    to_step: int
    delta_score: float
    jump_ratio: float
    is_grokking: bool
    inflection_step: int
    loss_dropped_prior: bool
    plateau_steps_before_jump: int
    confidence: float


@dataclass
class PrerequisiteEdge:
    prerequisite: str
    dependent: str
    lag_steps: int
    lag_stages: int
    support_ratio: float
    evidence: str


@dataclass
class CapabilityTimeline:
    lineage_id: str
    fingerprints: list[StageFingerprint]
    transitions: list[PhaseTransition]
    weight_delta_correlations: dict[str, float]
    prerequisite_edges: list[PrerequisiteEdge]
    prerequisite_order: list[str]
    created_at_et: str = field(default_factory=now_et_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CapabilityTimeline":
        return cls(
            lineage_id=d["lineage_id"],
            fingerprints=[StageFingerprint(**f) for f in d.get("fingerprints", [])],
            transitions=[PhaseTransition(**t) for t in d.get("transitions", [])],
            weight_delta_correlations=dict(d.get("weight_delta_correlations", {})),
            prerequisite_edges=[PrerequisiteEdge(**e) for e in d.get("prerequisite_edges", [])],
            prerequisite_order=list(d.get("prerequisite_order", [])),
            created_at_et=d.get("created_at_et", now_et_iso()),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "CapabilityTimeline":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# Fingerprints
# --------------------------------------------------------------------------- #
def _finite(x: Any, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {x!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def create_stage_fingerprint(
    stage: str,
    step: int,
    model_id: str,
    capability_scores: dict[str, float],
    weight_delta_norm: float,
    layer_delta_norms: dict[str, float] | None = None,
    loss: float | None = None,
    metadata: dict[str, Any] | None = None,
    timestamp_et: str | None = None,
) -> StageFingerprint:
    """Validated constructor with a deterministic ``fingerprint_sha256``."""
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a non-empty string")
    if int(step) != step or step < 0:
        raise ValueError(f"step must be an integer >= 0, got {step!r}")
    wdn = _finite(weight_delta_norm, "weight_delta_norm")
    if wdn < 0:
        raise ValueError("weight_delta_norm must be >= 0")
    scores = {str(k): _finite(v, f"capability_scores[{k!r}]") for k, v in dict(capability_scores).items()}
    layers = {str(k): _finite(v, f"layer_delta_norms[{k!r}]") for k, v in dict(layer_delta_norms or {}).items()}
    if any(v < 0 for v in layers.values()):
        raise ValueError("layer_delta_norms must be >= 0")
    loss_v = None if loss is None else _finite(loss, "loss")
    return StageFingerprint(
        stage=stage.strip(),
        step=int(step),
        model_id=str(model_id),
        capability_scores=scores,
        weight_delta_norm=wdn,
        layer_delta_norms=layers,
        loss=loss_v,
        timestamp_et=timestamp_et or now_et_iso(),
        metadata=dict(metadata or {}),
    )


def _sorted(fps: Iterable[StageFingerprint]) -> list[StageFingerprint]:
    return sorted(fps, key=lambda f: (f.step, stage_rank(f.stage), f.stage))


def _capabilities(fps: Sequence[StageFingerprint]) -> list[str]:
    return sorted({k for f in fps for k in f.capability_scores})


# --------------------------------------------------------------------------- #
# Phase transitions / grokking
# --------------------------------------------------------------------------- #
def detect_phase_transitions(
    fingerprints: Sequence[StageFingerprint],
    jump_threshold: float = 0.20,
    grokking_plateau_steps: int = 100,
    low_score_ceiling: float = 0.30,
    loss_drop_ratio: float = 0.5,
) -> list[PhaseTransition]:
    """Detect sharp capability emergence between consecutive checkpoints.

    A jump is ``delta_score >= jump_threshold``.  It is flagged ``is_grokking``
    when capability was still low (``<= low_score_ceiling``) just before the
    jump AND either the low plateau lasted ``>= grokking_plateau_steps`` steps
    or training loss had already dropped by ``>= loss_drop_ratio`` (relative to
    the first recorded loss) — i.e. the model "knew" the task on the training
    objective long before the capability appeared.
    """
    fps = _sorted(fingerprints)
    out: list[PhaseTransition] = []
    for cap in _capabilities(fps):
        series = [f for f in fps if cap in f.capability_scores]
        if len(series) < 2:
            continue
        deltas = [series[i].capability_scores[cap] - series[i - 1].capability_scores[cap]
                  for i in range(1, len(series))]
        for i in range(1, len(series)):
            prev, cur = series[i - 1], series[i]
            s0, s1 = prev.capability_scores[cap], cur.capability_scores[cap]
            delta = s1 - s0
            if delta < jump_threshold:
                continue
            others = [abs(d) for j, d in enumerate(deltas) if j != i - 1]
            typical = sum(others) / len(others) if others else 0.0
            ratio = min(_MAX_RATIO, delta / max(typical, 1e-6))
            # inflection: linear interpolation of the half-way crossing
            gap = cur.step - prev.step
            inflection = prev.step + int(round(gap * 0.5)) if delta > 0 else cur.step
            # plateau length: contiguous low-score run ending at `prev`
            j = i - 1
            while j - 1 >= 0 and series[j - 1].capability_scores[cap] <= low_score_ceiling:
                j -= 1
            plateau = prev.step - series[j].step if s0 <= low_score_ceiling else 0
            # loss drop before the jump
            loss_dropped = False
            losses = [f.loss for f in series[: i] if f.loss is not None]
            if losses and prev.loss is not None:
                initial = losses[0]
                if initial > 0:
                    loss_dropped = (initial - prev.loss) / initial >= loss_drop_ratio
            grok = bool(s0 <= low_score_ceiling and (plateau >= grokking_plateau_steps or loss_dropped))
            conf = 0.6 * min(1.0, delta / (2.0 * jump_threshold)) + 0.4 * min(1.0, ratio / 3.0)
            out.append(PhaseTransition(
                capability=cap, from_stage=prev.stage, to_stage=cur.stage,
                from_step=prev.step, to_step=cur.step, delta_score=float(delta),
                jump_ratio=float(ratio), is_grokking=grok, inflection_step=int(inflection),
                loss_dropped_prior=bool(loss_dropped), plateau_steps_before_jump=int(plateau),
                confidence=float(max(0.0, min(1.0, conf))),
            ))
    out.sort(key=lambda t: (t.from_step, t.capability))
    return out


# --------------------------------------------------------------------------- #
# Weight delta <-> capability gain correlation
# --------------------------------------------------------------------------- #
def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 1e-18 or syy <= 1e-18:
        return 0.0
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    r = sxy / math.sqrt(sxx * syy)
    if not math.isfinite(r):
        return 0.0
    return float(max(-1.0, min(1.0, r)))


def compute_weight_delta_capability_correlation(
    fingerprints: Sequence[StageFingerprint],
) -> dict[str, float]:
    """Pearson r between per-interval ``weight_delta_norm`` and capability gain.

    ``weight_delta_norm`` of fingerprint *i* is the weight movement since the
    previous checkpoint, so interval *i* pairs it with
    ``score[i] - score[i-1]``.  Zero-variance or ``< 2`` intervals give ``0.0``.
    """
    fps = _sorted(fingerprints)
    result: dict[str, float] = {}
    for cap in _capabilities(fps):
        xs: list[float] = []
        ys: list[float] = []
        for i in range(1, len(fps)):
            if cap in fps[i].capability_scores and cap in fps[i - 1].capability_scores:
                xs.append(fps[i].weight_delta_norm)
                ys.append(fps[i].capability_scores[cap] - fps[i - 1].capability_scores[cap])
        result[cap] = _pearson(xs, ys)
    means = [
        (sum(f.capability_scores.values()) / len(f.capability_scores)) if f.capability_scores else None
        for f in fps
    ]
    xs, ys = [], []
    for i in range(1, len(fps)):
        if means[i] is not None and means[i - 1] is not None:
            xs.append(fps[i].weight_delta_norm)
            ys.append(means[i] - means[i - 1])
    result[MEAN_CAPABILITY_KEY] = _pearson(xs, ys)
    return result


# --------------------------------------------------------------------------- #
# Prerequisite inference
# --------------------------------------------------------------------------- #
def _first_emergence(
    fps: Sequence[StageFingerprint], threshold: float
) -> dict[str, tuple[int, int]]:
    """capability -> (step, stage_rank) of the first crossing of ``threshold``."""
    emerge: dict[str, tuple[int, int]] = {}
    for f in _sorted(fps):
        for cap, s in f.capability_scores.items():
            if s >= threshold and cap not in emerge:
                emerge[cap] = (f.step, stage_rank(f.stage))
    return emerge


def infer_prerequisite_order(
    fingerprints: Sequence[StageFingerprint], emergence_threshold: float = 0.5
) -> tuple[list[PrerequisiteEdge], list[str]]:
    """Edges ``A -> B`` when A strictly precedes B in first emergence.

    Returns ``(edges, topological_order)``; capabilities that never emerge are
    omitted, ties (same step and stage) have no edge and sort alphabetically.
    """
    emerge = _first_emergence(fingerprints, emergence_threshold)
    names = sorted(emerge, key=lambda c: (emerge[c], c))
    edges: list[PrerequisiteEdge] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if emerge[a] < emerge[b]:
                lag_steps = emerge[b][0] - emerge[a][0]
                lag_stages = emerge[b][1] - emerge[a][1]
                edges.append(PrerequisiteEdge(
                    prerequisite=a, dependent=b, lag_steps=lag_steps, lag_stages=lag_stages,
                    support_ratio=1.0,
                    evidence=f"{a} crossed {emergence_threshold:g} at step {emerge[a][0]}, "
                             f"{b} at step {emerge[b][0]}",
                ))
    return edges, names


def infer_prerequisites_across_lineages(
    timelines: Sequence[CapabilityTimeline], emergence_threshold: float = 0.5
) -> list[PrerequisiteEdge]:
    """Cross-lineage prerequisite edges with ``support_ratio``.

    For each ordered pair (A, B) over lineages where both emerge,
    ``support_ratio`` is the fraction in which A strictly precedes B.  Edges
    are emitted only when that fraction is a strict majority (``> 0.5``).
    """
    emerges = [_first_emergence(t.fingerprints, emergence_threshold) for t in timelines]
    caps = sorted({c for e in emerges for c in e})
    edges: list[PrerequisiteEdge] = []
    for a in caps:
        for b in caps:
            if a == b:
                continue
            both = [e for e in emerges if a in e and b in e]
            if not both:
                continue
            wins = [e for e in both if e[a] < e[b]]
            ratio = len(wins) / len(both)
            if ratio <= 0.5:
                continue
            lags = sorted(e[b][0] - e[a][0] for e in wins)
            stage_lags = sorted(e[b][1] - e[a][1] for e in wins)
            mid = len(lags) // 2
            edges.append(PrerequisiteEdge(
                prerequisite=a, dependent=b,
                lag_steps=int(lags[mid]), lag_stages=int(stage_lags[mid]),
                support_ratio=float(ratio),
                evidence=f"{a} precedes {b} in {len(wins)}/{len(both)} lineages",
            ))
    edges.sort(key=lambda e: (-e.support_ratio, e.prerequisite, e.dependent))
    return edges


# --------------------------------------------------------------------------- #
# Timeline assembly
# --------------------------------------------------------------------------- #
def build_capability_timeline(
    lineage_id: str,
    fingerprints: Sequence[StageFingerprint],
    jump_threshold: float = 0.20,
    grokking_plateau_steps: int = 100,
    low_score_ceiling: float = 0.30,
    loss_drop_ratio: float = 0.5,
    emergence_threshold: float = 0.5,
) -> CapabilityTimeline:
    fps = _sorted(fingerprints)
    edges, order = infer_prerequisite_order(fps, emergence_threshold)
    return CapabilityTimeline(
        lineage_id=str(lineage_id),
        fingerprints=fps,
        transitions=detect_phase_transitions(
            fps, jump_threshold, grokking_plateau_steps, low_score_ceiling, loss_drop_ratio),
        weight_delta_correlations=compute_weight_delta_capability_correlation(fps),
        prerequisite_edges=edges,
        prerequisite_order=order,
        created_at_et=now_et_iso(),
    )
