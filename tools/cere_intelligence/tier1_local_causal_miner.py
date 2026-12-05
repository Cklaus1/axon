#!/usr/bin/env python3
"""Tier-1 Local Causal Miner (Stages 4, 5, 7, 11 for local 40B–120B models).

Supports local research fleet models such as GPT-OSS-20B, Qwen3.8-27B,
OLMo-3.1-32B, Kimi-Linear-48B, Qwen4-35B-A3B, and Inkling-2-Mini:

- **Stage 4 (Behavioral Concept-Gap Profiler)**: compares donor vs. target
  pass/fail on categorized math & coding probes, isolates exact missing
  concepts (``concept_gap_report``), and distinguishes factual knowledge gaps
  from multi-step computational gaps.
- **Stages 5 & 7 (Activation Capture + Causal Mean-Ablation / Patching)**:
  captures hidden states via PyTorch forward hooks (when ``torch`` + a HF model
  are provided) or reads ``.npz`` dumps, then computes per-layer and per-head
  Causal Indirect Effect (``CIE = recovery_score_patched - baseline``),
  mean-ablation drop, difference-in-means steering directions, SNR, Welch
  t-test significance, and split-half directional coherence.
- **Stage 11 (Truncated Procrustes Ridge Alignment)**: fits optimal
  orthogonal/ridge projection ``W_align ∈ R^{d_target × d_donor}`` on paired
  shared-span hidden states with an explicit 80/20 held-out split, reporting
  held-out ``R²``, mean cosine similarity, and norm-preservation ratio —
  **FAIL-CLOSED** whenever held-out mean cosine < 0.70.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import (
    SCHEMA_CAUSAL_LOCALIZATION,
    SCHEMA_CONCEPT_GAP_REPORT,
    SCHEMA_PROCRUSTES_ALIGNMENT,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# Pure-Python Student-t / Regularized Incomplete Beta helpers (zero SciPy dep)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3.0e-12) -> float:
    """Continued fraction evaluation for regularized incomplete beta (Lentz)."""
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def welch_t_test(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float, float]:
    """Two-sided Welch's t-test returning ``(t_stat, df, p_value)``."""
    a = np.asarray(pos, dtype=np.float64).ravel()
    b = np.asarray(neg, dtype=np.float64).ravel()
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return 0.0, 0.0, 1.0
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1 = float(np.var(a, ddof=1)) / n1
    v2 = float(np.var(b, ddof=1)) / n2
    denom = math.sqrt(v1 + v2)
    if denom <= 1e-15:
        if abs(m1 - m2) <= 1e-15:
            return 0.0, float(n1 + n2 - 2), 1.0
        return math.copysign(1e6, m1 - m2), float(n1 + n2 - 2), 0.0
    t_stat = (m1 - m2) / denom
    num_df = (v1 + v2) ** 2
    den_df = (v1**2) / (n1 - 1) + (v2**2) / (n2 - 1)
    df = num_df / max(den_df, 1e-30)
    x = df / (df + t_stat * t_stat)
    p_value = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    return float(t_stat), float(df), float(min(max(p_value, 0.0), 1.0))


def _to_numpy(array_like: Any) -> np.ndarray:
    """Convert NumPy array or PyTorch tensor cleanly to a float64/float32 ndarray."""
    if hasattr(array_like, "detach") and callable(array_like.detach):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


# ---------------------------------------------------------------------------
# Stage 4: Behavioral Concept-Gap Profiler
# ---------------------------------------------------------------------------


@dataclass
class ProbeOutcome:
    """Paired donor vs. target behavioral evaluation outcome on a single probe."""

    probe_id: str
    category: str
    concept: str
    probe_type: str  # "factual" | "multi_step" | "code" | "formal"
    donor_passed: bool
    target_passed: bool
    donor_score: float = 1.0
    target_score: float = 0.0
    reasoning_steps: int = 1
    error_type: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProbeOutcome":
        donor_passed = bool(raw["donor_passed"])
        target_passed = bool(raw["target_passed"])
        return cls(
            probe_id=str(raw["probe_id"]),
            category=str(raw.get("category", "general")),
            concept=str(raw["concept"]),
            probe_type=str(raw.get("probe_type", "multi_step")),
            donor_passed=donor_passed,
            target_passed=target_passed,
            donor_score=float(raw.get("donor_score", 1.0 if donor_passed else 0.0)),
            target_score=float(raw.get("target_score", 1.0 if target_passed else 0.0)),
            reasoning_steps=int(raw.get("reasoning_steps", 1)),
            error_type=raw.get("error_type"),
        )


@dataclass
class ConceptGapEntry:
    """Profiled capability gap for a single concept."""

    concept: str
    category: str
    total_probes: int
    donor_pass_rate: float
    target_pass_rate: float
    donor_only_count: int  # donor passed, target failed (n10)
    target_only_count: int  # target passed, donor failed (n01)
    both_passed_count: int
    both_failed_count: int
    gap_rate: float
    mean_score_delta: float
    factual_gap_rate: float
    multi_step_gap_rate: float
    mean_failed_reasoning_steps: float
    gap_classification: str  # factual_knowledge_gap | multi_step_computational_gap | mixed_gap | no_gap
    recommended_library: str
    priority_score: float
    missing_probe_ids: list[str] = field(default_factory=list)


@dataclass
class ConceptGapReport:
    """Stage 4 behavioral concept-gap report comparing donor vs. target."""

    donor_model: str
    target_model: str
    total_probes: int
    overall_donor_pass_rate: float
    overall_target_pass_rate: float
    overall_gap_rate: float
    missing_concepts: list[ConceptGapEntry]
    all_concepts: list[ConceptGapEntry]
    category_summary: dict[str, dict[str, Any]]
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = SCHEMA_CONCEPT_GAP_REPORT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConceptGapProfiler:
    """Stage 4 profiler isolating donor-vs-target missing concepts and gap types."""

    def __init__(
        self,
        min_gap_rate: float = 0.15,
        factual_vs_multistep_margin: float = 0.20,
    ) -> None:
        self.min_gap_rate = min_gap_rate
        self.factual_vs_multistep_margin = factual_vs_multistep_margin

    def profile(
        self,
        outcomes: Sequence[ProbeOutcome],
        donor_model: str = "donor",
        target_model: str = "target",
    ) -> ConceptGapReport:
        if not outcomes:
            raise ValueError("outcomes must be non-empty")

        by_concept: dict[tuple[str, str], list[ProbeOutcome]] = defaultdict(list)
        by_category: dict[str, list[ProbeOutcome]] = defaultdict(list)

        for item in outcomes:
            by_concept[(item.category, item.concept)].append(item)
            by_category[item.category].append(item)

        all_entries: list[ConceptGapEntry] = []
        for (category, concept), items in sorted(by_concept.items()):
            n = len(items)
            n10 = [o for o in items if o.donor_passed and not o.target_passed]
            n01 = [o for o in items if o.target_passed and not o.donor_passed]
            n11 = [o for o in items if o.donor_passed and o.target_passed]
            n00 = [o for o in items if not o.donor_passed and not o.target_passed]

            donor_pr = (len(n10) + len(n11)) / n
            target_pr = (len(n01) + len(n11)) / n
            gap_rate = len(n10) / n
            mean_score_delta = float(np.mean([o.donor_score - o.target_score for o in items]))

            factual_items = [o for o in items if o.probe_type == "factual" or o.reasoning_steps <= 1]
            multi_items = [
                o
                for o in items
                if o.probe_type in {"multi_step", "code", "formal"} and o.reasoning_steps >= 2
            ]
            # If probe_type explicitly distinguishes factual vs multi_step even at step=1
            if not multi_items:
                multi_items = [o for o in items if o.probe_type in {"multi_step", "code", "formal"}]
            factual_explicit = [o for o in items if o.probe_type == "factual"]
            if factual_explicit:
                factual_items = factual_explicit

            factual_gap_rate = (
                sum(1 for o in factual_items if o.donor_passed and not o.target_passed) / len(factual_items)
                if factual_items
                else 0.0
            )
            multi_step_gap_rate = (
                sum(1 for o in multi_items if o.donor_passed and not o.target_passed) / len(multi_items)
                if multi_items
                else 0.0
            )
            mean_failed_steps = (
                float(np.mean([o.reasoning_steps for o in n10])) if n10 else 0.0
            )

            classification, rec_lib = self._classify_gap(
                gap_rate=gap_rate,
                net_advantage=donor_pr - target_pr,
                factual_gap_rate=factual_gap_rate,
                multi_step_gap_rate=multi_step_gap_rate,
                mean_failed_steps=mean_failed_steps,
                category=category,
                has_factual=bool(factual_items),
                has_multi=bool(multi_items),
            )
            priority = gap_rate * math.sqrt(len(n10)) * max(0.0, donor_pr - target_pr + 0.1)

            all_entries.append(
                ConceptGapEntry(
                    concept=concept,
                    category=category,
                    total_probes=n,
                    donor_pass_rate=round(donor_pr, 6),
                    target_pass_rate=round(target_pr, 6),
                    donor_only_count=len(n10),
                    target_only_count=len(n01),
                    both_passed_count=len(n11),
                    both_failed_count=len(n00),
                    gap_rate=round(gap_rate, 6),
                    mean_score_delta=round(mean_score_delta, 6),
                    factual_gap_rate=round(factual_gap_rate, 6),
                    multi_step_gap_rate=round(multi_step_gap_rate, 6),
                    mean_failed_reasoning_steps=round(mean_failed_steps, 4),
                    gap_classification=classification,
                    recommended_library=rec_lib,
                    priority_score=round(priority, 6),
                    missing_probe_ids=[o.probe_id for o in n10],
                )
            )

        all_entries.sort(key=lambda e: (-e.priority_score, -e.gap_rate, e.concept))
        missing = [e for e in all_entries if e.gap_classification != "no_gap"]

        category_summary: dict[str, dict[str, Any]] = {}
        for cat, items in sorted(by_category.items()):
            n_cat = len(items)
            donor_ok = sum(1 for o in items if o.donor_passed)
            target_ok = sum(1 for o in items if o.target_passed)
            donor_only = sum(1 for o in items if o.donor_passed and not o.target_passed)
            category_summary[cat] = {
                "total_probes": n_cat,
                "donor_pass_rate": round(donor_ok / n_cat, 6),
                "target_pass_rate": round(target_ok / n_cat, 6),
                "gap_rate": round(donor_only / n_cat, 6),
                "missing_concepts": [e.concept for e in missing if e.category == cat],
            }

        total = len(outcomes)
        overall_donor = sum(1 for o in outcomes if o.donor_passed) / total
        overall_target = sum(1 for o in outcomes if o.target_passed) / total
        overall_gap = sum(1 for o in outcomes if o.donor_passed and not o.target_passed) / total

        return ConceptGapReport(
            donor_model=donor_model,
            target_model=target_model,
            total_probes=total,
            overall_donor_pass_rate=round(overall_donor, 6),
            overall_target_pass_rate=round(overall_target, 6),
            overall_gap_rate=round(overall_gap, 6),
            missing_concepts=missing,
            all_concepts=all_entries,
            category_summary=category_summary,
        )

    def _classify_gap(
        self,
        *,
        gap_rate: float,
        net_advantage: float,
        factual_gap_rate: float,
        multi_step_gap_rate: float,
        mean_failed_steps: float,
        category: str,
        has_factual: bool,
        has_multi: bool,
    ) -> tuple[str, str]:
        if gap_rate < self.min_gap_rate or net_advantage <= 0.0:
            return "no_gap", "none"

        margin = self.factual_vs_multistep_margin
        if has_factual and has_multi:
            if factual_gap_rate - multi_step_gap_rate >= margin:
                return "factual_knowledge_gap", "D_knowledge"
            if multi_step_gap_rate - factual_gap_rate >= margin:
                rec = "A_mathematical" if "math" in category.lower() or "formal" in category.lower() else "B_mechanistic+C_cognitive"
                return "multi_step_computational_gap", rec
            return "mixed_gap", "B_mechanistic+C_cognitive+D_knowledge"

        if has_factual and not has_multi and mean_failed_steps <= 1.5:
            return "factual_knowledge_gap", "D_knowledge"

        if mean_failed_steps >= 2.0 or has_multi:
            rec = "A_mathematical" if "math" in category.lower() or "formal" in category.lower() else "B_mechanistic+C_cognitive"
            return "multi_step_computational_gap", rec

        return "factual_knowledge_gap", "D_knowledge"


# ---------------------------------------------------------------------------
# Stages 5 & 7: Activation Capture + Causal Mean-Ablation / Patching
# ---------------------------------------------------------------------------


def save_activation_npz(
    path: Path,
    clean_activations: np.ndarray,
    probe_labels: np.ndarray,
    baseline_scores: np.ndarray | None = None,
    corrupted_activations: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save captured hidden states and probe metadata to an ``.npz`` archive."""
    payload: dict[str, Any] = {
        "clean_activations": np.asarray(clean_activations, dtype=np.float32),
        "probe_labels": np.asarray(probe_labels, dtype=np.int8),
    }
    if baseline_scores is not None:
        payload["baseline_scores"] = np.asarray(baseline_scores, dtype=np.float32)
    if corrupted_activations is not None:
        payload["corrupted_activations"] = np.asarray(corrupted_activations, dtype=np.float32)
    if metadata is not None:
        payload["metadata_json"] = np.array(json.dumps(metadata), dtype=object)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path


def load_activation_npz(path: Path) -> dict[str, Any]:
    """Load activation arrays and metadata from an ``.npz`` archive."""
    with np.load(path, allow_pickle=True) as data:
        out: dict[str, Any] = {
            "clean_activations": np.asarray(data["clean_activations"], dtype=np.float64),
            "probe_labels": np.asarray(data["probe_labels"], dtype=bool),
        }
        if "baseline_scores" in data:
            out["baseline_scores"] = np.asarray(data["baseline_scores"], dtype=np.float64)
        if "corrupted_activations" in data:
            out["corrupted_activations"] = np.asarray(data["corrupted_activations"], dtype=np.float64)
        if "metadata_json" in data:
            out["metadata"] = json.loads(str(data["metadata_json"].item()))
    return out


def capture_hf_hidden_states(
    model: Any,
    input_batches: Sequence[dict[str, Any]],
    *,
    layer_attr_candidates: Sequence[str] = ("model.layers", "transformer.h", "layers"),
    token_position: int = -1,
) -> np.ndarray:
    """Capture last-token hidden states ``(N_probes, L, d_model)`` via PyTorch hooks.

    Works with any HuggingFace causal LM when ``torch`` is installed.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional torch dependency
        raise RuntimeError("PyTorch is required for live HF forward-hook capture") from exc

    layers = None
    for attr_path in layer_attr_candidates:
        obj = model
        found = True
        for part in attr_path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                found = False
                break
        if found and hasattr(obj, "__len__"):
            layers = obj
            break
    if layers is None:
        raise ValueError(f"Could not locate transformer layer list via {layer_attr_candidates}")

    num_layers = len(layers)
    captured_batches: list[np.ndarray] = []

    for batch in input_batches:
        per_layer: list[np.ndarray | None] = [None] * num_layers
        handles = []

        def _make_hook(idx: int) -> Callable[..., None]:
            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                vec = hidden[:, token_position, :].detach().float().cpu().numpy()
                per_layer[idx] = vec

            return _hook

        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(_make_hook(idx)))

        try:
            with torch.no_grad():
                model(**batch)
        finally:
            for handle in handles:
                handle.remove()

        if any(item is None for item in per_layer):
            raise RuntimeError("One or more transformer layers did not emit hidden states")
        # Stack to (B, L, d)
        stacked = np.stack([item for item in per_layer if item is not None], axis=1)
        captured_batches.append(stacked)

    return np.concatenate(captured_batches, axis=0)


@dataclass
class ComponentCausalEffect:
    """Causal mediation metrics for one transformer layer (or layer + head)."""

    layer: int
    head: int | None
    cie: float
    ablation_drop: float
    baseline_mean: float
    patched_mean: float
    snr: float
    welch_t: float
    welch_df: float
    welch_p: float
    coherence: float
    direction_norm: float
    identifiable: bool


@dataclass
class CausalLocalizationReport:
    """Stages 5 & 7 localization summary with ranked causal layers/heads."""

    donor_model: str
    concept: str
    num_probes: int
    num_positive: int
    num_negative: int
    num_layers: int
    num_heads: int | None
    hidden_dim: int
    components: list[ComponentCausalEffect]
    identifiable_layers: list[int]
    top_component: dict[str, Any] | None
    steering_directions: dict[str, list[float]] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = SCHEMA_CAUSAL_LOCALIZATION

    def to_dict(self, include_directions: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_directions:
            data.pop("steering_directions", None)
        return data


class CausalMediationAnalyzer:
    """Pure-NumPy (PyTorch-compatible) Stage 5 & 7 causal localization engine.

    Computes per-layer or per-head:
      - ``CIE = mean(recovery_score_patched - baseline)``
      - Mean-ablation direct drop
      - Difference-in-means steering direction ``v = (mu_pos - mu_neg) / ||...||``
      - Fisher / Cohen-d SNR along ``v``
      - Two-sided Welch's t-test ``(t, df, p)``
      - Split-half directional coherence cosine similarity
      - Composite identifiability gate
    """

    def __init__(
        self,
        *,
        min_cie: float = 0.05,
        min_snr: float = 1.0,
        min_coherence: float = 0.60,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.min_cie = min_cie
        self.min_snr = min_snr
        self.min_coherence = min_coherence
        self.alpha = alpha
        self.seed = seed

    def analyze(
        self,
        clean_activations: Any,
        probe_labels: Any,
        *,
        corrupted_activations: Any | None = None,
        baseline_scores: Any | None = None,
        patch_evaluator: Callable[[int, np.ndarray, int | None], np.ndarray] | None = None,
        donor_model: str = "donor",
        concept: str = "unspecified",
        include_directions: bool = True,
    ) -> CausalLocalizationReport:
        clean = _to_numpy(clean_activations).astype(np.float64, copy=False)
        labels = _to_numpy(probe_labels).astype(bool).ravel()

        if clean.ndim not in (3, 4):
            raise ValueError(
                f"clean_activations must have shape (N, L, d) or (N, L, H, d_head); got {clean.shape}"
            )
        n_probes = clean.shape[0]
        if labels.shape[0] != n_probes:
            raise ValueError(f"probe_labels length {labels.shape[0]} != N_probes {n_probes}")

        pos_idx = np.flatnonzero(labels)
        neg_idx = np.flatnonzero(~labels)
        if pos_idx.size < 4 or neg_idx.size < 4:
            raise ValueError(
                f"Need at least 4 positive and 4 negative probes for split-half coherence; "
                f"got pos={pos_idx.size}, neg={neg_idx.size}"
            )

        if corrupted_activations is not None:
            corrupted = _to_numpy(corrupted_activations).astype(np.float64, copy=False)
            if corrupted.shape != clean.shape:
                raise ValueError(
                    f"corrupted_activations shape {corrupted.shape} != clean shape {clean.shape}"
                )
        else:
            corrupted = None

        if baseline_scores is not None:
            base_scores = _to_numpy(baseline_scores).astype(np.float64).ravel()
            if base_scores.shape[0] != n_probes:
                raise ValueError("baseline_scores length must match N_probes")
        else:
            base_scores = None

        num_layers = clean.shape[1]
        num_heads = clean.shape[2] if clean.ndim == 4 else None
        hidden_dim = clean.shape[-1]

        rng = np.random.default_rng(self.seed)
        pos_perm = rng.permutation(pos_idx)
        neg_perm = rng.permutation(neg_idx)
        pos_half_a, pos_half_b = pos_perm[: pos_perm.size // 2], pos_perm[pos_perm.size // 2 :]
        neg_half_a, neg_half_b = neg_perm[: neg_perm.size // 2], neg_perm[neg_perm.size // 2 :]

        components: list[ComponentCausalEffect] = []
        steering_dirs: dict[str, list[float]] = {}

        def _eval_component(
            layer: int,
            head: int | None,
            h_clean: np.ndarray,
            h_corr: np.ndarray | None,
        ) -> ComponentCausalEffect:
            pos_vecs = h_clean[pos_idx]
            neg_vecs = h_clean[neg_idx]
            mu_pos = np.mean(pos_vecs, axis=0)
            mu_neg = np.mean(neg_vecs, axis=0)
            diff = mu_pos - mu_neg
            diff_norm = float(np.linalg.norm(diff))
            if diff_norm > 1e-12:
                direction = diff / diff_norm
            else:
                direction = np.zeros_like(diff)

            # Projected scalar activations for SNR & Welch t-test
            proj_pos = pos_vecs @ direction
            proj_neg = neg_vecs @ direction
            var_pos = float(np.var(proj_pos, ddof=1))
            var_neg = float(np.var(proj_neg, ddof=1))
            pooled_std = math.sqrt(0.5 * (var_pos + var_neg) + 1e-12)
            snr = float((np.mean(proj_pos) - np.mean(proj_neg)) / pooled_std)
            t_stat, df, p_val = welch_t_test(proj_pos, proj_neg)

            # Split-half coherence of diff-in-means direction
            diff_a = np.mean(h_clean[pos_half_a], axis=0) - np.mean(h_clean[neg_half_a], axis=0)
            diff_b = np.mean(h_clean[pos_half_b], axis=0) - np.mean(h_clean[neg_half_b], axis=0)
            na, nb = float(np.linalg.norm(diff_a)), float(np.linalg.norm(diff_b))
            coherence = float(np.dot(diff_a, diff_b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

            # Activation patching & mean ablation for CIE
            h_corrupted = h_corr if h_corr is not None else np.broadcast_to(mu_neg, h_clean.shape).copy()
            # Patch clean activations from positive probes into corrupted state
            if patch_evaluator is not None:
                patched_scores = _to_numpy(patch_evaluator(layer, h_clean[pos_idx], head)).astype(np.float64)
                ablated_scores = _to_numpy(
                    patch_evaluator(layer, np.broadcast_to(mu_neg, pos_vecs.shape), head)
                ).astype(np.float64)
                if base_scores is not None:
                    baseline_pos = base_scores[pos_idx]
                else:
                    baseline_pos = _to_numpy(patch_evaluator(layer, h_corrupted[pos_idx], head)).astype(np.float64)
                cie = float(np.mean(patched_scores - baseline_pos))
                ablation_drop = float(np.mean(patched_scores - ablated_scores))
                baseline_mean = float(np.mean(baseline_pos))
                patched_mean = float(np.mean(patched_scores))
            else:
                # Leakage-free 2-fold cross-fitted linear readout along split-half directions
                # Evaluate fold B using direction fit on fold A, and fold A using direction fit on fold B
                def _score_fold(train_pos: np.ndarray, train_neg: np.ndarray, eval_clean: np.ndarray, eval_corr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    mp = np.mean(train_pos, axis=0)
                    mn = np.mean(train_neg, axis=0)
                    d_vec = mp - mn
                    dn = float(np.linalg.norm(d_vec))
                    if dn <= 1e-12:
                        z = np.zeros(eval_clean.shape[0], dtype=np.float64)
                        return z, z, z
                    u = d_vec / dn
                    mid = 0.5 * float(np.dot(mp + mn, u))
                    within_var = 0.5 * (
                        float(np.var(train_pos @ u, ddof=1))
                        + float(np.var(train_neg @ u, ddof=1))
                    )
                    scale = max(math.sqrt(within_var + 1e-12), 1e-6)
                    # Fisher-LDA standardized sigmoid readout on logit difference
                    def _sig(x: np.ndarray) -> np.ndarray:
                        z = np.clip((x - mid) / scale, -30.0, 30.0)
                        return 1.0 / (1.0 + np.exp(-z))

                    s_patched = _sig(eval_clean @ u)
                    s_base = _sig(eval_corr @ u)
                    s_ablated = _sig(np.full(eval_clean.shape[0], float(np.dot(mn, u))))
                    return s_patched, s_base, s_ablated

                p_b, b_b, a_b = _score_fold(
                    h_clean[pos_half_a], h_clean[neg_half_a], h_clean[pos_half_b], h_corrupted[pos_half_b]
                )
                p_a, b_a, a_a = _score_fold(
                    h_clean[pos_half_b], h_clean[neg_half_b], h_clean[pos_half_a], h_corrupted[pos_half_a]
                )
                patched_all = np.concatenate([p_a, p_b])
                ablated_all = np.concatenate([a_a, a_b])
                base_all = base_scores[pos_idx] if base_scores is not None else np.concatenate([b_a, b_b])
                cie = float(np.mean(patched_all - base_all))
                ablation_drop = float(np.mean(patched_all - ablated_all))
                baseline_mean = float(np.mean(base_all))
                patched_mean = float(np.mean(patched_all))

            identifiable = bool(
                cie >= self.min_cie
                and snr >= self.min_snr
                and coherence >= self.min_coherence
                and p_val < self.alpha
            )

            key = f"L{layer}" if head is None else f"L{layer}_H{head}"
            if include_directions:
                steering_dirs[key] = [round(float(x), 8) for x in direction]

            return ComponentCausalEffect(
                layer=layer,
                head=head,
                cie=round(cie, 6),
                ablation_drop=round(ablation_drop, 6),
                baseline_mean=round(baseline_mean, 6),
                patched_mean=round(patched_mean, 6),
                snr=round(snr, 6),
                welch_t=round(t_stat, 6),
                welch_df=round(df, 4),
                welch_p=float(p_val),
                coherence=round(coherence, 6),
                direction_norm=round(diff_norm, 6),
                identifiable=identifiable,
            )

        for layer in range(num_layers):
            if num_heads is None:
                h_c = clean[:, layer, :]
                h_k = corrupted[:, layer, :] if corrupted is not None else None
                components.append(_eval_component(layer, None, h_c, h_k))
            else:
                for head in range(num_heads):
                    h_c = clean[:, layer, head, :]
                    h_k = corrupted[:, layer, head, :] if corrupted is not None else None
                    components.append(_eval_component(layer, head, h_c, h_k))

        components.sort(key=lambda c: (-c.cie, -c.snr, c.layer, -1 if c.head is None else c.head))
        identifiable_layers = sorted({c.layer for c in components if c.identifiable})
        top_comp = asdict(components[0]) if components else None

        return CausalLocalizationReport(
            donor_model=donor_model,
            concept=concept,
            num_probes=n_probes,
            num_positive=int(pos_idx.size),
            num_negative=int(neg_idx.size),
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            components=components,
            identifiable_layers=identifiable_layers,
            top_component=top_comp,
            steering_directions=steering_dirs if include_directions else {},
        )


# ---------------------------------------------------------------------------
# Stage 11: Truncated Procrustes Ridge Alignment (Fail-Closed cos >= 0.70)
# ---------------------------------------------------------------------------


class AlignmentGateError(RuntimeError):
    """Raised when a Stage 11 alignment fails the held-out cosine quality gate."""


@dataclass
class AlignmentResult:
    """Result of Stage 11 cross-architecture Procrustes/Ridge alignment."""

    donor_model: str
    target_model: str
    d_donor: int
    d_target: int
    num_samples: int
    num_train: int
    num_heldout: int
    effective_rank: int
    ridge_lambda: float
    method: str
    train_r2: float
    heldout_r2: float
    heldout_mean_cosine: float
    heldout_p10_cosine: float
    norm_preservation_ratio: float
    min_heldout_cosine: float
    passed: bool
    status: str
    fail_closed_reason: str | None
    w_align: np.ndarray | None = field(default=None, repr=False)
    mu_donor: np.ndarray | None = field(default=None, repr=False)
    mu_target: np.ndarray | None = field(default=None, repr=False)
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = SCHEMA_PROCRUSTES_ALIGNMENT

    def project(self, h_donor: np.ndarray, *, allow_unverified: bool = False) -> np.ndarray:
        """Project donor hidden states ``(N, d_donor)`` into target space ``(N, d_target)``."""
        if not self.passed and not allow_unverified:
            raise AlignmentGateError(
                f"Refusing to apply rejected alignment ({self.fail_closed_reason})"
            )
        if self.w_align is None or self.mu_donor is None or self.mu_target is None:
            raise RuntimeError("Alignment matrices are not attached")
        x = _to_numpy(h_donor).astype(np.float64, copy=False)
        return (x - self.mu_donor) @ self.w_align.T + self.mu_target

    def save_npz(self, path: Path, *, allow_unverified: bool = False) -> Path:
        """Persist ``W_align`` and centering vectors — FAIL-CLOSED if gate failed."""
        if not self.passed and not allow_unverified:
            raise AlignmentGateError(
                f"Fail-closed gate blocked export: {self.fail_closed_reason}"
            )
        if self.w_align is None or self.mu_donor is None or self.mu_target is None:
            raise RuntimeError("Alignment matrices are missing")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w_align=self.w_align.astype(np.float32),
            mu_donor=self.mu_donor.astype(np.float32),
            mu_target=self.mu_target.astype(np.float32),
            report_json=np.array(json.dumps(self.to_dict()), dtype=object),
        )
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "created_at": self.created_at,
            "donor_model": self.donor_model,
            "target_model": self.target_model,
            "d_donor": self.d_donor,
            "d_target": self.d_target,
            "num_samples": self.num_samples,
            "num_train": self.num_train,
            "num_heldout": self.num_heldout,
            "effective_rank": self.effective_rank,
            "ridge_lambda": self.ridge_lambda,
            "method": self.method,
            "train_r2": self.train_r2,
            "heldout_r2": self.heldout_r2,
            "heldout_mean_cosine": self.heldout_mean_cosine,
            "heldout_p10_cosine": self.heldout_p10_cosine,
            "norm_preservation_ratio": self.norm_preservation_ratio,
            "min_heldout_cosine": self.min_heldout_cosine,
            "passed": self.passed,
            "status": self.status,
            "fail_closed_reason": self.fail_closed_reason,
        }


class ProcrustesRidgeAligner:
    """Stage 11 Truncated Procrustes Ridge cross-architecture aligner.

    Fits ``W_align ∈ R^{d_target × d_donor}`` on an 80/20 train/held-out split
    of paired shared-span hidden states ``(H_donor, H_target)`` and enforces a
    strict fail-closed gate at ``heldout_mean_cosine >= 0.70``.
    """

    def __init__(
        self,
        *,
        train_ratio: float = 0.80,
        max_rank: int | None = None,
        ridge_lambda: float = 1e-3,
        method: str = "procrustes_ridge",
        min_heldout_cosine: float = 0.70,
        seed: int = 42,
    ) -> None:
        if not (0.5 <= train_ratio < 1.0):
            raise ValueError("train_ratio must be in [0.5, 1.0)")
        if method not in {"procrustes_ridge", "procrustes", "ridge"}:
            raise ValueError(f"Unsupported alignment method: {method!r}")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be non-negative")
        self.train_ratio = train_ratio
        self.max_rank = max_rank
        self.ridge_lambda = ridge_lambda
        self.method = method
        self.min_heldout_cosine = min_heldout_cosine
        self.seed = seed

    @staticmethod
    def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
        if ss_tot <= 1e-15:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    @staticmethod
    def _row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        denom = np.maximum(na * nb, 1e-12)
        return np.sum(a * b, axis=1) / denom

    def fit(
        self,
        h_donor: Any,
        h_target: Any,
        *,
        donor_model: str = "donor",
        target_model: str = "target",
    ) -> AlignmentResult:
        hd = _to_numpy(h_donor).astype(np.float64, copy=False)
        ht = _to_numpy(h_target).astype(np.float64, copy=False)
        if hd.ndim != 2 or ht.ndim != 2:
            raise ValueError(f"Expected 2D matrices (N, d); got {hd.shape} and {ht.shape}")
        if hd.shape[0] != ht.shape[0]:
            raise ValueError(f"Sample count mismatch: {hd.shape[0]} vs {ht.shape[0]}")
        n_samples, d_donor = hd.shape
        d_target = ht.shape[1]
        if n_samples < 10:
            raise ValueError(f"Need at least 10 paired spans for 80/20 split; got {n_samples}")

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n_samples)
        n_train = max(2, min(n_samples - 2, int(round(n_samples * self.train_ratio))))
        tr_idx = perm[:n_train]
        va_idx = perm[n_train:]

        hd_tr, ht_tr = hd[tr_idx], ht[tr_idx]
        hd_va, ht_va = hd[va_idx], ht[va_idx]

        mu_d = np.mean(hd_tr, axis=0)
        mu_t = np.mean(ht_tr, axis=0)
        xd = hd_tr - mu_d
        xt = ht_tr - mu_t

        max_possible_rank = min(n_train, d_donor, d_target)
        eff_rank = max_possible_rank if self.max_rank is None else min(self.max_rank, max_possible_rank)
        eff_rank = max(1, eff_rank)

        if self.method == "procrustes":
            # Truncated orthogonal Procrustes on cross-covariance M = Xt^T Xd
            cross = xt.T @ xd
            u_m, s_m, vt_m = np.linalg.svd(cross, full_matrices=False)
            r = min(eff_rank, s_m.size)
            u_r = u_m[:, :r]
            vt_r = vt_m[:r, :]
            # Optional isotropic scale when donor/target norms differ
            xd_frob_sq = float(np.sum(xd * xd))
            scale = float(np.sum(s_m[:r]) / max(xd_frob_sq, 1e-12))
            if abs(scale - 1.0) < 0.05:
                scale = 1.0
            w_align = scale * (u_r @ vt_r)
        else:
            # Truncated SVD Ridge: W_ridge = Xt^T U_d diag(s / (s^2 + lambda)) V_d^T
            u_d, s_d, vt_d = np.linalg.svd(xd, full_matrices=False)
            keep = int(np.sum(s_d > 1e-10))
            r = max(1, min(eff_rank if self.max_rank is not None else min(n_train, d_donor), keep))
            u_r = u_d[:, :r]
            s_r = s_d[:r]
            vt_r = vt_d[:r, :]
            # Scale-normalized ridge penalty so exact rotations retain R^2 > 0.999
            mean_s2 = float(np.mean(s_r**2)) if s_r.size else 1.0
            lam = self.ridge_lambda * max(mean_s2, 1e-12)
            shrink = s_r / (s_r**2 + lam)
            w_ridge = (xt.T @ u_r) * shrink[np.newaxis, :] @ vt_r

            if self.method == "procrustes_ridge":
                # Polar / Procrustes truncation to top eff_rank singular values
                u_w, s_w, vt_w = np.linalg.svd(w_ridge, full_matrices=False)
                r_out = min(eff_rank, s_w.size)
                w_align = (u_w[:, :r_out] * s_w[:r_out][np.newaxis, :]) @ vt_w[:r_out, :]
                eff_rank = r_out
            else:
                w_align = w_ridge
                eff_rank = r

        pred_tr = (hd_tr - mu_d) @ w_align.T + mu_t
        pred_va = (hd_va - mu_d) @ w_align.T + mu_t

        train_r2 = self._r2_score(ht_tr, pred_tr)
        heldout_r2 = self._r2_score(ht_va, pred_va)
        cosines = self._row_cosines(pred_va, ht_va)
        mean_cos = float(np.mean(cosines))
        p10_cos = float(np.percentile(cosines, 10))

        pred_norms = np.linalg.norm(pred_va, axis=1)
        true_norms = np.maximum(np.linalg.norm(ht_va, axis=1), 1e-12)
        norm_ratio = float(np.mean(pred_norms / true_norms))

        finite_ok = (
            math.isfinite(heldout_r2)
            and math.isfinite(mean_cos)
            and math.isfinite(norm_ratio)
        )
        passed = bool(finite_ok and mean_cos >= self.min_heldout_cosine and heldout_r2 > 0.0)
        if passed:
            status = "verified_alignment"
            reason = None
        else:
            status = "rejected_low_alignment"
            if not finite_ok:
                reason = "non-finite alignment metrics"
            elif mean_cos < self.min_heldout_cosine:
                reason = (
                    f"heldout_mean_cosine {mean_cos:.4f} < fail-closed threshold "
                    f"{self.min_heldout_cosine:.2f}"
                )
            else:
                reason = f"heldout_r2 {heldout_r2:.4f} <= 0.0"

        return AlignmentResult(
            donor_model=donor_model,
            target_model=target_model,
            d_donor=d_donor,
            d_target=d_target,
            num_samples=n_samples,
            num_train=n_train,
            num_heldout=int(va_idx.size),
            effective_rank=eff_rank,
            ridge_lambda=self.ridge_lambda,
            method=self.method,
            train_r2=round(train_r2, 6),
            heldout_r2=round(heldout_r2, 6),
            heldout_mean_cosine=round(mean_cos, 6),
            heldout_p10_cosine=round(p10_cos, 6),
            norm_preservation_ratio=round(norm_ratio, 6),
            min_heldout_cosine=self.min_heldout_cosine,
            passed=passed,
            status=status,
            fail_closed_reason=reason,
            w_align=w_align,
            mu_donor=mu_d,
            mu_target=mu_t,
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE Tier-1 Local Causal Miner (Stages 4, 5, 7, 11)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["gap-profile", "causal-localize", "procrustes-align"],
        help="Execution stage to run",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or NPZ file")
    parser.add_argument("--target-input", type=Path, help="Optional target NPZ for procrustes-align")
    parser.add_argument("--out", type=Path, help="Output JSON report path")
    parser.add_argument("--save-align-npz", type=Path, help="Output NPZ path for verified W_align")
    parser.add_argument("--donor-model", default="donor")
    parser.add_argument("--target-model", default="target")
    parser.add_argument("--concept", default="general")
    parser.add_argument("--max-rank", type=int, default=None)
    parser.add_argument("--ridge-lambda", type=float, default=1e-3)
    parser.add_argument("--min-cosine", type=float, default=0.70)
    parser.add_argument("--align-method", default="procrustes_ridge", choices=["procrustes_ridge", "procrustes", "ridge"])
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if args.mode == "gap-profile":
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        items = raw["outcomes"] if isinstance(raw, dict) and "outcomes" in raw else raw
        outcomes = [ProbeOutcome.from_dict(item) for item in items]
        report = ConceptGapProfiler().profile(
            outcomes, donor_model=args.donor_model, target_model=args.target_model
        )
        output_obj = report.to_dict()
        exit_code = 0

    elif args.mode == "causal-localize":
        loaded = load_activation_npz(args.input)
        report = CausalMediationAnalyzer(seed=args.seed).analyze(
            loaded["clean_activations"],
            loaded["probe_labels"],
            corrupted_activations=loaded.get("corrupted_activations"),
            baseline_scores=loaded.get("baseline_scores"),
            donor_model=args.donor_model,
            concept=args.concept,
            include_directions=False,
        )
        output_obj = report.to_dict(include_directions=False)
        exit_code = 0

    else:  # procrustes-align
        with np.load(args.input, allow_pickle=True) as data:
            if "h_donor" in data and "h_target" in data:
                h_donor = data["h_donor"]
                h_target = data["h_target"]
            elif args.target_input is not None:
                h_donor = data["hidden_states"] if "hidden_states" in data else data[data.files[0]]
                with np.load(args.target_input, allow_pickle=True) as tdata:
                    h_target = tdata["hidden_states"] if "hidden_states" in tdata else tdata[tdata.files[0]]
            else:
                raise ValueError("Input NPZ must contain h_donor & h_target, or provide --target-input")

        aligner = ProcrustesRidgeAligner(
            max_rank=args.max_rank,
            ridge_lambda=args.ridge_lambda,
            method=args.align_method,
            min_heldout_cosine=args.min_cosine,
            seed=args.seed,
        )
        result = aligner.fit(
            h_donor, h_target, donor_model=args.donor_model, target_model=args.target_model
        )
        output_obj = result.to_dict()
        if args.save_align_npz is not None and result.passed:
            result.save_npz(args.save_align_npz)
        exit_code = 0 if result.passed else 2

    serialized = json.dumps(output_obj, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
