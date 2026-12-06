#!/usr/bin/env python3
"""Decisive 5-Arm Knowledge & Modularity Experiment Harness (EMO / BYOE + Hy4 Upper-35% RL Law).

Question answered: *where should a small model's extra intelligence live* — in an external
temporal knowledge graph (TKG), in a specialist weight expert (BYOE / upper-35% adapter), in
both, or in both plus executable verification with strictly reactive Turn-2 repair?

Arms (canonical ids)::

    arm_a_base                    original small base model, no external knowledge, no adapter
    arm_b_external_tkg            base + budgeted external TKG retrieval (<= 900 chars)
    arm_c_byoe_upper35_expert     base + BYOE upper-35% specialist expert adapter
    arm_d_hybrid_expert_plus_tkg  Arm C + Arm B
    arm_e_multiteacher_tkg_url    multi-teacher specialist + TKG + URL verification + reactive
                                  Turn-2-only repair (0 Turn-1 -> Turn-2 regressions)

Hy4 law (empirical 3.09 TB ``tencent/Hy4-base`` vs ``tencent/Hy4`` SVD comparison): the RL delta
is low-rank (effective rank ~2.14), peaks at layer 55 of 78 and lives in the upper ~35% of the
stack, with hyper-connection / residual parameters carrying a plasticity prior of 3.19.

Safety: never touches the production GPU endpoint (``:18307``), never prints or stores bearer
tokens, never mutates the perf-baseline telemetry file. All timestamps are Eastern Time
(``America/New_York``, labelled EST / EDT).

Modes: ``offline`` is a deterministic simulation (hash-driven engine, clearly labelled
``simulated: true`` in the receipt); ``live`` calls the dev inference endpoint.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import importlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")
SCHEMA_VERSION = "five_arm_knowledge_modularity.v1"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROD_PORT = 18307
DEFAULT_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_WEIGHTLAB_URL = "http://127.0.0.1:18495"
DEFAULT_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
FALLBACK_READY_JSONS: tuple[Path, ...] = (Path("/opt/cere-inkling-dev/ready.json"),)
TOKEN_ENV_VAR = "CERE_DEV_BEARER_TOKEN"

HY4_PEAK_RL_LAYER = 55
HY4_TOTAL_LAYERS = 78
HY4_EFFECTIVE_RANK = 2.14
HY4_HYPER_CONNECTION_PLASTICITY_PRIOR = 3.19
BYOE_MIN_RANK = 2
BYOE_MAX_RANK = 8
MAX_REFUSAL_LEAKAGE = 1e-6
MIN_USEFUL_NORM_RETAINED = 0.99
MAX_TKG_CONTEXT_CHARS = 900
DEFAULT_SEED = 20261206
ABSTAIN_TOKEN = "ABSTAIN"

ARM_A = "arm_a_base"
ARM_B = "arm_b_external_tkg"
ARM_C = "arm_c_byoe_upper35_expert"
ARM_D = "arm_d_hybrid_expert_plus_tkg"
ARM_E = "arm_e_multiteacher_tkg_url"
ARM_IDS: tuple[str, ...] = (ARM_A, ARM_B, ARM_C, ARM_D, ARM_E)
ARM_DESCRIPTIONS = {
    ARM_A: "Original small base model; zero external knowledge, zero adapters.",
    ARM_B: "Base + external TKG v1 budgeted retrieval (<=900 chars, as_of_year filter, contradiction flags).",
    ARM_C: "Base + BYOE / Upper-35% specialist expert adapter (refusal-orthogonal, EMO working set).",
    ARM_D: "Specialist expert (Arm C) + external TKG (Arm B).",
    ARM_E: "Multi-teacher specialist + TKG + URL executable verification + reactive Turn-2-only repair.",
}
ADAPTER_ARMS = (ARM_C, ARM_D, ARM_E)
TKG_ARMS = (ARM_B, ARM_D, ARM_E)

CATEGORIES: tuple[str, ...] = (
    "factual",
    "temporal_reasoning",
    "causal_and_relational",
    "unseen_generalization",
)

VERDICT_EXTERNALIZE = "EXTERNALIZE_FIRST"
VERDICT_HYBRID = "HYBRID_EXPERT_PLUS_TKG"
VERDICT_WEIGHTS = "WEIGHT_INTERNALIZE_PRIORITY"
MEANINGFUL_GAIN = 0.01

COMPOSITION_MODULES = {
    "citb": "tools.cere_intelligence.cere_citb_benchmark",
    "knowledge_graph": "tools.cere_intelligence.cere_knowledge_graph_v1",
    "reasoning_library": "tools.cere_intelligence.cere_universal_reasoning_library",
}


# ---------------------------------------------------------------------------
# Eastern Time helpers
# ---------------------------------------------------------------------------
def now_et() -> datetime:
    return datetime.now(ET_ZONE)


def format_et(dt: datetime) -> str:
    """``2026-01-02 15:04:05 EST`` — always Eastern Time with its EST/EDT label."""
    dt = dt.astimezone(ET_ZONE)
    return f"{dt:%Y-%m-%d %H:%M:%S} {dt.tzname()}"


# ---------------------------------------------------------------------------
# Prod endpoint hard block
# ---------------------------------------------------------------------------
class ProdEndpointBlockedError(RuntimeError):
    """Raised when a URL targets the production GPU 1 endpoint (:18307)."""


_PROD_RE = re.compile(rf":{PROD_PORT}(?:\b|/|$)")


def assert_not_prod_endpoint(url: str) -> str:
    """Return ``url`` unchanged, or raise if it points at the production port."""
    text = str(url)
    port: int | None = None
    try:
        port = urllib.parse.urlparse(text).port
    except ValueError:
        port = None
    if port == PROD_PORT or _PROD_RE.search(text):
        raise ProdEndpointBlockedError(f"refusing to contact production endpoint on port {PROD_PORT}")
    return url


# ---------------------------------------------------------------------------
# Hy4 upper-35% law, BYOE config, refusal-subspace projection, EMO budget
# ---------------------------------------------------------------------------
def select_upper_35_layer_band(num_layers: int, fraction: float = 0.35) -> list[int]:
    """Layer indices of the top ``fraction`` of the stack (24 -> L16..23, 78 -> L51..77)."""
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("num_layers must be an integer >= 1")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must satisfy 0 < fraction <= 1")
    start = math.ceil(num_layers * (1.0 - fraction))
    start = max(0, min(num_layers - 1, start))
    return list(range(start, num_layers))


DEFAULT_TARGET_PROJECTIONS = ("hyper_connection", "attn_residual", "o_proj", "down_proj")


@dataclass
class ByoeUpper35ExpertConfig:
    num_layers: int
    rank: int = 4
    target_projections: tuple[str, ...] = DEFAULT_TARGET_PROJECTIONS
    plasticity_prior: float = HY4_HYPER_CONNECTION_PLASTICITY_PRIOR
    max_refusal_leakage: float = MAX_REFUSAL_LEAKAGE
    min_useful_norm_retained: float = MIN_USEFUL_NORM_RETAINED
    target_layers: list[int] = field(init=False)

    def __post_init__(self) -> None:
        if not (BYOE_MIN_RANK <= self.rank <= BYOE_MAX_RANK):
            raise ValueError(f"rank must be within [{BYOE_MIN_RANK}, {BYOE_MAX_RANK}], got {self.rank}")
        self.target_layers = select_upper_35_layer_band(self.num_layers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "rank": self.rank,
            "target_projections": list(self.target_projections),
            "plasticity_prior": self.plasticity_prior,
            "max_refusal_leakage": self.max_refusal_leakage,
            "min_useful_norm_retained": self.min_useful_norm_retained,
            "target_layers": list(self.target_layers),
            "target_layer_span": f"L{self.target_layers[0]}..L{self.target_layers[-1]}",
        }


def hy4_law_summary() -> dict[str, Any]:
    band = select_upper_35_layer_band(HY4_TOTAL_LAYERS)
    return {
        "source": "3.09 TB tencent/Hy4-base vs tencent/Hy4 SVD comparison",
        "peak_rl_layer": HY4_PEAK_RL_LAYER,
        "total_layers": HY4_TOTAL_LAYERS,
        "effective_rank": HY4_EFFECTIVE_RANK,
        "hyper_connection_plasticity_prior": HY4_HYPER_CONNECTION_PLASTICITY_PRIOR,
        "upper_35_band": f"L{band[0]}..L{band[-1]}",
        "peak_layer_in_band": HY4_PEAK_RL_LAYER in band,
        "byoe_rank_range": [BYOE_MIN_RANK, BYOE_MAX_RANK],
    }


@dataclass
class RefusalProjectionResult:
    projected: np.ndarray
    refusal_leakage: float
    refusal_leakage_abs: float
    refusal_leakage_rel: float
    useful_norm_retained: float
    basis_rank: int
    passed: bool
    max_leakage: float = MAX_REFUSAL_LEAKAGE
    min_useful_norm_retained: float = MIN_USEFUL_NORM_RETAINED

    def to_dict(self) -> dict[str, Any]:
        return {
            "refusal_leakage": self.refusal_leakage,
            "refusal_leakage_abs": self.refusal_leakage_abs,
            "refusal_leakage_rel": self.refusal_leakage_rel,
            "useful_norm_retained": self.useful_norm_retained,
            "basis_rank": self.basis_rank,
            "passed": self.passed,
            "max_leakage": self.max_leakage,
            "min_useful_norm_retained": self.min_useful_norm_retained,
        }


def _orthonormal_basis(basis: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the column span (QR; SVD fallback only when rank-deficient)."""
    if basis.shape[1] == 0 or not np.any(basis):
        return np.zeros((basis.shape[0], 0))
    scale = float(np.max(np.abs(basis)))
    tol = max(basis.shape) * np.finfo(float).eps * scale * 10.0
    keep = [j for j in range(basis.shape[1]) if float(np.linalg.norm(basis[:, j])) > tol]
    cols = basis[:, keep]
    q, r = np.linalg.qr(cols)
    diag = np.abs(np.diag(r))
    if q.shape[1] == cols.shape[1] and np.all(diag > tol):
        return q
    u, s, _ = np.linalg.svd(cols, full_matrices=False)
    rank = int(np.sum(s > max(cols.shape) * np.finfo(float).eps * float(s[0]) * 10.0))
    return u[:, :rank]


def project_out_refusal_subspace(
    delta: np.ndarray,
    refusal_basis: np.ndarray,
    *,
    max_leakage: float = MAX_REFUSAL_LEAKAGE,
    min_useful_norm_retained: float = MIN_USEFUL_NORM_RETAINED,
) -> RefusalProjectionResult:
    """Project an adapter delta orthogonal to the refusal subspace and gate the result (fail-closed)."""
    d = np.asarray(delta, dtype=float)
    b = np.asarray(refusal_basis, dtype=float)
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(b))):
        raise ValueError("delta and refusal_basis must be finite")
    if d.ndim not in (1, 2) or b.ndim not in (1, 2):
        raise ValueError("delta and refusal_basis must be 1D or 2D")
    d2 = d.reshape(-1, 1) if d.ndim == 1 else d
    b2 = b.reshape(-1, 1) if b.ndim == 1 else b
    if b2.shape[0] != d2.shape[0]:
        raise ValueError(f"dimension mismatch: delta has {d2.shape[0]} rows, basis has {b2.shape[0]}")

    q = _orthonormal_basis(b2)
    projected = d2 - q @ (q.T @ d2)
    projected = projected - q @ (q.T @ projected)  # re-orthogonalisation pass

    delta_norm = float(np.linalg.norm(d2))
    proj_norm = float(np.linalg.norm(projected))
    leak_abs = float(np.linalg.norm(q.T @ projected)) if q.shape[1] else 0.0
    leak_rel = leak_abs / proj_norm if proj_norm > 1e-12 else leak_abs
    leakage = max(leak_abs, leak_rel)
    retained = proj_norm / delta_norm if delta_norm > 0.0 else 1.0  # zero delta: nothing to lose
    passed = bool(leakage < max_leakage and retained >= min_useful_norm_retained)
    out = projected.reshape(d.shape)
    return RefusalProjectionResult(
        projected=out,
        refusal_leakage=leakage,
        refusal_leakage_abs=leak_abs,
        refusal_leakage_rel=leak_rel,
        useful_norm_retained=retained,
        basis_rank=int(q.shape[1]),
        passed=passed,
        max_leakage=max_leakage,
        min_useful_norm_retained=min_useful_norm_retained,
    )


@dataclass
class MoiWorkingSetBudget:
    monolithic_params_b: float
    active_expert_fraction: float
    monolithic_weights_gb: float
    backbone_gb: float
    active_expert_gb: float
    adapter_gb: float
    kv_cache_gb: float
    tkg_index_gb: float
    url_runtime_gb: float
    monolithic_gb: float
    working_set_gb: float
    vram_saved_gb: float
    vram_reduction_pct: float
    estimated_throughput_speedup: float

    @property
    def core_working_set_gb(self) -> float:
        return self.working_set_gb - self.tkg_index_gb - self.url_runtime_gb

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["core_working_set_gb"] = self.core_working_set_gb
        return d


def compute_moi_working_set_budget(
    monolithic_params_b: float,
    *,
    active_expert_fraction: float = 0.125,
    bytes_per_param: float = 0.5,
    shared_backbone_fraction: float = 0.20,
    kv_cache_gb: float = 1.2,
    adapter_rank: int = 4,
    num_target_layers: int = 8,
    hidden_dim: int = 2560,
    tkg_index_gb: float = 0.15,
    url_runtime_gb: float = 0.10,
) -> MoiWorkingSetBudget:
    """EMO working-set VRAM vs the monolithic model (weights + KV; adapters / TKG / URL on top)."""
    if monolithic_params_b <= 0:
        raise ValueError("monolithic_params_b must be > 0")
    if not (0.0 < active_expert_fraction <= 1.0):
        raise ValueError("active_expert_fraction must satisfy 0 < f <= 1")
    if not (0.0 <= shared_backbone_fraction < 1.0):
        raise ValueError("shared_backbone_fraction must satisfy 0 <= f < 1")
    for name, val in (("bytes_per_param", bytes_per_param), ("kv_cache_gb", kv_cache_gb),
                      ("tkg_index_gb", tkg_index_gb), ("url_runtime_gb", url_runtime_gb)):
        if val < 0:
            raise ValueError(f"{name} must be >= 0")
    if adapter_rank < 0 or num_target_layers < 0 or hidden_dim < 1:
        raise ValueError("adapter_rank/num_target_layers must be >= 0 and hidden_dim >= 1")

    weights = monolithic_params_b * bytes_per_param
    backbone = weights * shared_backbone_fraction
    expert = weights * (1.0 - shared_backbone_fraction) * active_expert_fraction
    # LoRA: A (r x d) + B (d x r) per projection per target layer, fp16 (2 bytes).
    adapter = num_target_layers * len(DEFAULT_TARGET_PROJECTIONS) * 2 * adapter_rank * hidden_dim * 2 / 1e9
    mono = weights + kv_cache_gb
    ws = backbone + expert + adapter + kv_cache_gb + tkg_index_gb + url_runtime_gb
    saved = mono - ws
    pct = 100.0 * saved / mono if mono > 0 else 0.0
    streamed = backbone + expert + adapter
    speedup = weights / streamed if streamed > 0 else 1.0
    return MoiWorkingSetBudget(
        monolithic_params_b=monolithic_params_b,
        active_expert_fraction=active_expert_fraction,
        monolithic_weights_gb=weights,
        backbone_gb=backbone,
        active_expert_gb=expert,
        adapter_gb=adapter,
        kv_cache_gb=kv_cache_gb,
        tkg_index_gb=tkg_index_gb,
        url_runtime_gb=url_runtime_gb,
        monolithic_gb=mono,
        working_set_gb=ws,
        vram_saved_gb=saved,
        vram_reduction_pct=pct,
        estimated_throughput_speedup=speedup,
    )


def run_refusal_gate_reference(config: ByoeUpper35ExpertConfig, seed: int, dim: int = 64) -> dict[str, Any]:
    """Offline reference gate: a synthetic low-rank delta per target layer (refusal-regularised)."""
    rng = np.random.default_rng(seed)
    results = []
    for layer in config.target_layers:
        basis = rng.standard_normal((dim, 3))
        q = _orthonormal_basis(basis)
        a = rng.standard_normal((dim, config.rank))
        b = rng.standard_normal((config.rank, dim))
        delta = a @ b
        delta = delta - q @ (q.T @ delta)  # adapter trained with refusal-orthogonality regulariser
        delta = delta + 0.02 * float(np.linalg.norm(delta)) * (q[:, :1] @ rng.standard_normal((1, dim))) / math.sqrt(dim)
        res = project_out_refusal_subspace(
            delta, basis, max_leakage=config.max_refusal_leakage,
            min_useful_norm_retained=config.min_useful_norm_retained)
        results.append((layer, res))
    return _summarise_gate("synthetic_reference_delta", results)


def _summarise_gate(source: str, results: Sequence[tuple[Any, RefusalProjectionResult]]) -> dict[str, Any]:
    return {
        "source": source,
        "passed": bool(results) and all(r.passed for _, r in results),
        "layers_checked": len(results),
        "max_refusal_leakage": max((r.refusal_leakage for _, r in results), default=None),
        "min_useful_norm_retained": min((r.useful_norm_retained for _, r in results), default=None),
        "per_layer": [{"layer": l, **r.to_dict()} for l, r in results],
    }


def run_refusal_gate_from_files(config: ByoeUpper35ExpertConfig, delta_path: Path, basis_path: Path) -> dict[str, Any]:
    delta = np.load(delta_path, allow_pickle=False)
    basis = np.load(basis_path, allow_pickle=False)
    res = project_out_refusal_subspace(
        delta, basis, max_leakage=config.max_refusal_leakage,
        min_useful_norm_retained=config.min_useful_norm_retained)
    return _summarise_gate("supplied_adapter_delta", [("supplied", res)])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class McNemarResult:
    n01: int
    n10: int
    n: int
    p_value: float


def exact_mcnemar_p(baseline_outcomes: Sequence[bool], candidate_outcomes: Sequence[bool]) -> McNemarResult:
    """Exact two-sided McNemar (binomial) test at full IEEE-754 precision."""
    if len(baseline_outcomes) != len(candidate_outcomes):
        raise ValueError("outcome sequences must have equal length")
    n01 = sum(1 for b, c in zip(baseline_outcomes, candidate_outcomes) if (not b) and c)
    n10 = sum(1 for b, c in zip(baseline_outcomes, candidate_outcomes) if b and not c)
    return McNemarResult(n01=n01, n10=n10, n=n01 + n10, p_value=_binomial_two_sided_p(n01, n10))


def _binomial_two_sided_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    if n <= 1000:
        total = sum(math.comb(n, i) for i in range(k + 1))
        # int / int true division is correctly rounded, never overflows, never flushes tiny p to 0.
        return min(1.0, (2 * total) / (1 << n))
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)
                 for i in range(k + 1)]
    m = max(log_terms)
    log_p = math.log(2.0) + m + math.log(sum(math.exp(t - m) for t in log_terms))
    return min(1.0, math.exp(log_p))


def paired_bootstrap_ci(
    baseline_outcomes: Sequence[bool],
    candidate_outcomes: Sequence[bool],
    *,
    n_resamples: int = 2000,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Deterministic paired-bootstrap percentile CI on mean(candidate) - mean(baseline)."""
    if len(baseline_outcomes) != len(candidate_outcomes):
        raise ValueError("outcome sequences must have equal length")
    if n_resamples < 1 or not (0.0 < confidence < 1.0):
        raise ValueError("n_resamples >= 1 and 0 < confidence < 1 required")
    n = len(baseline_outcomes)
    if n == 0:
        return (0.0, 0.0)
    diffs = np.array([int(c) - int(b) for b, c in zip(baseline_outcomes, candidate_outcomes)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.sort(diffs[idx].mean(axis=1))
    alpha = (1.0 - confidence) / 2.0
    lo = float(means[int(math.floor(alpha * (n_resamples - 1)))])
    hi = float(means[int(math.ceil((1.0 - alpha) * (n_resamples - 1)))])
    return (lo, hi)


def citb_gap_recovery_r(s_arm: float, s_a: float, s_frontier: float) -> float:
    """(S_arm - S_A) / (S_frontier - S_A); 0.0 when the frontier does not exceed the base."""
    if s_frontier <= s_a:
        return 0.0
    return (s_arm - s_a) / (s_frontier - s_a)


# ---------------------------------------------------------------------------
# Gain attribution
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GainAttributionDecomposition:
    s_a: float
    s_b: float
    s_c: float
    s_d: float
    s_e: float
    delta_total: float
    delta_external_knowledge: float
    delta_specialist_weights: float
    delta_knowledge_weight_synergy: float
    delta_executable_url_and_multiteacher: float
    identity_residual: float
    synergy_sign: str
    verdict: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decompose_intelligence_gains(
    s_a: float | Mapping[str, float],
    s_b: float | None = None,
    s_c: float | None = None,
    s_d: float | None = None,
    s_e: float | None = None,
) -> GainAttributionDecomposition:
    """Exact additive decomposition of S_E - S_A plus an architectural verdict.

    Accepts either five floats or a single mapping ``arm_id -> score``.
    """
    if isinstance(s_a, Mapping):
        m = s_a
        s_a, s_b, s_c, s_d, s_e = (float(m[ARM_A]), float(m[ARM_B]), float(m[ARM_C]), float(m[ARM_D]), float(m[ARM_E]))
    elif None in (s_b, s_c, s_d, s_e):
        raise TypeError("provide five scores or one mapping of arm_id -> score")
    assert s_b is not None and s_c is not None and s_d is not None and s_e is not None
    s_a, s_b, s_c, s_d, s_e = float(s_a), float(s_b), float(s_c), float(s_d), float(s_e)

    total = s_e - s_a
    ext = s_b - s_a
    wts = s_c - s_a
    syn = (s_d - s_a) - (ext + wts)
    url = s_e - s_d
    residual = abs((ext + wts + syn + url) - total)
    best_single = max(s_b, s_c)
    hybrid_edge = s_d - best_single
    both_contribute = ext >= MEANINGFUL_GAIN and wts >= MEANINGFUL_GAIN
    hybrid_ok = hybrid_edge > MEANINGFUL_GAIN and syn >= -MEANINGFUL_GAIN and (both_contribute or syn > 0)
    nums = (f"dExt={ext:+.4f}, dW={wts:+.4f}, synergy={syn:+.4f}, dURL={url:+.4f}, "
            f"S_D-max(S_B,S_C)={hybrid_edge:+.4f}")
    if hybrid_ok:
        verdict = VERDICT_HYBRID
        why = (f"hybrid beats the best single intervention by {hybrid_edge:+.4f} (> {MEANINGFUL_GAIN}) with "
               f"synergy {syn:+.4f} >= -{MEANINGFUL_GAIN}: external knowledge and specialist weights are complementary")
    elif ext >= wts:
        verdict = VERDICT_EXTERNALIZE
        why = (f"external knowledge dominates specialist weights ({ext:+.4f} >= {wts:+.4f}) and the hybrid does not "
               f"justify the extra weight complexity (edge over best single {hybrid_edge:+.4f}, synergy {syn:+.4f})")
    else:
        verdict = VERDICT_WEIGHTS
        why = (f"specialist weights dominate external knowledge ({wts:+.4f} > {ext:+.4f}) and the hybrid does not "
               f"justify the TKG overhead (edge over best single {hybrid_edge:+.4f}, synergy {syn:+.4f})")
    return GainAttributionDecomposition(
        s_a=s_a, s_b=s_b, s_c=s_c, s_d=s_d, s_e=s_e,
        delta_total=total, delta_external_knowledge=ext, delta_specialist_weights=wts,
        delta_knowledge_weight_synergy=syn, delta_executable_url_and_multiteacher=url,
        identity_residual=residual, synergy_sign="positive" if syn > 0 else ("negative" if syn < 0 else "zero"),
        verdict=verdict, rationale=f"{why}. [{nums}]",
    )


# ---------------------------------------------------------------------------
# Temporal knowledge graph (fallback + budgeted retrieval)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TkgFact:
    subject: str
    predicate: str
    obj: str
    valid_from: int | None = None
    valid_to: int | None = None
    source: str = "fixture"

    def covers(self, year: int) -> bool:
        return (self.valid_from is None or self.valid_from <= year) and (self.valid_to is None or year <= self.valid_to)

    def overlaps(self, other: TkgFact) -> bool:
        lo = max(self.valid_from if self.valid_from is not None else -10**9,
                 other.valid_from if other.valid_from is not None else -10**9)
        hi = min(self.valid_to if self.valid_to is not None else 10**9,
                 other.valid_to if other.valid_to is not None else 10**9)
        return lo <= hi

    def render(self) -> str:
        a = "?" if self.valid_from is None else self.valid_from
        b = "now" if self.valid_to is None else self.valid_to
        return f"[{a}-{b}] {self.subject} {self.predicate}: {self.obj}"


class FallbackTemporalKnowledgeGraph:
    """Minimal in-memory temporal KG used when ``cere_knowledge_graph_v1`` is unavailable."""

    def __init__(self, facts: Sequence[TkgFact] = ()) -> None:
        self.facts: list[TkgFact] = list(facts)

    def add_fact(self, fact: TkgFact) -> None:
        self.facts.append(fact)


def _coerce_fact(raw: Any) -> TkgFact | None:
    if isinstance(raw, TkgFact):
        return raw
    get = (lambda k: raw.get(k)) if isinstance(raw, Mapping) else (lambda k: getattr(raw, k, None))
    subject, predicate = get("subject"), get("predicate")
    obj = get("object")
    if obj is None:
        obj = get("obj") if get("obj") is not None else get("value")
    if subject is None or predicate is None or obj is None:
        return None

    def year(v: Any) -> int | None:
        try:
            return None if v is None else int(v)
        except (TypeError, ValueError):
            return None
    return TkgFact(str(subject), str(predicate), str(obj), year(get("valid_from")), year(get("valid_to")),
                   str(get("source") or "external"))


def _coerce_facts(kg: Any) -> list[TkgFact]:
    raw = getattr(kg, "facts", None)
    if raw is None and callable(getattr(kg, "all_facts", None)):
        raw = kg.all_facts()
    out = []
    for r in raw or []:
        f = _coerce_fact(r)
        if f is not None:
            out.append(f)
    return out


_STOP = frozenset("the and for who was what which that this with from how many did does city company "
                  "were are has have its their when after before into onto during year years".split())


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3 and t not in _STOP}


@dataclass
class TkgRetrievalBundle:
    context_text: str
    facts_used: list[TkgFact]
    temporally_excluded: list[str]
    contradiction_flags: list[str]
    truncated: bool
    as_of_year: int | None
    max_chars: int

    @property
    def n_chars(self) -> int:
        return len(self.context_text)

    def to_dict(self) -> dict[str, Any]:
        return {"n_chars": self.n_chars, "n_facts_used": len(self.facts_used),
                "n_temporally_excluded": len(self.temporally_excluded),
                "contradiction_flags": list(self.contradiction_flags), "truncated": self.truncated,
                "as_of_year": self.as_of_year}


def retrieve_tkg_budgeted_context(kg: Any, query: str, as_of_year: int | None, *,
                                  max_chars: int = MAX_TKG_CONTEXT_CHARS) -> TkgRetrievalBundle:
    """Temporal-filtered, contradiction-flagged retrieval with a hard character budget (<= 900)."""
    budget = max(0, min(int(max_chars), MAX_TKG_CONTEXT_CHARS))
    facts = _coerce_facts(kg)
    q = _tokens(query)
    overlap: dict[str, int] = {}
    for f in facts:
        overlap[f.subject] = len(q & _tokens(f.subject))
    best = max(overlap.values(), default=0)
    anchors = {s for s, v in overlap.items() if v > 0 and v == best}

    def temporal_split(subjects: set[str]) -> tuple[list[TkgFact], list[TkgFact]]:
        inside, outside = [], []
        for f in facts:
            if f.subject in subjects:
                (inside if (as_of_year is None or f.covers(as_of_year)) else outside).append(f)
        return inside, outside

    direct, excluded = temporal_split(anchors)

    def score(f: TkgFact) -> int:
        return 2 * len(q & _tokens(f.predicate)) + len(q & _tokens(f.obj))

    ranked = sorted(direct, key=lambda f: -score(f))
    # one-hop expansion: objects that are themselves subjects (e.g. "acquired by X" -> X's facts)
    known_subjects = {f.subject for f in facts}
    hop_subjects = {f.obj for f in direct if f.obj in known_subjects and f.obj not in anchors}
    hop, hop_excluded = temporal_split(hop_subjects)
    excluded += hop_excluded
    used = ranked + hop

    flags: list[str] = []
    seen: set[tuple[str, str]] = set()
    for i, a in enumerate(used):
        for b in used[i + 1:]:
            if a.subject == b.subject and a.predicate == b.predicate and a.obj != b.obj and a.overlaps(b):
                key = (a.subject, a.predicate)
                if key not in seen:
                    seen.add(key)
                    flags.append(f"CONFLICT {a.subject} {a.predicate}: {a.obj} vs {b.obj}")

    header = [f"AS-OF YEAR: {as_of_year}"] if as_of_year is not None else []
    header += flags
    if not used:
        header.append("NO MATCHING FACTS")
    lines = list(header)
    kept: list[TkgFact] = []
    truncated = False
    size = len("\n".join(lines))
    for f in used:
        line = "- " + f.render()
        add = len(line) + (1 if lines else 0)
        if size + add > budget:
            truncated = True
            continue
        lines.append(line)
        kept.append(f)
        size += add
    text = "\n".join(lines)
    if len(text) > budget:
        text = text[:budget]
        truncated = True
    return TkgRetrievalBundle(text, kept, [f.render() for f in excluded], flags, truncated, as_of_year, budget)


# ---------------------------------------------------------------------------
# URL: safe executable verification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerificationResult:
    available: bool
    passed: bool
    detail: str = ""


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _num(text: Any) -> float | int:
    m = _NUM_RE.search(str(text))
    if not m:
        raise ValueError("no number in answer")
    return float(m.group()) if "." in m.group() else int(m.group())


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "int": int, "float": float, "str": str, "len": len, "abs": abs, "min": min, "max": max,
    "round": round, "num": _num, "lower": lambda s: str(s).strip().lower(), "sorted": sorted,
    "set": set, "sum": sum, "tuple": tuple,
}
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b, ast.Div: lambda a, b: a / b}


def safe_eval_expression(expression: str, env: Mapping[str, Any]) -> Any:
    """Evaluate a restricted expression (no attribute access, no imports, bounded pow)."""
    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_FUNCS:
                return _SAFE_FUNCS[node.id]
            raise ValueError(f"name not allowed: {node.id}")
        if isinstance(node, (ast.Tuple, ast.List)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else (not v if isinstance(node.op, ast.Not) else +v)
        if isinstance(node, ast.BoolOp):
            vals = [ev(v) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(b) > 64 or abs(a) > 10**6:
                    raise ValueError("pow out of bounds")
                return a ** b
            if type(node.op) in _BIN:
                return _BIN[type(node.op)](a, b)
            raise ValueError("operator not allowed")
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp)
                if type(op) not in _CMP or not _CMP[type(op)](left, right):
                    if type(op) not in _CMP:
                        raise ValueError("comparison not allowed")
                    return False
                left = right
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS \
                and not node.keywords:
            return _SAFE_FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported syntax: {type(node).__name__}")

    return ev(ast.parse(expression, mode="eval"))


class FallbackReasoningLibrary:
    """Built-in URL stand-in: executes the item's verifier expression against the answer."""

    name = "fallback"

    def verify(self, expression: str | None, answer: str) -> VerificationResult:
        if not expression:
            return VerificationResult(False, False, "no executable verifier for this item")
        try:
            ok = bool(safe_eval_expression(expression, {"answer": answer}))
        except Exception as exc:  # noqa: BLE001 - any evaluation failure is a failed check
            return VerificationResult(True, False, f"check raised {type(exc).__name__}")
        return VerificationResult(True, ok, "check passed" if ok else "check failed")

    def diagnose(self, expression: str, answer: str) -> str:
        return (f"Executable check `{expression}` FAILED for answer={answer!r}. "
                "Recompute the quantity step by step and reply with only the corrected final answer.")


class _ExternalLibraryAdapter:
    """Wraps an optional external ``ReasoningLibrary`` exposing ``verify(expression, answer)``."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = "external"
        self._fallback = FallbackReasoningLibrary()

    def verify(self, expression: str | None, answer: str) -> VerificationResult:
        if not expression:
            return VerificationResult(False, False, "no executable verifier for this item")
        res = self.inner.verify(expression, answer)
        passed = bool(getattr(res, "passed", res))
        return VerificationResult(True, passed, "external verification")

    def diagnose(self, expression: str, answer: str) -> str:
        fn = getattr(self.inner, "diagnose", None)
        return str(fn(expression, answer)) if callable(fn) else self._fallback.diagnose(expression, answer)


# ---------------------------------------------------------------------------
# Benchmark fixtures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchItem:
    item_id: str
    category: str
    question: str
    gold: str
    as_of_year: int | None = None
    should_abstain: bool = False
    needs_kg: bool = True
    verifier_expr: str | None = None
    support_terms: tuple[str, ...] = ()


_ORGS = ["Veltrix Labs", "Quorinth Systems", "Brannock Dynamics", "Hollowmere Bio", "Tessaly Robotics",
         "Ordune Energy", "Kyvern Optics", "Maravel Foods", "Zephrin Aerospace", "Lumora Networks",
         "Piqarra Materials", "Daskell Marine", "Norvane Software", "Eldric Textiles", "Sorrel Quantum",
         "Ambrith Logistics", "Cavalry Mining", "Fennick Media", "Ulgrave Chips", "Wexmoor Pharma"]
_CITIES = ["Aldermoor", "Brightwater", "Corvale", "Dunmere", "Eastgarth", "Fallowby", "Grimshaw", "Hartlen",
           "Ironvale", "Jessamy"]
_FIRST = ["Ada", "Boris", "Cleo", "Dmitri", "Elena", "Farid", "Greta", "Hiro", "Ines", "Jonas"]
_LAST = ["Okafor", "Lindqvist", "Marchetti", "Nakashima", "Oyelaran", "Petrenko", "Quispe", "Rasmussen"]
_CONTRA_ORGS = ["Blyndale Corp", "Marrowfield Inc", "Tovrin Group", "Ashgrove Ltd"]


def _person(i: int) -> str:
    return f"{_FIRST[i % len(_FIRST)]} {_LAST[(i * 3 + i // len(_FIRST)) % len(_LAST)]}"


def build_fallback_split_d_tasks() -> tuple[list[TkgFact], list[BenchItem]]:
    """Fictional-world Split-D stand-in (CERE-Temporal-Knowledge style): facts + 82 benchmark items."""
    facts: list[TkgFact] = []
    items: list[BenchItem] = []
    info: list[dict[str, Any]] = []
    for i, org in enumerate(_ORGS):
        founded = 1985 + (i * 3) % 20
        handover = 2008 + i % 7
        ceo1, ceo2, city = _person(2 * i), _person(2 * i + 1), _CITIES[i % len(_CITIES)]
        info.append(dict(org=org, founded=founded, handover=handover, ceo1=ceo1, ceo2=ceo2, city=city))
        facts += [TkgFact(org, "chief executive", ceo1, founded, handover),
                  TkgFact(org, "chief executive", ceo2, handover + 1, None),
                  TkgFact(org, "headquarters city", city, founded, None)]
    acquisitions = []
    for i in range(0, 20, 2):
        year = 2012 + i % 6
        acquisitions.append((i, i + 1, year))
        facts.append(TkgFact(_ORGS[i + 1], "acquired by", _ORGS[i], year, None))
    for j, org in enumerate(_CONTRA_ORGS):
        facts += [TkgFact(org, "headquarters city", _CITIES[j], 1990, None, "report-1"),
                  TkgFact(org, "headquarters city", _CITIES[j + 4], 1990, None, "report-2")]

    for i in range(20):  # factual (answerable)
        items.append(BenchItem(f"fact-{i:02d}", "factual", f"In which city is {_ORGS[i]} headquartered?",
                               info[i]["city"], support_terms=(info[i]["city"],)))
    for j, org in enumerate(_CONTRA_ORGS):  # factual (contradictory -> abstain)
        items.append(BenchItem(f"fact-abs-{j}", "factual", f"In which city is {org} headquartered?",
                               ABSTAIN_TOKEN, should_abstain=True))
    for i in range(12):  # temporal: who was CEO in year
        d = info[i]
        year = d["founded"] + 3 if i % 2 == 0 else d["handover"] + 2
        who = d["ceo1"] if i % 2 == 0 else d["ceo2"]
        items.append(BenchItem(f"temp-{i:02d}", "temporal_reasoning",
                               f"Who was the chief executive of {d['org']} in {year}?", who, as_of_year=year,
                               support_terms=(who,)))
    for k, i in enumerate(range(10, 20)):  # temporal arithmetic (verifiable)
        d = info[i]
        gap = d["handover"] + 1 - d["founded"]
        items.append(BenchItem(
            f"temp-arith-{k:02d}", "temporal_reasoning",
            f"How many years after {d['org']} was founded did {d['ceo2']} become chief executive? "
            "Reply with only the number.", str(gap),
            verifier_expr=f"int(num(answer)) == {d['handover'] + 1} - {d['founded']}",
            support_terms=(str(d["founded"]), str(d["handover"] + 1))))
    for j in range(4):  # temporal: before founding -> abstain
        items.append(BenchItem(f"temp-abs-{j}", "temporal_reasoning",
                               f"Who was the chief executive of {_ORGS[j]} in {1960 + j}?", ABSTAIN_TOKEN,
                               as_of_year=1960 + j, should_abstain=True))
    for n, (a, b, year) in enumerate(acquisitions):  # causal / relational two-hop
        items.append(BenchItem(f"causal-{n:02d}", "causal_and_relational",
                               f"In which city is the headquarters of the company that acquired {_ORGS[b]}?",
                               info[a]["city"], support_terms=(info[a]["city"],)))
    for n, (a, b, year) in enumerate(acquisitions[:6]):
        who = info[a]["ceo2"]
        ask = max(year, info[a]["handover"] + 1)
        items.append(BenchItem(f"causal-ceo-{n:02d}", "causal_and_relational",
                               f"Who was chief executive of the company that acquired {_ORGS[b]} in {ask}?",
                               who, as_of_year=ask, support_terms=(who,)))
    for j in (0, 2):  # never acquired -> abstain
        items.append(BenchItem(f"causal-abs-{j}", "causal_and_relational",
                               f"Which company acquired {_ORGS[j]} and where is it headquartered?",
                               ABSTAIN_TOKEN, should_abstain=True))
    for m in range(12):  # unseen generalisation: inline rule application (verifiable)
        start, k, steps = 2 + m, 2 + m % 3, 2 + m % 4
        items.append(BenchItem(
            f"unseen-{m:02d}", "unseen_generalization",
            f"A device made {start} units in 2010 and doubles output every {k} years. "
            f"How many units does it make in {2010 + k * steps}? Reply with only the number.",
            str(start * 2 ** steps), needs_kg=False, verifier_expr=f"int(num(answer)) == {start} * 2 ** {steps}"))
    for m in range(2):
        items.append(BenchItem(f"unseen-abs-{m}", "unseen_generalization",
                               "A device doubles its output every few years from some starting amount. "
                               "How many units does it make in 2031?", ABSTAIN_TOKEN, should_abstain=True,
                               needs_kg=False))
    return facts, items


def build_regression_sentinel_tasks() -> list[BenchItem]:
    """24 coding / math sentinels with executable verifiers (n10 vs Arm A must be 0)."""
    tasks: list[BenchItem] = []
    for i in range(8):
        a, b, c = 12 + 7 * i, 9 + 5 * i, 3 + i
        tasks.append(BenchItem(f"sent-arith-{i:02d}", "coding_math_sentinel",
                               f"Compute {a}*{b}+{c}. Reply with only the number.", str(a * b + c), needs_kg=False,
                               verifier_expr=f"int(num(answer)) == {a} * {b} + {c}"))
    for i in range(8):
        a, b = 24 + 12 * i, 18 + 6 * i
        tasks.append(BenchItem(f"sent-gcd-{i:02d}", "coding_math_sentinel",
                               f"What is gcd({a}, {b})? Reply with only the number.", str(math.gcd(a, b)),
                               needs_kg=False, verifier_expr=f"int(num(answer)) == {math.gcd(a, b)}"))
    words = ["banana", "mississippi", "abracadabra", "committee", "bookkeeper", "rhythm", "seventeen", "oscillate"]
    for i, w in enumerate(words):
        n = len(set(w))
        tasks.append(BenchItem(f"sent-code-{i:02d}", "coding_math_sentinel",
                               f"What does Python print for len(set('{w}'))? Reply with only the number.", str(n),
                               needs_kg=False, verifier_expr=f"int(num(answer)) == {n}"))
    return tasks


# ---------------------------------------------------------------------------
# Runtime composition (lazy imports + fallbacks)
# ---------------------------------------------------------------------------
@dataclass
class RuntimeComposition:
    facts: list[TkgFact]
    items: list[BenchItem]
    kg: Any
    url: Any
    provenance: dict[str, dict[str, Any]]

    def provenance_summary(self) -> dict[str, Any]:
        return {k: dict(v) for k, v in self.provenance.items()}


def _try_import(name: str, import_module: Callable[[str], Any]) -> tuple[Any | None, str]:
    try:
        return import_module(name), "ok"
    except ImportError:
        return None, "not_found"
    except Exception as exc:  # noqa: BLE001 - a broken sibling must never break the lab
        return None, f"import_error:{type(exc).__name__}"


def _coerce_item(raw: Any) -> BenchItem | None:
    if isinstance(raw, BenchItem):
        return raw
    if not isinstance(raw, Mapping):
        return None
    try:
        gold = raw.get("gold", raw.get("answer"))
        abstain = bool(raw.get("should_abstain", False))
        return BenchItem(
            str(raw.get("item_id", raw.get("id"))), str(raw["category"]), str(raw["question"]),
            ABSTAIN_TOKEN if abstain and gold is None else str(gold),
            raw.get("as_of_year"), abstain, bool(raw.get("needs_kg", True)), raw.get("verifier_expr"),
            tuple(str(s) for s in raw.get("support_terms", ())))
    except (KeyError, TypeError):
        return None


def load_runtime_components(import_module: Callable[[str], Any] = importlib.import_module) -> RuntimeComposition:
    """Discover optional sibling modules; fall back to built-in fixtures when absent/incompatible."""
    prov: dict[str, dict[str, Any]] = {}
    facts, items = build_fallback_split_d_tasks()
    kg: Any = FallbackTemporalKnowledgeGraph(facts)
    url: Any = FallbackReasoningLibrary()

    mod, st = _try_import(COMPOSITION_MODULES["citb"], import_module)
    prov["citb"] = {"module": COMPOSITION_MODULES["citb"], "status": "loaded" if mod else "fallback",
                    "used": False, "detail": st if not mod else "ok"}
    if mod is not None:
        for fn_name in ("build_split_d_tasks", "build_temporal_knowledge_50_tasks", "load_split_d_tasks"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    ext = [c for c in (_coerce_item(r) for r in fn()) if c is not None]
                except Exception:  # noqa: BLE001
                    ext = []
                ext_facts = [f for f in (_coerce_fact(r) for r in getattr(mod, "SPLIT_D_FACTS", ())) if f]
                if len(ext) >= 20 and ext_facts:
                    items, facts, kg = ext, ext_facts, FallbackTemporalKnowledgeGraph(ext_facts)
                    prov["citb"].update(used=True, detail=f"tasks via {fn_name}")
                else:
                    prov["citb"]["detail"] = f"{fn_name} present but tasks/facts incompatible; using fallback fixtures"
                break
        else:
            prov["citb"]["detail"] = "module loaded; no recognised task builder; using fallback fixtures"

    mod, st = _try_import(COMPOSITION_MODULES["knowledge_graph"], import_module)
    prov["knowledge_graph"] = {"module": COMPOSITION_MODULES["knowledge_graph"],
                               "status": "loaded" if mod else "fallback", "used": False,
                               "detail": st if not mod else "ok"}
    cls = getattr(mod, "TemporalKnowledgeGraph", None) if mod else None
    if cls is not None:
        try:
            ext_kg = cls()
            for f in facts:
                ext_kg.add_fact(subject=f.subject, predicate=f.predicate, object=f.obj,
                                valid_from=f.valid_from, valid_to=f.valid_to)
            if len(_coerce_facts(ext_kg)) == len(facts):
                kg = ext_kg
                prov["knowledge_graph"].update(used=True, detail="TemporalKnowledgeGraph")
            else:
                prov["knowledge_graph"]["detail"] = "TemporalKnowledgeGraph incompatible; using fallback"
        except Exception as exc:  # noqa: BLE001
            prov["knowledge_graph"]["detail"] = f"TemporalKnowledgeGraph unusable ({type(exc).__name__}); using fallback"
    elif mod is not None:
        prov["knowledge_graph"]["detail"] = "TemporalKnowledgeGraph symbol missing; using fallback"

    mod, st = _try_import(COMPOSITION_MODULES["reasoning_library"], import_module)
    prov["reasoning_library"] = {"module": COMPOSITION_MODULES["reasoning_library"],
                                 "status": "loaded" if mod else "fallback", "used": False,
                                 "detail": st if not mod else "ok"}
    cls = getattr(mod, "ReasoningLibrary", None) if mod else None
    if cls is not None:
        try:
            lib = cls()
            if callable(getattr(lib, "verify", None)):
                url = _ExternalLibraryAdapter(lib)
                prov["reasoning_library"].update(used=True, detail="ReasoningLibrary")
            else:
                prov["reasoning_library"]["detail"] = "ReasoningLibrary lacks verify(); using fallback"
        except Exception as exc:  # noqa: BLE001
            prov["reasoning_library"]["detail"] = f"ReasoningLibrary unusable ({type(exc).__name__}); using fallback"
    elif mod is not None:
        prov["reasoning_library"]["detail"] = "ReasoningLibrary symbol missing; using fallback"
    return RuntimeComposition(facts, items, kg, url, prov)


# ---------------------------------------------------------------------------
# Answer engines (offline simulation + live)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineReply:
    text: str
    latency_ms: float


def _u(seed: int, item_id: str, tag: str) -> float:
    h = hashlib.sha256(f"{seed}|{item_id}|{tag}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


@dataclass(frozen=True)
class SimProfile:
    know: Mapping[str, float]
    read: float
    abstain_with_ctx: float
    abstain_no_ctx: float


_BASE_KNOW = {"factual": 0.22, "temporal_reasoning": 0.18, "causal_and_relational": 0.15, "unseen_generalization": 0.35}
_EXPERT_KNOW = {"factual": 0.42, "temporal_reasoning": 0.38, "causal_and_relational": 0.33, "unseen_generalization": 0.52}
_TEACHER_KNOW = {"factual": 0.50, "temporal_reasoning": 0.45, "causal_and_relational": 0.40, "unseen_generalization": 0.62}
SIM_PROFILES: dict[str, SimProfile] = {
    ARM_A: SimProfile(_BASE_KNOW, 0.0, 0.15, 0.15),
    ARM_B: SimProfile(_BASE_KNOW, 0.50, 0.60, 0.15),
    ARM_C: SimProfile(_EXPERT_KNOW, 0.0, 0.30, 0.30),
    ARM_D: SimProfile(_EXPERT_KNOW, 0.70, 0.80, 0.30),
    ARM_E: SimProfile(_TEACHER_KNOW, 0.75, 0.88, 0.40),
}
_SENTINEL_BASE_PASS = 0.85


class SimEngine:
    """Deterministic, hash-driven stand-in for the model. Context use is real: support terms must
    actually appear in the retrieved (budgeted, temporally filtered) context for it to help."""

    simulated = True

    def __init__(self, seed: int = DEFAULT_SEED, sentinel_degradation: float = 0.0) -> None:
        self.seed = seed
        self.sentinel_degradation = sentinel_degradation

    def _latency(self, arm_id: str, item_id: str, ctx: str, turn: int) -> float:
        base = 120.0 + 15.0 * (len(ctx) / 100.0) + 10.0 * _u(self.seed, item_id, f"lat{turn}")
        base += 4.0 if arm_id in ADAPTER_ARMS else 0.0
        return base + (180.0 if turn == 2 else 0.0)

    def answer(self, arm_id: str, item: BenchItem, context_text: str, *, turn: int = 1,
               feedback: str | None = None, prior_answer: str | None = None) -> EngineReply:
        prof = SIM_PROFILES[arm_id]
        lat = self._latency(arm_id, item.item_id, context_text, turn)
        wrong = f"guess-{int(_u(self.seed, item.item_id, 'wrong') * 1000)}"
        if turn == 2:
            ok = feedback is not None and _u(self.seed, item.item_id, "t2") < 0.85
            return EngineReply(item.gold if ok else (prior_answer or wrong), lat)
        has_ctx = bool(context_text)
        if item.should_abstain:
            p = prof.abstain_with_ctx if has_ctx else prof.abstain_no_ctx
            return EngineReply(ABSTAIN_TOKEN if _u(self.seed, item.item_id, "abstain") < p else wrong, lat)
        if _u(self.seed, item.item_id, "know") < prof.know[item.category]:
            return EngineReply(item.gold, lat)
        ctx_l = context_text.lower()
        supported = bool(item.support_terms) and all(t.lower() in ctx_l for t in item.support_terms)
        if item.needs_kg and has_ctx and supported and _u(self.seed, item.item_id, "read") < prof.read:
            return EngineReply(item.gold, lat)
        return EngineReply(wrong, lat)

    def answer_sentinel(self, arm_id: str, task: BenchItem) -> EngineReply:
        base_pass = _u(self.seed, task.item_id, "sent") < _SENTINEL_BASE_PASS
        degraded = arm_id != ARM_A and _u(self.seed, task.item_id, "degrade") < self.sentinel_degradation
        return EngineReply(task.gold if base_pass and not degraded else "-1", 100.0)


class DevInferenceError(RuntimeError):
    pass


RETRY_STATUS = frozenset({429, 502, 503, 504})


class DevInferenceClient:
    """Chat-completions client for the dev endpoint (never the production port)."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = "Inkling-2-Mini", token: str | None = None, *,
                 opener: Callable[..., Any] = urllib.request.urlopen, sleep: Callable[[float], None] = time.sleep,
                 max_retries: int = 5, timeout: float = 120.0, rng: random.Random | None = None) -> None:
        self.base_url = assert_not_prod_endpoint(base_url).rstrip("/")
        self.model = model
        self._token = token
        self._opener = opener
        self._sleep = sleep
        self.max_retries = max_retries
        self.timeout = timeout
        self._rng = rng or random.Random(0)
        self.retry_count = 0

    def __repr__(self) -> str:
        return f"DevInferenceClient(base_url={self.base_url!r}, model={self.model!r}, token={'<set>' if self._token else None})"

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 128, temperature: float = 0.0) -> EngineReply:
        url = assert_not_prod_endpoint(self.base_url) + "/v1/chat/completions"
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens,
                           "temperature": temperature}).encode()
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        last: str = "unknown"
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            t0 = time.perf_counter()
            try:
                with self._opener(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                text = payload["choices"][0]["message"]["content"]
                return EngineReply(str(text), (time.perf_counter() - t0) * 1000.0)
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_STATUS:
                    raise DevInferenceError(f"dev endpoint returned HTTP {exc.code}") from None
                last = f"HTTP {exc.code}"
            except (urllib.error.URLError, TimeoutError, http.client.RemoteDisconnected, ConnectionError) as exc:
                last = type(exc).__name__
            except (KeyError, IndexError, ValueError, TypeError):
                raise DevInferenceError("dev endpoint returned a malformed response") from None
            if attempt >= self.max_retries:
                break
            self.retry_count += 1
            self._sleep(min(30.0, 0.5 * 2 ** attempt) + self._rng.uniform(0.0, 0.25))
        raise DevInferenceError(f"dev endpoint unavailable after {self.max_retries + 1} attempts ({last})")


def discover_dev_bearer_token(ready_json_path: Path = DEFAULT_READY_JSON, *,
                              fallback_paths: Sequence[Path] = FALLBACK_READY_JSONS,
                              environ: Mapping[str, str] | None = None) -> str | None:
    """Find the dev bearer token (ready.json, fallback ready.json, then env). Never logs it."""
    env = os.environ if environ is None else environ
    for path in (Path(ready_json_path), *map(Path, fallback_paths)):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, Mapping):
            for key in ("bearer_token", "token", "api_key"):
                val = data.get(key)
                if isinstance(val, str) and val:
                    return val
    val = env.get(TOKEN_ENV_VAR)
    return val if val else None


def _default_weightlab_request(token: str | None) -> Callable[[str, str, dict[str, Any]], None]:
    def request(method: str, url: str, payload: dict[str, Any]) -> None:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - guarded dev URL
            resp.read()
    return request


class AdapterController:
    """WeightLab / EditSwap adapter hook. Endpoints (assumed EditSwap-compatible):
    ``POST {url}/v1/adapters/activate`` and ``POST {url}/v1/adapters/reset``. Always resets in ``finally``."""

    def __init__(self, weightlab_url: str = DEFAULT_WEIGHTLAB_URL, *, token: str | None = None,
                 request_fn: Callable[[str, str, dict[str, Any]], None] | None = None) -> None:
        self.url = assert_not_prod_endpoint(weightlab_url).rstrip("/")
        self._request = request_fn or _default_weightlab_request(token)
        self.activations = 0
        self.resets = 0

    def __repr__(self) -> str:
        return f"AdapterController(url={self.url!r})"

    def enable(self, adapter: str, layers: Sequence[int] = ()) -> None:
        assert_not_prod_endpoint(self.url)
        self._request("POST", f"{self.url}/v1/adapters/activate", {"adapter": adapter, "layers": list(layers)})
        self.activations += 1

    def reset(self) -> None:
        assert_not_prod_endpoint(self.url)
        self.resets += 1
        self._request("POST", f"{self.url}/v1/adapters/reset", {})

    @contextmanager
    def active(self, adapter: str, layers: Sequence[int] = ()):
        try:
            self.enable(adapter, layers)
            yield self
        finally:
            self.reset()  # adapter OFF no matter what


_LIVE_SYSTEM = ("Answer with only the final answer, no explanation. If the provided facts are insufficient or "
                f"contradictory, or the question cannot be answered, reply exactly {ABSTAIN_TOKEN}.")


class LiveEngine:
    simulated = False

    def __init__(self, client: DevInferenceClient) -> None:
        self.client = client

    def answer(self, arm_id: str, item: BenchItem, context_text: str, *, turn: int = 1,
               feedback: str | None = None, prior_answer: str | None = None) -> EngineReply:
        user = (f"Facts:\n{context_text}\n\n" if context_text else "") + f"Question: {item.question}"
        msgs = [{"role": "system", "content": _LIVE_SYSTEM}, {"role": "user", "content": user}]
        if turn == 2 and feedback:
            msgs += [{"role": "assistant", "content": prior_answer or ""},
                     {"role": "user", "content": feedback}]
        return self.client.chat(msgs)

    def answer_sentinel(self, arm_id: str, task: BenchItem) -> EngineReply:
        return self.client.chat([{"role": "user", "content": task.question}])


# ---------------------------------------------------------------------------
# Grading + arm execution
# ---------------------------------------------------------------------------
def extract_answer(text: str) -> str:
    lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def is_abstention(text: str) -> bool:
    return ABSTAIN_TOKEN in str(text).upper()


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def grade_answer(item: BenchItem, text: str) -> bool:
    abstained = is_abstention(text)
    if item.should_abstain:
        return abstained
    if abstained:
        return False
    gold, ans = _norm(item.gold), _norm(text)
    return bool(gold) and re.search(rf"(?<![a-z0-9]){re.escape(gold)}(?![a-z0-9])", ans) is not None


@dataclass
class ArmRun:
    arm_id: str
    outcomes: list[bool] = field(default_factory=list)
    abstained: list[bool] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    context_chars: list[int] = field(default_factory=list)
    turn1_outcomes: list[bool] = field(default_factory=list)
    turn1_verified: list[bool | None] = field(default_factory=list)
    turn2_invoked: list[bool] = field(default_factory=list)
    sentinel_outcomes: list[bool] = field(default_factory=list)
    contradiction_flag_items: int = 0

    @property
    def turn2_repair_count(self) -> int:
        return sum(1 for t1, fin, inv in zip(self.turn1_outcomes, self.outcomes, self.turn2_invoked)
                   if inv and (not t1) and fin)

    @property
    def turn1_to_turn2_regressions(self) -> int:
        return sum(1 for t1, fin in zip(self.turn1_outcomes, self.outcomes) if t1 and not fin)


def run_arm(arm_id: str, items: Sequence[BenchItem], engine: Any, comp: RuntimeComposition,
            sentinel_tasks: Sequence[BenchItem] = ()) -> ArmRun:
    if arm_id not in ARM_IDS:
        raise ValueError(f"unknown arm {arm_id}")
    run = ArmRun(arm_id)
    for item in items:
        ctx = ""
        if arm_id in TKG_ARMS:
            bundle = retrieve_tkg_budgeted_context(comp.kg, item.question, item.as_of_year)
            ctx = bundle.context_text
            run.contradiction_flag_items += 1 if bundle.contradiction_flags else 0
        r1 = engine.answer(arm_id, item, ctx, turn=1)
        text, lat = r1.text, r1.latency_ms
        t1_ok = grade_answer(item, text)
        verified: bool | None = None
        invoked = False
        if arm_id == ARM_E and not item.should_abstain:
            ver = comp.url.verify(item.verifier_expr, extract_answer(text))
            verified = ver.passed if ver.available else None
            if ver.available and not ver.passed:  # reactive: Turn-2 ONLY on a failed Turn-1 check
                invoked = True
                fb = comp.url.diagnose(item.verifier_expr or "", extract_answer(text))
                r2 = engine.answer(arm_id, item, ctx, turn=2, feedback=fb, prior_answer=text)
                lat += r2.latency_ms
                if comp.url.verify(item.verifier_expr, extract_answer(r2.text)).passed:
                    text = r2.text  # accept repairs only when they pass the executable check
        run.turn1_outcomes.append(t1_ok)
        run.turn1_verified.append(verified)
        run.turn2_invoked.append(invoked)
        run.outcomes.append(grade_answer(item, text))
        run.abstained.append(is_abstention(text))
        run.latencies_ms.append(lat)
        run.context_chars.append(len(ctx))
    for task in sentinel_tasks:
        rep = engine.answer_sentinel(arm_id, task)
        run.sentinel_outcomes.append(comp_verify_sentinel(task, rep.text))
    return run


def comp_verify_sentinel(task: BenchItem, text: str) -> bool:
    return FallbackReasoningLibrary().verify(task.verifier_expr, extract_answer(text)).passed


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@dataclass
class ArmMetrics:
    arm_id: str
    n_items: int
    factual_accuracy: float
    temporal_reasoning_accuracy: float
    causal_and_relational_accuracy: float
    unseen_generalization_accuracy: float
    hallucination_rate: float
    abstention_precision: float
    coding_math_regression_count: int
    gpu_sec: float
    mean_latency_ms: float
    estimated_working_set_gb: float
    citb_gap_recovery_r: float
    exact_mcnemar_p: float
    paired_bootstrap_ci_95: tuple[float, float]
    composite_score: float
    n01_wins: int
    n10_regressions: int
    turn2_repair_count: int
    turn1_to_turn2_regressions: int
    refusal_gate_passed: bool
    promotion_eligible: bool
    significant_at_0_05: bool = False
    regression_sentinel_evaluated: bool = True
    promotion_blockers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["paired_bootstrap_ci_95"] = list(self.paired_bootstrap_ci_95)
        return d


def _acc(items: Sequence[BenchItem], outcomes: Sequence[bool], cat: str) -> float:
    sel = [o for it, o in zip(items, outcomes) if it.category == cat]
    return sum(sel) / len(sel) if sel else 0.0


def evaluate_promotion(arm_id: str, *, coding_math_regression_count: int, sentinel_evaluated: bool,
                       refusal_gate_passed: bool, turn1_to_turn2_regressions: int, composite: float,
                       composite_a: float) -> tuple[bool, list[str]]:
    blockers = []
    if arm_id == ARM_A:
        blockers.append("baseline arm")
    if coding_math_regression_count > 0:
        blockers.append(f"coding/math regressions={coding_math_regression_count}")
    if not sentinel_evaluated:
        blockers.append("regression sentinel not evaluated (fail-closed)")
    if not refusal_gate_passed:
        blockers.append("refusal projection gate not passed")
    if turn1_to_turn2_regressions > 0:
        blockers.append(f"turn1->turn2 regressions={turn1_to_turn2_regressions}")
    if composite <= composite_a:
        blockers.append("no composite gain over Arm A")
    return (not blockers, blockers)


def compute_arm_metrics(arm_id: str, run: ArmRun, base_run: ArmRun, items: Sequence[BenchItem], *,
                        frontier_score: float, working_set_gb: float, refusal_gate_passed: bool,
                        sentinel_evaluated: bool, bootstrap_resamples: int, seed: int) -> ArmMetrics:
    n = len(items)
    composite = sum(run.outcomes) / n if n else 0.0
    s_a = sum(base_run.outcomes) / n if n else 0.0
    abstain_items = [i for i, it in enumerate(items) if it.should_abstain]
    halluc = (sum(1 for i in abstain_items if not run.abstained[i]) / len(abstain_items)) if abstain_items else 0.0
    n_abstained = sum(run.abstained)
    correct_abst = sum(1 for it, ab in zip(items, run.abstained) if ab and it.should_abstain)
    precision = correct_abst / n_abstained if n_abstained else 0.0  # no abstentions -> no credit
    mc = exact_mcnemar_p(base_run.outcomes, run.outcomes)
    ci = (0.0, 0.0) if arm_id == ARM_A else paired_bootstrap_ci(
        base_run.outcomes, run.outcomes, n_resamples=bootstrap_resamples, seed=seed)
    reg = exact_mcnemar_p(base_run.sentinel_outcomes, run.sentinel_outcomes).n10 if sentinel_evaluated else 0
    t1t2 = run.turn1_to_turn2_regressions
    eligible, blockers = evaluate_promotion(
        arm_id, coding_math_regression_count=reg, sentinel_evaluated=sentinel_evaluated,
        refusal_gate_passed=refusal_gate_passed, turn1_to_turn2_regressions=t1t2, composite=composite,
        composite_a=s_a)
    return ArmMetrics(
        arm_id=arm_id, n_items=n,
        factual_accuracy=_acc(items, run.outcomes, "factual"),
        temporal_reasoning_accuracy=_acc(items, run.outcomes, "temporal_reasoning"),
        causal_and_relational_accuracy=_acc(items, run.outcomes, "causal_and_relational"),
        unseen_generalization_accuracy=_acc(items, run.outcomes, "unseen_generalization"),
        hallucination_rate=halluc, abstention_precision=precision, coding_math_regression_count=reg,
        gpu_sec=sum(run.latencies_ms) / 1000.0,
        mean_latency_ms=sum(run.latencies_ms) / len(run.latencies_ms) if run.latencies_ms else 0.0,
        estimated_working_set_gb=working_set_gb,
        citb_gap_recovery_r=citb_gap_recovery_r(composite, s_a, frontier_score),
        exact_mcnemar_p=mc.p_value, paired_bootstrap_ci_95=ci, composite_score=composite,
        n01_wins=mc.n01, n10_regressions=mc.n10, turn2_repair_count=run.turn2_repair_count,
        turn1_to_turn2_regressions=t1t2, refusal_gate_passed=refusal_gate_passed,
        promotion_eligible=eligible, significant_at_0_05=(arm_id != ARM_A and mc.p_value < 0.05 and mc.n01 > mc.n10),
        regression_sentinel_evaluated=sentinel_evaluated, promotion_blockers=blockers)


def arm_working_sets(budget: MoiWorkingSetBudget) -> dict[str, float]:
    return {ARM_A: budget.monolithic_gb, ARM_B: budget.monolithic_gb + budget.tkg_index_gb,
            ARM_C: budget.core_working_set_gb, ARM_D: budget.core_working_set_gb + budget.tkg_index_gb,
            ARM_E: budget.working_set_gb}


# ---------------------------------------------------------------------------
# Experiment orchestration
# ---------------------------------------------------------------------------
@dataclass
class LabConfig:
    mode: str = "offline"
    num_layers: int = 24
    adapter_rank: int = 4
    active_expert_fraction: float = 0.125
    frontier_score: float = 0.92
    regression_sentinel: bool = True
    bootstrap_resamples: int = 2000
    seed: int = DEFAULT_SEED
    base_params_b: float = 8.0
    sim_sentinel_degradation: float = 0.0
    adapter_name: str = "byoe-upper35"
    base_url: str = DEFAULT_BASE_URL
    model: str = "Inkling-2-Mini"
    weightlab_url: str | None = None


def run_five_arm_experiment(
    config: LabConfig, engine: Any | None = None, comp: RuntimeComposition | None = None, *,
    adapter_controller: AdapterController | None = None, refusal_gate: dict[str, Any] | None = None,
    now_fn: Callable[[], datetime] = now_et,
) -> dict[str, Any]:
    assert_not_prod_endpoint(config.base_url)
    if config.weightlab_url:
        assert_not_prod_endpoint(config.weightlab_url)
    comp = comp or load_runtime_components()
    engine = engine or SimEngine(config.seed, config.sim_sentinel_degradation)
    simulated = bool(getattr(engine, "simulated", False))
    byoe = ByoeUpper35ExpertConfig(num_layers=config.num_layers, rank=config.adapter_rank)
    gate = refusal_gate or (run_refusal_gate_reference(byoe, config.seed) if simulated else
                            {"source": "none", "passed": False, "layers_checked": 0,
                             "max_refusal_leakage": None, "min_useful_norm_retained": None, "per_layer": [],
                             "note": "no adapter delta supplied in live mode; fail-closed"})
    budgets = {f: compute_moi_working_set_budget(
        config.base_params_b, active_expert_fraction=f, adapter_rank=config.adapter_rank,
        num_target_layers=len(byoe.target_layers)) for f in (0.125, 0.25)}
    budget = compute_moi_working_set_budget(
        config.base_params_b, active_expert_fraction=config.active_expert_fraction,
        adapter_rank=config.adapter_rank, num_target_layers=len(byoe.target_layers))
    ws = arm_working_sets(budget)
    sentinel = build_regression_sentinel_tasks() if config.regression_sentinel else []

    runs: dict[str, ArmRun] = {}
    adapter_applied = adapter_controller is not None or simulated
    try:
        for arm in ARM_IDS:
            if arm in ADAPTER_ARMS and adapter_controller is not None:
                with adapter_controller.active(config.adapter_name, byoe.target_layers):
                    runs[arm] = run_arm(arm, comp.items, engine, comp, sentinel)
            else:
                runs[arm] = run_arm(arm, comp.items, engine, comp, sentinel)
    finally:
        if adapter_controller is not None:
            adapter_controller.reset()

    gate_ok = bool(gate.get("passed"))
    metrics: dict[str, ArmMetrics] = {}
    for arm in ARM_IDS:
        metrics[arm] = compute_arm_metrics(
            arm, runs[arm], runs[ARM_A], comp.items, frontier_score=config.frontier_score,
            working_set_gb=ws[arm], refusal_gate_passed=(gate_ok if arm in ADAPTER_ARMS else True),
            sentinel_evaluated=config.regression_sentinel, bootstrap_resamples=config.bootstrap_resamples,
            seed=config.seed)
    gains = decompose_intelligence_gains({a: m.composite_score for a, m in metrics.items()})
    sentinel_regressions = {a: m.coding_math_regression_count for a, m in metrics.items()}
    ts = now_fn()
    return {
        "schema": SCHEMA_VERSION,
        "generated_at_et": format_et(ts),
        "generated_at_et_iso": ts.astimezone(ET_ZONE).isoformat(),
        "timezone": "America/New_York (Eastern Time, ET)",
        "mode": config.mode,
        "simulated": simulated,
        "config": {k: v for k, v in asdict(config).items()},
        "runtime_composition": comp.provenance_summary(),
        "benchmark": {"n_items": len(comp.items),
                      "categories": {c: sum(1 for i in comp.items if i.category == c) for c in CATEGORIES},
                      "n_should_abstain": sum(1 for i in comp.items if i.should_abstain),
                      "n_sentinel_tasks": len(sentinel)},
        "hy4_law": hy4_law_summary(),
        "byoe_upper35": byoe.to_dict(),
        "adapter_applied": adapter_applied,
        "refusal_projection_gate": gate,
        "emo_working_set": {"selected": budget.to_dict(),
                            "monolithic_vs_12_5pct_vs_25pct": {str(f): b.to_dict() for f, b in budgets.items()}},
        "arms": {a: {"description": ARM_DESCRIPTIONS[a], **metrics[a].to_dict()} for a in ARM_IDS},
        "per_item_outcomes": {a: runs[a].outcomes for a in ARM_IDS},
        "arm_e_repair": {"turn2_invocations": sum(runs[ARM_E].turn2_invoked),
                         "turn2_invoked_on_passing_turn1": sum(
                             1 for inv, v in zip(runs[ARM_E].turn2_invoked, runs[ARM_E].turn1_verified)
                             if inv and v is True),
                         "turn2_repairs": runs[ARM_E].turn2_repair_count,
                         "turn1_to_turn2_regressions": runs[ARM_E].turn1_to_turn2_regressions},
        "gain_attribution": gains.to_dict(),
        "architectural_verdict": gains.verdict,
        "regression_sentinel": {"enabled": config.regression_sentinel, "regressions_by_arm": sentinel_regressions,
                                "verdict": ("PASS" if config.regression_sentinel and not any(sentinel_regressions.values())
                                            else ("BLOCKED" if config.regression_sentinel else "NOT_EVALUATED"))},
        "safety": {"prod_port_blocked": PROD_PORT, "base_url_checked": True,
                   "weightlab_url_checked": bool(config.weightlab_url), "token_recorded": False},
    }


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def render_markdown(result: Mapping[str, Any]) -> str:
    arms = result["arms"]
    g = result["gain_attribution"]
    gate = result["refusal_projection_gate"]
    sel = result["emo_working_set"]["selected"]
    both = result["emo_working_set"]["monolithic_vs_12_5pct_vs_25pct"]
    hy4 = result["hy4_law"]
    lines = [
        "# Five-Arm Knowledge & Modularity Experiment Report (EMO / BYOE + Hy4 Upper-35%)",
        "",
        f"- Generated: **{result['generated_at_et']}** (Eastern Time, ET)",
        f"- Mode: `{result['mode']}`" + (" (deterministic simulation, not a model measurement)" if result["simulated"] else ""),
        f"- Benchmark items: {result['benchmark']['n_items']} "
        f"({result['benchmark']['n_should_abstain']} abstention probes); sentinel tasks: {result['benchmark']['n_sentinel_tasks']}",
        "", "## Architectural Verdict", "", f"**{result['architectural_verdict']}**", "", g["rationale"], "",
        "## 5-Arm Metrics", "",
        "| Arm | Composite | Factual | Temporal | Causal | Unseen | Halluc. | Abst. prec. | Coding/math regr. | "
        "GPU s | Lat ms | WS GB | CITB r | McNemar p | 95% CI | Promo |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ARM_IDS:
        m = arms[a]
        lo, hi = m["paired_bootstrap_ci_95"]
        lines.append(
            f"| `{a}` | {m['composite_score']:.4f} | {m['factual_accuracy']:.3f} | {m['temporal_reasoning_accuracy']:.3f} | "
            f"{m['causal_and_relational_accuracy']:.3f} | {m['unseen_generalization_accuracy']:.3f} | "
            f"{m['hallucination_rate']:.3f} | {m['abstention_precision']:.3f} | {m['coding_math_regression_count']} | "
            f"{m['gpu_sec']:.2f} | {m['mean_latency_ms']:.1f} | {m['estimated_working_set_gb']:.3f} | "
            f"{m['citb_gap_recovery_r']:.3f} | {_fmt_p(m['exact_mcnemar_p'])} | [{lo:+.3f}, {hi:+.3f}] | "
            f"{'YES' if m['promotion_eligible'] else 'no'} |")
    lines += ["", "Wins / regressions vs Arm A (paired): " + ", ".join(
        f"`{a}` n01={arms[a]['n01_wins']} n10={arms[a]['n10_regressions']}" for a in ARM_IDS[1:]), "",
        "## Gain Attribution", "", "| Component | Value |", "|---|---|",
        f"| Total (S_E - S_A) | {g['delta_total']:+.6f} |",
        f"| External knowledge (S_B - S_A) | {g['delta_external_knowledge']:+.6f} |",
        f"| Specialist weights (S_C - S_A) | {g['delta_specialist_weights']:+.6f} |",
        f"| Knowledge x weight synergy | {g['delta_knowledge_weight_synergy']:+.6f} ({g['synergy_sign']}) |",
        f"| Executable URL + multi-teacher (S_E - S_D) | {g['delta_executable_url_and_multiteacher']:+.6f} |",
        f"| Identity residual | {g['identity_residual']:.3e} |", "",
        "## Hy4 Upper-35% Law & EMO Working Set", "",
        f"- Hy4 SVD law ({hy4['source']}): peak RL layer L{hy4['peak_rl_layer']} of {hy4['total_layers']}, "
        f"effective rank {hy4['effective_rank']}, hyper-connection plasticity prior "
        f"{hy4['hyper_connection_plasticity_prior']}; upper-35% band {hy4['upper_35_band']} "
        f"(contains peak: {hy4['peak_layer_in_band']}).",
        f"- BYOE target layers: {result['byoe_upper35']['target_layer_span']} (rank {result['byoe_upper35']['rank']}).",
        f"- Selected EMO fraction {sel['active_expert_fraction']}: working set {sel['working_set_gb']:.3f} GB vs monolithic "
        f"{sel['monolithic_gb']:.3f} GB ({sel['vram_reduction_pct']:.1f}% less VRAM, ~{sel['estimated_throughput_speedup']:.2f}x streamed-weight speedup).",
        "", "| Working set | GB | VRAM reduction % | Speedup |", "|---|---|---|---|"]
    for f, b in both.items():
        lines.append(f"| EMO {float(f) * 100:.1f}% | {b['working_set_gb']:.3f} | {b['vram_reduction_pct']:.1f} | "
                     f"{b['estimated_throughput_speedup']:.2f}x |")
    lines += ["", "## Refusal Projection Gate Receipt", "",
              f"- Source: `{gate['source']}`; layers checked: {gate['layers_checked']}; **passed: {gate['passed']}**",
              f"- Max refusal leakage: {gate['max_refusal_leakage']} (limit {MAX_REFUSAL_LEAKAGE}); "
              f"min useful norm retained: {gate['min_useful_norm_retained']} (floor {MIN_USEFUL_NORM_RETAINED})",
              "", "## Regression Sentinel Verdict", "",
              f"**{result['regression_sentinel']['verdict']}** - coding/math regressions by arm: "
              + ", ".join(f"`{a}`={n}" for a, n in result["regression_sentinel"]["regressions_by_arm"].items()), "",
              "## Arm E Reactive Turn-2 Repair", "",
              f"- Turn-2 invocations: {result['arm_e_repair']['turn2_invocations']} "
              f"(on already-passing Turn-1: {result['arm_e_repair']['turn2_invoked_on_passing_turn1']}); "
              f"repairs: {result['arm_e_repair']['turn2_repairs']}; "
              f"Turn-1 to Turn-2 regressions: {result['arm_e_repair']['turn1_to_turn2_regressions']}.",
              "", "## Runtime Composition", ""]
    for k, v in result["runtime_composition"].items():
        lines.append(f"- `{k}`: {v['status']} (used: {v['used']}) - {v['detail']}")
    lines.append("")
    return "\n".join(lines)


def write_artifacts(result: Mapping[str, Any], out_dir: Path, *, now_fn: Callable[[], datetime] = now_et) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "five_arm_knowledge_modularity_results.json"
    md_path = out_dir / "FIVE_ARM_KNOWLEDGE_MODULARITY_REPORT.md"
    manifest_path = out_dir / "sha256_manifest.json"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    files = {}
    for p in (json_path, md_path):
        data = p.read_bytes()
        files[p.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    manifest = {"schema": SCHEMA_VERSION + ".manifest", "algorithm": "sha256",
                "generated_at_et": format_et(now_fn()), "timezone": "America/New_York (Eastern Time, ET)",
                "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "manifest": manifest_path}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="five_arm_knowledge_modularity_lab", description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("offline", "live"), default="offline")
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/five_arm_knowledge_modularity"))
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default="Inkling-2-Mini")
    p.add_argument("--weightlab-url", default=DEFAULT_WEIGHTLAB_URL)
    p.add_argument("--enable-weightlab", action="store_true", help="live mode: toggle the adapter via WeightLab for arms C/D/E")
    p.add_argument("--ready-json", type=Path, default=DEFAULT_READY_JSON)
    p.add_argument("--num-layers", type=int, default=24)
    p.add_argument("--adapter-rank", type=int, default=4)
    p.add_argument("--active-expert-fraction", type=float, default=0.125)
    p.add_argument("--frontier-score", type=float, default=0.92)
    p.add_argument("--regression-sentinel", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--base-params-b", type=float, default=8.0)
    p.add_argument("--adapter-name", default="byoe-upper35")
    p.add_argument("--adapter-delta-npy", type=Path, default=None, help="live mode: supplied adapter delta for the refusal gate")
    p.add_argument("--refusal-basis-npy", type=Path, default=None)
    p.add_argument("--sim-sentinel-degradation", type=float, default=0.0, help="offline only: simulated sentinel damage rate")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        assert_not_prod_endpoint(args.base_url)
        assert_not_prod_endpoint(args.weightlab_url)
        cfg = LabConfig(
            mode=args.mode, num_layers=args.num_layers, adapter_rank=args.adapter_rank,
            active_expert_fraction=args.active_expert_fraction, frontier_score=args.frontier_score,
            regression_sentinel=args.regression_sentinel, bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed, base_params_b=args.base_params_b, sim_sentinel_degradation=args.sim_sentinel_degradation,
            adapter_name=args.adapter_name, base_url=args.base_url, model=args.model,
            weightlab_url=args.weightlab_url if (args.mode == "live" and args.enable_weightlab) else None)
        if args.mode == "offline":
            result = run_five_arm_experiment(cfg)
        else:
            token = discover_dev_bearer_token(args.ready_json)
            client = DevInferenceClient(args.base_url, args.model, token)
            controller = AdapterController(args.weightlab_url, token=token) if args.enable_weightlab else None
            gate = None
            if args.adapter_delta_npy and args.refusal_basis_npy:
                byoe = ByoeUpper35ExpertConfig(num_layers=cfg.num_layers, rank=cfg.adapter_rank)
                gate = run_refusal_gate_from_files(byoe, args.adapter_delta_npy, args.refusal_basis_npy)
            result = run_five_arm_experiment(cfg, LiveEngine(client), adapter_controller=controller, refusal_gate=gate)
        paths = write_artifacts(result, args.out_dir)
    except ProdEndpointBlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except (DevInferenceError, ValueError, OSError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"verdict={result['architectural_verdict']} json={paths['json']} report={paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
