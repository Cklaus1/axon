"""CERE #29 ``cere/discovery`` — Intelligence Dark Matter.

Finds activation directions in a donor model that no known feature basis
explains: optional crosscoder-style donor-minus-base differencing, projection
of the known basis out, SVD for the top orthogonal residual components,
deterministic k-means over the residual coordinates, and a *gated* causal
verification step.  Every candidate starts ``unverified_dark_matter``.

Pure stdlib + numpy.  Timestamps are US Eastern Time.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional: spine may be merged in parallel
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - depends on tree state
    _spine = None

ET = ZoneInfo("America/New_York")

STATUS_UNVERIFIED = "unverified_dark_matter"
STATUS_VERIFIED = "causally_verified"
STATUS_FAILED = "causal_test_failed"


def now_et_iso() -> str:
    """Current time as an Eastern-Time ISO-8601 string (never UTC / ``Z``)."""
    return datetime.now(ET).isoformat()


@dataclass
class DarkMatterCandidate:
    candidate_id: str
    rank: int
    explained_residual_variance: float
    explained_total_variance: float
    novelty_score: float
    orthogonality_error: float
    direction: list[float]
    cluster_id: int | None
    cluster_size: int
    top_sample_indices: list[int]
    status: str = STATUS_UNVERIFIED
    requires_causal_verification: bool = True
    causal_verification_note: str = ""


@dataclass
class DarkMatterDiscoveryReport:
    source_label: str
    n_samples: int
    feature_dim: int
    total_variance: float
    known_explained_fraction: float
    residual_variance_fraction: float
    used_crosscoder_diff: bool
    candidates: list[DarkMatterCandidate]
    discovered_at_et: str = field(default_factory=now_et_iso)
    warnings: list[str] = field(default_factory=list)


def orthonormalize_basis(basis: np.ndarray, rel_tol: float = 1e-10) -> np.ndarray:
    """Orthonormal ``(d, r)`` basis of the row space of ``basis`` (rank-safe)."""
    b = np.atleast_2d(np.asarray(basis, dtype=np.float64))
    if b.size == 0:
        return np.zeros((b.shape[-1] if b.ndim else 0, 0))
    _u, s, vt = np.linalg.svd(b, full_matrices=False)
    if s.size == 0 or s[0] <= 0:
        return np.zeros((b.shape[1], 0))
    rank = int(np.sum(s > rel_tol * s[0]))
    return vt[:rank].T.copy()


def kmeans(points: np.ndarray, k: int, seed: int = 42, n_iter: int = 100) -> np.ndarray:
    """Deterministic k-means (k-means++ seeding, seeded RNG); returns labels."""
    x = np.asarray(points, dtype=np.float64)
    n = x.shape[0]
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    centers = [x[int(rng.integers(n))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1), axis=1)
        tot = d2.sum()
        if tot <= 1e-18:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / tot))
        centers.append(x[idx])
    c = np.asarray(centers)
    labels = np.zeros(n, dtype=int)
    for it in range(n_iter):
        d2 = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        new = np.argmin(d2, axis=1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                c[j] = x[m].mean(axis=0)
    return labels


def discover_unexplained_features(
    target_matrix: np.ndarray,
    known_feature_basis: np.ndarray | None = None,
    base_matrix: np.ndarray | None = None,
    n_components: int = 5,
    min_explained_residual_ratio: float = 0.01,
    n_clusters: int | None = None,
    source_label: str = "donor_activations",
    seed: int = 42,
    center: bool = True,
    remove_base_subspace: bool = False,
    base_subspace_energy: float = 0.99,
    top_samples: int = 5,
) -> DarkMatterDiscoveryReport:
    """Extract unexplained orthogonal directions from ``target_matrix`` ``(n, d)``.

    * ``base_matrix`` (same shape) -> donor-unique differential ``target - base``
      (with ``remove_base_subspace`` also removing the base's own principal
      subspace — the top components holding ``base_subspace_energy`` of the
      base variance — from the delta).
    * ``known_feature_basis`` ``(k, d)`` rows are orthonormalised (rank
      deficiency tolerated) and projected out.
    * Components whose share of residual variance is below
      ``min_explained_residual_ratio`` are dropped.
    """
    x = np.asarray(target_matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("target_matrix must be 2-D with shape (n_samples, d)")
    if not np.all(np.isfinite(x)):
        raise ValueError("target_matrix must be finite")
    if n_components < 1:
        raise ValueError("n_components must be >= 1")
    n, d = x.shape
    warnings: list[str] = []

    used_diff = base_matrix is not None
    if base_matrix is not None:
        base = np.asarray(base_matrix, dtype=np.float64)
        if base.shape != x.shape:
            raise ValueError(f"base_matrix shape {base.shape} != target_matrix shape {x.shape}")
        if not np.all(np.isfinite(base)):
            raise ValueError("base_matrix must be finite")
        x = x - base
        if remove_base_subspace:
            bc = base - base.mean(axis=0, keepdims=True)
            _u, s, vt = np.linalg.svd(bc, full_matrices=False)
            if s.size and s[0] > 0:
                cum = np.cumsum(s**2) / np.sum(s**2)
                r = int(np.searchsorted(cum, base_subspace_energy - 1e-12) + 1)
            else:
                r = 0
            if r:
                v = vt[:r].T
                x = x - x @ v @ v.T
    if center:
        x = x - x.mean(axis=0, keepdims=True)

    total_var = float(np.sum(x**2))
    q = np.zeros((d, 0))
    if known_feature_basis is not None:
        kb = np.atleast_2d(np.asarray(known_feature_basis, dtype=np.float64))
        if kb.shape[1] != d:
            raise ValueError(f"known_feature_basis has dim {kb.shape[1]}, expected {d}")
        if not np.all(np.isfinite(kb)):
            raise ValueError("known_feature_basis must be finite")
        q = orthonormalize_basis(kb)
        if q.shape[1] < kb.shape[0]:
            warnings.append(f"known_feature_basis rank-deficient: rank {q.shape[1]} < {kb.shape[0]} rows")
    known_proj = x @ q @ q.T if q.shape[1] else np.zeros_like(x)
    residual = x - known_proj
    resid_var = float(np.sum(residual**2))
    known_frac = float(np.sum(known_proj**2) / total_var) if total_var > 1e-18 else 0.0
    resid_frac = resid_var / total_var if total_var > 1e-18 else 0.0

    def _report(cands: list[DarkMatterCandidate]) -> DarkMatterDiscoveryReport:
        return DarkMatterDiscoveryReport(
            source_label=source_label, n_samples=n, feature_dim=d, total_variance=total_var,
            known_explained_fraction=known_frac, residual_variance_fraction=float(resid_frac),
            used_crosscoder_diff=used_diff, candidates=cands, warnings=warnings,
        )

    if total_var <= 1e-18:
        warnings.append("target has zero variance after preprocessing: nothing to explain")
        return _report([])
    if resid_var <= 1e-12 * total_var or resid_var <= 1e-18:
        warnings.append("known feature basis explains all variance: zero residual, no dark matter")
        return _report([])

    _u, s, vt = np.linalg.svd(residual, full_matrices=False)
    var_comp = s**2
    k_use = min(n_components, int(np.sum(s > 1e-10 * s[0])))
    coords = residual @ vt[:k_use].T  # (n, k_use) residual coordinates
    keep = [i for i in range(k_use) if var_comp[i] / resid_var >= min_explained_residual_ratio]
    if not keep:
        warnings.append("no component reached min_explained_residual_ratio")
        return _report([])

    if n_clusters is None:
        n_cl = min(len(keep), n // 4) if n >= 8 and len(keep) >= 2 else 0
    else:
        n_cl = int(n_clusters)
        if n_cl < 1:
            raise ValueError("n_clusters must be >= 1")
        n_cl = min(n_cl, n)
    if n_cl >= 1:
        labels = kmeans(coords[:, : max(len(keep), 1)], n_cl, seed=seed)
        sizes = np.bincount(labels, minlength=n_cl)
    else:
        labels, sizes = None, None

    cands: list[DarkMatterCandidate] = []
    for rank, i in enumerate(keep, start=1):
        v = vt[i]
        ortho = float(np.max(np.abs(q.T @ v))) if q.shape[1] else 0.0
        proj = np.abs(coords[:, i])
        top = [int(j) for j in np.argsort(-proj, kind="stable")[: max(1, top_samples)]]
        cid: int | None = None
        csize = 0
        if labels is not None and sizes is not None:
            cid = int(np.bincount(labels[top], minlength=len(sizes)).argmax())
            csize = int(sizes[cid])
        expl_res = float(var_comp[i] / resid_var)
        expl_tot = float(var_comp[i] / total_var)
        cands.append(DarkMatterCandidate(
            candidate_id=f"{source_label}:dm{rank:03d}", rank=rank,
            explained_residual_variance=expl_res, explained_total_variance=expl_tot,
            novelty_score=float(expl_tot * (1.0 - min(1.0, ortho))),
            orthogonality_error=ortho, direction=[float(t) for t in v],
            cluster_id=cid, cluster_size=csize, top_sample_indices=top,
            causal_verification_note="Statistical residual only; causal intervention required before any claim.",
        ))
    cands.sort(key=lambda c: (-c.novelty_score, -c.explained_residual_variance, c.candidate_id))
    for r, c in enumerate(cands, start=1):
        c.rank = r
    return _report(cands)


def record_causal_verification(
    candidate: DarkMatterCandidate,
    causal_effect: float,
    min_effect: float = 0.05,
    passed: bool = True,
    note: str = "",
) -> DarkMatterCandidate:
    """Return a copy with status moved by the causal test result.

    ``causally_verified`` only when ``passed`` and ``|causal_effect| >= min_effect``
    (and the effect is finite); otherwise ``causal_test_failed``.
    """
    ok = bool(passed) and math.isfinite(float(causal_effect)) and abs(float(causal_effect)) >= min_effect
    return dataclasses.replace(
        candidate,
        status=STATUS_VERIFIED if ok else STATUS_FAILED,
        requires_causal_verification=not ok,
        causal_verification_note=note or (
            f"causal_effect={float(causal_effect):.6g} min_effect={min_effect:g} passed={bool(passed)}"
        ),
    )
