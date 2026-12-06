"""``cere/representation`` - cross-model representation alignment and subspace compression.

* :func:`fit_procrustes_alignment` - exact orthogonal Procrustes (SVD of the cross-covariance).
* :func:`fit_ridge_affine_stitcher` - closed-form ridge affine map ``Y ~= X @ W + b``.
* :func:`linear_cka` - centered linear CKA (optionally debiased), bounded in ``[0, 1]``.
* :func:`analyze_subspace_spectrum` - singular values, effective rank, participation ratio.
* :class:`KVSubspaceCompressor` - truncated-SVD compressor with exact Eckart-Young error bounds.
* :func:`export_representation_asset` - export into the unified spine ABI.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .spine import (
    CausalEvidenceStatus,
    PortabilityTier,
    PortableIntelligenceAsset,
    build_asset,
    now_et_iso,
)

_EPS = 1e-12


def _matrix(name: str, arr: Any, *, min_rows: int = 1) -> np.ndarray:
    mat = np.array(arr, dtype=np.float64, copy=True)
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n, d), got shape {mat.shape}")
    if mat.shape[0] < min_rows or mat.shape[1] < 1:
        raise ValueError(f"{name} needs at least {min_rows} row(s) and 1 column, got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be finite")
    return mat


def _pair(source: Any, target: Any, *, min_rows: int = 1) -> tuple[np.ndarray, np.ndarray]:
    x = _matrix("source", source, min_rows=min_rows)
    y = _matrix("target", target, min_rows=min_rows)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"source and target need the same number of rows: {x.shape[0]} vs {y.shape[0]}")
    return x, y


def _mean_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    denom = na * nb
    dots = np.einsum("ij,ij->i", a, b)
    cos = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > _EPS)
    return float(np.mean(np.clip(cos, -1.0, 1.0)))


def _pad_cols(x: np.ndarray, d: int) -> np.ndarray:
    if x.shape[1] == d:
        return x
    return np.hstack([x, np.zeros((x.shape[0], d - x.shape[1]))])


# ---------------------------------------------------------------------------
# Orthogonal Procrustes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcrustesAlignment:
    """``transform(X) = scale * (X - source_mean) @ R[:ds, :dt] + target_mean`` (padded when ``ds != dt``)."""

    rotation: np.ndarray  # (d, d) orthogonal, d = max(d_src, d_tgt)
    source_dim: int
    target_dim: int
    scale: float
    source_mean: np.ndarray
    target_mean: np.ndarray
    reconstruction_mse: float
    mean_cosine: float
    orthogonality_error: float
    n_samples: int

    @property
    def R(self) -> np.ndarray:  # noqa: N802 - conventional symbol
        return self.rotation

    def transform(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.source_dim:
            raise ValueError(f"expected last dimension {self.source_dim}, got shape {np.shape(x)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("input must be finite")
        d = self.rotation.shape[0]
        mapped = _pad_cols(arr - self.source_mean, d) @ self.rotation
        out = self.scale * mapped[:, : self.target_dim] + self.target_mean
        return out[0] if single else out

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "procrustes_alignment",
            "rotation": self.rotation.tolist(),
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "scale": self.scale,
            "source_mean": self.source_mean.tolist(),
            "target_mean": self.target_mean.tolist(),
            "reconstruction_mse": self.reconstruction_mse,
            "mean_cosine": self.mean_cosine,
            "orthogonality_error": self.orthogonality_error,
            "n_samples": self.n_samples,
        }


def fit_procrustes_alignment(
    source: Any, target: Any, *, center: bool = True, allow_scaling: bool = False
) -> ProcrustesAlignment:
    """Solve ``min_R ||X R - Y||_F`` over orthogonal ``R`` exactly via SVD.

    Unequal dimensions are handled by zero-padding the narrower side to ``d = max(ds, dt)`` and
    solving in the padded space, so ``R`` is a genuine ``d x d`` orthogonal matrix (an orthogonal
    embedding when ``ds < dt``, an orthogonal projection when ``ds > dt``).
    """
    x, y = _pair(source, target)
    ds, dt = x.shape[1], y.shape[1]
    d = max(ds, dt)
    mx = x.mean(axis=0) if center else np.zeros(ds)
    my = y.mean(axis=0) if center else np.zeros(dt)
    xc, yc = _pad_cols(x - mx, d), _pad_cols(y - my, d)
    u, s, vt = np.linalg.svd(xc.T @ yc, full_matrices=True)
    rot = u @ vt
    scale = 1.0
    if allow_scaling:
        denom = float(np.sum(xc * xc))
        if denom <= _EPS:
            raise ValueError("cannot fit a scale for an all-zero source")
        scale = float(np.sum(s) / denom)
    pred = scale * (xc @ rot)[:, :dt] + my
    mse = float(np.mean((pred - y) ** 2))
    orth = float(np.linalg.norm(rot.T @ rot - np.eye(d), "fro"))
    return ProcrustesAlignment(
        rotation=rot, source_dim=ds, target_dim=dt, scale=scale, source_mean=mx, target_mean=my,
        reconstruction_mse=mse, mean_cosine=_mean_cosine(pred, y), orthogonality_error=orth, n_samples=x.shape[0],
    )


# ---------------------------------------------------------------------------
# Ridge affine stitcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RidgeAffineStitcher:
    """``Y_hat = X @ W + b``."""

    weights: np.ndarray  # (d_src, d_tgt)
    bias: np.ndarray  # (d_tgt,)
    alpha: float
    mse: float
    r2: float
    mean_cosine: float
    n_samples: int

    @property
    def source_dim(self) -> int:
        return int(self.weights.shape[0])

    @property
    def target_dim(self) -> int:
        return int(self.weights.shape[1])

    def transform(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.source_dim:
            raise ValueError(f"expected last dimension {self.source_dim}, got shape {np.shape(x)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("input must be finite")
        out = arr @ self.weights + self.bias
        return out[0] if single else out

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "ridge_affine_stitcher",
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
            "alpha": self.alpha,
            "mse": self.mse,
            "r2": self.r2,
            "mean_cosine": self.mean_cosine,
            "n_samples": self.n_samples,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
        }


def fit_ridge_affine_stitcher(source: Any, target: Any, *, alpha: float = 1e-2) -> RidgeAffineStitcher:
    """Closed-form ridge fit of ``W`` and ``b`` (the bias is not penalised)."""
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and >= 0")
    x, y = _pair(source, target, min_rows=2)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    gram = xc.T @ xc + alpha * np.eye(x.shape[1])
    w = np.linalg.lstsq(gram, xc.T @ yc, rcond=None)[0] if alpha == 0 else np.linalg.solve(gram, xc.T @ yc)
    b = my - mx @ w
    pred = x @ w + b
    resid = float(np.sum((pred - y) ** 2))
    total = float(np.sum(yc**2))
    r2 = 1.0 - resid / total if total > _EPS else (1.0 if resid <= _EPS else 0.0)
    return RidgeAffineStitcher(
        weights=w, bias=b, alpha=float(alpha), mse=float(np.mean((pred - y) ** 2)),
        r2=float(r2), mean_cosine=_mean_cosine(pred, y), n_samples=x.shape[0],
    )


# ---------------------------------------------------------------------------
# CKA
# ---------------------------------------------------------------------------


def _unbiased_hsic(k: np.ndarray, l: np.ndarray) -> float:
    n = k.shape[0]
    k = k.copy()
    l = l.copy()
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(l, 0.0)
    ones = np.ones(n)
    term1 = float(np.sum(k * l))
    term2 = float(ones @ k @ ones) * float(ones @ l @ ones) / ((n - 1) * (n - 2))
    term3 = 2.0 / (n - 2) * float(ones @ k @ l @ ones)
    return (term1 + term2 - term3) / (n * (n - 3))


def linear_cka(x: Any, y: Any, *, debiased: bool = False) -> float:
    """Centered linear CKA between two representations of the same ``n`` examples.

    ``CKA = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)``; invariant to orthogonal
    transforms and isotropic scaling. Returns ``0.0`` when either matrix has no variance.
    ``debiased=True`` uses the unbiased HSIC estimator (needs ``n >= 4``).
    """
    a, b = _pair(x, y, min_rows=2)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    if debiased:
        n = a.shape[0]
        if n < 4:
            raise ValueError("debiased CKA requires at least 4 samples")
        ka, kb = a @ a.T, b @ b.T
        hab, haa, hbb = _unbiased_hsic(ka, kb), _unbiased_hsic(ka, ka), _unbiased_hsic(kb, kb)
        if haa <= _EPS or hbb <= _EPS:
            return 0.0
        value = hab / math.sqrt(haa * hbb)
    else:
        na, nb = np.linalg.norm(a.T @ a, "fro"), np.linalg.norm(b.T @ b, "fro")
        if na <= _EPS or nb <= _EPS:
            return 0.0
        value = float(np.linalg.norm(b.T @ a, "fro") ** 2 / (na * nb))
    if not math.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))


# ---------------------------------------------------------------------------
# Spectrum analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectrumAnalysis:
    singular_values: np.ndarray
    n_samples: int
    dim: int
    effective_rank: float
    participation_ratio: float
    rank_at_energy: dict[float, int]
    energy_thresholds: tuple[float, ...]
    compression_ratio: float
    numerical_rank: int
    total_energy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "subspace_spectrum",
            "singular_values": self.singular_values.tolist(),
            "n_samples": self.n_samples,
            "dim": self.dim,
            "effective_rank": self.effective_rank,
            "participation_ratio": self.participation_ratio,
            "rank_at_energy": {f"{k:g}": v for k, v in self.rank_at_energy.items()},
            "compression_ratio": self.compression_ratio,
            "numerical_rank": self.numerical_rank,
            "total_energy": self.total_energy,
        }


def _rank_for_energy(s: np.ndarray, threshold: float) -> int:
    energy = s**2
    total = float(energy.sum())
    if total <= 0:
        return 0
    cum = np.cumsum(energy) / total
    return int(min(len(s), np.searchsorted(cum, threshold - 1e-12, side="left") + 1))


def analyze_subspace_spectrum(x: Any, *, energy_thresholds: Sequence[float] = (0.90, 0.95, 0.99)) -> SpectrumAnalysis:
    """Exact SVD spectrum summary of ``X`` (uncentered, as stored - e.g. a KV cache).

    * effective rank = ``exp(-sum p log p)`` with ``p_i = s_i / sum(s)``;
    * participation ratio = ``(sum s^2)^2 / sum s^4``;
    * ``rank_at_energy[t]`` = smallest ``r`` whose top-``r`` singular values hold ``>= t`` of ``sum s^2``;
    * ``compression_ratio`` = ``dim / rank_at_energy[0.95]`` (or the highest threshold given if 0.95 is absent).
    """
    thresholds = tuple(float(t) for t in energy_thresholds)
    if not thresholds or any(not (0.0 < t <= 1.0) for t in thresholds):
        raise ValueError("energy thresholds must lie in (0, 1]")
    mat = _matrix("x", x)
    s = np.linalg.svd(mat, compute_uv=False)
    total_energy = float(np.sum(s**2))
    if total_energy <= _EPS * max(1, mat.size) * 1e-12 or float(s.sum()) <= 0.0:
        raise ValueError("cannot analyse an all-zero matrix")
    p = s / s.sum()
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz))))
    pr = float(total_energy**2 / np.sum(s**4))
    ranks = {t: _rank_for_energy(s, t) for t in thresholds}
    ref = 0.95 if 0.95 in ranks else max(thresholds)
    tol = float(s[0]) * max(mat.shape) * np.finfo(np.float64).eps
    return SpectrumAnalysis(
        singular_values=s, n_samples=mat.shape[0], dim=mat.shape[1], effective_rank=eff_rank,
        participation_ratio=pr, rank_at_energy=ranks, energy_thresholds=thresholds,
        compression_ratio=float(mat.shape[1] / max(1, ranks[ref])), numerical_rank=int(np.sum(s > tol)),
        total_energy=total_energy,
    )


# ---------------------------------------------------------------------------
# KV subspace compression
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressionBoundsReport:
    rank: int
    n_samples: int
    dim: int
    theoretical_mse: float
    empirical_mse: float
    mse_abs_error: float
    mse_identity_holds: bool
    energy_retention: float
    empirical_energy_retention: float
    theoretical_cosine: float
    empirical_cosine: float
    cosine_bound_holds: bool
    mean_row_cosine: float
    min_row_cosine: float
    compression_ratio: float
    generated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "kv_compression_bounds", "rank": self.rank, "n_samples": self.n_samples, "dim": self.dim,
            "theoretical_mse": self.theoretical_mse, "empirical_mse": self.empirical_mse,
            "mse_abs_error": self.mse_abs_error, "mse_identity_holds": self.mse_identity_holds,
            "energy_retention": self.energy_retention, "empirical_energy_retention": self.empirical_energy_retention,
            "theoretical_cosine": self.theoretical_cosine, "empirical_cosine": self.empirical_cosine,
            "cosine_bound_holds": self.cosine_bound_holds, "mean_row_cosine": self.mean_row_cosine,
            "min_row_cosine": self.min_row_cosine, "compression_ratio": self.compression_ratio,
        }


class KVSubspaceCompressor:
    """Truncated-SVD subspace compressor: ``Z = X V_r``, ``X_hat = Z V_r^T``.

    By Eckart-Young the rank-``r`` truncation is MSE-optimal and its mean squared error over the
    ``n * d`` entries equals ``sum_{i>r} s_i^2 / (n d)``. The Frobenius cosine between ``X`` and
    ``X_hat`` is exactly ``sqrt(retained energy)``.
    """

    def __init__(self) -> None:
        self._basis: np.ndarray | None = None  # (d, r)
        self._singular_values: np.ndarray | None = None
        self.rank: int = 0
        self.dim: int = 0
        self.n_fit: int = 0
        self.min_energy: float | None = None
        self._fit_hash: str | None = None

    @property
    def fitted(self) -> bool:
        return self._basis is not None

    @property
    def basis(self) -> np.ndarray:
        self._require_fit()
        assert self._basis is not None
        return self._basis

    def _require_fit(self) -> None:
        if self._basis is None:
            raise RuntimeError("compressor is not fitted")

    def fit(self, x: Any, rank: int | None = None, min_energy: float = 0.95) -> "KVSubspaceCompressor":
        mat = _matrix("x", x)
        if not (0.0 < min_energy <= 1.0):
            raise ValueError("min_energy must lie in (0, 1]")
        full = min(mat.shape)
        _, s, vt = np.linalg.svd(mat, full_matrices=False)
        if float(np.sum(s**2)) <= 0.0:
            raise ValueError("cannot fit on an all-zero matrix")
        if rank is None:
            rank = _rank_for_energy(s, min_energy)
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not (1 <= int(rank) <= full):
            raise ValueError(f"rank must be an integer in [1, {full}]")
        self.rank = int(rank)
        self._basis = vt[: self.rank].T.copy()
        self._singular_values = s
        self.dim, self.n_fit, self.min_energy = mat.shape[1], mat.shape[0], min_energy
        self._fit_hash = hashlib.sha256(np.ascontiguousarray(mat).tobytes()).hexdigest()
        return self

    def compress(self, x: Any) -> np.ndarray:
        self._require_fit()
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dim or not np.all(np.isfinite(arr)):
            raise ValueError(f"x must be finite with last dimension {self.dim}")
        return arr @ self.basis

    def decompress(self, z: Any) -> np.ndarray:
        self._require_fit()
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.rank or not np.all(np.isfinite(arr)):
            raise ValueError(f"z must be finite with last dimension {self.rank}")
        return arr @ self.basis.T

    @property
    def compression_ratio(self) -> float:
        self._require_fit()
        return self.dim / self.rank

    def theoretical_mse(self) -> float:
        """Eckart-Young tail energy of the *fit* data: ``sum(s_tail^2) / (n d)``."""
        self._require_fit()
        assert self._singular_values is not None
        tail = float(np.sum(self._singular_values[self.rank:] ** 2))
        return tail / (self.n_fit * self.dim)

    def energy_retention(self) -> float:
        self._require_fit()
        assert self._singular_values is not None
        e = self._singular_values**2
        return float(e[: self.rank].sum() / e.sum())

    def verify_bounds(self, x: Any, *, rtol: float = 1e-8, atol: float = 1e-12) -> CompressionBoundsReport:
        """Compare empirical reconstruction error on ``x`` with the Eckart-Young prediction.

        The theoretical MSE for ``x`` is the optimal rank-``r`` tail energy of ``x``'s own spectrum;
        it equals the empirical MSE exactly when ``x`` is the fit data (any other data can only do
        worse, never better, than that optimum).
        """
        self._require_fit()
        mat = _matrix("x", x)
        if mat.shape[1] != self.dim:
            raise ValueError(f"x must have last dimension {self.dim}")
        s = np.linalg.svd(mat, compute_uv=False)
        total = float(np.sum(s**2))
        if total <= 0:
            raise ValueError("cannot verify bounds on an all-zero matrix")
        recon = self.decompress(self.compress(mat))
        n, d = mat.shape
        r = min(self.rank, len(s))
        theo_mse = float(np.sum(s[r:] ** 2)) / (n * d)
        emp_mse = float(np.mean((mat - recon) ** 2))
        err = abs(emp_mse - theo_mse)
        same_data = self._fit_hash == hashlib.sha256(np.ascontiguousarray(mat).tobytes()).hexdigest()
        identity = err <= atol + rtol * max(theo_mse, 1e-300) if same_data else emp_mse + atol >= theo_mse * (1 - rtol)
        retention = float(np.sum(s[:r] ** 2)) / total
        emp_ret = float(np.sum(recon**2)) / total
        theo_cos = math.sqrt(max(retention, 0.0)) if same_data else math.sqrt(max(min(emp_ret, 1.0), 0.0))
        flat_x, flat_r = mat.ravel(), recon.ravel()
        denom = np.linalg.norm(flat_x) * np.linalg.norm(flat_r)
        emp_cos = float(flat_x @ flat_r / denom) if denom > _EPS else 0.0
        row_cos = np.array([_mean_cosine(mat[i:i + 1], recon[i:i + 1]) for i in range(n)])
        # On other data the optimal-rank cosine is an upper bound on what this basis can achieve.
        opt_cos = math.sqrt(max(retention, 0.0))
        cos_ok = abs(emp_cos - theo_cos) <= 1e-7 if same_data else emp_cos <= opt_cos + 1e-9
        return CompressionBoundsReport(
            rank=self.rank, n_samples=n, dim=d, theoretical_mse=theo_mse, empirical_mse=emp_mse,
            mse_abs_error=err, mse_identity_holds=bool(identity), energy_retention=retention,
            empirical_energy_retention=emp_ret, theoretical_cosine=theo_cos, empirical_cosine=emp_cos,
            cosine_bound_holds=bool(cos_ok), mean_row_cosine=float(row_cos.mean()), min_row_cosine=float(row_cos.min()),
            compression_ratio=self.compression_ratio, generated_at_et=now_et_iso(),
        )

    def to_dict(self) -> dict[str, Any]:
        self._require_fit()
        return {
            "kind": "kv_subspace_compressor", "rank": self.rank, "dim": self.dim, "n_fit": self.n_fit,
            "basis": self.basis.tolist(), "theoretical_mse": self.theoretical_mse(),
            "energy_retention": self.energy_retention(), "compression_ratio": self.compression_ratio,
        }


# ---------------------------------------------------------------------------
# Spine export
# ---------------------------------------------------------------------------


def export_representation_asset(
    item: ProcrustesAlignment | RidgeAffineStitcher | SpectrumAnalysis | KVSubspaceCompressor | CompressionBoundsReport,
    *,
    donor_provenance: dict[str, Any] | None = None,
    causal_evidence_status: CausalEvidenceStatus | str = CausalEvidenceStatus.behavioral_observed,
    compute_cost_usd: float = 0.0,
    version: str = "1.0.0",
) -> PortableIntelligenceAsset:
    """Export a representation artefact as a ``representation`` spine asset."""
    if isinstance(item, ProcrustesAlignment):
        payload, kind = item.to_dict(), "procrustes"
        transfer = max(0.0, min(1.0, item.mean_cosine))
        io = ({"x": {"shape": [None, item.source_dim]}}, {"y": {"shape": [None, item.target_dim]}})
        pre = [f"source_dim=={item.source_dim}", f"target_dim=={item.target_dim}"]
        tier = PortabilityTier.adapted
    elif isinstance(item, RidgeAffineStitcher):
        payload, kind = item.to_dict(), "ridge_stitcher"
        transfer = max(0.0, min(1.0, item.mean_cosine))
        io = ({"x": {"shape": [None, item.source_dim]}}, {"y": {"shape": [None, item.target_dim]}})
        pre = [f"source_dim=={item.source_dim}", f"target_dim=={item.target_dim}"]
        tier = PortabilityTier.adapted
    elif isinstance(item, SpectrumAnalysis):
        payload, kind = item.to_dict(), "spectrum"
        transfer = max(0.0, min(1.0, 1.0 - item.effective_rank / max(item.dim, 1)))
        io = ({"x": {"shape": [None, item.dim]}}, {"spectrum": "SpectrumAnalysis"})
        pre = [f"dim=={item.dim}"]
        tier = PortabilityTier.universal
    elif isinstance(item, KVSubspaceCompressor):
        payload, kind = item.to_dict(), "kv_compressor"
        transfer = max(0.0, min(1.0, item.energy_retention()))
        io = ({"x": {"shape": [None, item.dim]}}, {"z": {"shape": [None, item.rank]}})
        pre = [f"dim=={item.dim}"]
        tier = PortabilityTier.adapted
    elif isinstance(item, CompressionBoundsReport):
        payload, kind = item.to_dict(), "kv_compression_bounds"
        transfer = max(0.0, min(1.0, item.energy_retention))
        io = ({"x": {"shape": [None, item.dim]}}, {"report": "CompressionBoundsReport"})
        pre = [f"dim=={item.dim}"]
        tier = PortabilityTier.universal
    else:
        raise TypeError("unsupported representation artefact")
    payload = {**payload, "kind": payload.get("kind", kind)}
    return build_asset(
        family="representation", name=f"representation:{kind}", payload=payload, version=version,
        portability=tier, causal_evidence_status=causal_evidence_status, transfer_score=transfer,
        compute_cost_usd=compute_cost_usd, donor_provenance=donor_provenance,
        input_schema=io[0], output_schema=io[1], preconditions=pre,
    )


__all__ = [
    "ProcrustesAlignment", "fit_procrustes_alignment", "RidgeAffineStitcher", "fit_ridge_affine_stitcher",
    "linear_cka", "SpectrumAnalysis", "analyze_subspace_spectrum", "CompressionBoundsReport",
    "KVSubspaceCompressor", "export_representation_asset",
]
