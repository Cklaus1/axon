"""#24 ``cere/dynamics`` — Neural Dynamics of the residual stream.

Analyses a per-layer residual-stream trajectory ``h_0 .. h_{L-1}`` and reports

* per-layer cosine velocity, norm growth, participation-ratio dimensionality,
  and (logit-lens / provided / activation-proxy) Shannon entropy in nats;
* the depth at which entropy converges to its final value;
* a finite-time Lyapunov exponent and a contractive / marginal / expansive label;
* a ``recall_dominated`` vs ``iterative_computation`` regime classification.

Standalone: depends only on the standard library + numpy.  ``spine`` is imported
lazily so the module also composes with the shared spine once it lands.
All timestamps are Eastern Time.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional: the shared spine may not be merged yet
    from . import spine as _spine
except ImportError:  # pragma: no cover - exercised via tests with a blocked import
    _spine = None

SUBSYSTEM_ID = "cere/dynamics"
SUBSYSTEM_NUMBER = 24
SPINE_AVAILABLE = _spine is not None

ET_ZONE = ZoneInfo("America/New_York")

ENTROPY_SOURCE_PROVIDED = "provided"
ENTROPY_SOURCE_LOGIT_LENS = "logit_lens"
ENTROPY_SOURCE_ACTIVATION_PROXY = "activation_proxy"

STABILITY_CONTRACTIVE = "contractive"
STABILITY_MARGINAL = "marginal"
STABILITY_EXPANSIVE = "expansive"
LYAPUNOV_TOLERANCE = 0.02

REGIME_RECALL = "recall_dominated"
REGIME_ITERATIVE = "iterative_computation"
REGIME_DEPTH_THRESHOLD = 0.55

_NORM_EPS = 1e-12
_LOG_EPS = 1e-12


def now_et_iso() -> str:
    """Current time in America/New_York, ISO-8601 with ``-05:00``/``-04:00`` offset."""
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


@dataclass(frozen=True)
class LayerDynamicsMetric:
    layer: int
    cosine_velocity: float
    norm: float
    norm_growth: float
    delta_norm_ratio: float
    effective_dimensionality: float
    logit_entropy: float


@dataclass
class TrajectoryDynamicsReport:
    subsystem_id: str
    subsystem_number: int
    num_layers: int
    hidden_dim: int
    seq_len: int
    layers: tuple[LayerDynamicsMetric, ...]
    entropy_source: str
    entropy_convergence_layer: int
    entropy_convergence_depth: float
    lyapunov_exponent: float
    lyapunov_source: str
    recurrent_stability: str
    regime: str
    regime_confidence: float
    diagnostics: dict[str, float] = field(default_factory=dict)
    timestamp_et: str = field(default_factory=now_et_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_states(name: str, arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim not in (2, 3):
        raise ValueError(f"{name} must have shape (L, D) or (L, S, D); got ndim={a.ndim}")
    if a.shape[0] < 2:
        raise ValueError(f"{name} needs num_layers >= 2; got {a.shape[0]}")
    if a.shape[-1] < 1 or (a.ndim == 3 and a.shape[1] < 1):
        raise ValueError(f"{name} has an empty token/hidden axis")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def _tokens(h: np.ndarray) -> np.ndarray:
    """(L, D) -> (L, 1, D); (L, S, D) unchanged."""
    return h[:, None, :] if h.ndim == 2 else h


def _token_norms(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=-1)


def _cosine_velocity(prev: np.ndarray, cur: np.ndarray) -> float:
    """Mean over tokens of ``1 - cos(prev, cur)``; zero norms handled without NaN.

    Both zero -> identical (velocity 0); exactly one zero -> orthogonal (velocity 1).
    """
    np_, nc = _token_norms(prev), _token_norms(cur)
    out = np.empty(prev.shape[0], dtype=np.float64)
    for i in range(prev.shape[0]):
        a_zero, b_zero = np_[i] < _NORM_EPS, nc[i] < _NORM_EPS
        if a_zero and b_zero:
            cos = 1.0
        elif a_zero or b_zero:
            cos = 0.0
        else:
            cos = float(np.dot(prev[i], cur[i]) / (np_[i] * nc[i]))
        out[i] = 1.0 - min(1.0, max(-1.0, cos))
    return float(out.mean())


def participation_ratio(matrix: np.ndarray) -> float:
    """``(sum λ)^2 / sum λ^2`` with ``λ = σ^2`` the squared singular values."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("participation_ratio expects a 2-D matrix")
    lam = np.linalg.svd(m, compute_uv=False) ** 2
    denom = float(np.sum(lam**2))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(lam) ** 2 / denom)


def _entropy_from_logits(logits: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("logit-lens projection produced non-finite logits")
    z = z - z.max()
    logp = z - np.log(np.sum(np.exp(z)))
    p = np.exp(logp)
    return float(-np.sum(p * logp))


def _activation_entropy(vec: np.ndarray) -> float:
    e = vec**2
    tot = float(e.sum())
    if tot <= 0.0:
        return 0.0
    p = e / tot
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _frob(x: np.ndarray) -> float:
    return float(np.linalg.norm(x.reshape(-1)))


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def analyze_residual_trajectory(
    hidden_states: np.ndarray,
    unembed_matrix: np.ndarray | None = None,
    logit_entropies: np.ndarray | list[float] | None = None,
    perturbed_states: np.ndarray | None = None,
    perturbation_eps: float = 1e-3,
    entropy_tolerance: float = 0.05,
) -> TrajectoryDynamicsReport:
    """Analyse a residual-stream trajectory; fail-closed on invalid inputs."""
    h = _as_states("hidden_states", hidden_states)
    if not (math.isfinite(perturbation_eps) and perturbation_eps > 0.0):
        raise ValueError("perturbation_eps must be a positive finite number")
    if not (math.isfinite(entropy_tolerance) and entropy_tolerance >= 0.0):
        raise ValueError("entropy_tolerance must be a non-negative finite number")
    n_layers = h.shape[0]
    is_2d = h.ndim == 2
    ht = _tokens(h)
    seq_len, hidden_dim = ht.shape[1], ht.shape[2]

    # --- entropy source -----------------------------------------------------
    entropies = np.empty(n_layers, dtype=np.float64)
    if logit_entropies is not None:
        prov = np.asarray(logit_entropies, dtype=np.float64)
        if prov.shape != (n_layers,):
            raise ValueError(f"logit_entropies must have shape ({n_layers},); got {prov.shape}")
        if not np.all(np.isfinite(prov)) or np.any(prov < 0.0):
            raise ValueError("logit_entropies must be finite and non-negative")
        entropies[:] = prov
        source = ENTROPY_SOURCE_PROVIDED
    elif unembed_matrix is not None:
        u = np.asarray(unembed_matrix, dtype=np.float64)
        if u.ndim != 2 or u.shape[0] != hidden_dim:
            raise ValueError(f"unembed_matrix must have shape ({hidden_dim}, V); got {u.shape}")
        if not np.all(np.isfinite(u)):
            raise ValueError("unembed_matrix contains NaN/Inf")
        for li in range(n_layers):
            entropies[li] = float(np.mean([_entropy_from_logits(tok @ u) for tok in ht[li]]))
        source = ENTROPY_SOURCE_LOGIT_LENS
    else:
        for li in range(n_layers):
            entropies[li] = float(np.mean([_activation_entropy(tok) for tok in ht[li]]))
        source = ENTROPY_SOURCE_ACTIVATION_PROXY

    # --- per-layer metrics ----------------------------------------------------
    norms = np.array([_token_norms(ht[li]).mean() for li in range(n_layers)])
    layers: list[LayerDynamicsMetric] = []
    velocities = np.zeros(n_layers)
    delta_ratios = np.zeros(n_layers)
    for li in range(n_layers):
        if li == 0:
            vel = growth = ratio = 0.0
        else:
            vel = _cosine_velocity(ht[li - 1], ht[li])
            growth = float((norms[li] - norms[li - 1]) / (norms[li - 1] + _NORM_EPS))
            ratio = float(
                np.mean(_token_norms(ht[li] - ht[li - 1]) / (_token_norms(ht[li - 1]) + _NORM_EPS))
            )
        velocities[li], delta_ratios[li] = vel, ratio
        mat = h[: li + 1] if is_2d else ht[li]
        layers.append(
            LayerDynamicsMetric(
                layer=li,
                cosine_velocity=float(vel),
                norm=float(norms[li]),
                norm_growth=growth,
                delta_norm_ratio=ratio,
                effective_dimensionality=participation_ratio(mat),
                logit_entropy=float(entropies[li]),
            )
        )

    # --- entropy convergence --------------------------------------------------
    final_entropy = entropies[-1]
    within = np.abs(entropies - final_entropy) <= entropy_tolerance
    conv_layer = n_layers - 1
    for li in range(n_layers - 1, -1, -1):
        if within[li]:
            conv_layer = li
        else:
            break
    conv_depth = conv_layer / (n_layers - 1)

    # --- Lyapunov exponent ----------------------------------------------------
    lyap_source: str
    extra: dict[str, float] = {}
    if perturbed_states is not None:
        hp = _as_states("perturbed_states", perturbed_states)
        if hp.shape != h.shape:
            raise ValueError(f"perturbed_states shape {hp.shape} != hidden_states shape {h.shape}")
        delta = np.array([_frob(hp[li] - h[li]) for li in range(n_layers)])
        if delta[0] <= 0.0:
            raise ValueError("perturbed_states must differ from hidden_states at layer 0")
        steps = np.log((delta[1:] + _LOG_EPS) / (delta[:-1] + _LOG_EPS))
        lyap = float(steps.sum() / (n_layers - 1))
        lyap_source = "perturbed"
        extra["initial_perturbation_ratio"] = float(delta[0] / (_frob(h[0]) + _NORM_EPS))
        extra["nominal_perturbation_eps"] = float(perturbation_eps)
    elif n_layers >= 3:
        d = np.array([_frob(h[li] - h[li - 1]) for li in range(1, n_layers)])  # d[l-1] = ||h_l-h_{l-1}||
        terms = np.log((d[1:] + _LOG_EPS) / (d[:-1] + _LOG_EPS))
        lyap = float(terms.sum() / (n_layers - 1))
        lyap_source = "local_amplification"
    else:
        lyap = float(math.log((_frob(h[1]) + _LOG_EPS) / (_frob(h[0]) + _LOG_EPS)))
        lyap_source = "norm_growth"
    if lyap > LYAPUNOV_TOLERANCE:
        stability = STABILITY_EXPANSIVE
    elif lyap < -LYAPUNOV_TOLERANCE:
        stability = STABILITY_CONTRACTIVE
    else:
        stability = STABILITY_MARGINAL

    # --- regime ---------------------------------------------------------------
    v = velocities[1:]
    n_tr = v.shape[0]
    n_early = max(1, (n_tr + 1) // 2)
    early_v, late_v = v[:n_early], v[n_early:] if n_tr > 1 else v
    early_mean, late_mean = float(early_v.mean()), float(late_v.mean())
    ratio_ld = late_mean / (early_mean + 1e-12) if early_mean > 1e-12 else (1.0 if late_mean > 1e-12 else 0.0)
    e2 = delta_ratios[1:] ** 2
    total_e = float(e2.sum())
    late_e = float(e2[n_early:].sum()) if n_tr > 1 else total_e
    late_energy_fraction = late_e / total_e if total_e > 0.0 else 0.0

    def _sig(x: float) -> float:
        return float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))

    s_ratio = _sig(4.0 * (min(ratio_ld, 5.0) - 0.6))
    s_depth = _sig(10.0 * (conv_depth - REGIME_DEPTH_THRESHOLD))
    s_energy = _sig(6.0 * (late_energy_fraction - 0.5))
    score = (s_ratio + s_depth + s_energy) / 3.0
    regime = REGIME_ITERATIVE if score >= 0.5 else REGIME_RECALL
    confidence = float(min(1.0, max(0.0, abs(2.0 * score - 1.0))))
    diagnostics = {
        "early_mean_velocity": early_mean,
        "late_mean_velocity": late_mean,
        "late_early_velocity_ratio": float(ratio_ld),
        "late_energy_fraction": float(late_energy_fraction),
        "entropy_convergence_depth": float(conv_depth),
        "iterative_score": float(score),
        **extra,
    }
    return TrajectoryDynamicsReport(
        subsystem_id=SUBSYSTEM_ID,
        subsystem_number=SUBSYSTEM_NUMBER,
        num_layers=n_layers,
        hidden_dim=hidden_dim,
        seq_len=seq_len,
        layers=tuple(layers),
        entropy_source=source,
        entropy_convergence_layer=int(conv_layer),
        entropy_convergence_depth=float(conv_depth),
        lyapunov_exponent=lyap,
        lyapunov_source=lyap_source,
        recurrent_stability=stability,
        regime=regime,
        regime_confidence=confidence,
        diagnostics=diagnostics,
    )
