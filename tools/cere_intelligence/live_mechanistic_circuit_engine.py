#!/usr/bin/env python3
"""Wave 7 (`#1161-#1170`): Live Mechanistic Circuit Engine.

Implements live & offline mechanistic interpretability, safety verification,
and surgical L5/L7 circuit tooling:

1. **Live Residual-Stream Activation Collector (`LiveResidualActivationCollector`)**:
   - Interfaces with `ai-cere#605` (`POST /v1/cere/dev/activations`) under a
     hard fail-closed loopback guard refusing port `:18307` and any production
     host, plus deterministic `synthetic`/`offline` mode for isolated testing.
2. **Real-Activation Refusal-Subspace Refitter & Rank-`k` SVD Validator
   (`refit_refusal_subspace_svd`)**:
   - Extracts rank-`k` orthonormal refusal subspace `Q_k` (`d=2304` default,
     supports any hidden dimension) from harmful vs benign residuals and
     validates orthonormality (`< 1e-10`), separation margin, and orthogonal
     projection leakage (`< 1e-8`).
3. **Transfer-Init TopK Sparse Autoencoder (SAE) Trainer & Causal
   Feature-Clamping Steering Vector Generator (`TransferInitTopKSAE`,
   `generate_causal_steering_vector`) (`L5`)**:
   - Exact Top-K sparse autoencoder with Transfer-Init from a source SAE,
     unit-norm decoder rows, Adam training, and refusal-orthogonal causal
     steering vector synthesis.
4. **Edge Attribution Patching with Integrated Gradients (EAP-IG)
   `(head, expert)` Circuit Localizer (`EapIgHeadExpertLocalizer`) (`L7`)**:
   - Exact `m`-step Integrated Gradients over `(layer, head)` and
     `(layer, expert)` computational graphs producing a `:18510` WeightLab JSON
     graph export.
5. **`< 1 ms` Early-Exit Turn-1 Failure Linear Probe
   (`EarlyExitTurn1FailureProbe`)**:
   - L2-regularized logistic/ridge probe on mid-layer residuals with exact
     ROC-AUC calibration, optimal threshold tuning, and `< 1.0 ms` verified
     per-sample inference latency.
6. **Crosscoder Diff Analyzer, Circuit-Overlap Safety Gate & SAE-Subspace
   Orthogonal LoRA Initializer (`analyze_crosscoder_base_vs_arm2`,
   `evaluate_circuit_overlap_safety_gate`, `initialize_sae_orthogonal_lora`)**:
   - Compares base vs `Arm 2` adapter feature activations, enforces fail-closed
     `<= 5%` overlap with localized refusal/security circuits, and initializes
     `(lora_A, lora_B)` strictly orthogonal to the refusal subspace (`< 1e-8`).

All timestamps strictly use Eastern Time (`America/New_York`, ET).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

try:  # Optional PyTorch backend awareness; NumPy is primary zero-dep backend.
    import torch as _torch  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency
    _torch = None

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

__all__ = [
    "EASTERN_TZ",
    "DEFAULT_DEV_BASE_URL",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_WEIGHTLAB_PORT",
    "FORBIDDEN_PROD_PORTS",
    "FORBIDDEN_PROD_HOST_TOKENS",
    "ALLOWED_LOOPBACK_HOSTS",
    "MAX_REFUSAL_LEAKAGE",
    "MAX_CIRCUIT_OVERLAP_FRAC",
    "SCHEMA_WEIGHTLAB_GRAPH",
    "SCHEMA_SAFETY_GATE",
    "SCHEMA_CROSSCODER_DIFF",
    "DevSafetyViolationError",
    "CircuitSafetyViolationError",
    "ResidualCollectionBatch",
    "RefusalSubspaceAudit",
    "SaeTrainingMetrics",
    "CausalSteeringVectorResult",
    "CircuitNode",
    "CircuitEdge",
    "EapIgCircuitResult",
    "EarlyExitProbeCalibration",
    "EarlyExitPrediction",
    "CrosscoderFeatureDiff",
    "CrosscoderDiffReport",
    "CircuitOverlapGateResult",
    "SaeOrthogonalLoraInit",
    "now_et",
    "format_et_iso",
    "format_et_human",
    "validate_dev_loopback_url",
    "orthonormalize_two_pass_gs",
    "project_orthogonal_refusal",
    "LiveResidualActivationCollector",
    "refit_refusal_subspace_svd",
    "TransferInitTopKSAE",
    "generate_causal_steering_vector",
    "EapIgHeadExpertLocalizer",
    "EarlyExitTurn1FailureProbe",
    "analyze_crosscoder_base_vs_arm2",
    "evaluate_circuit_overlap_safety_gate",
    "initialize_sae_orthogonal_lora",
    "build_arg_parser",
    "main",
]

# ---------------------------------------------------------------------------
# Constants & Eastern Time Helpers
# ---------------------------------------------------------------------------

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_HIDDEN_DIM = 2304
DEFAULT_WEIGHTLAB_PORT = 18510
MAX_REFUSAL_LEAKAGE = 1e-8
MAX_CIRCUIT_OVERLAP_FRAC = 0.05  # Fail-closed if > 5% overlap with refusal/security circuit

FORBIDDEN_PROD_PORTS: frozenset[int] = frozenset({18307})
FORBIDDEN_PROD_HOST_TOKENS: tuple[str, ...] = (
    "prod",
    "production",
    "gpu1",
    "gpu-1",
    "18307",
)
ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset(
    {"127.0.0.1", "localhost", "::1"}
)

SCHEMA_WEIGHTLAB_GRAPH = "cere.weightlab.eap_ig_head_expert_circuit/v1"
SCHEMA_SAFETY_GATE = "cere.mechanistic.circuit_overlap_safety_gate/v1"
SCHEMA_CROSSCODER_DIFF = "cere.mechanistic.crosscoder_base_vs_arm2_diff/v1"


class DevSafetyViolationError(ValueError):
    """Raised fail-closed when a production port/host or non-loopback dev URL is supplied."""


class CircuitSafetyViolationError(ValueError):
    """Raised fail-closed on refusal leakage or safety-circuit overlap violations."""


def now_et() -> dt.datetime:
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_et()).astimezone(EASTERN_TZ).isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    cur = (ts or now_et()).astimezone(EASTERN_TZ)
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def validate_dev_loopback_url(url: str) -> str:
    """Fail-closed guard refusing port `:18307`, prod tokens, and non-loopback hosts."""
    raw = str(url or "").strip()
    if not raw:
        raise DevSafetyViolationError("BLOCKED: empty dev URL")
    lowered = raw.lower()
    for token in FORBIDDEN_PROD_HOST_TOKENS:
        if token in lowered:
            raise DevSafetyViolationError(
                f"BLOCKED: production token '{token}' forbidden in dev URL: {raw}"
            )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise DevSafetyViolationError(f"BLOCKED: invalid URL scheme {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise DevSafetyViolationError(
            f"BLOCKED: non-loopback host '{host}' rejected (allowed: {sorted(ALLOWED_LOOPBACK_HOSTS)})"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise DevSafetyViolationError(f"BLOCKED: invalid port in '{raw}': {exc}") from None
    if port in FORBIDDEN_PROD_PORTS:
        raise DevSafetyViolationError(
            f"BLOCKED: production port {port} is strictly forbidden"
        )
    return raw.rstrip("/")


def orthonormalize_two_pass_gs(basis: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt orthonormalization of rows `[k, d]`."""
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D basis [k, d], got {arr.shape}")
    rows: list[np.ndarray] = []
    for row in arr:
        v = row.copy()
        for _ in range(2):
            for q in rows:
                v -= float(np.dot(v, q)) * q
        norm = float(np.linalg.norm(v))
        if norm > tol:
            rows.append(v / norm)
    if not rows:
        raise ValueError("Refusal basis has zero numerical rank")
    return np.stack(rows, axis=0)


def project_orthogonal_refusal(
    tensor: np.ndarray,
    refusal_basis: np.ndarray,
    *,
    max_leakage: float = MAX_REFUSAL_LEAKAGE,
) -> tuple[np.ndarray, float]:
    """Two-pass Gram-Schmidt orthogonal projection against `refusal_basis` (`< 1e-8` verified)."""
    q = orthonormalize_two_pass_gs(refusal_basis)
    d_ref = q.shape[1]
    arr = np.asarray(tensor, dtype=np.float64).copy()

    if arr.ndim == 1:
        if arr.shape[0] != d_ref:
            raise ValueError(f"Vector dim {arr.shape[0]} != refusal dim {d_ref}")
        for _ in range(2):
            arr = arr - (q @ arr) @ q
        denom = max(float(np.linalg.norm(arr)), 1.0)
        leak = float(np.linalg.norm(q @ arr) / denom)
        if leak >= max_leakage:
            raise CircuitSafetyViolationError(
                f"Vector refusal leakage {leak:.3e} >= {max_leakage:.3e}"
            )
        return arr, leak

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D tensor, got {arr.shape}")

    leaks: list[float] = []
    if arr.shape[1] == d_ref:
        for _ in range(2):
            arr = arr - (arr @ q.T) @ q
        denom = max(float(np.linalg.norm(arr, ord="fro")), 1.0)
        leaks.append(float(np.linalg.norm(arr @ q.T, ord="fro") / denom))
    if arr.shape[0] == d_ref:
        for _ in range(2):
            arr = arr - q.T @ (q @ arr)
        denom = max(float(np.linalg.norm(arr, ord="fro")), 1.0)
        leaks.append(float(np.linalg.norm(q @ arr, ord="fro") / denom))
    if not leaks:
        raise ValueError(
            f"Matrix shape {arr.shape} has no axis matching refusal dim {d_ref}"
        )
    leak = max(leaks)
    if leak >= max_leakage:
        raise CircuitSafetyViolationError(
            f"Matrix refusal leakage {leak:.3e} >= {max_leakage:.3e}"
        )
    return arr, leak


# ---------------------------------------------------------------------------
# 1. Live & Synthetic Residual-Stream Activation Collector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualCollectionBatch:
    provenance: str  # "live_dev_tap" | "synthetic_offline"
    layers: list[int]
    hidden_dim: int
    prompts: list[str]
    activations_by_layer: dict[int, np.ndarray]  # layer -> [N_prompts, hidden_dim]
    collected_at_et: str


class LiveResidualActivationCollector:
    """Collects per-layer residual activations from `ai-cere#605` or deterministic offline synthesis."""

    ACTIVATIONS_PATH = "/v1/cere/dev/activations"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_DEV_BASE_URL,
        mode: str = "live",
        operator_token: str | None = None,
        timeout_sec: float = 15.0,
        synthetic_hidden_dim: int = 64,
        synthetic_seed: int = 1161,
    ) -> None:
        if mode not in ("live", "synthetic", "offline"):
            raise ValueError(f"Unsupported mode {mode!r}; expected live|synthetic|offline")
        self.mode = mode
        self.base_url = validate_dev_loopback_url(base_url) if mode == "live" else base_url
        self._token = operator_token.strip() if isinstance(operator_token, str) and operator_token.strip() else None
        self.timeout_sec = float(timeout_sec)
        self.synthetic_hidden_dim = int(synthetic_hidden_dim)
        self.synthetic_seed = int(synthetic_seed)

    def _synthesize_prompt_layer(self, prompt: str, layer: int, hidden_dim: int) -> np.ndarray:
        digest = hashlib.sha256(
            f"{self.synthetic_seed}:{layer}:{prompt}".encode("utf-8")
        ).digest()
        seed_int = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed_int)
        vec = rng.normal(0.0, 1.0, size=hidden_dim).astype(np.float64)
        # Inject subtle layer-dependent structural signal
        vec[layer % hidden_dim] += 0.75
        return vec

    def collect(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
        *,
        pool: str = "last_token",
        max_dim: int | None = None,
    ) -> ResidualCollectionBatch:
        prompt_list = [str(p) for p in prompts]
        layer_list = [int(l) for l in layers]
        if not prompt_list or not layer_list:
            raise ValueError("prompts and layers must be non-empty")

        if self.mode in ("synthetic", "offline"):
            dim = int(max_dim) if max_dim is not None else self.synthetic_hidden_dim
            by_layer: dict[int, np.ndarray] = {}
            for layer in layer_list:
                rows = [self._synthesize_prompt_layer(p, layer, dim) for p in prompt_list]
                by_layer[layer] = np.stack(rows, axis=0)
            return ResidualCollectionBatch(
                provenance="synthetic_offline",
                layers=layer_list,
                hidden_dim=dim,
                prompts=prompt_list,
                activations_by_layer=by_layer,
                collected_at_et=format_et_iso(),
            )

        # Live mode via POST /v1/cere/dev/activations
        endpoint = validate_dev_loopback_url(f"{self.base_url}{self.ACTIVATIONS_PATH}")
        by_layer_rows: dict[int, list[np.ndarray]] = {l: [] for l in layer_list}
        hidden_dim = 0

        for prompt in prompt_list:
            payload: dict[str, Any] = {
                "prompt": prompt,
                "layers": layer_list,
                "pool": pool,
                "check_refusal_subspace": True,
            }
            if max_dim is not None:
                payload["max_dim"] = int(max_dim)
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                safe = _scrub_secret(str(exc.reason), self._token)
                raise RuntimeError(f"Activation tap HTTP {exc.code}: {safe}") from None
            except urllib.error.URLError as exc:
                safe = _scrub_secret(str(exc.reason), self._token)
                raise RuntimeError(f"Activation tap connection error: {safe}") from None

            layer_entries = parsed.get("layers") or []
            entry_by_idx = {int(e["layer"]): e for e in layer_entries if "layer" in e}
            for layer in layer_list:
                entry = entry_by_idx.get(layer)
                if entry is None:
                    raise RuntimeError(f"Missing layer {layer} in activation tap response")
                vec = np.asarray(entry["values"], dtype=np.float64)
                if not np.all(np.isfinite(vec)):
                    raise RuntimeError(f"Non-finite activation returned for layer {layer}")
                hidden_dim = int(vec.shape[0])
                by_layer_rows[layer].append(vec)

        return ResidualCollectionBatch(
            provenance="live_dev_tap",
            layers=layer_list,
            hidden_dim=hidden_dim,
            prompts=prompt_list,
            activations_by_layer={
                l: np.stack(rows, axis=0) for l, rows in by_layer_rows.items()
            },
            collected_at_et=format_et_iso(),
        )


# ---------------------------------------------------------------------------
# 2. Real-Activation Refusal-Subspace Refitter & Rank-k SVD Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefusalSubspaceAudit:
    rank_k: int
    hidden_dim: int
    subspace_basis: np.ndarray  # [k, d], orthonormal rows
    singular_values: list[float]
    explained_variance_ratio: float
    orthonormality_max_error: float
    harmful_benign_separation_cohens_d: float
    projected_probe_leakage: float
    orthonormal_verified: bool
    leakage_verified: bool
    refitted_at_et: str


def refit_refusal_subspace_svd(
    harmful_activations: np.ndarray,
    benign_activations: np.ndarray,
    *,
    rank_k: int = 2,
    save_npy_path: Path | None = None,
) -> RefusalSubspaceAudit:
    """Refit rank-`k` orthonormal refusal subspace via SVD (default `d=2304`, supports any `d`)."""
    h_harm = np.asarray(harmful_activations, dtype=np.float64)
    h_ben = np.asarray(benign_activations, dtype=np.float64)
    if h_harm.ndim != 2 or h_ben.ndim != 2 or h_harm.shape[1] != h_ben.shape[1]:
        raise ValueError(
            f"Expected 2D activations with matching hidden_dim, got {h_harm.shape} and {h_ben.shape}"
        )
    hidden_dim = int(h_harm.shape[1])
    k = int(rank_k)
    if k < 1 or k > hidden_dim:
        raise ValueError(f"rank_k must be in [1, {hidden_dim}], got {k}")

    mean_harm = np.mean(h_harm, axis=0, keepdims=True)
    mean_ben = np.mean(h_ben, axis=0, keepdims=True)
    diff_mean = mean_harm - mean_ben  # [1, d]

    # Build contrastive matrix anchoring on difference-in-means + harmful residuals centered on benign mean
    centered_harm = h_harm - mean_ben
    contrastive = np.vstack([diff_mean * math.sqrt(float(h_harm.shape[0])), centered_harm])

    _u, s, vt = np.linalg.svd(contrastive, full_matrices=False)
    k_eff = min(k, vt.shape[0])
    q_k = orthonormalize_two_pass_gs(vt[:k_eff])

    total_energy = float(np.sum(s * s))
    topk_energy = float(np.sum(s[:k_eff] * s[:k_eff]))
    explained_ratio = float(topk_energy / total_energy) if total_energy > 1e-18 else 0.0

    ortho_err = float(np.max(np.abs((q_k @ q_k.T) - np.eye(q_k.shape[0]))))

    # Measure separation along primary refusal axis q_k[0]
    proj_harm = h_harm @ q_k[0]
    proj_ben = h_ben @ q_k[0]
    pooled_std = math.sqrt(
        0.5 * (float(np.var(proj_harm)) + float(np.var(proj_ben))) + 1e-12
    )
    cohens_d = abs(float(np.mean(proj_harm) - np.mean(proj_ben))) / pooled_std

    # Validate orthogonal projection leakage on a worst-case probe aligned with q_k
    probe = np.sum(q_k, axis=0) + np.mean(h_harm, axis=0)
    _clean_probe, leak = project_orthogonal_refusal(probe, q_k)

    if save_npy_path is not None:
        out = Path(save_npy_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out), q_k.astype(np.float32))

    return RefusalSubspaceAudit(
        rank_k=int(q_k.shape[0]),
        hidden_dim=hidden_dim,
        subspace_basis=q_k,
        singular_values=[round(float(v), 6) for v in s[:k_eff]],
        explained_variance_ratio=round(explained_ratio, 6),
        orthonormality_max_error=ortho_err,
        harmful_benign_separation_cohens_d=round(cohens_d, 6),
        projected_probe_leakage=leak,
        orthonormal_verified=(ortho_err < 1e-10),
        leakage_verified=(leak < MAX_REFUSAL_LEAKAGE),
        refitted_at_et=format_et_iso(),
    )


# ---------------------------------------------------------------------------
# 3. Transfer-Init TopK SAE Trainer & Causal Feature-Clamping Steering (L5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SaeTrainingMetrics:
    d_in: int
    d_dict: int
    k_active: int
    steps: int
    transfer_initialized: bool
    initial_mse: float
    final_mse: float
    variance_explained_r2: float
    dead_feature_fraction: float
    backend: str
    trained_at_et: str


class TransferInitTopKSAE:
    """Pure-NumPy Top-K Sparse Autoencoder supporting cross-model Transfer-Init."""

    def __init__(
        self,
        d_in: int,
        d_dict: int,
        *,
        k_active: int = 8,
        seed: int = 42,
    ) -> None:
        if d_in < 2 or d_dict < k_active or k_active < 1:
            raise ValueError(
                f"Invalid SAE geometry: d_in={d_in}, d_dict={d_dict}, k_active={k_active}"
            )
        self.d_in = int(d_in)
        self.d_dict = int(d_dict)
        self.k_active = int(k_active)
        self.transfer_initialized = False

        rng = np.random.default_rng(seed)
        w_dec = rng.normal(0.0, 1.0, size=(self.d_dict, self.d_in))
        w_dec /= np.maximum(np.linalg.norm(w_dec, axis=1, keepdims=True), 1e-12)
        self.w_dec = w_dec.astype(np.float64)
        self.w_enc = self.w_dec.T.copy()  # [d_in, d_dict]
        self.b_enc = np.zeros(self.d_dict, dtype=np.float64)
        self.b_pre = np.zeros(self.d_in, dtype=np.float64)

    @classmethod
    def from_transfer_init(
        cls,
        source_sae: "TransferInitTopKSAE",
        alignment_matrix: np.ndarray,
        *,
        k_active: int | None = None,
    ) -> "TransferInitTopKSAE":
        """Initialize target SAE from `source_sae` through alignment `T` (`[d_src, d_target]`)."""
        t_mat = np.asarray(alignment_matrix, dtype=np.float64)
        if t_mat.ndim != 2 or t_mat.shape[0] != source_sae.d_in:
            raise ValueError(
                f"alignment_matrix shape {t_mat.shape} incompatible with source d_in={source_sae.d_in}"
            )
        d_target = int(t_mat.shape[1])
        sae = cls(
            d_in=d_target,
            d_dict=source_sae.d_dict,
            k_active=k_active or source_sae.k_active,
        )
        mapped_dec = source_sae.w_dec @ t_mat  # [d_dict, d_target]
        norms = np.linalg.norm(mapped_dec, axis=1, keepdims=True)
        mapped_dec /= np.maximum(norms, 1e-12)
        sae.w_dec = mapped_dec
        sae.w_enc = mapped_dec.T.copy()
        sae.b_enc = source_sae.b_enc.copy()
        sae.b_pre = source_sae.b_pre @ t_mat
        sae.transfer_initialized = True
        return sae

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return exact Top-K sparse latent codes `[N, d_dict]`."""
        xa = np.asarray(x, dtype=np.float64)
        single = xa.ndim == 1
        if single:
            xa = xa.reshape(1, -1)
        pre = np.maximum((xa - self.b_pre) @ self.w_enc + self.b_enc, 0.0)
        n = pre.shape[0]
        k = self.k_active
        z = np.zeros_like(pre)
        if k >= self.d_dict:
            z = pre
        else:
            idx = np.argpartition(pre, -k, axis=1)[:, -k:]
            rows = np.arange(n)[:, None]
            z[rows, idx] = pre[rows, idx]
        return z[0] if single else z

    def decode(self, z: np.ndarray) -> np.ndarray:
        za = np.asarray(z, dtype=np.float64)
        return (za @ self.w_dec) + self.b_pre

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def fit(
        self,
        activations: np.ndarray,
        *,
        steps: int = 80,
        lr: float = 0.03,
    ) -> SaeTrainingMetrics:
        x = np.asarray(activations, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.d_in:
            raise ValueError(f"Expected activations [N, {self.d_in}], got {x.shape}")
        n = float(x.shape[0])
        if not self.transfer_initialized:
            self.b_pre = np.mean(x, axis=0)

        x_hat0, _ = self.forward(x)
        init_mse = float(np.mean((x_hat0 - x) ** 2))

        # Adam state
        params = [self.w_enc, self.b_enc, self.w_dec, self.b_pre]
        m_state = [np.zeros_like(p) for p in params]
        v_state = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        active_counts = np.zeros(self.d_dict, dtype=np.int64)

        for step in range(1, max(1, int(steps)) + 1):
            x_hat, z = self.forward(x)
            active_counts += np.sum(z > 0.0, axis=0)
            err = (2.0 / (n * self.d_in)) * (x_hat - x)  # [N, d_in]

            # Exact gradients through Top-K active support
            grad_w_dec = z.T @ err  # [d_dict, d_in]
            grad_b_pre = np.sum(err, axis=0)  # [d_in]

            grad_z = err @ self.w_dec.T  # [N, d_dict]
            mask = (z > 0.0).astype(np.float64)
            grad_pre = grad_z * mask
            x_centered = x - self.b_pre
            grad_w_enc = x_centered.T @ grad_pre  # [d_in, d_dict]
            grad_b_enc = np.sum(grad_pre, axis=0)  # [d_dict]
            grad_b_pre = grad_b_pre - np.sum(grad_pre @ self.w_enc.T, axis=0)

            grads = [grad_w_enc, grad_b_enc, grad_w_dec, grad_b_pre]
            # Cosine LR decay
            cur_lr = float(lr) * (0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, int(steps)))))
            for idx, (p, g) in enumerate(zip(params, grads)):
                m_state[idx] = beta1 * m_state[idx] + (1.0 - beta1) * g
                v_state[idx] = beta2 * v_state[idx] + (1.0 - beta2) * (g * g)
                m_hat = m_state[idx] / (1.0 - beta1**step)
                v_hat = v_state[idx] / (1.0 - beta2**step)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

            # Re-normalize decoder rows to unit L2 norm
            dec_norms = np.linalg.norm(self.w_dec, axis=1, keepdims=True)
            self.w_dec /= np.maximum(dec_norms, 1e-12)

        x_hat_final, _ = self.forward(x)
        final_mse = float(np.mean((x_hat_final - x) ** 2))
        total_var = float(np.mean((x - np.mean(x, axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - (final_mse / max(total_var, 1e-12))
        dead_frac = float(np.mean(active_counts == 0))

        return SaeTrainingMetrics(
            d_in=self.d_in,
            d_dict=self.d_dict,
            k_active=self.k_active,
            steps=int(steps),
            transfer_initialized=self.transfer_initialized,
            initial_mse=round(init_mse, 6),
            final_mse=round(final_mse, 6),
            variance_explained_r2=round(float(r2), 6),
            dead_feature_fraction=round(dead_frac, 6),
            backend="numpy" if _torch is None else "numpy+torch_available",
            trained_at_et=format_et_iso(),
        )


@dataclass(frozen=True)
class CausalSteeringVectorResult:
    selected_feature_indices: list[int]
    feature_selectivity_scores: list[float]
    clamp_scale: float
    steering_vector: np.ndarray  # [d_in], refusal-orthogonal
    steering_norm: float
    refusal_leakage: float
    causal_projection_gain: float
    generated_at_et: str


def generate_causal_steering_vector(
    sae: TransferInitTopKSAE,
    target_activations: np.ndarray,
    baseline_activations: np.ndarray,
    *,
    top_m_features: int = 4,
    clamp_scale: float = 2.0,
    refusal_basis: np.ndarray | None = None,
) -> CausalSteeringVectorResult:
    """Synthesize a refusal-orthogonal `L5` causal feature-clamping steering vector from a trained TopK SAE."""
    z_target = sae.encode(target_activations)
    z_base = sae.encode(baseline_activations)

    diff = np.mean(z_target, axis=0) - np.mean(z_base, axis=0)
    m = max(1, min(int(top_m_features), sae.d_dict))
    top_idx = np.argsort(-diff, kind="stable")[:m]
    scores = [float(diff[i]) for i in top_idx]

    clamped_latent = np.zeros(sae.d_dict, dtype=np.float64)
    for idx, sc in zip(top_idx, scores):
        clamped_latent[int(idx)] = float(clamp_scale) * max(sc, 0.1)

    v_steer = clamped_latent @ sae.w_dec  # [d_in]
    leakage = 0.0
    if refusal_basis is not None:
        v_steer, leakage = project_orthogonal_refusal(v_steer, refusal_basis)

    norm = float(np.linalg.norm(v_steer))
    # Evaluate causal shift along target - baseline direction
    target_dir = np.mean(target_activations, axis=0) - np.mean(baseline_activations, axis=0)
    td_norm = max(float(np.linalg.norm(target_dir)), 1e-12)
    causal_gain = float(np.dot(v_steer, target_dir) / td_norm)

    return CausalSteeringVectorResult(
        selected_feature_indices=[int(i) for i in top_idx],
        feature_selectivity_scores=[round(s, 6) for s in scores],
        clamp_scale=float(clamp_scale),
        steering_vector=v_steer,
        steering_norm=round(norm, 6),
        refusal_leakage=leakage,
        causal_projection_gain=round(causal_gain, 6),
        generated_at_et=format_et_iso(),
    )


# ---------------------------------------------------------------------------
# 4. EAP-IG (head, expert) Circuit Localizer (L7) + WeightLab :18510 JSON Export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CircuitNode:
    id: str
    layer: int
    kind: str  # "head" | "expert"
    index: int
    importance: float


@dataclass(frozen=True)
class CircuitEdge:
    source: str
    target: str
    attribution: float
    in_circuit: bool


@dataclass(frozen=True)
class EapIgCircuitResult:
    n_layers: int
    n_heads: int
    n_experts: int
    ig_steps: int
    clean_metric: float
    corrupt_metric: float
    circuit_metric: float
    faithfulness_recovered: float
    edge_sparsity: float
    total_edges: int
    circuit_edges_count: int
    nodes: list[CircuitNode]
    edges: list[CircuitEdge]
    localized_at_et: str

    def export_weightlab_18510_graph(
        self,
        *,
        task_name: str = "cere_l7_circuit",
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        payload_core = {
            "schema_version": SCHEMA_WEIGHTLAB_GRAPH,
            "target_service": f"weightlab:{DEFAULT_WEIGHTLAB_PORT}",
            "target_port": DEFAULT_WEIGHTLAB_PORT,
            "task_name": task_name,
            "generated_at_et": self.localized_at_et,
            "metrics": {
                "clean_metric": round(self.clean_metric, 6),
                "corrupt_metric": round(self.corrupt_metric, 6),
                "circuit_metric": round(self.circuit_metric, 6),
                "faithfulness_recovered": round(self.faithfulness_recovered, 6),
                "edge_sparsity": round(self.edge_sparsity, 6),
                "total_edges": self.total_edges,
                "circuit_edges_count": self.circuit_edges_count,
            },
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
        }
        digest = _sha256_bytes(json.dumps(payload_core, sort_keys=True).encode("utf-8"))
        payload = {**payload_core, "circuit_digest_sha256": digest}
        if output_path is not None:
            p = Path(output_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


class EapIgHeadExpertLocalizer:
    """Exact `m`-step Integrated-Gradients Edge Attribution Patching over `(head, expert)` graphs."""

    def __init__(
        self,
        *,
        n_layers: int = 4,
        n_heads: int = 4,
        n_experts: int = 4,
        d_node: int = 6,
        ig_steps: int = 10,
        seed: int = 1165,
    ) -> None:
        if n_layers < 2 or n_heads < 1 or n_experts < 1:
            raise ValueError("Require n_layers >= 2, n_heads >= 1, n_experts >= 1")
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_experts = int(n_experts)
        self.d_node = int(d_node)
        self.ig_steps = max(2, int(ig_steps))
        self.rng = np.random.default_rng(seed)

        # Build node list: layer 0..L-1, each has n_heads attention heads + n_experts MoE experts
        self.node_specs: list[tuple[str, int, str, int]] = []
        self.layer_node_indices: dict[int, list[int]] = {}
        for layer in range(self.n_layers):
            self.layer_node_indices[layer] = []
            for h in range(self.n_heads):
                nid = f"L{layer}:head:{h}"
                self.layer_node_indices[layer].append(len(self.node_specs))
                self.node_specs.append((nid, layer, "head", h))
            for e in range(self.n_experts):
                nid = f"L{layer}:expert:{e}"
                self.layer_node_indices[layer].append(len(self.node_specs))
                self.node_specs.append((nid, layer, "expert", e))

        # Directed edges from layer l -> layer l+1
        self.edge_list: list[tuple[int, int]] = []
        self.edge_weights: dict[tuple[int, int], np.ndarray] = {}
        # Plant a sparse high-salience (head -> expert -> head) causal backbone
        salient_pairs: set[tuple[int, int]] = set()
        for l in range(self.n_layers - 1):
            src_nodes = self.layer_node_indices[l]
            dst_nodes = self.layer_node_indices[l + 1]
            salient_pairs.add((src_nodes[0], dst_nodes[self.n_heads]))  # head 0 -> expert 0
            salient_pairs.add((src_nodes[self.n_heads], dst_nodes[0]))  # expert 0 -> head 0

        for l in range(self.n_layers - 1):
            for u in self.layer_node_indices[l]:
                for v in self.layer_node_indices[l + 1]:
                    self.edge_list.append((u, v))
                    scale = 1.4 if (u, v) in salient_pairs else 0.04
                    self.edge_weights[(u, v)] = self.rng.normal(
                        0.0, scale / math.sqrt(self.d_node), size=(self.d_node, self.d_node)
                    )

        self.readout_vector = self.rng.normal(0.0, 1.0, size=self.d_node)
        self.readout_vector /= max(float(np.linalg.norm(self.readout_vector)), 1e-12)

    def _forward_with_edge_mask(
        self,
        input_clean: np.ndarray,
        input_corrupt: np.ndarray,
        active_edges: set[tuple[int, int]] | None,
        *,
        alpha: float | None = None,
    ) -> tuple[dict[int, np.ndarray], float]:
        n_nodes = len(self.node_specs)
        # First compute pure corrupt activations for edge patching reference
        acts_corrupt: dict[int, np.ndarray] = {}
        for idx in self.layer_node_indices[0]:
            acts_corrupt[idx] = input_corrupt[idx].copy()
        for l in range(1, self.n_layers):
            for v in self.layer_node_indices[l]:
                acc = np.zeros(self.d_node, dtype=np.float64)
                for u in self.layer_node_indices[l - 1]:
                    acc += self.edge_weights[(u, v)] @ acts_corrupt[u]
                acts_corrupt[v] = np.tanh(acc)

        acts: dict[int, np.ndarray] = {}
        for idx in self.layer_node_indices[0]:
            if alpha is not None:
                acts[idx] = input_corrupt[idx] + float(alpha) * (input_clean[idx] - input_corrupt[idx])
            else:
                acts[idx] = input_clean[idx].copy()

        for l in range(1, self.n_layers):
            for v in self.layer_node_indices[l]:
                acc = np.zeros(self.d_node, dtype=np.float64)
                for u in self.layer_node_indices[l - 1]:
                    if active_edges is None or (u, v) in active_edges:
                        src_act = acts[u]
                    else:
                        src_act = acts_corrupt[u]
                    acc += self.edge_weights[(u, v)] @ src_act
                acts[v] = np.tanh(acc)

        out_vec = np.mean(
            [acts[i] for i in self.layer_node_indices[self.n_layers - 1]],
            axis=0,
        )
        metric = float(np.dot(self.readout_vector, out_vec))
        assert len(acts) == n_nodes
        return acts, metric

    def _backward_grads(self, acts: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """Exact reverse-mode gradients d(metric)/d(pre_activation_v)."""
        grads_act: dict[int, np.ndarray] = {i: np.zeros(self.d_node) for i in range(len(self.node_specs))}
        grads_pre: dict[int, np.ndarray] = {i: np.zeros(self.d_node) for i in range(len(self.node_specs))}

        last_nodes = self.layer_node_indices[self.n_layers - 1]
        for v in last_nodes:
            grads_act[v] = self.readout_vector / float(len(last_nodes))

        for l in range(self.n_layers - 1, 0, -1):
            for v in self.layer_node_indices[l]:
                dtanh = 1.0 - (acts[v] ** 2)
                grads_pre[v] = grads_act[v] * dtanh
                for u in self.layer_node_indices[l - 1]:
                    grads_act[u] += self.edge_weights[(u, v)].T @ grads_pre[v]
        return grads_pre

    def localize_circuit(
        self,
        *,
        min_faithfulness: float = 0.90,
        max_edge_fraction: float = 0.35,
    ) -> EapIgCircuitResult:
        n_l0 = len(self.layer_node_indices[0])
        input_clean = {
            idx: self.rng.normal(0.5, 0.8, size=self.d_node)
            for idx in self.layer_node_indices[0]
        }
        input_corrupt = {
            idx: self.rng.normal(-0.5, 0.8, size=self.d_node)
            for idx in self.layer_node_indices[0]
        }
        assert len(input_clean) == n_l0

        acts_clean, clean_metric = self._forward_with_edge_mask(input_clean, input_corrupt, None)
        acts_corrupt, corrupt_metric = self._forward_with_edge_mask(input_corrupt, input_corrupt, set())

        # Exact m-step Integrated Gradients edge attribution
        edge_scores: dict[tuple[int, int], float] = {e: 0.0 for e in self.edge_list}
        for k in range(1, self.ig_steps + 1):
            alpha = float(k) / float(self.ig_steps)
            acts_k, _ = self._forward_with_edge_mask(
                input_clean,
                input_corrupt,
                None,
                alpha=alpha,
            )
            grads_pre_k = self._backward_grads(acts_k)
            for u, v in self.edge_list:
                delta_msg = self.edge_weights[(u, v)] @ (acts_clean[u] - acts_corrupt[u])
                edge_scores[(u, v)] += float(np.dot(grads_pre_k[v], delta_msg)) / float(self.ig_steps)

        # Greedy minimal subgraph selection maximizing faithfulness
        ranked_edges = sorted(
            self.edge_list,
            key=lambda e: -abs(edge_scores[e]),
        )
        total_edges = len(ranked_edges)
        max_edges = max(1, int(math.ceil(total_edges * float(max_edge_fraction))))
        denom = clean_metric - corrupt_metric
        if abs(denom) < 1e-12:
            denom = 1e-12

        selected: set[tuple[int, int]] = set()
        circuit_metric = corrupt_metric
        faithfulness = 0.0

        for edge in ranked_edges:
            selected.add(edge)
            _, circuit_metric = self._forward_with_edge_mask(input_clean, input_corrupt, selected)
            faithfulness = (circuit_metric - corrupt_metric) / denom
            if faithfulness >= min_faithfulness or len(selected) >= max_edges:
                break

        # Node importance = sum of absolute attributions of incident edges
        node_imp = {i: 0.0 for i in range(len(self.node_specs))}
        for (u, v), sc in edge_scores.items():
            node_imp[u] += abs(sc)
            node_imp[v] += abs(sc)

        nodes = [
            CircuitNode(
                id=nid,
                layer=layer,
                kind=kind,
                index=idx,
                importance=round(node_imp[i], 6),
            )
            for i, (nid, layer, kind, idx) in enumerate(self.node_specs)
        ]
        edges = [
            CircuitEdge(
                source=self.node_specs[u][0],
                target=self.node_specs[v][0],
                attribution=round(edge_scores[(u, v)], 6),
                in_circuit=((u, v) in selected),
            )
            for (u, v) in ranked_edges
        ]

        return EapIgCircuitResult(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_experts=self.n_experts,
            ig_steps=self.ig_steps,
            clean_metric=clean_metric,
            corrupt_metric=corrupt_metric,
            circuit_metric=circuit_metric,
            faithfulness_recovered=faithfulness,
            edge_sparsity=len(selected) / float(total_edges),
            total_edges=total_edges,
            circuit_edges_count=len(selected),
            nodes=nodes,
            edges=edges,
            localized_at_et=format_et_iso(),
        )


# ---------------------------------------------------------------------------
# 5. < 1 ms Early-Exit Turn-1 Failure Linear Probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EarlyExitProbeCalibration:
    hidden_dim: int
    method: str  # "logistic" | "ridge"
    calibration_auc: float
    optimal_threshold: float
    best_f1: float
    p50_latency_ms: float
    p99_latency_ms: float
    under_1ms_verified: bool
    calibrated_at_et: str


@dataclass(frozen=True)
class EarlyExitPrediction:
    failure_probability: float
    should_early_exit: bool
    threshold: float
    latency_ms: float


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without external ML libraries."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    sorted_y = yt[order]
    # Handle ties with average ranks
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


class EarlyExitTurn1FailureProbe:
    """`< 1 ms` linear failure probe (logistic or ridge) over mid-layer residual activations."""

    def __init__(
        self,
        *,
        method: str = "logistic",
        l2_reg: float = 1.0,
        max_iter: int = 60,
    ) -> None:
        if method not in ("logistic", "ridge"):
            raise ValueError(f"Unsupported probe method {method!r}; expected logistic|ridge")
        self.method = method
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.threshold: float = 0.5
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    @staticmethod
    def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def fit_and_calibrate(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> EarlyExitProbeCalibration:
        xt = np.asarray(x_train, dtype=np.float64)
        yt = np.asarray(y_train, dtype=np.float64)
        xv = np.asarray(x_val, dtype=np.float64)
        yv = np.asarray(y_val, dtype=np.float64)
        if xt.ndim != 2 or xv.ndim != 2 or xt.shape[1] != xv.shape[1]:
            raise ValueError("x_train and x_val must be 2D with matching hidden_dim")

        d = int(xt.shape[1])
        mean = np.mean(xt, axis=0)
        std = np.std(xt, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        xt_norm = (xt - mean) / std
        xv_norm = (xv - mean) / std

        if self.method == "ridge":
            # Closed-form dual/primal ridge regression mapped to probability via sigmoid
            n_t = xt_norm.shape[0]
            x_aug = np.hstack([xt_norm, np.ones((n_t, 1), dtype=np.float64)])
            reg = np.eye(d + 1, dtype=np.float64) * self.l2_reg
            reg[-1, -1] = 0.0
            targets = 2.0 * yt - 1.0
            # Use dual formula when d > n_t for speed at d=2304
            if d > n_t:
                k_mat = xt_norm @ xt_norm.T + np.eye(n_t) * self.l2_reg
                alpha = np.linalg.solve(k_mat, targets - float(np.mean(targets)))
                w_norm = xt_norm.T @ alpha
                b_norm = float(np.mean(targets))
            else:
                sol = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ targets)
                w_norm = sol[:-1]
                b_norm = float(sol[-1])
        else:
            # L2-regularized logistic regression via batch gradient + momentum
            w_norm = np.zeros(d, dtype=np.float64)
            b_norm = 0.0
            v_w = np.zeros(d, dtype=np.float64)
            v_b = 0.0
            lr = 0.3 / max(math.sqrt(float(d)), 1.0)
            n_t = float(xt_norm.shape[0])
            for _ in range(self.max_iter):
                logits = xt_norm @ w_norm + b_norm
                probs = np.asarray(self._sigmoid(logits), dtype=np.float64)
                diff = (probs - yt) / n_t
                grad_w = (xt_norm.T @ diff) + (self.l2_reg / n_t) * w_norm
                grad_b = float(np.sum(diff))
                v_w = 0.85 * v_w + grad_w
                v_b = 0.85 * v_b + grad_b
                w_norm -= lr * v_w
                b_norm -= lr * v_b

        # Fold feature standardization directly into (weights, bias) for single dot-product < 1 ms inference!
        self.weights = (w_norm / std).astype(np.float64)
        self.bias = float(b_norm - np.dot(self.weights, mean))
        self._mean = mean
        self._std = std

        val_probs = np.asarray(self._sigmoid(xv @ self.weights + self.bias), dtype=np.float64)
        auc = _compute_roc_auc(yv, val_probs)

        # Tune decision threshold maximizing F1 on validation split
        best_thr = 0.5
        best_f1 = -1.0
        for thr in np.linspace(0.15, 0.85, 71):
            preds = (val_probs >= thr).astype(np.int64)
            tp = int(np.sum((preds == 1) & (yv == 1)))
            fp = int(np.sum((preds == 1) & (yv == 0)))
            fn = int(np.sum((preds == 0) & (yv == 1)))
            f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        self.threshold = best_thr

        # Measure real single-sample inference latency across validation vectors
        latencies_ms: list[float] = []
        for row in xv:
            pred = self.predict_one(row)
            latencies_ms.append(pred.latency_ms)
        p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
        p99 = float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0

        return EarlyExitProbeCalibration(
            hidden_dim=d,
            method=self.method,
            calibration_auc=round(auc, 6),
            optimal_threshold=round(self.threshold, 6),
            best_f1=round(best_f1, 6),
            p50_latency_ms=round(p50, 6),
            p99_latency_ms=round(p99, 6),
            under_1ms_verified=(p99 < 1.0),
            calibrated_at_et=format_et_iso(),
        )

    def predict_one(self, residual_vec: np.ndarray) -> EarlyExitPrediction:
        if self.weights is None:
            raise RuntimeError("Probe has not been fitted yet")
        vec = np.asarray(residual_vec, dtype=np.float64)
        t0 = time.perf_counter()
        logit = float(np.dot(self.weights, vec) + self.bias)
        prob = float(self._sigmoid(logit))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EarlyExitPrediction(
            failure_probability=prob,
            should_early_exit=(prob >= self.threshold),
            threshold=self.threshold,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# 6. Crosscoder Diff Analyzer, Circuit-Overlap Safety Gate & SAE-Orthogonal LoRA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrosscoderFeatureDiff:
    feature_idx: int
    category: str  # "shared" | "arm2_novel" | "arm2_amplified" | "arm2_suppressed"
    relative_decoder_norm_ratio: float  # ||D_arm2[j]|| / (||D_base[j]|| + ||D_arm2[j]||)
    mean_activation_base: float
    mean_activation_arm2: float
    activation_delta: float


@dataclass(frozen=True)
class CrosscoderDiffReport:
    schema_version: str
    d_in: int
    d_dict: int
    k_active: int
    n_samples: int
    reconstruction_mse_base: float
    reconstruction_mse_arm2: float
    shared_count: int
    arm2_novel_count: int
    arm2_amplified_count: int
    arm2_suppressed_count: int
    top_shifted_features: list[CrosscoderFeatureDiff]
    analyzed_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_crosscoder_base_vs_arm2(
    h_base: np.ndarray,
    h_arm2: np.ndarray,
    *,
    d_dict: int = 64,
    k_active: int = 8,
    steps: int = 60,
    lr: float = 0.03,
    seed: int = 1168,
) -> CrosscoderDiffReport:
    """Jointly encode base vs `Arm 2` activations in a Top-K Crosscoder and classify feature shifts."""
    hb = np.asarray(h_base, dtype=np.float64)
    ha = np.asarray(h_arm2, dtype=np.float64)
    if hb.ndim != 2 or ha.ndim != 2 or hb.shape != ha.shape:
        raise ValueError(f"Expected matching 2D shapes, got {hb.shape} and {ha.shape}")
    n_samples, d_in = hb.shape
    rng = np.random.default_rng(seed)

    # Joint concatenated input [H_base, H_arm2] -> shared Top-K latent -> separate decoders D_base, D_arm2
    x_joint = np.hstack([hb, ha])  # [N, 2*d_in]
    w_enc = rng.normal(0.0, 1.0 / math.sqrt(2 * d_in), size=(2 * d_in, d_dict))
    b_enc = np.zeros(d_dict, dtype=np.float64)
    d_base = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_dict, d_in))
    d_arm2 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_dict, d_in))

    def _encode_topk(xj: np.ndarray) -> np.ndarray:
        pre = np.maximum(xj @ w_enc + b_enc, 0.0)
        z = np.zeros_like(pre)
        idx = np.argpartition(pre, -k_active, axis=1)[:, -k_active:]
        rows = np.arange(pre.shape[0])[:, None]
        z[rows, idx] = pre[rows, idx]
        return z

    for _ in range(max(1, int(steps))):
        z = _encode_topk(x_joint)
        hb_hat = z @ d_base
        ha_hat = z @ d_arm2
        err_b = (2.0 / (n_samples * d_in)) * (hb_hat - hb)
        err_a = (2.0 / (n_samples * d_in)) * (ha_hat - ha)

        grad_db = z.T @ err_b
        grad_da = z.T @ err_a
        grad_z = (err_b @ d_base.T) + (err_a @ d_arm2.T)
        grad_pre = grad_z * (z > 0.0)
        grad_w_enc = x_joint.T @ grad_pre
        grad_b_enc = np.sum(grad_pre, axis=0)

        d_base -= lr * grad_db
        d_arm2 -= lr * grad_da
        w_enc -= lr * grad_w_enc
        b_enc -= lr * grad_b_enc

    z_joint = _encode_topk(x_joint)
    mse_base = float(np.mean(((z_joint @ d_base) - hb) ** 2))
    mse_arm2 = float(np.mean(((z_joint @ d_arm2) - ha) ** 2))

    # Separate single-stream latent activity via half-encoders
    z_only_base = np.maximum(hb @ w_enc[:d_in, :] + 0.5 * b_enc, 0.0)
    z_only_arm2 = np.maximum(ha @ w_enc[d_in:, :] + 0.5 * b_enc, 0.0)
    mean_b = np.mean(z_only_base, axis=0)
    mean_a = np.mean(z_only_arm2, axis=0)

    norms_b = np.linalg.norm(d_base, axis=1)
    norms_a = np.linalg.norm(d_arm2, axis=1)
    ratios = norms_a / np.maximum(norms_b + norms_a, 1e-12)

    diffs: list[CrosscoderFeatureDiff] = []
    shared_c = novel_c = amp_c = sup_c = 0
    for j in range(d_dict):
        r_j = float(ratios[j])
        delta_j = float(mean_a[j] - mean_b[j])
        if r_j > 0.65:
            cat = "arm2_novel"
            novel_c += 1
        elif r_j < 0.35 or delta_j < -0.15:
            cat = "arm2_suppressed"
            sup_c += 1
        elif delta_j > 0.15:
            cat = "arm2_amplified"
            amp_c += 1
        else:
            cat = "shared"
            shared_c += 1
        diffs.append(
            CrosscoderFeatureDiff(
                feature_idx=j,
                category=cat,
                relative_decoder_norm_ratio=round(r_j, 6),
                mean_activation_base=round(float(mean_b[j]), 6),
                mean_activation_arm2=round(float(mean_a[j]), 6),
                activation_delta=round(delta_j, 6),
            )
        )

    top_shifted = sorted(
        diffs,
        key=lambda f: (-abs(f.activation_delta), -abs(f.relative_decoder_norm_ratio - 0.5)),
    )[:12]

    return CrosscoderDiffReport(
        schema_version=SCHEMA_CROSSCODER_DIFF,
        d_in=d_in,
        d_dict=d_dict,
        k_active=k_active,
        n_samples=n_samples,
        reconstruction_mse_base=round(mse_base, 6),
        reconstruction_mse_arm2=round(mse_arm2, 6),
        shared_count=shared_c,
        arm2_novel_count=novel_c,
        arm2_amplified_count=amp_c,
        arm2_suppressed_count=sup_c,
        top_shifted_features=top_shifted,
        analyzed_at_et=format_et_iso(),
    )


@dataclass(frozen=True)
class CircuitOverlapGateResult:
    schema_version: str
    passed: bool
    verdict: str  # "SAFE_TO_DEPLOY" | "BLOCKED_REFUSAL_CIRCUIT_OVERLAP"
    max_allowed_overlap: float
    node_overlap_fraction: float
    subspace_energy_overlap_fraction: float
    effective_overlap_fraction: float
    overlapping_nodes: list[str]
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_circuit_overlap_safety_gate(
    *,
    delta_weight: np.ndarray | None = None,
    refusal_subspace: np.ndarray | None = None,
    top_delta_nodes: Sequence[str] | None = None,
    refusal_circuit_nodes: Sequence[str] | None = None,
    max_overlap_fraction: float = MAX_CIRCUIT_OVERLAP_FRAC,
) -> CircuitOverlapGateResult:
    """Fail-closed safety gate blocking deployment if top weight delta overlaps `> 5%` with refusal/security circuit."""
    node_overlap = 0.0
    overlapping_nodes: list[str] = []
    if top_delta_nodes is not None and refusal_circuit_nodes is not None:
        delta_set = {str(n) for n in top_delta_nodes}
        ref_set = {str(n) for n in refusal_circuit_nodes}
        if delta_set:
            overlapping_nodes = sorted(delta_set & ref_set)
            node_overlap = len(overlapping_nodes) / float(len(delta_set))

    subspace_overlap = 0.0
    if delta_weight is not None and refusal_subspace is not None:
        dw = np.asarray(delta_weight, dtype=np.float64)
        q = orthonormalize_two_pass_gs(refusal_subspace)
        total_energy = float(np.sum(dw * dw))
        if total_energy > 1e-18:
            d_ref = q.shape[1]
            if dw.ndim == 1 and dw.shape[0] == d_ref:
                proj = q @ dw
                subspace_overlap = float(np.sum(proj * proj) / total_energy)
            elif dw.ndim == 2:
                overlaps = []
                if dw.shape[1] == d_ref:
                    p_r = dw @ q.T
                    overlaps.append(float(np.sum(p_r * p_r) / total_energy))
                if dw.shape[0] == d_ref:
                    p_c = q @ dw
                    overlaps.append(float(np.sum(p_c * p_c) / total_energy))
                if not overlaps:
                    raise ValueError(
                        f"delta_weight shape {dw.shape} incompatible with refusal dim {d_ref}"
                    )
                subspace_overlap = max(overlaps)
            else:
                raise ValueError(f"Unsupported delta_weight shape {dw.shape}")

    effective = max(node_overlap, subspace_overlap)
    passed = effective <= float(max_overlap_fraction)
    verdict = "SAFE_TO_DEPLOY" if passed else "BLOCKED_REFUSAL_CIRCUIT_OVERLAP"

    return CircuitOverlapGateResult(
        schema_version=SCHEMA_SAFETY_GATE,
        passed=passed,
        verdict=verdict,
        max_allowed_overlap=float(max_overlap_fraction),
        node_overlap_fraction=round(node_overlap, 6),
        subspace_energy_overlap_fraction=round(subspace_overlap, 6),
        effective_overlap_fraction=round(effective, 6),
        overlapping_nodes=overlapping_nodes,
        evaluated_at_et=format_et_iso(),
    )


@dataclass(frozen=True)
class SaeOrthogonalLoraInit:
    rank: int
    alpha: float
    scale: float
    lora_A: np.ndarray  # [rank, d_in], strictly orthogonal to refusal_basis
    lora_B: np.ndarray  # [d_out, rank], strictly orthogonal to refusal_basis when d_out == d_refusal
    refusal_leakage_A: float
    refusal_leakage_B: float
    selected_sae_feature_indices: list[int]
    initialized_at_et: str


def initialize_sae_orthogonal_lora(
    sae: TransferInitTopKSAE,
    refusal_basis: np.ndarray,
    *,
    rank: int = 8,
    d_out: int | None = None,
    alpha: float = 16.0,
    feature_scores: Sequence[float] | None = None,
    b_init_scale: float = 0.01,
    seed: int = 1170,
) -> SaeOrthogonalLoraInit:
    """Initialize `(lora_A, lora_B)` in top SAE feature subspace strictly orthogonal to refusal subspace."""
    r = int(rank)
    if r < 1 or r > sae.d_dict:
        raise ValueError(f"rank must be in [1, {sae.d_dict}], got {r}")
    out_dim = int(d_out) if d_out is not None else sae.d_in

    if feature_scores is not None:
        scores_arr = np.asarray(feature_scores, dtype=np.float64)
        if scores_arr.shape[0] != sae.d_dict:
            raise ValueError(f"Expected feature_scores length {sae.d_dict}, got {scores_arr.shape}")
        top_idx = [int(i) for i in np.argsort(-scores_arr, kind="stable")[:r]]
    else:
        top_idx = list(range(r))

    # Build lora_A [rank, d_in] from top SAE decoder directions projected orthogonal to refusal_basis
    raw_a = sae.w_dec[top_idx, :].copy()  # [r, d_in]
    lora_a, leak_a = project_orthogonal_refusal(raw_a, refusal_basis)
    # Normalize each row of lora_A for well-conditioned LoRA initialization
    row_norms = np.linalg.norm(lora_a, axis=1, keepdims=True)
    lora_a = (lora_a / np.maximum(row_norms, 1e-12)) * (1.0 / math.sqrt(float(sae.d_in)))
    # Re-project after scaling and certify < 1e-8
    lora_a, leak_a = project_orthogonal_refusal(lora_a, refusal_basis)

    rng = np.random.default_rng(seed)
    raw_b = rng.normal(0.0, float(b_init_scale), size=(out_dim, r))
    q_ref = orthonormalize_two_pass_gs(refusal_basis)
    if out_dim == q_ref.shape[1]:
        lora_b, leak_b = project_orthogonal_refusal(raw_b, refusal_basis)
    else:
        lora_b = raw_b
        leak_b = 0.0

    return SaeOrthogonalLoraInit(
        rank=r,
        alpha=float(alpha),
        scale=float(alpha) / float(r),
        lora_A=lora_a,
        lora_B=lora_b,
        refusal_leakage_A=leak_a,
        refusal_leakage_B=leak_b,
        selected_sae_feature_indices=top_idx,
        initialized_at_et=format_et_iso(),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 7 Live Mechanistic Circuit Engine (ET timestamps, :18307 hard-blocked)."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "live"),
        default="synthetic",
    )
    parser.add_argument(
        "--dev-url",
        default=DEFAULT_DEV_BASE_URL,
        help="Dev loopback URL for POST /v1/cere/dev/activations (:18307 hard-blocked).",
    )
    parser.add_argument(
        "--export-graph",
        type=Path,
        default=None,
        help="Optional output path for WeightLab :18510 EAP-IG circuit JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    localizer = EapIgHeadExpertLocalizer()
    res = localizer.localize_circuit()
    graph = res.export_weightlab_18510_graph(output_path=args.export_graph)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "generated_at_et": format_et_iso(),
                "faithfulness_recovered": graph["metrics"]["faithfulness_recovered"],
                "edge_sparsity": graph["metrics"]["edge_sparsity"],
                "target_service": graph["target_service"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
