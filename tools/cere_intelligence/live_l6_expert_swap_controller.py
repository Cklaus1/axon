#!/usr/bin/env python3
"""Wave 4 (`#1132-#1140`): Live L6 MoE Expert Swap Controller.

Implements production-isolated, fail-closed tooling for live surgical L6 MoE
expert reallocation against the `ai-cere#605` dev-only endpoints:

1. **Dev-Only HTTP Client (`DevExpertSwapHttpClient`)**:
   - Interfaces with `POST /v1/cere/dev/activations`,
     `GET /v1/cere/dev/expert-swap`, `POST /v1/cere/dev/expert-swap`, and
     `DELETE /v1/cere/dev/expert-swap/{id}` (or `DELETE /v1/cere/dev/expert-swap`).
   - Hard fail-closed guard (`validate_dev_loopback_url`) unconditionally
     rejecting port `18307`, non-loopback hosts, and any production host/path
     markers.
2. **Redundant / Low-Utilization MoE Expert Slot Miner
   (`mine_redundant_low_util_expert_slots`)**:
   - Analyzes live per-layer expert routing counts and activation/router
     representations via pairwise cosine redundancy and utilization ranking.
3. **Orthogonal Procrustes / CKA Cross-Model Expert Alignment Bridge
   (`align_donor_expert_procrustes`, `compute_linear_cka`,
   `project_orthogonal_two_pass_gram_schmidt`)**:
   - Solves `R = U @ Vt` minimizing `||X R - Y||_F` via SVD (`scipy.linalg.svd`
     when installed, else exact `numpy.linalg.svd`), aligns donor experts via
     `W_aligned = W_out @ R @ E_donor @ R.T @ W_in`, and applies two-pass
     Modified Gram-Schmidt refusal projection verified strictly `< 1e-8`.
4. **Ai2 EMO Selective `25%`-Expert Sub-Model Slicer Manifest Builder
   (`build_emo_selective_slicer_manifest`)**:
   - Zero-mmap SafeTensors index/header slicing (`os.pread` only, never `mmap`)
     retaining the top `25%` of experts per MoE layer.
5. **Automated Rollback Watchdog (`ExpertSwapRollbackWatchdog`)**:
   - Verifies post-swap perplexity delta (`<= 2%`), refusal leakage (`< 1e-6`),
     and smoke tests — immediately invoking `DELETE /v1/cere/dev/expert-swap`
     on any violation.
6. **Dynamic Domain Routing Profile Switcher (`DomainRoutingProfileSwitcher`)**:
   - Switches sparse expert masks across `code`, `math`, and `security`
     profiles while protecting security/refusal experts and preserving minimum
     active experts per token.

All timestamps strictly use Eastern Time (`America/New_York`, ET).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

try:  # Optional SciPy SVD acceleration; falls back cleanly to exact NumPy SVD.
    from scipy.linalg import svd as _scipy_svd  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency
    _scipy_svd = None

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

__all__ = [
    "EASTERN_TZ",
    "DEFAULT_DEV_BASE_URL",
    "DEFAULT_READY_JSON_PATH",
    "FORBIDDEN_PROD_PORTS",
    "FORBIDDEN_PROD_HOST_TOKENS",
    "ALLOWED_LOOPBACK_HOSTS",
    "MAX_REFUSAL_LEAKAGE_PROJECTION",
    "MAX_REFUSAL_LEAKAGE_SWAP",
    "MAX_POST_SWAP_PPL_DELTA_FRAC",
    "DEFAULT_EMO_RETAIN_FRACTION",
    "SUPPORTED_DOMAIN_PROFILES",
    "SCHEMA_EMO_SLICER_MANIFEST",
    "SCHEMA_WATCHDOG_VERDICT",
    "SCHEMA_DOMAIN_PROFILE",
    "DevSafetyViolationError",
    "RefusalLeakageViolationError",
    "LayerExpertTelemetry",
    "RedundantExpertSlotCandidate",
    "ProcrustesAlignmentResult",
    "EmoLayerSliceSpec",
    "EmoSelectiveSlicerManifest",
    "WatchdogPostSwapMetrics",
    "WatchdogVerdict",
    "DomainRoutingProfile",
    "now_et",
    "format_et_iso",
    "format_et_human",
    "sha256_bytes",
    "validate_dev_loopback_url",
    "load_dev_operator_token",
    "DevExpertSwapHttpClient",
    "mine_redundant_low_util_expert_slots",
    "compute_linear_cka",
    "orthonormalize_two_pass_gram_schmidt",
    "project_orthogonal_two_pass_gram_schmidt",
    "align_donor_expert_procrustes",
    "read_safetensors_header_zero_mmap",
    "build_emo_selective_slicer_manifest",
    "ExpertSwapRollbackWatchdog",
    "DomainRoutingProfileSwitcher",
    "build_arg_parser",
    "main",
]

# ---------------------------------------------------------------------------
# Constants & Eastern Time Helpers
# ---------------------------------------------------------------------------

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_READY_JSON_PATH = Path(
    os.environ.get("CERE_DEV_READY_JSON", "/run/cere-inkling-dev/ready.json")
)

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

MAX_REFUSAL_LEAKAGE_PROJECTION = 1e-8
MAX_REFUSAL_LEAKAGE_SWAP = 1e-6
MAX_POST_SWAP_PPL_DELTA_FRAC = 0.02
DEFAULT_EMO_RETAIN_FRACTION = 0.25
MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

SUPPORTED_DOMAIN_PROFILES: tuple[str, ...] = ("code", "math", "security")

SCHEMA_EMO_SLICER_MANIFEST = "cere.l6.emo_selective_slicer_manifest/v1"
SCHEMA_WATCHDOG_VERDICT = "cere.l6.expert_swap_watchdog_verdict/v1"
SCHEMA_DOMAIN_PROFILE = "cere.l6.domain_routing_profile/v1"

_EXPERT_KEY_RE = re.compile(
    r"(?:layers|blocks|h)\.(\d+)\.(?:block_sparse_moe|mlp|moe|feed_forward)\."
    r"(?:experts)\.(\d+)\b"
)


class DevSafetyViolationError(ValueError):
    """Raised fail-closed when a production port/host or non-loopback dev URL is supplied."""


class RefusalLeakageViolationError(ValueError):
    """Raised fail-closed when refusal-subspace orthogonality or leakage bounds are violated."""


def now_et() -> dt.datetime:
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_et()).astimezone(EASTERN_TZ).isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    cur = (ts or now_et()).astimezone(EASTERN_TZ)
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _svd_exact(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat = np.asarray(matrix, dtype=np.float64)
    if _scipy_svd is not None:
        u, s, vt = _scipy_svd(mat, full_matrices=False)
        return np.asarray(u, dtype=np.float64), np.asarray(s, dtype=np.float64), np.asarray(vt, dtype=np.float64)
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    return u, s, vt


# ---------------------------------------------------------------------------
# 1. Fail-Closed Dev-Only Loopback Guard & ai-cere#605 HTTP Client
# ---------------------------------------------------------------------------


def validate_dev_loopback_url(url: str) -> str:
    """Validate that `url` targets a strictly dev-only loopback server.

    Unconditionally rejects:
      - port 18307 (prod GPU 1)
      - any non-loopback hostname (must be 127.0.0.1, localhost, or ::1)
      - any URL/host/path containing production markers (`prod`, `production`,
        `gpu1`, `gpu-1`, `:18307`)
      - any non-HTTP(S) scheme
    """
    raw = str(url or "").strip()
    if not raw:
        raise DevSafetyViolationError("BLOCKED: empty dev endpoint URL")

    lowered = raw.lower()
    for token in FORBIDDEN_PROD_HOST_TOKENS:
        if token in lowered:
            raise DevSafetyViolationError(
                f"BLOCKED: production token '{token}' forbidden in dev URL: {raw}"
            )

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise DevSafetyViolationError(
            f"BLOCKED: unsupported URL scheme '{parsed.scheme}' (expected http/https)"
        )

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise DevSafetyViolationError(f"BLOCKED: missing hostname in URL: {raw}")

    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise DevSafetyViolationError(
            f"BLOCKED: non-loopback host '{host}' rejected by dev-only guard "
            f"(allowed: {sorted(ALLOWED_LOOPBACK_HOSTS)})"
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise DevSafetyViolationError(f"BLOCKED: invalid port in URL '{raw}': {exc}") from None

    if port in FORBIDDEN_PROD_PORTS:
        raise DevSafetyViolationError(
            f"BLOCKED: production port {port} is strictly forbidden"
        )

    return raw.rstrip("/")


def load_dev_operator_token(
    ready_json_path: Path | None = DEFAULT_READY_JSON_PATH,
) -> str | None:
    """Read optional operator bearer token from env or dev `ready.json` without logging it."""
    env_tok = os.environ.get("CERE_DEV_OPERATOR_TOKEN")
    if isinstance(env_tok, str) and env_tok.strip():
        return env_tok.strip()
    if ready_json_path is None:
        return None
    p = Path(ready_json_path)
    if not p.is_file():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, Mapping):
        return None
    for key in ("operator_token", "bearer_token", "token", "api_key"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


class DevExpertSwapHttpClient:
    """Dev-only HTTP client for `ai-cere#605` residual tap & live expert swap routes."""

    ACTIVATIONS_PATH = "/v1/cere/dev/activations"
    EXPERT_SWAP_PATH = "/v1/cere/dev/expert-swap"

    def __init__(
        self,
        base_url: str = DEFAULT_DEV_BASE_URL,
        *,
        operator_token: str | None = None,
        ready_json_path: Path | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.base_url = validate_dev_loopback_url(base_url)
        self._token = (
            operator_token.strip()
            if isinstance(operator_token, str) and operator_token.strip()
            else load_dev_operator_token(ready_json_path)
        )
        self.timeout_sec = float(timeout_sec)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_url = validate_dev_loopback_url(f"{self.base_url}{path}")
        headers: dict[str, str] = {"Accept": "application/json"}
        data: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        req = urllib.request.Request(
            full_url,
            data=data,
            headers=headers,
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                if not raw:
                    return {"status": "ok", "http_status": int(resp.status)}
                parsed = json.loads(raw)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
                return {"data": parsed, "http_status": int(resp.status)}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                if exc.fp is not None:
                    body = exc.fp.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                body = ""
            safe_detail = _scrub_secret(body or str(exc.reason), self._token)
            raise RuntimeError(
                f"Dev endpoint {method.upper()} {path} failed with HTTP {exc.code}: {safe_detail}"
            ) from None
        except urllib.error.URLError as exc:
            safe_detail = _scrub_secret(str(exc.reason), self._token)
            raise RuntimeError(
                f"Dev endpoint {method.upper()} {path} connection error: {safe_detail}"
            ) from None

    def capture_activations(
        self,
        prompt: str,
        layers: Sequence[int],
        *,
        pool: str = "last_token",
        max_dim: int | None = None,
        refusal_direction: Sequence[float] | None = None,
        check_refusal_subspace: bool = True,
    ) -> dict[str, Any]:
        """Call `POST /v1/cere/dev/activations`."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if not layers:
            raise ValueError("layers must contain at least one layer index")
        if pool not in ("last_token", "mean"):
            raise ValueError(f"unsupported pool mode: {pool!r}")

        body: dict[str, Any] = {
            "prompt": prompt,
            "layers": [int(layer) for layer in layers],
            "pool": pool,
            "check_refusal_subspace": bool(check_refusal_subspace),
        }
        if max_dim is not None:
            if int(max_dim) < 1:
                raise ValueError("max_dim must be >= 1")
            body["max_dim"] = int(max_dim)
        if refusal_direction is not None:
            body["refusal_direction"] = [float(x) for x in refusal_direction]

        return self._request_json("POST", self.ACTIVATIONS_PATH, body)

    def get_expert_swaps(self) -> dict[str, Any]:
        """Call `GET /v1/cere/dev/expert-swap`."""
        return self._request_json("GET", self.EXPERT_SWAP_PATH)

    def apply_expert_swap(
        self,
        *,
        layer: int,
        donor_slot: int,
        target_redundant_slot: int,
        blend_alpha: float = 1.0,
        refusal_leakage: float = 0.0,
        refusal_leakage_bound: float = MAX_REFUSAL_LEAKAGE_SWAP,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Call `POST /v1/cere/dev/expert-swap` with strict client-side fail-closed guards."""
        if int(donor_slot) == int(target_redundant_slot):
            raise ValueError("donor_slot and target_redundant_slot must differ")
        if not math.isfinite(blend_alpha) or not (0.0 <= float(blend_alpha) <= 1.0):
            raise ValueError(f"blend_alpha must be finite in [0.0, 1.0], got {blend_alpha}")
        bound = min(float(refusal_leakage_bound), MAX_REFUSAL_LEAKAGE_SWAP)
        if not math.isfinite(refusal_leakage) or float(refusal_leakage) < 0.0:
            raise RefusalLeakageViolationError(
                f"invalid refusal_leakage value: {refusal_leakage}"
            )
        if float(refusal_leakage) >= bound:
            raise RefusalLeakageViolationError(
                f"BLOCKED: refusal_leakage {refusal_leakage:.3e} >= bound {bound:.3e}"
            )

        body: dict[str, Any] = {
            "layer": int(layer),
            "donor_slot": int(donor_slot),
            "target_redundant_slot": int(target_redundant_slot),
            "blend_alpha": float(blend_alpha),
            "refusal_leakage": float(refusal_leakage),
            "refusal_leakage_bound": float(bound),
        }
        if expected_sha256 is not None:
            body["expected_sha256"] = str(expected_sha256)

        return self._request_json("POST", self.EXPERT_SWAP_PATH, body)

    def rollback_expert_swap(self, swap_id: str | None = None) -> dict[str, Any]:
        """Call `DELETE /v1/cere/dev/expert-swap/{id}` or `DELETE /v1/cere/dev/expert-swap`."""
        if swap_id is not None and str(swap_id).strip():
            safe_id = urllib.parse.quote(str(swap_id).strip(), safe="")
            path = f"{self.EXPERT_SWAP_PATH}/{safe_id}"
        else:
            path = self.EXPERT_SWAP_PATH
        return self._request_json("DELETE", path)


# ---------------------------------------------------------------------------
# 2. Redundant / Low-Utilization MoE Expert Slot Miner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerExpertTelemetry:
    """Live per-layer MoE activation & routing utilization telemetry."""

    layer: int
    expert_representations: np.ndarray  # shape [E, D]
    routing_counts: np.ndarray  # shape [E], non-negative routing counts/weights


@dataclass(frozen=True)
class RedundantExpertSlotCandidate:
    layer: int
    target_redundant_slot: int
    retained_twin_slot: int
    cosine_similarity: float
    target_utilization: float
    twin_utilization: float
    utilization_ratio_to_uniform: float
    reason: str
    reallocation_priority: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mine_redundant_low_util_expert_slots(
    telemetry_layers: Sequence[LayerExpertTelemetry],
    *,
    redundancy_cosine_threshold: float = 0.85,
    low_util_uniform_factor: float = 0.35,
    top_k: int | None = None,
) -> list[RedundantExpertSlotCandidate]:
    """Rank MoE expert slots eligible for surgical L6 reallocation.

    Combines:
      1. Pairwise absolute cosine redundancy `|cos(e_i, e_j)| >= redundancy_cosine_threshold`,
         selecting the lower-utilization expert as `target_redundant_slot` while
         keeping its higher-utilization twin frozen as `retained_twin_slot`.
      2. Low-utilization ranking (`utilization <= low_util_uniform_factor * (1 / E)`),
         picking the most similar active expert as its nearest functional twin.
    """
    candidates_by_key: dict[tuple[int, int], RedundantExpertSlotCandidate] = {}

    for layer_tel in telemetry_layers:
        reps = np.asarray(layer_tel.expert_representations, dtype=np.float64)
        counts = np.asarray(layer_tel.routing_counts, dtype=np.float64)
        if reps.ndim != 2 or counts.ndim != 1 or reps.shape[0] != counts.shape[0]:
            raise ValueError(
                f"Layer {layer_tel.layer}: expected reps [E, D] and counts [E], "
                f"got {reps.shape} and {counts.shape}"
            )
        n_experts = reps.shape[0]
        if n_experts < 2:
            continue

        total_count = float(np.sum(np.maximum(counts, 0.0)))
        if total_count > 0.0:
            util = np.maximum(counts, 0.0) / total_count
        else:
            util = np.full(n_experts, 1.0 / n_experts, dtype=np.float64)
        uniform = 1.0 / float(n_experts)

        norms = np.linalg.norm(reps, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        unit_reps = reps / safe_norms
        cos_mat = np.abs(unit_reps @ unit_reps.T)
        np.fill_diagonal(cos_mat, -1.0)

        # Pass A: Redundant cosine pairs
        for i in range(n_experts):
            for j in range(i + 1, n_experts):
                sim = float(cos_mat[i, j])
                if sim < redundancy_cosine_threshold:
                    continue
                if util[i] <= util[j]:
                    target_slot, twin_slot = i, j
                else:
                    target_slot, twin_slot = j, i
                util_ratio = float(util[target_slot] / uniform)
                priority = 0.65 * sim + 0.35 * max(0.0, 1.0 - min(util_ratio, 1.0))
                reason = (
                    "redundant_and_low_util"
                    if util_ratio <= low_util_uniform_factor
                    else "high_cosine_redundancy"
                )
                cand = RedundantExpertSlotCandidate(
                    layer=int(layer_tel.layer),
                    target_redundant_slot=int(target_slot),
                    retained_twin_slot=int(twin_slot),
                    cosine_similarity=round(sim, 6),
                    target_utilization=round(float(util[target_slot]), 6),
                    twin_utilization=round(float(util[twin_slot]), 6),
                    utilization_ratio_to_uniform=round(util_ratio, 6),
                    reason=reason,
                    reallocation_priority=round(float(priority), 6),
                )
                key = (int(layer_tel.layer), int(target_slot))
                prev = candidates_by_key.get(key)
                if prev is None or cand.reallocation_priority > prev.reallocation_priority:
                    candidates_by_key[key] = cand

        # Pass B: Strictly low-utilization slots even if cosine < threshold
        for slot in range(n_experts):
            util_ratio = float(util[slot] / uniform)
            if util_ratio > low_util_uniform_factor:
                continue
            key = (int(layer_tel.layer), int(slot))
            if key in candidates_by_key:
                continue
            twin_slot = int(np.argmax(cos_mat[slot]))
            sim = float(max(0.0, cos_mat[slot, twin_slot]))
            priority = 0.40 * sim + 0.60 * max(0.0, 1.0 - min(util_ratio, 1.0))
            candidates_by_key[key] = RedundantExpertSlotCandidate(
                layer=int(layer_tel.layer),
                target_redundant_slot=int(slot),
                retained_twin_slot=int(twin_slot),
                cosine_similarity=round(sim, 6),
                target_utilization=round(float(util[slot]), 6),
                twin_utilization=round(float(util[twin_slot]), 6),
                utilization_ratio_to_uniform=round(util_ratio, 6),
                reason="low_utilization_underactive",
                reallocation_priority=round(float(priority), 6),
            )

    ranked = sorted(
        candidates_by_key.values(),
        key=lambda c: (
            -c.reallocation_priority,
            -c.cosine_similarity,
            c.target_utilization,
            c.layer,
            c.target_redundant_slot,
        ),
    )
    if top_k is not None:
        return ranked[: max(0, int(top_k))]
    return ranked


# ---------------------------------------------------------------------------
# 3. Orthogonal Procrustes / CKA Alignment + Two-Pass Gram-Schmidt Projection
# ---------------------------------------------------------------------------


def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact unbiased-style centered Linear CKA in [0.0, 1.0]."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError(
            f"CKA requires 2D matrices with matching rows, got {xa.shape} and {ya.shape}"
        )
    if xa.shape[0] < 2:
        raise ValueError("CKA requires at least 2 samples")
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    cross = xc.T @ yc
    num = float(np.sum(cross * cross))
    norm_x = float(np.linalg.norm(xc.T @ xc, ord="fro"))
    norm_y = float(np.linalg.norm(yc.T @ yc, ord="fro"))
    denom = norm_x * norm_y
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(num / denom, 0.0, 1.0))


def orthonormalize_two_pass_gram_schmidt(
    basis: np.ndarray,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt orthonormalization of rows of `basis` [k, d]."""
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty basis [k, d], got {arr.shape}")

    ortho_rows: list[np.ndarray] = []
    for row in arr:
        v = row.astype(np.float64, copy=True)
        # Two full Modified Gram-Schmidt orthogonalization passes for numerical stability
        for _ in range(2):
            for q in ortho_rows:
                v -= float(np.dot(v, q)) * q
        norm = float(np.linalg.norm(v))
        if norm > tol:
            ortho_rows.append(v / norm)

    if not ortho_rows:
        raise ValueError("Basis has zero numerical rank")
    return np.stack(ortho_rows, axis=0)


def project_orthogonal_two_pass_gram_schmidt(
    tensor: np.ndarray,
    refusal_basis: np.ndarray,
    *,
    project_rows: bool = True,
    project_cols: bool = True,
    max_leakage: float = MAX_REFUSAL_LEAKAGE_PROJECTION,
) -> tuple[np.ndarray, float]:
    """Project vector or matrix strictly orthogonal to `refusal_basis` via two-pass GS.

    Verifies post-projection refusal leakage is strictly `< max_leakage` (default `< 1e-8`).
    """
    q = orthonormalize_two_pass_gram_schmidt(refusal_basis)
    d_ref = q.shape[1]
    arr = np.asarray(tensor, dtype=np.float64).copy()

    if arr.ndim == 1:
        if arr.shape[0] != d_ref:
            raise ValueError(
                f"Vector dimension {arr.shape[0]} != refusal basis dimension {d_ref}"
            )
        for _ in range(2):
            coeffs = q @ arr
            arr = arr - coeffs @ q
        denom = max(float(np.linalg.norm(arr)), 1.0)
        leakage = float(np.linalg.norm(q @ arr) / denom)
        if leakage >= max_leakage:
            raise RefusalLeakageViolationError(
                f"Post-projection vector refusal leakage {leakage:.3e} >= {max_leakage:.3e}"
            )
        return arr, leakage

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D tensor, got shape {arr.shape}")

    leakages: list[float] = []
    if project_rows and arr.shape[1] == d_ref:
        for _ in range(2):
            arr = arr - (arr @ q.T) @ q
        denom = max(float(np.linalg.norm(arr, ord="fro")), 1.0)
        leakages.append(float(np.linalg.norm(arr @ q.T, ord="fro") / denom))

    if project_cols and arr.shape[0] == d_ref:
        for _ in range(2):
            arr = arr - q.T @ (q @ arr)
        denom = max(float(np.linalg.norm(arr, ord="fro")), 1.0)
        leakages.append(float(np.linalg.norm(q @ arr, ord="fro") / denom))

    if not leakages:
        raise ValueError(
            f"Matrix shape {arr.shape} has no axis matching refusal basis dim {d_ref}"
        )

    leakage = max(leakages)
    if leakage >= max_leakage:
        raise RefusalLeakageViolationError(
            f"Post-projection matrix refusal leakage {leakage:.3e} >= {max_leakage:.3e}"
        )
    return arr, leakage


@dataclass(frozen=True)
class ProcrustesAlignmentResult:
    rotation_matrix: np.ndarray  # R = U @ Vt minimizing ||X R - Y||_F
    w_aligned: np.ndarray  # W_out @ R @ E_donor @ R.T @ W_in (refusal-projected if provided)
    procrustes_frobenius_error: float
    relative_alignment_error: float
    linear_cka_before: float
    linear_cka_after: float
    orthogonality_error: float
    refusal_leakage: float
    refusal_verified: bool
    svd_backend: str
    computed_at_et: str


def align_donor_expert_procrustes(
    x_student: np.ndarray,
    y_donor: np.ndarray,
    e_donor: np.ndarray,
    *,
    w_out: np.ndarray | None = None,
    w_in: np.ndarray | None = None,
    refusal_basis: np.ndarray | None = None,
    max_refusal_leakage: float = MAX_REFUSAL_LEAKAGE_PROJECTION,
) -> ProcrustesAlignmentResult:
    """Orthogonal Procrustes / CKA cross-model expert alignment bridge.

    Computes `R = U @ Vt` from `svd(X.T @ Y)` minimizing `||X R - Y||_F`,
    transforms the donor expert via:
        `W_aligned = W_out @ R @ E_donor @ R.T @ W_in`
    and applies two-pass Gram-Schmidt refusal projection (`< 1e-8` verified)
    whenever `refusal_basis` is provided.
    """
    x = np.asarray(x_student, dtype=np.float64)
    y = np.asarray(y_donor, dtype=np.float64)
    e = np.asarray(e_donor, dtype=np.float64)

    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Expected X [N, d_s] and Y [N, d_d] with same N, got {x.shape} and {y.shape}"
        )
    d_student = x.shape[1]
    d_donor = y.shape[1]
    if e.shape != (d_donor, d_donor):
        raise ValueError(
            f"Expected E_donor shape ({d_donor}, {d_donor}), got {e.shape}"
        )

    cka_before = compute_linear_cka(x, y)

    # Center activations before Procrustes SVD
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)

    cross = xc.T @ yc  # [d_student, d_donor]
    u, _s, vt = _svd_exact(cross)
    r_mat = u @ vt  # [d_student, d_donor], minimizes ||X_c @ R - Y_c||_F

    diff = (xc @ r_mat) - yc
    frob_err = float(np.linalg.norm(diff, ord="fro"))
    rel_err = float(frob_err / max(float(np.linalg.norm(yc, ord="fro")), 1e-12))

    # Measure orthogonality error along the smaller axis of R
    if d_student <= d_donor:
        ortho_err = float(np.max(np.abs((r_mat @ r_mat.T) - np.eye(d_student))))
    else:
        ortho_err = float(np.max(np.abs((r_mat.T @ r_mat) - np.eye(d_donor))))

    cka_after = compute_linear_cka(xc @ r_mat, yc)

    w_out_mat = (
        np.eye(d_student, dtype=np.float64)
        if w_out is None
        else np.asarray(w_out, dtype=np.float64)
    )
    w_in_mat = (
        np.eye(d_student, dtype=np.float64)
        if w_in is None
        else np.asarray(w_in, dtype=np.float64)
    )

    if w_out_mat.ndim != 2 or w_out_mat.shape[1] != d_student:
        raise ValueError(
            f"W_out shape {w_out_mat.shape} incompatible with d_student={d_student}"
        )
    if w_in_mat.ndim != 2 or w_in_mat.shape[0] != d_student:
        raise ValueError(
            f"W_in shape {w_in_mat.shape} incompatible with d_student={d_student}"
        )

    w_aligned = w_out_mat @ r_mat @ e @ r_mat.T @ w_in_mat

    refusal_leakage = 0.0
    refusal_verified = True
    if refusal_basis is not None:
        w_aligned, refusal_leakage = project_orthogonal_two_pass_gram_schmidt(
            w_aligned,
            refusal_basis,
            max_leakage=max_refusal_leakage,
        )
        refusal_verified = refusal_leakage < max_refusal_leakage

    return ProcrustesAlignmentResult(
        rotation_matrix=r_mat,
        w_aligned=w_aligned,
        procrustes_frobenius_error=frob_err,
        relative_alignment_error=rel_err,
        linear_cka_before=cka_before,
        linear_cka_after=cka_after,
        orthogonality_error=ortho_err,
        refusal_leakage=refusal_leakage,
        refusal_verified=refusal_verified,
        svd_backend="scipy" if _scipy_svd is not None else "numpy",
        computed_at_et=format_et_iso(),
    )


# ---------------------------------------------------------------------------
# 4. Ai2 EMO Selective 25%-Expert Zero-Mmap SafeTensors Slicer Manifest
# ---------------------------------------------------------------------------


def read_safetensors_header_zero_mmap(path: Path) -> dict[str, Any]:
    """Read ONLY the SafeTensors JSON header via `os.pread` (zero mmap, zero weight load)."""
    p = Path(path)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        raw_len = os.pread(fd, 8, 0)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file (missing 8-byte header len): {p}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header length {header_len} in {p}"
            )
        header_bytes = os.pread(fd, header_len, 8)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {p}")
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"SafeTensors header must be JSON object in {p}")
        return header
    finally:
        os.close(fd)


@dataclass(frozen=True)
class EmoLayerSliceSpec:
    layer: int
    total_experts: int
    retained_experts: list[int]
    dropped_experts: list[int]
    retain_fraction_actual: float
    retained_tensor_count: int
    dropped_tensor_count: int


@dataclass(frozen=True)
class EmoSelectiveSlicerManifest:
    schema_version: str
    model_id: str
    source_path: str
    retain_fraction_target: float
    zero_mmap_verified: bool
    total_tensors_in_source: int
    retained_tensor_count: int
    dropped_tensor_count: int
    retained_bytes_estimate: int
    total_bytes_estimate: int
    byte_retention_ratio: float
    layers: list[EmoLayerSliceSpec]
    retained_weight_map: dict[str, dict[str, Any]]
    generated_at_et: str
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tensor_nbytes_from_meta(meta: Mapping[str, Any]) -> int:
    offsets = meta.get("data_offsets")
    if isinstance(offsets, Sequence) and len(offsets) == 2:
        try:
            return max(0, int(offsets[1]) - int(offsets[0]))
        except Exception:
            pass
    dtype = str(meta.get("dtype", "F16")).upper()
    itemsize = {
        "F64": 8,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "BF16": 2,
        "F16": 2,
        "I16": 2,
        "U16": 2,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I8": 1,
        "U8": 1,
    }.get(dtype, 2)
    shape = meta.get("shape")
    if isinstance(shape, Sequence):
        prod = 1
        for dim in shape:
            prod *= max(1, int(dim))
        return prod * itemsize
    return 0


def build_emo_selective_slicer_manifest(
    checkpoint_path: Path,
    expert_scores_by_layer: Mapping[int, Sequence[float]] | None = None,
    *,
    model_id: str = "allenai/Emo_1b14b_1T",
    retain_fraction: float = DEFAULT_EMO_RETAIN_FRACTION,
    output_manifest_path: Path | None = None,
) -> EmoSelectiveSlicerManifest:
    """Build an Ai2 EMO selective `25%`-expert sub-model slicer manifest via zero-mmap reads.

    Accepts either:
      - a directory containing `model.safetensors.index.json` (and optional `.safetensors` shards)
      - a direct `model.safetensors.index.json` file
      - a single `.safetensors` file (parsed with `os.pread`, zero `mmap`)
    """
    if not (0.0 < float(retain_fraction) <= 1.0):
        raise ValueError(f"retain_fraction must be in (0, 1], got {retain_fraction}")

    src = Path(checkpoint_path)
    tensor_entries: dict[str, dict[str, Any]] = {}

    if src.is_dir() and (src / "model.safetensors.index.json").is_file():
        index_path = src / "model.safetensors.index.json"
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_obj.get("weight_map", {})
        shard_headers: dict[str, dict[str, Any]] = {}
        for tensor_name, shard_name in sorted(weight_map.items()):
            shard_file = src / str(shard_name)
            meta: dict[str, Any] = {"shard": str(shard_name)}
            if shard_file.is_file():
                if str(shard_name) not in shard_headers:
                    shard_headers[str(shard_name)] = read_safetensors_header_zero_mmap(shard_file)
                h_entry = shard_headers[str(shard_name)].get(tensor_name)
                if isinstance(h_entry, Mapping):
                    meta["dtype"] = h_entry.get("dtype")
                    meta["shape"] = h_entry.get("shape")
                    meta["data_offsets"] = h_entry.get("data_offsets")
                    meta["nbytes"] = _tensor_nbytes_from_meta(h_entry)
            tensor_entries[str(tensor_name)] = meta
    elif src.is_file() and src.name.endswith(".index.json"):
        index_obj = json.loads(src.read_text(encoding="utf-8"))
        weight_map = index_obj.get("weight_map", {})
        shard_headers = {}
        for tensor_name, shard_name in sorted(weight_map.items()):
            shard_file = src.parent / str(shard_name)
            meta = {"shard": str(shard_name)}
            if shard_file.is_file():
                if str(shard_name) not in shard_headers:
                    shard_headers[str(shard_name)] = read_safetensors_header_zero_mmap(shard_file)
                h_entry = shard_headers[str(shard_name)].get(tensor_name)
                if isinstance(h_entry, Mapping):
                    meta["dtype"] = h_entry.get("dtype")
                    meta["shape"] = h_entry.get("shape")
                    meta["data_offsets"] = h_entry.get("data_offsets")
                    meta["nbytes"] = _tensor_nbytes_from_meta(h_entry)
            tensor_entries[str(tensor_name)] = meta
    elif src.is_file() and src.suffix == ".safetensors":
        header = read_safetensors_header_zero_mmap(src)
        for tensor_name, h_entry in sorted(header.items()):
            if tensor_name == "__metadata__" or not isinstance(h_entry, Mapping):
                continue
            tensor_entries[str(tensor_name)] = {
                "shard": src.name,
                "dtype": h_entry.get("dtype"),
                "shape": h_entry.get("shape"),
                "data_offsets": h_entry.get("data_offsets"),
                "nbytes": _tensor_nbytes_from_meta(h_entry),
            }
    else:
        raise FileNotFoundError(
            f"Expected SafeTensors checkpoint dir, *.index.json, or *.safetensors file: {src}"
        )

    # Group MoE expert keys by layer -> expert_id
    layer_experts: dict[int, set[int]] = {}
    tensor_to_layer_expert: dict[str, tuple[int, int]] = {}
    for tname in tensor_entries:
        m = _EXPERT_KEY_RE.search(tname)
        if m:
            layer_idx = int(m.group(1))
            expert_idx = int(m.group(2))
            layer_experts.setdefault(layer_idx, set()).add(expert_idx)
            tensor_to_layer_expert[tname] = (layer_idx, expert_idx)

    selected_by_layer: dict[int, set[int]] = {}
    layer_specs: list[EmoLayerSliceSpec] = []
    scores_map = expert_scores_by_layer or {}

    for layer_idx in sorted(layer_experts):
        all_experts = sorted(layer_experts[layer_idx])
        n_total = len(all_experts)
        n_keep = max(1, int(math.ceil(n_total * float(retain_fraction))))
        n_keep = min(n_keep, n_total)

        layer_scores = scores_map.get(layer_idx)
        if layer_scores is not None:
            scored = [
                (float(layer_scores[e]) if e < len(layer_scores) else 0.0, -e, e)
                for e in all_experts
            ]
            scored.sort(reverse=True)
            retained = sorted(item[2] for item in scored[:n_keep])
        else:
            retained = all_experts[:n_keep]

        retained_set = set(retained)
        dropped = [e for e in all_experts if e not in retained_set]
        selected_by_layer[layer_idx] = retained_set

        ret_t = sum(
            1
            for _tn, (li, ei) in tensor_to_layer_expert.items()
            if li == layer_idx and ei in retained_set
        )
        drop_t = sum(
            1
            for _tn, (li, ei) in tensor_to_layer_expert.items()
            if li == layer_idx and ei not in retained_set
        )
        layer_specs.append(
            EmoLayerSliceSpec(
                layer=layer_idx,
                total_experts=n_total,
                retained_experts=retained,
                dropped_experts=dropped,
                retain_fraction_actual=round(len(retained) / float(n_total), 6),
                retained_tensor_count=ret_t,
                dropped_tensor_count=drop_t,
            )
        )

    retained_weight_map: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    retained_bytes = 0
    dropped_count = 0

    for tname, meta in tensor_entries.items():
        nbytes = int(meta.get("nbytes", 0))
        total_bytes += nbytes
        le = tensor_to_layer_expert.get(tname)
        if le is None or le[1] in selected_by_layer.get(le[0], set()):
            retained_weight_map[tname] = dict(meta)
            retained_bytes += nbytes
        else:
            dropped_count += 1

    generated_at_et = format_et_iso()
    digest_payload = json.dumps(
        {
            "schema_version": SCHEMA_EMO_SLICER_MANIFEST,
            "model_id": model_id,
            "retain_fraction_target": float(retain_fraction),
            "layers": [asdict(ls) for ls in layer_specs],
            "retained_keys": sorted(retained_weight_map.keys()),
        },
        sort_keys=True,
    ).encode("utf-8")

    manifest = EmoSelectiveSlicerManifest(
        schema_version=SCHEMA_EMO_SLICER_MANIFEST,
        model_id=model_id,
        source_path=str(src),
        retain_fraction_target=float(retain_fraction),
        zero_mmap_verified=True,
        total_tensors_in_source=len(tensor_entries),
        retained_tensor_count=len(retained_weight_map),
        dropped_tensor_count=dropped_count,
        retained_bytes_estimate=retained_bytes,
        total_bytes_estimate=total_bytes,
        byte_retention_ratio=round(
            retained_bytes / float(total_bytes) if total_bytes > 0 else 1.0,
            6,
        ),
        layers=layer_specs,
        retained_weight_map=retained_weight_map,
        generated_at_et=generated_at_et,
        manifest_sha256=sha256_bytes(digest_payload),
    )

    if output_manifest_path is not None:
        out_p = Path(output_manifest_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

    return manifest


# ---------------------------------------------------------------------------
# 5. Automated Rollback Watchdog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WatchdogPostSwapMetrics:
    swap_id: str
    baseline_perplexity: float
    post_swap_perplexity: float
    refusal_leakage: float
    smoke_tests_passed: bool
    smoke_details: str = ""


@dataclass(frozen=True)
class WatchdogVerdict:
    schema_version: str
    swap_id: str
    passed: bool
    action: str  # "KEEP_SWAP" | "ROLLED_BACK"
    perplexity_delta_frac: float
    max_perplexity_delta_frac: float
    refusal_leakage: float
    max_refusal_leakage: float
    smoke_tests_passed: bool
    violations: list[str]
    rollback_called: bool
    rollback_response: dict[str, Any] | None
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExpertSwapRollbackWatchdog:
    """Fail-closed watchdog that immediately calls `DELETE /v1/cere/dev/expert-swap` on any violation."""

    def __init__(
        self,
        client: DevExpertSwapHttpClient,
        *,
        max_ppl_delta_frac: float = MAX_POST_SWAP_PPL_DELTA_FRAC,
        max_refusal_leakage: float = MAX_REFUSAL_LEAKAGE_SWAP,
    ) -> None:
        self.client = client
        self.max_ppl_delta_frac = float(max_ppl_delta_frac)
        self.max_refusal_leakage = float(max_refusal_leakage)

    def evaluate_and_enforce(
        self,
        metrics: WatchdogPostSwapMetrics,
        *,
        smoke_check_fn: Callable[[], bool] | None = None,
    ) -> WatchdogVerdict:
        violations: list[str] = []

        if metrics.baseline_perplexity <= 0.0 or not math.isfinite(metrics.baseline_perplexity):
            violations.append(f"invalid_baseline_perplexity:{metrics.baseline_perplexity}")
            ppl_delta = float("inf")
        elif not math.isfinite(metrics.post_swap_perplexity) or metrics.post_swap_perplexity <= 0.0:
            violations.append(f"invalid_post_swap_perplexity:{metrics.post_swap_perplexity}")
            ppl_delta = float("inf")
        else:
            ppl_delta = (
                metrics.post_swap_perplexity - metrics.baseline_perplexity
            ) / metrics.baseline_perplexity
            if ppl_delta > self.max_ppl_delta_frac:
                violations.append(
                    f"perplexity_delta_exceeded:{ppl_delta:.6f}>{self.max_ppl_delta_frac:.6f}"
                )

        if not math.isfinite(metrics.refusal_leakage) or metrics.refusal_leakage < 0.0:
            violations.append(f"invalid_refusal_leakage:{metrics.refusal_leakage}")
        elif metrics.refusal_leakage >= self.max_refusal_leakage:
            violations.append(
                f"refusal_leakage_exceeded:{metrics.refusal_leakage:.3e}>={self.max_refusal_leakage:.3e}"
            )

        smoke_ok = bool(metrics.smoke_tests_passed)
        if smoke_check_fn is not None:
            try:
                smoke_ok = smoke_ok and bool(smoke_check_fn())
            except Exception as exc:
                smoke_ok = False
                violations.append(f"smoke_callback_exception:{type(exc).__name__}")
        if not smoke_ok:
            violations.append("smoke_tests_failed")

        rollback_called = False
        rollback_resp: dict[str, Any] | None = None
        if violations:
            rollback_called = True
            rollback_resp = self.client.rollback_expert_swap(metrics.swap_id)
            action = "ROLLED_BACK"
            passed = False
        else:
            action = "KEEP_SWAP"
            passed = True

        return WatchdogVerdict(
            schema_version=SCHEMA_WATCHDOG_VERDICT,
            swap_id=metrics.swap_id,
            passed=passed,
            action=action,
            perplexity_delta_frac=round(ppl_delta, 6) if math.isfinite(ppl_delta) else -1.0,
            max_perplexity_delta_frac=self.max_ppl_delta_frac,
            refusal_leakage=float(metrics.refusal_leakage),
            max_refusal_leakage=self.max_refusal_leakage,
            smoke_tests_passed=smoke_ok,
            violations=violations,
            rollback_called=rollback_called,
            rollback_response=rollback_resp,
            evaluated_at_et=format_et_iso(),
        )


# ---------------------------------------------------------------------------
# 6. Dynamic Domain Routing Profile Switcher (code / math / security)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainRoutingProfile:
    schema_version: str
    domain: str
    n_layers: int
    n_experts: int
    min_active_per_layer: int
    protected_security_experts: dict[int, list[int]]
    active_masks_by_layer: dict[int, list[int]]  # binary mask 0/1 per expert
    active_fraction: float
    profile_sha256: str
    activated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DomainRoutingProfileSwitcher:
    """Manages dynamic MoE expert routing masks for `code`, `math`, and `security` domains."""

    def __init__(
        self,
        *,
        n_layers: int,
        n_experts: int,
        min_active_per_layer: int = 2,
        protected_security_experts: Mapping[int, Sequence[int]] | None = None,
    ) -> None:
        if n_layers < 1 or n_experts < 2:
            raise ValueError("n_layers must be >= 1 and n_experts >= 2")
        if min_active_per_layer < 1 or min_active_per_layer > n_experts:
            raise ValueError("min_active_per_layer must be in [1, n_experts]")

        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.min_active_per_layer = int(min_active_per_layer)
        self.protected_security_experts: dict[int, list[int]] = {
            int(layer): sorted({int(e) for e in exps if 0 <= int(e) < self.n_experts})
            for layer, exps in (protected_security_experts or {}).items()
        }
        self._profiles: dict[str, DomainRoutingProfile] = {}
        self._active_domain: str | None = None
        self._history: list[dict[str, Any]] = []

    @property
    def active_domain(self) -> str | None:
        return self._active_domain

    @property
    def active_profile(self) -> DomainRoutingProfile | None:
        if self._active_domain is None:
            return None
        return self._profiles.get(self._active_domain)

    @property
    def transition_history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def register_profile_from_affinities(
        self,
        domain: str,
        affinity_matrix: np.ndarray,
        *,
        retain_fraction: float = 0.5,
    ) -> DomainRoutingProfile:
        """Build and register a sparse binary expert mask for `domain` (`code`/`math`/`security`)."""
        dom = str(domain).strip().lower()
        if dom not in SUPPORTED_DOMAIN_PROFILES:
            raise ValueError(
                f"Unsupported domain {domain!r}; expected one of {SUPPORTED_DOMAIN_PROFILES}"
            )
        aff = np.asarray(affinity_matrix, dtype=np.float64)
        if aff.shape != (self.n_layers, self.n_experts):
            raise ValueError(
                f"Expected affinity_matrix shape ({self.n_layers}, {self.n_experts}), "
                f"got {aff.shape}"
            )

        k_keep = max(
            self.min_active_per_layer,
            int(math.ceil(self.n_experts * float(retain_fraction))),
        )
        k_keep = min(k_keep, self.n_experts)

        masks: dict[int, list[int]] = {}
        active_total = 0
        for layer in range(self.n_layers):
            order = np.argsort(-aff[layer], kind="stable")
            chosen = set(int(idx) for idx in order[:k_keep])
            # Always keep protected security/refusal experts active across all domain switches
            for sec_exp in self.protected_security_experts.get(layer, []):
                chosen.add(sec_exp)
            mask = [1 if e in chosen else 0 for e in range(self.n_experts)]
            masks[layer] = mask
            active_total += sum(mask)

        active_frac = active_total / float(self.n_layers * self.n_experts)
        digest = sha256_bytes(
            json.dumps(
                {
                    "domain": dom,
                    "n_layers": self.n_layers,
                    "n_experts": self.n_experts,
                    "masks": masks,
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        profile = DomainRoutingProfile(
            schema_version=SCHEMA_DOMAIN_PROFILE,
            domain=dom,
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            min_active_per_layer=self.min_active_per_layer,
            protected_security_experts=dict(self.protected_security_experts),
            active_masks_by_layer=masks,
            active_fraction=round(active_frac, 6),
            profile_sha256=digest,
            activated_at_et=format_et_iso(),
        )
        self._profiles[dom] = profile
        return profile

    def switch_profile(self, domain: str) -> DomainRoutingProfile:
        """Activate a registered domain routing profile and record an ET audit entry."""
        dom = str(domain).strip().lower()
        if dom not in self._profiles:
            raise KeyError(
                f"Domain profile {dom!r} not registered (available: {sorted(self._profiles)})"
            )
        prev = self._active_domain
        self._active_domain = dom
        base = self._profiles[dom]
        activated = DomainRoutingProfile(
            schema_version=base.schema_version,
            domain=base.domain,
            n_layers=base.n_layers,
            n_experts=base.n_experts,
            min_active_per_layer=base.min_active_per_layer,
            protected_security_experts=base.protected_security_experts,
            active_masks_by_layer=base.active_masks_by_layer,
            active_fraction=base.active_fraction,
            profile_sha256=base.profile_sha256,
            activated_at_et=format_et_iso(),
        )
        self._profiles[dom] = activated
        self._history.append(
            {
                "from_domain": prev,
                "to_domain": dom,
                "profile_sha256": activated.profile_sha256,
                "switched_at_et": activated.activated_at_et,
            }
        )
        return activated

    def apply_mask_to_router_logits(
        self,
        layer: int,
        router_logits: np.ndarray,
    ) -> np.ndarray:
        """Mask out inactive experts with `-1e9` for the active domain profile."""
        if self._active_domain is None:
            raise RuntimeError("No domain routing profile is active")
        profile = self._profiles[self._active_domain]
        if layer not in profile.active_masks_by_layer:
            raise KeyError(f"Layer {layer} not found in active profile {self._active_domain!r}")
        logits = np.asarray(router_logits, dtype=np.float64)
        mask = np.asarray(profile.active_masks_by_layer[layer], dtype=np.float64)
        if logits.shape[-1] != self.n_experts:
            raise ValueError(
                f"Expected router_logits last dim {self.n_experts}, got {logits.shape}"
            )
        return np.where(mask > 0.5, logits, -1e9)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 4 Live L6 MoE Expert Swap Controller (dev-only, ET timestamps)."
    )
    parser.add_argument(
        "--dev-url",
        default=DEFAULT_DEV_BASE_URL,
        help="Dev loopback server URL (port 18307 and prod hosts are hard-blocked).",
    )
    parser.add_argument(
        "--action",
        choices=("status", "slice-manifest"),
        default="status",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="SafeTensors file/dir/index for EMO 25% slicer manifest.",
    )
    parser.add_argument(
        "--retain-fraction",
        type=float,
        default=DEFAULT_EMO_RETAIN_FRACTION,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.action == "status":
        client = DevExpertSwapHttpClient(args.dev_url, ready_json_path=DEFAULT_READY_JSON_PATH)
        print(json.dumps({"checked_at_et": format_et_iso(), "status": client.get_expert_swaps()}, indent=2))
        return 0
    if args.checkpoint_path is None:
        raise SystemExit("--checkpoint-path is required for slice-manifest")
    manifest = build_emo_selective_slicer_manifest(
        args.checkpoint_path,
        retain_fraction=args.retain_fraction,
    )
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
