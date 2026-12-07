"""Wave 32 (#1411-#1420) — Live ``#605`` Activation / Circuit Extraction Engine.

Components (stdlib + NumPy; the ``subsystems`` package is imported lazily with
clean pure-NumPy fallbacks):

1. :func:`assert_dev_loopback_endpoint` — hard-blocks the production port
   ``:18307`` in every spelling, plus any non-loopback / credentialed / non-HTTP
   endpoint.
2. :class:`DevActivationClient` — dev-only (``:18309``) client for
   ``POST /v1/cere/dev/activations`` and ``POST /v1/cere/dev/expert_swap`` with an
   injectable transport, a socket-free :class:`OfflineReplayTransport`, a
   redirect-refusing default ``urllib`` transport, and operator-token masking.
3. :class:`EarlyExitConfidenceProbe` — an L2 logistic-regression failure /
   confidence probe whose standardization is folded into raw-space weights so
   inference is one dot product (``< 1 ms``).
4. :func:`analyze_live_activation_suite` — residual dynamics (recall vs
   computation), function vectors, cross-model stitching, sparse localization and
   causal abstraction, with SHA-256 fingerprints.

Nothing here ever contacts production.  All timestamps are Eastern Time.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np

PROD_PORT = 18307
DEV_PORT = 18309
DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_FINGERPRINT_DIR = Path("/mnt/nas/Models/cere-intelligence-library/fingerprints")
ACTIVATIONS_PATH = "/v1/cere/dev/activations"
EXPERT_SWAP_PATH = "/v1/cere/dev/expert_swap"
LOCALIZATION_TOP_FRACTION = 0.5

ET = ZoneInfo("America/New_York")

_PROD_PORT_RE = re.compile(r":0*18307(?!\d)")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SUBSYSTEM_NAMES = frozenset({"dynamics", "learning", "representation", "localization", "decompile"})
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def now_et_iso() -> str:
    """Current America/New_York time, ISO-8601 with a ``-05:00``/``-04:00`` offset."""
    return datetime.now(ET).isoformat(timespec="seconds")


class ProdEndpointBlockedError(RuntimeError):
    """Raised whenever production (``:18307``) or an unsafe endpoint would be touched."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_safe(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else repr(f)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        return [_json_safe(v) for v in items]
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    return repr(obj)


def _canonical_json(obj: Any) -> str:
    return json.dumps(_json_safe(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _array_digest(h: Any, name: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f8")
    h.update(f"|{name}:{a.shape}|".encode("ascii"))
    h.update(a.tobytes())


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _finite_array(name: str, arr: Any, *, ndim: int | tuple[int, ...] | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array, got dtype {a.dtype}")
    a = a.astype(np.float64)
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        if a.ndim not in allowed:
            raise ValueError(f"{name} must have ndim in {allowed}, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def _int_ge(name: str, v: Any, lo: int) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or int(v) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")
    return int(v)


# ===========================================================================
# 1. Endpoint safety
# ===========================================================================
def assert_dev_loopback_endpoint(endpoint_or_port: str | int, *, allowed_dev_port: int = DEV_PORT) -> str:
    """Validate a dev endpoint and return its normalized base URL (no path, no trailing slash).

    ``:18307`` is hard-blocked in any spelling (int, ``:018307``, bare, URL, with path)
    via :class:`ProdEndpointBlockedError`.  Other unsafe endpoints raise ``ValueError``.
    """
    if isinstance(endpoint_or_port, (bool, np.bool_)):
        raise TypeError("endpoint must be a str or int, not bool")
    if isinstance(allowed_dev_port, (bool, np.bool_)) or not isinstance(allowed_dev_port, Integral):
        raise TypeError("allowed_dev_port must be an int")
    if int(allowed_dev_port) == PROD_PORT:
        raise ProdEndpointBlockedError(f"allowed_dev_port may never be the production port {PROD_PORT}")
    if isinstance(endpoint_or_port, Integral):
        port = int(endpoint_or_port)
        if port == PROD_PORT:
            raise ProdEndpointBlockedError(f"production port {PROD_PORT} is hard-blocked")
        if port != int(allowed_dev_port):
            raise ValueError(f"port {port} is not the allowed dev port {allowed_dev_port}")
        return f"http://127.0.0.1:{port}"
    if not isinstance(endpoint_or_port, str):
        raise TypeError(f"endpoint must be a str or int, got {type(endpoint_or_port).__name__}")
    text = endpoint_or_port.strip()
    if not text:
        raise ValueError("endpoint must be non-empty")
    if _PROD_PORT_RE.search(text) or (text.isdigit() and int(text) == PROD_PORT):
        raise ProdEndpointBlockedError(f"production port {PROD_PORT} is hard-blocked")
    if text.isdigit():
        return assert_dev_loopback_endpoint(int(text), allowed_dev_port=allowed_dev_port)
    candidate = text if "://" in text else f"http://{text}"
    try:
        parsed = urlparse(candidate)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"malformed endpoint: {exc}") from None
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint scheme must be http/https, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("credentials in endpoint URL are not allowed")
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"endpoint host must be loopback (127.0.0.1/localhost/::1), got {host!r}")
    if port == PROD_PORT:
        raise ProdEndpointBlockedError(f"production port {PROD_PORT} is hard-blocked")
    if port is None:
        raise ValueError(f"endpoint must include the dev port {allowed_dev_port}")
    if port != int(allowed_dev_port):
        raise ValueError(f"endpoint port {port} is not the allowed dev port {allowed_dev_port}")
    host_part = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{host_part}:{port}"


# ===========================================================================
# 2. Dev activation + expert-swap client
# ===========================================================================
Transport = Callable[[str, str, dict[str, Any], dict[str, str], float], dict[str, Any]]


@dataclass(frozen=True)
class ActivationExtractResponse:
    """Decoded ``/v1/cere/dev/activations`` response."""

    prompts: tuple[str, ...]
    layers: tuple[int, ...]
    activations: dict[int, np.ndarray]
    logits: np.ndarray | None
    hidden_dim: int
    fingerprint_sha256: str
    endpoint: str
    collected_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompts": list(self.prompts),
            "layers": list(self.layers),
            "shapes": {str(k): list(v.shape) for k, v in self.activations.items()},
            "has_logits": self.logits is not None,
            "hidden_dim": self.hidden_dim,
            "fingerprint_sha256": self.fingerprint_sha256,
            "endpoint": self.endpoint,
            "collected_at_et": self.collected_at_et,
        }


@dataclass(frozen=True)
class ExpertSwapResponse:
    """Structured ``/v1/cere/dev/expert_swap`` acknowledgement."""

    ok: bool
    layer: int
    slot_index: int
    mode: str
    dry_run: bool
    status: str
    message: str
    expert_artifact_path: str
    endpoint: str
    swapped_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class OfflineReplayTransport:
    """Deterministic, socket-free stand-in for the dev ``#605`` endpoints."""

    def __init__(self, *, hidden_dim: int = 16, vocab_size: int = 8, seed: int = 605) -> None:
        self.hidden_dim = _int_ge("hidden_dim", hidden_dim, 1)
        self.vocab_size = _int_ge("vocab_size", vocab_size, 1)
        self.seed = _int_ge("seed", seed, 0)
        self.calls: list[tuple[str, str]] = []
        self.slots: dict[tuple[int, int], str] = {}

    def _vec(self, tag: str, prompt: str, layer: int, size: int) -> list[float]:
        digest = hashlib.sha256(f"{self.seed}:{tag}:{layer}:{prompt}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        v = rng.normal(0.0, 1.0, size=size)
        if tag == "act":
            v[layer % size] += 0.75
        return [float(x) for x in v]

    def __call__(
        self, method: str, url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> dict[str, Any]:
        assert_dev_loopback_endpoint(url)
        path = urlparse(url).path
        self.calls.append((method, path))
        if method != "POST":
            raise ValueError(f"unsupported method {method!r}")
        if path == ACTIVATIONS_PATH:
            prompts = list(payload["prompts"])
            layers = [int(x) for x in payload["layers"]]
            out: dict[str, Any] = {
                "hidden_dim": self.hidden_dim,
                "activations": {
                    str(l): [self._vec("act", p, l, self.hidden_dim) for p in prompts] for l in layers
                },
            }
            if payload.get("return_logits"):
                out["logits"] = [self._vec("logit", p, -1, self.vocab_size) for p in prompts]
            return out
        if path == EXPERT_SWAP_PATH:
            key = (int(payload["layer"]), int(payload["slot_index"]))
            mode = payload["mode"]
            dry = bool(payload.get("dry_run", False))
            prev = self.slots.get(key)
            if mode == "apply":
                if not dry:
                    self.slots[key] = str(payload["expert_artifact_path"])
                status = "dry_run" if dry else "applied"
            elif mode == "rollback":
                if not dry:
                    self.slots.pop(key, None)
                status = "dry_run" if dry else "rolled_back"
            else:
                status = "active" if prev is not None else "base"
            return {
                "ok": True,
                "status": status,
                "message": f"replay {mode} layer={key[0]} slot={key[1]}",
                "previous_artifact": prev,
                "active_artifact": self.slots.get(key),
            }
        raise ValueError(f"unknown dev path {path!r}")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect; flag those aimed at prod / non-loopback explicitly."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        assert_dev_loopback_endpoint(newurl)  # raises for :18307 / non-loopback
        raise ProdEndpointBlockedError("HTTP redirects are disabled for dev endpoints")


def _urllib_transport(
    method: str, url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    assert_dev_loopback_endpoint(url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=dict(headers), method=method
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"dev endpoint HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"dev endpoint connection error: {exc.reason}") from None
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise RuntimeError("dev endpoint response too large")
    parsed = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(parsed, dict):
        raise RuntimeError("dev endpoint returned a non-object JSON body")
    return parsed


class DevActivationClient:
    """Dev-only client for the ``#605`` activation tap and expert-swap controls."""

    ACTIVATIONS_PATH = ACTIVATIONS_PATH
    EXPERT_SWAP_PATH = EXPERT_SWAP_PATH
    VALID_SWAP_MODES = frozenset({"apply", "rollback", "status"})

    def __init__(
        self,
        base_url: str | int = DEFAULT_DEV_BASE_URL,
        *,
        operator_token: str | None = None,
        transport: Transport | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.base_url = assert_dev_loopback_endpoint(base_url)
        if not isinstance(timeout_sec, Real) or isinstance(timeout_sec, bool) or not (
            math.isfinite(float(timeout_sec)) and float(timeout_sec) > 0
        ):
            raise ValueError("timeout_sec must be a positive finite number")
        self.timeout_sec = float(timeout_sec)
        token = operator_token.strip() if isinstance(operator_token, str) else None
        self._token = token or None
        self._transport: Transport = transport if transport is not None else _urllib_transport

    def __repr__(self) -> str:
        return f"DevActivationClient(base_url={self.base_url!r}, operator_token={'***' if self._token else None})"

    def _scrub(self, obj: Any) -> Any:
        if not self._token:
            return obj
        if isinstance(obj, str):
            return obj.replace(self._token, "***")
        if isinstance(obj, Mapping):
            return {self._scrub(k): self._scrub(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._scrub(v) for v in obj]
        return obj

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        assert_dev_loopback_endpoint(url)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            resp = self._transport("POST", url, payload, headers, self.timeout_sec)
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # noqa: BLE001 - scrub secrets from any transport failure
            raise RuntimeError(f"{type(exc).__name__}: {self._scrub(str(exc))}") from None
        if not isinstance(resp, dict):
            raise RuntimeError("transport returned a non-dict response")
        return self._scrub(resp)

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
        *,
        return_logits: bool = False,
        max_tokens: int = 1,
    ) -> ActivationExtractResponse:
        """POST to ``/v1/cere/dev/activations`` and decode float64 ``(N, D)`` arrays per layer."""
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence) or len(prompts) == 0:
            raise ValueError("prompts must be a non-empty sequence of strings")
        plist: list[str] = []
        for p in prompts:
            if not isinstance(p, str) or not p.strip():
                raise ValueError("every prompt must be a non-empty string")
            plist.append(p)
        if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence) or len(layers) == 0:
            raise ValueError("layers must be a non-empty sequence of ints")
        llist = [_int_ge("layer", l, 0) for l in layers]
        if len(set(llist)) != len(llist):
            raise ValueError("layers must be unique")
        mt = _int_ge("max_tokens", max_tokens, 1)
        resp = self._post(
            ACTIVATIONS_PATH,
            {"prompts": plist, "layers": llist, "return_logits": bool(return_logits), "max_tokens": mt},
        )
        raw = resp.get("activations")
        if not isinstance(raw, Mapping):
            raise RuntimeError("activation response missing 'activations' mapping")
        acts: dict[int, np.ndarray] = {}
        for l in llist:
            if str(l) not in raw and l not in raw:
                raise RuntimeError(f"activation response missing layer {l}")
            try:
                a = _finite_array(f"activations[{l}]", raw.get(str(l), raw.get(l)), ndim=2)
            except ValueError as exc:
                raise RuntimeError(f"bad activation payload: {exc}") from None
            if a.shape[0] != len(plist):
                raise RuntimeError(f"layer {l}: expected {len(plist)} rows, got {a.shape[0]}")
            acts[l] = a
        dims = {a.shape[1] for a in acts.values()}
        if len(dims) != 1:
            raise RuntimeError(f"inconsistent hidden dims across layers: {sorted(dims)}")
        logits: np.ndarray | None = None
        if return_logits:
            try:
                logits = _finite_array("logits", resp.get("logits"), ndim=2)
            except ValueError as exc:
                raise RuntimeError(f"bad logits payload: {exc}") from None
            if logits.ndim < 1 or logits.shape[0] != len(plist):
                got = logits.shape[0] if logits.ndim >= 1 else None
                raise ValueError(f"logits: expected {len(plist)} rows, got {got}")
        h = hashlib.sha256()
        for l in sorted(acts):
            _array_digest(h, f"layer{l}", acts[l])
        if logits is not None:
            _array_digest(h, "logits", logits)
        return ActivationExtractResponse(
            prompts=tuple(plist),
            layers=tuple(llist),
            activations=acts,
            logits=logits,
            hidden_dim=int(next(iter(dims))),
            fingerprint_sha256=h.hexdigest(),
            endpoint=f"{self.base_url}{ACTIVATIONS_PATH}",
            collected_at_et=now_et_iso(),
        )

    def swap_expert(
        self,
        layer: int,
        slot_index: int,
        expert_artifact_path: str,
        *,
        mode: str = "apply",
        dry_run: bool = False,
    ) -> ExpertSwapResponse:
        """POST to ``/v1/cere/dev/expert_swap`` (``apply`` / ``rollback`` / ``status``)."""
        lay = _int_ge("layer", layer, 0)
        slot = _int_ge("slot_index", slot_index, 0)
        if mode not in self.VALID_SWAP_MODES:
            raise ValueError(f"mode must be one of {sorted(self.VALID_SWAP_MODES)}, got {mode!r}")
        if not isinstance(expert_artifact_path, str) or "\x00" in expert_artifact_path:
            raise ValueError("expert_artifact_path must be a string without NUL bytes")
        if mode == "apply" and not expert_artifact_path.strip():
            raise ValueError("expert_artifact_path is required for mode='apply'")
        resp = self._post(
            EXPERT_SWAP_PATH,
            {
                "layer": lay,
                "slot_index": slot,
                "expert_artifact_path": expert_artifact_path,
                "mode": mode,
                "dry_run": bool(dry_run),
            },
        )
        return ExpertSwapResponse(
            ok=bool(resp.get("ok", False)),
            layer=lay,
            slot_index=slot,
            mode=mode,
            dry_run=bool(dry_run),
            status=str(resp.get("status", "unknown")),
            message=str(resp.get("message", "")),
            expert_artifact_path=expert_artifact_path,
            endpoint=f"{self.base_url}{EXPERT_SWAP_PATH}",
            swapped_at_et=now_et_iso(),
        )

    def reset_expert_swap(self, layer: int, slot_index: int) -> ExpertSwapResponse:
        """Convenience wrapper: roll a slot back to its base expert."""
        return self.swap_expert(layer, slot_index, "", mode="rollback")


# ===========================================================================
# 3. Early-exit confidence probe
# ===========================================================================
@dataclass(frozen=True)
class ProbeMetrics:
    roc_auc: float
    ece: float
    brier_score: float
    accuracy: float
    mean_latency_ms: float
    p95_latency_ms: float
    n_samples: int
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class EarlyExitDecision:
    probability: float
    confidence: float
    should_exit: bool
    threshold: float
    latency_ms: float
    decided_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _binary_labels(y: Any, *, require_both: bool = True) -> np.ndarray:
    a = np.asarray(y)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"labels must be a non-empty 1-D array, got shape {a.shape}")
    if a.dtype.kind not in "biuf":
        raise ValueError("labels must be numeric/boolean")
    af = a.astype(np.float64)
    if not np.all(np.isfinite(af)) or not np.all((af == 0.0) | (af == 1.0)):
        raise ValueError("labels must be binary values in {0, 1}")
    if require_both and (af.min() == af.max()):
        raise ValueError("labels must contain both classes")
    return af


def _prob_array(name: str, p: Any, n: int) -> np.ndarray:
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(f"{name} must be 1-D with length {n}, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def compute_exact_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via the Mann-Whitney U statistic with average ranks for ties."""
    y = _binary_labels(y_true)
    s = _prob_array("y_score", y_score, y.shape[0])
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    avg_rank = ends - (counts - 1) / 2.0  # mean of ranks start..end (1-based)
    ranks = avg_rank[inv.reshape(-1)]
    pos = y == 1.0
    n_pos, n_neg = float(pos.sum()), float((~pos).sum())
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10) -> float:
    """Exact equal-width-binned Expected Calibration Error in ``[0, 1]``."""
    nb = _int_ge("n_bins", n_bins, 1)
    y = _binary_labels(y_true, require_both=False)
    p = _prob_array("y_prob", y_prob, y.shape[0])
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("y_prob must lie in [0, 1]")
    idx = np.minimum(np.floor(p * nb).astype(np.int64), nb - 1)
    n = float(y.shape[0])
    total = 0.0
    for b in range(nb):
        m = idx == b
        c = int(m.sum())
        if c:
            total += (c / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(min(1.0, max(0.0, total)))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between probabilities and binary outcomes."""
    y = _binary_labels(y_true, require_both=False)
    p = _prob_array("y_prob", y_prob, y.shape[0])
    return float(np.mean((p - y) ** 2))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    e = np.exp(-np.abs(zc))
    return np.where(zc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


def _logloss(z: np.ndarray, y: np.ndarray) -> float:
    zc = np.clip(z, -500.0, 500.0)
    return float(np.mean(np.maximum(zc, 0.0) - y * zc + np.log1p(np.exp(-np.abs(zc)))))


class EarlyExitConfidenceProbe:
    """L2 logistic probe on mid-layer residuals (modeled on Hy4's ``confidence_head``)."""

    NEWTON_MAX_DIM = 256

    def __init__(
        self,
        *,
        l2_reg: float = 1e-2,
        max_iter: int = 100,
        tol: float = 1e-7,
        standardize: bool = True,
        exit_threshold: float = 0.85,
    ) -> None:
        for name, v in (("l2_reg", l2_reg), ("tol", tol), ("exit_threshold", exit_threshold)):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(float(v)):
                raise ValueError(f"{name} must be a finite real number")
        if float(l2_reg) <= 0.0:
            raise ValueError("l2_reg must be > 0")
        if float(tol) <= 0.0:
            raise ValueError("tol must be > 0")
        if not 0.0 < float(exit_threshold) < 1.0:
            raise ValueError("exit_threshold must be in (0, 1)")
        self.l2_reg = float(l2_reg)
        self.max_iter = _int_ge("max_iter", max_iter, 1)
        self.tol = float(tol)
        self.standardize = bool(standardize)
        self.exit_threshold = float(exit_threshold)
        self._w_eff: np.ndarray | None = None
        self._b_eff: float = 0.0
        self.train_metrics: ProbeMetrics | None = None

    @property
    def fitted(self) -> bool:
        return self._w_eff is not None

    def _require_fit(self) -> np.ndarray:
        if self._w_eff is None:
            raise RuntimeError("probe is not fitted")
        return self._w_eff

    # -- training -----------------------------------------------------------
    def fit(self, activations: np.ndarray, labels: np.ndarray) -> ProbeMetrics:
        x = _finite_array("activations", activations, ndim=2)
        y = _binary_labels(labels)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"activations has {x.shape[0]} rows but labels has {y.shape[0]}")
        n, d = x.shape
        if self.standardize:
            mu = x.mean(axis=0)
            sd = x.std(axis=0)
            sd = np.where(sd < 1e-12, 1.0, sd)
        else:
            mu, sd = np.zeros(d), np.ones(d)
        z = (x - mu) / sd
        if d <= self.NEWTON_MAX_DIM:
            w, b = self._fit_newton(z, y)
        else:
            w, b = self._fit_nesterov(z, y)
        if not (np.all(np.isfinite(w)) and math.isfinite(b)):
            raise RuntimeError("probe fit produced non-finite weights")
        self._w_eff = w / sd
        self._b_eff = float(b - np.sum(w * mu / sd))
        self.train_metrics = self.evaluate(x, y)
        return self.train_metrics

    def _objective(self, z: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        return _logloss(z @ w + b, y) + 0.5 * self.l2_reg * float(w @ w)

    def _fit_newton(self, z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        n, d = z.shape
        za = np.hstack([z, np.ones((n, 1))])
        reg = np.full(d + 1, self.l2_reg)
        reg[-1] = 0.0  # intercept is not regularized
        theta = np.zeros(d + 1)
        obj = self._objective(z, y, theta[:d], theta[d])
        for _ in range(self.max_iter):
            p = _sigmoid(za @ theta)
            grad = za.T @ (p - y) / n + reg * theta
            if float(np.max(np.abs(grad))) < self.tol:
                break
            wt = np.maximum(p * (1.0 - p), 1e-10)
            hess = (za.T * wt) @ za / n + np.diag(reg + 1e-12)
            try:
                chol = np.linalg.cholesky(hess)
                step = np.linalg.solve(chol.T, np.linalg.solve(chol, grad))
            except np.linalg.LinAlgError:
                step = np.linalg.solve(hess + 1e-8 * np.eye(d + 1), grad)
            t = 1.0
            improved = False
            for _ in range(30):  # damped (backtracking) Newton
                cand = theta - t * step
                new_obj = self._objective(z, y, cand[:d], cand[d])
                if new_obj <= obj - 1e-4 * t * float(grad @ step):
                    improved = True
                    break
                t *= 0.5
            if not improved:
                break
            delta = obj - new_obj
            theta, obj = cand, new_obj
            if abs(delta) < self.tol * 1e-3:
                break
        return theta[:d].copy(), float(theta[d])

    def _fit_nesterov(self, z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        n, d = z.shape
        za = np.hstack([z, np.ones((n, 1))])
        reg = np.full(d + 1, self.l2_reg)
        reg[-1] = 0.0
        rng = np.random.default_rng(0)
        v = rng.standard_normal(d + 1)
        v /= np.linalg.norm(v)
        for _ in range(30):  # power iteration for the Lipschitz constant
            v = za.T @ (za @ v)
            nv = float(np.linalg.norm(v))
            if nv == 0.0:
                break
            v /= nv
        lam = float(np.linalg.norm(za @ v)) ** 2
        lip = 0.25 * lam / n + self.l2_reg + 1e-12
        theta = np.zeros(d + 1)
        yk = theta.copy()
        tk = 1.0
        for _ in range(10 * self.max_iter):
            p = _sigmoid(za @ yk)
            grad = za.T @ (p - y) / n + reg * yk
            new = yk - grad / lip
            tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            yk = new + ((tk - 1.0) / tn) * (new - theta)
            conv = float(np.max(np.abs(new - theta)))
            theta, tk = new, tn
            if conv < self.tol * 1e-3:
                break
        return theta[:d].copy(), float(theta[d])

    # -- inference ----------------------------------------------------------
    def predict_proba(self, activations: np.ndarray) -> np.ndarray:
        w = self._require_fit()
        x = _finite_array("activations", activations, ndim=(1, 2))
        if x.shape[-1] != w.shape[0]:
            raise ValueError(f"expected feature dimension {w.shape[0]}, got {x.shape[-1]}")
        return _sigmoid(x @ w + self._b_eff)

    def predict_one(
        self, activation: np.ndarray, *, threshold: float | None = None, mode: str = "probability"
    ) -> EarlyExitDecision:
        """Single-sample decision; ``mode='probability'`` exits on ``p >= thr``, ``'confidence'`` on ``max(p,1-p) >= thr``."""
        w = self._require_fit()
        thr = self.exit_threshold if threshold is None else float(threshold)
        if not 0.0 < thr < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if mode not in ("probability", "confidence"):
            raise ValueError("mode must be 'probability' or 'confidence'")
        t0 = time.perf_counter()
        x = np.asarray(activation, dtype=np.float64)
        if x.ndim != 1 or x.shape[0] != w.shape[0]:
            raise ValueError(f"activation must have shape ({w.shape[0]},), got {x.shape}")
        z = float(np.dot(w, x) + self._b_eff)
        if not math.isfinite(z):
            raise ValueError("activation produced a non-finite logit")
        z = max(-500.0, min(500.0, z))
        e = math.exp(-abs(z))
        p = 1.0 / (1.0 + e) if z >= 0.0 else e / (1.0 + e)
        conf = max(p, 1.0 - p)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return EarlyExitDecision(
            probability=p,
            confidence=conf,
            should_exit=bool((p if mode == "probability" else conf) >= thr),
            threshold=thr,
            latency_ms=latency_ms,
            decided_at_et=now_et_iso(),
        )

    def evaluate(self, activations: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> ProbeMetrics:
        self._require_fit()
        x = _finite_array("activations", activations, ndim=2)
        y = _binary_labels(labels)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"activations has {x.shape[0]} rows but labels has {y.shape[0]}")
        p = self.predict_proba(x)
        lat: list[float] = []
        for i in range(min(x.shape[0], 256)):
            lat.append(self.predict_one(x[i]).latency_ms)
        la = np.asarray(lat, dtype=np.float64)
        return ProbeMetrics(
            roc_auc=compute_exact_roc_auc(y, p),
            ece=compute_ece(y, p, n_bins=n_bins),
            brier_score=compute_brier_score(y, p),
            accuracy=float(np.mean((p >= 0.5) == (y == 1.0))),
            mean_latency_ms=float(la.mean()),
            p95_latency_ms=float(np.percentile(la, 95)),
            n_samples=int(x.shape[0]),
            evaluated_at_et=now_et_iso(),
        )

    # -- serialization ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        w = self._require_fit()
        return {
            "kind": "early_exit_confidence_probe",
            "l2_reg": self.l2_reg,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "standardize": self.standardize,
            "exit_threshold": self.exit_threshold,
            "w_eff": [float(v) for v in w],
            "b_eff": float(self._b_eff),
            "train_metrics": self.train_metrics.to_dict() if self.train_metrics else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EarlyExitConfidenceProbe:
        if data.get("kind") != "early_exit_confidence_probe":
            raise ValueError("not an early_exit_confidence_probe payload")
        probe = cls(
            l2_reg=data["l2_reg"],
            max_iter=data["max_iter"],
            tol=data["tol"],
            standardize=data["standardize"],
            exit_threshold=data["exit_threshold"],
        )
        w = _finite_array("w_eff", data["w_eff"], ndim=1)
        b = float(data["b_eff"])
        if not math.isfinite(b):
            raise ValueError("b_eff must be finite")
        probe._w_eff = w
        probe._b_eff = b
        tm = data.get("train_metrics")
        probe.train_metrics = ProbeMetrics(**tm) if tm else None
        return probe


# ===========================================================================
# 4. Live activation suite
# ===========================================================================
def _load_subsystem(name: str, *, force_fallback: bool = False) -> ModuleType | None:
    """Lazily import ``tools.cere_intelligence.subsystems.<name>``; ``None`` -> use fallback."""
    if name not in _SUBSYSTEM_NAMES:
        raise ValueError(f"unknown subsystem {name!r}; expected one of {sorted(_SUBSYSTEM_NAMES)}")
    if force_fallback:
        return None
    try:
        return importlib.import_module(f"tools.cere_intelligence.subsystems.{name}")
    except ImportError:
        return None


@dataclass(frozen=True)
class TrajectoryClassification:
    label: str  # "recall" | "computation"
    score: float
    confidence: float
    num_layers: int
    hidden_dim: int
    early_mean_velocity: float
    late_mean_velocity: float
    late_early_velocity_ratio: float
    late_energy_fraction: float
    entropy_convergence_depth: float
    norm_stabilization_depth: float
    participation_ratio: float
    lyapunov_exponent: float | None
    used_subsystem: bool
    provenance: str


@dataclass(frozen=True)
class FunctionVectorSummary:
    task_name: str
    vector_norm: float
    d_head: int
    top_heads: tuple[tuple[int, int, float], ...]
    transfer_evaluated: bool
    zero_shot_baseline_acc: float | None
    steered_acc: float | None
    transfer_gain: float | None
    used_subsystem: bool


@dataclass(frozen=True)
class CrossModelStitchSummary:
    n_samples: int
    source_dim: int
    target_dim: int
    procrustes_mse: float
    procrustes_mean_cosine: float
    procrustes_relative_residual: float
    orthogonality_error: float
    linear_cka: float
    debiased_cka: float | None
    used_subsystem: bool


@dataclass(frozen=True)
class LocalizationSummary:
    total_units: int
    selected_unit_ids: tuple[str, ...]
    sparsity_fraction: float
    unit_importance_scores: dict[str, float]
    has_nonlinear_cross_layer_synergy: bool
    used_subsystem: bool


@dataclass(frozen=True)
class CausalAbstractionSummary:
    overall_iia: float
    per_variable_iia: dict[str, float]
    base_behavioral_agreement: float
    n_interventions: int
    is_faithful: bool
    warnings: tuple[str, ...]
    used_subsystem: bool


@dataclass
class LiveActivationSuiteReport:
    model_name: str
    trajectory: TrajectoryClassification
    function_vector: FunctionVectorSummary | None
    stitching: CrossModelStitchSummary | None
    localization: LocalizationSummary | None
    causal_abstraction: CausalAbstractionSummary | None
    used_subsystems: dict[str, bool]
    activation_sha256: str
    fingerprint_sha256: str
    fingerprint_path: str | None
    force_fallback: bool
    analyzed_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dataclasses.asdict(self))


def _sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))


def _participation_ratio(m: np.ndarray) -> float:
    lam = np.linalg.svd(m, compute_uv=False) ** 2
    denom = float(np.sum(lam**2))
    return float(np.sum(lam) ** 2 / denom) if denom > 0.0 else 0.0


def _trajectory_metrics(h: np.ndarray) -> dict[str, float]:
    """Pure-NumPy per-layer velocity / norm statistics shared by both paths."""
    ht = h[:, None, :] if h.ndim == 2 else h
    n_layers = ht.shape[0]
    norms = np.linalg.norm(ht, axis=-1)  # (L, S)
    vel = np.zeros(n_layers)
    ratio = np.zeros(n_layers)
    for l in range(1, n_layers):
        a, b = ht[l - 1], ht[l]
        na, nb = norms[l - 1], norms[l]
        ok = (na > 1e-12) & (nb > 1e-12)
        cos = np.ones(a.shape[0])
        cos[ok] = np.einsum("ij,ij->i", a[ok], b[ok]) / (na[ok] * nb[ok])
        cos[(na > 1e-12) ^ (nb > 1e-12)] = 0.0
        vel[l] = float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))
        ratio[l] = float(np.mean(np.linalg.norm(b - a, axis=-1) / (na + 1e-12)))
    mean_norm = norms.mean(axis=1)
    rel = np.abs(np.diff(mean_norm)) / (mean_norm[:-1] + 1e-12)
    stab = n_layers - 1
    for l in range(len(rel) - 1, -1, -1):
        if rel[l] < 0.02:
            stab = l
        else:
            break
    return {
        "vel": vel,  # type: ignore[dict-item]
        "ratio": ratio,  # type: ignore[dict-item]
        "norm_stab_depth": stab / (n_layers - 1),
        "pr": _participation_ratio(ht.mean(axis=1)),
    }


def _entropy_from_logits(z: np.ndarray) -> float:
    z = z - z.max()
    logp = z - np.log(np.sum(np.exp(z)))
    return float(-np.sum(np.exp(logp) * logp))


def _fallback_entropies(
    h: np.ndarray, unembed: np.ndarray | None, provided: np.ndarray | None
) -> np.ndarray:
    ht = h[:, None, :] if h.ndim == 2 else h
    n_layers = ht.shape[0]
    if provided is not None:
        return provided
    out = np.empty(n_layers)
    for l in range(n_layers):
        if unembed is not None:
            out[l] = float(np.mean([_entropy_from_logits(tok @ unembed) for tok in ht[l]]))
        else:
            vals = []
            for tok in ht[l]:
                e = tok**2
                tot = float(e.sum())
                if tot <= 0.0:
                    vals.append(0.0)
                else:
                    p = e / tot
                    p = p[p > 0]
                    vals.append(float(-np.sum(p * np.log(p))))
            out[l] = float(np.mean(vals))
    return out


def _classify_trajectory(
    h: np.ndarray,
    unembed: np.ndarray | None,
    entropies: np.ndarray | None,
    dyn: ModuleType | None,
) -> TrajectoryClassification:
    n_layers = h.shape[0]
    hidden_dim = h.shape[-1]
    m = _trajectory_metrics(h)
    if dyn is not None:
        rep = dyn.analyze_residual_trajectory(h, unembed_matrix=unembed, logit_entropies=entropies)
        diag = rep.diagnostics
        label = "recall" if rep.regime == dyn.REGIME_RECALL else "computation"
        return TrajectoryClassification(
            label=label,
            score=float(diag["iterative_score"]),
            confidence=float(rep.regime_confidence),
            num_layers=n_layers,
            hidden_dim=hidden_dim,
            early_mean_velocity=float(diag["early_mean_velocity"]),
            late_mean_velocity=float(diag["late_mean_velocity"]),
            late_early_velocity_ratio=float(diag["late_early_velocity_ratio"]),
            late_energy_fraction=float(diag["late_energy_fraction"]),
            entropy_convergence_depth=float(rep.entropy_convergence_depth),
            norm_stabilization_depth=float(m["norm_stab_depth"]),
            participation_ratio=float(m["pr"]),
            lyapunov_exponent=float(rep.lyapunov_exponent),
            used_subsystem=True,
            provenance=f"{rep.subsystem_id}#{rep.subsystem_number}",
        )
    ent = _fallback_entropies(h, unembed, entropies)
    within = np.abs(ent - ent[-1]) <= 0.05
    conv = n_layers - 1
    for l in range(n_layers - 1, -1, -1):
        if within[l]:
            conv = l
        else:
            break
    conv_depth = conv / (n_layers - 1)
    v = m["vel"][1:]  # type: ignore[index]
    r = m["ratio"][1:]  # type: ignore[index]
    n_tr = v.shape[0]
    n_early = max(1, (n_tr + 1) // 2)
    early, late = v[:n_early], (v[n_early:] if n_tr > 1 else v)
    em, lm = float(early.mean()), float(late.mean())
    ratio_ld = lm / (em + 1e-12) if em > 1e-12 else (1.0 if lm > 1e-12 else 0.0)
    e2 = r**2
    tot = float(e2.sum())
    late_frac = float(e2[n_early:].sum()) / tot if (tot > 0.0 and n_tr > 1) else (1.0 if tot > 0.0 else 0.0)
    score = (
        _sigmoid_scalar(4.0 * (min(ratio_ld, 5.0) - 0.6))
        + _sigmoid_scalar(10.0 * (conv_depth - 0.55))
        + _sigmoid_scalar(6.0 * (late_frac - 0.5))
    ) / 3.0
    return TrajectoryClassification(
        label="computation" if score >= 0.5 else "recall",
        score=float(score),
        confidence=float(min(1.0, max(0.0, abs(2.0 * score - 1.0)))),
        num_layers=n_layers,
        hidden_dim=hidden_dim,
        early_mean_velocity=em,
        late_mean_velocity=lm,
        late_early_velocity_ratio=float(ratio_ld),
        late_energy_fraction=late_frac,
        entropy_convergence_depth=float(conv_depth),
        norm_stabilization_depth=float(m["norm_stab_depth"]),
        participation_ratio=float(m["pr"]),
        lyapunov_exponent=None,
        used_subsystem=False,
        provenance="numpy_fallback",
    )


def _function_vector(
    few: np.ndarray,
    zero: np.ndarray,
    task_name: str,
    top_k: int,
    readout_fn: Callable[[np.ndarray], Any] | None,
    zs_states: np.ndarray | None,
    zs_targets: Sequence[Any] | None,
    lrn: ModuleType | None,
) -> FunctionVectorSummary:
    if few.ndim != 4 or few.shape != zero.shape:
        raise ValueError(f"few_shot_acts/zero_shot_acts must share a 4-D shape (N, layers, heads, d_head); got {few.shape} vs {zero.shape}")
    n_layers, n_heads, d_head = few.shape[1:]
    k = _int_ge("fv_top_k", top_k, 1)
    k = min(k, n_layers * n_heads)
    want_eval = readout_fn is not None and zs_states is not None and zs_targets is not None
    if lrn is not None:
        ext = lrn.FunctionVectorExtractor()
        asset = ext.extract(task_name, few, zero, top_k=k)
        base = steered = gain = None
        if want_eval:
            ev = ext.evaluate_transfer(asset, zs_states, np.asarray(zs_targets), readout_fn)
            base, steered, gain = ev.zero_shot_accuracy, ev.steered_accuracy, ev.zero_shot_transfer_lift
        return FunctionVectorSummary(
            task_name=task_name,
            vector_norm=float(asset.norm),
            d_head=int(asset.d_head),
            top_heads=tuple((int(h.layer), int(h.head), float(h.indirect_effect)) for h in asset.top_heads),
            transfer_evaluated=want_eval,
            zero_shot_baseline_acc=None if base is None else float(base),
            steered_acc=None if steered is None else float(steered),
            transfer_gain=None if gain is None else float(gain),
            used_subsystem=True,
        )
    delta = few - zero
    mean_d = delta.mean(axis=0)  # (layers, heads, d_head)
    scores = []
    for l in range(n_layers):
        for hd in range(n_heads):
            scores.append((float(np.linalg.norm(mean_d[l, hd])), l, hd))
    scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    top = scores[:k]
    wsum = sum(s for s, _, _ in top)
    if wsum > 0.0:
        vec = sum(s * mean_d[l, hd] for s, l, hd in top) / wsum
    else:
        vec = np.mean([mean_d[l, hd] for _, l, hd in top], axis=0)
    base = steered = gain = None
    if want_eval:
        states = _finite_array("fv_zero_shot_states", zs_states, ndim=2)
        targets = np.asarray(zs_targets)
        if targets.ndim != 1 or targets.shape[0] != states.shape[0]:
            raise ValueError("fv_zero_shot_targets must be 1-D with one target per state")
        base = float(np.mean(np.asarray(readout_fn(states)) == targets))  # type: ignore[misc]
        steered = float(np.mean(np.asarray(readout_fn(states + vec)) == targets))  # type: ignore[misc]
        gain = steered - base
    return FunctionVectorSummary(
        task_name=task_name,
        vector_norm=float(np.linalg.norm(vec)),
        d_head=int(d_head),
        top_heads=tuple((l, hd, s) for s, l, hd in top),
        transfer_evaluated=want_eval,
        zero_shot_baseline_acc=base,
        steered_acc=steered,
        transfer_gain=gain,
        used_subsystem=False,
    )


def _np_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    na, nb = np.linalg.norm(a.T @ a, "fro"), np.linalg.norm(b.T @ b, "fro")
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, np.linalg.norm(b.T @ a, "fro") ** 2 / (na * nb))))


def _np_debiased_cka(x: np.ndarray, y: np.ndarray) -> float:
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    n = a.shape[0]

    def hsic(k: np.ndarray, l: np.ndarray) -> float:
        k, l = k.copy(), l.copy()
        np.fill_diagonal(k, 0.0)
        np.fill_diagonal(l, 0.0)
        o = np.ones(n)
        return (
            float(np.sum(k * l))
            + float(o @ k @ o) * float(o @ l @ o) / ((n - 1) * (n - 2))
            - 2.0 / (n - 2) * float(o @ k @ l @ o)
        ) / (n * (n - 3))

    ka, kb = a @ a.T, b @ b.T
    haa, hbb = hsic(ka, ka), hsic(kb, kb)
    if haa <= 1e-12 or hbb <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, hsic(ka, kb) / math.sqrt(haa * hbb))))


def _stitch(src: np.ndarray, tgt: np.ndarray, rep: ModuleType | None) -> CrossModelStitchSummary:
    if src.ndim != 2 or tgt.ndim != 2 or src.shape[0] != tgt.shape[0] or src.shape[0] < 2:
        raise ValueError(f"source/target acts must be 2-D with equal rows >= 2; got {src.shape} vs {tgt.shape}")
    n, ds = src.shape
    dt = tgt.shape[1]
    yc_norm = float(np.linalg.norm(tgt - tgt.mean(axis=0)))
    if rep is not None:
        al = rep.fit_procrustes_alignment(src, tgt)
        pred = al.transform(src)
        mse, cos, orth = float(al.reconstruction_mse), float(al.mean_cosine), float(al.orthogonality_error)
        cka = float(rep.linear_cka(src, tgt))
        deb = float(rep.linear_cka(src, tgt, debiased=True)) if n >= 4 else None
    else:
        d = max(ds, dt)
        mx, my = src.mean(axis=0), tgt.mean(axis=0)
        xc = np.hstack([src - mx, np.zeros((n, d - ds))])
        yc = np.hstack([tgt - my, np.zeros((n, d - dt))])
        u, _s, vt = np.linalg.svd(xc.T @ yc, full_matrices=True)
        rot = u @ vt
        pred = (xc @ rot)[:, :dt] + my
        mse = float(np.mean((pred - tgt) ** 2))
        na, nb = np.linalg.norm(pred, axis=1), np.linalg.norm(tgt, axis=1)
        dots = np.einsum("ij,ij->i", pred, tgt)
        cosv = np.divide(dots, na * nb, out=np.zeros_like(dots), where=(na * nb) > 1e-12)
        cos = float(np.mean(np.clip(cosv, -1.0, 1.0)))
        orth = float(np.linalg.norm(rot.T @ rot - np.eye(d), "fro"))
        cka = _np_linear_cka(src, tgt)
        deb = _np_debiased_cka(src, tgt) if n >= 4 else None
    rel = float(np.linalg.norm(pred - tgt) / yc_norm) if yc_norm > 1e-12 else 0.0
    return CrossModelStitchSummary(
        n_samples=n,
        source_dim=ds,
        target_dim=dt,
        procrustes_mse=mse,
        procrustes_mean_cosine=cos,
        procrustes_relative_residual=rel,
        orthogonality_error=orth,
        linear_cka=cka,
        debiased_cka=deb,
        used_subsystem=rep is not None,
    )


def _localize(units: Sequence[Any], effects: Mapping[str, float], loc: ModuleType | None) -> LocalizationSummary:
    if len(units) == 0:
        raise ValueError("localization_units must be non-empty")
    if loc is not None:
        r = loc.analyze_sparse_intervention(units, effects, top_fraction=LOCALIZATION_TOP_FRACTION)
        return LocalizationSummary(
            total_units=int(r.total_units),
            selected_unit_ids=tuple(r.selected_unit_ids),
            sparsity_fraction=float(r.sparsity_fraction),
            unit_importance_scores={k: float(v) for k, v in r.unit_importance_scores.items()},
            has_nonlinear_cross_layer_synergy=bool(r.has_nonlinear_cross_layer_synergy),
            used_subsystem=True,
        )
    ids = [str(getattr(u, "unit_id", u)) for u in units]
    for i in ids:
        if i not in effects or not math.isfinite(float(effects[i])):
            raise ValueError(f"localization_effects missing/non-finite for unit {i!r}")
    ranked = sorted(ids, key=lambda i: (-abs(float(effects[i])), i))
    n_sel = max(1, math.ceil(len(ids) * LOCALIZATION_TOP_FRACTION))
    sel = ranked[:n_sel]
    return LocalizationSummary(
        total_units=len(ids),
        selected_unit_ids=tuple(sel),
        sparsity_fraction=len(sel) / len(ids),
        unit_importance_scores={i: float(effects[i]) for i in sel},
        has_nonlinear_cross_layer_synergy=False,
        used_subsystem=False,
    )


def _causal_abstraction(spec: Mapping[str, Any], dec: ModuleType | None) -> CausalAbstractionSummary:
    required = ("high_level_vars_fn", "high_level_output_fn", "low_level_run_fn", "alignment", "input_pairs")
    missing = [k for k in required if k not in spec]
    if missing:
        raise ValueError(f"decompile_spec missing keys: {missing}")
    thr = float(spec.get("faithfulness_threshold", 0.9))
    if dec is not None:
        r = dec.evaluate_causal_abstraction(
            spec["high_level_vars_fn"],
            spec["high_level_output_fn"],
            spec["low_level_run_fn"],
            dict(spec["alignment"]),
            list(spec["input_pairs"]),
            output_eq=spec.get("output_eq"),
            faithfulness_threshold=thr,
        )
        return CausalAbstractionSummary(
            overall_iia=float(r.overall_iia),
            per_variable_iia={k: float(v) for k, v in r.per_variable_iia.items()},
            base_behavioral_agreement=float(r.base_behavioral_agreement),
            n_interventions=int(r.n_interventions),
            is_faithful=bool(r.is_faithful),
            warnings=tuple(r.warnings),
            used_subsystem=True,
        )
    eq = spec.get("output_eq") or (lambda a, b: bool(a == b))
    pairs, align = list(spec["input_pairs"]), dict(spec["alignment"])
    if not pairs or not align:
        return CausalAbstractionSummary(0.0, {}, 0.0, 0, False, ("empty input_pairs/alignment (fail-closed)",), False)
    hl_vars, hl_out, ll_run = spec["high_level_vars_fn"], spec["high_level_output_fn"], spec["low_level_run_fn"]
    warns: list[str] = []
    hits = {v: 0 for v in align}
    tot = {v: 0 for v in align}
    agree = 0
    for base, _ in pairs:
        try:
            agree += int(eq(ll_run(base, None)[0], hl_out(base, None)))
        except Exception as exc:  # noqa: BLE001
            warns.append(f"base evaluation raised {type(exc).__name__}")
    for base, source in pairs:
        try:
            src_acts = ll_run(source, None)[1]
            src_vars = hl_vars(source)
        except Exception as exc:  # noqa: BLE001
            warns.append(f"source evaluation raised {type(exc).__name__}")
            for v in align:
                tot[v] += 1
            continue
        for var, site in align.items():
            tot[var] += 1
            try:
                exp = hl_out(base, {var: src_vars[var]})
                obs, _ = ll_run(base, {site: src_acts[site]})
                hits[var] += int(bool(eq(obs, exp)))
            except Exception as exc:  # noqa: BLE001
                warns.append(f"{type(exc).__name__}: {exc}")
    n_int = sum(tot.values())
    overall = sum(hits.values()) / n_int if n_int else 0.0
    base_agree = agree / len(pairs)
    return CausalAbstractionSummary(
        overall_iia=overall,
        per_variable_iia={v: (hits[v] / tot[v] if tot[v] else 0.0) for v in align},
        base_behavioral_agreement=base_agree,
        n_interventions=n_int,
        is_faithful=bool(n_int > 0 and overall >= thr and base_agree >= thr),
        warnings=tuple(dict.fromkeys(warns)),
        used_subsystem=False,
    )


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return safe or "model"


def analyze_live_activation_suite(
    hidden_states: np.ndarray,
    *,
    model_name: str = "cere-dev-model",
    unembed_matrix: np.ndarray | None = None,
    logit_entropies: Sequence[float] | None = None,
    few_shot_acts: np.ndarray | None = None,
    zero_shot_acts: np.ndarray | None = None,
    fv_task_name: str = "live_task",
    fv_top_k: int = 5,
    fv_readout_fn: Callable[[np.ndarray], Any] | None = None,
    fv_zero_shot_states: np.ndarray | None = None,
    fv_zero_shot_targets: Sequence[Any] | None = None,
    source_model_acts: np.ndarray | None = None,
    target_model_acts: np.ndarray | None = None,
    localization_units: Sequence[Any] | None = None,
    localization_effects: Mapping[str, float] | None = None,
    decompile_spec: Mapping[str, Any] | None = None,
    fingerprint_dir: Path | str | None = None,
    save_fingerprint: bool = False,
    force_fallback: bool = False,
) -> LiveActivationSuiteReport:
    """Run the live residual-dynamics / function-vector / stitching / localization / abstraction suite."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    h = _finite_array("hidden_states", hidden_states, ndim=(2, 3))
    if h.shape[0] < 2:
        raise ValueError("hidden_states needs at least 2 layers")
    unembed = None
    if unembed_matrix is not None:
        unembed = _finite_array("unembed_matrix", unembed_matrix, ndim=2)
        if unembed.shape[0] != h.shape[-1]:
            raise ValueError(f"unembed_matrix must have shape ({h.shape[-1]}, V); got {unembed.shape}")
    ents = None
    if logit_entropies is not None:
        ents = _finite_array("logit_entropies", logit_entropies, ndim=1)
        if ents.shape[0] != h.shape[0] or np.any(ents < 0.0):
            raise ValueError(f"logit_entropies must be non-negative with length {h.shape[0]}")
    if (few_shot_acts is None) != (zero_shot_acts is None):
        raise ValueError("few_shot_acts and zero_shot_acts must be provided together")
    if (source_model_acts is None) != (target_model_acts is None):
        raise ValueError("source_model_acts and target_model_acts must be provided together")
    if (localization_units is None) != (localization_effects is None):
        raise ValueError("localization_units and localization_effects must be provided together")

    digest = hashlib.sha256()
    _array_digest(digest, "hidden_states", h)
    used: dict[str, bool] = {}

    traj = _classify_trajectory(h, unembed, ents, _load_subsystem("dynamics", force_fallback=force_fallback))
    used["dynamics"] = traj.used_subsystem

    fv = None
    if few_shot_acts is not None and zero_shot_acts is not None:
        few = _finite_array("few_shot_acts", few_shot_acts, ndim=4)
        zero = _finite_array("zero_shot_acts", zero_shot_acts, ndim=4)
        _array_digest(digest, "few_shot_acts", few)
        _array_digest(digest, "zero_shot_acts", zero)
        zs = None if fv_zero_shot_states is None else _finite_array("fv_zero_shot_states", fv_zero_shot_states, ndim=2)
        fv = _function_vector(
            few, zero, fv_task_name, fv_top_k, fv_readout_fn, zs, fv_zero_shot_targets,
            _load_subsystem("learning", force_fallback=force_fallback),
        )
        used["learning"] = fv.used_subsystem

    stitch = None
    if source_model_acts is not None and target_model_acts is not None:
        src = _finite_array("source_model_acts", source_model_acts, ndim=2)
        tgt = _finite_array("target_model_acts", target_model_acts, ndim=2)
        _array_digest(digest, "source_model_acts", src)
        _array_digest(digest, "target_model_acts", tgt)
        stitch = _stitch(src, tgt, _load_subsystem("representation", force_fallback=force_fallback))
        used["representation"] = stitch.used_subsystem

    loc = None
    if localization_units is not None and localization_effects is not None:
        loc = _localize(localization_units, localization_effects, _load_subsystem("localization", force_fallback=force_fallback))
        used["localization"] = loc.used_subsystem

    ca = None
    if decompile_spec is not None:
        ca = _causal_abstraction(decompile_spec, _load_subsystem("decompile", force_fallback=force_fallback))
        used["decompile"] = ca.used_subsystem

    body = {
        "model_name": model_name,
        "trajectory": traj,
        "function_vector": fv,
        "stitching": stitch,
        "localization": loc,
        "causal_abstraction": ca,
        "used_subsystems": used,
        "activation_sha256": digest.hexdigest(),
        "force_fallback": bool(force_fallback),
    }
    fp = _sha256_hex(_canonical_json(body).encode("utf-8"))
    report = LiveActivationSuiteReport(
        model_name=model_name,
        trajectory=traj,
        function_vector=fv,
        stitching=stitch,
        localization=loc,
        causal_abstraction=ca,
        used_subsystems=used,
        activation_sha256=digest.hexdigest(),
        fingerprint_sha256=fp,
        fingerprint_path=None,
        force_fallback=bool(force_fallback),
        analyzed_at_et=now_et_iso(),
    )
    if save_fingerprint:
        out_dir = DEFAULT_FINGERPRINT_DIR if fingerprint_dir is None else Path(fingerprint_dir)
        path = out_dir / f"{_safe_name(model_name)}_{fp[:12]}.json"
        report.fingerprint_path = str(path)
        _atomic_write_bytes(path, (json.dumps(report.to_dict(), sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return report
