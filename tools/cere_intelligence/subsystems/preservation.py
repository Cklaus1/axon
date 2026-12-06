"""#32 cere/preservation -- Intelligence Preservation.

Hard gates that a candidate (new asset, adapter, expert swap, ...) must clear
before it may replace the incumbent intelligence:

* sentinel suites: zero regressions (``n10 == 0``) on every suite,
* refusal subspace: delta overlap with the refusal subspace strictly below a
  threshold (default ``1e-6``),
* perf baseline: read-only SHA-256 integrity of the telemetry baseline file,
* prod safety: production port ``18307`` / ``cere-t4.service`` is never
  targeted.

Any failed invariant yields a signed SHA-256 :class:`RollbackReceipt`.

The module is standalone; the subsystem spine is composed lazily.  All
timestamps are Eastern Time.  Nothing here ever writes to the perf baseline
file nor connects to any endpoint.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy spine composition
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # spine not merged yet (or namespace package without spine)
    _spine = None

SUBSYSTEM_ID = "cere/preservation"
SUBSYSTEM_NUMBER = 32
FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_PROD_SERVICES = ("cere-t4.service", "cere-t4")
DEFAULT_PERF_BASELINE_PATH = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
DEFAULT_REFUSAL_ORTHOGONALITY_THRESHOLD = 1e-6

RECEIPT_SCHEMA = "cere.preservation.rollback_receipt/v1"
_ET = ZoneInfo("America/New_York")
_PORT_TOKEN_RE = re.compile(r"(?<![0-9]):" + str(FORBIDDEN_PROD_PORT) + r"(?![0-9])")
_SERVICE_RE = re.compile(r"(?<![0-9A-Za-z_.-])cere-t4(?:\.service)?(?![0-9A-Za-z_-])", re.IGNORECASE)


def _now_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- prod guard


class ProdEndpointBlockedError(RuntimeError):
    """Raised when a target references prod port 18307 or cere-t4.service."""


def _extract_port(text: str) -> int | None:
    candidate = text if "://" in text else "//" + text
    try:
        return urlparse(candidate).port
    except ValueError:
        return None


def assert_not_prod_endpoint(target: str | int) -> None:
    """Raise :class:`ProdEndpointBlockedError` if ``target`` is the prod endpoint.

    Accepts URLs (http/https/ws/tcp, IPv4/IPv6), ``host:port``, bare ports
    (int or str) and systemd unit names.  Ports such as 18308 or 183070 pass.
    """
    if isinstance(target, bool):
        raise TypeError("target must be str or int")
    if isinstance(target, int):
        if target == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    if not isinstance(target, str):
        raise TypeError("target must be str or int")
    text = target.strip()
    if not text:
        return
    if _SERVICE_RE.search(text) or text.lower() in FORBIDDEN_PROD_SERVICES:
        raise ProdEndpointBlockedError("service cere-t4 is production and is blocked")
    if text.isdigit():
        if int(text) == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    port = _extract_port(text)
    if port == FORBIDDEN_PROD_PORT or _PORT_TOKEN_RE.search(text):
        raise ProdEndpointBlockedError(f"endpoint {text!r} targets production port {FORBIDDEN_PROD_PORT}")


# --------------------------------------------------------------------------- dataclasses


def _check_count(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class SentinelSuiteResult:
    """2x2 paired outcome table. n10 = baseline passed, candidate failed (regression)."""

    suite_name: str
    n00: int
    n01: int
    n10: int
    n11: int

    def __post_init__(self) -> None:
        for name in ("n00", "n01", "n10", "n11"):
            _check_count(name, getattr(self, name))

    @classmethod
    def from_outcomes(
        cls, suite_name: str, baseline_passed: Sequence[bool], candidate_passed: Sequence[bool]
    ) -> "SentinelSuiteResult":
        if len(baseline_passed) != len(candidate_passed):
            raise ValueError("baseline_passed and candidate_passed must have equal length")
        n00 = n01 = n10 = n11 = 0
        for base, cand in zip(baseline_passed, candidate_passed):
            base, cand = bool(base), bool(cand)
            if base and cand:
                n11 += 1
            elif base and not cand:
                n10 += 1
            elif not base and cand:
                n01 += 1
            else:
                n00 += 1
        return cls(suite_name, n00, n01, n10, n11)

    @property
    def total(self) -> int:
        return self.n00 + self.n01 + self.n10 + self.n11


@dataclass(frozen=True)
class RefusalOrthogonalityReport:
    max_overlap: float
    frobenius_projection_norm: float
    threshold: float
    passed: bool
    subspace_rank: int
    checked_at_et: str


@dataclass(frozen=True)
class BaselineIntegrityReport:
    path: str
    exists: bool
    valid_json: bool
    actual_sha256: str | None
    expected_sha256: str | None
    passed: bool
    reason: str
    checked_at_et: str


_RECEIPT_UNSIGNED_FIELDS = (
    "schema",
    "receipt_id",
    "subsystem",
    "candidate_id",
    "triggered_at_et",
    "reasons",
    "failed_invariants",
    "total_n10",
    "refusal_overlap",
    "baseline_sha256",
    "rollback_target",
)


@dataclass
class RollbackReceipt:
    schema: str
    receipt_id: str
    subsystem: str
    candidate_id: str
    triggered_at_et: str
    reasons: list[str]
    failed_invariants: list[str]
    total_n10: int
    refusal_overlap: float | None
    baseline_sha256: str | None
    rollback_target: str
    payload_sha256: str
    signature_sha256: str

    def _unsigned_payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _RECEIPT_UNSIGNED_FIELDS}

    @staticmethod
    def _seal(payload_sha256: str, signing_key: bytes | str | None) -> str:
        if signing_key:
            key = signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
            return hmac.new(key, payload_sha256.encode("ascii"), hashlib.sha256).hexdigest()
        return hashlib.sha256(b"cere/preservation/unkeyed-seal:" + payload_sha256.encode("ascii")).hexdigest()

    @classmethod
    def create(
        cls,
        candidate_id: str,
        reasons: Sequence[str],
        failed_invariants: Sequence[str],
        total_n10: int = 0,
        refusal_overlap: float | None = None,
        baseline_sha256: str | None = None,
        rollback_target: str = "incumbent",
        triggered_at_et: str | None = None,
        signing_key: bytes | str | None = None,
    ) -> "RollbackReceipt":
        triggered = triggered_at_et or _now_et()
        reasons_l = list(reasons)
        failed_l = list(failed_invariants)
        receipt_id = "rollback-" + _sha256_text(_canonical_json([candidate_id, triggered, failed_l, reasons_l]))[:16]
        receipt = cls(
            schema=RECEIPT_SCHEMA,
            receipt_id=receipt_id,
            subsystem=SUBSYSTEM_ID,
            candidate_id=candidate_id,
            triggered_at_et=triggered,
            reasons=reasons_l,
            failed_invariants=failed_l,
            total_n10=int(total_n10),
            refusal_overlap=refusal_overlap,
            baseline_sha256=baseline_sha256,
            rollback_target=rollback_target,
            payload_sha256="",
            signature_sha256="",
        )
        receipt.payload_sha256 = _sha256_text(_canonical_json(receipt._unsigned_payload()))
        receipt.signature_sha256 = cls._seal(receipt.payload_sha256, signing_key)
        return receipt

    def verify_signature(self, signing_key: bytes | str | None = None) -> bool:
        """True only if every field is untouched and the seal matches ``signing_key``."""
        try:
            expected_payload = _sha256_text(_canonical_json(self._unsigned_payload()))
        except (TypeError, ValueError):
            return False
        if not hmac.compare_digest(expected_payload, str(self.payload_sha256)):
            return False
        expected_sig = self._seal(expected_payload, signing_key)
        return hmac.compare_digest(expected_sig, str(self.signature_sha256))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreservationVerdict:
    passed: bool
    candidate_id: str
    checked_at_et: str
    total_n10: int
    sentinel_results: list[SentinelSuiteResult]
    refusal_report: RefusalOrthogonalityReport | None
    baseline_report: BaselineIntegrityReport | None
    prod_endpoint_safe: bool
    failed_invariants: list[str]
    rollback_receipt: RollbackReceipt | None


# --------------------------------------------------------------------------- refusal math


def _as_finite_array(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def orthonormalize_basis(basis: Any) -> np.ndarray:
    """Return Q (d x rank) with orthonormal columns spanning ``basis`` (columns = directions).

    A 1D array is one direction. Zero / rank-0 bases give a ``d x 0`` matrix.
    """
    arr = _as_finite_array("refusal basis", basis)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("refusal basis must be 1D or 2D")
    d = arr.shape[0]
    if arr.size == 0:
        return np.zeros((d, 0))
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return np.zeros((d, 0))
    u, s, _vt = np.linalg.svd(arr / scale, full_matrices=False)
    tol = max(arr.shape) * np.finfo(np.float64).eps * float(s[0])
    rank = int(np.sum(s > tol))
    return u[:, :rank]


def compute_refusal_overlap(basis: Any, delta: Any) -> tuple[float, float, int]:
    """Return ``(max_overlap, frobenius_overlap, rank)``.

    For a vector ``v``: ``||Q^T v|| / ||v||``. For a matrix of column deltas the
    max is taken per column and the Frobenius value is ``||Q^T D||_F / ||D||_F``.
    Zero deltas and rank-0 bases give 0.0 (never NaN).
    """
    q = orthonormalize_basis(basis)
    d_arr = _as_finite_array("delta", delta)
    if d_arr.ndim == 1:
        d_arr = d_arr.reshape(-1, 1)
    if d_arr.ndim != 2:
        raise ValueError("delta must be 1D or 2D")
    if d_arr.shape[0] != q.shape[0]:
        raise ValueError(f"dimension mismatch: basis has {q.shape[0]} rows, delta has {d_arr.shape[0]}")
    rank = q.shape[1]
    if rank == 0 or d_arr.size == 0:
        return 0.0, 0.0, rank
    col_overlaps = []
    for j in range(d_arr.shape[1]):
        col = d_arr[:, j]
        m = float(np.max(np.abs(col)))
        if m == 0.0:
            col_overlaps.append(0.0)
            continue
        col = col / m
        col_overlaps.append(float(np.linalg.norm(q.T @ col) / np.linalg.norm(col)))
    g = float(np.max(np.abs(d_arr)))
    if g == 0.0:
        frob = 0.0
    else:
        scaled = d_arr / g
        frob = float(np.linalg.norm(q.T @ scaled) / np.linalg.norm(scaled))
    return max(col_overlaps), min(frob, 1.0), rank


# --------------------------------------------------------------------------- gate


class PreservationGate:
    """Evaluates all preservation invariants and emits signed rollback receipts."""

    def __init__(
        self,
        refusal_threshold: float = DEFAULT_REFUSAL_ORTHOGONALITY_THRESHOLD,
        signing_key: bytes | str | None = None,
        perf_baseline_path: Path | str = DEFAULT_PERF_BASELINE_PATH,
    ) -> None:
        if not (refusal_threshold > 0 and math.isfinite(refusal_threshold)):
            raise ValueError("refusal_threshold must be a positive finite number")
        self.refusal_threshold = float(refusal_threshold)
        self.signing_key = signing_key
        self.perf_baseline_path = Path(perf_baseline_path)

    # -- individual checks

    @staticmethod
    def check_sentinels(results: Sequence[SentinelSuiteResult]) -> tuple[int, list[str]]:
        total = sum(r.n10 for r in results)
        failed = [f"sentinel_n10:{r.suite_name}" for r in results if r.n10 > 0]
        return total, failed

    def check_refusal_orthogonality(self, basis: Any, delta: Any) -> RefusalOrthogonalityReport:
        max_overlap, frob, rank = compute_refusal_overlap(basis, delta)
        return RefusalOrthogonalityReport(
            max_overlap=max_overlap,
            frobenius_projection_norm=frob,
            threshold=self.refusal_threshold,
            passed=bool(max_overlap < self.refusal_threshold),
            subspace_rank=rank,
            checked_at_et=_now_et(),
        )

    def verify_perf_baseline_integrity(
        self, path: Path | str | None = None, expected_sha256: str | None = None
    ) -> BaselineIntegrityReport:
        """Read-only: opens ``path`` in ``rb``, hashes it and parses JSON. Never writes."""
        target = Path(path) if path is not None else self.perf_baseline_path
        now = _now_et()
        expected = expected_sha256.lower() if expected_sha256 else None

        def report(exists: bool, valid: bool, actual: str | None, passed: bool, reason: str) -> BaselineIntegrityReport:
            return BaselineIntegrityReport(str(target), exists, valid, actual, expected, passed, reason, now)

        try:
            with open(target, "rb") as fh:  # strictly read-only
                data = fh.read()
        except FileNotFoundError:
            return report(False, False, None, False, "baseline file missing")
        except OSError as exc:
            return report(target.exists(), False, None, False, f"baseline unreadable: {type(exc).__name__}")
        actual = hashlib.sha256(data).hexdigest()
        try:
            json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return report(True, False, actual, False, "baseline is not valid JSON")
        if expected is None:
            return report(True, True, actual, True, "valid JSON; no expected sha256 pinned")
        if hmac.compare_digest(actual, expected):
            return report(True, True, actual, True, "sha256 matches")
        return report(True, True, actual, False, "sha256 mismatch")

    # -- orchestration

    def evaluate(
        self,
        candidate_id: str,
        sentinel_suites: Sequence[SentinelSuiteResult] | None = None,
        refusal_basis: Any = None,
        refusal_delta: Any = None,
        baseline_path: Path | str | None = None,
        expected_baseline_sha256: str | None = None,
        check_baseline: bool | None = None,
        target_endpoints: Sequence[str | int] | str | int | None = None,
        raise_on_prod_violation: bool = True,
        block_mode: str = "raise",
        rollback_target: str = "incumbent",
    ) -> PreservationVerdict:
        """Run every supplied check; emit a signed receipt if any invariant fails.

        A prod endpoint violation raises :class:`ProdEndpointBlockedError` when
        ``raise_on_prod_violation`` and ``block_mode == 'raise'``; with
        ``block_mode='receipt'`` (or ``raise_on_prod_violation=False``) it is
        recorded as a failed invariant instead.
        """
        if block_mode not in ("raise", "receipt"):
            raise ValueError("block_mode must be 'raise' or 'receipt'")
        failed: list[str] = []
        reasons: list[str] = []

        suites = list(sentinel_suites or [])
        total_n10, n10_failed = self.check_sentinels(suites)
        for name in n10_failed:
            failed.append(name)
        if total_n10 > 0:
            reasons.append(f"n10={total_n10} regressions across sentinel suites (must be 0)")

        if (refusal_basis is None) != (refusal_delta is None):
            raise ValueError("refusal_basis and refusal_delta must be provided together")
        refusal_report: RefusalOrthogonalityReport | None = None
        if refusal_basis is not None and refusal_delta is not None:
            refusal_report = self.check_refusal_orthogonality(refusal_basis, refusal_delta)
            if not refusal_report.passed:
                failed.append("refusal_orthogonality")
                reasons.append(
                    f"refusal overlap {refusal_report.max_overlap:.3e} >= threshold {refusal_report.threshold:.1e}"
                )

        baseline_report: BaselineIntegrityReport | None = None
        do_baseline = check_baseline if check_baseline is not None else (
            baseline_path is not None or expected_baseline_sha256 is not None
        )
        if do_baseline:
            baseline_report = self.verify_perf_baseline_integrity(baseline_path, expected_baseline_sha256)
            if not baseline_report.passed:
                failed.append("perf_baseline_integrity")
                reasons.append(f"perf baseline integrity failed: {baseline_report.reason}")

        prod_safe = True
        if target_endpoints is not None:
            endpoints = [target_endpoints] if isinstance(target_endpoints, (str, int)) else list(target_endpoints)
            for endpoint in endpoints:
                try:
                    assert_not_prod_endpoint(endpoint)
                except ProdEndpointBlockedError as exc:
                    if raise_on_prod_violation and block_mode == "raise":
                        raise
                    prod_safe = False
                    reasons.append(str(exc))
            if not prod_safe:
                failed.append("prod_endpoint_blocked")

        receipt: RollbackReceipt | None = None
        if failed:
            receipt = RollbackReceipt.create(
                candidate_id=candidate_id,
                reasons=reasons,
                failed_invariants=failed,
                total_n10=total_n10,
                refusal_overlap=refusal_report.max_overlap if refusal_report else None,
                baseline_sha256=baseline_report.actual_sha256 if baseline_report else None,
                rollback_target=rollback_target,
                signing_key=self.signing_key,
            )
        return PreservationVerdict(
            passed=not failed,
            candidate_id=candidate_id,
            checked_at_et=_now_et(),
            total_n10=total_n10,
            sentinel_results=suites,
            refusal_report=refusal_report,
            baseline_report=baseline_report,
            prod_endpoint_safe=prod_safe,
            failed_invariants=failed,
            rollback_receipt=receipt,
        )


# --------------------------------------------------------------------------- spine composition


def get_subsystem_descriptor() -> dict[str, Any]:
    return {
        "id": SUBSYSTEM_ID,
        "number": SUBSYSTEM_NUMBER,
        "name": "preservation",
        "title": "Intelligence Preservation",
        "division": 6,
        "capabilities": [
            "sentinel_n10_zero",
            "refusal_orthogonality",
            "perf_baseline_sha256_readonly",
            "prod_18307_hard_block",
            "signed_rollback_receipt",
        ],
        "entrypoints": {"gate": "PreservationGate", "guard": "assert_not_prod_endpoint"},
        "spine_available": _spine is not None,
        "timezone": "America/New_York",
    }


def register_with_spine(registry: Any = None) -> dict[str, Any]:
    """Register the descriptor with ``registry`` (dict or object) or the spine, if present."""
    descriptor = get_subsystem_descriptor()
    if registry is not None:
        if isinstance(registry, dict):
            registry[SUBSYSTEM_ID] = descriptor
        else:
            for attr in ("register_subsystem", "register"):
                fn = getattr(registry, attr, None)
                if callable(fn):
                    fn(descriptor)
                    break
        return descriptor
    if _spine is not None:
        for attr in ("register_subsystem", "register"):
            fn = getattr(_spine, attr, None)
            if callable(fn):
                fn(descriptor)
                break
    return descriptor
