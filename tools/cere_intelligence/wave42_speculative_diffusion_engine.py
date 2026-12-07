#!/usr/bin/env python3
"""Wave 42: speculative diffusion decoding engine (offline, deterministic, additive).

Components
----------
1. :class:`SpeculativeDiffusionVerifier`  exact lossless speculative rejection sampling
   (Leviathan et al. 2023 / Chen et al. 2023) over a parallel-drafted diffusion block, plus
   :func:`verify_exact_ar_distribution_parity` (Monte-Carlo proof helper) and
   :func:`compute_speedup_metrics`.
2. :class:`SurgicalRemaskEngine`  verifier-diagnostic driven minimal re-masking with
   frozen-token immutability and a hard cap of 4 rounds; plus offline Python / JSON verifiers.
3. :class:`ConfidenceGatedHybridDecoder`  per-token confidence routing between parallel accept,
   one more diffusion step, and exact AR verification (accepts ``H11`` ``dfly``
   ``confidence_head`` and ``Wave 32`` ``EarlyExitConfidenceProbe`` score arrays).
4. :class:`DualModeEditSwapAnalyzer`  classifies whether one resident model can serve both the
   AR verifier and the diffusion drafter through a 24.5 us EditSwap weight swap.

Safety invariants
-----------------
* Production port ``18307`` and ``cere-t4`` / ``cere-t4.service`` are hard-blocked by
  :func:`assert_not_prod_endpoint`; nothing here opens a socket.
* Every rendered timestamp is Eastern Time (``America/New_York``); naive datetimes are refused.
* Pure standard library + NumPy; every random draw comes from an explicitly seeded generator.
* The built-in Python verifier is a best-effort offline sandbox (AST screen, whitelisted
  builtins, line-step budget).  It is NOT a security boundary; do not feed it hostile code.

Usage::

    python3 -m tools.cere_intelligence.wave42_speculative_diffusion_engine --demo --json
    python3 tools/cere_intelligence/wave42_speculative_diffusion_engine.py --self-test --json
"""

from __future__ import annotations

import argparse
import ast
import bisect
import dataclasses
import enum
import hashlib
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

WAVE = 42
SCHEMA = "wave42.speculative_diffusion.v1"

__all__ = [
    "WAVE", "SCHEMA", "ET", "EDITSWAP_LATENCY_US", "FORBIDDEN_PROD_PORT",
    "ProdEndpointBlockedError", "FrozenTokenViolationError", "assert_not_prod_endpoint",
    "SpeculativeEndpointConfig", "now_et_str", "now_et_iso",
    "SpeculativeStepResult", "DistributionParityReport", "SpeedupMetrics",
    "SpeculativeDiffusionVerifier", "verify_exact_ar_distribution_parity", "compute_speedup_metrics",
    "VerifierDiagnostic", "VerificationOutcome", "RemaskPlan", "SurgicalRepairResult",
    "SurgicalRemaskEngine", "tokenize_text", "verify_python_code", "verify_json_document",
    "make_python_verifier_fn", "make_json_verifier_fn", "OracleInpainter",
    "assert_frozen_tokens_unchanged",
    "HybridRoutingResult", "ConfidenceGatedHybridDecoder",
    "EditSwapRegime", "LayerWeightDiffStats", "EditSwapFeasibilityReport",
    "DualModeEditSwapAnalyzer", "build_gemma26b_editswap_profile",
    "compute_receipt_sha256", "verify_receipt", "run_demo", "run_self_test", "main",
]

# --------------------------------------------------------------------------------------
# Eastern-Time helpers
# --------------------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")


def _to_et(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(ET)
    if not isinstance(now, datetime):
        raise TypeError(f"now must be a datetime, not {type(now).__name__}")
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise ValueError("naive datetime refused: timestamps must be timezone-aware (Eastern Time)")
    return now.astimezone(ET)


def now_et_str(now: datetime | None = None) -> str:
    """Human timestamp in Eastern Time, e.g. ``2025-01-02 03:04:05 EST``. Naive input raises ``ValueError``."""
    return _to_et(now).strftime("%Y-%m-%d %H:%M:%S %Z")


def now_et_iso(now: datetime | None = None) -> str:
    """ISO-8601 timestamp carrying the Eastern offset (``-05:00`` / ``-04:00``). Naive input raises."""
    return _to_et(now).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------
# Production hard-block
# --------------------------------------------------------------------------------------
FORBIDDEN_PROD_PORT = 18307
_PORT_RE = re.compile(r":0*%d(?!\d)" % FORBIDDEN_PROD_PORT)
_SERVICE_RE = re.compile(r"(?<![\w-])cere-t4(?:\.service)?(?![\w-])")


class ProdEndpointBlockedError(RuntimeError):
    """Raised when a config targets production (port 18307 or the ``cere-t4`` service)."""


class FrozenTokenViolationError(RuntimeError):
    """Raised when an inpainter altered a token the remask plan froze."""


def assert_not_prod_endpoint(target: str | int) -> None:
    """Raise :class:`ProdEndpointBlockedError` if ``target`` is production.

    Handles URLs (http/https/ws/tcp, IPv4/IPv6), ``host:port``, bare int/str ports (also
    zero-padded such as ``:018307``) and the ``cere-t4`` / ``cere-t4.service`` unit names.
    Dev ports (18308, 18309, 183070, ...) are allowed.  ``bool`` and other types raise ``TypeError``.
    """
    if isinstance(target, bool):
        raise TypeError("target must be str or int, not bool")
    if isinstance(target, int):
        if target == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    if not isinstance(target, str):
        raise TypeError(f"target must be str or int, not {type(target).__name__}")
    text = unicodedata.normalize("NFKC", target).strip().lower()
    if not text:
        return
    if _SERVICE_RE.search(text):
        raise ProdEndpointBlockedError("service cere-t4 is production and is blocked")
    if text.isdigit():
        if int(text) == FORBIDDEN_PROD_PORT:
            raise ProdEndpointBlockedError(f"port {FORBIDDEN_PROD_PORT} is production and is blocked")
        return
    if _PORT_RE.search(text):
        raise ProdEndpointBlockedError(f"endpoint {target!r} targets production port {FORBIDDEN_PROD_PORT}")


@dataclass(frozen=True)
class SpeculativeEndpointConfig:
    """Draft/verify endpoint pair; both are screened against production on construction."""

    draft_endpoint: str | int
    verify_endpoint: str | int

    def __post_init__(self) -> None:
        for name in ("draft_endpoint", "verify_endpoint"):
            value = getattr(self, name)
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"{name} must be non-empty")
            assert_not_prod_endpoint(value)


# --------------------------------------------------------------------------------------
# Validation helpers (bool -> TypeError, everything else -> ValueError)
# --------------------------------------------------------------------------------------
def _reject_bools(name: str, obj: Any) -> None:
    if isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{name} must not contain bool values")
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "b":
            raise TypeError(f"{name} must not be a bool array")
        if obj.dtype.kind == "O":
            for item in obj.flat:
                _reject_bools(name, item)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_bools(name, item)


def _check_float(name: str, value: Any, *, lo: float | None = None, hi: float | None = None,
                 lo_open: bool = False, hi_open: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo}, got {v}")
    if hi is not None and (v >= hi if hi_open else v > hi):
        raise ValueError(f"{name} must be {'<' if hi_open else '<='} {hi}, got {v}")
    return v


def _check_int(name: str, value: Any, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an int, not bool")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    v = int(value)
    if lo is not None and v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {v}")
    return v


def _numeric_array(name: str, value: Any, *, ndim: int, kinds: str = "iuf") -> np.ndarray:
    _reject_bools(name, value)
    try:
        arr = np.asarray(value)
    except ValueError as exc:
        raise ValueError(f"{name} is not a rectangular numeric array: {exc}") from None
    if arr.dtype.kind not in kinds:
        raise ValueError(f"{name} must be numeric (kinds {kinds!r}), got dtype {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    return arr


# --------------------------------------------------------------------------------------
# Component 1: speculative diffusion verifier
# --------------------------------------------------------------------------------------
MAX_BLOCK_SIZE = 128
PROB_SUM_TOL = 1e-4
RESIDUAL_EPS = 1e-15


@dataclass(frozen=True)
class SpeculativeStepResult:
    emitted_tokens: list[int]
    accepted_count: int
    rejected_index: int | None
    bonus_sampled: bool
    acceptance_probs: list[float]  # a_i for every draft position 0..B-1
    residual_mass: float           # sum(max(0, p_k - q_k)) at the rejection index, else 0.0


@dataclass(frozen=True)
class DistributionParityReport:
    passed: bool
    tv_distance: float
    max_tv_distance: float
    joint_tv_distance: float | None
    n_samples: int
    mean_accepted_tokens: float
    acceptance_rate: float
    vocab_size: int = 0
    block_size: int = 0


@dataclass(frozen=True)
class SpeedupMetrics:
    mean_accepted_tokens: float
    mean_emitted_tokens: float
    acceptance_rate: float
    effective_wall_speedup: float
    block_size: int
    diffusion_draft_steps: int
    draft_to_verify_cost_ratio: float
    n_rounds: int


def _prob_matrix(name: str, value: Any) -> np.ndarray:
    arr = _numeric_array(name, value, ndim=2).astype(np.float64)
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/Inf")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative probabilities")
    sums = arr.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > PROB_SUM_TOL):
        raise ValueError(f"{name} rows must sum to 1 within {PROB_SUM_TOL}")
    return arr / sums[:, None]


def _sample_cdf(cdf: np.ndarray, probs: np.ndarray, u: float) -> int:
    """Inverse-CDF draw given ``u`` in [0, 1); never returns a zero-probability index."""
    idx = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
    if idx >= cdf.shape[0]:
        idx = int(np.flatnonzero(probs > 0.0)[-1])
    return idx


def _sample(rng: np.random.Generator, probs: np.ndarray) -> int:
    return _sample_cdf(np.cumsum(probs), probs, float(rng.random()))


class SpeculativeDiffusionVerifier:
    """Lossless speculative rejection sampling for one parallel-drafted diffusion block.

    ``block_size`` (1..128, default 16; diffusion blocks are typically 4..128) is the maximum
    block length; a call may verify any ``1 <= B <= block_size`` draft tokens.
    """

    def __init__(self, block_size: int = 16, seed: int = 0) -> None:
        self.block_size = _check_int("block_size", block_size, lo=1, hi=MAX_BLOCK_SIZE)
        self.seed = _check_int("seed", seed, lo=0)
        self._rng = np.random.default_rng(self.seed)

    def reseed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.seed if seed is None else _check_int("seed", seed, lo=0))

    def verify_step(self, draft_tokens: Sequence[int], draft_probs: Any, target_probs: Any) -> SpeculativeStepResult:
        """Verify ``B`` drafted tokens against the single-pass AR distributions ``p_0..p_B``."""
        q = _prob_matrix("draft_probs", draft_probs)
        p = _prob_matrix("target_probs", target_probs)
        b, v = q.shape
        if b > self.block_size:
            raise ValueError(f"draft block length {b} exceeds block_size {self.block_size}")
        if p.shape != (b + 1, v):
            raise ValueError(f"target_probs must have shape {(b + 1, v)}, got {p.shape}")
        toks = _numeric_array("draft_tokens", draft_tokens, ndim=1, kinds="iu")
        if toks.shape[0] != b:
            raise ValueError(f"draft_tokens length {toks.shape[0]} != draft_probs rows {b}")
        if np.any(toks < 0) or np.any(toks >= v):
            raise ValueError(f"draft token ids must lie in [0, {v})")
        return self._step_core([int(t) for t in toks], q, p)

    def _step_core(self, tokens: list[int], q: np.ndarray, p: np.ndarray) -> SpeculativeStepResult:
        b = len(tokens)
        acc: list[float] = []
        for i, d in enumerate(tokens):
            pd, qd = float(p[i, d]), float(q[i, d])
            if pd == 0.0:
                acc.append(0.0)
            elif qd == 0.0:
                acc.append(1.0)
            else:
                acc.append(min(1.0, pd / qd))
        for i in range(b):
            u = float(self._rng.random())
            if u < acc[i]:
                continue
            r = np.maximum(0.0, p[i] - q[i])
            mass = float(r.sum())
            dist = r / mass if mass > RESIDUAL_EPS else p[i]
            corr = _sample(self._rng, dist)
            return SpeculativeStepResult(tokens[:i] + [corr], i, i, False, acc, mass)
        bonus = _sample(self._rng, p[b])
        return SpeculativeStepResult(list(tokens) + [bonus], b, None, True, acc, 0.0)


def _tv(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.abs(a - b).sum())


def _default_markov_model(vocab_size: int, block_size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.full(vocab_size, 1.5))
    trans = rng.dirichlet(np.full(vocab_size, 1.5), size=vocab_size)
    # mismatched draft: independent per-position marginals, deliberately unlike the target
    draft = rng.dirichlet(np.full(vocab_size, 0.8), size=block_size)
    return pi, trans, draft


def verify_exact_ar_distribution_parity(
    *, vocab_size: int = 5, block_size: int = 4, n_samples: int = 25000, seed: int = 1234,
    max_tv_distance: float = 0.02, check_joint: bool = True,
    target_initial: Any = None, target_transition: Any = None, draft_probs: Any = None,
) -> DistributionParityReport:
    """Monte-Carlo proof that speculative sampling preserves the exact AR distribution.

    The target is a first-order Markov chain ``p(x_0) = pi``, ``p(x_t | x_{t-1}) = T[x_{t-1}]``
    (so ``p_{i+1}`` in a round is ``T[d_i]``).  The drafter emits independent per-position
    marginals ``q_i`` that differ from the target.  Compares the first emitted token with ``pi``
    (single step) and, if ``check_joint``, the joint ``(x_0, x_1)`` of the emitted stream with
    ``pi(x_0) * T[x_0][x_1]`` (2-step autoregressive sequence distribution).
    """
    v = _check_int("vocab_size", vocab_size, lo=1)
    b = _check_int("block_size", block_size, lo=1, hi=MAX_BLOCK_SIZE)
    n = _check_int("n_samples", n_samples, lo=1)
    seed = _check_int("seed", seed, lo=0)
    max_tv = _check_float("max_tv_distance", max_tv_distance, lo=0.0, hi=1.0, lo_open=True)
    dpi, dtrans, ddraft = _default_markov_model(v, b, seed)
    pi = dpi if target_initial is None else _prob_matrix("target_initial", np.asarray(target_initial)[None, :])[0]
    trans = dtrans if target_transition is None else _prob_matrix("target_transition", target_transition)
    q = ddraft if draft_probs is None else _prob_matrix("draft_probs", draft_probs)
    if pi.shape != (v,) or trans.shape != (v, v) or q.shape != (b, v):
        raise ValueError("target_initial/target_transition/draft_probs shapes must match vocab_size/block_size")

    ss = np.random.SeedSequence(seed)
    verifier_seed, draft_seed = (int(s.generate_state(1)[0]) for s in ss.spawn(2))
    verifier = SpeculativeDiffusionVerifier(block_size=b, seed=verifier_seed)
    draft_rng = np.random.default_rng(draft_seed)
    cdfs = np.cumsum(q, axis=1)

    def one_round(first_row: np.ndarray) -> SpeculativeStepResult:
        us = draft_rng.random(b)
        toks = [_sample_cdf(cdfs[j], q[j], float(us[j])) for j in range(b)]
        target = np.vstack([first_row, trans[toks]])
        return verifier._step_core(toks, q, target)

    first_hist = np.zeros(v)
    joint_hist = np.zeros((v, v))
    accepted_total = 0
    for _ in range(n):
        r1 = one_round(pi)
        accepted_total += r1.accepted_count
        x0 = r1.emitted_tokens[0]
        first_hist[x0] += 1
        if check_joint:
            x1 = r1.emitted_tokens[1] if len(r1.emitted_tokens) > 1 else one_round(trans[x0]).emitted_tokens[0]
            joint_hist[x0, x1] += 1
    tv = _tv(first_hist / n, pi)
    joint_tv = _tv(joint_hist / n, pi[:, None] * trans) if check_joint else None
    mean_acc = accepted_total / n
    passed = tv < max_tv and (joint_tv is None or joint_tv < max_tv)
    return DistributionParityReport(passed, tv, max_tv, joint_tv, n, mean_acc, mean_acc / b, v, b)


def compute_speedup_metrics(accepted_counts: Sequence[int], block_size: int, diffusion_draft_steps: int,
                            draft_to_verify_cost_ratio: float) -> SpeedupMetrics:
    """Exact speedup accounting vs serial AR (one verifier pass per emitted token)."""
    b = _check_int("block_size", block_size, lo=1)
    steps = _check_int("diffusion_draft_steps", diffusion_draft_steps, lo=1)
    ratio = _check_float("draft_to_verify_cost_ratio", draft_to_verify_cost_ratio, lo=0.0)
    arr = _numeric_array("accepted_counts", accepted_counts, ndim=1, kinds="iu")
    if arr.shape[0] == 0:
        raise ValueError("accepted_counts must be non-empty")
    if np.any(arr < 0) or np.any(arr > b):
        raise ValueError(f"accepted_counts must lie in [0, {b}]")
    mean_acc = float(arr.astype(np.float64).mean())
    speedup = (mean_acc + 1.0) / (steps * ratio + 1.0)
    return SpeedupMetrics(mean_acc, mean_acc + 1.0, mean_acc / b, speedup, b, steps, ratio, int(arr.shape[0]))


# --------------------------------------------------------------------------------------
# Component 2: surgical re-masking
# --------------------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\n|[^\S\n]+|\w+|[^\w\s]")


def tokenize_text(text: str) -> list[str]:
    """Lossless line-aware tokenizer: ``"".join(tokenize_text(t)) == t``; newlines are own tokens."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return _TOKEN_RE.findall(text)


@dataclass(frozen=True)
class VerifierDiagnostic:
    """Where and why a candidate failed.

    Locate by ``error_line`` (1-based) [+ ``error_col`` 1-based, + optional exclusive end
    ``error_end_line``/``error_end_col``], or by token span ``span_start``/``span_end`` (0-based, [start, end)).
    """

    message: str
    error_kind: str = "python_syntax"
    error_line: int | None = None
    error_col: int | None = None
    span_start: int | None = None
    span_end: int | None = None
    context_radius: int = 1
    error_end_line: int | None = None
    error_end_col: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.message, str) or not isinstance(self.error_kind, str):
            raise TypeError("message and error_kind must be str")
        _check_int("context_radius", self.context_radius, lo=0)
        if (self.span_start is None) != (self.span_end is None):
            raise ValueError("span_start and span_end must be given together")
        if self.span_start is not None:
            s = _check_int("span_start", self.span_start, lo=0)
            e = _check_int("span_end", self.span_end, lo=0)
            if e <= s:
                raise ValueError("span_end must be > span_start")
        if self.error_line is not None:
            _check_int("error_line", self.error_line, lo=1)
        if self.error_col is not None:
            _check_int("error_col", self.error_col, lo=0)
            if self.error_line is None:
                raise ValueError("error_col requires error_line")
        if self.error_end_line is not None:
            _check_int("error_end_line", self.error_end_line, lo=1)
            if self.error_line is None or self.error_col is None:
                raise ValueError("error_end_line requires error_line and error_col")
            if self.error_end_col is None:
                raise ValueError("error_end_line requires error_end_col")
            _check_int("error_end_col", self.error_end_col, lo=0)
        elif self.error_end_col is not None:
            raise ValueError("error_end_col requires error_end_line")
        if self.span_start is None and self.error_line is None:
            raise ValueError("diagnostic must be localizable: give error_line or span_start/span_end")

    def hint(self) -> str:
        if self.span_start is not None:
            where = f"tokens [{self.span_start}, {self.span_end})"
        else:
            where = f"line {self.error_line}" + (f" col {self.error_col}" if self.error_col is not None else "")
        return f"[{self.error_kind}] {where}: {self.message}"


@dataclass(frozen=True)
class VerificationOutcome:
    compile_ok: bool
    schema_ok: bool
    tests_passed: bool
    diagnostic: VerifierDiagnostic | None = None
    score: float = 0.0

    def __post_init__(self) -> None:
        for n in ("compile_ok", "schema_ok", "tests_passed"):
            if not isinstance(getattr(self, n), bool):
                raise TypeError(f"{n} must be bool")
        _check_float("score", self.score, lo=0.0, hi=1.0)

    @property
    def passed(self) -> bool:
        return self.compile_ok and self.schema_ok and self.tests_passed


@dataclass(frozen=True)
class RemaskPlan:
    mask: np.ndarray
    span_start: int
    span_end: int
    remasked_count: int
    frozen_count: int
    total_tokens: int
    frozen_fraction: float
    meets_frozen_floor: bool


@dataclass(frozen=True)
class SurgicalRepairResult:
    repaired: bool
    rounds_used: int
    max_remask_rounds: int
    final_tokens: list[str]
    final_text: str
    frozen_fraction: float
    monotonic_scores: list[float]
    verification: VerificationOutcome
    remask_plan: RemaskPlan
    diagnostic_hints_injected: list[str]


def assert_frozen_tokens_unchanged(old: Sequence[str], new: Sequence[str], mask: np.ndarray,
                                   *, allow_resize: bool = False) -> None:
    """Raise :class:`FrozenTokenViolationError` unless every ``mask == False`` token is unchanged.

    With ``allow_resize`` (contiguous masks only) the masked span may grow/shrink; the frozen
    prefix and suffix must then be preserved verbatim and aligned from both ends.
    """
    m = np.asarray(mask, dtype=bool)
    if m.shape != (len(old),):
        raise ValueError("mask must be 1-D and match old tokens")
    if len(new) == len(old):
        for i in np.flatnonzero(~m):
            if new[i] != old[i]:
                raise FrozenTokenViolationError(f"frozen token {int(i)} altered: {old[i]!r} -> {new[i]!r}")
        return
    if not allow_resize:
        raise FrozenTokenViolationError(f"token count changed {len(old)} -> {len(new)} with fixed-size mask")
    idx = np.flatnonzero(m)
    if idx.size == 0 or idx[-1] - idx[0] + 1 != idx.size:
        raise FrozenTokenViolationError("resize requires a single contiguous masked span")
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    suffix = len(old) - hi
    if len(new) < lo + suffix:
        raise FrozenTokenViolationError("resized candidate is shorter than the frozen prefix+suffix")
    if list(new[:lo]) != list(old[:lo]):
        raise FrozenTokenViolationError("frozen prefix altered")
    if suffix and list(new[len(new) - suffix:]) != list(old[hi:]):
        raise FrozenTokenViolationError("frozen suffix altered")


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


class _TokenGeometry:
    """Maps 1-based (line, col) positions onto token indices for an arbitrary token list."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.n = len(tokens)
        self.starts: list[int] = []
        pos = 0
        for t in tokens:
            self.starts.append(pos)
            pos += len(t)
        self.total = pos
        self.text = "".join(tokens)
        self.lines = _line_starts(self.text)

    def _line_bounds(self, line: int) -> tuple[int, int]:
        """(start offset, offset of terminating newline or end of text) of 1-based ``line`` (clamped)."""
        line = min(line, len(self.lines))
        ls = self.lines[line - 1]
        le = self.lines[line] - 1 if line < len(self.lines) else self.total
        return ls, le

    def _tok(self, off: int) -> int:
        off = min(max(off, 0), max(self.total - 1, 0))
        return max(0, bisect.bisect_right(self.starts, off) - 1)

    def point(self, line: int, col: int) -> int:
        ls, le = self._line_bounds(line)
        off = ls + max(col, 1) - 1
        return self._tok(min(off, max(le - 1, ls)))

    def span(self, d: VerifierDiagnostic) -> tuple[int, int]:
        assert d.error_line is not None
        if d.error_col is None:  # whole line, excluding its newline token
            ls, le = self._line_bounds(d.error_line)
            first = self._tok(ls)
            last = self._tok(le - 1) if le > ls else first
            return first, max(first, last) + 1
        first = self.point(d.error_line, d.error_col)
        if d.error_end_line is None:
            return first, first + 1
        ls, le = self._line_bounds(d.error_end_line)
        excl = min(ls + max(d.error_end_col or 1, 1) - 1, le)  # type: ignore[operator]
        last = self._tok(excl - 1)
        return first, max(first, last) + 1


class SurgicalRemaskEngine:
    """Verifier-guided minimal re-masking with frozen-token immutability."""

    def __init__(self, max_remask_rounds: int = 4, min_frozen_fraction: float = 0.70) -> None:
        self.max_remask_rounds = _check_int("max_remask_rounds", max_remask_rounds, lo=1, hi=4)
        self.min_frozen_fraction = _check_float("min_frozen_fraction", min_frozen_fraction,
                                                lo=0.0, hi=1.0, lo_open=True, hi_open=True)

    def build_remask(self, tokens: Sequence[str], diagnostic: VerifierDiagnostic) -> RemaskPlan:
        if not isinstance(diagnostic, VerifierDiagnostic):
            raise TypeError("diagnostic must be a VerifierDiagnostic")
        toks = self._check_tokens(tokens)
        n = len(toks)
        if diagnostic.span_start is not None:
            if diagnostic.span_start >= n:
                raise ValueError(f"span_start {diagnostic.span_start} outside {n} tokens")
            s, e = diagnostic.span_start, min(diagnostic.span_end, n)  # type: ignore[type-var]
        else:
            s, e = _TokenGeometry(toks).span(diagnostic)
        lo, hi = max(0, s - diagnostic.context_radius), min(n, e + diagnostic.context_radius)
        mask = np.zeros(n, dtype=bool)
        mask[lo:hi] = True
        mask.flags.writeable = False
        remasked = int(mask.sum())
        frac = (n - remasked) / n
        return RemaskPlan(mask, lo, hi, remasked, n - remasked, n, frac, frac >= self.min_frozen_fraction)

    @staticmethod
    def _check_tokens(tokens: Sequence[str]) -> list[str]:
        if isinstance(tokens, str) or not isinstance(tokens, Sequence):
            raise TypeError("tokens must be a sequence of str")
        toks = list(tokens)
        if not toks:
            raise ValueError("tokens must be non-empty")
        if not all(isinstance(t, str) for t in toks):
            raise TypeError("every token must be str")
        return toks

    def _noop_plan(self, n: int) -> RemaskPlan:
        mask = np.zeros(n, dtype=bool)
        mask.flags.writeable = False
        return RemaskPlan(mask, 0, 0, 0, n, n, 1.0, True)

    def repair(
        self, tokens: Sequence[str],
        verifier_fn: Callable[[list[str]], VerificationOutcome],
        inpaint_fn: Callable[[list[str], np.ndarray, str, int], Sequence[str]],
        *, on_violation: str = "raise", enforce_frozen_floor: bool = False,
    ) -> SurgicalRepairResult:
        """Verify, re-mask only the broken span, inpaint, re-verify; at most ``max_remask_rounds``.

        ``inpaint_fn(tokens, mask, diagnostic_hint, round_idx)`` receives copies (the mask is read-only)
        and returns the full candidate token list; it may resize the masked span.  Frozen tokens
        must come back verbatim: on violation ``on_violation="raise"`` raises
        :class:`FrozenTokenViolationError`, ``"reject"`` discards the candidate.  A candidate that
        regresses ``compile_ok``/``schema_ok``/``tests_passed`` or lowers ``score`` is discarded,
        so the accepted ``monotonic_scores`` never decrease.
        """
        if on_violation not in ("raise", "reject"):
            raise ValueError("on_violation must be 'raise' or 'reject'")
        cur = self._check_tokens(tokens)
        outcome = verifier_fn(list(cur))
        if not isinstance(outcome, VerificationOutcome):
            raise TypeError("verifier_fn must return VerificationOutcome")
        scores = [outcome.score]
        hints: list[str] = []
        plan = self._noop_plan(len(cur))
        if outcome.passed:
            return SurgicalRepairResult(True, 0, self.max_remask_rounds, cur, "".join(cur), 1.0,
                                        scores, outcome, plan, hints)
        rounds = 0
        while rounds < self.max_remask_rounds and not outcome.passed:
            if outcome.diagnostic is None:
                break  # cannot localize -> fail closed
            plan = self.build_remask(cur, outcome.diagnostic)
            if enforce_frozen_floor and not plan.meets_frozen_floor:
                break
            hint = outcome.diagnostic.hint()
            hints.append(hint)
            rounds += 1
            cand = list(inpaint_fn(list(cur), plan.mask, hint, rounds - 1))
            if not all(isinstance(t, str) for t in cand):
                raise TypeError("inpaint_fn must return str tokens")
            try:
                assert_frozen_tokens_unchanged(cur, cand, plan.mask, allow_resize=True)
            except FrozenTokenViolationError:
                if on_violation == "raise":
                    raise
                scores.append(outcome.score)
                continue
            new = verifier_fn(list(cand))
            regress = (
                (outcome.compile_ok and not new.compile_ok) or (outcome.schema_ok and not new.schema_ok)
                or (outcome.tests_passed and not new.tests_passed) or new.score < outcome.score
            )
            if regress:
                scores.append(outcome.score)
                continue
            cur, outcome = cand, new
            scores.append(outcome.score)
        frozen = plan.frozen_fraction
        return SurgicalRepairResult(outcome.passed, rounds, self.max_remask_rounds, cur, "".join(cur),
                                    frozen, scores, outcome, plan, hints)


class OracleInpainter:
    """Deterministic stand-in for a diffusion inpainter: copies the masked span from a reference.

    ``succeed_at_round`` delays the fix (earlier rounds return the tokens unchanged) to exercise
    multi-round loops.  Records every hint it was given.
    """

    def __init__(self, reference_tokens: Sequence[str], succeed_at_round: int = 0) -> None:
        self.reference = list(reference_tokens)
        self.succeed_at_round = _check_int("succeed_at_round", succeed_at_round, lo=0)
        self.hints: list[str] = []
        self.calls = 0

    def __call__(self, tokens: list[str], mask: np.ndarray, hint: str, round_idx: int) -> list[str]:
        self.calls += 1
        self.hints.append(hint)
        if round_idx < self.succeed_at_round:
            return list(tokens)
        idx = np.flatnonzero(mask)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        suffix = len(tokens) - hi
        middle = self.reference[lo:len(self.reference) - suffix]
        return tokens[:lo] + middle + tokens[hi:]


# ---- offline verifiers ---------------------------------------------------------------
_SANDBOX_FILE = "<wave42-sandbox>"
_SAFE_BUILTIN_NAMES = (
    "abs all any bool dict divmod enumerate filter float int isinstance len list map max min "
    "pow range reversed round set sorted str sum tuple zip ord chr bin hex oct repr "
    "ValueError TypeError ZeroDivisionError IndexError KeyError Exception"
).split()


class _StepBudgetExceeded(BaseException):
    pass


def _safe_builtins() -> dict[str, Any]:
    import builtins
    return {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES}


def _screen_ast(tree: ast.AST) -> tuple[ast.AST, str] | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return node, "imports are not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return node, "dunder attribute access is not allowed"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return node, "dunder names are not allowed"
        if isinstance(node, ast.ExceptHandler) and (node.type is None or
                                                    (isinstance(node.type, ast.Name) and node.type.id == "BaseException")):
            return node, "bare/BaseException handlers are not allowed"
    return None


def _char_col(source_lines: list[str], lineno: int, byte_col: int) -> int:
    """ast byte column -> 1-based character column."""
    if 1 <= lineno <= len(source_lines):
        return len(source_lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8", errors="ignore")) + 1
    return byte_col + 1


def _node_diag(source: str, node: ast.AST, message: str, kind: str = "python_logic") -> VerifierDiagnostic:
    lines = source.split("\n")
    line = getattr(node, "lineno", 1)
    col = _char_col(lines, line, getattr(node, "col_offset", 0))
    eline = getattr(node, "end_lineno", None)
    ecol = getattr(node, "end_col_offset", None)
    if eline is not None and ecol is not None:
        return VerifierDiagnostic(message, kind, line, col, error_end_line=eline,
                                  error_end_col=_char_col(lines, eline, ecol))
    return VerifierDiagnostic(message, kind, line, col)


def _normalize_case(case: Any) -> tuple[str, tuple, Any]:
    if isinstance(case, Mapping):
        return str(case["func"]), tuple(case.get("args", ())), case["expected"]
    func, args, expected = case
    return str(func), tuple(args), expected


def _python_score(passed: int, total: int) -> float:
    return 1.0 if total == 0 else 0.5 + 0.5 * passed / total


def verify_python_code(source: str, test_cases: Sequence[Any] | None = None, *,
                       max_steps: int = 200_000) -> VerificationOutcome:
    """Syntax (``ast.parse``) + logic (restricted ``exec`` of pure functions) verification.

    ``test_cases`` items are ``(func_name, args, expected)`` or ``{"func","args","expected"}``.
    Syntax failures carry the exact ``SyntaxError`` line/col; logic failures point at the
    offending ``return`` expression (wrong result) or the failing traceback position.
    """
    if not isinstance(source, str):
        raise TypeError("source must be str")
    max_steps = _check_int("max_steps", max_steps, lo=1)
    cases = [_normalize_case(c) for c in (test_cases or [])]
    try:
        tree = ast.parse(source, filename=_SANDBOX_FILE)
    except SyntaxError as exc:
        line = exc.lineno if isinstance(exc.lineno, int) and exc.lineno >= 1 else 1
        col = exc.offset if isinstance(exc.offset, int) and exc.offset >= 0 else None
        end_l = getattr(exc, "end_lineno", None)
        end_c = getattr(exc, "end_offset", None)
        kw: dict[str, Any] = {}
        if col is not None and isinstance(end_l, int) and end_l >= line and isinstance(end_c, int) and end_c >= 0:
            kw = {"error_end_line": end_l, "error_end_col": end_c}
        diag = VerifierDiagnostic(f"{type(exc).__name__}: {exc.msg}", "python_syntax", line, col, **kw)
        return VerificationOutcome(False, True, False, diag, 0.0)
    bad = _screen_ast(tree)
    if bad is not None:
        diag = _node_diag(source, bad[0], f"disallowed construct: {bad[1]}")
        return VerificationOutcome(True, True, False, diag, 0.5)
    if not cases:
        return VerificationOutcome(True, True, True, None, 1.0)

    steps = 0

    def local_trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps
        if event == "line":
            steps += 1
            if steps > max_steps:
                raise _StepBudgetExceeded()
        return local_trace

    def global_trace(frame: Any, event: str, arg: Any) -> Any:
        return local_trace if frame.f_code.co_filename == _SANDBOX_FILE else None

    namespace: dict[str, Any] = {"__builtins__": _safe_builtins()}
    code = compile(tree, _SANDBOX_FILE, "exec")
    passed = 0
    first_diag: VerifierDiagnostic | None = None
    old_trace = sys.gettrace()
    try:
        sys.settrace(global_trace)
        try:
            exec(code, namespace)  # noqa: S102 - restricted, see module docstring
            defined_ok = True
            define_err: BaseException | None = None
        except (Exception, _StepBudgetExceeded) as exc:
            defined_ok, define_err = False, exc
        if not defined_ok:
            first_diag = _exception_diag(source, define_err)
        else:
            for func, args, expected in cases:
                fn = namespace.get(func)
                if func not in namespace or not callable(fn):
                    d = VerifierDiagnostic(f"function {func!r} is not defined", "python_logic", 1, 1)
                    first_diag = first_diag or d
                    continue
                try:
                    got = fn(*args)
                except (Exception, _StepBudgetExceeded) as exc:
                    first_diag = first_diag or _exception_diag(source, exc)
                    continue
                if got == expected and isinstance(got, bool) == isinstance(expected, bool):
                    passed += 1
                else:
                    first_diag = first_diag or _wrong_result_diag(source, tree, func, args, got, expected)
    finally:
        sys.settrace(old_trace)
    ok = passed == len(cases) and first_diag is None
    return VerificationOutcome(True, True, ok, None if ok else first_diag, _python_score(passed, len(cases)))


def _wrong_result_diag(source: str, tree: ast.AST, func: str, args: tuple, got: Any, expected: Any) -> VerifierDiagnostic:
    msg = f"{func}{args!r} returned {got!r}, expected {expected!r}"
    target: ast.AST | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func:
            rets = [n for n in ast.walk(node) if isinstance(n, ast.Return) and n.value is not None]
            target = rets[-1].value if rets else node  # type: ignore[union-attr]
    return _node_diag(source, target, msg) if target is not None else VerifierDiagnostic(msg, "python_logic", 1, 1)


def _exception_diag(source: str, exc: BaseException | None) -> VerifierDiagnostic:
    if isinstance(exc, _StepBudgetExceeded):
        msg = "execution step budget exceeded (possible infinite loop)"
    else:
        msg = f"{type(exc).__name__}: {exc}"
    tb = exc.__traceback__ if exc is not None else None
    last = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == _SANDBOX_FILE:
            last = tb
        tb = tb.tb_next
    if last is None:
        return VerifierDiagnostic(msg, "python_logic", 1, 1)
    lines = source.split("\n")
    try:
        pos = list(last.tb_frame.f_code.co_positions())[last.tb_lasti // 2]
        l0, l1, c0, c1 = pos
        if None not in pos:
            return VerifierDiagnostic(msg, "python_logic", l0, _char_col(lines, l0, c0),
                                      error_end_line=l1, error_end_col=_char_col(lines, l1, c1))
    except (AttributeError, IndexError, TypeError):
        pass
    return VerifierDiagnostic(msg, "python_logic", last.tb_lineno)


# JSON ---------------------------------------------------------------------------------
_JSON_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


def _json_type_ok(value: Any, t: str) -> bool:
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, (int, float)) and not isinstance(value, bool)  # number


def _validate_schema(value: Any, schema: Mapping[str, Any], path: tuple, errors: list[tuple[tuple, str, bool]]) -> None:
    """Append ``(path, message, at_container)`` for each violation, in deterministic order."""
    t = schema.get("type")
    if t is not None:
        if t not in _JSON_TYPES:
            raise ValueError(f"unknown schema type {t!r}")
        if not _json_type_ok(value, t):
            errors.append((path, f"expected type {t}, got {type(value).__name__}", False))
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append((path, f"value {value!r} not in enum {list(schema['enum'])!r}", False))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append((path, f"value {value!r} < minimum {schema['minimum']!r}", False))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append((path, f"value {value!r} > maximum {schema['maximum']!r}", False))
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            if key not in value:
                errors.append((path, f"missing required key {key!r}", True))
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                _validate_schema(value[key], sub, path + (key,), errors)
    if isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        for i, item in enumerate(value):
            _validate_schema(item, schema["items"], path + (i,), errors)


def _json_spans(text: str) -> dict[tuple, tuple[int, int]]:
    """Char span (start, end-exclusive) of every value in already-valid JSON text, keyed by path."""
    dec = json.JSONDecoder()
    spans: dict[tuple, tuple[int, int]] = {}
    ws = " \t\r\n"

    def skip(i: int) -> int:
        while i < len(text) and text[i] in ws:
            i += 1
        return i

    def walk(i: int, path: tuple) -> int:
        i = skip(i)
        start = i
        if text[i] == "{":
            i = skip(i + 1)
            if text[i] == "}":
                i += 1
            else:
                while True:
                    key, i = dec.raw_decode(text, i)
                    i = skip(i) + 1  # ':'
                    i = walk(i, path + (key,))
                    i = skip(i)
                    if text[i] == ",":
                        i = skip(i + 1)
                        continue
                    i += 1  # '}'
                    break
        elif text[i] == "[":
            i = skip(i + 1)
            if text[i] == "]":
                i += 1
            else:
                idx = 0
                while True:
                    i = walk(i, path + (idx,))
                    idx += 1
                    i = skip(i)
                    if text[i] == ",":
                        i = skip(i + 1)
                        continue
                    i += 1
                    break
        else:
            _, i = dec.raw_decode(text, i)
        spans[path] = (start, i)
        return i

    walk(0, ())
    return spans


def _offset_to_line_col(text: str, off: int) -> tuple[int, int]:
    line = text.count("\n", 0, off) + 1
    col = off - (text.rfind("\n", 0, off) + 1) + 1
    return line, col


def verify_json_document(text: str, required_schema: Mapping[str, Any] | None = None) -> VerificationOutcome:
    """``json.loads`` + recursive schema check (type, required, properties, items, minimum, maximum, enum)."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        diag = VerifierDiagnostic(f"JSONDecodeError: {exc.msg}", "json_syntax", exc.lineno, exc.colno)
        return VerificationOutcome(False, False, False, diag, 0.0)
    if required_schema is None:
        return VerificationOutcome(True, True, True, None, 1.0)
    errors: list[tuple[tuple, str, bool]] = []
    _validate_schema(doc, required_schema, (), errors)
    if not errors:
        return VerificationOutcome(True, True, True, None, 1.0)
    path, msg, _container = errors[0]
    s, e = _json_spans(text)[path]
    line, col = _offset_to_line_col(text, s)
    eline, ecol = _offset_to_line_col(text, e)
    where = "$" + "".join(f"[{p!r}]" if isinstance(p, str) else f"[{p}]" for p in path)
    diag = VerifierDiagnostic(f"{where}: {msg}", "json_schema", line, col, error_end_line=eline, error_end_col=ecol)
    return VerificationOutcome(True, False, True, diag, 0.5 + 0.5 / (1 + len(errors)))


def make_python_verifier_fn(test_cases: Sequence[Any] | None = None) -> Callable[[list[str]], VerificationOutcome]:
    return lambda toks: verify_python_code("".join(toks), test_cases)


def make_json_verifier_fn(schema: Mapping[str, Any] | None = None) -> Callable[[list[str]], VerificationOutcome]:
    return lambda toks: verify_json_document("".join(toks), schema)


# --------------------------------------------------------------------------------------
# Component 3: confidence-gated hybrid decoder
# --------------------------------------------------------------------------------------
ROUTE_ACCEPT = "accept_parallel"
ROUTE_REMASK = "diffusion_remask"
ROUTE_AR = "ar_verify"


@dataclass(frozen=True)
class HybridRoutingResult:
    labels: list[str]
    accept_indices: list[int]
    remask_indices: list[int]
    ar_verify_indices: list[int]
    n_tokens: int
    accept_count: int
    remask_count: int
    ar_verify_count: int
    accept_fraction: float
    remask_fraction: float
    ar_verify_fraction: float
    hybrid_cost: float
    serial_ar_cost: float
    expected_speedup_vs_serial_ar: float
    pure_diffusion_expected_error_rate: float
    hybrid_expected_error_rate: float
    expected_accuracy_gain_vs_pure_diffusion: float


class ConfidenceGatedHybridDecoder:
    """Routes each token of a diffusion block by confidence (``H11`` dfly head / ``Wave 32`` probe scores)."""

    def __init__(self, accept_threshold: float = 0.85, remask_threshold: float = 0.50,
                 diffusion_step_cost: float = 0.15, ar_verify_cost: float = 1.0) -> None:
        self.accept_threshold = _check_float("accept_threshold", accept_threshold, lo=0.0, hi=1.0)
        self.remask_threshold = _check_float("remask_threshold", remask_threshold, lo=0.0, hi=1.0)
        if not self.remask_threshold < self.accept_threshold:
            raise ValueError("require 0 <= remask_threshold < accept_threshold <= 1")
        self.diffusion_step_cost = _check_float("diffusion_step_cost", diffusion_step_cost, lo=0.0, lo_open=True)
        self.ar_verify_cost = _check_float("ar_verify_cost", ar_verify_cost, lo=0.0, lo_open=True)

    def route_block(self, confidences: Any, *, initial_diffusion_steps: int = 2,
                    remask_error_reduction: float = 0.50, ar_error_reduction: float = 0.95) -> HybridRoutingResult:
        """Classify tokens and compute expected speedup/accuracy.

        Cost model: ``(initial_diffusion_steps + [1 if any remask]) * diffusion_step_cost +
        n_ar * ar_verify_cost`` versus serial AR ``n * ar_verify_cost``.  Error model: token error
        ``1 - conf``, scaled by ``1 - remask_error_reduction`` (remasked) or ``1 - ar_error_reduction``
        (AR-verified).
        """
        steps = _check_int("initial_diffusion_steps", initial_diffusion_steps, lo=1)
        rr = _check_float("remask_error_reduction", remask_error_reduction, lo=0.0, hi=1.0)
        ar = _check_float("ar_error_reduction", ar_error_reduction, lo=0.0, hi=1.0)
        c = _numeric_array("confidences", confidences, ndim=1).astype(np.float64)
        if c.shape[0] == 0:
            raise ValueError("confidences must be non-empty")
        if not np.all(np.isfinite(c)):
            raise ValueError("confidences contain NaN/Inf")
        if np.any(c < 0.0) or np.any(c > 1.0):
            raise ValueError("confidences must lie in [0, 1]")
        n = int(c.shape[0])
        is_acc = c >= self.accept_threshold
        is_ar = c < self.remask_threshold
        is_rem = ~is_acc & ~is_ar
        labels = [ROUTE_ACCEPT if a else ROUTE_AR if r else ROUTE_REMASK for a, r in zip(is_acc, is_ar)]
        na, nm, nr = int(is_acc.sum()), int(is_rem.sum()), int(is_ar.sum())
        err = 1.0 - c
        factor = np.where(is_acc, 1.0, np.where(is_rem, 1.0 - rr, 1.0 - ar))
        pure = float(err.mean())
        hybrid = float((err * factor).mean())
        cost = (steps + (1 if nm > 0 else 0)) * self.diffusion_step_cost + nr * self.ar_verify_cost
        serial = n * self.ar_verify_cost
        return HybridRoutingResult(
            labels, np.flatnonzero(is_acc).tolist(), np.flatnonzero(is_rem).tolist(), np.flatnonzero(is_ar).tolist(),
            n, na, nm, nr, na / n, nm / n, nr / n, cost, serial, serial / cost, pure, hybrid, max(0.0, pure - hybrid))


# --------------------------------------------------------------------------------------
# Component 4: dual-mode EditSwap analyzer
# --------------------------------------------------------------------------------------
EDITSWAP_LATENCY_US = 24.5
_HEAD_KINDS = ("attention", "norm", "lm_head")
_MODULE_KINDS = ("attention", "norm", "lm_head", "mlp", "expert", "embedding")
_BYTES_PER_GB = 1e9


class EditSwapRegime(str, enum.Enum):
    FEASIBLE_LOW_RANK = "FEASIBLE_LOW_RANK"
    HYBRID_ADAPTER_PLUS_HEAD = "HYBRID_ADAPTER_PLUS_HEAD"
    SEPARATE_DRAFT_MODEL = "SEPARATE_DRAFT_MODEL"


@dataclass(frozen=True)
class LayerWeightDiffStats:
    """Weight-difference statistics between the AR model and its diffusion variant for one layer."""

    layer_name: str
    module_kind: str
    effective_rank: float
    energy_capture_at_r32: float
    relative_frobenius_delta: float
    param_count: int
    bytes_per_param: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.layer_name, str) or not self.layer_name:
            raise ValueError("layer_name must be a non-empty str")
        if self.module_kind not in _MODULE_KINDS:
            raise ValueError(f"module_kind must be one of {_MODULE_KINDS}")
        _check_float("effective_rank", self.effective_rank, lo=0.0)
        _check_float("energy_capture_at_r32", self.energy_capture_at_r32, lo=0.0, hi=1.0)
        _check_float("relative_frobenius_delta", self.relative_frobenius_delta, lo=0.0)
        _check_int("param_count", self.param_count, lo=1)
        _check_int("bytes_per_param", self.bytes_per_param, lo=1)


@dataclass(frozen=True)
class EditSwapFeasibilityReport:
    regime: EditSwapRegime
    n_layers: int
    median_effective_rank: float
    median_energy_capture_at_r32: float
    weighted_energy_capture_at_r32: float
    attention_norm_head_delta_share: float
    base_model_vram_gb: float
    adapter_vram_gb: float
    dual_mode_vram_gb: float
    separate_draft_vram_gb: float
    vram_savings_gb: float
    vram_savings_pct: float
    editswap_latency_us: float
    editswap_active: bool
    editswap_overhead_pct: float            # 0.0 when EditSwap is not active (separate draft model)
    editswap_overhead_pct_if_active: float  # what the swaps would cost if they were used
    adapter_rank: int
    swaps_per_round: int
    round_latency_ms: float
    rationale: str


def _adapter_params(p: int, rank: int) -> int:
    """LoRA-style 2*r*sqrt(P) parameters for a square-matrix approximation, capped at P."""
    return min(p, int(math.ceil(2 * rank * math.sqrt(p))))


class DualModeEditSwapAnalyzer:
    """Decides how one resident model can serve both AR verify and diffusion draft modes."""

    def analyze(self, layer_stats: Sequence[LayerWeightDiffStats], *, adapter_rank: int = 32,
                swaps_per_round: int = 2, round_latency_ms: float = 25.0,
                attention_norm_concentration_threshold: float = 0.70, max_low_rank_median: float = 32.0,
                min_energy_capture_r32: float = 0.85) -> EditSwapFeasibilityReport:
        if isinstance(layer_stats, (str, bytes)) or not isinstance(layer_stats, Sequence) or len(layer_stats) == 0:
            raise ValueError("layer_stats must be a non-empty sequence")
        if not all(isinstance(s, LayerWeightDiffStats) for s in layer_stats):
            raise TypeError("layer_stats items must be LayerWeightDiffStats")
        rank = _check_int("adapter_rank", adapter_rank, lo=1)
        swaps = _check_int("swaps_per_round", swaps_per_round, lo=0)
        lat_ms = _check_float("round_latency_ms", round_latency_ms, lo=0.0, lo_open=True)
        conc = _check_float("attention_norm_concentration_threshold", attention_norm_concentration_threshold, lo=0.0, hi=1.0)
        max_rank = _check_float("max_low_rank_median", max_low_rank_median, lo=0.0)
        min_energy = _check_float("min_energy_capture_r32", min_energy_capture_r32, lo=0.0, hi=1.0)

        ranks = np.array([s.effective_rank for s in layer_stats])
        energy = np.array([s.energy_capture_at_r32 for s in layer_stats])
        params = np.array([s.param_count for s in layer_stats], dtype=np.float64)
        delta2 = np.array([s.relative_frobenius_delta for s in layer_stats]) ** 2
        is_head = np.array([s.module_kind in _HEAD_KINDS for s in layer_stats])
        med_rank, med_energy = float(np.median(ranks)), float(np.median(energy))
        w_energy = float((energy * params).sum() / params.sum())
        mass = params * delta2
        share = float(mass[is_head].sum() / mass.sum()) if mass.sum() > 0.0 else 0.0

        if med_rank <= max_rank and med_energy >= min_energy:
            regime = EditSwapRegime.FEASIBLE_LOW_RANK
            why = f"median rank {med_rank:g} <= {max_rank:g} and median r32 energy {med_energy:.3f} >= {min_energy:g}"
        elif share >= conc:
            regime = EditSwapRegime.HYBRID_ADAPTER_PLUS_HEAD
            why = f"not low-rank, but attention/norm/lm_head hold {share:.3f} >= {conc:g} of the delta"
        else:
            regime = EditSwapRegime.SEPARATE_DRAFT_MODEL
            why = f"not low-rank and delta share in attention/norm/lm_head is only {share:.3f} < {conc:g}"

        bpp = [s.bytes_per_param for s in layer_stats]
        base = sum(s.param_count * s.bytes_per_param for s in layer_stats) / _BYTES_PER_GB
        separate = 2.0 * base  # resident AR model + a full second diffusion model
        adapter_all = sum(_adapter_params(s.param_count, rank) * b for s, b in zip(layer_stats, bpp)) / _BYTES_PER_GB
        if regime is EditSwapRegime.FEASIBLE_LOW_RANK:
            adapter, dual = adapter_all, base + adapter_all
        elif regime is EditSwapRegime.HYBRID_ADAPTER_PLUS_HEAD:
            dense = sum(s.param_count * b for s, b in zip(layer_stats, bpp) if s.module_kind in _HEAD_KINDS)
            rest = sum(_adapter_params(s.param_count, rank) * b for s, b in zip(layer_stats, bpp)
                       if s.module_kind not in _HEAD_KINDS)
            adapter = (dense + rest) / _BYTES_PER_GB  # dense head-side deltas + low-rank adapter elsewhere
            dual = base + adapter
        else:
            adapter, dual = 0.0, separate  # no EditSwap: a whole second model is resident
        savings = separate - dual
        active = regime is not EditSwapRegime.SEPARATE_DRAFT_MODEL
        overhead_if_active = (swaps * EDITSWAP_LATENCY_US * 1e-6 / (lat_ms * 1e-3)) * 100.0
        note = "EditSwap active" if active else "EditSwap NOT active (separate draft model; no swaps performed)"
        return EditSwapFeasibilityReport(
            regime, len(layer_stats), med_rank, med_energy, w_energy, share, base, adapter, dual, separate,
            savings, 100.0 * savings / separate, EDITSWAP_LATENCY_US, active,
            overhead_if_active if active else 0.0, overhead_if_active, rank, swaps, lat_ms, f"{why}; {note}")


def build_gemma26b_editswap_profile(regime: str | EditSwapRegime) -> list[LayerWeightDiffStats]:
    """SYNTHETIC weight-diff profile modeling ``gemma-4-26B-A4B-it`` vs ``diffusiongemma-26B-A4B-it``.

    Not measured data: numbers are invented to land in the requested regime for demos/tests.
    ~26e9 bf16 parameters over 30 layers (attention, mlp, experts, norm) + embedding + lm_head.
    """
    reg = EditSwapRegime(regime.value if isinstance(regime, EditSwapRegime) else regime)
    layers = 30
    # (rank, energy, delta) for: attention, mlp, expert, norm, lm_head, embedding
    if reg is EditSwapRegime.FEASIBLE_LOW_RANK:
        prof = {"attention": (12, 0.93, 0.02), "mlp": (16, 0.91, 0.02), "expert": (20, 0.90, 0.02),
                "norm": (2, 0.99, 0.02), "lm_head": (24, 0.90, 0.02), "embedding": (28, 0.88, 0.02)}
    elif reg is EditSwapRegime.HYBRID_ADAPTER_PLUS_HEAD:
        prof = {"attention": (96, 0.55, 0.050), "mlp": (110, 0.50, 0.004), "expert": (140, 0.45, 0.004),
                "norm": (180, 0.40, 0.050), "lm_head": (200, 0.35, 0.060), "embedding": (150, 0.40, 0.004)}
    else:
        prof = {"attention": (96, 0.55, 0.020), "mlp": (110, 0.50, 0.020), "expert": (140, 0.45, 0.020),
                "norm": (180, 0.40, 0.020), "lm_head": (200, 0.35, 0.020), "embedding": (150, 0.40, 0.020)}
    sizes = {"attention": 100_000_000, "mlp": 100_000_000, "expert": 600_000_000, "norm": 8_192,
             "lm_head": 800_000_000, "embedding": 800_000_000}
    out: list[LayerWeightDiffStats] = []
    for kind in ("embedding", "lm_head"):
        r, e, d = prof[kind]
        out.append(LayerWeightDiffStats(kind, kind, r, e, d, sizes[kind]))
    for i in range(layers):
        for kind in ("attention", "mlp", "expert", "norm"):
            r, e, d = prof[kind]
            out.append(LayerWeightDiffStats(f"layers.{i}.{kind}", kind, r, e, d, sizes[kind]))
    return out


# --------------------------------------------------------------------------------------
# Receipt, demo, self-test, CLI
# --------------------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite float in receipt payload")
    return obj


def _canonical(payload: Mapping[str, Any]) -> bytes:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def compute_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``payload`` excluding its ``receipt_sha256`` key."""
    return hashlib.sha256(_canonical(payload)).hexdigest()


def verify_receipt(payload: Mapping[str, Any]) -> bool:
    return isinstance(payload.get("receipt_sha256"), str) and payload["receipt_sha256"] == compute_receipt_sha256(payload)


def _seal(mode: str, body: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    payload = {"schema": SCHEMA, "wave": WAVE, "mode": mode, "generated_at_et": now_et_str(now),
               "generated_at_et_iso": now_et_iso(now), **_jsonable(body)}
    payload["receipt_sha256"] = compute_receipt_sha256(payload)
    return payload


_DEMO_PY_GOOD = "def add(a, b):\n    return a + b\n\ndef double(x):\n    return add(x, x)\n\ndef neg(x):\n    return 0 - x\n"
_DEMO_PY_CASES = [("add", (2, 3), 5), ("double", (4,), 8), ("neg", (3,), -3)]
_DEMO_JSON_GOOD = '{"name": "axon", "port": 18308, "tags": ["a", "b"], "mode": "dev"}\n'
_DEMO_JSON_SCHEMA = {"type": "object", "required": ["name", "port"],
                     "properties": {"port": {"type": "integer", "minimum": 1024, "maximum": 65535},
                                    "mode": {"enum": ["dev", "test"]}}}


def _repair_case(engine: SurgicalRemaskEngine, good: str, broken: str, verifier: Callable) -> SurgicalRepairResult:
    return engine.repair(tokenize_text(broken), verifier, OracleInpainter(tokenize_text(good)))


def run_demo(*, n_samples: int = 25000, now: datetime | None = None) -> dict[str, Any]:
    parity = verify_exact_ar_distribution_parity(n_samples=n_samples)
    counts = [int(round(parity.mean_accepted_tokens))] * 4
    speed = compute_speedup_metrics(counts, 4, 2, 0.15)
    engine = SurgicalRemaskEngine()
    py_syntax = _repair_case(engine, _DEMO_PY_GOOD, _DEMO_PY_GOOD.replace("add(a, b):", "add(a, b)"),
                             make_python_verifier_fn(_DEMO_PY_CASES))
    py_logic = _repair_case(engine, _DEMO_PY_GOOD, _DEMO_PY_GOOD.replace("a + b", "a - b"),
                            make_python_verifier_fn(_DEMO_PY_CASES))
    js_syntax = _repair_case(engine, _DEMO_JSON_GOOD, _DEMO_JSON_GOOD.replace('"b"]', '"b",]'),
                             make_json_verifier_fn(_DEMO_JSON_SCHEMA))
    js_schema = _repair_case(engine, _DEMO_JSON_GOOD, _DEMO_JSON_GOOD.replace("18308", '"18308"'),
                             make_json_verifier_fn(_DEMO_JSON_SCHEMA))
    conf = np.array([0.99, 0.97, 0.91, 0.88, 0.72, 0.64, 0.55, 0.42, 0.31, 0.95, 0.9, 0.86, 0.6, 0.2, 0.93, 0.99])
    routing = ConfidenceGatedHybridDecoder().route_block(conf)
    analyzer = DualModeEditSwapAnalyzer()
    editswap = {r.value: analyzer.analyze(build_gemma26b_editswap_profile(r)) for r in EditSwapRegime}
    cfg = SpeculativeEndpointConfig("http://127.0.0.1:18308", "http://127.0.0.1:18309")
    body = {
        "synthetic_notice": "editswap profiles are SYNTHETIC models of gemma-4-26B-A4B-it vs diffusiongemma-26B-A4B-it",
        "endpoints": cfg, "parity": parity, "speedup": speed,
        "remask": {"python_syntax": py_syntax, "python_logic": py_logic, "json_syntax": js_syntax,
                   "json_schema": js_schema},
        "hybrid_routing": routing, "editswap": editswap,
    }
    return _seal("demo", body, now)


def _check(name: str, fn: Callable[[], str]) -> dict[str, Any]:
    try:
        return {"name": name, "passed": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001 - a self-test records any failure
        return {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}


def run_self_test(*, n_samples: int = 20000, now: datetime | None = None) -> dict[str, Any]:
    def verifier() -> str:
        rep = verify_exact_ar_distribution_parity(n_samples=n_samples)
        assert rep.passed, rep
        v = SpeculativeDiffusionVerifier(block_size=4, seed=7)
        p = np.full((5, 4), 0.25)
        res = v.verify_step([0, 1, 2, 3], p[:4], p)
        assert res.accepted_count == 4 and res.bonus_sampled and len(res.emitted_tokens) == 5
        return f"tv={rep.tv_distance:.4f} joint_tv={rep.joint_tv_distance:.4f}"

    def remask() -> str:
        eng = SurgicalRemaskEngine()
        r = _repair_case(eng, _DEMO_PY_GOOD, _DEMO_PY_GOOD.replace("a + b", "a - b"), make_python_verifier_fn(_DEMO_PY_CASES))
        assert r.repaired and r.frozen_fraction >= 0.70, r
        r2 = _repair_case(eng, _DEMO_JSON_GOOD, _DEMO_JSON_GOOD.replace("18308", '"18308"'),
                          make_json_verifier_fn(_DEMO_JSON_SCHEMA))
        assert r2.repaired
        toks = tokenize_text(_DEMO_PY_GOOD)
        try:
            eng.repair(tokenize_text(_DEMO_PY_GOOD.replace("a + b", "a - b")), make_python_verifier_fn(_DEMO_PY_CASES),
                       lambda t, m, h, i: ["X"] * len(t))
        except FrozenTokenViolationError:
            pass
        else:
            raise AssertionError("frozen tampering was not rejected")
        assert len(toks) > 0
        return f"frozen={r.frozen_fraction:.3f}"

    def hybrid() -> str:
        res = ConfidenceGatedHybridDecoder().route_block([0.85, 0.5, 0.4999, 1.0, 0.0])
        assert res.labels == [ROUTE_ACCEPT, ROUTE_REMASK, ROUTE_AR, ROUTE_ACCEPT, ROUTE_AR], res.labels
        assert res.expected_accuracy_gain_vs_pure_diffusion >= 0.0
        return f"speedup={res.expected_speedup_vs_serial_ar:.3f}"

    def editswap() -> str:
        a = DualModeEditSwapAnalyzer()
        got = [a.analyze(build_gemma26b_editswap_profile(r)).regime for r in EditSwapRegime]
        assert got == list(EditSwapRegime), got
        rep = a.analyze(build_gemma26b_editswap_profile("FEASIBLE_LOW_RANK"))
        assert abs(rep.editswap_overhead_pct - 2 * 24.5e-6 / 25e-3 * 100.0) < 1e-12
        return f"overhead_pct={rep.editswap_overhead_pct:.4f}"

    def prod_block() -> str:
        for bad in ("http://127.0.0.1:18307", "[::1]:18307", 18307, "18307", ":018307", "cere-t4", "cere-t4.service"):
            try:
                assert_not_prod_endpoint(bad)
            except ProdEndpointBlockedError:
                continue
            raise AssertionError(f"{bad!r} was not blocked")
        for ok in (18308, "18309", "http://h:183070"):
            assert_not_prod_endpoint(ok)
        try:
            SpeculativeEndpointConfig("http://h:18308", "tcp://h:18307")
        except ProdEndpointBlockedError:
            return "18307 + cere-t4 blocked; dev ports allowed"
        raise AssertionError("config accepted prod verify endpoint")

    def timestamps() -> str:
        s, iso = now_et_str(), now_et_iso()
        assert s.endswith(("EST", "EDT")) and iso[-6:] in ("-05:00", "-04:00"), (s, iso)
        try:
            now_et_str(datetime(2025, 1, 1))
        except ValueError:
            return f"{s} / {iso}"
        raise AssertionError("naive datetime accepted")

    checks = [_check("speculative_diffusion_verifier", verifier), _check("surgical_remask_engine", remask),
              _check("confidence_gated_hybrid_decoder", hybrid), _check("dual_mode_editswap_analyzer", editswap),
              _check("prod_18307_hard_block", prod_block), _check("eastern_time_timestamps", timestamps)]
    return _seal("self_test", {"checks": checks, "all_passed": all(c["passed"] for c in checks)}, now)


def _summary(payload: Mapping[str, Any]) -> str:
    lines = [f"Wave {payload['wave']} {payload['mode']}  {payload['generated_at_et']}"]
    if payload["mode"] == "self_test":
        lines += [f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in payload["checks"]]
        lines.append(f"  all_passed={payload['all_passed']}")
    else:
        p = payload["parity"]
        lines.append(f"  parity: tv={p['tv_distance']:.4f} joint_tv={p['joint_tv_distance']:.4f} passed={p['passed']}")
        lines.append(f"  speedup: {payload['speedup']['effective_wall_speedup']:.3f}x")
        for k, v in payload["remask"].items():
            lines.append(f"  remask {k}: repaired={v['repaired']} rounds={v['rounds_used']} frozen={v['frozen_fraction']:.3f}")
        lines.append(f"  hybrid speedup: {payload['hybrid_routing']['expected_speedup_vs_serial_ar']:.3f}x")
        for k, v in payload["editswap"].items():
            lines.append(f"  editswap {k}: {v['regime']} savings={v['vram_savings_pct']:.1f}%")
    lines.append(f"  receipt_sha256={payload['receipt_sha256']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 42 speculative diffusion engine")
    ap.add_argument("--demo", action="store_true", help="run the offline demo")
    ap.add_argument("--self-test", action="store_true", help="verify all components; exit 0 iff all pass")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON with receipt_sha256")
    args = ap.parse_args(argv)
    if not (args.demo or args.self_test):
        args.demo = True
    payloads: list[dict[str, Any]] = []
    if args.demo:
        payloads.append(run_demo())
    if args.self_test:
        payloads.append(run_self_test())
    ok = all(p.get("all_passed", True) and (p["mode"] != "demo" or p["parity"]["passed"]) for p in payloads)
    if args.json and len(payloads) == 2:
        demo, st = payloads
        print(json.dumps(_seal("demo_and_self_test", {"demo": demo, "self_test": st}), sort_keys=True, indent=2))
        return 0 if ok else 1
    for p in payloads:
        print(json.dumps(p, sort_keys=True, indent=2) if args.json else _summary(p))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
