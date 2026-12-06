"""Psychology lab: signal detection, prospect theory, drift-diffusion, psychometrics and an epistemic guard.

Pure stdlib, deterministic. Heavy storage defaults to the UGREEN NAS; nothing is written unless an
explicit save method is called. All timestamps are America/New_York. Every inference result carries a
mandatory EpistemicGuard (cultural scope, uncertainty, replication caveats, never a universal law).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

# --------------------------------------------------------------------------------------
# Eastern-Time timestamps (the ONLY timezone this module ever emits)
# --------------------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    """ISO-8601 timestamp in America/New_York (offset is -05:00 / -04:00, never UTC)."""
    return datetime.now(ET).isoformat()


def now_et() -> str:
    """Human-readable ET timestamp: ``YYYY-MM-DD HH:MM:SS EST|EDT (America/New_York)``."""
    dt = datetime.now(ET)
    return f"{dt:%Y-%m-%d %H:%M:%S} {dt.tzname()} (America/New_York)"


# --------------------------------------------------------------------------------------
# Self-contained verification-report types (no hard dependency on ``domain_sdk``)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckResult:
    check_id: str
    name: str
    passed: bool
    detail: str
    assertions: int
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DomainVerificationReport:
    domain_id: str
    suite_id: str
    checks: tuple[CheckResult, ...]
    generated_at_et: str

    @property
    def total(self) -> int:
        return len(self.checks)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed_count == self.total

    @property
    def summary(self) -> str:
        return f"{self.passed_count}/{self.total}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "suite_id": self.suite_id,
            "passed": self.passed_count,
            "total": self.total,
            "all_passed": self.all_passed,
            "summary": self.summary,
            "generated_at_et": self.generated_at_et,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


class _Verdict:
    """Collects real comparisons made inside one check (no hard-coded pass flags)."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.n = 0
        self.metrics: dict[str, float] = {}

    def expect(self, cond: bool, msg: str) -> None:
        self.n += 1
        if not cond:
            self.failures.append(msg)

    def close(self, got: float, want: float, tol: float, msg: str, rel: bool = False) -> None:
        err = abs(got - want)
        if rel:
            err /= max(abs(want), 1e-300)
        self.metrics[msg] = float(err)
        self.expect(math.isfinite(got) and err <= tol, f"{msg}: got={got!r} want={want!r} err={err:.3g} tol={tol:g}")

    def raises(self, exc: type, fn: Callable[[], Any], msg: str) -> None:
        try:
            fn()
        except exc:
            self.expect(True, msg)
        except Exception as e:  # wrong exception type
            self.expect(False, f"{msg}: raised {type(e).__name__} instead of {exc.__name__}")
        else:
            self.expect(False, f"{msg}: nothing raised")


def _run_check(check_id: str, name: str, fn: Callable[[_Verdict], None]) -> CheckResult:
    v = _Verdict()
    try:
        fn(v)
    except Exception as e:  # a crashing check is a failing check
        v.failures.append(f"exception {type(e).__name__}: {e}")
    if v.n == 0:
        v.failures.append("check made no assertions")
    passed = not v.failures
    detail = "ok" if passed else "; ".join(v.failures[:5])
    return CheckResult(check_id, name, passed, detail, v.n, dict(v.metrics))


def _canonical_sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _lazy_domain_sdk() -> Any:
    """Import ``domain_sdk`` lazily; ``None`` when the SDK is not (yet) available."""
    try:
        from tools.cere_intelligence.domains import domain_sdk  # type: ignore[attr-defined]
    except ImportError:
        return None
    return domain_sdk


def _try_register_with_sdk(domain_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    sdk = _lazy_domain_sdk()
    if sdk is None:
        return {"status": "domain_sdk_unavailable", "domain_id": domain_id}
    fn = getattr(sdk, "register_domain", None)
    if not callable(fn):
        return {"status": "domain_sdk_has_no_register_domain", "domain_id": domain_id}
    try:
        fn(domain_id, payload)
    except Exception as e:  # SDK API is owned elsewhere; never let it break the export
        return {"status": "domain_sdk_registration_failed", "domain_id": domain_id, "error": type(e).__name__}
    return {"status": "registered", "domain_id": domain_id}


def _finite(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _nonempty_str(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return x


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


DOMAIN_ID = "psychology"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/psychology")

__all__ = [
    "DOMAIN_ID", "DEFAULT_STORAGE_ROOT", "ET", "now_et", "now_et_iso",
    "AntiDeterminismViolationError", "CulturalScopeError", "EpistemicGuard", "FORBIDDEN_SCOPES",
    "norm_cdf", "norm_pdf", "norm_ppf", "SDTResult", "compute_sdt",
    "ProspectParams", "ProspectEvaluation", "prospect_value", "probability_weight", "evaluate_prospect",
    "DDMParams", "DDMResult", "solve_ddm", "ddm_p_upper", "ddm_mean_decision_time",
    "CronbachAlphaResult", "compute_cronbach_alpha", "f_quantile", "CognitiveLoadResult",
    "estimate_cognitive_load", "CheckResult", "DomainVerificationReport", "PsychologyLab",
]


# ======================================================================================
# Epistemic guard: mandatory cultural scope, calibrated uncertainty, anti-determinism
# ======================================================================================
class AntiDeterminismViolationError(ValueError):
    """A result was declared a universal deterministic law of human behaviour."""


class CulturalScopeError(ValueError):
    """Missing or over-broad (universal) cultural scope."""


FORBIDDEN_SCOPES = frozenset({"universal", "all_humans", "global_deterministic"})


@dataclass(frozen=True)
class EpistemicGuard:
    cultural_scope: str
    sample_context: str
    confidence_level: float = 0.95
    uncertainty_interval: tuple[float, float] = (0.0, 0.0)
    replication_caveats: tuple[str, ...] = ()
    is_universal_deterministic_law: bool = False

    def __post_init__(self) -> None:
        if self.is_universal_deterministic_law is not False:
            raise AntiDeterminismViolationError(
                "psychological results are probabilistic and sample-bound; "
                "is_universal_deterministic_law must be False")
        if not isinstance(self.cultural_scope, str) or not self.cultural_scope.strip():
            raise CulturalScopeError("cultural_scope must be a non-empty string")
        if self.cultural_scope.strip().casefold() in FORBIDDEN_SCOPES:
            raise CulturalScopeError(f"cultural_scope {self.cultural_scope!r} claims universality; name the actual population")
        if not isinstance(self.sample_context, str):
            raise ValueError("sample_context must be a string")
        cl = _finite(self.confidence_level, "confidence_level")
        if not (0.0 < cl < 1.0):
            raise ValueError("confidence_level must satisfy 0 < level < 1")
        try:
            lo, hi = self.uncertainty_interval
        except (TypeError, ValueError):
            raise ValueError("uncertainty_interval must be a (low, high) pair") from None
        lo, hi = _finite(lo, "uncertainty_interval[0]"), _finite(hi, "uncertainty_interval[1]")
        if lo > hi:
            raise ValueError("uncertainty_interval must satisfy low <= high")
        object.__setattr__(self, "uncertainty_interval", (lo, hi))
        object.__setattr__(self, "replication_caveats", tuple(self.replication_caveats))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_SDT_SCOPE, _SDT_CTX = "lab_psychophysics_sample", "two_alternative_yes_no"
_CPT_SCOPE, _CPT_CTX = "western_educated_adult_gamble_samples", "hypothetical_monetary_gambles"
_DDM_SCOPE, _DDM_CTX = "lab_two_choice_rt_samples", "two_alternative_forced_choice"
_ALPHA_SCOPE, _ALPHA_CTX = "single_sample_scale_administration", "likert_or_test_items"
_LOAD_SCOPE, _LOAD_CTX = "adult_learners_working_memory_samples", "instructional_material_chunk_counting"


# ======================================================================================
# Normal distribution (pure stdlib)
# ======================================================================================
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(z: float) -> float:
    """Phi(z) = erfc(-z/sqrt2)/2 (relative accuracy in both tails)."""
    return 0.5 * math.erfc(-_finite(z, "z") / _SQRT2)


def norm_pdf(z: float) -> float:
    z = _finite(z, "z")
    return math.exp(-0.5 * z * z) / _SQRT2PI


_ACK_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_ACK_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01)
_ACK_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
          -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_ACK_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
_P_LOW = 0.02425


def _ppf_lower(p: float) -> float:
    """Quantile for 0 < p <= 0.5: Acklam's rational approximation, then two Halley steps."""
    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        c, d = _ACK_C, _ACK_D
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    else:
        q = p - 0.5
        r = q * q
        a, b = _ACK_A, _ACK_B
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    for _ in range(2):
        pdf = norm_pdf(x)
        if pdf < 1e-300:
            break
        e = 0.5 * math.erfc(-x / _SQRT2) - p
        u = e / pdf
        x = x - u / (1.0 + 0.5 * x * u)  # Halley
    return x


def norm_ppf(p: float) -> float:
    """Inverse normal CDF for p in (0, 1); |error| < 1e-14 (relative in the tails)."""
    p = _finite(p, "p")
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in the open interval (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return _ppf_lower(p)
    return -_ppf_lower(1.0 - p)  # 1 - p is exact for p >= 0.5


# ======================================================================================
# Signal detection theory
# ======================================================================================
_SDT_CORRECTIONS = ("hautus", "hautus_always", "macmillan", "none")
_Z975 = norm_ppf(0.975)


@dataclass(frozen=True)
class SDTResult:
    hits: int
    misses: int
    false_alarms: int
    correct_rejections: int
    correction: str
    correction_applied: bool
    hit_rate: float
    false_alarm_rate: float
    z_hit: float
    z_false_alarm: float
    d_prime: float
    criterion_c: float
    beta: float
    ln_beta: float
    auc: float
    se_d_prime: float
    ci95_d_prime: tuple[float, float]
    epistemic_guard: EpistemicGuard
    timestamp_et: str


def _count(x: Any, name: str) -> int:
    if not _is_int(x) or x < 0:
        raise ValueError(f"{name} must be a non-negative int, got {x!r}")
    return int(x)


def compute_sdt(hits: int, misses: int, false_alarms: int, correct_rejections: int,
                correction: str = "hautus", cultural_scope: str = _SDT_SCOPE,
                sample_context: str = _SDT_CTX) -> SDTResult:
    if correction not in _SDT_CORRECTIONS:
        raise ValueError(f"correction must be one of {_SDT_CORRECTIONS}, got {correction!r}")
    h, m, f, c = (_count(hits, "hits"), _count(misses, "misses"),
                  _count(false_alarms, "false_alarms"), _count(correct_rejections, "correct_rejections"))
    ns, nn = h + m, f + c
    if ns == 0 or nn == 0:
        raise ValueError("need at least one signal trial (hits+misses) and one noise trial (false_alarms+correct_rejections)")
    raw_h, raw_f = h / ns, f / nn
    extreme = raw_h in (0.0, 1.0) or raw_f in (0.0, 1.0)
    applied = False
    hh, ff, n_s, n_n = float(h), float(f), float(ns), float(nn)
    if correction == "none":
        if extreme:
            raise ValueError("hit or false-alarm rate is 0 or 1; z-transform undefined (choose a correction)")
        rate_h, rate_f = raw_h, raw_f
    elif correction in ("hautus", "hautus_always"):
        if correction == "hautus_always" or extreme:
            applied = True
            hh, ff, n_s, n_n = h + 0.5, f + 0.5, ns + 1.0, nn + 1.0
        rate_h, rate_f = hh / n_s, ff / n_n
    else:  # macmillan: replace 0 with 1/(2N), 1 with 1 - 1/(2N)
        def adj(r: float, n: int) -> float:
            if r == 0.0:
                return 1.0 / (2.0 * n)
            if r == 1.0:
                return 1.0 - 1.0 / (2.0 * n)
            return r
        rate_h, rate_f = adj(raw_h, ns), adj(raw_f, nn)
        applied = (rate_h, rate_f) != (raw_h, raw_f)
    zh, zf = norm_ppf(rate_h), norm_ppf(rate_f)
    d_prime = zh - zf
    crit = -0.5 * (zh + zf)
    ln_beta = 0.5 * (zf * zf - zh * zh)
    # Gourevitch & Galanter (1967): Var(d') = H(1-H)/(Ns phi(zH)^2) + F(1-F)/(Nn phi(zF)^2)
    var = rate_h * (1.0 - rate_h) / (n_s * norm_pdf(zh) ** 2) + rate_f * (1.0 - rate_f) / (n_n * norm_pdf(zf) ** 2)
    se = math.sqrt(var)
    ci = (d_prime - _Z975 * se, d_prime + _Z975 * se)
    caveats = [
        "equal-variance Gaussian signal-detection model assumed",
        "asymptotic (Gourevitch-Galanter) standard error; unreliable for few trials or extreme rates",
        "estimates describe this observer sample and task, not a universal property of people",
    ]
    if applied:
        caveats.append(f"extreme-rate correction applied ({correction}); d' is biased toward 0")
    guard = EpistemicGuard(cultural_scope, sample_context, 0.95, ci, tuple(caveats))
    return SDTResult(h, m, f, c, correction, applied, rate_h, rate_f, zh, zf, d_prime, crit,
                     math.exp(ln_beta), ln_beta, norm_cdf(d_prime / _SQRT2), se, ci, guard, now_et_iso())


# ======================================================================================
# Cumulative prospect theory
# ======================================================================================
@dataclass(frozen=True)
class ProspectParams:
    alpha: float = 0.88
    beta: float = 0.88
    lambda_loss: float = 2.25
    gamma_gain: float = 0.61
    gamma_loss: float = 0.69

    def __post_init__(self) -> None:
        for n in ("alpha", "beta", "lambda_loss", "gamma_gain", "gamma_loss"):
            if _finite(getattr(self, n), n) <= 0.0:
                raise ValueError(f"{n} must be > 0")


def prospect_value(x: float, params: Optional[ProspectParams] = None) -> float:
    p = params or ProspectParams()
    x = _finite(x, "x")
    if x >= 0.0:
        return x ** p.alpha
    return -p.lambda_loss * ((-x) ** p.beta)


def probability_weight(p: float, gamma: float) -> float:
    """Tversky-Kahneman weighting p^g / (p^g + (1-p)^g)^(1/g); exact at 0 and 1."""
    p = _finite(p, "p")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be within [0, 1]")
    if _finite(gamma, "gamma") <= 0.0:
        raise ValueError("gamma must be > 0")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    pg = p ** gamma
    return pg / (pg + (1.0 - p) ** gamma) ** (1.0 / gamma)


def _cpt_value(outcomes: Sequence[tuple[float, float]], prm: ProspectParams) -> tuple[float, list[tuple[float, float, float]]]:
    gains = sorted((o for o in outcomes if o[0] >= 0.0), key=lambda o: -o[0])  # best first
    losses = sorted((o for o in outcomes if o[0] < 0.0), key=lambda o: o[0])    # worst first
    total = 0.0
    weights: list[tuple[float, float, float]] = []
    for group, gamma, sign in ((gains, prm.gamma_gain, 1), (losses, prm.gamma_loss, -1)):
        cum_prev = 0.0
        w_prev = 0.0
        for x, p in group:
            cum = min(1.0, cum_prev + p)
            w_now = probability_weight(cum, gamma)
            pi = w_now - w_prev
            total += pi * prospect_value(x, prm)
            weights.append((x, p, pi))
            cum_prev, w_prev = cum, w_now
    return total, weights


def _value_inverse(value: float, prm: ProspectParams) -> float:
    if value >= 0.0:
        return value ** (1.0 / prm.alpha)
    return -((-value / prm.lambda_loss) ** (1.0 / prm.beta))


@dataclass(frozen=True)
class ProspectEvaluation:
    outcomes: tuple[tuple[float, float], ...]
    params: ProspectParams
    expected_value: float
    cpt_value: float
    certainty_equivalent: float
    certainty_equivalent_interval: tuple[float, float]
    loss_aversion_ratio: float
    reference_magnitude: float
    decision_weights: tuple[tuple[float, float, float], ...]  # (outcome, probability, decision weight)
    epistemic_guard: EpistemicGuard
    timestamp_et: str


def evaluate_prospect(outcomes: Sequence[tuple[float, float]], params: Optional[ProspectParams] = None,
                      cultural_scope: str = _CPT_SCOPE, sample_context: str = _CPT_CTX,
                      param_relative_uncertainty: float = 0.10,
                      reference_magnitude: Optional[float] = None) -> ProspectEvaluation:
    prm = params or ProspectParams()
    outs = tuple((_finite(x, "outcome"), _finite(p, "probability")) for x, p in outcomes)
    if not outs:
        raise ValueError("outcomes must be non-empty")
    if any(not (0.0 <= p <= 1.0) for _, p in outs):
        raise ValueError("probabilities must be within [0, 1]")
    if abs(math.fsum(p for _, p in outs) - 1.0) > 1e-6:
        raise ValueError("probabilities must sum to 1 (tolerance 1e-6)")
    if not (0.0 <= _finite(param_relative_uncertainty, "param_relative_uncertainty") < 1.0):
        raise ValueError("param_relative_uncertainty must be in [0, 1)")
    ev = math.fsum(x * p for x, p in outs)
    v, weights = _cpt_value(outs, prm)
    ce = _value_inverse(v, prm)
    if reference_magnitude is None:
        ref = math.fsum(abs(x) * p for x, p in outs)
        ref = ref if ref > 0.0 else 1.0
    else:
        ref = _finite(reference_magnitude, "reference_magnitude")
        if ref <= 0.0:
            raise ValueError("reference_magnitude must be > 0")
    loss_aversion = -prospect_value(-ref, prm) / prospect_value(ref, prm)  # lambda * ref^(beta - alpha)
    # Parameter-sensitivity envelope: every corner of +/- r relative perturbation of the 5 parameters.
    r = param_relative_uncertainty
    names = ("alpha", "beta", "lambda_loss", "gamma_gain", "gamma_loss")
    base = [getattr(prm, n) for n in names]
    vals = [v]
    ces = [ce]
    for mask in range(32):
        pert = ProspectParams(*[b * (1.0 + (r if (mask >> i) & 1 else -r)) for i, b in enumerate(base)])
        vv, _ = _cpt_value(outs, pert)
        vals.append(vv)
        ces.append(_value_inverse(vv, pert))
    interval = (min(vals), max(vals))
    guard = EpistemicGuard(
        cultural_scope, sample_context, 0.95, interval,
        ("interval is a parameter-sensitivity envelope (+/- relative perturbation of all five CPT parameters), "
         "not a sampling confidence interval",
         "Tversky-Kahneman (1992) median parameters come from a small student sample; individuals and cultures differ",
         "gains/losses defined relative to a zero reference point; reference dependence not modelled"),
    )
    return ProspectEvaluation(outs, prm, ev, v, ce, (min(ces), max(ces)), loss_aversion, ref, tuple(weights), guard,
                              now_et_iso())


# ======================================================================================
# Drift-diffusion model (analytical, two boundaries)
# ======================================================================================
@dataclass(frozen=True)
class DDMParams:
    drift_v: float
    boundary_a: float
    start_z: Optional[float] = None
    noise_sigma: float = 1.0
    non_decision_t0: float = 0.25

    def __post_init__(self) -> None:
        _finite(self.drift_v, "drift_v")
        if _finite(self.boundary_a, "boundary_a") <= 0.0:
            raise ValueError("boundary_a must be > 0")
        if _finite(self.noise_sigma, "noise_sigma") <= 0.0:
            raise ValueError("noise_sigma must be > 0")
        if _finite(self.non_decision_t0, "non_decision_t0") < 0.0:
            raise ValueError("non_decision_t0 must be >= 0")
        z = self.boundary_a / 2.0 if self.start_z is None else _finite(self.start_z, "start_z")
        if not (0.0 < z < self.boundary_a):
            raise ValueError("start_z must satisfy 0 < start_z < boundary_a")
        object.__setattr__(self, "start_z", z)


def ddm_p_upper(drift_v: float, boundary_a: float, start_z: float, noise_sigma: float = 1.0) -> float:
    """P(upper) = (1 - e^{-xi z}) / (1 - e^{-xi a}), xi = 2 v / sigma^2 (overflow-safe, z/a at v = 0)."""
    xi = 2.0 * drift_v / (noise_sigma * noise_sigma)
    a, z = boundary_a, start_z
    if xi == 0.0:
        return z / a
    eta = abs(xi)
    den = math.expm1(-eta * a)
    if den == 0.0:
        return z / a
    ratio = math.expm1(-eta * z) / den  # (1 - e^{-eta z}) / (1 - e^{-eta a}) in (0, 1]
    if xi > 0.0:
        p = ratio
    else:  # xi < 0: multiply numerator and denominator by e^{-eta a}
        p = math.exp(-eta * (a - z)) * ratio
    return min(1.0, max(0.0, p))


def _f_series(n: int) -> list[float]:
    """Taylor coefficients of f(u) = (1 - e^{-u}) / u = sum_k (-1)^k u^k / (k + 1)!."""
    return [(-1.0) ** k / math.factorial(k + 1) for k in range(n + 1)]


_TAYLOR_THRESHOLD = 1.0e-4


def ddm_mean_decision_time(drift_v: float, boundary_a: float, start_z: float, noise_sigma: float = 1.0) -> float:
    """E[T_dec]. Away from v = 0: (a P(upper) - z) / v.  For |xi a| < 1e-4: exact 4th-order Taylor
    expansion in xi (xi = 2v/sigma^2), C-infinity across v = 0 and -> z (a - z) / sigma^2."""
    s2 = noise_sigma * noise_sigma
    xi = 2.0 * drift_v / s2
    a, z = boundary_a, start_z
    if abs(xi * a) < _TAYLOR_THRESHOLD:
        # P(upper) = (z/a) f(xi z) / f(xi a); r = series of f(xi z)/f(xi a) in xi (r_0 = 1).
        fc = _f_series(5)
        A = [fc[k] * z ** k for k in range(6)]
        B = [fc[k] * a ** k for k in range(6)]
        r = [1.0]
        for n in range(1, 6):
            r.append(A[n] - math.fsum(B[k] * r[n - k] for k in range(1, n + 1)))
        # (a P - z) / v = (2 / sigma^2) z (R(xi) - 1) / xi
        poly = math.fsum(r[k] * xi ** (k - 1) for k in range(1, 6))
        return (2.0 / s2) * z * poly
    return (a * ddm_p_upper(drift_v, a, z, noise_sigma) - z) / drift_v


@dataclass(frozen=True)
class DDMResult:
    params: DDMParams
    xi: float
    p_upper: float
    p_lower: float
    mean_decision_time: float
    mean_rt: float
    speed_accuracy_sensitivity: float  # d accuracy / d mean_rt when scaling the boundary (z/a fixed)
    mean_rt_interval: tuple[float, float]
    epistemic_guard: EpistemicGuard
    timestamp_et: str


def _ddm_core(v: float, a: float, z: float, sigma: float, t0: float) -> tuple[float, float, float]:
    p_up = ddm_p_upper(v, a, z, sigma)
    p_lo = ddm_p_upper(-v, a, a - z, sigma)  # exact lower-boundary probability by mirror symmetry
    return p_up, p_lo, t0 + ddm_mean_decision_time(v, a, z, sigma)


def solve_ddm(params: DDMParams, cultural_scope: str = _DDM_SCOPE, sample_context: str = _DDM_CTX,
              param_relative_uncertainty: float = 0.10) -> DDMResult:
    if not (0.0 <= _finite(param_relative_uncertainty, "param_relative_uncertainty") < 1.0):
        raise ValueError("param_relative_uncertainty must be in [0, 1)")
    v, a, z, sg, t0 = params.drift_v, params.boundary_a, float(params.start_z), params.noise_sigma, params.non_decision_t0
    p_up, p_lo, rt = _ddm_core(v, a, z, sg, t0)
    # speed-accuracy sensitivity: central difference in log-boundary with z/a fixed
    h = 1e-4
    ratio = z / a

    def acc_rt(scale: float) -> tuple[float, float]:
        aa = a * scale
        pu, pl, r = _ddm_core(v, aa, ratio * aa, sg, t0)
        return (pu if v >= 0.0 else pl), r
    (a1, r1), (a0, r0) = acc_rt(1.0 + h), acc_rt(1.0 - h)
    sens = 0.0 if r1 == r0 else (a1 - a0) / (r1 - r0)
    # uncertainty envelope: +/- relative perturbation of drift and boundary (z/a fixed)
    u = param_relative_uncertainty
    rts = [rt]
    for sv in (1.0 - u, 1.0 + u):
        for sa in (1.0 - u, 1.0 + u):
            rts.append(_ddm_core(v * sv, a * sa, ratio * a * sa, sg, t0)[2])
    interval = (min(rts), max(rts))
    guard = EpistemicGuard(
        cultural_scope, sample_context, 0.95, interval,
        ("analytical Wiener first-passage moments; assumes constant drift and no across-trial variability",
         "interval is a +/- relative parameter-sensitivity envelope on drift and boundary, not a fit confidence interval",
         "parameters are person-, task- and sample-specific and do not generalise as laws of cognition"),
    )
    return DDMResult(params, 2.0 * v / (sg * sg), p_up, p_lo, rt - t0, rt, sens, interval, guard, now_et_iso())


# ======================================================================================
# Cronbach's alpha (+ Feldt F-based confidence interval)
# ======================================================================================
def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float, y: Optional[float] = None) -> float:
    """Regularised incomplete beta I_x(a, b); ``y`` = 1 - x when supplied (avoids cancellation)."""
    y = (1.0 - x) if y is None else y
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(y)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, y) / b


def _f_cdf(f: float, d1: float, d2: float) -> float:
    if f <= 0.0:
        return 0.0
    den = d1 * f + d2
    return _betainc(d1 / 2.0, d2 / 2.0, d1 * f / den, d2 / den)


def f_quantile(q: float, d1: float, d2: float) -> float:
    """Quantile of the F(d1, d2) distribution (bisection on log F; accurate to ~1e-12 relative)."""
    if not (0.0 < q < 1.0):
        raise ValueError("q must be in (0, 1)")
    if d1 <= 0.0 or d2 <= 0.0:
        raise ValueError("degrees of freedom must be > 0")
    lo, hi = -60.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _f_cdf(math.exp(mid), d1, d2) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return math.exp(0.5 * (lo + hi))


def _sample_var(xs: Sequence[float]) -> float:
    n = len(xs)
    m = math.fsum(xs) / n
    return math.fsum((x - m) ** 2 for x in xs) / (n - 1)


def _alpha_from_columns(cols: Sequence[Sequence[float]]) -> Optional[float]:
    k = len(cols)
    if k < 2:
        return None
    n = len(cols[0])
    totals = [math.fsum(c[i] for c in cols) for i in range(n)]
    tv = _sample_var(totals)
    if tv <= 0.0:
        return None
    return (k / (k - 1.0)) * (1.0 - math.fsum(_sample_var(c) for c in cols) / tv)


@dataclass(frozen=True)
class CronbachAlphaResult:
    alpha: float
    n_respondents: int
    n_items: int
    item_variances: tuple[float, ...]
    total_variance: float
    alpha_if_deleted: tuple[Optional[float], ...]
    confidence_interval: tuple[float, float]
    ci_method: str
    epistemic_guard: EpistemicGuard
    timestamp_et: str


def compute_cronbach_alpha(item_scores: Sequence[Sequence[float]], cultural_scope: str = _ALPHA_SCOPE,
                           sample_context: str = _ALPHA_CTX, confidence_level: float = 0.95) -> CronbachAlphaResult:
    """Rows are respondents, columns are items."""
    rows = [[_finite(x, "score") for x in r] for r in item_scores]
    n = len(rows)
    if n < 2:
        raise ValueError("need at least 2 respondents (rows)")
    k = len(rows[0])
    if k < 2:
        raise ValueError("need at least 2 items (columns)")
    if any(len(r) != k for r in rows):
        raise ValueError("item_scores must be a rectangular matrix")
    if not (0.0 < _finite(confidence_level, "confidence_level") < 1.0):
        raise ValueError("confidence_level must be in (0, 1)")
    cols = [[rows[i][j] for i in range(n)] for j in range(k)]
    totals = [math.fsum(r) for r in rows]
    tv = _sample_var(totals)
    if not tv > 0.0:
        raise ValueError("total-score variance is zero; alpha undefined")
    item_vars = tuple(_sample_var(c) for c in cols)
    alpha = (k / (k - 1.0)) * (1.0 - math.fsum(item_vars) / tv)
    deleted = tuple(_alpha_from_columns([c for jj, c in enumerate(cols) if jj != j]) for j in range(k))
    # Feldt (1965): (1 - alpha_hat) / (1 - alpha) ~ F(N - 1, (N - 1)(K - 1))
    d1, d2 = float(n - 1), float((n - 1) * (k - 1))
    tail = (1.0 - confidence_level) / 2.0
    one_minus = 1.0 - alpha
    if one_minus <= 0.0:
        ci = (1.0, 1.0)
        alpha = min(alpha, 1.0)
    else:
        lo = 1.0 - one_minus * f_quantile(1.0 - tail, d1, d2)
        hi = 1.0 - one_minus * f_quantile(tail, d1, d2)
        ci = (min(lo, alpha), min(1.0, max(hi, alpha)))
    guard = EpistemicGuard(
        cultural_scope, sample_context, confidence_level, ci,
        ("alpha is a property of this sample and instrument, not of the test in general",
         "assumes essentially tau-equivalent items; alpha lower-bounds reliability otherwise",
         "Feldt interval assumes normally distributed scores and equal item covariances",
         "high alpha does not establish unidimensionality or validity"),
    )
    return CronbachAlphaResult(alpha, n, k, item_vars, tv, deleted, ci, "feldt_f", guard, now_et_iso())


# ======================================================================================
# Cognitive load
# ======================================================================================
_WM_FRAMEWORKS = {"cowan": (4.0, 1.0), "miller": (7.0, 2.0)}


@dataclass(frozen=True)
class CognitiveLoadResult:
    framework: str
    capacity_center: float
    capacity_low: float
    capacity_high: float
    intrinsic_effective: float
    extraneous: float
    germane: float
    effective_load: float
    utilization: float
    headroom_chunks: float
    overloaded: bool
    overload_certain: bool
    overload_possible: bool
    epistemic_guard: EpistemicGuard
    timestamp_et: str


def estimate_cognitive_load(intrinsic_chunks: float, extraneous_chunks: float, germane_chunks: float = 0.0,
                            expertise_chunking_factor: float = 1.0, framework: str = "cowan",
                            cultural_scope: str = _LOAD_SCOPE, sample_context: str = _LOAD_CTX) -> CognitiveLoadResult:
    """Effective load = intrinsic / chunking_factor + extraneous + germane (expertise chunks only
    the element-interactive intrinsic content; extraneous design noise is not compressed)."""
    if framework not in _WM_FRAMEWORKS:
        raise ValueError(f"framework must be one of {sorted(_WM_FRAMEWORKS)}, got {framework!r}")
    for n, x in (("intrinsic_chunks", intrinsic_chunks), ("extraneous_chunks", extraneous_chunks),
                 ("germane_chunks", germane_chunks)):
        if _finite(x, n) < 0.0:
            raise ValueError(f"{n} must be >= 0")
    if _finite(expertise_chunking_factor, "expertise_chunking_factor") <= 0.0:
        raise ValueError("expertise_chunking_factor must be > 0")
    center, spread = _WM_FRAMEWORKS[framework]
    lo_cap, hi_cap = center - spread, center + spread
    intr = intrinsic_chunks / expertise_chunking_factor
    load = intr + extraneous_chunks + germane_chunks
    util = load / center
    interval = (load / hi_cap, load / lo_cap)
    guard = EpistemicGuard(
        cultural_scope, sample_context, 0.95, interval,
        (f"interval is utilization at the {framework} capacity bounds ({lo_cap:g} to {hi_cap:g} chunks), "
         "a plausibility range rather than a fitted confidence interval",
         "chunk counts are analyst judgements; working-memory capacity varies across individuals, tasks and populations",
         "Cowan and Miller capacities are population summaries, not deterministic limits for any one learner"),
    )
    return CognitiveLoadResult(framework, center, lo_cap, hi_cap, intr, float(extraneous_chunks), float(germane_chunks),
                               load, util, center - load, load > center, load > hi_cap, load > lo_cap, guard, now_et_iso())


# ======================================================================================
# Verification suite and horizontal export
# ======================================================================================
def _dec_ddm_mean_time(v: float, a: float, z: float, s: float, prec: int = 80) -> float:
    """Independent 80-digit reference of E[T_dec] using Decimal arithmetic."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = prec
        V, A, Z, S2 = Decimal(repr(v)), Decimal(repr(a)), Decimal(repr(z)), Decimal(repr(s)) ** 2
        xi = 2 * V / S2
        p = (1 - (-xi * Z).exp()) / (1 - (-xi * A).exp())
        return float((A * p - Z) / V)


class PsychologyLab:
    DOMAIN_ID = DOMAIN_ID
    DEFAULT_STORAGE_ROOT = DEFAULT_STORAGE_ROOT
    CAPABILITIES = (
        "epistemic_guard_anti_determinism", "normal_distribution_stdlib", "signal_detection_theory",
        "cumulative_prospect_theory", "drift_diffusion_analytic", "cronbach_alpha_feldt_ci", "cognitive_load_wm",
    )

    def __init__(self, storage_root: "str | Path | None" = None) -> None:
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT

    @staticmethod
    def _p01(v: _Verdict) -> None:
        v.close(norm_cdf(0.0), 0.5, 0.0, "Phi(0)")
        v.close(norm_cdf(1.959963984540054), 0.975, 1e-15, "Phi(1.96..)")
        v.close(norm_ppf(0.975), 1.959963984540054, 1e-14, "ppf(0.975)")
        v.close(norm_ppf(0.8413447460685429), 1.0, 1e-14, "ppf(Phi(1))")
        v.close(norm_pdf(0.0), 1.0 / math.sqrt(2 * math.pi), 1e-16, "phi(0)")
        worst = 0.0
        for p in [1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 0.001, 0.02, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999999]:
            z = norm_ppf(p)
            worst = max(worst, abs(norm_cdf(z) - p) / min(p, 1.0 - p))
        v.close(worst, 0.0, 1e-13, "cdf(ppf(p)) relative round trip")
        v.close(max(abs(norm_ppf(p) + norm_ppf(1.0 - p)) for p in (0.01, 0.2, 0.37, 0.49)), 0.0, 1e-14, "ppf antisymmetry")
        v.raises(ValueError, lambda: norm_ppf(0.0), "ppf(0) rejected")
        v.raises(ValueError, lambda: norm_ppf(1.0), "ppf(1) rejected")

    @staticmethod
    def _p02(v: _Verdict) -> None:
        g = EpistemicGuard("urban_us_undergraduates", "online_study", 0.9, (0.1, 0.4), ("small n",))
        v.expect(g.is_universal_deterministic_law is False and g.uncertainty_interval == (0.1, 0.4), "valid guard")
        v.raises(AntiDeterminismViolationError, lambda: EpistemicGuard("x", "y", is_universal_deterministic_law=True),
                 "deterministic law rejected")
        for bad in ("", "   ", "universal", "ALL_HUMANS", " global_deterministic "):
            v.raises(CulturalScopeError, lambda b=bad: EpistemicGuard(b, "y"), f"scope {bad!r} rejected")
        v.raises(ValueError, lambda: EpistemicGuard("x", "y", confidence_level=1.0), "level=1 rejected")
        v.raises(ValueError, lambda: EpistemicGuard("x", "y", confidence_level=0.0), "level=0 rejected")
        v.raises(ValueError, lambda: EpistemicGuard("x", "y", uncertainty_interval=(2.0, 1.0)), "inverted interval")
        v.raises(ValueError, lambda: EpistemicGuard("x", "y", uncertainty_interval=(0.0, math.inf)), "infinite bound")
        results = [compute_sdt(40, 10, 10, 40), evaluate_prospect([(10.0, 1.0)]), solve_ddm(DDMParams(1.0, 1.0)),
                   compute_cronbach_alpha([[1, 2, 2], [2, 3, 3], [3, 3, 5], [4, 6, 5]]), estimate_cognitive_load(2, 1)]
        v.expect(all(isinstance(r.epistemic_guard, EpistemicGuard) and not r.epistemic_guard.is_universal_deterministic_law
                     and r.epistemic_guard.replication_caveats for r in results), "every result carries a populated guard")

    @staticmethod
    def _p03(v: _Verdict) -> None:
        r = compute_sdt(75, 25, 20, 80)
        zh, zf = norm_ppf(0.75), norm_ppf(0.2)
        v.close(r.d_prime, zh - zf, 1e-14, "d' = Z(H) - Z(FA)")
        v.close(r.d_prime, 1.5161, 1e-4, "d' textbook value")
        v.close(r.criterion_c, -0.5 * (zh + zf), 1e-14, "criterion c")
        v.close(r.ln_beta, r.criterion_c * r.d_prime, 1e-13, "ln beta = c d'")
        v.close(r.beta, math.exp((zf * zf - zh * zh) / 2.0), 1e-14, "beta", rel=True)
        # AUC = int Phi(d' + z) phi(z) dz by Simpson, independent of the closed form Phi(d'/sqrt2)
        n, lo, hi = 4000, -9.0, 9.0
        h = (hi - lo) / n
        s = 0.0
        for i in range(n + 1):
            z = lo + i * h
            w = 1 if i in (0, n) else (4 if i % 2 else 2)
            s += w * norm_cdf(r.d_prime + z) * norm_pdf(z)
        v.close(r.auc, s * h / 3.0, 1e-9, "AUC = Phi(d'/sqrt2) vs numeric integral")
        flip = compute_sdt(20, 80, 75, 25)
        v.close(flip.d_prime, -r.d_prime, 1e-14, "swapping signal/noise negates d'")
        sym = compute_sdt(60, 40, 40, 60)
        v.close(sym.criterion_c, 0.0, 1e-14, "symmetric observer unbiased")
        v.close(compute_sdt(50, 50, 50, 50).d_prime, 0.0, 1e-15, "chance d'=0")
        v.close(compute_sdt(50, 50, 50, 50).auc, 0.5, 1e-15, "chance AUC=.5")

    @staticmethod
    def _p04(v: _Verdict) -> None:
        r = compute_sdt(75, 25, 20, 80)
        # delta method with a numerical derivative of the quantile (independent of 1/phi(z))
        hh = 1e-6
        dH = (norm_ppf(0.75 + hh) - norm_ppf(0.75 - hh)) / (2 * hh)
        dF = (norm_ppf(0.2 + hh) - norm_ppf(0.2 - hh)) / (2 * hh)
        se = math.sqrt(dH ** 2 * 0.75 * 0.25 / 100 + dF ** 2 * 0.2 * 0.8 / 100)
        v.close(r.se_d_prime, se, 1e-7, "Gourevitch-Galanter SE vs delta method", rel=True)
        v.close(r.ci95_d_prime[1] - r.ci95_d_prime[0], 2 * 1.959963984540054 * r.se_d_prime, 1e-12, "CI width")
        v.expect(r.epistemic_guard.uncertainty_interval == r.ci95_d_prime, "guard interval = CI")
        e = compute_sdt(50, 0, 5, 45)
        v.expect(e.correction_applied and e.hit_rate == 50.5 / 51.0, "hautus triggers on H=1: (50+.5)/(50+1)")
        v.close(e.false_alarm_rate, 5.5 / 51.0, 1e-15, "hautus adds .5 to every cell")
        v.expect(not compute_sdt(30, 20, 10, 40).correction_applied, "hautus inert when no extreme rate")
        a = compute_sdt(30, 20, 10, 40, "hautus_always")
        v.close(a.hit_rate, 30.5 / 51.0, 1e-15, "hautus_always shifts regardless")
        m = compute_sdt(50, 0, 0, 50, "macmillan")
        v.close(m.hit_rate, 1 - 1 / 100.0, 1e-15, "macmillan 1-1/2N")
        v.close(m.false_alarm_rate, 1 / 100.0, 1e-15, "macmillan 1/2N")
        v.raises(ValueError, lambda: compute_sdt(50, 0, 5, 45, "none"), "none rejects rate 1")
        v.raises(ValueError, lambda: compute_sdt(10, 10, 0, 20, "none"), "none rejects rate 0")
        v.raises(ValueError, lambda: compute_sdt(10, 10, 5, 5, "bogus"), "unknown correction rejected")
        v.raises(ValueError, lambda: compute_sdt(-1, 10, 5, 5), "negative count rejected")
        v.raises(ValueError, lambda: compute_sdt(0, 0, 5, 5), "no signal trials rejected")

    @staticmethod
    def _p05(v: _Verdict) -> None:
        P = ProspectParams()
        v.close(prospect_value(100.0, P), 100.0 ** 0.88, 1e-12, "v(gain)", rel=True)
        v.close(prospect_value(-100.0, P), -2.25 * 100.0 ** 0.88, 1e-12, "v(loss)", rel=True)
        v.close(prospect_value(0.0, P), 0.0, 0.0, "v(0)")
        v.close(probability_weight(0.0, 0.61), 0.0, 0.0, "w(0)=0")
        v.close(probability_weight(1.0, 0.61), 1.0, 0.0, "w(1)=1")
        v.close(probability_weight(0.5, 1.0), 0.5, 1e-15, "w identity at gamma=1")
        v.expect(probability_weight(0.01, 0.61) > 0.01 and probability_weight(0.99, 0.61) < 0.99, "inverse-S shape")
        ws = [probability_weight(i / 200.0, 0.61) for i in range(201)]
        v.expect(all(b > a for a, b in zip(ws, ws[1:])), "w strictly increasing for gamma=.61")
        v.close(probability_weight(0.3, 0.69), 0.3 ** 0.69 / (0.3 ** 0.69 + 0.7 ** 0.69) ** (1 / 0.69), 1e-15, "w formula")
        v.close(-prospect_value(-1.0, P) / prospect_value(1.0, P), 2.25, 1e-15, "loss aversion at unit magnitude = lambda")
        v.raises(ValueError, lambda: ProspectParams(alpha=0.0), "alpha<=0 rejected")
        v.raises(ValueError, lambda: probability_weight(1.2, 0.6), "p>1 rejected")

    @staticmethod
    def _p06(v: _Verdict) -> None:
        P = ProspectParams()
        mixed = evaluate_prospect([(100.0, 0.5), (-50.0, 0.5)])
        want = probability_weight(0.5, P.gamma_gain) * 100.0 ** 0.88 - 2.25 * probability_weight(0.5, P.gamma_loss) * 50.0 ** 0.88
        v.close(mixed.cpt_value, want, 1e-12, "mixed 2-outcome CPT value", rel=True)
        v.close(mixed.expected_value, 25.0, 1e-12, "expected value")
        v.close(prospect_value(mixed.certainty_equivalent, P), mixed.cpt_value, 1e-10, "v(CE) = V")
        three = evaluate_prospect([(10.0, 0.2), (200.0, 0.3), (50.0, 0.5)])  # unsorted input
        w = probability_weight
        pi1 = w(0.3, P.gamma_gain)
        pi2 = w(0.8, P.gamma_gain) - w(0.3, P.gamma_gain)
        pi3 = 1.0 - w(0.8, P.gamma_gain)
        v.close(three.cpt_value, pi1 * 200 ** 0.88 + pi2 * 50 ** 0.88 + pi3 * 10 ** 0.88, 1e-10, "gains ranked best-first", rel=True)
        v.close(math.fsum(d[2] for d in three.decision_weights), 1.0, 1e-14, "decision weights sum to 1 (pure gains)")
        loss = evaluate_prospect([(-10.0, 0.2), (-200.0, 0.3), (-50.0, 0.5)])
        l1 = w(0.3, P.gamma_loss)
        l2 = w(0.8, P.gamma_loss) - w(0.3, P.gamma_loss)
        l3 = 1.0 - w(0.8, P.gamma_loss)
        v.close(loss.cpt_value, -2.25 * (l1 * 200 ** 0.88 + l2 * 50 ** 0.88 + l3 * 10 ** 0.88), 1e-10, "losses ranked worst-first", rel=True)
        lin = ProspectParams(1.0, 1.0, 1.0, 1.0, 1.0)
        mix2 = [(30.0, 0.25), (-10.0, 0.25), (5.0, 0.5)]
        v.close(evaluate_prospect(mix2, lin).cpt_value, 0.25 * 30 - 0.25 * 10 + 0.5 * 5, 1e-12, "linear parameters reduce to EV")
        v.close(evaluate_prospect([(40.0, 1.0)]).cpt_value, 40.0 ** 0.88, 1e-12, "sure thing = v(x)", rel=True)
        lo, hi = mixed.epistemic_guard.uncertainty_interval
        v.expect(lo <= mixed.cpt_value <= hi and lo < hi, "sensitivity envelope contains estimate")
        v.close(mixed.loss_aversion_ratio, 2.25, 1e-12, "alpha=beta => loss-aversion ratio = lambda")
        v.raises(ValueError, lambda: evaluate_prospect([(1.0, 0.5), (2.0, 0.4)]), "sum != 1 rejected")
        v.raises(ValueError, lambda: evaluate_prospect([(1.0, 1.5), (2.0, -0.5)]), "p outside [0,1] rejected")

    @staticmethod
    def _p07(v: _Verdict) -> None:
        for vd, a, sg in ((0.8, 1.5, 1.0), (-0.6, 2.0, 1.3), (2.0, 1.0, 0.7)):
            z0 = 0.4 * a
            h = 1e-3 * a

            def pu(z: float) -> float:
                return solve_ddm(DDMParams(vd, a, z, sg, 0.0)).p_upper

            def et(z: float) -> float:
                return solve_ddm(DDMParams(vd, a, z, sg, 0.0)).mean_decision_time
            # Backward Kolmogorov equations: (s^2/2) f'' + v f' = 0 (P) and = -1 (T)
            p2 = (pu(z0 + h) - 2 * pu(z0) + pu(z0 - h)) / h ** 2
            p1 = (pu(z0 + h) - pu(z0 - h)) / (2 * h)
            t2 = (et(z0 + h) - 2 * et(z0) + et(z0 - h)) / h ** 2
            t1 = (et(z0 + h) - et(z0 - h)) / (2 * h)
            v.close(sg * sg / 2 * p2 + vd * p1, 0.0, 1e-5, "P satisfies backward ODE")
            v.close(sg * sg / 2 * t2 + vd * t1 + 1.0, 0.0, 1e-5, "E[T] satisfies backward ODE")
            r = solve_ddm(DDMParams(vd, a, z0, sg, 0.0))
            v.close(r.p_upper + r.p_lower, 1.0, 1e-14, "P(upper)+P(lower)=1")
        r0 = solve_ddm(DDMParams(0.0, 2.0, 0.5, 1.0, 0.3))
        v.close(r0.p_upper, 0.25, 1e-15, "P(upper) = z/a at v=0")
        v.close(r0.mean_rt, 0.3 + 0.5 * 1.5, 1e-14, "mean RT at v=0 = t0 + z(a-z)/s^2")
        v.close(solve_ddm(DDMParams(1e4, 2.0)).p_upper, 1.0, 1e-15, "huge drift: no overflow")
        v.close(solve_ddm(DDMParams(-1e4, 2.0)).p_upper, 0.0, 1e-15, "huge negative drift: no overflow")
        sym = solve_ddm(DDMParams(0.7, 1.2))
        mirror = solve_ddm(DDMParams(-0.7, 1.2))
        v.close(sym.p_upper, mirror.p_lower, 1e-15, "drift sign mirror symmetry")
        v.close(sym.mean_rt, mirror.mean_rt, 1e-14, "unbiased start: mean RT even in drift")
        hi_a = solve_ddm(DDMParams(1.0, 2.0))
        lo_a = solve_ddm(DDMParams(1.0, 1.0))
        v.expect(hi_a.p_upper > lo_a.p_upper and hi_a.mean_rt > lo_a.mean_rt, "speed-accuracy trade-off direction")
        v.expect(hi_a.speed_accuracy_sensitivity > 0.0, "positive speed-accuracy sensitivity")
        v.raises(ValueError, lambda: DDMParams(1.0, 0.0), "a<=0 rejected")
        v.raises(ValueError, lambda: DDMParams(1.0, 1.0, 1.0), "z=a rejected")
        v.raises(ValueError, lambda: DDMParams(1.0, 1.0, noise_sigma=0.0), "sigma<=0 rejected")
        v.raises(ValueError, lambda: DDMParams(1.0, 1.0, non_decision_t0=-0.1), "t0<0 rejected")

    @staticmethod
    def _p08(v: _Verdict) -> None:
        a, z, s = 1.7, 0.6, 0.9
        limit = z * (a - z) / (s * s)
        v.close(ddm_mean_decision_time(0.0, a, z, s), limit, 1e-15, "v=0 limit z(a-z)/s^2", rel=True)
        for vd in (1e-14, -1e-14, 1e-9, -1e-7, 1e-5, -1e-5):
            v.close(ddm_mean_decision_time(vd, a, z, s), _dec_ddm_mean_time(vd, a, z, s), 1e-13,
                    f"Taylor branch v={vd:g} vs 80-digit reference", rel=True)
        xi_a_edge = 1.0e-4 * s * s / (2.0 * a)  # |xi a| = 1e-4 exactly at the branch switch
        for sign in (1.0, -1.0):
            for f in (0.999999, 1.000001, 1.5, 10.0, 1000.0):
                vd = sign * xi_a_edge * f
                v.close(ddm_mean_decision_time(vd, a, z, s), _dec_ddm_mean_time(vd, a, z, s), 1e-10,
                        "continuity across Taylor threshold", rel=True)
        vs = [(-3 + i * 0.5) * 1e-5 for i in range(13)]
        ts = [ddm_mean_decision_time(x, a, z, s) for x in vs]
        v.expect(all(math.isfinite(t) and t > 0.0 for t in ts), "finite positive times near v=0")
        d2 = [ts[i - 1] - 2 * ts[i] + ts[i + 1] for i in range(1, len(ts) - 1)]
        v.expect(max(abs(x) for x in d2) < 1e-8, "second differences tiny: smooth through v=0")
        v.close(ddm_mean_decision_time(0.5, 2.0, 1.0, 1.0), (2.0 * ddm_p_upper(0.5, 2.0, 1.0) - 1.0) / 0.5, 1e-15,
                "direct branch formula", rel=True)

    @staticmethod
    def _p09(v: _Verdict) -> None:
        data = [[3, 4, 3, 5], [2, 2, 3, 3], [5, 5, 4, 5], [1, 2, 2, 1], [4, 3, 4, 4], [2, 3, 2, 2], [4, 5, 5, 4]]
        r = compute_cronbach_alpha(data)
        k, n = 4, len(data)
        mean = [sum(row[j] for row in data) / n for j in range(k)]
        cov = [[sum((row[i] - mean[i]) * (row[j] - mean[j]) for row in data) / (n - 1) for j in range(k)] for i in range(k)]
        off = sum(cov[i][j] for i in range(k) for j in range(k) if i != j)
        tot = sum(cov[i][j] for i in range(k) for j in range(k))
        v.close(r.alpha, k / (k - 1.0) * off / tot, 1e-12, "alpha = K/(K-1) * sum offdiag cov / total var")
        v.close(r.total_variance, tot, 1e-12, "total variance = sum of covariance matrix")
        v.close(compute_cronbach_alpha([[1, 1], [2, 2], [3, 3], [5, 5]]).alpha, 1.0, 1e-14, "identical items => alpha 1")
        v.close(compute_cronbach_alpha([[1, 2], [2, 2], [3, 2], [4, 2]]).alpha, 0.0, 1e-14, "uncorrelated (constant) item => 0")
        for j, got in enumerate(r.alpha_if_deleted):
            sub = [[x for jj, x in enumerate(row) if jj != j] for row in data]
            v.close(got if got is not None else math.nan, compute_cronbach_alpha(sub).alpha, 1e-12, f"alpha if item {j} deleted")
        lo, hi = r.confidence_interval
        v.expect(lo < r.alpha < hi <= 1.0 and math.isfinite(lo), "Feldt CI brackets alpha, upper <= 1, finite")
        v.close(f_quantile(0.975, 1, 1), 647.7890, 5e-4, "F(1,1) 97.5% quantile (table)")
        v.close(f_quantile(0.975, 5, 10), 4.2361, 5e-4, "F(5,10) 97.5% quantile (table)")
        v.close(f_quantile(0.95, 3, 20), 3.0984, 5e-4, "F(3,20) 95% quantile (table)")
        v.expect(compute_cronbach_alpha([[1, 2], [2, 4], [4, 3]]).alpha_if_deleted == (None, None), "K=2 deletion undefined")
        v.raises(ValueError, lambda: compute_cronbach_alpha([[1, 2]]), "N<2 rejected")
        v.raises(ValueError, lambda: compute_cronbach_alpha([[1], [2]]), "K<2 rejected")
        v.raises(ValueError, lambda: compute_cronbach_alpha([[1, 2], [3]]), "ragged rejected")
        v.raises(ValueError, lambda: compute_cronbach_alpha([[2, 2], [2, 2], [2, 2]]), "zero total variance rejected")

    @staticmethod
    def _p10(v: _Verdict) -> None:
        r = estimate_cognitive_load(3.0, 1.0, 0.5, 1.5, "cowan")
        v.close(r.effective_load, 3.0 / 1.5 + 1.0 + 0.5, 1e-15, "effective load")
        v.close(r.utilization, 3.5 / 4.0, 1e-15, "utilization = load / capacity")
        v.expect(not r.overloaded and r.headroom_chunks == 0.5, "within capacity")
        v.close(r.epistemic_guard.uncertainty_interval[0], 3.5 / 5.0, 1e-15, "interval low = load / (4+1)")
        v.close(r.epistemic_guard.uncertainty_interval[1], 3.5 / 3.0, 1e-15, "interval high = load / (4-1)")
        o = estimate_cognitive_load(6.0, 2.0)
        v.expect(o.overloaded and o.overload_certain and o.overload_possible, "8 chunks overload Cowan 4+-1")
        m = estimate_cognitive_load(6.0, 2.0, framework="miller")
        v.expect(m.overloaded and not m.overload_certain and m.capacity_center == 7.0 and m.capacity_low == 5.0, "Miller 7+-2")
        mid = estimate_cognitive_load(4.5, 0.0)
        v.expect(mid.overloaded and not mid.overload_certain and mid.overload_possible, "between center and upper bound")
        exp = estimate_cognitive_load(6.0, 0.0, expertise_chunking_factor=3.0)
        v.close(exp.effective_load, 2.0, 1e-15, "expertise chunking compresses intrinsic load")
        v.expect(exp.utilization < o.utilization, "expert load lower")
        v.raises(ValueError, lambda: estimate_cognitive_load(1, 1, framework="baddeley"), "unknown framework")
        v.raises(ValueError, lambda: estimate_cognitive_load(-1, 1), "negative chunks rejected")
        v.raises(ValueError, lambda: estimate_cognitive_load(1, 1, expertise_chunking_factor=0.0), "factor 0 rejected")
        v.raises(CulturalScopeError, lambda: estimate_cognitive_load(1, 1, cultural_scope="universal"), "universal scope blocked")

    def run_psych_comp_10(self) -> DomainVerificationReport:
        checks = (
            ("PSY-C01", "Normal cdf/pdf/ppf accuracy", self._p01),
            ("PSY-C02", "Epistemic guard & anti-determinism", self._p02),
            ("PSY-C03", "SDT identities (d', c, beta, AUC)", self._p03),
            ("PSY-C04", "SDT standard error & rate corrections", self._p04),
            ("PSY-C05", "Prospect value & probability weighting", self._p05),
            ("PSY-C06", "Cumulative prospect theory rank-dependent value", self._p06),
            ("PSY-C07", "DDM choice probability & backward-equation residuals", self._p07),
            ("PSY-C08", "DDM v->0 Taylor stability vs 80-digit reference", self._p08),
            ("PSY-C09", "Cronbach alpha, alpha-if-deleted & Feldt CI", self._p09),
            ("PSY-C10", "Cognitive load (Cowan / Miller)", self._p10),
        )
        return DomainVerificationReport(DOMAIN_ID, "Psych-Comp-10", tuple(_run_check(*c) for c in checks), now_et_iso())

    def export_horizontal(self, register_with_sdk: bool = False) -> dict[str, Any]:
        report = self.run_psych_comp_10()
        stable = {
            "domain_id": DOMAIN_ID,
            "storage_root": str(self.storage_root),
            "capabilities": list(self.CAPABILITIES),
            "checks": [(c.check_id, c.passed, c.assertions) for c in report.checks],
        }
        out: dict[str, Any] = {
            "domain_id": DOMAIN_ID,
            "storage_root": str(self.storage_root),
            "generated_at_et": now_et_iso(),
            "verification_suite": report.to_dict(),
            "capabilities": list(self.CAPABILITIES),
            "sha256": _canonical_sha256(stable),
        }
        if register_with_sdk:
            out["sdk_registration"] = _try_register_with_sdk(DOMAIN_ID, {k: out[k] for k in ("domain_id", "capabilities", "sha256")})
        return out

    def save_export(self, path: "str | Path") -> Path:
        """Write the export JSON to an explicit path (never implicit; never at import)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.export_horizontal(), indent=2, sort_keys=True), encoding="utf-8")
        return p
