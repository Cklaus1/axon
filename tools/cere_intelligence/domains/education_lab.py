"""Education lab: IRT / CAT, Bayesian Knowledge Tracing, SM-2 spaced repetition and curriculum DAGs.

Pure stdlib, deterministic. Heavy storage defaults to the UGREEN NAS; nothing is written unless an
explicit save method is called. All timestamps are America/New_York.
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


DOMAIN_ID = "education"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/education")
SE_CAP = 1.0e6  # finite stand-in for "no information" standard errors in AbilityEstimate

__all__ = [
    "DOMAIN_ID", "DEFAULT_STORAGE_ROOT", "ET", "now_et", "now_et_iso",
    "IRTItem", "irt_probability", "fisher_item_information", "test_information", "standard_error",
    "AbilityEstimate", "estimate_ability_mle", "CATStep", "CATTrace", "ComputerizedAdaptiveTester",
    "BKTParams", "BKTTrace", "bkt_update", "bkt_posterior", "predict_correct", "trace_bkt_sequence",
    "SM2State", "SM2ReviewResult", "sm2_review", "ebbinghaus_retention", "optimal_review_interval",
    "update_stability", "CyclicPrerequisiteError", "CurriculumSkill", "CurriculumPlan", "CurriculumDAG",
    "CheckResult", "DomainVerificationReport", "EducationLab",
]


# ======================================================================================
# Item Response Theory
# ======================================================================================
_IRT_MODELS = ("1PL", "2PL", "3PL")


@dataclass(frozen=True)
class IRTItem:
    item_id: str
    difficulty_b: float
    discrimination_a: float = 1.0
    guessing_c: float = 0.0
    skill_id: str = ""
    model: str = "3PL"

    def __post_init__(self) -> None:
        _nonempty_str(self.item_id, "item_id")
        _finite(self.difficulty_b, "difficulty_b")
        a = _finite(self.discrimination_a, "discrimination_a")
        c = _finite(self.guessing_c, "guessing_c")
        if a <= 0.0:
            raise ValueError(f"discrimination_a must be > 0, got {a}")
        if not (0.0 <= c < 1.0):
            raise ValueError(f"guessing_c must satisfy 0 <= c < 1, got {c}")
        if self.model not in _IRT_MODELS:
            raise ValueError(f"model must be one of {_IRT_MODELS}, got {self.model!r}")
        if self.model == "1PL" and (a != 1.0 or c != 0.0):
            raise ValueError("1PL items require discrimination_a == 1.0 and guessing_c == 0.0")
        if self.model == "2PL" and c != 0.0:
            raise ValueError("2PL items require guessing_c == 0.0")


def _logistic(z: float) -> float:
    """Overflow-safe 1 / (1 + exp(-z))."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _log_logistic(z: float) -> float:
    """log(1 / (1 + exp(-z))) without overflow."""
    if z >= 0.0:
        return -math.log1p(math.exp(-z))
    return z - math.log1p(math.exp(z))


def irt_probability(theta: float, item: IRTItem) -> float:
    """P(correct | theta) = c + (1 - c) / (1 + exp(-a (theta - b)))."""
    _finite(theta, "theta")
    z = item.discrimination_a * (theta - item.difficulty_b)
    c = item.guessing_c
    return c + (1.0 - c) * _logistic(z)


def fisher_item_information(theta: float, item: IRTItem) -> float:
    """Exact 3PL Fisher information a^2 ((P-c)/(1-c))^2 (1-P)/P (0 where P underflows)."""
    _finite(theta, "theta")
    a, c = item.discrimination_a, item.guessing_c
    z = a * (theta - item.difficulty_b)
    big_l = _logistic(z)
    p = c + (1.0 - c) * big_l
    if p <= 0.0:
        return 0.0
    q = (1.0 - c) * _logistic(-z)  # 1 - P computed without cancellation
    return (a * a) * (big_l * big_l) * q / p


def test_information(theta: float, items: Iterable[IRTItem]) -> float:
    return math.fsum(fisher_item_information(theta, it) for it in items)


# pytest must not mistake the public API function for a test
test_information.__test__ = False  # type: ignore[attr-defined]


def standard_error(theta: float, items: Iterable[IRTItem]) -> float:
    info = test_information(theta, items)
    return math.inf if info <= 0.0 else 1.0 / math.sqrt(info)


def _loglik(theta: float, responses: Sequence[tuple[IRTItem, int]]) -> float:
    terms: list[float] = []
    for it, r in responses:
        a, c = it.discrimination_a, it.guessing_c
        z = a * (theta - it.difficulty_b)
        if r == 1:
            terms.append(_log_logistic(z) if c == 0.0 else math.log(c + (1.0 - c) * _logistic(z)))
        else:
            terms.append(math.log1p(-c) + _log_logistic(-z))
    return math.fsum(terms)


def _score(theta: float, responses: Sequence[tuple[IRTItem, int]]) -> float:
    """Exact d logL / d theta = sum a L (r - P) / P  with L = logistic(a (theta - b))."""
    terms: list[float] = []
    for it, r in responses:
        a, c = it.discrimination_a, it.guessing_c
        big_l = _logistic(a * (theta - it.difficulty_b))
        p = c + (1.0 - c) * big_l
        if p > 0.0:
            terms.append(a * big_l * (r - p) / p)
    return math.fsum(terms)


@dataclass(frozen=True)
class AbilityEstimate:
    theta_hat: float
    standard_error: float
    log_likelihood: float
    converged: bool
    boundary_clamped: bool
    n_items: int
    n_correct: int
    iterations: int
    timestamp_et: str


def estimate_ability_mle(
    responses: Sequence[tuple[IRTItem, int]],
    theta_bounds: tuple[float, float] = (-4.0, 4.0),
    grid_points: int = 161,
    newton_steps: int = 25,
    tol: float = 1e-7,
) -> AbilityEstimate:
    """Maximum-likelihood ability: global grid search + safeguarded Newton / bisection."""
    resp = list(responses)
    if not resp:
        raise ValueError("responses must be non-empty")
    for it, r in resp:
        if not isinstance(it, IRTItem):
            raise ValueError("responses must be (IRTItem, 0|1) pairs")
        if r not in (0, 1):
            raise ValueError(f"response must be 0 or 1, got {r!r}")
    lo_b, hi_b = _finite(theta_bounds[0], "theta_bounds[0]"), _finite(theta_bounds[1], "theta_bounds[1]")
    if not lo_b < hi_b:
        raise ValueError("theta_bounds must satisfy lo < hi")
    if not _is_int(grid_points) or grid_points < 3:
        raise ValueError("grid_points must be an int >= 3")
    if not _is_int(newton_steps) or newton_steps < 1:
        raise ValueError("newton_steps must be an int >= 1")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be finite and > 0")

    items = [it for it, _ in resp]
    n_correct = sum(int(r) for _, r in resp)
    h = (hi_b - lo_b) / (grid_points - 1)
    grid = [lo_b + i * h for i in range(grid_points)]
    grid[-1] = hi_b
    lls = [_loglik(t, resp) for t in grid]
    best = max(range(grid_points), key=lambda i: (lls[i], -i))  # first maximum wins

    def finish(theta: float, converged: bool, clamped: bool, iters: int) -> AbilityEstimate:
        se = min(standard_error(theta, items), SE_CAP)
        return AbilityEstimate(
            theta_hat=float(theta), standard_error=float(se), log_likelihood=_loglik(theta, resp),
            converged=converged, boundary_clamped=clamped, n_items=len(resp), n_correct=n_correct,
            iterations=iters, timestamp_et=now_et_iso(),
        )

    # Boundary maximum with the likelihood still rising outward => clamp (e.g. all-0 / all-1).
    if best == 0 and _score(lo_b, resp) <= 0.0:
        return finish(lo_b, True, True, 0)
    if best == grid_points - 1 and _score(hi_b, resp) >= 0.0:
        return finish(hi_b, True, True, 0)

    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, grid_points - 1)]
    theta = grid[best]
    converged = False
    iters = 0
    for iters in range(1, newton_steps + 1):
        s = _score(theta, resp)
        if abs(s) <= tol:
            converged = True
            break
        if s > 0.0:
            lo = max(lo, theta)
        else:
            hi = min(hi, theta)
        info = test_information(theta, items)
        step_ok = False
        if info > 1e-12:
            cand = theta + s / info  # Fisher scoring step
            if lo < cand < hi:
                step_ok = True
        new_theta = cand if step_ok else 0.5 * (lo + hi)  # bisection safeguard
        if abs(new_theta - theta) <= tol * 1e-2:
            theta = new_theta
            converged = abs(_score(theta, resp)) <= max(tol, 1e-5) or (hi - lo) <= tol
            break
        theta = new_theta
    else:
        converged = abs(_score(theta, resp)) <= max(tol, 1e-5)
    # Final polish by pure bisection if Newton ran out of budget but a sign change is bracketed.
    if not converged:
        a, b = lo, hi
        if _score(a, resp) > 0.0 >= _score(b, resp):
            for _ in range(200):
                mid = 0.5 * (a + b)
                if _score(mid, resp) > 0.0:
                    a = mid
                else:
                    b = mid
                if b - a <= tol * 1e-3:
                    break
            theta = 0.5 * (a + b)
            converged = True
    theta = min(max(theta, lo_b), hi_b)
    return finish(theta, converged, False, iters)


# --------------------------------------------------------------------------------------
# Computerized adaptive testing
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CATStep:
    step: int
    item_id: str
    response: int
    information_at_selection: float
    theta_hat: float
    standard_error: float


@dataclass(frozen=True)
class CATTrace:
    steps: tuple[CATStep, ...]
    final_estimate: AbilityEstimate
    administered_ids: tuple[str, ...]
    stop_reason: str
    timestamp_et: str


class ComputerizedAdaptiveTester:
    """Maximum-Fisher-information adaptive item selection."""

    def __init__(self, initial_theta: float = 0.0, max_items: int = 20, se_target: float = 0.30,
                 theta_bounds: tuple[float, float] = (-4.0, 4.0)) -> None:
        self.initial_theta = _finite(initial_theta, "initial_theta")
        if not _is_int(max_items) or max_items < 1:
            raise ValueError("max_items must be an int >= 1")
        if not (math.isfinite(se_target) and se_target > 0.0):
            raise ValueError("se_target must be finite and > 0")
        self.max_items = max_items
        self.se_target = float(se_target)
        self.theta_bounds = theta_bounds

    @staticmethod
    def select_next_item(theta_hat: float, item_bank: Sequence[IRTItem],
                         administered_ids: Iterable[str] = ()) -> Optional[IRTItem]:
        """Most informative unadministered item; ties (within 1e-12) break by smallest item_id."""
        done = set(administered_ids)
        best: Optional[IRTItem] = None
        best_info = -1.0
        for it in sorted(item_bank, key=lambda i: i.item_id):
            if it.item_id in done:
                continue
            info = fisher_item_information(theta_hat, it)
            if best is None or info > best_info + 1e-12:
                best, best_info = it, info
        return best

    @staticmethod
    def simulated_response(true_theta: float, item: IRTItem, seed: int = 0) -> int:
        """Deterministic Bernoulli draw from a SHA-256 derived uniform (no global RNG state)."""
        digest = hashlib.sha256(f"{seed}|{item.item_id}".encode()).digest()
        u = int.from_bytes(digest[:8], "big") / 2.0**64
        return 1 if u < irt_probability(true_theta, item) else 0

    def run_session(self, item_bank: Sequence[IRTItem], true_theta: Optional[float] = None,
                    responder: Optional[Callable[[IRTItem], int]] = None, seed: int = 0) -> CATTrace:
        if not item_bank:
            raise ValueError("item_bank must be non-empty")
        if len({i.item_id for i in item_bank}) != len(item_bank):
            raise ValueError("item_bank contains duplicate item_id values")
        if responder is None:
            if true_theta is None:
                raise ValueError("provide either responder or true_theta")
            tt = _finite(true_theta, "true_theta")
            responder = lambda it: self.simulated_response(tt, it, seed)  # noqa: E731
        theta = self.initial_theta
        history: list[tuple[IRTItem, int]] = []
        steps: list[CATStep] = []
        ids: list[str] = []
        estimate: Optional[AbilityEstimate] = None
        stop = "max_items"
        while len(history) < self.max_items:
            nxt = self.select_next_item(theta, item_bank, ids)
            if nxt is None:
                stop = "bank_exhausted"
                break
            info = fisher_item_information(theta, nxt)
            r = int(responder(nxt))
            history.append((nxt, r))
            ids.append(nxt.item_id)
            estimate = estimate_ability_mle(history, theta_bounds=self.theta_bounds)
            theta = estimate.theta_hat
            steps.append(CATStep(len(history), nxt.item_id, r, info, theta, estimate.standard_error))
            if estimate.standard_error <= self.se_target and not estimate.boundary_clamped and len(history) >= 3:
                stop = "se_target_reached"
                break
        if estimate is None:
            raise ValueError("no item could be administered")
        return CATTrace(tuple(steps), estimate, tuple(ids), stop, now_et_iso())


# ======================================================================================
# Bayesian Knowledge Tracing
# ======================================================================================
@dataclass(frozen=True)
class BKTParams:
    skill_id: str
    p_L0: float
    p_T: float
    p_G: float
    p_S: float

    def __post_init__(self) -> None:
        _nonempty_str(self.skill_id, "skill_id")
        for name in ("p_L0", "p_T", "p_G", "p_S"):
            v = _finite(getattr(self, name), name)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{name} must be within [0, 1], got {v}")
        if not (self.p_G + self.p_S < 1.0):
            raise ValueError("degenerate BKT params: require p_G + p_S < 1")


def predict_correct(p_L: float, params: BKTParams) -> float:
    """P(correct) = p_L (1 - p_S) + (1 - p_L) p_G."""
    return p_L * (1.0 - params.p_S) + (1.0 - p_L) * params.p_G


def bkt_posterior(p_L: float, correct: bool | int, params: BKTParams) -> float:
    """P(L_t | O_t): Bayes update of mastery given the observation (before learning)."""
    if not (0.0 <= p_L <= 1.0):
        raise ValueError("p_L must be within [0, 1]")
    if correct:
        num = p_L * (1.0 - params.p_S)
        den = num + (1.0 - p_L) * params.p_G
    else:
        num = p_L * params.p_S
        den = num + (1.0 - p_L) * (1.0 - params.p_G)
    return p_L if den <= 0.0 else num / den  # impossible observation => no information


def bkt_update(p_L: float, correct: bool | int, params: BKTParams) -> float:
    """P(L_{t+1}) = P(L_t | O_t) + (1 - P(L_t | O_t)) p_T."""
    post = bkt_posterior(p_L, correct, params)
    return post + (1.0 - post) * params.p_T


@dataclass(frozen=True)
class BKTTrace:
    params: BKTParams
    observations: tuple[int, ...]
    prior_mastery: tuple[float, ...]       # P(L_t) before observing O_t
    predicted_correct: tuple[float, ...]   # P(O_t = 1)
    posterior_mastery: tuple[float, ...]   # P(L_t | O_t)
    next_mastery: tuple[float, ...]        # P(L_{t+1})
    final_mastery: float
    mastery_threshold: float
    mastered: bool
    steps_to_mastery: Optional[int]        # number of observations after which P(L) >= threshold


def trace_bkt_sequence(params: BKTParams, observations: Sequence[int],
                       mastery_threshold: float = 0.95) -> BKTTrace:
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0, 1]")
    obs = []
    for o in observations:
        if o not in (0, 1):
            raise ValueError(f"observations must be 0/1, got {o!r}")
        obs.append(int(o))
    p = params.p_L0
    priors, preds, posts, nexts = [], [], [], []
    first: Optional[int] = None
    for t, o in enumerate(obs, start=1):
        priors.append(p)
        preds.append(predict_correct(p, params))
        post = bkt_posterior(p, o, params)
        posts.append(post)
        p = post + (1.0 - post) * params.p_T
        nexts.append(p)
        if first is None and p >= mastery_threshold:
            first = t
    return BKTTrace(params, tuple(obs), tuple(priors), tuple(preds), tuple(posts), tuple(nexts),
                    p, float(mastery_threshold), p >= mastery_threshold, first)


# ======================================================================================
# Spaced repetition (SM-2) and forgetting curve
# ======================================================================================
@dataclass(frozen=True)
class SM2State:
    item_id: str
    repetitions: int = 0
    interval_days: float = 0.0
    ease_factor: float = 2.5

    def __post_init__(self) -> None:
        _nonempty_str(self.item_id, "item_id")
        if not _is_int(self.repetitions) or self.repetitions < 0:
            raise ValueError("repetitions must be an int >= 0")
        if _finite(self.interval_days, "interval_days") < 0.0:
            raise ValueError("interval_days must be >= 0")
        if _finite(self.ease_factor, "ease_factor") < 1.3:
            raise ValueError("ease_factor must be >= 1.3")


@dataclass(frozen=True)
class SM2ReviewResult:
    quality: int
    previous: SM2State
    state: SM2State
    lapsed: bool
    ease_delta: float
    due_in_days: float
    timestamp_et: str


def sm2_review(state: SM2State, quality: int) -> SM2ReviewResult:
    """One SuperMemo-2 review. Interval uses the pre-review ease factor; EF is then updated
    (floor 1.3) for every grade, as in the canonical published pseudocode."""
    if not _is_int(quality) or not (0 <= quality <= 5):
        raise ValueError(f"quality must be an int in 0..5, got {quality!r}")
    d = 5 - quality
    delta = 0.1 - d * (0.08 + d * 0.02)
    new_ef = max(1.3, state.ease_factor + delta)
    if quality >= 3:
        if state.repetitions == 0:
            interval = 1.0
        elif state.repetitions == 1:
            interval = 6.0
        else:
            interval = float(round(state.interval_days * state.ease_factor))
        reps = state.repetitions + 1
        lapsed = False
    else:
        reps, interval, lapsed = 0, 1.0, True
    new = SM2State(state.item_id, reps, interval, new_ef)
    return SM2ReviewResult(quality, state, new, lapsed, new_ef - state.ease_factor, interval, now_et_iso())


def ebbinghaus_retention(elapsed_days: float, stability_days: float) -> float:
    """R(t) = exp(-t / S)."""
    if _finite(elapsed_days, "elapsed_days") < 0.0:
        raise ValueError("elapsed_days must be >= 0")
    if _finite(stability_days, "stability_days") <= 0.0:
        raise ValueError("stability_days must be > 0")
    return math.exp(-elapsed_days / stability_days)


def optimal_review_interval(stability_days: float, target_retention: float = 0.85) -> float:
    """Interval at which retention decays to ``target_retention``: -S ln(target)."""
    if _finite(stability_days, "stability_days") <= 0.0:
        raise ValueError("stability_days must be > 0")
    if not (0.0 < target_retention < 1.0):
        raise ValueError("target_retention must be in (0, 1)")
    return -stability_days * math.log(target_retention)


def update_stability(stability_days: float, elapsed_days: float, quality: int,
                     min_stability: float = 0.1) -> float:
    """Stability after a review. Successful recall (q >= 3) grows S by
    ``1 + 0.5 (q - 2) (2 - R)`` where R is retention at review time (spacing effect: reviewing
    after more forgetting consolidates more); a lapse halves S (floored at ``min_stability``)."""
    r = ebbinghaus_retention(elapsed_days, stability_days)
    if not _is_int(quality) or not (0 <= quality <= 5):
        raise ValueError("quality must be an int in 0..5")
    if quality >= 3:
        return stability_days * (1.0 + 0.5 * (quality - 2) * (2.0 - r))
    return max(min_stability, 0.5 * stability_days)


# ======================================================================================
# Curriculum prerequisite DAG
# ======================================================================================
class CyclicPrerequisiteError(ValueError):
    """Prerequisite graph contains a cycle or a self-loop."""


@dataclass(frozen=True)
class CurriculumSkill:
    skill_id: str
    title: str
    prerequisites: tuple[str, ...] = ()
    mastery_threshold: float = 0.85
    difficulty: float = 0.0

    def __post_init__(self) -> None:
        _nonempty_str(self.skill_id, "skill_id")
        if not isinstance(self.title, str):
            raise ValueError("title must be a string")
        object.__setattr__(self, "prerequisites", tuple(self.prerequisites))
        if not (0.0 < _finite(self.mastery_threshold, "mastery_threshold") <= 1.0):
            raise ValueError("mastery_threshold must be in (0, 1]")
        _finite(self.difficulty, "difficulty")


@dataclass(frozen=True)
class CurriculumPlan:
    targets: tuple[str, ...]
    ordered_skill_ids: tuple[str, ...]
    waves: tuple[tuple[str, ...], ...]
    already_mastered: tuple[str, ...]
    total_remaining: int
    timestamp_et: str


class CurriculumDAG:
    def __init__(self, skills: Iterable[CurriculumSkill] = ()) -> None:
        self._skills: dict[str, CurriculumSkill] = {}
        batch = list(skills)
        ids = [s.skill_id for s in batch]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate skill_id in curriculum")
        self._validate(batch, set(ids))
        for s in batch:
            self._skills[s.skill_id] = s

    @staticmethod
    def _validate(batch: Sequence[CurriculumSkill], ids: set[str]) -> None:
        for s in batch:
            if s.skill_id in s.prerequisites:
                raise CyclicPrerequisiteError(f"skill {s.skill_id!r} lists itself as a prerequisite")
            for p in s.prerequisites:
                if p not in ids:
                    raise ValueError(f"unknown prerequisite {p!r} for skill {s.skill_id!r}")
        indeg = {s.skill_id: len(set(s.prerequisites)) for s in batch}
        kids: dict[str, list[str]] = {s.skill_id: [] for s in batch}
        for s in batch:
            for p in set(s.prerequisites):
                kids[p].append(s.skill_id)
        stack = [k for k, v in indeg.items() if v == 0]
        seen = 0
        while stack:
            n = stack.pop()
            seen += 1
            for k in kids[n]:
                indeg[k] -= 1
                if indeg[k] == 0:
                    stack.append(k)
        if seen != len(batch):
            cyc = sorted(k for k, v in indeg.items() if v > 0)
            raise CyclicPrerequisiteError(f"prerequisite cycle among skills: {cyc}")

    def add_skill(self, skill: CurriculumSkill) -> None:
        if skill.skill_id in self._skills:
            raise ValueError(f"duplicate skill_id {skill.skill_id!r}")
        merged = list(self._skills.values()) + [skill]
        self._validate(merged, {s.skill_id for s in merged})
        self._skills[skill.skill_id] = skill

    @property
    def skills(self) -> dict[str, CurriculumSkill]:
        return dict(self._skills)

    def __len__(self) -> int:
        return len(self._skills)

    def topological_order(self) -> list[str]:
        """Deterministic Kahn order (ties: lower difficulty first, then skill_id)."""
        import heapq
        indeg = {k: len(set(s.prerequisites)) for k, s in self._skills.items()}
        kids: dict[str, list[str]] = {k: [] for k in self._skills}
        for k, s in self._skills.items():
            for p in set(s.prerequisites):
                kids[p].append(k)
        heap = [(self._skills[k].difficulty, k) for k, v in indeg.items() if v == 0]
        heapq.heapify(heap)
        out: list[str] = []
        while heap:
            _, n = heapq.heappop(heap)
            out.append(n)
            for k in kids[n]:
                indeg[k] -= 1
                if indeg[k] == 0:
                    heapq.heappush(heap, (self._skills[k].difficulty, k))
        return out

    def _check_mastery(self, mastery_map: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in mastery_map.items():
            v = _finite(v, f"mastery[{k}]")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"mastery[{k}] must be within [0, 1]")
            out[k] = v
        return out

    def is_mastered(self, skill_id: str, mastery_map: dict[str, float]) -> bool:
        s = self._skills[skill_id]
        return mastery_map.get(skill_id, 0.0) >= s.mastery_threshold

    def ready_skills(self, mastery_map: dict[str, float]) -> list[str]:
        """Unmastered skills whose prerequisites are all mastered (easiest first)."""
        m = self._check_mastery(mastery_map)
        ready = [k for k, s in self._skills.items()
                 if not self.is_mastered(k, m) and all(self.is_mastered(p, m) for p in s.prerequisites)]
        return sorted(ready, key=lambda k: (self._skills[k].difficulty, k))

    def prerequisite_closure(self, skill_ids: Iterable[str]) -> set[str]:
        out: set[str] = set()
        stack = list(skill_ids)
        while stack:
            n = stack.pop()
            if n in out:
                continue
            out.add(n)
            stack.extend(self._skills[n].prerequisites)
        return out

    def plan_curriculum(self, mastery_map: dict[str, float],
                        target_skills: Optional[Iterable[str]] = None) -> CurriculumPlan:
        m = self._check_mastery(mastery_map)
        targets = tuple(sorted(self._skills)) if target_skills is None else tuple(target_skills)
        for t in targets:
            if t not in self._skills:
                raise ValueError(f"unknown target skill {t!r}")
        needed = self.prerequisite_closure(targets)
        order = [k for k in self.topological_order() if k in needed]
        mastered = [k for k in order if self.is_mastered(k, m)]
        remaining = [k for k in order if k not in set(mastered)]
        sim = set(mastered)
        waves: list[tuple[str, ...]] = []
        todo = list(remaining)
        while todo:
            wave = [k for k in todo if all(p in sim for p in self._skills[k].prerequisites)]
            if not wave:  # unreachable for a validated DAG
                raise CyclicPrerequisiteError("unschedulable curriculum")
            wave.sort(key=lambda k: (self._skills[k].difficulty, k))
            waves.append(tuple(wave))
            sim.update(wave)
            todo = [k for k in todo if k not in sim]
        flat = tuple(k for w in waves for k in w)
        return CurriculumPlan(targets, flat, tuple(waves), tuple(mastered), len(flat), now_et_iso())


# ======================================================================================
# Verification suite and horizontal export
# ======================================================================================
def _numeric_derivative(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    return (f(x + h) - f(x - h)) / (2.0 * h)


def _bank() -> list[IRTItem]:
    return [
        IRTItem("q01", -2.0, 1.2, 0.15, "alg"), IRTItem("q02", -1.0, 0.8, 0.20, "alg"),
        IRTItem("q03", -0.5, 1.5, 0.10, "geo"), IRTItem("q04", 0.0, 1.0, 0.20, "geo"),
        IRTItem("q05", 0.5, 1.7, 0.12, "alg"), IRTItem("q06", 1.0, 1.1, 0.18, "geo"),
        IRTItem("q07", 1.5, 2.0, 0.10, "alg"), IRTItem("q08", 2.0, 0.9, 0.25, "geo"),
        IRTItem("q09", 0.2, 1.3, 0.15, "alg"), IRTItem("q10", -1.5, 1.0, 0.20, "geo"),
    ]


class EducationLab:
    DOMAIN_ID = DOMAIN_ID
    DEFAULT_STORAGE_ROOT = DEFAULT_STORAGE_ROOT
    CAPABILITIES = (
        "irt_1pl_2pl_3pl", "fisher_information", "mle_ability_estimation", "computerized_adaptive_testing",
        "bayesian_knowledge_tracing", "sm2_spaced_repetition", "ebbinghaus_forgetting_curve",
        "curriculum_prerequisite_dag", "curriculum_planning",
    )

    def __init__(self, storage_root: "str | Path | None" = None) -> None:
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT

    # -- checks ---------------------------------------------------------------------
    @staticmethod
    def _c01(v: _Verdict) -> None:
        it3 = IRTItem("a", 0.7, 1.4, 0.2)
        v.close(irt_probability(0.7, it3), 0.2 + 0.8 * 0.5, 1e-15, "3PL P(b)=c+(1-c)/2")
        it1 = IRTItem("b", -0.3, model="1PL")
        v.close(irt_probability(-0.3, it1), 0.5, 1e-15, "1PL P(b)=1/2")
        it2 = IRTItem("c", 1.0, 2.0, model="2PL")
        for d in (0.1, 0.8, 2.5):
            v.close(irt_probability(1.0 + d, it2) + irt_probability(1.0 - d, it2), 1.0, 1e-14, "2PL symmetry")
        grid = [t / 4.0 for t in range(-40, 41)]
        vals = [irt_probability(t, it3) for t in grid]
        v.expect(all(x2 >= x1 for x1, x2 in zip(vals, vals[1:])), "P monotone in theta")
        v.close(irt_probability(-1.0e4, it3), 0.2, 1e-12, "lower asymptote c")
        v.close(irt_probability(1.0e4, it3), 1.0, 1e-12, "upper asymptote 1")
        v.raises(ValueError, lambda: IRTItem("x", 0.0, -1.0), "a<=0 rejected")
        v.raises(ValueError, lambda: IRTItem("x", 0.0, 1.0, 1.0), "c=1 rejected")
        v.raises(ValueError, lambda: IRTItem("x", 0.0, 1.5, model="1PL"), "1PL a!=1 rejected")
        v.raises(ValueError, lambda: IRTItem("x", float("nan")), "NaN difficulty rejected")

    @staticmethod
    def _c02(v: _Verdict) -> None:
        for it in (IRTItem("a", 0.3, 1.7, 0.18), IRTItem("b", -1.2, 0.8, 0.0), IRTItem("c", 2.0, 1.1, 0.3)):
            for th in (-2.5, -0.4, 0.3, 1.9):
                p = irt_probability(th, it)
                dp = _numeric_derivative(lambda t, it=it: irt_probability(t, it), th)
                v.close(fisher_item_information(th, it), dp * dp / (p * (1.0 - p)), 1e-7, "I = P'^2/(P Q)", rel=True)
        it2 = IRTItem("m", 0.4, 1.8, model="2PL")
        v.close(fisher_item_information(0.4, it2), 1.8 ** 2 / 4.0, 1e-14, "2PL max info a^2/4")
        v.close(fisher_item_information(-1.0e4, IRTItem("t", 0.0, 3.0, 0.2)), 0.0, 1e-300, "tail info is 0 not NaN")
        items = _bank()
        v.close(test_information(0.0, items), math.fsum(fisher_item_information(0.0, i) for i in items), 1e-12, "TIF sum")
        v.close(standard_error(0.0, items), 1.0 / math.sqrt(test_information(0.0, items)), 1e-14, "SE=1/sqrt(TIF)")

    @staticmethod
    def _c03(v: _Verdict) -> None:
        # Birnbaum: information peaks at theta* = b + ln((1 + sqrt(1 + 8c)) / 2) / a
        for a, b, c in ((1.0, 0.0, 0.2), (1.6, -0.8, 0.1), (0.9, 1.2, 0.25)):
            it = IRTItem("p", b, a, c)
            star = b + math.log((1.0 + math.sqrt(1.0 + 8.0 * c)) / 2.0) / a
            lo, hi = star - 3.0, star + 3.0
            g = (math.sqrt(5.0) - 1.0) / 2.0
            for _ in range(200):  # golden-section maximisation, independent of the closed form
                x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
                if fisher_item_information(x1, it) < fisher_item_information(x2, it):
                    lo = x1
                else:
                    hi = x2
            v.close(0.5 * (lo + hi), star, 1e-5, "argmax information = Birnbaum theta*")

    @staticmethod
    def _c04(v: _Verdict) -> None:
        # Rasch sufficient statistic: sum_i P_i(theta_hat) == raw score at the MLE.
        rasch = [IRTItem(f"r{i}", b, model="1PL") for i, b in enumerate((-1.5, -0.7, 0.0, 0.6, 1.4))]
        for pattern in ((1, 1, 0, 0, 0), (1, 0, 1, 1, 0), (1, 1, 1, 1, 0)):
            est = estimate_ability_mle(list(zip(rasch, pattern)))
            v.close(math.fsum(irt_probability(est.theta_hat, it) for it in rasch), float(sum(pattern)), 1e-5,
                    "Rasch sum P = raw score")
            v.expect(est.converged and not est.boundary_clamped, "interior Rasch MLE converged")
        # 3PL: score equation ~ 0 and grid argmax agreement.
        items = _bank()
        pattern = [1 if irt_probability(0.8, it) >= 0.5 else 0 for it in items]
        resp = list(zip(items, pattern))
        est = estimate_ability_mle(resp)
        v.close(_score(est.theta_hat, resp), 0.0, 1e-4, "3PL score equation at MLE")
        grid_best = max((_loglik(-4.0 + 0.01 * k, resp), -4.0 + 0.01 * k) for k in range(801))
        v.close(est.theta_hat, grid_best[1], 0.02, "MLE agrees with brute-force grid")
        v.expect(est.log_likelihood >= grid_best[0] - 1e-6, "MLE loglik >= grid loglik")
        v.expect(math.isfinite(est.standard_error) and est.standard_error > 0.0, "finite SE")
        v.expect("Z" not in est.timestamp_et[-1:] and "+00:00" not in est.timestamp_et, "ET timestamp")

    @staticmethod
    def _c05(v: _Verdict) -> None:
        items = _bank()
        lo = estimate_ability_mle([(i, 0) for i in items])
        hi = estimate_ability_mle([(i, 1) for i in items])
        v.expect(lo.boundary_clamped and lo.theta_hat == -4.0, "all-0 clamps to lower bound")
        v.expect(hi.boundary_clamped and hi.theta_hat == 4.0, "all-1 clamps to upper bound")
        for e in (lo, hi):
            v.expect(all(math.isfinite(x) for x in (e.theta_hat, e.standard_error, e.log_likelihood)), "finite outputs")
        wide = estimate_ability_mle([(i, 1) for i in items], theta_bounds=(-6.0, 6.0))
        v.close(wide.theta_hat, 6.0, 0.0, "clamp follows custom bounds")
        v.raises(ValueError, lambda: estimate_ability_mle([]), "empty responses rejected")
        v.raises(ValueError, lambda: estimate_ability_mle([(items[0], 2)]), "non-binary response rejected")

    @staticmethod
    def _c06(v: _Verdict) -> None:
        bank = _bank()
        th = 0.35
        pick = ComputerizedAdaptiveTester.select_next_item(th, bank, ())
        brute = max(bank, key=lambda i: (round(fisher_item_information(th, i), 12), -bank.index(i)))
        v.expect(pick is not None and pick.item_id == brute.item_id, "selection = brute-force argmax")
        twin_a, twin_b = IRTItem("zz", 0.0, 1.0, 0.1), IRTItem("aa", 0.0, 1.0, 0.1)
        tie = ComputerizedAdaptiveTester.select_next_item(0.0, [twin_a, twin_b], ())
        v.expect(tie is not None and tie.item_id == "aa", "tie-break by item_id")
        v.expect(ComputerizedAdaptiveTester.select_next_item(0.0, bank, [i.item_id for i in bank]) is None,
                 "exhausted bank -> None")
        cat = ComputerizedAdaptiveTester(max_items=8, se_target=0.2)
        t1, t2 = cat.run_session(bank, true_theta=0.6, seed=7), cat.run_session(bank, true_theta=0.6, seed=7)
        v.expect([s.item_id for s in t1.steps] == [s.item_id for s in t2.steps], "session deterministic")
        v.expect(len(set(t1.administered_ids)) == len(t1.administered_ids), "no item repeated")
        v.expect(len(t1.steps) == 8 or t1.stop_reason != "max_items", "stop reason coherent")
        v.expect(all(math.isfinite(s.theta_hat) for s in t1.steps), "finite trajectory")

    @staticmethod
    def _c07(v: _Verdict) -> None:
        p = BKTParams("frac", 0.3, 0.15, 0.2, 0.1)
        for obs in ((1, 1, 0, 1), (0, 0, 1, 1, 1), (1, 0, 1, 0, 0, 1)):
            tr = trace_bkt_sequence(p, obs)
            # Independent forward filter by explicit enumeration of all latent paths.
            weights = {(): 1.0}
            for t, o in enumerate(obs):
                new: dict[tuple[int, ...], float] = {}
                for path, w in weights.items():
                    for state in (0, 1):
                        if t == 0:
                            ps = p.p_L0 if state else 1.0 - p.p_L0
                        elif path[-1] == 1:
                            ps = 1.0 if state else 0.0
                        else:
                            ps = p.p_T if state else 1.0 - p.p_T
                        emit = ((1.0 - p.p_S) if state else p.p_G) if o else (p.p_S if state else 1.0 - p.p_G)
                        new[path + (state,)] = w * ps * emit
                weights = new
            total = sum(weights.values())
            filt = sum(w for path, w in weights.items() if path[-1] == 1) / total
            post = tr.posterior_mastery[-1]
            v.close(post, filt, 1e-12, "BKT posterior = enumerated HMM filter")
            v.close(tr.next_mastery[-1], post + (1.0 - post) * p.p_T, 1e-15, "learning transition")
        v.close(predict_correct(0.4, p), 0.4 * 0.9 + 0.6 * 0.2, 1e-15, "predict_correct")
        v.close(bkt_posterior(0.5, 1, p), 0.5 * 0.9 / (0.5 * 0.9 + 0.5 * 0.2), 1e-15, "posterior|correct")
        v.close(bkt_posterior(0.5, 0, p), 0.5 * 0.1 / (0.5 * 0.1 + 0.5 * 0.8), 1e-15, "posterior|incorrect")
        run = trace_bkt_sequence(p, [1] * 20, 0.95)
        v.expect(run.mastered and run.steps_to_mastery is not None, "all-correct reaches mastery")
        v.expect(all(b >= a for a, b in zip(run.next_mastery, run.next_mastery[1:])), "monotone under successes")
        v.raises(ValueError, lambda: BKTParams("s", 0.5, 0.1, 0.6, 0.5), "p_G+p_S>=1 rejected")
        v.raises(ValueError, lambda: BKTParams("s", 1.5, 0.1, 0.1, 0.1), "p out of range rejected")

    @staticmethod
    def _c08(v: _Verdict) -> None:
        s = SM2State("card")
        r1 = sm2_review(s, 5)
        r2 = sm2_review(r1.state, 5)
        r3 = sm2_review(r2.state, 4)
        v.close(r1.state.interval_days, 1.0, 0.0, "interval 1")
        v.close(r2.state.interval_days, 6.0, 0.0, "interval 6")
        v.close(r2.state.ease_factor, 2.7, 1e-12, "EF after two q=5")
        v.close(r3.state.interval_days, float(round(6.0 * 2.7)), 0.0, "interval round(6*EF)")
        v.close(r3.state.ease_factor, 2.7, 1e-12, "q=4 leaves EF")
        for q, delta in ((5, 0.1), (4, 0.0), (3, -0.14), (2, -0.32), (1, -0.54), (0, -0.8)):
            v.close(sm2_review(SM2State("x", 2, 10.0, 2.5), q).ease_delta, delta, 1e-12, f"EF delta q={q}")
        lapse = sm2_review(SM2State("x", 5, 40.0, 2.0), 2)
        v.expect(lapse.lapsed and lapse.state.repetitions == 0 and lapse.state.interval_days == 1.0, "lapse resets")
        floor = SM2State("x", 0, 0.0, 1.3)
        v.close(sm2_review(floor, 0).state.ease_factor, 1.3, 0.0, "EF floor 1.3")
        v.raises(ValueError, lambda: sm2_review(s, 6), "q=6 rejected")
        v.raises(ValueError, lambda: sm2_review(s, -1), "q=-1 rejected")

    @staticmethod
    def _c09(v: _Verdict) -> None:
        for s in (0.5, 3.0, 40.0):
            for tr in (0.5, 0.85, 0.95):
                t = optimal_review_interval(s, tr)
                v.close(ebbinghaus_retention(t, s), tr, 1e-14, "R(optimal interval) = target")
        v.close(ebbinghaus_retention(0.0, 2.0), 1.0, 0.0, "R(0)=1")
        v.close(ebbinghaus_retention(2.0, 2.0), math.exp(-1.0), 1e-15, "R(S)=1/e")
        grid = [ebbinghaus_retention(t / 2.0, 4.0) for t in range(40)]
        v.expect(all(b < a for a, b in zip(grid, grid[1:])), "strictly decreasing")
        v.expect(update_stability(5.0, 8.0, 4) > update_stability(5.0, 1.0, 4), "spacing effect")
        v.expect(update_stability(5.0, 2.0, 5) > update_stability(5.0, 2.0, 3) > 5.0, "quality increases gain")
        v.close(update_stability(5.0, 2.0, 1), 2.5, 1e-15, "lapse halves stability")
        v.raises(ValueError, lambda: optimal_review_interval(1.0, 1.0), "target=1 rejected")
        v.raises(ValueError, lambda: ebbinghaus_retention(1.0, 0.0), "S=0 rejected")

    @staticmethod
    def _c10(v: _Verdict) -> None:
        sk = [
            CurriculumSkill("count", "Counting", (), 0.9, 0.0),
            CurriculumSkill("add", "Addition", ("count",), 0.85, 1.0),
            CurriculumSkill("mul", "Multiplication", ("add",), 0.85, 2.0),
            CurriculumSkill("frac", "Fractions", ("mul",), 0.8, 3.0),
            CurriculumSkill("geo", "Geometry basics", ("count",), 0.8, 1.5),
            CurriculumSkill("area", "Area", ("mul", "geo"), 0.8, 2.5),
        ]
        dag = CurriculumDAG(sk)
        order = dag.topological_order()
        pos = {k: i for i, k in enumerate(order)}
        v.expect(len(order) == len(sk), "topological order complete")
        v.expect(all(pos[p] < pos[s.skill_id] for s in sk for p in s.prerequisites), "prereqs precede dependants")
        v.expect(dag.ready_skills({}) == ["count"], "only roots ready initially")
        v.expect(dag.ready_skills({"count": 0.95}) == ["add", "geo"], "frontier after counting")
        plan = dag.plan_curriculum({"count": 0.95, "add": 0.9}, ["area"])
        v.expect(set(plan.ordered_skill_ids) == {"mul", "geo", "area"}, "plan = unmastered closure of target")
        v.expect(plan.waves == (("geo", "mul"), ("area",)), "parallel waves")
        v.expect(plan.already_mastered == ("count", "add"), "mastered closure reported")
        v.raises(CyclicPrerequisiteError, lambda: CurriculumDAG([CurriculumSkill("a", "A", ("a",))]), "self-loop")
        v.raises(CyclicPrerequisiteError,
                 lambda: CurriculumDAG([CurriculumSkill("a", "A", ("b",)), CurriculumSkill("b", "B", ("a",))]),
                 "2-cycle")
        v.raises(CyclicPrerequisiteError,
                 lambda: CurriculumDAG([CurriculumSkill("a", "A", ("c",)), CurriculumSkill("b", "B", ("a",)),
                                        CurriculumSkill("c", "C", ("b",))]), "3-cycle")
        v.raises(ValueError, lambda: CurriculumDAG([CurriculumSkill("a", "A", ("nope",))]), "unknown prerequisite")

    def run_edu_comp_10(self) -> DomainVerificationReport:
        checks = (
            ("EDU-C01", "IRT probability identities & validation", self._c01),
            ("EDU-C02", "Fisher information vs numerical derivative", self._c02),
            ("EDU-C03", "3PL information peak (Birnbaum closed form)", self._c03),
            ("EDU-C04", "MLE ability: Rasch sufficient statistic & 3PL score equation", self._c04),
            ("EDU-C05", "MLE extreme patterns clamp cleanly", self._c05),
            ("EDU-C06", "CAT max-information selection & determinism", self._c06),
            ("EDU-C07", "BKT posterior vs enumerated HMM filter", self._c07),
            ("EDU-C08", "SM-2 intervals and ease-factor table", self._c08),
            ("EDU-C09", "Ebbinghaus curve & stability update", self._c09),
            ("EDU-C10", "Curriculum DAG ordering, planning & cycle rejection", self._c10),
        )
        return DomainVerificationReport(DOMAIN_ID, "Edu-Comp-10", tuple(_run_check(*c) for c in checks), now_et_iso())

    def export_horizontal(self, register_with_sdk: bool = False) -> dict[str, Any]:
        report = self.run_edu_comp_10()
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
