"""CERE Intelligence domain lab: mathematics (domain_id='mathematics').

Real, mathematically verified solvers (pure stdlib + numpy; no scipy/sympy/torch):

1. Number theory: deterministic Miller-Rabin (exact for all n < 2**64), extended
   GCD, modular inverse, general (non-coprime) Chinese Remainder Theorem, Euler
   totient via trial division + Pollard rho.
2. Linear algebra and optimization: exact rational RREF solver, NumPy QR/SVD/eig
   with residuals, projected gradient descent (box / L2-ball / simplex), and a
   two-phase simplex LP solver (Bland's rule) with dual extraction and KKT checks.
3. Calculus and topology: adaptive Simpson, RK4 (scalar/vector), graph Betti
   numbers, simplicial Euler characteristic, GF(2) homology, surface genus.
4. Statistics: Welch t-test (incomplete beta by Lentz continued fraction), exact
   binomial test, permutation test, Benjamini-Hochberg, power / sample size.
5. Math-Comp-10: ten verification cases (``run_verification_suite``).

All timestamps are US Eastern Time. Heavy storage defaults to the UGREEN NAS and
is never created on import. ``domain_sdk`` is imported lazily and optionally; the
module is self-contained.
"""
from __future__ import annotations

import dataclasses
import importlib
import itertools
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

DOMAIN_ID = "mathematics"
DOMAIN_TITLE = "Mathematics Lab"
DOMAIN_VERSION = "1.0.0"
SUITE_ID = "Math-Comp-10"
ET = ZoneInfo("America/New_York")
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/mathematics")

COMPONENTS = (
    "number_theory_miller_rabin_crt_totient",
    "exact_rational_linear_solver",
    "numpy_qr_svd_eig_analyzer",
    "projected_gradient_descent",
    "two_phase_simplex_lp_kkt_duality",
    "adaptive_simpson_rk4",
    "graph_simplicial_topology",
    "welch_binomial_permutation_tests",
    "benjamini_hochberg_power_analysis",
)


# --------------------------------------------------------------------------
# Common self-contained manifest / verification / export types
# --------------------------------------------------------------------------
def now_et_iso() -> str:
    """Current time as an ISO-8601 string in US Eastern Time."""
    return datetime.now(ET).isoformat()


def _try_import_domain_sdk() -> Optional[Any]:
    """Lazily import the optional ``domain_sdk`` sibling module."""
    candidates = []
    if __package__:
        candidates.append(f"{__package__}.domain_sdk")
    candidates.append("tools.cere_intelligence.domains.domain_sdk")
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


@dataclass
class DomainLabManifest:
    domain_id: str
    title: str
    version: str
    storage_root: str
    components: List[str]
    verification_suite: str
    generated_at_et: str
    domain_sdk_available: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationCaseResult:
    case_id: str
    title: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationSuiteReport:
    suite_id: str
    domain_id: str
    total: int
    passed: int
    failed: int
    all_passed: bool
    cases: List[VerificationCaseResult]
    generated_at_et: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class HorizontalExportBundle:
    domain_id: str
    schema_version: str
    generated_at_et: str
    heavy_storage_root: str
    manifest: Dict[str, Any]
    verification: Optional[Dict[str, Any]]
    capabilities: List[str]
    entrypoints: List[str]
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_manifest(storage_root: Optional[Path] = None) -> DomainLabManifest:
    root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
    return DomainLabManifest(
        domain_id=DOMAIN_ID,
        title=DOMAIN_TITLE,
        version=DOMAIN_VERSION,
        storage_root=str(root),
        components=list(COMPONENTS),
        verification_suite=SUITE_ID,
        generated_at_et=now_et_iso(),
        domain_sdk_available=_try_import_domain_sdk() is not None,
        notes=["heavy artifacts live on the UGREEN NAS; nothing is created on import"],
    )


def export_horizontal_bundle(
    run_verification: bool = True, storage_root: Optional[Path] = None
) -> HorizontalExportBundle:
    manifest = get_manifest(storage_root)
    report = run_verification_suite() if run_verification else None
    return HorizontalExportBundle(
        domain_id=DOMAIN_ID,
        schema_version="1",
        generated_at_et=now_et_iso(),
        heavy_storage_root=manifest.storage_root,
        manifest=manifest.to_dict(),
        verification=report.to_dict() if report else None,
        capabilities=list(COMPONENTS),
        entrypoints=[
            "is_prime", "extended_gcd", "mod_inverse", "crt", "factorize", "euler_totient",
            "solve_exact_linear_system", "analyze_matrix", "projected_gradient_descent",
            "solve_lp", "verify_lp_kkt", "adaptive_simpson", "rk4_solve",
            "graph_betti_numbers", "analyze_simplicial_complex", "welch_t_test",
            "binomial_test", "permutation_test", "benjamini_hochberg",
            "two_sample_power", "required_sample_size", "run_verification_suite",
        ],
        tags=["mathematics", "stem", "verified", "horizontal"],
    )


# ==========================================================================
# 1. Number theory
# ==========================================================================
MR_BASES_64 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
# n >= 2**64: first 25 primes. Deterministic; no known composite passes all of them.
MR_BASES_EXT = MR_BASES_64 + (41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
_TWO64 = 1 << 64


def _is_composite_witness(n: int, a: int, d: int, s: int) -> bool:
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return False
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return False
    return True


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin; the 12 prime bases <= 37 are exact for n < 2**64."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("is_prime requires an int")
    if n < 2:
        return False
    for p in MR_BASES_EXT:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    bases = MR_BASES_64 if n < _TWO64 else MR_BASES_EXT
    return not any(_is_composite_witness(n, a, d, s) for a in bases)


def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Return (g, x, y) with a*x + b*y == g and g >= 0."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def mod_inverse(a: int, m: int) -> int:
    """x in [0, m) with a*x == 1 (mod m); ValueError unless gcd(a, m) == 1."""
    if m <= 0:
        raise ValueError("modulus must be positive")
    g, x, _ = extended_gcd(a % m, m)
    if g != 1:
        raise ValueError(f"{a} has no inverse modulo {m} (gcd={g})")
    return x % m


def is_pairwise_coprime(moduli: Sequence[int]) -> bool:
    return all(math.gcd(a, b) == 1 for a, b in itertools.combinations(moduli, 2))


def crt(residues: Sequence[int], moduli: Sequence[int]) -> Tuple[int, int]:
    """Solve x == r_i (mod m_i) for coprime or non-coprime moduli.

    Returns (x, lcm) with 0 <= x < lcm; ValueError if the system is inconsistent.
    The result is re-verified against every congruence.
    """
    if len(residues) != len(moduli):
        raise ValueError("residues and moduli differ in length")
    x, m = 0, 1
    for r_i, m_i in zip(residues, moduli):
        if m_i <= 0:
            raise ValueError("moduli must be positive")
        r_i %= m_i
        g, p, _ = extended_gcd(m, m_i)  # m*p + m_i*q = g
        if (r_i - x) % g != 0:
            raise ValueError(f"inconsistent congruences: x=={r_i} (mod {m_i}) conflicts with x=={x} (mod {m})")
        lcm = m // g * m_i
        k = ((r_i - x) // g * p) % (m_i // g)
        x, m = (x + m * k) % lcm, lcm
    for r_i, m_i in zip(residues, moduli):
        if x % m_i != r_i % m_i:
            raise AssertionError("CRT self-verification failed")
    return x, m


def _pollard_rho(n: int) -> int:
    c = 1
    while True:
        x = y = 2
        d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d
        c += 1


def _factor_into(n: int, out: Dict[int, int]) -> None:
    if n == 1:
        return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    r = math.isqrt(n)
    d = r if r * r == n else _pollard_rho(n)
    _factor_into(d, out)
    _factor_into(n // d, out)


def factorize(n: int) -> Dict[int, int]:
    """Exact prime factorization {prime: exponent} (trial division + Pollard rho)."""
    if n < 1:
        raise ValueError("factorize requires n >= 1")
    out: Dict[int, int] = {}
    for p in (2, 3, 5):
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    p = 7
    steps = (4, 2, 4, 2, 4, 6, 2, 6)  # wheel mod 30
    i = 0
    while p < 1000 and p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += steps[i % 8]
        i += 1
    _factor_into(n, out)
    return dict(sorted(out.items()))


def euler_totient(n: int) -> int:
    phi = n
    for p in factorize(n):
        phi = phi // p * (p - 1)
    return phi


# ==========================================================================
# 2a. Exact rational linear algebra
# ==========================================================================
@dataclass
class ExactLinearSolution:
    status: str  # 'unique' | 'inconsistent' | 'underdetermined'
    rank: int
    solution: Optional[List[Fraction]]
    residual_zero: bool
    free_variables: List[int]
    nullspace: List[List[Fraction]]
    rref: List[List[Fraction]]


def solve_exact_linear_system(A: Sequence[Sequence[Any]], b: Sequence[Any]) -> ExactLinearSolution:
    """Solve A x = b over the rationals by Gauss-Jordan elimination (exact)."""
    m = len(A)
    if m != len(b):
        raise ValueError("A and b have different row counts")
    n = len(A[0]) if m else 0
    if any(len(row) != n for row in A):
        raise ValueError("ragged matrix")
    M = [[Fraction(v) for v in row] + [Fraction(bi)] for row, bi in zip(A, b)]
    pivots: List[int] = []
    r = 0
    for col in range(n):
        pr = next((i for i in range(r, m) if M[i][col] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        inv = 1 / M[r][col]
        M[r] = [v * inv for v in M[r]]
        for i in range(m):
            if i != r and M[i][col] != 0:
                f = M[i][col]
                M[i] = [vi - f * vr for vi, vr in zip(M[i], M[r])]
        pivots.append(col)
        r += 1
        if r == m:
            break
    rank = len(pivots)
    if any(M[i][n] != 0 for i in range(rank, m)):
        return ExactLinearSolution("inconsistent", rank, None, False, [], [], M)
    free = [j for j in range(n) if j not in pivots]
    x = [Fraction(0)] * n
    for i, pc in enumerate(pivots):
        x[pc] = M[i][n]
    null = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -M[i][f]
        null.append(v)
    resid_zero = all(sum(Fraction(A[i][j]) * x[j] for j in range(n)) == Fraction(b[i]) for i in range(m))
    return ExactLinearSolution("unique" if not free else "underdetermined", rank, x, resid_zero, free, null, M)


# ==========================================================================
# 2b. NumPy QR / SVD / eigendecomposition
# ==========================================================================
@dataclass
class MatrixAnalysis:
    Q: np.ndarray
    R: np.ndarray
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    eigenvalues: Optional[np.ndarray]
    eigenvectors: Optional[np.ndarray]
    qr_residual: float
    svd_residual: float
    eig_residual: Optional[float]
    condition_number: float
    numerical_rank: int
    is_symmetric: bool
    is_psd: bool


def analyze_matrix(A: Any, rank_tol: Optional[float] = None) -> MatrixAnalysis:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("A must be 2-D")
    Q, R = np.linalg.qr(A)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    qr_res = float(np.linalg.norm(A - Q @ R, "fro"))
    svd_res = float(np.linalg.norm(A - (U * s) @ Vt, "fro"))
    smax = float(s[0]) if s.size else 0.0
    tol = rank_tol if rank_tol is not None else smax * max(A.shape) * np.finfo(float).eps
    rank = int(np.sum(s > tol))
    cond = math.inf if (s.size == 0 or s[-1] <= tol) else smax / float(s[-1])
    square = A.shape[0] == A.shape[1]
    sym = bool(square and np.max(np.abs(A - A.T), initial=0.0) <= 1e-12 * max(1.0, smax))
    lam = vec = None
    eig_res = None
    psd = False
    if square:
        lam, vec = np.linalg.eigh(A) if sym else np.linalg.eig(A)
        eig_res = float(np.linalg.norm(A @ vec - vec * lam, "fro"))
        psd = bool(sym and lam[0] >= -1e-12 * max(1.0, float(np.max(np.abs(lam)))))
    return MatrixAnalysis(Q, R, U, s, Vt, lam, vec, qr_res, svd_res, eig_res, cond, rank, sym, psd)


# ==========================================================================
# 2c. Projected gradient descent
# ==========================================================================
Projection = Callable[[np.ndarray], np.ndarray]


def make_box_projection(lower: Any, upper: Any) -> Projection:
    return lambda x: np.clip(x, lower, upper)


def project_l2_ball(x: Any, radius: float = 1.0, center: Optional[Any] = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    c = np.zeros_like(x) if center is None else np.asarray(center, dtype=float)
    d = x - c
    nrm = float(np.linalg.norm(d))
    return x if nrm <= radius else c + d * (radius / nrm)


def make_l2_ball_projection(radius: float = 1.0, center: Optional[Any] = None) -> Projection:
    return lambda x: project_l2_ball(x, radius, center)


def project_simplex(x: Any, radius: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = radius} (Duchi et al. 2008)."""
    x = np.asarray(x, dtype=float)
    u = np.sort(x)[::-1]
    css = np.cumsum(u) - radius
    ind = np.arange(1, x.size + 1)
    rho = ind[u - css / ind > 0][-1]
    theta = css[rho - 1] / rho
    return np.maximum(x - theta, 0.0)


def make_simplex_projection(radius: float = 1.0) -> Projection:
    return lambda x: project_simplex(x, radius)


@dataclass
class PGDResult:
    x: np.ndarray
    fx: float
    grad_norm: float
    projected_grad_step_norm: float  # ||x - P(x - grad)||
    iterations: int
    converged: bool
    history: List[Tuple[int, float, float]]  # (iteration, f, projected-gradient norm)


def projected_gradient_descent(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: Any,
    projection: Projection,
    step: Optional[float] = None,
    max_iter: int = 20000,
    tol: float = 1e-8,
) -> PGDResult:
    """Minimize f over a convex set. ``step=None`` uses a quadratic-bound backtracking line search."""
    x = projection(np.asarray(x0, dtype=float))
    fx = float(f(x))
    t = 1.0 if step is None else float(step)
    hist: List[Tuple[int, float, float]] = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        g = grad(x)
        if step is None:
            t *= 2.0
            for _ in range(80):
                xn = projection(x - t * g)
                d = xn - x
                fn = float(f(xn))
                if fn <= fx + float(g @ d) + float(d @ d) / (2 * t) + 1e-15 * (1 + abs(fx)):
                    break
                t *= 0.5
        else:
            xn = projection(x - t * g)
            fn = float(f(xn))
        pg = float(np.linalg.norm(x - projection(x - t * g))) / t
        hist.append((it, fx, pg))
        if pg <= tol:
            converged = True
            break
        x, fx = xn, fn
    g = grad(x)
    return PGDResult(x, fx, float(np.linalg.norm(g)), float(np.linalg.norm(x - projection(x - g))),
                     it, converged, hist)


# ==========================================================================
# 2d. Two-phase simplex LP with duals and KKT verification
# ==========================================================================
@dataclass
class LPResult:
    status: str  # 'optimal' | 'infeasible' | 'unbounded'
    x: Optional[np.ndarray]
    objective: Optional[float]
    dual: Optional[np.ndarray]
    iterations: int
    kkt: Optional[Dict[str, Any]]


def _simplex(T: np.ndarray, basis: List[int], cost: np.ndarray, allowed: int,
             tol: float, max_iter: int) -> Tuple[str, int]:
    """Maximize cost.z on tableau T (rows = [A | rhs]) with Bland's anti-cycling rule."""
    m = T.shape[0]
    for it in range(max_iter):
        r = cost[:allowed] - cost[basis] @ T[:, :allowed]
        in_basis = set(basis)
        enter = next((j for j in range(allowed) if j not in in_basis and r[j] > tol), None)
        if enter is None:
            return "optimal", it
        col = T[:, enter]
        best = None
        for i in range(m):
            if col[i] > tol:
                ratio = T[i, -1] / col[i]
                if best is None or ratio < best[0] - 1e-12 or (abs(ratio - best[0]) <= 1e-12 and basis[i] < basis[best[1]]):
                    best = (ratio, i)
        if best is None:
            return "unbounded", it
        _pivot(T, basis, best[1], enter)
    raise RuntimeError("simplex iteration limit reached")


def _pivot(T: np.ndarray, basis: List[int], row: int, col: int) -> None:
    T[row] /= T[row, col]
    for i in range(T.shape[0]):
        if i != row and T[i, col] != 0.0:
            T[i] -= T[i, col] * T[row]
    basis[row] = col


def verify_lp_kkt(c: Any, A: Any, b: Any, x: Any, y: Any, maximize: bool = True,
                  tol: float = 1e-7) -> Dict[str, Any]:
    """KKT + strong duality check for  opt c.x  s.t. A x <= b, x >= 0  with duals y.

    max: y >= 0, A^T y >= c.   min: y <= 0, A^T y <= c.   Strong duality: c.x == b.y.
    """
    c, A, b, x, y = (np.asarray(v, dtype=float) for v in (c, A, b, x, y))
    sg = 1.0 if maximize else -1.0
    scale = 1.0 + float(np.max(np.abs(np.concatenate([c, b, x, y])))) if c.size else 1.0
    slack = b - A @ x
    red = A.T @ y - c
    primal = bool(np.all(slack >= -tol * scale) and np.all(x >= -tol * scale))
    dual = bool(np.all(sg * y >= -tol * scale) and np.all(sg * red >= -tol * scale))
    comp = float(max(np.max(np.abs(y * slack), initial=0.0), np.max(np.abs(x * red), initial=0.0)))
    gap = abs(float(c @ x) - float(b @ y))
    return {
        "primal_feasible": primal, "dual_feasible": dual,
        "complementary_slackness_max": comp, "duality_gap": gap,
        "kkt_satisfied": bool(primal and dual and comp <= tol * scale * scale and gap <= tol * scale),
    }


def solve_lp(c: Any, A: Any, b: Any, maximize: bool = True, tol: float = 1e-9,
             max_iter: int = 100000) -> LPResult:
    """Two-phase simplex for  opt c.x  s.t. A x <= b, x >= 0  (b may be negative)."""
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float).reshape(-1, c.size)
    b = np.asarray(b, dtype=float)
    m, n = A.shape
    sign = np.where(b < 0, -1.0, 1.0)
    art_rows = [i for i in range(m) if sign[i] < 0]
    ncol = n + m + len(art_rows)
    T = np.zeros((m, ncol + 1))
    T[:, :n] = sign[:, None] * A
    T[:, n:n + m] = np.diag(sign)
    T[:, -1] = sign * b
    basis = [n + i if sign[i] > 0 else n + m + art_rows.index(i) for i in range(m)]
    for k, i in enumerate(art_rows):
        T[i, n + m + k] = 1.0
    cmax = c if maximize else -c
    iters = 0
    feas_tol = 1e-8 * (1.0 + float(np.max(np.abs(b), initial=0.0)))
    if art_rows:
        cost1 = np.zeros(ncol)
        cost1[n + m:] = -1.0
        _, iters = _simplex(T, basis, cost1, ncol, tol, max_iter)
        if sum(T[i, -1] for i in range(m) if basis[i] >= n + m) > feas_tol:
            return LPResult("infeasible", None, None, None, iters, None)
        for i in range(m):  # drive zero-level artificials out; all-zero rows are redundant
            if basis[i] >= n + m:
                j = next((j for j in range(n + m) if abs(T[i, j]) > tol), None)
                if j is not None:
                    _pivot(T, basis, i, j)
    cost2 = np.zeros(ncol)
    cost2[:n] = cmax
    status, it2 = _simplex(T, basis, cost2, n + m, tol, max_iter)
    iters += it2
    if status == "unbounded":
        return LPResult("unbounded", None, None, None, iters, None)
    z = np.zeros(ncol)
    for i, j in enumerate(basis):
        z[j] = T[i, -1]
    x = np.maximum(z[:n], 0.0)
    # Duals of the max-form problem: y_std^T B = c_B^T on the original (sign-scaled) rows.
    Mstd = np.zeros((m, n + m))
    Mstd[:, :n] = sign[:, None] * A
    Mstd[:, n:] = np.diag(sign)
    bcols = [j for j in basis if j < n + m]
    y_std = np.linalg.lstsq(Mstd[:, bcols].T, cost2[bcols], rcond=None)[0]
    y = sign * y_std
    if not maximize:
        y = -y
    obj = float(c @ x)
    return LPResult("optimal", x, obj, y, iters, verify_lp_kkt(c, A, b, x, y, maximize))


# ==========================================================================
# 3a. Calculus: adaptive Simpson and RK4
# ==========================================================================
@dataclass
class QuadratureResult:
    value: float
    error_estimate: float
    n_evals: int
    max_depth_reached: int
    converged: bool


def adaptive_simpson(f: Callable[[float], float], a: float, b: float,
                     tol: float = 1e-10, max_depth: int = 20) -> QuadratureResult:
    """Adaptive Simpson with Richardson extrapolation and a function-evaluation count."""
    if a == b:
        return QuadratureResult(0.0, 0.0, 0, 0, True)
    sign = 1.0
    if a > b:
        a, b, sign = b, a, -1.0
    evals = [0]

    def F(x: float) -> float:
        evals[0] += 1
        v = float(f(x))
        if not math.isfinite(v):
            raise ValueError(f"integrand is not finite at {x}")
        return v

    st = {"err": 0.0, "depth": 0, "ok": True}

    def rec(a: float, b: float, fa: float, fm: float, fb: float, whole: float, eps: float, depth: int) -> float:
        m = 0.5 * (a + b)
        flm, frm = F(0.5 * (a + m)), F(0.5 * (m + b))
        left = (m - a) / 6.0 * (fa + 4.0 * flm + fm)
        right = (b - m) / 6.0 * (fm + 4.0 * frm + fb)
        delta = left + right - whole
        st["depth"] = max(st["depth"], depth)
        if abs(delta) <= 15.0 * eps or depth >= max_depth:
            if abs(delta) > 15.0 * eps:
                st["ok"] = False
            st["err"] += abs(delta) / 15.0
            return left + right + delta / 15.0
        return (rec(a, m, fa, flm, fm, left, eps / 2.0, depth + 1)
                + rec(m, b, fm, frm, fb, right, eps / 2.0, depth + 1))

    fa, fb, fm = F(a), F(b), F(0.5 * (a + b))
    whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb)
    val = rec(a, b, fa, fm, fb, whole, tol, 0)
    return QuadratureResult(sign * val, st["err"], evals[0], st["depth"], st["ok"])


def rk4_solve(f: Callable[[float, Any], Any], t0: float, t1: float, y0: Any,
              n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Classical RK4 for dy/dt = f(t, y), scalar or vector y. Returns (t_grid, y_grid)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    y0 = np.asarray(y0, dtype=float)
    h = (t1 - t0) / n_steps
    t_grid = t0 + h * np.arange(n_steps + 1)
    t_grid[-1] = t1
    Y = np.empty((n_steps + 1,) + y0.shape)
    Y[0] = y0

    def F(t: float, y: np.ndarray) -> np.ndarray:
        out = np.asarray(f(t, y if y.ndim else float(y)), dtype=float)
        if out.shape != y0.shape:
            raise ValueError(f"f returned shape {out.shape}, expected {y0.shape}")
        return out

    for i in range(n_steps):
        t, y = t_grid[i], Y[i]
        k1 = F(t, y)
        k2 = F(t + h / 2, y + h / 2 * k1)
        k3 = F(t + h / 2, y + h / 2 * k2)
        k4 = F(t + h, y + h * k3)
        Y[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t_grid, Y


# ==========================================================================
# 3b. Graph and simplicial-complex topology
# ==========================================================================
@dataclass
class GraphTopology:
    n_vertices: int
    n_edges: int
    beta_0: int
    beta_1: int
    euler_characteristic: int
    components: List[List[Any]]


def graph_betti_numbers(vertices: Iterable[Any], edges: Iterable[Tuple[Any, Any]]) -> GraphTopology:
    """beta_0 = connected components, beta_1 = E - V + beta_0 for a simple undirected graph."""
    vs = list(dict.fromkeys(vertices))
    parent = {v: v for v in vs}

    def find(v: Any) -> Any:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    seen = set()
    for u, v in edges:
        if u not in parent or v not in parent:
            raise ValueError(f"edge ({u}, {v}) uses an unknown vertex")
        if u == v:
            raise ValueError("self-loops are not allowed in a simple graph")
        e = frozenset((u, v))
        if e in seen:
            continue
        seen.add(e)
        parent[find(u)] = find(v)
    groups: Dict[Any, List[Any]] = {}
    for v in vs:
        groups.setdefault(find(v), []).append(v)
    b0 = len(groups)
    return GraphTopology(len(vs), len(seen), b0, len(seen) - len(vs) + b0, len(vs) - len(seen),
                         list(groups.values()))


def simplicial_closure(simplices: Iterable[Iterable[Any]]) -> List[List[Tuple[Any, ...]]]:
    """All faces of the given simplices, grouped by dimension (index k = k-simplices)."""
    faces = set()
    for s in simplices:
        s = tuple(sorted(set(s)))
        for k in range(1, len(s) + 1):
            faces.update(itertools.combinations(s, k))
    top = max((len(f) for f in faces), default=0)
    return [sorted(f for f in faces if len(f) == k + 1) for k in range(top)]


def euler_characteristic(face_counts: Sequence[int]) -> int:
    """chi = sum_k (-1)^k f_k  (V - E + F for a 2-complex)."""
    return sum((-1) ** k * int(f) for k, f in enumerate(face_counts))


def surface_genus(chi: int) -> Optional[int]:
    """Genus g = (2 - chi) / 2 of a closed orientable surface, or None if not applicable."""
    return (2 - chi) // 2 if chi <= 2 and chi % 2 == 0 else None


def _gf2_rank(vectors: Iterable[int]) -> int:
    pivots: Dict[int, int] = {}
    for v in vectors:
        while v:
            h = v.bit_length() - 1
            if h in pivots:
                v ^= pivots[h]
            else:
                pivots[h] = v
                break
    return len(pivots)


def betti_numbers_gf2(layers: Sequence[Sequence[Tuple[Any, ...]]]) -> List[int]:
    """Betti numbers over GF(2): beta_k = f_k - rank d_k - rank d_{k+1}."""
    ranks = [0]
    for k in range(1, len(layers)):
        idx = {f: i for i, f in enumerate(layers[k - 1])}
        cols = []
        for s in layers[k]:
            mask = 0
            for i in range(len(s)):
                mask |= 1 << idx[s[:i] + s[i + 1:]]
            cols.append(mask)
        ranks.append(_gf2_rank(cols))
    ranks.append(0)
    return [len(layers[k]) - ranks[k] - ranks[k + 1] for k in range(len(layers))]


def _orientable(triangles: List[Tuple[Any, ...]]) -> bool:
    """Orientability of a pure 2-complex by consistent-orientation propagation."""
    def directed(t: Tuple[Any, ...], sgn: int) -> List[Tuple[Any, Any]]:
        a, b, c = t
        es = [(a, b), (b, c), (c, a)]
        return es if sgn > 0 else [(v, u) for u, v in es]
    by_edge: Dict[frozenset, List[int]] = {}
    for i, t in enumerate(triangles):
        for u, v in directed(t, 1):
            by_edge.setdefault(frozenset((u, v)), []).append(i)
    orient: Dict[int, int] = {}
    for start in range(len(triangles)):
        if start in orient:
            continue
        orient[start] = 1
        stack = [start]
        while stack:
            i = stack.pop()
            for u, v in directed(triangles[i], orient[i]):
                for j in by_edge[frozenset((u, v))]:
                    if j == i:
                        continue
                    want = 1 if (v, u) in directed(triangles[j], 1) else -1
                    if j not in orient:
                        orient[j] = want
                        stack.append(j)
                    elif orient[j] != want:
                        return False
    return True


@dataclass
class SimplicialAnalysis:
    face_counts: List[int]
    euler_characteristic: int
    betti_gf2: List[int]
    euler_poincare_consistent: bool
    closed_surface: bool
    orientable: Optional[bool]
    genus: Optional[int]


def analyze_simplicial_complex(simplices: Iterable[Iterable[Any]]) -> SimplicialAnalysis:
    layers = simplicial_closure(simplices)
    counts = [len(L) for L in layers]
    chi = euler_characteristic(counts)
    betti = betti_numbers_gf2(layers)
    consistent = chi == sum((-1) ** k * bk for k, bk in enumerate(betti))
    closed = False
    orient = None
    genus = None
    if len(layers) == 3:
        deg: Dict[Tuple[Any, ...], int] = {e: 0 for e in layers[1]}
        for t in layers[2]:
            for e in itertools.combinations(t, 2):
                deg[e] += 1
        closed = all(d == 2 for d in deg.values()) and betti[0] == 1
        if closed:
            orient = _orientable(list(layers[2]))
            genus = surface_genus(chi) if orient else None
    return SimplicialAnalysis(counts, chi, betti, consistent, closed, orient, genus)


# ==========================================================================
# 4. Statistics
# ==========================================================================
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 2000):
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
            return h
    raise RuntimeError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b) via Lentz continued fraction (symmetry transform for fast convergence)."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must lie in [0, 1]")
    if x == 0.0 or x == 1.0:
        return x
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t: float, df: float) -> float:
    if math.isinf(t):
        return 0.0
    return regularized_incomplete_beta(df / (df + t * t), df / 2.0, 0.5)


@dataclass
class WelchResult:
    t_stat: float
    df: float
    p_value: float
    mean_diff: float
    std_err: float
    n1: int
    n2: int


def welch_t_test(x: Sequence[float], y: Sequence[float]) -> WelchResult:
    """Two-sided Welch unequal-variance t-test with Welch-Satterthwaite df."""
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        raise ValueError("each sample needs at least 2 observations")
    m1, m2 = math.fsum(x) / n1, math.fsum(y) / n2
    v1 = math.fsum((v - m1) ** 2 for v in x) / (n1 - 1)
    v2 = math.fsum((v - m2) ** 2 for v in y) / (n2 - 1)
    a, b = v1 / n1, v2 / n2
    se = math.sqrt(a + b)
    diff = m1 - m2
    if se == 0.0:
        if diff == 0.0:
            return WelchResult(0.0, float(n1 + n2 - 2), 1.0, diff, 0.0, n1, n2)
        return WelchResult(math.copysign(math.inf, diff), float(n1 + n2 - 2), 0.0, diff, 0.0, n1, n2)
    df = (a + b) ** 2 / (a * a / (n1 - 1) + b * b / (n2 - 1))
    t = diff / se
    return WelchResult(t, df, student_t_two_sided_p(t, df), diff, se, n1, n2)


def binomial_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


def binomial_test(k: int, n: int, p: float = 0.5, alternative: str = "two-sided") -> float:
    """Exact binomial test p-value ('two-sided' sums all outcomes no likelier than k)."""
    if not 0 <= k <= n or n < 1:
        raise ValueError("require 0 <= k <= n, n >= 1")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    if alternative == "greater":
        return min(1.0, math.fsum(binomial_pmf(i, n, p) for i in range(k, n + 1)))
    if alternative == "less":
        return min(1.0, math.fsum(binomial_pmf(i, n, p) for i in range(0, k + 1)))
    if alternative != "two-sided":
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    ref = binomial_pmf(k, n, p) * (1.0 + 1e-7)
    return min(1.0, math.fsum(q for q in (binomial_pmf(i, n, p) for i in range(n + 1)) if q <= ref))


@dataclass
class PermutationResult:
    observed: float
    p_value: float
    n_permutations: int
    exact: bool


def permutation_test(x: Sequence[float], y: Sequence[float], n_permutations: int = 20000,
                     alternative: str = "two-sided", seed: int = 0,
                     exact_limit: int = 200000) -> PermutationResult:
    """Permutation test for mean(x) - mean(y); exact enumeration when C(N, nx) is small,
    otherwise seeded Monte Carlo with the (count + 1) / (n + 1) estimator."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    pool = np.asarray(list(x) + list(y), dtype=float)
    nx, ny = len(x), len(y)
    if nx < 1 or ny < 1:
        raise ValueError("both samples must be non-empty")
    total = float(pool.sum())
    obs = float(np.mean(pool[:nx]) - np.mean(pool[nx:]))
    eps = 1e-12 * max(1.0, float(np.max(np.abs(pool))))

    def hit(stat: float) -> bool:
        if alternative == "greater":
            return stat >= obs - eps
        if alternative == "less":
            return stat <= obs + eps
        return abs(stat) >= abs(obs) - eps

    n_comb = math.comb(nx + ny, nx)
    if n_comb <= exact_limit:
        count = sum(hit(sx / nx - (total - sx) / ny)
                    for sx in (math.fsum(pool[list(c)]) for c in itertools.combinations(range(nx + ny), nx)))
        return PermutationResult(obs, count / n_comb, n_comb, True)
    rng = np.random.default_rng(seed)
    count = 0
    done = 0
    while done < n_permutations:
        chunk = min(2000, n_permutations - done)
        perm = np.argsort(rng.random((chunk, nx + ny)), axis=1)[:, :nx]
        sx = pool[perm].sum(axis=1)
        stats = sx / nx - (total - sx) / ny
        count += int(sum(hit(float(s)) for s in stats))
        done += chunk
    return PermutationResult(obs, (count + 1) / (n_permutations + 1), n_permutations, False)


def benjamini_hochberg(pvalues: Sequence[float]) -> List[float]:
    """BH step-up q-values: original order, monotone in p, clamped to [0, 1]."""
    p = [float(v) for v in pvalues]
    m = len(p)
    if any(not (0.0 <= v <= 1.0) for v in p):
        raise ValueError("p-values must lie in [0, 1]")
    order = sorted(range(m), key=p.__getitem__)
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        q[i] = running
    return q


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse normal CDF: Acklam's rational approximation + one Halley refinement."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    if p > 0.5:  # work in the lower tail where erfc keeps full relative precision
        return -norm_ppf(1.0 - p)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log1p(-p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    e = norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


def two_sample_power(n_per_group: float, effect_size_d: float, alpha: float = 0.05,
                     alternative: str = "two-sided") -> float:
    """Power of the two-sample z/normal-approximation test for standardized difference d."""
    ncp = effect_size_d * math.sqrt(n_per_group / 2.0)
    if alternative == "two-sided":
        z = norm_ppf(1.0 - alpha / 2.0)
        return norm_cdf(ncp - z) + norm_cdf(-ncp - z)
    if alternative == "one-sided":
        return norm_cdf(ncp - norm_ppf(1.0 - alpha))
    raise ValueError("alternative must be 'two-sided' or 'one-sided'")


def required_sample_size(effect_size_d: float, alpha: float = 0.05, power: float = 0.8,
                         alternative: str = "two-sided") -> int:
    """Smallest integer n per group whose power reaches the target (normal approximation)."""
    if effect_size_d == 0.0:
        raise ValueError("effect size must be non-zero")
    d = abs(effect_size_d)
    za = norm_ppf(1.0 - (alpha / 2.0 if alternative == "two-sided" else alpha))
    n = max(2, math.ceil(2.0 * ((za + norm_ppf(power)) / d) ** 2))
    while two_sample_power(n, d, alpha, alternative) < power:
        n += 1
    while n > 2 and two_sample_power(n - 1, d, alpha, alternative) >= power:
        n -= 1
    return n


# ==========================================================================
# Math-Comp-10 verification suite
# ==========================================================================
CaseFn = Callable[[], Tuple[bool, str, Dict[str, Any]]]


def _case_primality():
    limit = 200000
    sieve = bytearray([1]) * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    sieve_ok = all(is_prime(i) == bool(sieve[i]) for i in range(limit))
    composites = [561, 1729, 2047, 1373653, 25326001, 3215031751, 2152302898747, 3474749660383,
                  341550071728321, 3825123056546413051, 1000003 ** 2,
                  4294967291 * 4294967279, 318665857834031151167461, 3317044064679887385961981]
    primes = [2, 3, 2 ** 31 - 1, 2 ** 61 - 1, 2 ** 64 - 59, 2 ** 64 + 13, 2 ** 89 - 1, 2 ** 127 - 1]
    rng = random.Random(7)

    def trial(n: int) -> bool:
        if n < 2 or n % 2 == 0 or n % 3 == 0:
            return n in (2, 3)
        f = 5
        while f * f <= n:
            if n % f == 0 or n % (f + 2) == 0:
                return False
            f += 6
        return True
    rand_ok = all(is_prime(n) == trial(n) for n in (rng.randrange(10 ** 9, 10 ** 10) for _ in range(60)))
    ok = (sieve_ok and rand_ok and not any(is_prime(c) for c in composites) and all(is_prime(p) for p in primes)
          and not any(is_prime(v) for v in (-7, 0, 1)) and len(MR_BASES_64) == 12)
    return ok, f"sieve<{limit} exact, {len(composites)} strong pseudoprimes rejected, {len(primes)} primes accepted", {}


def _case_gcd_crt():
    rng = random.Random(11)
    bez = True
    for _ in range(3000):
        a, b = rng.randint(-10 ** 12, 10 ** 12), rng.randint(-10 ** 12, 10 ** 12)
        g, x, y = extended_gcd(a, b)
        bez &= g >= 0 and a * x + b * y == g and g == math.gcd(a, b)
    bez &= extended_gcd(0, 0) == (0, 1, 0) and extended_gcd(0, -5)[0] == 5
    p = 10 ** 9 + 7
    inv_ok = all(a * mod_inverse(a, p) % p == 1 for a in (rng.randrange(1, p) for _ in range(500)))
    inv_ok &= mod_inverse(-3, 7) == 2 and mod_inverse(5, 1) == 0
    raised = 0
    for a, m in ((6, 9), (0, 5), (2, 4)):
        try:
            mod_inverse(a, m)
        except ValueError:
            raised += 1
    sunzi = crt([2, 3, 2], [3, 5, 7]) == (23, 105)
    noncop = crt([2, 8], [6, 15]) == (8, 30)
    try:
        crt([1, 2], [4, 6])
        inconsistent_raised = False
    except ValueError:
        inconsistent_raised = True
    brute_ok = True
    for _ in range(400):
        ms = [rng.randint(1, 12) for _ in range(3)]
        rs = [rng.randrange(m) for m in ms]
        lcm = math.lcm(*ms)
        sols = [x for x in range(lcm) if all(x % m == r for m, r in zip(ms, rs))]
        try:
            x, L = crt(rs, ms)
            brute_ok &= sols == [x] and L == lcm
        except ValueError:
            brute_ok &= not sols
    big_ok = True
    for _ in range(200):
        ms = [rng.randint(2, 10 ** 6) for _ in range(5)]
        x0 = rng.randrange(10 ** 30)
        x, L = crt([x0 % m for m in ms], ms)
        big_ok &= L == math.lcm(*ms) and x == x0 % L
    ok = bez and inv_ok and raised == 3 and sunzi and noncop and inconsistent_raised and brute_ok and big_ok \
        and is_pairwise_coprime([3, 5, 7]) and not is_pairwise_coprime([6, 15])
    return ok, "Bezout, modular inverse, coprime + non-coprime CRT vs brute force", {}


def _case_totient():
    def brute(n: int) -> int:
        return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
    small = all(euler_totient(n) == brute(n) for n in range(1, 1200))
    divisor_sum = all(sum(euler_totient(d) for d in range(1, n + 1) if n % d == 0) == n for n in (360, 997, 1024, 5040))
    p, q = 4294967291, 4294967279
    semi = factorize(p * q) == {q: 1, p: 1} and euler_totient(p * q) == (p - 1) * (q - 1)
    f64 = factorize(2 ** 64 - 1) == {3: 1, 5: 1, 17: 1, 257: 1, 641: 1, 65537: 1, 6700417: 1}
    phi64 = euler_totient(2 ** 64 - 1) == 2 * 4 * 16 * 256 * 640 * 65536 * 6700416
    rng = random.Random(3)
    prod_ok = True
    for _ in range(40):
        n = rng.randrange(2, 2 ** 62)
        fac = factorize(n)
        prod_ok &= math.prod(pr ** e for pr, e in fac.items()) == n and all(is_prime(pr) for pr in fac)
    sq = factorize(1000003 ** 2 * 7) == {7: 1, 1000003: 2}
    ok = small and divisor_sum and semi and f64 and phi64 and prod_ok and sq and euler_totient(1) == 1
    return ok, "totient vs gcd brute force; Pollard rho on 64-bit semiprime and 2^64-1", {}


def _case_linear():
    n = 6
    H = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    xs = [Fraction(i + 1) for i in range(n)]
    bvec = [sum(H[i][j] * xs[j] for j in range(n)) for i in range(n)]
    r = solve_exact_linear_system(H, bvec)
    hilbert = r.status == "unique" and r.solution == xs and r.residual_zero and r.rank == n
    under = solve_exact_linear_system([[1, 2], [2, 4]], [3, 6])
    under_ok = under.status == "underdetermined" and under.rank == 1 and under.residual_zero \
        and under.nullspace == [[Fraction(-2), Fraction(1)]]
    incons = solve_exact_linear_system([[1, 2], [2, 4]], [3, 7]).status == "inconsistent"
    over = solve_exact_linear_system([[1, 1], [1, -1], [2, 0]], [3, 1, 4])
    over_ok = over.status == "unique" and over.solution == [Fraction(2), Fraction(1)]
    rng = np.random.default_rng(5)
    A = rng.standard_normal((8, 5))
    an = analyze_matrix(A)
    fac_ok = max(an.qr_residual, an.svd_residual) < 1e-12 and an.numerical_rank == 5 and an.eig_residual is None \
        and np.allclose(an.Q.T @ an.Q, np.eye(5), atol=1e-12)
    Hn = np.array([[1.0 / (i + j + 1) for j in range(8)] for i in range(8)])
    hn = analyze_matrix(Hn)
    hil = 1e9 < hn.condition_number < 1e11 and hn.is_symmetric and hn.is_psd and hn.eig_residual < 1e-12
    B = rng.standard_normal((6, 3)) @ rng.standard_normal((3, 5))
    rank_def = analyze_matrix(B).numerical_rank == 3 and analyze_matrix(B.T @ B).is_psd
    indef = analyze_matrix([[1.0, 2.0], [2.0, 1.0]])
    indef_ok = not indef.is_psd and abs(indef.eigenvalues[0] + 1) < 1e-12 and abs(indef.eigenvalues[1] - 3) < 1e-12
    gen = analyze_matrix(rng.standard_normal((5, 5)))
    gen_ok = gen.eig_residual < 1e-10 and not gen.is_symmetric
    ok = hilbert and under_ok and incons and over_ok and fac_ok and hil and rank_def and indef_ok and gen_ok
    return ok, f"exact Hilbert-6 solve; QR/SVD/eig residuals<1e-12; cond(H8)={hn.condition_number:.3e}", {}


def _case_pgd():
    ok = np.allclose(project_simplex([2.0, 0.0, 0.0]), [1, 0, 0]) and np.allclose(project_simplex([0.3] * 3), [1 / 3] * 3)
    rng = np.random.default_rng(9)
    for _ in range(50):
        v = rng.standard_normal(6) * 2
        p = project_simplex(v)
        theta = float(np.sum(p > 0) and (v[p > 0] - p[p > 0])[0])
        qs = rng.dirichlet(np.ones(6), size=400)
        ok &= abs(p.sum() - 1) < 1e-12 and p.min() >= 0 and np.allclose(p[p > 0], v[p > 0] - theta) \
            and bool(np.all(np.linalg.norm(qs - v, axis=1) >= np.linalg.norm(p - v) - 1e-12))
    c = np.array([1.5, -0.5, 0.3])
    quad = lambda x: 0.5 * float(np.sum((x - c) ** 2))
    qgrad = lambda x: x - c
    box = projected_gradient_descent(quad, qgrad, np.zeros(3), make_box_projection(0.0, 1.0))
    ball = projected_gradient_descent(lambda x: 0.5 * float(np.sum((x - [3, 4]) ** 2)),
                                      lambda x: x - np.array([3.0, 4.0]), [0.0, 0.0], make_l2_ball_projection(1.0))
    ok &= box.converged and np.allclose(box.x, [1, 0, 0.3], atol=1e-9) and np.allclose(ball.x, [0.6, 0.8], atol=1e-9)
    Q = np.diag([1.0, 10.0, 100.0, 4.0])
    q = np.array([0.5, 2.0, -1.0, 0.3])
    fq = lambda x: 0.5 * float(x @ Q @ x) - float(q @ x)
    res = projected_gradient_descent(fq, lambda x: Q @ x - q, np.ones(4) / 4, make_simplex_projection(), tol=1e-8)
    samples = rng.dirichlet(np.ones(4), size=20000)
    best = min(0.5 * float(s @ Q @ s) - float(q @ s) for s in samples)
    ok &= res.converged and res.projected_grad_step_norm < 1e-6 and best >= res.fx - 1e-9 \
        and abs(res.x.sum() - 1) < 1e-12 and res.x.min() >= 0
    fixed = projected_gradient_descent(quad, qgrad, np.zeros(3), make_box_projection(0.0, 1.0), step=0.5)
    ok &= fixed.converged and np.allclose(fixed.x, [1, 0, 0.3], atol=1e-9)
    return bool(ok), f"box/ball/simplex PGD converged; simplex pg-step={res.projected_grad_step_norm:.2e}, iters={res.iterations}", {}


def _lp_bruteforce(c, A, b, maximize):
    c, A, b = np.asarray(c, float), np.asarray(A, float), np.asarray(b, float)
    n = c.size
    G = np.vstack([A, -np.eye(n)])
    h = np.concatenate([b, np.zeros(n)])
    best = None
    for idx in itertools.combinations(range(G.shape[0]), n):
        Gs = G[list(idx)]
        if abs(np.linalg.det(Gs)) < 1e-9:
            continue
        x = np.linalg.solve(Gs, h[list(idx)])
        if np.all(G @ x <= h + 1e-9):
            v = float(c @ x)
            if best is None or (v > best if maximize else v < best):
                best = v
    return best


def _case_lp():
    r = solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
    classic = r.status == "optimal" and abs(r.objective - 36) < 1e-9 and np.allclose(r.x, [2, 6]) \
        and np.allclose(r.dual, [0, 1.5, 1]) and r.kkt["kkt_satisfied"] and r.kkt["duality_gap"] < 1e-9
    r2 = solve_lp([1, 1], [[-1, -2], [-3, -1]], [-4, -6], maximize=False)
    minimize = r2.status == "optimal" and abs(r2.objective - 2.8) < 1e-9 and np.allclose(r2.x, [1.6, 1.2]) \
        and r2.kkt["kkt_satisfied"] and np.all(r2.dual <= 1e-9)
    infeasible = solve_lp([1], [[1], [-1]], [-1, -1]).status == "infeasible"
    unbounded = solve_lp([1, 0], [[-1, 1]], [1]).status == "unbounded"
    beale = solve_lp([-0.75, 20, -0.5, 6], [[0.25, -8, -1, 9], [0.5, -12, -0.5, 3], [0, 0, 1, 0]], [0, 0, 1], maximize=False)
    beale_ok = beale.status == "optimal" and abs(beale.objective + 1.25) < 1e-9 and np.allclose(beale.x, [1, 0, 1, 0]) \
        and beale.kkt["kkt_satisfied"]
    redundant = solve_lp([1, 1], [[1, 1], [-1, -1], [1, 0]], [2, -2, 5])  # equality x+y=2 expressed twice
    redundant_ok = redundant.status == "optimal" and abs(redundant.objective - 2) < 1e-9 and redundant.kkt["kkt_satisfied"]
    rng = np.random.default_rng(21)
    agree = kkt_ok = 0
    n_trials = 80
    n_infeasible = 0
    for t in range(n_trials):
        n, m = int(rng.integers(2, 4)), int(rng.integers(2, 5))
        A = rng.integers(-3, 6, size=(m, n)).astype(float)
        b = rng.integers(-2, 11, size=m).astype(float)
        c = rng.integers(-4, 6, size=n).astype(float)
        A = np.vstack([A, np.ones(n)])
        b = np.append(b, 20.0)
        mx = bool(t % 2 == 0)
        ref = _lp_bruteforce(c, A, b, mx)
        res = solve_lp(c, A, b, maximize=mx)
        if ref is None:
            n_infeasible += 1
            agree += res.status == "infeasible"
            kkt_ok += 1
        else:
            agree += res.status == "optimal" and abs(res.objective - ref) < 1e-7
            kkt_ok += bool(res.kkt and res.kkt["kkt_satisfied"])
    ok = classic and minimize and infeasible and unbounded and beale_ok and redundant_ok \
        and agree == n_trials and kkt_ok == n_trials
    return ok, f"simplex vs vertex enumeration {agree}/{n_trials} ({n_infeasible} infeasible); KKT+strong duality {kkt_ok}/{n_trials}", {}


def _case_calculus():
    ok = True
    r = adaptive_simpson(math.sin, 0, math.pi, 1e-10)
    ok &= abs(r.value - 2.0) < 1e-9 and r.converged and r.n_evals > 5
    g = adaptive_simpson(lambda x: math.exp(-x * x), 0, 3, 1e-11)
    ok &= abs(g.value - math.sqrt(math.pi) / 2 * math.erf(3)) < 1e-10
    peak = adaptive_simpson(lambda x: 1.0 / (1e-2 + (x - 0.3) ** 2), 0, 1, 1e-9, max_depth=30)
    exact = (math.atan(0.7 / 0.1) + math.atan(0.3 / 0.1)) / 0.1
    ok &= abs(peak.value - exact) < 1e-6 * exact
    ok &= abs(adaptive_simpson(math.sin, math.pi, 0).value + 2.0) < 1e-8 and adaptive_simpson(math.sin, 1, 1).value == 0.0
    errs = []
    for n in (20, 40, 80):
        t, y = rk4_solve(lambda t, y: y, 0.0, 1.0, 1.0, n)
        errs.append(abs(y[-1] - math.e))
    order1, order2 = errs[0] / errs[1], errs[1] / errs[2]
    ok &= 14 < order1 < 18 and 14 < order2 < 18 and y.shape == (81,) and t[-1] == 1.0
    t, Y = rk4_solve(lambda t, y: np.array([y[1], -y[0]]), 0.0, 2 * math.pi, [1.0, 0.0], 2000)
    osc = float(np.max(np.abs(Y[:, 0] - np.cos(t))))
    ok &= osc < 1e-9 and Y.shape == (2001, 2) and abs(float(Y[-1] @ Y[-1]) - 1) < 1e-9
    t, y = rk4_solve(lambda t, y: y * (1 - y), 0.0, 5.0, 0.1, 500)
    logi = float(np.max(np.abs(y - 1 / (1 + 9 * np.exp(-t)))))
    ok &= logi < 1e-9
    return bool(ok), f"Simpson evals={r.n_evals}; RK4 order ratios {order1:.2f},{order2:.2f}; oscillator err={osc:.1e}", {}


def _case_topology():
    ok = True
    cyc = graph_betti_numbers(range(5), [(i, (i + 1) % 5) for i in range(5)])
    path = graph_betti_numbers(range(5), [(i, i + 1) for i in range(4)])
    k4 = graph_betti_numbers(range(4), itertools.combinations(range(4), 2))
    k33 = graph_betti_numbers(range(6), [(i, j) for i in range(3) for j in range(3, 6)])
    two = graph_betti_numbers(range(6), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    dup = graph_betti_numbers("abc", [("a", "b"), ("b", "a"), ("b", "c")])
    ok &= (cyc.beta_0, cyc.beta_1) == (1, 1) and (path.beta_0, path.beta_1) == (1, 0) and (k4.beta_1) == 3
    ok &= k33.beta_1 == 4 and (two.beta_0, two.beta_1) == (2, 2) and dup.n_edges == 2 and dup.beta_1 == 0
    try:
        graph_betti_numbers([1], [(1, 1)])
        ok = False
    except ValueError:
        pass
    rng = random.Random(13)
    for _ in range(60):
        nv = rng.randint(2, 9)
        edges = [e for e in itertools.combinations(range(nv), 2) if rng.random() < 0.3]
        gt = graph_betti_numbers(range(nv), edges)
        sc = analyze_simplicial_complex([[v] for v in range(nv)] + [list(e) for e in edges])
        ok &= sc.betti_gf2[0] == gt.beta_0 and (len(sc.betti_gf2) < 2 or sc.betti_gf2[1] == gt.beta_1)
    tetra = list(itertools.combinations(range(4), 3))
    sphere = analyze_simplicial_complex(tetra)
    solid = analyze_simplicial_complex([(0, 1, 2, 3)])
    torus_tris = [tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)] + \
                 [tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)]
    torus = analyze_simplicial_complex(torus_tris)
    rp2 = analyze_simplicial_complex([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 6, 2),
                                      (2, 3, 5), (3, 4, 6), (4, 5, 2), (5, 6, 3), (6, 2, 4)])
    ok &= sphere.face_counts == [4, 6, 4] and sphere.euler_characteristic == 2 and sphere.betti_gf2 == [1, 0, 1] \
        and sphere.closed_surface and sphere.orientable and sphere.genus == 0
    ok &= solid.face_counts == [4, 6, 4, 1] and solid.euler_characteristic == 1 and solid.betti_gf2 == [1, 0, 0, 0]
    ok &= torus.face_counts == [7, 21, 14] and torus.euler_characteristic == 0 and torus.betti_gf2 == [1, 2, 1] \
        and torus.closed_surface and torus.orientable and torus.genus == 1
    ok &= rp2.face_counts == [6, 15, 10] and rp2.euler_characteristic == 1 and rp2.closed_surface \
        and rp2.orientable is False and rp2.genus is None and rp2.betti_gf2 == [1, 1, 1]
    ok &= all(s.euler_poincare_consistent for s in (sphere, solid, torus, rp2))
    ok &= surface_genus(-2) == 2 and surface_genus(1) is None and surface_genus(3) is None and euler_characteristic([5, 9, 6]) == 2
    return bool(ok), "graph Betti numbers; GF(2) homology; sphere/torus/RP2 chi, orientability, genus", {}


def _case_hypothesis_tests():
    ok = abs(regularized_incomplete_beta(0.37, 1, 1) - 0.37) < 1e-14
    ok &= abs(regularized_incomplete_beta(0.37, 3, 1) - 0.37 ** 3) < 1e-14
    ok &= abs(regularized_incomplete_beta(0.37, 1, 4) - (1 - 0.63 ** 4)) < 1e-14
    ok &= abs(regularized_incomplete_beta(0.5, 7.3, 7.3) - 0.5) < 1e-13
    ok &= abs(regularized_incomplete_beta(0.2, 2.5, 4.0) + regularized_incomplete_beta(0.8, 4.0, 2.5) - 1) < 1e-13
    cauchy = max(abs(student_t_two_sided_p(t, 1) - (1 - 2 / math.pi * math.atan(t))) for t in (0.1, 1, 5, 40, 1e3))
    df2 = max(abs(student_t_two_sided_p(t, 2) - (1 - t / math.sqrt(t * t + 2))) for t in (0.3, 1, 3, 30))
    ok &= cauchy < 1e-13 and df2 < 1e-13

    def pdf(t: float, df: float) -> float:
        return math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi) * (1 + t * t / df) ** (-(df + 1) / 2)
    quad_gap = 0.0
    for t, df in ((1.7, 5.5), (2.9, 12.25), (0.4, 3.3)):
        integ = 1 - adaptive_simpson(lambda s: pdf(s, df), -t, t, 1e-12).value
        quad_gap = max(quad_gap, abs(integ - student_t_two_sided_p(t, df)))
    ok &= quad_gap < 1e-9
    w = welch_t_test([0, 2], [1, 3])
    ok &= abs(w.t_stat + 1 / math.sqrt(2)) < 1e-14 and abs(w.df - 2) < 1e-12 and abs(w.p_value - (1 - (1 / math.sqrt(2)) / math.sqrt(2.5))) < 1e-13
    w2 = welch_t_test([1, 3], [2, 6])
    ok &= abs(w2.df - 25 / 17) < 1e-12
    wz = welch_t_test([1, 1, 1], [2, 2, 2])
    ok &= wz.p_value == 0.0 and welch_t_test([1, 1], [1, 1]).p_value == 1.0
    ok &= abs(binomial_test(9, 10) - 22 / 1024) < 1e-14 and abs(binomial_test(9, 10, alternative="greater") - 11 / 1024) < 1e-14
    ok &= abs(binomial_test(9, 10, alternative="less") - 1023 / 1024) < 1e-14 and abs(binomial_test(5, 10) - 1.0) < 1e-12
    ok &= abs(binomial_test(0, 5, 0.3, "greater") - 1.0) < 1e-14
    ok &= abs(binomial_test(3, 4, 0.25) - (math.comb(4, 3) * 0.25 ** 3 * 0.75 + 0.25 ** 4)) < 1e-14
    pt = permutation_test([1, 2, 3], [4, 5, 6])
    pl = permutation_test([1, 2, 3], [4, 5, 6], alternative="less")
    ok &= pt.exact and pt.n_permutations == 20 and abs(pt.p_value - 0.1) < 1e-15 and abs(pl.p_value - 0.05) < 1e-15
    gen = np.random.default_rng(4)
    x1, y1 = list(gen.normal(1.0, 1, 14)), list(gen.normal(0.0, 1, 13))
    mc = permutation_test(x1, y1, n_permutations=20000, seed=17, exact_limit=10)
    mc2 = permutation_test(x1, y1, n_permutations=20000, seed=17, exact_limit=10)
    exact = permutation_test(x1[:7], y1[:6], exact_limit=10 ** 6)
    mc_small = permutation_test(x1[:7], y1[:6], n_permutations=40000, seed=5, exact_limit=10)
    se = math.sqrt(exact.p_value * (1 - exact.p_value) / 40000)
    ok &= (not mc.exact) and mc.p_value == mc2.p_value and abs(mc_small.p_value - exact.p_value) < 4 * se + 1e-4 and exact.exact
    return bool(ok), f"incomplete beta identities, t-CDF vs quadrature (gap {quad_gap:.1e}), Welch, binomial, permutation", {}


def _case_bh_power():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    ok = np.allclose(q, [0.02, 0.04, 0.04, 0.02], atol=1e-15)
    ok &= benjamini_hochberg([]) == [] and benjamini_hochberg([0.9, 0.8]) == [0.9, 0.9]
    rng = random.Random(8)
    for _ in range(100):
        p = [rng.random() ** 2 for _ in range(rng.randint(1, 30))]
        qv = benjamini_hochberg(p)
        order = sorted(range(len(p)), key=p.__getitem__)
        ok &= all(qv[i] >= p[i] - 1e-15 and 0.0 <= qv[i] <= 1.0 for i in range(len(p)))
        ok &= all(qv[order[i]] <= qv[order[i + 1]] + 1e-15 for i in range(len(p) - 1))
    for p_, z in ((0.975, 1.959963984540054), (0.8, 0.8416212335729143), (0.5, 0.0), (0.99, 2.3263478740408408), (1e-9, -5.997807015007687)):
        ok &= abs(norm_ppf(p_) - z) < 1e-12
    ok &= all(abs(norm_cdf(norm_ppf(p_)) - p_) < 1e-14 for p_ in (1e-6, 0.01, 0.3, 0.7, 0.99))
    n_d05 = required_sample_size(0.5)
    n_d02 = required_sample_size(0.2)
    ok &= n_d05 == 63 and n_d02 == 393 and two_sample_power(63, 0.5) >= 0.8 > two_sample_power(62, 0.5)
    ok &= abs(two_sample_power(1e-9, 0.5) - 0.05) < 1e-6 and two_sample_power(500, 1.0) > 0.999999
    ok &= required_sample_size(0.5, alternative="one-sided") < n_d05 and required_sample_size(-0.5) == n_d05
    powers = [two_sample_power(n, 0.4) for n in range(5, 200, 10)]
    ok &= all(a < b for a, b in zip(powers, powers[1:]))
    ok &= abs(two_sample_power(n_d05, 0.0) - 0.05) < 1e-12
    return bool(ok), f"BH worked example + properties; n(d=0.5)={n_d05}, n(d=0.2)={n_d02}; Acklam ppf refined to 1e-12", {}


_CASES: List[Tuple[str, str, CaseFn]] = [
    ("MATH-01", "Miller-Rabin exact for n < 2^64: sieve, strong pseudoprimes, Mersenne/edge primes", _case_primality),
    ("MATH-02", "Extended GCD, modular inverse, CRT (coprime + non-coprime + inconsistent)", _case_gcd_crt),
    ("MATH-03", "Euler totient + Pollard rho factorization vs brute force", _case_totient),
    ("MATH-04", "Exact rational RREF solver and NumPy QR/SVD/eig residuals", _case_linear),
    ("MATH-05", "Projected gradient descent: box, L2 ball, simplex projections", _case_pgd),
    ("MATH-06", "Two-phase simplex vs vertex enumeration, KKT and strong duality", _case_lp),
    ("MATH-07", "Adaptive Simpson and RK4 convergence order", _case_calculus),
    ("MATH-08", "Betti numbers, Euler characteristic, GF(2) homology, surface genus", _case_topology),
    ("MATH-09", "Welch t / incomplete beta / exact binomial / permutation tests", _case_hypothesis_tests),
    ("MATH-10", "Benjamini-Hochberg FDR, Acklam inverse normal, power and sample size", _case_bh_power),
]


def run_verification_suite() -> VerificationSuiteReport:
    results: List[VerificationCaseResult] = []
    for case_id, title, fn in _CASES:
        t0 = time.perf_counter()
        try:
            passed, detail, metrics = fn()
        except Exception as exc:  # a crashing case is a failing case
            passed, detail, metrics = False, f"exception: {type(exc).__name__}: {exc}", {}
        results.append(VerificationCaseResult(case_id, title, bool(passed), detail, metrics,
                                              time.perf_counter() - t0))
    n_pass = sum(r.passed for r in results)
    return VerificationSuiteReport(
        suite_id=SUITE_ID, domain_id=DOMAIN_ID, total=len(results), passed=n_pass,
        failed=len(results) - n_pass, all_passed=n_pass == len(results),
        cases=results, generated_at_et=now_et_iso(),
    )


if __name__ == "__main__":
    rep = run_verification_suite()
    for c in rep.cases:
        print(f"{'PASS' if c.passed else 'FAIL'} {c.case_id} {c.title} :: {c.detail}")
    print(f"{rep.suite_id}: {rep.passed}/{rep.total}")
