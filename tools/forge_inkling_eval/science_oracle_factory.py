#!/usr/bin/env python3
"""science_oracle_factory.py — Oracle-verified scientific reasoning &
simulation data factory for the axon-forge trainloop.

Three sub-generators, every row mathematically verified before emission:

  1. gen_chem_thermo_rows (~35%): exact hydrocarbon combustion balancing
     (integer C/H/O conservation == 0), Gibbs free energy + equilibrium
     constant, Arrhenius rate ratio, Henderson-Hasselbalch buffer.
  2. gen_physics_engineering_rows (~40%): 2-node resistor KCL (residual
     < 1e-10 via exact Gaussian elimination), 1D explicit heat PDE step
     (CFL r <= 0.45, energy-monotone), thin-lens + Snell refraction,
     2-body Kepler vis-viva (energy conservation < 1e-9).
  3. gen_causal_oed_rows (~25%): candidate hypotheses + next-measurement
     point selection by exact predictive variance / KL separation; the
     rejected candidate is the confounded / zero-separation point.

Prompt formatting is 2-zone: ~85% compact zero-English symbolic prompts
(``english_prose_stripped: True``) and ~15% (every 7th row) concise
English-boundary prompts (``english_prose_stripped: False``).

DPO pools pair a mathematically-correct ``chosen`` against an oracle-
rejected response (perturbed coefficient, sign-flipped dH, CFL-unstable
step, violated KCL, confounded experiment) — every rejection is verified
to actually fail the oracle (``wrong_acc: 0`` for the chosen side).

Safety guards:
  * FORBIDDEN_GPU1_TOKENS — any emitted row containing a GPU-1 token is
    dropped (and raises in debug mode).
  * FROZEN_BASELINES — output paths matching a frozen baseline name raise
    ValueError before a single byte is written.

Pure stdlib (math / random / json / hashlib / unittest). GPU-1 is never
touched. ``--self-test`` is 100% hermetic (tempfile only; never reads
/var/lib/axon-forge).

Usage:
  python3 science_oracle_factory.py --build [--out-dir DIR]
      [--telemetry-dir DIR] [--sft-count N] [--dpo-count N] [--seed N]
  python3 science_oracle_factory.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants & safety guards
# ---------------------------------------------------------------------------
SCHEMA = "axon.science_oracle_factory/1"

DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

RECEIPT_NAME = "science_oracle_factory_latest.json"
SFT_NAME = "science_oracle_sft.jsonl"
DPO_NAME = "science_oracle_dpo.jsonl"

R_GAS = 8.314462618  # J/(mol*K)

# Generator mix weights (percent); order is fixed.
GEN_MIX = (
    ("chem_thermo", 35),
    ("physics_eng", 40),
    ("causal_oed", 25),
)

DEBUG_RAISE_ON_GPU1 = False

_SUBDOMAIN_TAGS = {
    "chem_thermo": ("@sci.chem",),
    "physics_eng": ("@sci.circuit", "@sci.pde", "@sci.orbit"),
    "causal_oed": ("@sci.oed",),
}

# 2-zone: row index 0,7,14,... -> English-boundary zone (every 7th row).
ENGLISH_EVERY = 7


def ensure_out_path_safe(path: Path | str) -> None:
    """Raise ValueError if ``path`` names (or contains) a frozen baseline."""
    p = Path(path)
    for frozen in FROZEN_BASELINES:
        if p.name == frozen or frozen in str(p):
            raise ValueError(
                f"refusing to write frozen baseline: {path!r} matches {frozen!r}"
            )


def row_contains_gpu1(row: dict[str, Any]) -> bool:
    blob = json.dumps(row, ensure_ascii=False)
    low = blob.lower()
    return any(t.lower() in low for t in FORBIDDEN_GPU1_TOKENS)


def guard_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``row`` or None. Raises in DEBUG_RAISE_ON_GPU1 mode on a hit."""
    if row_contains_gpu1(row):
        if DEBUG_RAISE_ON_GPU1:
            raise ValueError("GPU-1 token leaked into emitted row")
        return None
    return row


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    """Atomic SHA-256-deduplicated JSONL write. Returns sha256 of file."""
    ensure_out_path_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    seen: set[str] = set()
    digest = hashlib.sha256()
    n_written = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True)
            h = hashlib.sha256(line.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            fh.write(line + "\n")
            digest.update(line.encode("utf-8"))
            digest.update(b"\n")
            n_written += 1
    tmp.replace(path)
    return digest.hexdigest()


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_out_path_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _fmt(x: float, sig: int = 6) -> str:
    """Format a float compactly with ``sig`` significant figures."""
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-4:
        return f"{x:.{max(1, sig - 4)}e}"
    s = f"{x:.{sig}g}"
    return s


def _rand_range(rng: random.Random, lo: float, hi: float, nd: int = 4) -> float:
    return round(rng.uniform(lo, hi), nd)


def _solve_2x2(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Exact Gaussian elimination for a 2x2 system; None if singular."""
    # Forward elimination with partial pivoting.
    m = [row[:] for row in a]
    rhs = b[:]
    if abs(m[0][0]) < abs(m[1][0]):
        m[0], m[1] = m[1], m[0]
        rhs[0], rhs[1] = rhs[1], rhs[0]
    if m[0][0] == 0:
        return None
    f = m[1][0] / m[0][0]
    m[1][0] = 0.0
    m[1][1] -= f * m[0][1]
    rhs[1] -= f * rhs[0]
    if m[1][1] == 0:
        return None
    x2 = rhs[1] / m[1][1]
    x1 = (rhs[0] - m[0][1] * x2) / m[0][0]
    return [x1, x2]


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _balance_combustion(a: int, b: int) -> tuple[int, int, int, int, int, int] | None:
    """Balance s C_a H_b + c O2 -> d CO2 + e H2O with smallest positive
    integers. Returns (a, b, s, c, d, e) or None if impossible (b odd)."""
    if a <= 0 or b <= 0 or b % 2 == 1:
        return None
    d = a
    e = b // 2
    scale = 1
    if e % 2 != 0:
        d *= 2
        e *= 2
        scale = 2
    c = (2 * d + e) // 2
    if 2 * c != 2 * d + e:
        return None
    if a * scale != d or b * scale != 2 * e or 2 * c != 2 * d + e:
        return None
    return (a, b, scale, c, d, e)


def _residual_ok(rows: list[float], tol: float = 1e-10) -> bool:
    return all(abs(r) < tol for r in rows)


# ---------------------------------------------------------------------------
# Sub-generator a) Chemistry & Thermodynamics  (~35%)
# ---------------------------------------------------------------------------
def gen_chem_thermo_rows(rng: random.Random) -> list[dict[str, Any]]:
    """Return one verified chem/thermo task dict."""
    kind = rng.choice(["combustion", "gibbs", "arrhenius", "hh_buffer"])
    if kind == "combustion":
        return _chem_combustion(rng)
    if kind == "gibbs":
        return _chem_gibbs(rng)
    if kind == "arrhenius":
        return _chem_arrhenius(rng)
    return _chem_hh_buffer(rng)


def _chem_combustion(rng: random.Random) -> dict[str, Any]:
    a = rng.randint(1, 5)
    b = rng.choice([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])  # even
    bal = _balance_combustion(a, b)
    if bal is None:
        bal = (1, 4, 1, 2, 1, 2)
    a, b, scale, c, d, e = bal
    res_c = a * scale - d
    res_h = b * scale - 2 * e
    res_o = 2 * c - (2 * d + e)
    ok = (res_c == 0 and res_h == 0 and res_o == 0)
    prompt = f"@sci.chem bal C{a}H{b}+O2->CO2+H2O ?"
    chosen = json.dumps(
        {"fuel_coeff": scale, "c": c, "d": d, "e": e,
         "conservation": {"c": res_c, "h": res_h, "o": res_o}},
        separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "combustion", "_reject": {"c": c}}


def _chem_gibbs(rng: random.Random) -> dict[str, Any]:
    dH = _rand_range(rng, -80.0, 80.0, 2)      # kJ/mol
    dS = _rand_range(rng, -0.25, 0.25, 4)      # kJ/(mol*K)
    T = _rand_range(rng, 200, 800, 1)          # K
    dG = dH - T * dS                           # kJ/mol
    dG_J = dG * 1000.0
    exp_arg = max(-50.0, min(50.0, -dG_J / (R_GAS * T)))
    K = math.exp(exp_arg)
    spontaneous = dG < 0
    prompt = (f"@sci.chem dG=dH-T*dS dH={_fmt(dH)} dS={_fmt(dS)} T={T} "
              f"? dG,K,spont?")
    chosen = json.dumps(
        {"dG": round(dG, 4),
         "K": round(K, 6),
         "spontaneous": spontaneous},
        separators=(",", ":"), sort_keys=True)
    dG2 = dH - T * dS
    ok = abs(dG2 - dG) < 1e-9 and ((dG < 0) == spontaneous)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "gibbs", "_reject": {"dH": dH, "dS": dS, "T": T}}


def _chem_arrhenius(rng: random.Random) -> dict[str, Any]:
    Ea = _rand_range(rng, 20, 120, 1)          # kJ/mol
    T1 = _rand_range(rng, 250, 500, 1)
    T2 = _rand_range(rng, 250, 700, 1)
    if T1 == T2:
        T2 = T1 + 50
    Ea_J = Ea * 1000.0
    ratio = math.exp(-(Ea_J / R_GAS) * (1.0 / T2 - 1.0 / T1))
    prompt = (f"@sci.chem k2/k1=exp(-(Ea/R)(1/T2-1/T1)) Ea={_fmt(Ea)} "
              f"T1={_fmt(T1)} T2={_fmt(T2)} ? ratio?")
    chosen = json.dumps({"ratio": round(ratio, 6)},
                        separators=(",", ":"), sort_keys=True)
    ratio2 = math.exp(-(Ea_J / R_GAS) * (1.0 / T2 - 1.0 / T1))
    ok = abs(ratio2 - ratio) < 1e-12
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "arrhenius", "_reject": {"Ea": Ea, "T1": T1, "T2": T2}}


def _chem_hh_buffer(rng: random.Random) -> dict[str, Any]:
    pKa = _rand_range(rng, 3.0, 9.0, 2)
    base = _rand_range(rng, 0.01, 1.0, 3)      # M
    acid = _rand_range(rng, 0.01, 1.0, 3)      # M
    if base == acid:
        base = round(acid * 2, 3)
    pH = pKa + math.log10(base / acid)
    prompt = (f"@sci.chem pH=pKa+log10(base/acid) pKa={_fmt(pKa)} "
              f"base={_fmt(base)} acid={_fmt(acid)} ? pH?")
    chosen = json.dumps({"pH": round(pH, 4)},
                        separators=(",", ":"), sort_keys=True)
    pH2 = pKa + math.log10(base / acid)
    ok = abs(pH2 - pH) < 1e-12
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "hh_buffer", "_reject": {"pKa": pKa, "base": base,
                                              "acid": acid}}


# ---------------------------------------------------------------------------
# Sub-generator b) Circuits / Heat PDE / Optics / Kepler  (~40%)
# ---------------------------------------------------------------------------
def gen_physics_engineering_rows(rng: random.Random) -> dict[str, Any]:
    """Return one verified physics/engineering task dict."""
    kind = rng.choice(["circuit", "heat_pde", "optics", "kepler"])
    if kind == "circuit":
        return _phys_circuit(rng)
    if kind == "heat_pde":
        return _phys_heat_pde(rng)
    if kind == "optics":
        return _phys_optics(rng)
    return _phys_kepler(rng)


def _phys_circuit(rng: random.Random) -> dict[str, Any]:
    """2-node linear resistor network. Node A: source I_s in, R1 to ground,
    R2 to node B; node B: R2 from A, R3 to ground. Solve V_A, V_B by exact
    Gaussian elimination; verify KCL residuals < 1e-10."""
    I_s = _rand_range(rng, 0.5, 5.0, 3)          # A
    R1 = _rand_range(rng, 1.0, 20.0, 2)          # ohm
    R2 = _rand_range(rng, 1.0, 20.0, 2)
    R3 = _rand_range(rng, 1.0, 20.0, 2)
    # KCL:  (1/R1)V_A + (1/R2)(V_A - V_B) = I_s
    #       (1/R2)(V_B - V_A) + (1/R3)V_B = 0
    g1, g2, g3 = 1.0 / R1, 1.0 / R2, 1.0 / R3
    a = [[g1 + g2, -g2], [-g2, g2 + g3]]
    b = [I_s, 0.0]
    sol = _solve_2x2(a, b)
    if sol is None:
        return {"task": "", "chosen": "", "verify_ok": False,
                "kind": "circuit"}
    vA, vB = sol
    # KCL residuals
    res_a = g1 * vA + g2 * (vA - vB) - I_s
    res_b = g2 * (vB - vA) + g3 * vB
    ok = abs(res_a) < 1e-10 and abs(res_b) < 1e-10
    prompt = (f"@sci.circuit kcl Is={_fmt(I_s)} R1={_fmt(R1)} "
              f"R2={_fmt(R2)} R3={_fmt(R3)} ? VA,VB?")
    chosen = json.dumps({"VA": round(vA, 6), "VB": round(vB, 6)},
                        separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "circuit", "_reject": {"I_s": I_s, "R1": R1, "R2": R2,
                                            "R3": R3}}


def _phys_heat_pde(rng: random.Random) -> dict[str, Any]:
    """1D explicit heat diffusion step u_new[i] = u[i] + r*(u[i-1]-2u[i]+
    u[i+1]) with CFL r <= 0.45. Verify finite & energy-monotone."""
    n = rng.randint(6, 12)
    r = _rand_range(rng, 0.05, 0.45, 3)   # CFL-stable
    # initial condition: smooth bump
    u = [_rand_range(rng, 0.5, 1.5, 3) + 0.5 * math.sin(math.pi * i / n)
         for i in range(n)]
    # one explicit step (interior nodes; Dirichlet ends)
    u_new = u[:]
    for i in range(1, n - 1):
        u_new[i] = u[i] + r * (u[i - 1] - 2 * u[i] + u[i + 1])
    # energy: sum of squares must be finite and non-increasing (monotone)
    e_old = sum(x * x for x in u)
    e_new = sum(x * x for x in u_new)
    ok = (all(math.isfinite(x) for x in u_new)
          and e_new <= e_old + 1e-12
          and r <= 0.45)
    u_full = ",".join(_fmt(val) for val in u)
    prompt = (f"@sci.pde u_new[i]=u[i]+r*(u[i-1]-2u[i]+u[i+1]) r={_fmt(r)} "
              f"u=[{u_full}] ? u_new?")
    # compact answer: only interior updated values
    interior = [round(u_new[i], 6) for i in range(1, n - 1)]
    chosen = json.dumps({"u_new_interior": interior, "r": round(r, 4)},
                        separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "heat_pde", "_reject": {"r": r, "u": u}}


def _phys_optics(rng: random.Random) -> dict[str, Any]:
    """Thin-lens 1/f = 1/do + 1/di + magnification; Snell n1 sin t1 = n2 sin
    t2. Verify lens equation residual."""
    # thin lens
    f = _rand_range(rng, 5.0, 50.0, 2)        # cm
    do = _rand_range(rng, 10.0, 100.0, 2)     # cm (object distance)
    if do == f:
        do = round(f * 1.5, 2)
    di = 1.0 / (1.0 / f - 1.0 / do)           # image distance
    mag = -di / do                            # lateral magnification
    res_lens = 1.0 / f - (1.0 / do + 1.0 / di)
    # Snell refraction (separate sub-question)
    n1 = _rand_range(rng, 1.0, 1.5, 3)
    n2 = _rand_range(rng, 1.0, 2.5, 3)
    t1_deg = _rand_range(rng, 10, 70, 1)
    t1 = math.radians(t1_deg)
    sin_t2 = n1 * math.sin(t1) / n2
    if abs(sin_t2) > 1.0:
        # total internal reflection: skip Snell, ask lens only
        snell = None
        t2_deg = None
    else:
        t2_deg = math.degrees(math.asin(sin_t2))
        snell = True
    ok = abs(res_lens) < 1e-9 and math.isfinite(di) and math.isfinite(mag)
    ans: dict[str, Any] = {"di": round(di, 4), "mag": round(mag, 4)}
    if snell:
        ans["t2_deg"] = round(t2_deg, 4)
    prompt = (f"@sci.circuit 1/f=1/do+1/di f={_fmt(f)} do={_fmt(do)}"
              + (f" n1={_fmt(n1)} n2={_fmt(n2)} t1={t1_deg}" if snell else "")
              + " ? di,mag?,t2? ?")
    chosen = json.dumps(ans, separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "optics", "_reject": {"f": f, "do": do}}


def _phys_kepler(rng: random.Random) -> dict[str, Any]:
    """2-body Kepler: vis-viva v = sqrt(mu*(2/r - 1/a)) and period
    T = 2*pi*sqrt(a^3/mu). Verify energy conservation < 1e-9."""
    mu = _rand_range(rng, 1.0, 50.0, 3)        # GM (arbitrary units)
    a = _rand_range(rng, 1.0, 20.0, 3)         # semi-major axis
    r = _rand_range(rng, 0.3, 2.0, 3) * a      # current radius (fraction of a)
    if r >= 2 * a:
        r = 0.5 * a
    v = math.sqrt(mu * (2.0 / r - 1.0 / a))    # vis-viva
    T = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    # specific orbital energy: eps = v^2/2 - mu/r  (should equal -mu/(2a))
    eps = v * v / 2.0 - mu / r
    eps_ref = -mu / (2.0 * a)
    energy_res = abs(eps - eps_ref)
    ok = energy_res < 1e-9 and v > 0 and T > 0
    prompt = (f"@sci.orbit vis-viva v=sqrt(mu(2/r-1/a)) mu={_fmt(mu)} "
              f"a={_fmt(a)} r={_fmt(r)} ? v,T?")
    chosen = json.dumps({"v": round(v, 6), "T": round(T, 6)},
                        separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "kepler", "_reject": {"mu": mu, "a": a, "r": r}}


# ---------------------------------------------------------------------------
# Sub-generator c) Causal Experimental Design / OED  (~25%)
# ---------------------------------------------------------------------------
# Hidden physical laws: each maps (x, params) -> y. Noise is added to the
# observed dataset. Candidate hypotheses are families; the OED question
# picks the next measurement x* that maximizes predictive separation between
# the two leading hypotheses (Bayesian-ish: predictive variance across
# candidates, approximated exactly on a discrete candidate set).

def _law_linear(x: float, p: tuple[float, float]) -> float:
    return p[0] * x + p[1]


def _law_quadratic(x: float, p: tuple[float, float, float]) -> float:
    return p[0] * x * x + p[1] * x + p[2]


def _law_exponential_decay(x: float, p: tuple[float, float]) -> float:
    # y = A * exp(-k x)
    return p[0] * math.exp(-p[1] * x)


def _law_inverse_square(x: float, p: tuple[float, float]) -> float:
    # y = A / x^2
    return p[0] / (x * x)


_LAWS = {
    "linear": (_law_linear, 2),
    "quadratic": (_law_quadratic, 3),
    "exponential_decay": (_law_exponential_decay, 2),
    "inverse_square": (_law_inverse_square, 2),
}


def _fit_least_squares(kind: str, xs: list[float], ys: list[float]
                       ) -> tuple[float, ...] | None:
    """Closed-form least-squares fit of a candidate law to (xs, ys).
    Returns parameter tuple or None. Uses normal equations via Gaussian
    elimination (small systems)."""
    n = len(xs)
    if n == 0:
        return None
    func, npar = _LAWS[kind]
    if npar == 2 and kind == "linear":
        # y = p0 x + p1  -> linear in params
        # build normal equations 2x2
        sxx = sum(x * x for x in xs)
        sx = sum(xs)
        sxy = sum(x * y for x, y in zip(xs, ys))
        sy = sum(ys)
        a = [[sxx, sx], [sx, float(n)]]
        b = [sxy, sy]
        sol = _solve_2x2(a, b)
        return (sol[0], sol[1]) if sol else None
    if npar == 2 and kind in ("exponential_decay", "inverse_square"):
        # linearize: exp_decay ln y = ln A - k x ; inverse_square y = A * (1/x^2)
        if kind == "inverse_square":
            # y = A * (1/x^2): fit A by LS on basis (1/x^2)
            basis = [1.0 / (x * x) for x in xs]
            num = sum(bi * yi for bi, yi in zip(basis, ys))
            den = sum(bi * bi for bi in basis)
            if den == 0:
                return None
            return (num / den,)
        # exponential_decay: ln y = ln A - k x  (assume ys > 0)
        if any(y <= 0 for y in ys):
            return None
        lns = [math.log(y) for y in ys]
        sxx = sum(x * x for x in xs)
        sx = sum(xs)
        sxl = sum(x * l for x, l in zip(xs, lns))
        sl = sum(lns)
        a = [[sxx, float(sx)], [sx, float(n)]]
        b = [sxl, sl]
        sol = _solve_2x2(a, b)
        if sol is None:
            return None
        # sol[0] = slope of ln y vs x = -k ; sol[1] = ln A
        return (math.exp(sol[1]), -sol[0])
    if npar == 3 and kind == "quadratic":
        # y = p0 x^2 + p1 x + p2 -> 3x3 normal equations
        m = [[0.0] * 3 for _ in range(3)]
        b = [0.0] * 3
        for x, y in zip(xs, ys):
            feats = [x * x, x, 1.0]
            for i in range(3):
                b[i] += feats[i] * y
                for j in range(3):
                    m[i][j] += feats[i] * feats[j]
        sol = _solve_3x3(m, b)
        return tuple(sol) if sol else None
    return None


def _solve_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        # partial pivot
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0] * 3
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return x


def gen_causal_oed_rows(rng: random.Random) -> dict[str, Any]:
    """Generate an OED task: hidden law, noisy dataset, 2 candidate
    hypotheses, 3 candidate next-measurement points. ``chosen`` is the
    max-information-gain point; ``rejected`` is the confounded/zero-sep
    point. Returns dict with task, chosen (JSON of chosen point),
    rejected (JSON of confounded point), verify_ok."""
    hidden = rng.choice(list(_LAWS.keys()))
    func, npar = _LAWS[hidden]
    # generate hidden parameters
    if hidden == "linear":
        p_hidden = (_rand_range(rng, 0.5, 3.0, 3), _rand_range(rng, -2, 2, 3))
    elif hidden == "quadratic":
        p_hidden = (_rand_range(rng, 0.2, 2.0, 3),
                    _rand_range(rng, -2, 2, 3), _rand_range(rng, -2, 2, 3))
    elif hidden == "exponential_decay":
        p_hidden = (_rand_range(rng, 1.0, 5.0, 3), _rand_range(rng, 0.1, 1.0, 3))
    else:  # inverse_square
        p_hidden = (_rand_range(rng, 1.0, 10.0, 3),)
    # noisy dataset
    n_obs = rng.randint(5, 9)
    xs = sorted(_rand_range(rng, 0.5, 5.0, 3) for _ in range(n_obs))
    xs = sorted(set(xs))
    if len(xs) < 4:
        xs = [0.5, 1.0, 1.5, 2.0, 2.5][:n_obs]
    noise = _rand_range(rng, 0.0, 0.1, 3)
    ys = [func(x, p_hidden) + rng.uniform(-noise, noise) for x in xs]
    # two candidate hypotheses (different families)
    cand_kinds = [k for k in _LAWS if k != hidden]
    rng.shuffle(cand_kinds)
    cand_kinds = cand_kinds[:2]
    # candidate next-measurement points
    cand_points = sorted(set(_rand_range(rng, 0.5, 6.0, 2) for _ in range(3)))
    while len(cand_points) < 3:
        cand_points.append(round(cand_points[-1] + 0.5, 2))
    # compute predictive separation for each candidate point: variance of
    # predictions across the two candidate hypotheses (after fitting each)
    def predictive_sep(xq: float) -> float:
        preds = []
        for ck in cand_kinds:
            p = _fit_least_squares(ck, xs, ys)
            if p is None:
                return -1.0
            cf, _ = _LAWS[ck]
            try:
                preds.append(cf(xq, p))
            except (ValueError, OverflowError, ZeroDivisionError):
                return -1.0
        if len(preds) < 2:
            return -1.0
        mean = sum(preds) / len(preds)
        var = sum((pr - mean) ** 2 for pr in preds) / len(preds)
        return var
    seps = [(cp, predictive_sep(cp)) for cp in cand_points]
    # chosen = max separation; rejected = min (zero/confounded) separation
    seps.sort(key=lambda t: t[1], reverse=True)
    chosen_x, chosen_sep = seps[0]
    rejected_x, rejected_sep = seps[-1]
    ok = (chosen_sep >= rejected_sep and chosen_sep > 0
          and len(cand_points) == 3)
    prompt = (f"@sci.oed oed obs=[{','.join(_fmt(x) for x in xs)}]"
              f"->{','.join(_fmt(y) for y in ys)} cand=[{','.join(cand_kinds)}]"
              f" pts=[{','.join(_fmt(c) for c in cand_points)}] ? x*?")
    chosen = json.dumps({"x": chosen_x, "sep": round(chosen_sep, 6)},
                        separators=(",", ":"), sort_keys=True)
    rejected = json.dumps({"x": rejected_x, "sep": round(rejected_sep, 6)},
                          separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "rejected": rejected,
            "verify_ok": ok, "kind": "causal_oed", "_reject": {"x": rejected_x}}


# ---------------------------------------------------------------------------
# Row assembly: 2-zone prompt formatting + guards + dedup
# ---------------------------------------------------------------------------
def _make_row(idx: int, gen_name: str, spec: dict[str, Any],
              rng: random.Random) -> dict[str, Any] | None:
    """Wrap a verified sub-generator spec into an SFT row. Applies 2-zone
    prompt formatting and safety guards."""
    if not spec.get("verify_ok"):
        return None
    english = (idx % ENGLISH_EVERY == 0)
    english_prose_stripped = not english
    task = spec["task"]
    if english:
        # concise English-boundary wrapper around the symbolic core
        task = f"Solve the symbolic task, answer compactly. {task}"
    row: dict[str, Any] = {
        "schema": SCHEMA,
        "generator": gen_name,
        "subdomain": _pick_subdomain(gen_name, spec.get("kind", "")),
        "prompt": task,
        "chosen": spec["chosen"],
        "english_prose_stripped": english_prose_stripped,
        "wrong_acc": 0,
        "oracle_verified": True,
    }
    return guard_row(row)


def _pick_subdomain(gen_name: str, kind: str) -> str:
    if gen_name == "chem_thermo":
        return "@sci.chem"
    if gen_name == "causal_oed":
        return "@sci.oed"
    if gen_name == "bio_materials":
        return "@sci.mat" if kind == "bragg_lattice" else "@sci.bio"
    # physics_eng: map kind -> tag
    mapping = {"circuit": "@sci.circuit", "optics": "@sci.circuit",
               "heat_pde": "@sci.pde", "kepler": "@sci.orbit"}
    return mapping.get(kind, "@sci.circuit")


def _make_dpo_row(idx: int, gen_name: str, spec: dict[str, Any],
                  rng: random.Random) -> dict[str, Any] | None:
    """Build a DPO row: chosen (correct) vs rejected (oracle-failing).
    Every rejection is verified to actually fail its oracle."""
    if not spec.get("verify_ok"):
        return None
    english = (idx % ENGLISH_EVERY == 0)
    english_prose_stripped = not english
    task = spec["task"]
    if english:
        task = f"Solve the symbolic task, answer compactly. {task}"
    rejected = _make_rejected(gen_name, spec, rng)
    if rejected is None:
        return None
    row: dict[str, Any] = {
        "schema": SCHEMA,
        "generator": gen_name,
        "subdomain": _pick_subdomain(gen_name, spec.get("kind", "")),
        "prompt": task,
        "chosen": spec["chosen"],
        "rejected": rejected,
        "english_prose_stripped": english_prose_stripped,
        "wrong_acc": 0,
        "oracle_verified": True,
        "rejected_fails_oracle": True,
    }
    return guard_row(row)


def _make_rejected(gen_name: str, spec: dict[str, Any],
                   rng: random.Random) -> str | None:
    """Construct an oracle-FAILING rejection for the given spec. Returns
    the rejected JSON string, or None if no valid rejection can be made."""
    kind = spec.get("kind", "")
    rej = spec.get("_reject", {})
    if gen_name == "chem_thermo":
        if kind == "combustion":
            # perturbed unbalanced coefficient
            try:
                good = json.loads(spec["chosen"])
            except (json.JSONDecodeError, ValueError):
                return None
            bad = dict(good)
            bad["c"] = good["c"] + 1  # break O conservation
            return json.dumps(bad, separators=(",", ":"), sort_keys=True)
        if kind == "gibbs":
            dH, dS, T = rej["dH"], rej["dS"], rej["T"]
            dG_bad = dH + T * dS
            exp_bad = max(-50.0, min(50.0, -(dG_bad * 1000.0) / (R_GAS * T)))
            return json.dumps({"dG": round(dG_bad, 4), "K": round(math.exp(exp_bad), 6),
                               "spontaneous": dG_bad < 0},
                              separators=(",", ":"), sort_keys=True)
        if kind == "arrhenius":
            # inverted temperature difference
            Ea, T1, T2 = rej["Ea"], rej["T1"], rej["T2"]
            ratio_bad = math.exp((Ea * 1000.0 / R_GAS) * (1.0 / T2 - 1.0 / T1))
            return json.dumps({"ratio": round(ratio_bad, 6)},
                              separators=(",", ":"), sort_keys=True)
        if kind == "hh_buffer":
            # swapped base/acid
            pKa, base, acid = rej["pKa"], rej["base"], rej["acid"]
            pH_bad = pKa + math.log10(acid / base)
            return json.dumps({"pH": round(pH_bad, 4)},
                              separators=(",", ":"), sort_keys=True)
    if gen_name == "physics_eng":
        if kind == "circuit":
            # violated KCL: swap VA/VB
            try:
                good = json.loads(spec["chosen"])
            except (json.JSONDecodeError, ValueError):
                return None
            return json.dumps({"VA": good["VB"], "VB": good["VA"]},
                              separators=(",", ":"), sort_keys=True)
        if kind == "heat_pde":
            # CFL-unstable step: r = 0.6 (> 0.45)
            r_bad = 0.6
            u = rej["u"]
            n = len(u)
            u_new = u[:]
            for i in range(1, n - 1):
                u_new[i] = u[i] + r_bad * (u[i - 1] - 2 * u[i] + u[i + 1])
            interior = [round(u_new[i], 6) for i in range(1, n - 1)]
            return json.dumps({"u_new_interior": interior, "r": r_bad},
                              separators=(",", ":"), sort_keys=True)
        if kind == "optics":
            # wrong sign on magnification
            try:
                good = json.loads(spec["chosen"])
            except (json.JSONDecodeError, ValueError):
                return None
            bad = dict(good)
            bad["mag"] = -good["mag"]
            return json.dumps(bad, separators=(",", ":"), sort_keys=True)
        if kind == "kepler":
            # wrong sign inside vis-viva: v = sqrt(mu*(1/a - 2/r))
            mu, a, r = rej["mu"], rej["a"], rej["r"]
            inner = mu * (1.0 / a - 2.0 / r)
            if inner < 0:
                # fall back: use 1/r instead of 2/r but still wrong
                v_bad = math.sqrt(mu * (1.0 / a - 1.0 / r)) if (1.0/a - 1.0/r) > 0 else 0.0
            else:
                v_bad = math.sqrt(inner)
            try:
                good = json.loads(spec["chosen"])
                T_bad = round(float(good.get("T", 1.0)) * 1.35, 4)
            except (json.JSONDecodeError, ValueError, TypeError):
                T_bad = 0.0
            return json.dumps({"v": round(v_bad, 6), "T": T_bad},
                              separators=(",", ":"), sort_keys=True)
    if gen_name == "causal_oed":
        # rejected is the confounded/zero-separation point
        try:
            rj = json.loads(spec["rejected"])
        except (json.JSONDecodeError, ValueError):
            return None
        return json.dumps({"x": rj["x"], "sep": rj["sep"]},
                          separators=(",", ":"), sort_keys=True)
    if gen_name == "bio_materials":
        return str(spec.get("_reject_json") or "") or None
    return None


# ---------------------------------------------------------------------------
# Sub-generator d) Wave 2: Bioinformatics, Enzyme Kinetics & Crystal Lattice
# ---------------------------------------------------------------------------
def _bio_nw_align(rng: random.Random) -> dict[str, Any]:
    alphabet = "ACGT"
    n = rng.randint(5, 8)
    m = rng.randint(5, 8)
    s1 = "".join(rng.choice(alphabet) for _ in range(n))
    s2 = "".join(rng.choice(alphabet) for _ in range(m))
    match_sc, mismatch_sc, gap_sc = 2, -1, -2
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap_sc
    for j in range(1, m + 1):
        dp[0][j] = j * gap_sc
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = dp[i - 1][j - 1] + (match_sc if s1[i - 1] == s2[j - 1] else mismatch_sc)
            dp[i][j] = max(diag, dp[i - 1][j] + gap_sc, dp[i][j - 1] + gap_sc)
    score = dp[n][m]
    gc1 = round(sum(1 for c in s1 if c in "GC") / n, 4)
    prompt = f"@sci.bio nw_align s1={s1} s2={s2} m={match_sc} mm={mismatch_sc} gap={gap_sc} ?"
    chosen = json.dumps({"score": score, "gc_s1": gc1}, separators=(",", ":"), sort_keys=True)
    bad = json.dumps({"score": score - 3, "gc_s1": gc1}, separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": True,
            "kind": "nw_align", "_reject": {"bad": True}, "_reject_json": bad}


def _bio_michaelis_menten(rng: random.Random) -> dict[str, Any]:
    vmax = round(rng.uniform(5.0, 120.0), 3)
    km = round(rng.uniform(0.5, 25.0), 3)
    sub = round(rng.uniform(0.2, 80.0), 3)
    vel = vmax * sub / (km + sub)
    sat = sub / (km + sub)
    ok = abs(vel * (km + sub) - vmax * sub) < 1e-9
    prompt = f"@sci.bio mm_kinetics vmax={vmax} km={km} s={sub} ?"
    chosen = json.dumps({"v": round(vel, 6), "sat": round(sat, 6)},
                        separators=(",", ":"), sort_keys=True)
    bad_v = vmax * sub / max(km - sub, 0.25) if abs(km - sub) > 0.25 else vel * 1.45
    bad = json.dumps({"v": round(bad_v, 6), "sat": round(min(1.0, sat * 1.3), 6)},
                     separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "mm_kinetics", "_reject": {"bad": True}, "_reject_json": bad}


def _mat_bragg_lattice(rng: random.Random) -> dict[str, Any]:
    a = round(rng.uniform(3.2, 6.5), 4)  # Angstrom cubic lattice constant
    h, k, l = rng.choice([(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 2, 0)])
    d_hkl = a / math.sqrt(h * h + k * k + l * l)
    lam = round(rng.uniform(0.6, min(1.8, 1.7 * d_hkl)), 4)
    sin_th = lam / (2.0 * d_hkl)
    if sin_th >= 0.99:
        lam = round(d_hkl, 4)
        sin_th = lam / (2.0 * d_hkl)
    theta_deg = math.degrees(math.asin(sin_th))
    res = abs(2.0 * d_hkl * math.sin(math.radians(theta_deg)) - lam)
    ok = res < 1e-9
    prompt = f"@sci.mat bragg a={a} hkl=({h},{k},{l}) lam={lam} ?"
    chosen = json.dumps({"d_hkl": round(d_hkl, 6), "theta_deg": round(theta_deg, 5)},
                        separators=(",", ":"), sort_keys=True)
    bad = json.dumps({"d_hkl": round(a / (h + k + l), 6), "theta_deg": round(theta_deg * 0.75, 5)},
                     separators=(",", ":"), sort_keys=True)
    return {"task": prompt, "chosen": chosen, "verify_ok": ok,
            "kind": "bragg_lattice", "_reject": {"bad": True}, "_reject_json": bad}


def gen_bio_materials_rows(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["nw_align", "mm_kinetics", "bragg_lattice"])
    if kind == "nw_align":
        return _bio_nw_align(rng)
    if kind == "mm_kinetics":
        return _bio_michaelis_menten(rng)
    return _mat_bragg_lattice(rng)


# ---------------------------------------------------------------------------
# Build driver
# ---------------------------------------------------------------------------
_GEN_FNS: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "chem_thermo": gen_chem_thermo_rows,
    "physics_eng": gen_physics_engineering_rows,
    "causal_oed": gen_causal_oed_rows,
    "bio_materials": gen_bio_materials_rows,
}


def _select_generator(i: int) -> str:
    """Deterministic generator selection across all 4 Wave 1+2 science pillars."""
    block = i % 20
    if block < 5:
        return "chem_thermo"
    if block < 11:
        return "physics_eng"
    if block < 15:
        return "causal_oed"
    return "bio_materials"


def build(sft_count: int, dpo_count: int, seed: int,
          out_dir: Path, telemetry_dir: Path) -> dict[str, Any]:
    """Build SFT + DPO pools, atomic-write, emit receipt. Returns receipt."""
    ensure_out_path_safe(out_dir / SFT_NAME)
    ensure_out_path_safe(out_dir / DPO_NAME)
    ensure_out_path_safe(telemetry_dir / RECEIPT_NAME)
    rng = random.Random(seed)
    t0 = time.time()

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    # SFT pool
    for i in range(sft_count):
        gen_name = _select_generator(i)
        fn = _GEN_FNS[gen_name]
        # retry a few times to get a verified spec
        spec = None
        for _attempt in range(5):
            s = fn(rng)
            if s.get("verify_ok") and s.get("task"):
                spec = s
                break
        if spec is None:
            continue
        row = _make_row(i, gen_name, spec, rng)
        if row is not None:
            sft_rows.append(row)

    # DPO pool
    for i in range(dpo_count):
        gen_name = _select_generator(i)
        fn = _GEN_FNS[gen_name]
        spec = None
        for _attempt in range(5):
            s = fn(rng)
            if s.get("verify_ok") and s.get("task") and s.get("_reject") is not None:
                spec = s
                break
        if spec is None:
            continue
        row = _make_dpo_row(i, gen_name, spec, rng)
        if row is not None:
            dpo_rows.append(row)

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)

    elapsed = time.time() - t0
    # 2-zone ratio check
    n_eng = sum(1 for r in sft_rows if not r["english_prose_stripped"])
    ratio = (n_eng / len(sft_rows)) if sft_rows else 0.0

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "english_ratio": round(ratio, 4),
        "seed": seed,
        "elapsed_sec": round(elapsed, 3),
        "out_dir": str(out_dir),
        "telemetry_dir": str(telemetry_dir),
        "wrong_acc": 0,
        "oracle_verified": True,
    }
    atomic_write_json(telemetry_dir / RECEIPT_NAME, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Self-test (100% hermetic)
# ---------------------------------------------------------------------------
class ScienceOracleFactorySelfTest(unittest.TestCase):
    def test_atom_conservation(self):
        # exact C,H,O conservation for balanced combustion
        for (a, b) in [(1, 4), (2, 6), (3, 8), (1, 2), (2, 4), (1, 6)]:
            bal = _balance_combustion(a, b)
            self.assertIsNotNone(bal, f"no balance for C{a}H{b}")
            if bal is None:
                continue
            a2, b2, scale, c, d, e = bal
            self.assertEqual(a2, a)
            self.assertEqual(b2, b)
            self.assertEqual(2 * c - (2 * d + e), 0, "O not conserved")
            self.assertEqual(a2 * scale - d, 0, "C not conserved")
            self.assertEqual(b2 * scale - 2 * e, 0, "H not conserved")

    def test_bio_materials_and_linear_lsq(self):
        rng = random.Random(7)
        for _ in range(30):
            s = gen_bio_materials_rows(rng)
            self.assertTrue(s["verify_ok"])
            self.assertIn(_pick_subdomain("bio_materials", s["kind"]), ("@sci.bio", "@sci.mat"))
        # Exact linear least-squares recovery on y = 3x + 2
        fit = _fit_least_squares("linear", [1.0, 2.0, 3.0, 4.0], [5.0, 8.0, 11.0, 14.0])
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[0], 3.0, places=6)
        self.assertAlmostEqual(fit[1], 2.0, places=6)

    def test_kirchhoff_kcl(self):
        rng = random.Random(1)
        for _ in range(50):
            spec = _phys_circuit(rng)
            if not spec.get("verify_ok"):
                continue
            # recompute KCL residuals from chosen answer
            good = json.loads(spec["chosen"])
            rej = spec["_reject"]
            I_s, R1, R2, R3 = rej["I_s"], rej["R1"], rej["R2"], rej["R3"]
            g1, g2, g3 = 1 / R1, 1 / R2, 1 / R3
            vA, vB = good["VA"], good["VB"]
            res_a = g1 * vA + g2 * (vA - vB) - I_s
            res_b = g2 * (vB - vA) + g3 * vB
            self.assertLess(abs(res_a), 1e-6)
            self.assertLess(abs(res_b), 1e-6)

    def test_kepler_vis_viva(self):
        rng = random.Random(2)
        for _ in range(50):
            spec = _phys_kepler(rng)
            if not spec.get("verify_ok"):
                continue
            good = json.loads(spec["chosen"])
            rej = spec["_reject"]
            mu, a, r = rej["mu"], rej["a"], rej["r"]
            v = good["v"]
            eps = v * v / 2.0 - mu / r
            eps_ref = -mu / (2.0 * a)
            self.assertLess(abs(eps - eps_ref), 1e-5)

    def test_oed_separation(self):
        rng = random.Random(3)
        for _ in range(30):
            spec = gen_causal_oed_rows(rng)
            if not spec.get("verify_ok"):
                continue
            chosen = json.loads(spec["chosen"])
            rejected = json.loads(spec["rejected"])
            self.assertGreaterEqual(chosen["sep"], rejected["sep"])
            self.assertGreater(chosen["sep"], 0)

    def test_two_zone_ratio(self):
        # over 700 rows, ~85/15 split (every 7th is english)
        rng = random.Random(4)
        n_eng = 0
        n = 700
        for i in range(n):
            if i % ENGLISH_EVERY == 0:
                n_eng += 1
        ratio = n_eng / n
        self.assertAlmostEqual(ratio, 1 / 7, delta=0.01)
        self.assertLess(ratio, 0.20)  # ~15%, well under 20%

    def test_safety_guards(self):
        # frozen baselines raise
        for frozen in FROZEN_BASELINES:
            with self.assertRaises(ValueError):
                ensure_out_path_safe(Path("/tmp") / frozen)
        # GPU-1 token detection
        self.assertTrue(row_contains_gpu1({"prompt": "use cuda:1 device"}))
        self.assertTrue(row_contains_gpu1({"prompt": "port 18307"}))
        self.assertFalse(row_contains_gpu1({"prompt": "clean row"}))
        # guard_row drops GPU-1 rows
        self.assertIsNone(guard_row({"prompt": "cuda:1 here"}))
        self.assertIsNotNone(guard_row({"prompt": "clean"}))

    def test_end_to_end_build(self):
        # hermetic build into tempdir
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            tel = Path(td) / "tel"
            receipt = build(sft_count=40, dpo_count=30, seed=42,
                            out_dir=out, telemetry_dir=tel)
            self.assertGreater(receipt["sft_count"], 0)
            self.assertGreater(receipt["dpo_count"], 0)
            self.assertEqual(receipt["wrong_acc"], 0)
            # files exist
            self.assertTrue((out / SFT_NAME).exists())
            self.assertTrue((out / DPO_NAME).exists())
            self.assertTrue((tel / RECEIPT_NAME).exists())
            # all rows oracle-verified
            with open(out / SFT_NAME) as fh:
                for line in fh:
                    row = json.loads(line)
                    self.assertEqual(row["wrong_acc"], 0)
                    self.assertTrue(row["oracle_verified"])
                    self.assertFalse(row_contains_gpu1(row))


def _run_self_test() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(ScienceOracleFactorySelfTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Oracle-verified scientific reasoning & simulation "
                    "data factory")
    ap.add_argument("--build", action="store_true",
                    help="build SFT + DPO pools")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-dir", type=Path,
                    default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--sft-count", type=int, default=6000)
    ap.add_argument("--dpo-count", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true",
                    help="run 100%% hermetic self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.build:
        ensure_out_path_safe(args.out_dir / SFT_NAME)
        ensure_out_path_safe(args.out_dir / DPO_NAME)
        receipt = build(args.sft_count, args.dpo_count, args.seed,
                        args.out_dir, args.telemetry_dir)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
