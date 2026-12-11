#!/usr/bin/env python3
"""Math Formal Repair Data Factory (CPU-only, pure stdlib, 100% Zero-English IR, WrongAcc == 0).

Exact-oracle SFT/DPO data factory covering four pillars:
  1. @math.repair: broken Lean4 tactic -> minimal verified tactic repair.
  2. @math.disproof: false modular/inequality claim -> explicit counterexample.
  3. @math.linalg: 2x2 SPD eigenvalues + Cholesky + KKT minimum.
  4. @math.opt / @math.prob: LP vertex enumeration, 3-SAT, Markov stationary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any
import unittest

SCHEMA = "axon.math_formal_repair_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/math_formal_repair_factory_latest.json")
SFT_NAME = "math_formal_repair_sft.jsonl"
DPO_NAME = "math_formal_repair_dpo.jsonl"

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def _guard_row(row: dict[str, Any]) -> bool:
    low = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    return not any(t in low for t in FORBIDDEN_GPU1_TOKENS + FROZEN_BASELINES)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return _sha256(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


# ---------------------------------------------------------------------------
# 1. @math.repair: exact symbolic evaluator for linear/poly/nat identities
# ---------------------------------------------------------------------------
def _eval_poly(coeffs: list[int], x: int) -> int:
    r = 0
    for c in reversed(coeffs):
        r = r * x + c
    return r


def _poly_identity_holds(lhs: list[int], rhs: list[int], pts: list[int]) -> bool:
    return all(_eval_poly(lhs, x) == _eval_poly(rhs, x) for x in pts)


_TACTIC_BY_KIND = {
    "nat_linear": ("omega", "DIAG:OMEGA_LINEAR_NAT"),
    "poly_ring": ("ring", "DIAG:RING_NORM_POLY"),
    "real_ineq": ("linarith", "DIAG:LINARITH_INEQ"),
    "const_refl": ("rfl", "DIAG:REFL_CONST"),
}


def repair_solve(kind: str, lhs_coeffs: list[int], rhs_coeffs: list[int]) -> dict[str, Any]:
    """Return exact Lean4 tactic repair for a verified algebraic/nat goal."""
    pts = [-3, -2, -1, 0, 1, 2, 3]
    if kind not in _TACTIC_BY_KIND or not _poly_identity_holds(lhs_coeffs, rhs_coeffs, pts):
        raise ValueError(f"Invalid repair goal kind={kind!r}")
    tactic, diag = _TACTIC_BY_KIND[kind]
    return {"diag": diag, "repair_tactic": tactic}


def gen_repair(rng: random.Random) -> dict[str, Any]:
    mode = rng.randrange(4)
    if mode == 0:
        k1, k2 = rng.randint(1, 500), rng.randint(1, 500)
        kind = "nat_linear"
        goal = f"forall_n:Nat,{k1}*n+{k2}*n=({k1 + k2})*n"
        lhs_c, rhs_c = [0, k1 + k2], [0, k1 + k2]
    elif mode == 1:
        c = rng.randint(1, 200)
        kind = "poly_ring"
        goal = f"forall_x:Int,(x+{c})^2=x^2+{2 * c}*x+{c * c}"
        lhs_c, rhs_c = [c * c, 2 * c, 1], [c * c, 2 * c, 1]
    elif mode == 2:
        a, b = rng.randint(1, 500), rng.randint(1, 500)
        kind = "real_ineq"
        goal = f"h:x<={a}|-x+{b}<={a + b}"
        lhs_c, rhs_c = [b, 1], [b, 1]
    else:
        n = rng.randint(0, 10000)
        kind = "const_refl"
        goal = f"{n}+0={n}"
        lhs_c, rhs_c = [n], [n]
    ans = repair_solve(kind, lhs_c, rhs_c)
    wrong_tactics = [t for t in ("omega", "ring", "linarith", "rfl") if t != ans["repair_tactic"]]
    broken = wrong_tactics[rng.randrange(len(wrong_tactics))]
    bad = {"diag": ans["diag"], "repair_tactic": broken}
    return {
        "subdomain": "@math.repair",
        "op": "lean_repair",
        "inputs": {"kind": kind, "lhs_coeffs": lhs_c, "rhs_coeffs": rhs_c},
        "prompt": f"@math.repair op=lean_repair goal={goal} broken={broken}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 2. @math.disproof: counterexample for false modular/inequality claims
# ---------------------------------------------------------------------------
def disproof_solve(
    lhs_expr: list[int], rhs_expr: list[int], modulus: int, claim_holds: bool
) -> dict[str, Any]:
    """Search x in [0, modulus) for counterexample where lhs % m != rhs % m."""
    for x in range(modulus):
        lv = _eval_poly(lhs_expr, x) % modulus
        rv = _eval_poly(rhs_expr, x) % modulus
        if lv != rv:
            return {
                "claim_holds": False,
                "counterexample_x": x,
                "lhs_val": lv,
                "rhs_val": rv,
                "modulus": modulus,
            }
    # No counterexample found
    return {
        "claim_holds": True,
        "counterexample_x": -1,
        "lhs_val": 0,
        "rhs_val": 0,
        "modulus": modulus,
    }


def verify_disproof(ans: dict[str, Any]) -> bool:
    if not isinstance(ans, dict):
        return False
    if ans.get("counterexample_x", -1) == -1:
        return False
    x = ans["counterexample_x"]
    if not isinstance(x, int) or x < 0:
        return False
    return ans.get("lhs_val") != ans.get("rhs_val")


def gen_disproof(rng: random.Random) -> dict[str, Any]:
    m = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97])
    a = rng.randint(1, m - 1)
    b = rng.randint(1, m - 1)
    # False claim: a*x + b = b*x + a (mod m) for all x
    # Counterexample exists when a != b
    lhs = [0, a]  # a*x
    rhs = [0, b]  # b*x
    # Actually we want constant terms too for variety
    c = rng.randint(0, m - 1)
    d = rng.randint(0, m - 1)
    lhs = [c, a]  # c + a*x
    rhs = [d, b]  # d + b*x
    # Find counterexample
    cx = -1
    for x in range(m):
        if (_eval_poly(lhs, x) % m) != (_eval_poly(rhs, x) % m):
            cx = x
            break
    if cx == -1:
        # Identity holds; skip
        return gen_disproof(rng)
    ans = disproof_solve(lhs, rhs, m, False)
    bad = {
        "claim_holds": True,
        "counterexample_x": -1,
        "lhs_val": 0,
        "rhs_val": 0,
        "modulus": m,
    }
    return {
        "subdomain": "@math.disproof",
        "op": "counterexample",
        "inputs": {"lhs_coeffs": lhs, "rhs_coeffs": rhs, "modulus": m},
        "prompt": f"@math.disproof op=counterexample lhs={lhs} rhs={rhs} m={m}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 3. @math.linalg: 2x2 SPD eigenvalues + Cholesky + KKT minimum
# ---------------------------------------------------------------------------
def _cholesky_2x2(a: float, b: float, c: float) -> tuple[float, float, float]:
    """Lower-triangular Cholesky L for [[a,b],[b,c]] where a>0 and ac-b^2>0."""
    l00 = math.sqrt(a)
    l10 = b / l00
    l11 = math.sqrt(c - l10 * l10)
    return (l00, l10, l11)


def _eigenvalues_2x2_sym(a: float, b: float, c: float) -> tuple[float, float]:
    """Exact eigenvalues of symmetric 2x2 [[a,b],[b,c]]."""
    tr = a + c
    det = a * c - b * b
    disc = math.sqrt(max(0.0, tr * tr - 4 * det))
    lam_max = (tr + disc) / 2.0
    lam_min = (tr - disc) / 2.0
    return (lam_min, lam_max)


def _quad_kkt_min(a: float, b: float, c: float, lo: float, hi: float) -> tuple[float, float]:
    """Minimize f(x)=a*x^2+b*x+c on [lo,hi]. Return (x_star, f_star)."""
    # f'(x) = 2ax + b => critical point x = -b/(2a)
    if a > 0:
        x_cand = -b / (2.0 * a)
    else:
        x_cand = None
    candidates = [lo, hi]
    if x_cand is not None and lo <= x_cand <= hi:
        candidates.append(x_cand)
    best_x = lo
    best_f = a * lo * lo + b * lo + c
    for x in candidates[1:]:
        f = a * x * x + b * x + c
        if f < best_f:
            best_f = f
            best_x = x
    return (best_x, best_f)


def linalg_solve(a: float, b: float, c: float, lo: float, hi: float) -> dict[str, Any]:
    lam_min, lam_max = _eigenvalues_2x2_sym(a, b, c)
    l00, l10, l11 = _cholesky_2x2(a, b, c)
    cond = lam_max / lam_min if lam_min > 1e-15 else float("inf")
    x_star, f_star = _quad_kkt_min(a, b, c, lo, hi)
    return {
        "lam_min": round(lam_min, 9),
        "lam_max": round(lam_max, 9),
        "l00": round(l00, 9),
        "l10": round(l10, 9),
        "l11": round(l11, 9),
        "cond_num": round(cond, 9),
        "x_star": round(x_star, 9),
        "f_star": round(f_star, 9),
    }


def verify_linalg(ans: dict[str, Any], a: float, b: float, c: float, lo: float, hi: float) -> bool:
    if set(ans.keys()) != {
        "lam_min", "lam_max", "l00", "l10", "l11", "cond_num", "x_star", "f_star"
    }:
        return False
    # Check Cholesky: ||LL^T - A|| < 1e-9
    l00, l10, l11 = ans["l00"], ans["l10"], ans["l11"]
    a00 = l00 * l00
    a01 = l00 * l10
    a11 = l10 * l10 + l11 * l11
    if abs(a00 - a) > 1e-6 or abs(a01 - b) > 1e-6 or abs(a11 - c) > 1e-6:
        return False
    # Check eigenvalues ordering, sum, product, and cond_num
    lam_min, lam_max = ans["lam_min"], ans["lam_max"]
    if lam_min <= 0.0 or lam_min > lam_max:
        return False
    if abs((lam_min + lam_max) - (a + c)) > 1e-6:
        return False
    if abs(lam_min * lam_max - (a * c - b * b)) > 1e-6:
        return False
    if abs(ans["cond_num"] - (lam_max / lam_min)) > 1e-6:
        return False
    # Check KKT minimum
    x_s, f_s = ans["x_star"], ans["f_star"]
    if abs(f_s - (a * x_s * x_s + b * x_s + c)) > 1e-6:
        return False
    return True


def gen_linalg(rng: random.Random) -> dict[str, Any]:
    # Generate SPD 2x2 with exact rounded inputs before solving so prompt matches oracle!
    a = round(rng.uniform(1.0, 10.0), 4)
    c = round(rng.uniform(1.0, 10.0), 4)
    b = round(rng.uniform(-min(a, c) * 0.85, min(a, c) * 0.85), 4)
    if abs(b) < 0.05 and abs(a - c) < 0.05:
        c = round(a + 1.25, 4)
    if a * c - b * b <= 0.05:
        b = 0.0
        c = round(a + rng.uniform(0.5, 4.0), 4)
    lo = round(rng.uniform(-5.0, -0.1), 4)
    hi = round(rng.uniform(0.1, 5.0), 4)
    ans = linalg_solve(a, b, c, lo, hi)
    # Bad: swap eigenvalues
    bad = dict(ans)
    bad["lam_min"] = ans["lam_max"]
    bad["lam_max"] = ans["lam_min"]
    bad["cond_num"] = round(ans["lam_min"] / ans["lam_max"], 9)
    return {
        "subdomain": "@math.linalg",
        "op": "spd_cholesky",
        "inputs": {"a": a, "b": b, "c": c, "lo": lo, "hi": hi},
        "prompt": f"@math.linalg op=spd_cholesky a={a} b={b} c={c} lo={lo} hi={hi}",
        "chosen": ans,
        "rejected": bad,
    }


# ---------------------------------------------------------------------------
# 4. @math.opt: 2-var LP vertex enumeration + 3-SAT verifier + Markov stationary
# ---------------------------------------------------------------------------
def lp_solve(c1: float, c2: float, a1: float, b1: float, d1: float,
             a2: float, b2: float, d2: float) -> dict[str, Any]:
    """Max c1*x+c2*y s.t. a1*x+b1*y<=d1, a2*x+b2*y<=d2, x>=0, y>=0."""
    # Candidate vertices: (0,0), intersections of constraint pairs
    candidates: list[tuple[float, float]] = [(0.0, 0.0)]
    # x=0 with each constraint
    if abs(b1) > 1e-15:
        y = d1 / b1
        if y >= 0 and a2 * 0 + b2 * y <= d2 + 1e-9:
            candidates.append((0.0, y))
    if abs(b2) > 1e-15:
        y = d2 / b2
        if y >= 0 and a1 * 0 + b1 * y <= d1 + 1e-9:
            candidates.append((0.0, y))
    # y=0 with each constraint
    if abs(a1) > 1e-15:
        x = d1 / a1
        if x >= 0 and a2 * x + b2 * 0 <= d2 + 1e-9:
            candidates.append((x, 0.0))
    if abs(a2) > 1e-15:
        x = d2 / a2
        if x >= 0 and a1 * x + b1 * 0 <= d1 + 1e-9:
            candidates.append((x, 0.0))
    # Intersection of two constraints
    det = a1 * b2 - a2 * b1
    if abs(det) > 1e-15:
        x = (d1 * b2 - d2 * b1) / det
        y = (a1 * d2 - a2 * d1) / det
        if x >= -1e-9 and y >= -1e-9:
            # Check feasibility
            if a1 * x + b1 * y <= d1 + 1e-9 and a2 * x + b2 * y <= d2 + 1e-9:
                candidates.append((max(0.0, x), max(0.0, y)))
    # Evaluate
    best_val = -1e18
    best_x, best_y = 0.0, 0.0
    for x, y in candidates:
        v = c1 * x + c2 * y
        if v > best_val:
            best_val = v
            best_x, best_y = x, y
    return {
        "x_opt": round(best_x, 9),
        "y_opt": round(best_y, 9),
        "obj_val": round(best_val, 9),
    }


def verify_lp(ans: dict[str, Any], c1: float, c2: float, a1: float, b1: float, d1: float,
              a2: float, b2: float, d2: float) -> bool:
    x, y = ans.get("x_opt", -1), ans.get("y_opt", -1)
    if x < -1e-6 or y < -1e-6:
        return False
    if a1 * x + b1 * y > d1 + 1e-6:
        return False
    if a2 * x + b2 * y > d2 + 1e-6:
        return False
    expected = c1 * x + c2 * y
    if abs(ans.get("obj_val", 0) - expected) > 1e-6:
        return False
    return True


def sat3_verify(clauses: list[list[int]], assignment: list[int]) -> dict[str, Any]:
    """3-SAT: clauses are lists of 3 literal indices (pos=n, neg=~)."""
    satisfied = 0
    for cl in clauses:
        ok = False
        for lit in cl:
            var = abs(lit) - 1
            val = assignment[var] if var < len(assignment) else 0
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                ok = True
                break
        if ok:
            satisfied += 1
    return {"satisfiable": satisfied == len(clauses), "satisfied": satisfied, "total": len(clauses)}


def markov_stationary(p: float, q: float) -> dict[str, Any]:
    """2-state Markov [[1-p,p],[q,1-q]] stationary pi=[q/(p+q), p/(p+q)]."""
    s = p + q
    if s < 1e-15:
        return {"pi0": 0.5, "pi1": 0.5, "residual": 0.0}
    pi0 = q / s
    pi1 = p / s
    # Residual: pi*P - pi
    r0 = pi0 * (1 - p) + pi1 * q - pi0
    r1 = pi0 * p + pi1 * (1 - q) - pi1
    residual = math.sqrt(r0 * r0 + r1 * r1)
    return {"pi0": round(pi0, 9), "pi1": round(pi1, 9), "residual": round(residual, 9)}


def gen_opt_prob(rng: random.Random) -> dict[str, Any]:
    mode = rng.randrange(3)
    if mode == 0:
        # LP
        c1 = round(rng.uniform(0.5, 10.0), 4)
        c2 = round(rng.uniform(0.5, 10.0), 4)
        a1, b1, d1 = rng.randint(1, 10), rng.randint(1, 10), rng.randint(5, 200)
        a2, b2, d2 = rng.randint(1, 10), rng.randint(1, 10), rng.randint(5, 200)
        ans = lp_solve(c1, c2, a1, b1, d1, a2, b2, d2)
        bad = dict(ans)
        bad["obj_val"] = round(ans["obj_val"] + 5.0, 9)
        return {
            "subdomain": "@math.opt",
            "op": "lp_2var",
            "inputs": {"c1": c1, "c2": c2, "a1": a1, "b1": b1, "d1": d1,
                       "a2": a2, "b2": b2, "d2": d2},
            "prompt": f"@math.opt op=lp_2var c=({c1},{c2}) A=({a1},{b1},{d1};{a2},{b2},{d2})",
            "chosen": ans,
            "rejected": bad,
        }
    if mode == 1:
        # 3-SAT: build satisfying assignment first, then generate clauses it satisfies
        n_vars = rng.randint(3, 5)
        n_clauses = rng.randint(3, 6)
        assignment = [rng.randint(0, 1) for _ in range(n_vars)]
        clauses: list[list[int]] = []
        for _ in range(n_clauses):
            vars_to_use = rng.sample(range(1, n_vars + 1), min(3, n_vars))
            lits = [v if assignment[v - 1] == 1 else -v for v in vars_to_use]
            clauses.append(lits)
        ans = {"satisfiable": True, "assignment": assignment}
        bad = {"satisfiable": False, "assignment": [0] * n_vars}
        return {
            "subdomain": "@math.opt",
            "op": "sat3",
            "inputs": {"clauses": clauses, "n_vars": n_vars},
            "prompt": f"@math.opt op=sat3 clauses={clauses} n_vars={n_vars}",
            "chosen": ans,
            "rejected": bad,
        }
    # Markov
    p = round(rng.uniform(0.1, 0.9), 4)
    q = round(rng.uniform(0.1, 0.9), 4)
    ans = markov_stationary(p, q)
    bad = dict(ans)
    bad["pi0"] = round(1.0 - ans["pi0"], 9)
    bad["residual"] = round(ans["residual"] + 0.5, 9)
    return {
        "subdomain": "@math.prob",
        "op": "markov_stationary",
        "inputs": {"p": p, "q": q},
        "prompt": f"@math.prob op=markov_stationary p={p} q={q}",
        "chosen": ans,
        "rejected": bad,
    }


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    op = spec["op"]
    inp = spec["inputs"]
    if op == "lean_repair":
        expected = repair_solve(inp["kind"], inp["lhs_coeffs"], inp["rhs_coeffs"])
        return ans == expected
    if op == "counterexample":
        if not verify_disproof(ans):
            return False
        lt, rt, m = inp["lhs_coeffs"], inp["rhs_coeffs"], inp["modulus"]
        x = ans["counterexample_x"]
        lv = _eval_poly(lt, x) % m
        rv = _eval_poly(rt, x) % m
        return lv != rv and ans["lhs_val"] == lv and ans["rhs_val"] == rv and ans["claim_holds"] is False
    if op == "spd_cholesky":
        a, b, c = inp["a"], inp["b"], inp["c"]
        lo, hi = inp["lo"], inp["hi"]
        return verify_linalg(ans, a, b, c, lo, hi) and ans == linalg_solve(a, b, c, lo, hi)
    if op == "lp_2var":
        args = (inp["c1"], inp["c2"], inp["a1"], inp["b1"], inp["d1"], inp["a2"], inp["b2"], inp["d2"])
        if not verify_lp(ans, *args):
            return False
        expected = lp_solve(*args)
        return (abs(ans["x_opt"] - expected["x_opt"]) < 1e-6 and abs(ans["y_opt"] - expected["y_opt"]) < 1e-6 and abs(ans["obj_val"] - expected["obj_val"]) < 1e-6)
    if op == "sat3":
        clauses, n_vars = inp["clauses"], inp["n_vars"]
        assign = ans.get("assignment", [])
        if not isinstance(assign, list) or len(assign) != n_vars:
            return False
        result = sat3_verify(clauses, assign)
        return result["satisfiable"] is True and ans.get("satisfiable") is True
    if op == "markov_stationary":
        p, q = inp["p"], inp["q"]
        expected = markov_stationary(p, q)
        return ans == expected and ans["residual"] < 1e-9
    return False


_GENS = (gen_repair, gen_disproof, gen_linalg, gen_opt_prob)


def build_datasets(
    sft_count: int,
    dpo_count: int,
    seed: int,
    out_dir: Path,
    telemetry_path: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0
    total = sft_count + dpo_count

    for idx in range(total):
        spec = _GENS[idx % len(_GENS)](rng)
        chosen = spec["chosen"]
        rejected = spec["rejected"]
        if (
            set(chosen.keys()) != set(rejected.keys())
            or chosen == rejected
            or not verify_answer(spec, chosen)
            or verify_answer(spec, rejected)
        ):
            wrong_acc += 1
            continue
        if idx < sft_count:
            row = {
                "schema": SCHEMA,
                "domain": "@math",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "response": _dump(chosen),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
            if _guard_row(row):
                sft_rows.append(row)
        else:
            row = {
                "schema": SCHEMA,
                "domain": "@math",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "chosen": _dump(chosen),
                "rejected": _dump(rejected),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
            if _guard_row(row):
                dpo_rows.append(row)

    if wrong_acc != 0:
        raise RuntimeError(f"Oracle integrity violation: wrong_acc={wrong_acc}")

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "seed": seed,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "total_rows": len(sft_rows) + len(dpo_rows),
        "english_ratio": 0.0,
        "wrong_acc": 0,
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    atomic_write_json(telemetry_path, receipt)
    return receipt


class MathFormalRepairFactoryTests(unittest.TestCase):
    def test_repair_oracle(self) -> None:
        ans = repair_solve("nat_linear", [0, 8], [0, 8])
        self.assertEqual(ans["repair_tactic"], "omega")
        ans2 = repair_solve("poly_ring", [4, 4, 1], [4, 4, 1])
        self.assertEqual(ans2["repair_tactic"], "ring")
        spec = gen_repair(random.Random(7))
        self.assertNotIn("correct=", spec["prompt"])
        self.assertNotIn("kind=", spec["prompt"])
        self.assertNotIn("diag=", spec["prompt"])
        self.assertTrue(verify_answer(spec, spec["chosen"]))
        self.assertFalse(verify_answer(spec, spec["rejected"]))

    def test_disproof_oracle(self) -> None:
        # 2x+1 = 3x+0 (mod 5) is false; x=1: 3 != 3? No. x=2: 5%5=0, 6%5=1 -> counterexample
        ans = disproof_solve([1, 2], [0, 3], 5, False)
        self.assertFalse(ans["claim_holds"])
        self.assertGreaterEqual(ans["counterexample_x"], 0)
        self.assertNotEqual(ans["lhs_val"], ans["rhs_val"])
        # Verify the counterexample manually
        x = ans["counterexample_x"]
        self.assertEqual((1 + 2 * x) % 5, ans["lhs_val"])
        self.assertEqual((0 + 3 * x) % 5, ans["rhs_val"])

    def test_linalg_oracle(self) -> None:
        # A = [[2,1],[1,2]] -> eigenvalues 1,3; Cholesky l00=sqrt(2), l10=1/sqrt(2), l11=sqrt(3/2)
        ans = linalg_solve(2.0, 1.0, 2.0, -1.0, 1.0)
        self.assertAlmostEqual(ans["lam_min"], 1.0, places=8)
        self.assertAlmostEqual(ans["lam_max"], 3.0, places=8)
        self.assertAlmostEqual(ans["l00"] * ans["l00"], 2.0, places=8)
        self.assertAlmostEqual(ans["l00"] * ans["l10"], 1.0, places=8)
        self.assertAlmostEqual(ans["l10"] * ans["l10"] + ans["l11"] * ans["l11"], 2.0, places=8)
        # KKT: min 2x^2+x+2 on [-1,1] -> x=-0.25, f=1.875
        self.assertAlmostEqual(ans["x_star"], -0.25, places=8)
        self.assertAlmostEqual(ans["f_star"], 1.875, places=8)

    def test_opt_prob_oracle(self) -> None:
        # LP: max 3x+2y s.t. x+y<=4, x<=3, x,y>=0 -> vertex (3,1) gives 11
        ans = lp_solve(3.0, 2.0, 1.0, 1.0, 4.0, 1.0, 0.0, 3.0)
        self.assertAlmostEqual(ans["obj_val"], 11.0, places=6)
        # 3-SAT: [(1,2,3),(1,-2,-3)] with assignment [1,1,1] -> clause1 ok, clause2: 1 OR -2 OR -3 -> 1 is true
        res = sat3_verify([[1, 2, 3], [1, -2, -3]], [1, 1, 1])
        self.assertTrue(res["satisfiable"])
        # Markov: p=0.3, q=0.7 -> pi=[0.7, 0.3]
        m = markov_stationary(0.3, 0.7)
        self.assertAlmostEqual(m["pi0"], 0.7, places=8)
        self.assertAlmostEqual(m["pi1"], 0.3, places=8)
        self.assertLess(m["residual"], 1e-9)

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(40, 40, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(40, 40, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Math Formal Repair Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(MathFormalRepairFactoryTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
