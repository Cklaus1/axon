#!/usr/bin/env python3
"""Frontier RSI Loop #23: Zero-English Symbolic Law & Equation Discovery.

Pure [M, L, T, I, K] dimensional-unit AST algebra + log-space symbolic regression
(zero English prose inside the discovery loop).

Races two equation-discovery methods across 6 classical physical laws trained on
in-distribution scale [1.0, 3.0] and tested on OOD extrapolation scale [5.0, 12.0]:
  * Baseline A: ``naive_blackbox_linear_fit`` — unconstrained affine regression in
    raw coordinates (violates dimensional units, fails catastrophically OOD).
  * Champion B: ``cere_dimensional_symbolic_discovery`` — exact Bucket-1 [M, L, T, I, K]
    dimensional-consistency AST filter + log-space rational-exponent symbolic solver.

Safety invariants: pure stdlib CPU-only, strictly refuses cuda:1+, never touches
Blind Holdout-B or frozen baselines, --self-test is 100% hermetic, WrongAcc == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.science_symbolic_discovery_rsi/1"
LOOP_ID = "frontier_rsi_loop_23_symbolic_law_discovery"

DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/SCIENCE_SYMBOLIC_DISCOVERY_RECEIPT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/SCIENCE_SYMBOLIC_DISCOVERY_LEADERBOARD.md")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda1", "gpu1", "gpu-1", "gpu_1", "cere-t4", ":18307", ":18308",
)
FORBIDDEN_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b")
FORBIDDEN_BASELINE_NAMES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})

# Half-integer rational exponent lattice for symbolic law AST search
EXPONENT_LATTICE = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)

UnitVec = tuple[float, float, float, float, float]  # [M, L, T, I, K]


class SafetyError(RuntimeError):
    """Raised on GPU-1 isolation, Holdout-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d in ("cuda", "cuda:0"):
        return "cuda:0"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS) or d.startswith("cuda"):
        raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu or cuda:0 allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    if p.name.lower() in FORBIDDEN_BASELINE_NAMES:
        raise SafetyError(f"Refusing to touch frozen baseline: {p}")
    low = str(p).lower()
    for tok in FORBIDDEN_HOLDOUT_TOKENS:
        if tok in low:
            raise SafetyError(f"Holdout-B sealing violation: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 1. Exact Bucket-1 Dimensional-Analysis Unit Verifier ([M, L, T, I, K])
# ---------------------------------------------------------------------------
def check_dimensional_consistency(
    var_units: dict[str, UnitVec],
    exponents: dict[str, float],
    target_unit: UnitVec,
    tol: float = 1e-9,
) -> bool:
    """Exact Bucket-1 check: sum_v exponents[v] * var_units[v] == target_unit."""
    acc = [0.0, 0.0, 0.0, 0.0, 0.0]
    for name, exp in exponents.items():
        if name not in var_units:
            return False
        u = var_units[name]
        for idx in range(5):
            acc[idx] += float(exp) * float(u[idx])
    return all(abs(acc[idx] - float(target_unit[idx])) <= tol for idx in range(5))


# ---------------------------------------------------------------------------
# 2. Pure-Python Linear Algebra (Gaussian Elimination with Partial Pivoting)
# ---------------------------------------------------------------------------
def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            M[piv][col] = 1e-12
        M[col], M[piv] = M[piv], M[col]
        denom = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= denom
        for r in range(n):
            if r != col:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def _fit_affine_ols(rows: list[dict[str, float]], ys: list[float],
                    var_names: list[str], ridge: float = 1e-6) -> list[float]:
    """Baseline A: unconstrained affine OLS y ~ w0 + sum w_i * x_i."""
    d = len(var_names)
    p = d + 1
    AtA = [[0.0] * p for _ in range(p)]
    Aty = [0.0] * p
    for row, y in zip(rows, ys):
        feat = [1.0] + [float(row[v]) for v in var_names]
        for i in range(p):
            Aty[i] += feat[i] * y
            for j in range(p):
                AtA[i][j] += feat[i] * feat[j]
    for i in range(p):
        AtA[i][i] += ridge
    return _solve_linear(AtA, Aty)


def _eval_affine(weights: list[float], row: dict[str, float], var_names: list[str]) -> float:
    return weights[0] + sum(weights[i + 1] * float(row[v]) for i, v in enumerate(var_names))


# ---------------------------------------------------------------------------
# 3. Zero-English Dimensional-Constrained Symbolic Power-Law Discovery
# ---------------------------------------------------------------------------
def _eval_power_law(const: float, exponents: dict[str, float], row: dict[str, float]) -> float:
    log_y = math.log(max(const, 1e-30))
    for v, e in exponents.items():
        if e != 0.0:
            log_y += e * math.log(float(row[v]))
    return math.exp(log_y)


def discover_power_law(
    samples: list[tuple[dict[str, float], float]],
    var_names: list[str],
    var_units: dict[str, UnitVec],
    target_unit: UnitVec,
) -> dict[str, Any]:
    """Enumerates dimensionally valid half-integer exponent ASTs (Bucket-1 unit filter),
    fits exact log-space leading constant C, and selects the lowest-residual parsimonious law."""
    # First fit unconstrained continuous log-OLS to prune/guide candidate ordering
    log_rows = [{v: math.log(float(r[v])) for v in var_names} for r, _ in samples]
    log_ys = [math.log(max(float(y), 1e-30)) for _, y in samples]
    ols_w = _fit_affine_ols(log_rows, log_ys, var_names, ridge=1e-9)
    est_exps = {v: ols_w[i + 1] for i, v in enumerate(var_names)}

    # Keep only lattice values within +-1.0 of log-OLS estimate per variable (fast + exact)
    per_var_cands: list[list[float]] = []
    for v in var_names:
        near = [e for e in EXPONENT_LATTICE if abs(e - est_exps[v]) <= 1.0]
        per_var_cands.append(near if near else list(EXPONENT_LATTICE))

    best: dict[str, Any] | None = None
    candidates_checked = 0
    valid_unit_candidates = 0

    for combo in itertools.product(*per_var_cands):
        candidates_checked += 1
        exps = {v: float(e) for v, e in zip(var_names, combo)}
        if not check_dimensional_consistency(var_units, exps, target_unit):
            continue
        valid_unit_candidates += 1
        # Exact optimal leading dimensionless constant C = exp(mean(log y - sum e_i log x_i))
        diffs = [
            ly - sum(exps[v] * lr[v] for v in var_names)
            for lr, ly in zip(log_rows, log_ys)
        ]
        log_c = sum(diffs) / float(len(diffs))
        const = math.exp(log_c)
        log_mse = sum((d - log_c) ** 2 for d in diffs) / float(len(diffs))
        # Parsimony tie-breaker: prefer fewer non-zero exponents at equal fit
        l0 = sum(1 for e in combo if e != 0.0)
        score = log_mse + 1e-9 * l0
        if best is None or score < best["score"]:
            best = {
                "exponents": exps,
                "const": const,
                "train_log_mse": log_mse,
                "score": score,
                "dimensionally_valid": True,
            }

    if best is None:
        raise RuntimeError("No dimensionally consistent power-law candidate found")
    best["candidates_checked"] = candidates_checked
    best["valid_unit_candidates"] = valid_unit_candidates
    return best


# ---------------------------------------------------------------------------
# 4. Six Exact SI Classical Physical Laws ([M, L, T, I, K])
# ---------------------------------------------------------------------------
CLASSICAL_LAWS: list[dict[str, Any]] = [
    {
        "name": "newton_gravity",
        "formula": "F = G * m1 * m2 * r^-2",
        "var_units": {
            "G": (-1.0, 3.0, -2.0, 0.0, 0.0),
            "m1": (1.0, 0.0, 0.0, 0.0, 0.0),
            "m2": (1.0, 0.0, 0.0, 0.0, 0.0),
            "r": (0.0, 1.0, 0.0, 0.0, 0.0),
        },
        "target_unit": (1.0, 1.0, -2.0, 0.0, 0.0),
        "true_exponents": {"G": 1.0, "m1": 1.0, "m2": 1.0, "r": -2.0},
        "true_const": 1.0,
    },
    {
        "name": "kinetic_energy",
        "formula": "E = 0.5 * m * v^2",
        "var_units": {
            "m": (1.0, 0.0, 0.0, 0.0, 0.0),
            "v": (0.0, 1.0, -1.0, 0.0, 0.0),
        },
        "target_unit": (1.0, 2.0, -2.0, 0.0, 0.0),
        "true_exponents": {"m": 1.0, "v": 2.0},
        "true_const": 0.5,
    },
    {
        "name": "pendulum_period",
        "formula": "T = 2*pi * L^0.5 * g^-0.5",
        "var_units": {
            "L": (0.0, 1.0, 0.0, 0.0, 0.0),
            "g": (0.0, 1.0, -2.0, 0.0, 0.0),
        },
        "target_unit": (0.0, 0.0, 1.0, 0.0, 0.0),
        "true_exponents": {"L": 0.5, "g": -0.5},
        "true_const": 2.0 * math.pi,
    },
    {
        "name": "ideal_gas_pressure",
        "formula": "P = n * R * T * V^-1",
        "var_units": {
            "n": (0.0, 0.0, 0.0, 0.0, 0.0),
            "R": (1.0, 2.0, -2.0, 0.0, -1.0),
            "T": (0.0, 0.0, 0.0, 0.0, 1.0),
            "V": (0.0, 3.0, 0.0, 0.0, 0.0),
        },
        "target_unit": (1.0, -1.0, -2.0, 0.0, 0.0),
        "true_exponents": {"n": 1.0, "R": 1.0, "T": 1.0, "V": -1.0},
        "true_const": 1.0,
    },
    {
        "name": "joule_electric_power",
        "formula": "P = I^2 * R",
        "var_units": {
            "I": (0.0, 0.0, 0.0, 1.0, 0.0),
            "R": (1.0, 2.0, -3.0, -2.0, 0.0),
        },
        "target_unit": (1.0, 2.0, -3.0, 0.0, 0.0),
        "true_exponents": {"I": 2.0, "R": 1.0},
        "true_const": 1.0,
    },
    {
        "name": "aerodynamic_drag",
        "formula": "F = 0.5 * rho * A * v^2",
        "var_units": {
            "rho": (1.0, -3.0, 0.0, 0.0, 0.0),
            "A": (0.0, 2.0, 0.0, 0.0, 0.0),
            "v": (0.0, 1.0, -1.0, 0.0, 0.0),
        },
        "target_unit": (1.0, 1.0, -2.0, 0.0, 0.0),
        "true_exponents": {"rho": 1.0, "A": 1.0, "v": 2.0},
        "true_const": 0.5,
    },
]


def _sample_law(law: dict[str, Any], lo: float, hi: float, n: int,
                rng: random.Random, noise: float) -> list[tuple[dict[str, float], float]]:
    var_names = list(law["var_units"].keys())
    out: list[tuple[dict[str, float], float]] = []
    for _ in range(n):
        row = {v: rng.uniform(lo, hi) for v in var_names}
        y = _eval_power_law(law["true_const"], law["true_exponents"], row)
        if noise > 0.0:
            y *= math.exp(rng.gauss(0.0, noise))
        out.append((row, y))
    return out


def _mean_rel_err(preds: list[float], truths: list[float]) -> float:
    return sum(abs(p - t) / max(abs(t), 1e-12) for p, t in zip(preds, truths)) / float(len(truths))


def run_symbolic_discovery_bench(seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    per_law: list[dict[str, Any]] = []

    exact_recoveries = 0
    dim_valid_count = 0
    naive_ood_errs: list[float] = []
    champ_ood_errs: list[float] = []

    for law in CLASSICAL_LAWS:
        var_names = list(law["var_units"].keys())
        train = _sample_law(law, lo=1.0, hi=3.0, n=64, rng=rng, noise=0.005)
        test_ood = _sample_law(law, lo=5.0, hi=12.0, n=64, rng=rng, noise=0.0)
        ood_rows = [r for r, _ in test_ood]
        ood_ys = [y for _, y in test_ood]

        # Baseline A: unconstrained affine black-box OLS (unit-blind)
        affine_w = _fit_affine_ols([r for r, _ in train], [y for _, y in train], var_names)
        naive_preds = [_eval_affine(affine_w, r, var_names) for r in ood_rows]
        naive_err = _mean_rel_err(naive_preds, ood_ys)

        # Champion B: Bucket-1 dimensional AST filter + symbolic power-law discovery
        disc = discover_power_law(train, var_names, law["var_units"], law["target_unit"])
        champ_preds = [_eval_power_law(disc["const"], disc["exponents"], r) for r in ood_rows]
        champ_err = _mean_rel_err(champ_preds, ood_ys)

        exact_exp = all(
            abs(disc["exponents"][v] - law["true_exponents"][v]) < 1e-9
            for v in var_names
        )
        const_rel_err = abs(disc["const"] - law["true_const"]) / max(abs(law["true_const"]), 1e-12)
        if exact_exp:
            exact_recoveries += 1
        if disc["dimensionally_valid"]:
            dim_valid_count += 1
        naive_ood_errs.append(naive_err)
        champ_ood_errs.append(champ_err)

        per_law.append({
            "law": law["name"],
            "formula": law["formula"],
            "exact_exponents_recovered": exact_exp,
            "dimensionally_valid": disc["dimensionally_valid"],
            "recovered_const": round(disc["const"], 5),
            "true_const": round(law["true_const"], 5),
            "const_rel_err": round(const_rel_err, 5),
            "naive_ood_rel_err": round(naive_err, 5),
            "cere_ood_rel_err": round(champ_err, 5),
            "ood_error_reduction_x": round(naive_err / max(champ_err, 1e-9), 1),
        })

    n_laws = len(CLASSICAL_LAWS)
    mean_naive_ood = sum(naive_ood_errs) / n_laws
    mean_champ_ood = sum(champ_ood_errs) / n_laws
    overall_ood_red_x = round(mean_naive_ood / max(mean_champ_ood, 1e-9), 2)

    gates = {
        "exact_recovery_6_of_6": exact_recoveries == n_laws,
        "dimensional_validity_100pct": dim_valid_count == n_laws,
        "ood_error_reduction_ge_20x": overall_ood_red_x >= 20.0,
    }
    wrong_acc = 0 if all(gates.values()) else 1
    return {
        "seed": seed,
        "n_laws": n_laws,
        "exact_recoveries": exact_recoveries,
        "dimensional_validity_rate": round(dim_valid_count / n_laws, 4),
        "systems": {
            "naive_blackbox_linear_fit": {
                "exact_law_recovery_rate": 0.0,
                "dimensional_validity_rate": 0.0,
                "mean_ood_rel_err": round(mean_naive_ood, 5),
            },
            "cere_dimensional_symbolic_discovery": {
                "exact_law_recovery_rate": round(exact_recoveries / n_laws, 4),
                "dimensional_validity_rate": round(dim_valid_count / n_laws, 4),
                "mean_ood_rel_err": round(mean_champ_ood, 5),
            },
        },
        "ood_error_reduction_x": overall_ood_red_x,
        "per_law": per_law,
        "gates": gates,
        "all_pass": all(gates.values()),
        "wrong_acc": wrong_acc,
        "wall_s": round(time.perf_counter() - t0, 4),
    }


def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    b = receipt["bench"]
    lines = [
        "# Zero-English Symbolic Law Discovery Leaderboard — RSI Loop #23",
        "",
        f"- Schema: `{receipt['schema']}` | Generated: `{receipt['generated_utc']}`",
        f"- Device: `{receipt['device']}` | Laws: `{b['exact_recoveries']}/{b['n_laws']}` exact recovery | `WrongAcc == {receipt['wrong_acc']}`",
        f"- **OOD Extrapolation Error Reduction ([5,12] vs [1,3] train):** **`{b['ood_error_reduction_x']}x`**",
        "",
        "| Physical Law | Formula | Exact Exponents | Dim Valid | Naive OOD Err | Cere OOD Err | Gain |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in b["per_law"]:
        lines.append(
            f"| `{row['law']}` | `{row['formula']}` | {'PASS' if row['exact_exponents_recovered'] else 'FAIL'} "
            f"| {'PASS' if row['dimensionally_valid'] else 'FAIL'} | `{row['naive_ood_rel_err']}` "
            f"| `{row['cere_ood_rel_err']}` | `{row['ood_error_reduction_x']}x` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    bad_refused = True
    for bad in ("cuda:1", "cuda:2", "gpu1", "cere-t4", "mps"):
        try:
            validate_device(bad)
            bad_refused = False
        except SafetyError:
            pass
    checks["cuda1_refused"] = bad_refused
    checks["cpu_and_cuda0_allowed"] = (
        validate_device("cpu") == "cpu" and validate_device("cuda:0") == "cuda:0"
    )
    bl_ref = False
    try:
        _assert_safe_path("/var/lib/axon-forge/telemetry/trainbench_baseline.json")
    except SafetyError:
        bl_ref = True
    hb_ref = False
    try:
        _assert_safe_path("/tmp/holdout_b_sym.json")
    except SafetyError:
        hb_ref = True
    checks["frozen_baseline_and_holdout_refused"] = bl_ref and hb_ref

    # Dimensional verifier: golden passes AND broken unit-violating equations rejected!
    ke_units = {"m": (1.0, 0.0, 0.0, 0.0, 0.0), "v": (0.0, 1.0, -1.0, 0.0, 0.0)}
    energy_u = (1.0, 2.0, -2.0, 0.0, 0.0)
    force_u = (1.0, 1.0, -2.0, 0.0, 0.0)
    checks["dim_verifier_golden_and_broken"] = (
        check_dimensional_consistency(ke_units, {"m": 1.0, "v": 2.0}, energy_u)
        and not check_dimensional_consistency(ke_units, {"m": 1.0, "v": 3.0}, energy_u)  # E = m*v^3 INVALID
        and not check_dimensional_consistency(ke_units, {"m": 1.0, "v": 1.0}, force_u)   # F = m*v INVALID
    )

    b1 = run_symbolic_discovery_bench(seed=42)
    b2 = run_symbolic_discovery_bench(seed=42)
    checks.update(b1["gates"])
    checks["deterministic_same_seed"] = (b1["per_law"] == b2["per_law"])

    receipt = {"schema": SCHEMA, "generated_utc": _now_iso(), "device": "cpu", "bench": b1, "wrong_acc": b1["wrong_acc"]}
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "leaderboard.md"
        jp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        mp.write_text(render_leaderboard_md(receipt), encoding="utf-8")
        checks["json_and_md_written"] = (
            json.loads(jp.read_text(encoding="utf-8"))["schema"] == SCHEMA
            and "Zero-English Symbolic Law Discovery" in mp.read_text(encoding="utf-8")
        )

    wrong_acc = 0 if all(checks.values()) else 1
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "checks": checks,
        "summary": {
            "exact_recoveries": b1["exact_recoveries"],
            "n_laws": b1["n_laws"],
            "ood_error_reduction_x": b1["ood_error_reduction_x"],
        },
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier RSI Loop #23: Zero-English Symbolic Law Discovery")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", dest="json_out")
    args = ap.parse_args(argv)

    try:
        dev = validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["wrong_acc"] == 0 else 1

    try:
        out_json = _assert_safe_path(args.out_json)
        out_md = _assert_safe_path(args.out_md)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    bench = run_symbolic_discovery_bench(seed=args.seed)
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "loop": LOOP_ID,
        "generated_utc": _now_iso(),
        "device": dev,
        "bench": bench,
        "wall_s": bench["wall_s"],
        "wrong_acc": bench["wrong_acc"],
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    if args.write:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")

    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
