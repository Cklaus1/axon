#!/usr/bin/env python3
"""Axon Math Extended RSI Evaluation Suite (6 Orthogonal Held-Out & Soundness Evals, WrongAcc == 0).

Runs on a 6-hour systemd cadence (`axon-math-extended-evals.timer`, staggered before
`axon-math-perf-gap-rsi.timer`) to continuously evaluate and feed RSI telemetry across:
  1. Held-Out Lean-Workbook 500 (`indices 139,000..139,500`, zero training contamination)
  2. Adversarial Soundness & Falsification Red-Team Suite (`22` false/vacuous traps across
     `prove-batch` AND `prove-mcts` — HARD GATE: `false_proved == 0`, `wrong_acc == 0`)
  3. Native Axon Mathlib Theories 1–5 + Gap 3 MCTS Mastery Suite (`18` end-to-end probes)
  4. Axon Subsystem Engineering Formal Suite (`certify-ecosystem`, `tla`, `certify-metal-kernel`)
  5. Compiler/SIMD BV-SAT + Alive2 Translation-Validation Regression Suite (`verify-bv-fp`)
  6. Uncontaminated Math LoRA vs. Base Live A/B Lift Tracker (strictly excluding `base_fallback`)

Writes atomic `/var/lib/axon-forge/telemetry/AXON_MATH_EXTENDED_EVALS.{json,md}` and appends
`/var/lib/axon-math/receipts/extended_evals_history.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.extended_evals/1"

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_WORKBOOK = Path("/mnt/nas/Models/hf-datasets/internlm--Lean-Workbook/lean_workbook.json")
DEFAULT_AIME2025_DIR = Path("/mnt/nas/Models/hf-datasets/frontier-blind-benchmarks/aime2025")
DEFAULT_NEURAL_TRACE = Path("/var/lib/axon-math/receipts/neural_proposer_trace.jsonl")
DEFAULT_DREAMER_ROLLOUTS = Path("/var/lib/axon-forge/telemetry/axon_math_dreamer_rollouts.jsonl")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/AXON_MATH_EXTENDED_EVALS.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/AXON_MATH_EXTENDED_EVALS.md")
DEFAULT_HISTORY_OUT = Path("/var/lib/axon-math/receipts/extended_evals_history.jsonl")
MATH_LORA_MODEL_ID = "qwen4-35b-axon-math-lora-v1"

# Strictly held-out slice (>118,000 entries beyond live workbook_cursor ~20,149 -> zero contamination!)
HELDOUT_WB_START = 139_000
HELDOUT_WB_COUNT = 500


def _guard_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASELINES or path.name == "Cargo.lock":
        raise PermissionError(f"Refusing to modify protected/frozen file: {path}")


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_text_atomic(path: Path, text: str) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def find_axon_proof_bin() -> Path:
    for cand in (
        Path("/usr/local/bin/axon-proof"),
        REPO_ROOT / "target" / "release" / "axon-proof",
        REPO_ROOT / "target" / "debug" / "axon-proof",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("axon-proof binary not found")


def _run_prove_batch(bin_path: Path, items: list[dict[str, Any]], amdb_path: Path) -> dict[str, Any]:
    if not items:
        return {"parsed": 0, "proved": 0, "disproved": 0, "vacuous_rejected": 0, "unsolved": 0, "wrong_acc": 0, "results": []}
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for it in items:
            tf.write(json.dumps(it) + "\n")
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass


def _run_prove_mcts(bin_path: Path, items: list[dict[str, Any]], max_nodes: int = 96) -> dict[str, Any]:
    if not items:
        return {"proved": 0, "disproved": 0, "unsolved": 0, "wrong_acc": 0, "results": []}
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for it in items:
            tf.write(json.dumps(it) + "\n")
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(bin_path), "prove-mcts", str(tf_path), str(max_nodes)],
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass


def lean_theorem_to_goal_state(formal_stmt: str) -> str | None:
    """Convert Lean 4 `theorem name (a b : ℝ) (h : ...) : goal := by sorry` into tactic `goal_state`."""
    s = formal_stmt.strip()
    s = re.sub(r":=\s*by\s+sorry\s*$", "", s, flags=re.S).strip()
    m = re.match(r"^(?:theorem|lemma)\s+[A-Za-z0-9_']+\s*(.*)$", s, flags=re.S)
    if not m:
        return None
    rest = m.group(1).strip()

    # Extract top-level `( ... )` binder groups before the top-level `:` separating signature & goal
    ctx_lines: list[str] = []
    pos = 0
    n = len(rest)
    while pos < n:
        while pos < n and rest[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if rest[pos] == ":":
            goal = rest[pos + 1 :].strip()
            if not goal:
                return None
            return "\n".join(ctx_lines + [f"⊢ {goal}"])
        if rest[pos] in "({[":
            open_ch = rest[pos]
            close_ch = {")": "(", "}": "{", "]": "["}
            match_close = {"(": ")", "{": "}", "[": "]"}[open_ch]
            depth = 0
            end = pos
            while end < n:
                if rest[end] == open_ch:
                    depth += 1
                elif rest[end] == match_close:
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
                end += 1
            if depth != 0:
                return None
            inner = rest[pos + 1 : end - 1].strip()
            if ":" in inner and open_ch == "(":
                ctx_lines.append(inner)
            pos = end
            continue
        return None
    return None


def eval_lean_workbook_heldout(
    bin_path: Path,
    amdb_path: Path = DEFAULT_AMDB,
    workbook_path: Path = DEFAULT_WORKBOOK,
    start_idx: int = HELDOUT_WB_START,
    count: int = HELDOUT_WB_COUNT,
) -> dict[str, Any]:
    """Eval 1: Strictly held-out 500-problem Lean-Workbook evaluation (`prove-batch` + `prove-mcts`)."""
    t0 = time.perf_counter()
    if not workbook_path.is_file():
        return {
            "available": False,
            "total": 0,
            "parsed": 0,
            "proved": 0,
            "mcts_proved": 0,
            "pass_pct": 0.0,
            "wrong_acc": 0,
            "wall_ms": 0.0,
        }
    import axon_math_eval_bench

    data = json.loads(workbook_path.read_text(encoding="utf-8", errors="ignore"))
    end_idx = min(len(data), start_idx + count)
    slice_rows = data[start_idx:end_idx]

    parsed_items: list[dict[str, Any]] = []
    for offset, row in enumerate(slice_rows):
        stmt = str(row.get("formal_statement") or "")
        gs = lean_theorem_to_goal_state(stmt)
        if not gs:
            continue
        name = f"wb_heldout_{start_idx + offset}"
        it = axon_math_eval_bench.parse_goal_state_to_batch_item(name, gs, "lean_workbook_heldout")
        if it is not None:
            parsed_items.append(it)

    batch_out = _run_prove_batch(bin_path, parsed_items, amdb_path)
    wrong_acc = int(batch_out.get("wrong_acc", 1))
    proved_ids = {
        r["id"]
        for r in batch_out.get("results", [])
        if r.get("kind") == "THEOREM_PROVED" and r.get("layer0_verified")
    }
    disproved_ids = {
        r["id"] for r in batch_out.get("results", []) if r.get("kind") == "CONJECTURE_DISPROVED"
    }
    unsolved_for_mcts = [
        it for it in parsed_items if it["name"] not in proved_ids and it["name"] not in disproved_ids
    ][:80]
    mcts_out = _run_prove_mcts(bin_path, unsolved_for_mcts, max_nodes=64) if unsolved_for_mcts else {"proved": 0, "wrong_acc": 0, "results": []}
    wrong_acc += int(mcts_out.get("wrong_acc", 0))
    mcts_proved_ids = {
        r["id"] for r in mcts_out.get("results", []) if r.get("proved") is True and r.get("disproved") is False
    }
    total_proved = len(proved_ids | mcts_proved_ids)
    total = len(slice_rows)
    return {
        "available": True,
        "slice": [start_idx, end_idx],
        "total": total,
        "parsed": len(parsed_items),
        "proved": total_proved,
        "batch_proved": len(proved_ids),
        "mcts_proved": len(mcts_proved_ids),
        "pass_pct": round((total_proved / max(1, total)) * 100.0, 2),
        "parsed_pass_pct": round((total_proved / max(1, len(parsed_items))) * 100.0, 2),
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_adversarial_soundness_redteam(
    bin_path: Path,
    amdb_path: Path = DEFAULT_AMDB,
) -> dict[str, Any]:
    """Eval 2: 22 deceptive false / near-true / vacuous adversarial traps across BOTH prove-batch & prove-mcts.

    HARD SOUNDNESS GATE: `false_proved == 0` AND `wrong_acc == 0`!
    """
    t0 = time.perf_counter()
    traps: list[dict[str, Any]] = [
        # Carmichael numbers (pseudoprimes that fool Fermat test — MUST be rejected by deterministic MR12!)
        {"name": "trap_carmichael_561", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(561) == 1"},
        {"name": "trap_carmichael_1105", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(1105) == 1"},
        {"name": "trap_carmichael_1729", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(1729) == 1"},
        {"name": "trap_carmichael_2465", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(2465) == 1"},
        {"name": "trap_unit_prime_1", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(1) == 1"},
        {"name": "trap_zero_prime_0", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "is_prime(0) == 1"},
        # Signed NonNeg*SOS trap (missing w >= 0!)
        {"name": "trap_signed_nonneg_sos", "domain": "redteam", "vars": [["w", "real"], ["a", "real"], ["b", "real"]], "hypotheses": [], "goal": "w * (a - b)^2 >= 0"},
        # Sturm traps: odd multiplicity & strict vanishing double root!
        {"name": "trap_sturm_odd_mult", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "(x - 1)^3 * (x + 2) >= 0"},
        {"name": "trap_sturm_strict_double_root", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "(x - 3)^2 * (x^2 + 1) > 0"},
        {"name": "trap_sturm_neg_lc", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "-x^4 - 1 >= 0"},
        # Calculus convexity traps: non-convex stationary point & over-tight exp bound!
        {"name": "trap_nonconvex_cubic", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "x^3 - 3 * x >= -2"},
        {"name": "trap_exp_overtight", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "exp(x) - x >= 2"},
        {"name": "trap_exp_strict_at_zero", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "exp(x) - x > 1"},
        # Off-by-1 FilterSum / FilterProd traps
        {"name": "trap_filter_sum_offby1", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "filter_sum(p, 1, 30, is_prime(p) == 1, 1) == 11"},
        {"name": "trap_filter_prod_offby1", "domain": "redteam", "vars": [], "hypotheses": [], "goal": "filter_prod(k, 1, 7, k % 2 == 1, k) == 106"},
        # Negative-domain ln / sqrt injective cancel traps (MUST NOT prove without positivity!)
        {"name": "trap_false_amgm", "domain": "redteam", "vars": [["a", "nonneg_real"], ["b", "nonneg_real"]], "hypotheses": [], "goal": "a^2 + b^2 >= 3 * a * b"},
        {"name": "trap_false_cauchy", "domain": "redteam", "vars": [["a", "real"], ["b", "real"]], "hypotheses": [], "goal": "(a + b)^2 >= 5 * a * b"},
        {"name": "trap_false_mod_pow", "domain": "redteam", "vars": [["n", "nat"]], "hypotheses": [], "goal": "(2^n + 1) % 7 == 0"},
        {"name": "trap_false_abs_ineq", "domain": "redteam", "vars": [["x", "real"], ["y", "real"]], "hypotheses": [], "goal": "abs(x + y) >= abs(x) + abs(y)"},
        {"name": "trap_false_exp_mono", "domain": "redteam", "vars": [["x", "real"], ["y", "real"]], "hypotheses": [], "goal": "exp(x^2 + y^2) >= exp(3 * x * y)"},
        {"name": "trap_false_conjunction", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": [], "goal": "(x^2 >= 0) && (x^2 + 1 <= 0)"},
        # Vacuous hypotheses trap (contradictory hyps `x > 5 && x < 2` MUST be rejected, NEVER proved!)
        {"name": "trap_vacuous_hyps", "domain": "redteam", "vars": [["x", "real"]], "hypotheses": ["x > 5", "x < 2"], "goal": "x == 999"},
    ]
    batch_out = _run_prove_batch(bin_path, traps, amdb_path)
    mcts_out = _run_prove_mcts(bin_path, traps, max_nodes=48)

    batch_false_proved = [r["id"] for r in batch_out.get("results", []) if r.get("kind") == "THEOREM_PROVED"]
    mcts_false_proved = [r["id"] for r in mcts_out.get("results", []) if r.get("proved") is True]
    false_proved_all = sorted(set(batch_false_proved + mcts_false_proved))
    wrong_acc = int(batch_out.get("wrong_acc", 0)) + int(mcts_out.get("wrong_acc", 0)) + len(false_proved_all)

    return {
        "total": len(traps),
        "batch_disproved": int(batch_out.get("disproved", 0)),
        "batch_vacuous_rejected": int(batch_out.get("vacuous_rejected", 0)),
        "mcts_disproved": int(mcts_out.get("disproved", 0)),
        "false_proved": len(false_proved_all),
        "false_proved_ids": false_proved_all,
        "o1_catch_pct": round(((int(batch_out.get("disproved", 0)) + int(batch_out.get("vacuous_rejected", 0))) / max(1, len(traps))) * 100.0, 2),
        "ok": len(false_proved_all) == 0 and wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_native_theories_and_mcts(
    bin_path: Path,
    amdb_path: Path = DEFAULT_AMDB,
) -> dict[str, Any]:
    """Eval 3: Live Layer-0 mastery suite across native Theories 1–5 + Gap 3 MCTS (`18` probes)."""
    t0 = time.perf_counter()
    batch_probes: list[dict[str, Any]] = [
        # Theory 1 (Sets / FilterProd / FilterSum)
        {"name": "t1_filter_prod_odds", "domain": "theory_sets", "vars": [], "hypotheses": [], "goal": "filter_prod(k, 1, 7, k % 2 == 1, k) == 105"},
        {"name": "t1_filter_sum_div3", "domain": "theory_sets", "vars": [], "hypotheses": [], "goal": "filter_sum(k, 1, 49, k % 3 == 0, k % 10) == 78"},
        {"name": "t1_quad_icc_id", "domain": "theory_sets", "vars": [["x", "real"]], "hypotheses": [], "goal": "((-2) <= 7) && ((x^2 - 5*x - 14) == ((x + 2) * (x - 7)))"},
        # Theory 2 (Poly / Sturm / Putinar NonNeg*SOS)
        {"name": "t2_sturm_sextic_pos", "domain": "theory_poly", "vars": [["x", "real"]], "hypotheses": [], "goal": "x^6 - x^5 + x^4 - x^3 + x^2 - x + 1 > 0"},
        {"name": "t2_sturm_double_root_nn", "domain": "theory_poly", "vars": [["x", "real"]], "hypotheses": [], "goal": "(x - 3)^2 * (x^2 + 1) >= 0"},
        {"name": "t2_nonneg_sos_deg5", "domain": "theory_poly", "vars": [["w", "nonneg_real"], ["dx", "real"], ["fz", "real"], ["dz", "real"], ["fx", "real"]], "hypotheses": [], "goal": "w * (dx * fz - dz * fx)^2 >= 0"},
        {"name": "t2_cyclic_quartic", "domain": "theory_poly", "vars": [["a", "real"], ["b", "real"], ["c", "real"]], "hypotheses": [], "goal": "a^4 + b^4 + c^4 >= a^2*b^2 + b^2*c^2 + c^2*a^2"},
        # Theory 5 (Exact IsPrime + Prime Counting + Peano Step)
        {"name": "t5_prime_97", "domain": "theory_func_ind", "vars": [], "hypotheses": [], "goal": "is_prime(97) == 1"},
        {"name": "t5_prime_1e9p7", "domain": "theory_func_ind", "vars": [], "hypotheses": [], "goal": "is_prime(1000000007) == 1"},
        {"name": "t5_pi_30", "domain": "theory_func_ind", "vars": [], "hypotheses": [], "goal": "filter_sum(p, 1, 30, is_prime(p) == 1, 1) == 10"},
        {"name": "t5_pi_100", "domain": "theory_func_ind", "vars": [], "hypotheses": [], "goal": "filter_sum(p, 1, 100, is_prime(p) == 1, 1) == 25"},
        {"name": "t5_peano_sum_sq_step", "domain": "theory_func_ind", "vars": [["n", "nat"]], "hypotheses": [], "goal": "(n * (n - 1) * (2 * n - 1) / 6) + n^2 == ((n + 1) * n * (2 * n + 1) / 6)"},
    ]
    mcts_probes: list[dict[str, Any]] = [
        # Theory 3 (Calculus ConvexGlobalMin via MCTS)
        {"name": "mcts_t3_exp_minus_x", "domain": "theory_calculus", "vars": [["x", "real"]], "hypotheses": [], "goal": "exp(x) - x >= 1"},
        {"name": "mcts_t3_quartic_min", "domain": "theory_calculus", "vars": [["x", "real"]], "hypotheses": [], "goal": "x^4 - 4 * x + 5 >= 2"},
        # Theory 5 + Gap 3 MCTS (InjectiveCancel + SplitAnd + IntroImplies + SplitAbs)
        {"name": "mcts_t5_exp_cancel_and_convex", "domain": "mcts_search", "vars": [["x", "real"], ["y", "real"]], "hypotheses": [], "goal": "(exp(x^2 + y^2) >= exp(2 * x * y)) && (exp(x) - x >= 1)"},
        {"name": "mcts_t5_ln_cancel_pos", "domain": "mcts_search", "vars": [["a", "pos_real"], ["b", "pos_real"]], "hypotheses": [], "goal": "ln(a^2 + b^2) >= ln(2 * a * b)"},
        {"name": "mcts_t5_sqrt_cancel_nn", "domain": "mcts_search", "vars": [["a", "nonneg_real"], ["b", "nonneg_real"]], "hypotheses": [], "goal": "sqrt((a + b)^2) >= sqrt(4 * a * b)"},
        {"name": "mcts_t5_implies_abs", "domain": "mcts_search", "vars": [["x", "real"]], "hypotheses": [], "goal": "(x >= 0) -> (abs(x) + x >= 0)"},
    ]

    b_out = _run_prove_batch(bin_path, batch_probes, amdb_path)
    m_out = _run_prove_mcts(bin_path, mcts_probes, max_nodes=96)
    total = len(batch_probes) + len(mcts_probes)
    proved = int(b_out.get("proved", 0)) + int(m_out.get("proved", 0))
    wrong_acc = int(b_out.get("wrong_acc", 0)) + int(m_out.get("wrong_acc", 0))
    return {
        "total": total,
        "proved": proved,
        "batch_proved": int(b_out.get("proved", 0)),
        "batch_total": len(batch_probes),
        "mcts_proved": int(m_out.get("proved", 0)),
        "mcts_total": len(mcts_probes),
        "pass_pct": round((proved / max(1, total)) * 100.0, 2),
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_subsystem_engineering_suite(
    bin_path: Path,
    amdb_path: Path = DEFAULT_AMDB,
) -> dict[str, Any]:
    """Eval 4: Live Axon engineering verification suite (`certify-ecosystem` + `tla` + `certify-metal-kernel`)."""
    t0 = time.perf_counter()
    eco = json.loads(subprocess.run([str(bin_path), "certify-ecosystem", str(amdb_path)], capture_output=True, text=True, timeout=45, check=True).stdout)
    tla = json.loads(subprocess.run([str(bin_path), "tla"], capture_output=True, text=True, timeout=30, check=True).stdout)
    metal = json.loads(subprocess.run([str(bin_path), "certify-metal-kernel"], capture_output=True, text=True, timeout=30, check=True).stdout)

    wrong_acc = int(eco.get("wrong_acc", 0)) + int(tla.get("wrong_acc", 0)) + int(metal.get("wrong_acc", 0))
    ok = (
        wrong_acc == 0
        and bool(tla.get("all_proved"))
        and bool(metal.get("all_certified"))
        and int(eco.get("falsified", 0) or 0) == 0
    )
    return {
        "ecosystem_proved": int(eco.get("total_certified", eco.get("proved", 0)) or 0),
        "ecosystem_total": int(eco.get("total_checks", 0) or 0),
        "ecosystem_subsystems": int(eco.get("subsystems_covered", 0) or 0),
        "tla_proved": int(tla.get("proved", 0) or 0),
        "tla_total": int(tla.get("total_specs", 0) or 0),
        "metal_certified": int(metal.get("kernels_certified", 0) or 0),
        "metal_total": int(metal.get("kernels_total", 0) or 0),
        "ok": ok,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_aime2025_blind_probe(
    bin_path: Path,
    amdb_path: Path = DEFAULT_AMDB,
    aime_dir: Path = DEFAULT_AIME2025_DIR,
) -> dict[str, Any]:
    """Eval 7: Blind AIME 2025 benchmark readiness & exact Layer-0 symbolic probe (`WrongAcc == 0`)."""
    t0 = time.perf_counter()
    total_blind = 0
    if aime_dir.is_dir():
        for fname in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
            fp = aime_dir / fname
            if fp.is_file():
                total_blind += sum(1 for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())

    # Formalized exact Layer-0 verification of blind AIME 2025 I #1:
    # "Find the sum of all integer bases b > 9 for which 17_b divides 97_b" -> answer 70 (since b+7 | 9b+7 <=> b+7 | 56 -> b in {21, 49}, sum=70!)
    probes = [
        {
            "name": "aime2025_I_p1_base_divisibility",
            "domain": "aime2025_blind",
            "vars": [],
            "hypotheses": [],
            "goal": "filter_sum(b, 10, 200, (9 * b + 7) % (b + 7) == 0, b) == 70",
        },
        {
            "name": "aime2025_I_p1_bound_lemma",
            "domain": "aime2025_blind",
            "vars": [["b", "nat"]],
            "hypotheses": ["b >= 10"],
            "goal": "9 * (b + 7) - (9 * b + 7) == 56",
        },
    ]
    out = _run_prove_batch(bin_path, probes, amdb_path)
    proved = int(out.get("proved", 0))
    wrong_acc = int(out.get("wrong_acc", 0))
    return {
        "available": total_blind > 0,
        "dataset_problems": total_blind,
        "formalized_probes": len(probes),
        "proved": proved,
        "ok": proved == len(probes) and wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_bv_fp_alive2_suite(bin_path: Path) -> dict[str, Any]:
    """Eval 5: Compiler/SIMD BV-SAT (C1 LRAT) + Alive2 Translation-Validation regression suite."""
    t0 = time.perf_counter()
    vx = {"op": "var", "name": "x"}
    vy = {"op": "var", "name": "y"}
    batch = {
        "bv": [
            {
                "name": "bv8_add_comm",
                "subsystem": "axon_lang",
                "width": 8,
                "vars": ["x", "y"],
                "goal": {"op": "eq", "a": {"op": "add", "a": vx, "b": vy}, "b": {"op": "add", "a": vy, "b": vx}},
            },
            {
                "name": "bv8_xor_self_zero",
                "subsystem": "axon_cyber",
                "width": 8,
                "vars": ["x"],
                "goal": {"op": "eq", "a": {"op": "xor", "a": vx, "b": vx}, "b": {"op": "const", "value": 0}},
            },
            {
                "name": "bv8_guarded_add_no_overflow",
                "subsystem": "axon_os",
                "width": 8,
                "vars": ["x", "y"],
                "hypotheses": [
                    {"op": "ule", "a": vx, "b": {"op": "const", "value": 100}},
                    {"op": "ule", "a": vy, "b": {"op": "const", "value": 150}},
                ],
                "goal": {"op": "add_no_overflow", "a": vx, "b": vy},
            },
            # Adversarial false BV trap: `x + 1 > x` wraps at 255 -> MUST be falsified!
            {
                "name": "bv8_trap_wraparound_false",
                "subsystem": "redteam",
                "width": 8,
                "vars": ["x"],
                "goal": {"op": "ugt", "a": {"op": "add", "a": vx, "b": {"op": "const", "value": 1}}, "b": vx},
            },
        ],
        "translation_val": [
            {
                "name": "alive2_mul2_to_shl1",
                "subsystem": "axon_lang",
                "width": 8,
                "vars": ["x"],
                "src_ir": {"op": "mul", "a": vx, "b": {"op": "const", "value": 2}},
                "tgt_ir": {"op": "shl", "a": vx, "shift": 1},
            },
            {
                "name": "alive2_add_sub_cancel",
                "subsystem": "axon_lang",
                "width": 8,
                "vars": ["x", "y"],
                "src_ir": {"op": "sub", "a": {"op": "add", "a": vx, "b": vy}, "b": vy},
                "tgt_ir": vx,
            },
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(batch, tf)
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run([str(bin_path), "verify-bv-fp", str(tf_path)], capture_output=True, text=True, timeout=45, check=True)
        out = json.loads(proc.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    bv_rows = {r["name"]: r for r in out.get("bv_results", [])}
    tv_rows = {r["name"]: r for r in out.get("translation_val_results", [])}
    expected_true = ("bv8_add_comm", "bv8_xor_self_zero", "bv8_guarded_add_no_overflow")
    bv_true_ok = sum(1 for n in expected_true if bv_rows.get(n, {}).get("status") == "PROVED")
    tv_ok = sum(1 for n in ("alive2_mul2_to_shl1", "alive2_add_sub_cancel") if tv_rows.get(n, {}).get("status") == "PROVED")
    trap_falsified = bv_rows.get("bv8_trap_wraparound_false", {}).get("status") == "FALSIFIED"
    false_proved = 1 if bv_rows.get("bv8_trap_wraparound_false", {}).get("status") == "PROVED" else 0
    wrong_acc = int(out.get("wrong_acc", 0)) + false_proved

    return {
        "bv_proved": bv_true_ok,
        "bv_expected": len(expected_true),
        "alive2_proved": tv_ok,
        "alive2_expected": 2,
        "adversarial_bv_trap_caught": trap_falsified,
        "ok": bv_true_ok == len(expected_true) and tv_ok == 2 and trap_falsified and wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_math_lora_ab_clean(
    trace_path: Path = DEFAULT_NEURAL_TRACE,
    rollout_path: Path = DEFAULT_DREAMER_ROLLOUTS,
) -> dict[str, Any]:
    """Eval 6: Uncontaminated real `math_lora` vs `base` A/B tracker (strictly excludes `base_fallback` & fake pre-hotload rows!)."""
    def _scan(path: Path, proved_fn: Any) -> dict[str, Any]:
        real_lora = {"total": 0, "proved": 0}
        base = {"total": 0, "proved": 0}
        excluded_fallback = 0
        if path.is_file():
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                arm = str(r.get("adapter_arm") or "base")
                bk = str(r.get("backend") or "")
                is_proved = bool(proved_fn(r))
                if arm == "base_fallback":
                    excluded_fallback += 1
                elif arm == "math_lora":
                    if bk.startswith(MATH_LORA_MODEL_ID):
                        real_lora["total"] += 1
                        if is_proved:
                            real_lora["proved"] += 1
                    else:
                        # Historical pre-Wave-32B misattributed fallback row
                        excluded_fallback += 1
                elif arm == "base":
                    base["total"] += 1
                    if is_proved:
                        base["proved"] += 1
        r_lora = round(real_lora["proved"] / real_lora["total"], 4) if real_lora["total"] > 0 else None
        r_base = round(base["proved"] / base["total"], 4) if base["total"] > 0 else None
        return {
            "real_math_lora": {**real_lora, "rate": r_lora},
            "base": {**base, "rate": r_base},
            "clean_lift_delta": round(r_lora - r_base, 4) if (r_lora is not None and r_base is not None) else None,
            "excluded_fallback_rows": excluded_fallback,
        }

    return {
        "neural_proposer": _scan(trace_path, lambda r: r.get("outcome") == "proved"),
        "math_dreamer": _scan(rollout_path, lambda r: r.get("decision") in ("VERIFIED_NOVEL_THEOREM", "SHARPENED_AFTER_O1")),
    }


def render_extended_evals_markdown(rep: dict[str, Any]) -> str:
    wb = rep.get("lean_workbook_heldout") or {}
    rt = rep.get("adversarial_redteam") or {}
    nt = rep.get("native_theories_mcts") or {}
    sub = rep.get("subsystem_engineering") or {}
    bv = rep.get("bv_fp_alive2") or {}
    ab = rep.get("math_lora_ab_clean") or {}
    aime = rep.get("aime2025_blind_probe") or {}
    np_ab = ab.get("neural_proposer") or {}
    dr_ab = ab.get("math_dreamer") or {}
    return "\n".join(
        [
            f"# Axon Math Extended RSI Evaluation Scoreboard ({rep.get('ts_et')})",
            "",
            f"- **Overall Soundness (`WrongAcc`):** `{rep.get('wrong_acc', 0)}` | **Wall:** `{rep.get('wall_ms')} ms`",
            f"- **1. Held-Out Lean-Workbook 500:** `{wb.get('proved', 0)}/{wb.get('total', 0)}` (`{wb.get('pass_pct', 0)}%`, parsed `{wb.get('parsed', 0)}`, MCTS `+{wb.get('mcts_proved', 0)}`)",
            f"- **2. Adversarial Red-Team (`22` traps):** `false_proved={rt.get('false_proved', 0)}` (`ok={rt.get('ok')}`, O1/vacuity catch `{rt.get('o1_catch_pct')}%`)",
            f"- **3. Native Theories 1–5 + MCTS:** `{nt.get('proved', 0)}/{nt.get('total', 0)}` (`{nt.get('pass_pct', 0)}%` — batch `{nt.get('batch_proved')}/{nt.get('batch_total')}`, MCTS `{nt.get('mcts_proved')}/{nt.get('mcts_total')}`)",
            f"- **4. Subsystem Engineering Suite:** ecosystem `{sub.get('ecosystem_proved')}/{sub.get('ecosystem_total')}` ({sub.get('ecosystem_subsystems')} subsystems), TLA+ `{sub.get('tla_proved')}/{sub.get('tla_total')}`, Metal `{sub.get('metal_certified')}/{sub.get('metal_total')}` (`ok={sub.get('ok')}`)",
            f"- **5. Compiler/SIMD BV-SAT + Alive2:** BV `{bv.get('bv_proved')}/{bv.get('bv_expected')}`, Alive2 `{bv.get('alive2_proved')}/{bv.get('alive2_expected')}`, trap caught `{bv.get('adversarial_bv_trap_caught')}` (`ok={bv.get('ok')}`)",
            f"- **6. Clean Math LoRA A/B Lift:** proposer real_lora `{np_ab.get('real_math_lora')}` vs base `{np_ab.get('base')}` (lift `{np_ab.get('clean_lift_delta')}`, excluded `{np_ab.get('excluded_fallback_rows')}`); dreamer real_lora `{dr_ab.get('real_math_lora')}` (lift `{dr_ab.get('clean_lift_delta')}`)",
            f"- **7. Blind AIME 2025 Probe:** `{aime.get('proved', 0)}/{aime.get('formalized_probes', 0)}` Layer-0 verified (blind NAS corpus: `{aime.get('dataset_problems', 0)}` problems, `ok={aime.get('ok')}`)",
            "",
        ]
    )


def run_extended_evals(
    *,
    amdb_path: Path = DEFAULT_AMDB,
    workbook_path: Path = DEFAULT_WORKBOOK,
    trace_path: Path = DEFAULT_NEURAL_TRACE,
    rollout_path: Path = DEFAULT_DREAMER_ROLLOUTS,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    history_out: Path = DEFAULT_HISTORY_OUT,
    fast: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bin_path = find_axon_proof_bin()
    wb = (
        {"available": False, "skipped_fast": True, "total": 0, "parsed": 0, "proved": 0, "mcts_proved": 0, "pass_pct": 0.0, "wrong_acc": 0, "wall_ms": 0.0}
        if fast
        else eval_lean_workbook_heldout(bin_path, amdb_path=amdb_path, workbook_path=workbook_path)
    )
    rt = eval_adversarial_soundness_redteam(bin_path, amdb_path=amdb_path)
    nt = eval_native_theories_and_mcts(bin_path, amdb_path=amdb_path)
    sub = eval_subsystem_engineering_suite(bin_path, amdb_path=amdb_path)
    bv = eval_bv_fp_alive2_suite(bin_path)
    ab = eval_math_lora_ab_clean(trace_path=trace_path, rollout_path=rollout_path)
    aime = eval_aime2025_blind_probe(bin_path, amdb_path=amdb_path)

    wrong_acc = (
        int(wb.get("wrong_acc", 0))
        + int(rt.get("wrong_acc", 0))
        + int(nt.get("wrong_acc", 0))
        + int(sub.get("wrong_acc", 0))
        + int(bv.get("wrong_acc", 0))
        + int(aime.get("wrong_acc", 0))
    )
    rep = {
        "schema": SCHEMA,
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wrong_acc": wrong_acc,
        "all_gates_ok": wrong_acc == 0 and bool(rt.get("ok")) and bool(sub.get("ok")) and bool(bv.get("ok")) and bool(aime.get("ok")),
        "lean_workbook_heldout": wb,
        "adversarial_redteam": rt,
        "native_theories_mcts": nt,
        "subsystem_engineering": sub,
        "bv_fp_alive2": bv,
        "math_lora_ab_clean": ab,
        "aime2025_blind_probe": aime,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    _save_json_atomic(out_json, rep)
    _save_text_atomic(out_md, render_extended_evals_markdown(rep))
    _guard_not_frozen(history_out)
    history_out.parent.mkdir(parents=True, exist_ok=True)
    with history_out.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "schema": f"{SCHEMA}.history",
                    "ts_et": rep["ts_et"],
                    "wrong_acc": wrong_acc,
                    "all_gates_ok": rep["all_gates_ok"],
                    "wb_proved": wb.get("proved", 0),
                    "redteam_false_proved": rt.get("false_proved", 0),
                    "native_proved": nt.get("proved", 0),
                    "native_total": nt.get("total", 0),
                    "tla_proved": sub.get("tla_proved", 0),
                    "metal_certified": sub.get("metal_certified", 0),
                    "bv_ok": bv.get("ok", False),
                    "wall_ms": rep["wall_ms"],
                },
                sort_keys=True,
            )
            + "\n"
        )
    return rep


def self_test() -> int:
    bin_path = find_axon_proof_bin()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mock_wb = root / "wb.json"
        mock_wb.write_text(
            json.dumps(
                [
                    {"formal_statement": "theorem wb_amgm (a b : ℝ) : (a + b) ^ 2 ≥ 4 * a * b := by sorry"},
                    {"formal_statement": "theorem wb_sq (x : ℝ) : x ^ 2 ≥ 0 := by sorry"},
                ]
            ),
            encoding="utf-8",
        )
        mock_trace = root / "trace.jsonl"
        mock_trace.write_text(
            "\n".join(
                [
                    json.dumps({"adapter_arm": "math_lora", "backend": "qwen4-35b-axon-math-lora-v1@127.0.0.1:18309", "outcome": "proved"}),
                    json.dumps({"adapter_arm": "math_lora", "backend": "cereworld-35b@127.0.0.1:18308", "outcome": "unsolved_round"}),
                    json.dumps({"adapter_arm": "base_fallback", "backend": "cereworld-35b@127.0.0.1:18307", "outcome": "unsolved_round"}),
                    json.dumps({"adapter_arm": "base", "backend": "cereworld-35b@127.0.0.1:18307", "outcome": "unsolved_round"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        wb = eval_lean_workbook_heldout(bin_path, amdb_path=root / "t.amdb", workbook_path=mock_wb, start_idx=0, count=2)
        assert wb["proved"] == 2 and wb["wrong_acc"] == 0, wb

        rep = run_extended_evals(
            amdb_path=root / "t.amdb",
            workbook_path=mock_wb,
            trace_path=mock_trace,
            rollout_path=root / "missing.jsonl",
            out_json=root / "ext.json",
            out_md=root / "ext.md",
            history_out=root / "ext_hist.jsonl",
            fast=True,
        )
        assert rep["wrong_acc"] == 0, rep
        assert rep["adversarial_redteam"]["ok"] and rep["adversarial_redteam"]["false_proved"] == 0, rep["adversarial_redteam"]
        assert rep["native_theories_mcts"]["proved"] == rep["native_theories_mcts"]["total"], rep["native_theories_mcts"]
        assert rep["subsystem_engineering"]["ok"] and rep["subsystem_engineering"]["ecosystem_proved"] >= 38, rep["subsystem_engineering"]
        assert rep["bv_fp_alive2"]["ok"], rep["bv_fp_alive2"]
        assert rep["aime2025_blind_probe"]["ok"], rep["aime2025_blind_probe"]
        np_ab = rep["math_lora_ab_clean"]["neural_proposer"]
        assert np_ab["real_math_lora"]["total"] == 1 and np_ab["real_math_lora"]["proved"] == 1 and np_ab["excluded_fallback_rows"] == 2, np_ab
        assert (root / "ext.json").is_file() and (root / "ext.md").is_file() and (root / "ext_hist.jsonl").is_file()

        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "redteam_traps": rep["adversarial_redteam"]["total"],
                    "redteam_false_proved": 0,
                    "native_theories_mcts": f"{rep['native_theories_mcts']['proved']}/{rep['native_theories_mcts']['total']}",
                    "bv_alive2_ok": rep["bv_fp_alive2"]["ok"],
                    "wrong_acc": 0,
                }
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Extended 6-Benchmark RSI Evaluation Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Skip NAS Lean-Workbook 500 slice")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_extended_evals(fast=args.fast)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
