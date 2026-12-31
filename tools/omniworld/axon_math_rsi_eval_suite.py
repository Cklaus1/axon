#!/usr/bin/env python3
"""Axon Math Multi-Axis RSI Evaluation Suite (5 Orthogonal Loops + Closed-Loop Harvesters).

Expands Axon Math beyond MiniF2F alone into 5 continuous, orthogonal RSI evaluation axes:
  1. `lean_workbook_ood`       — 500 stratified OOD Lean 4 theorems from NAS `internlm--Lean-Workbook`
  2. `mutation_falsify`        — 60 adversarial false mutations measuring `WrongAcc == 0` & `O1` recall
  3. `applied_pillars`         — 40 Axon-native theorems (Crypto/FF, Metal/GPU, AI/ArchEvolve, OS/RSI)
  4. `olympiad_putnam_frontier`— 40 tiered (`T1`–`T4`) multi-step Olympiad/Putnam theorems
  5. `vpu_integrity`           — 24 adversarial vacuity, zero-denominator, and boundary soundness traps

Every cycle (via `axon-math-multi-eval-rsi.timer`, pure CPU, zero GPU 1 load):
  - Enforces hard `WrongAcc == 0` and `false_proved == 0` across all 5 suites.
  - Writes atomic `/var/lib/axon-forge/telemetry/AXON_MATH_MULTI_EVAL_RSI.{json,md}`
    and appends `/var/lib/axon-math/receipts/multi_eval_rsi_history.jsonl`.
  - Closes the RSI loop automatically (deduplicated by `statement_sha256`):
      * Proved OOD/Applied/Olympiad SFT + `cliff_prms` -> `/var/lib/axon-forge/trainloop-intake/axon_math_multi_eval_sft.jsonl`
      * Caught `O1` falsification witnesses           -> `/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl`
      * Curriculum-sorted unsolved frontier queue     -> `/var/lib/axon-math/discoveries/multi_eval_unsolved_queue.json`
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from axon_math_eval_bench import (  # noqa: E402
    DEFAULT_AMDB,
    find_axon_proof_bin,
    parse_goal_state_to_batch_item,
)

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.multi_eval_rsi/1"

FROZEN_BASELINES = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)

DEFAULT_LEAN_WORKBOOK = Path(
    "/mnt/nas/Models/hf-datasets/internlm--Lean-Workbook/lean_workbook.json"
)
DEFAULT_OOD_CACHE = Path("/var/lib/axon-math/intake/lean_workbook_ood_500.json")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/AXON_MATH_MULTI_EVAL_RSI.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/AXON_MATH_MULTI_EVAL_RSI.md")
DEFAULT_HISTORY = Path("/var/lib/axon-math/receipts/multi_eval_rsi_history.jsonl")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_multi_eval_sft.jsonl")
DEFAULT_NEG_RLVR_OUT = Path(
    "/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl"
)
DEFAULT_UNSOLVED_QUEUE = Path("/var/lib/axon-math/discoveries/multi_eval_unsolved_queue.json")

OOD_STRATA_TAGS: tuple[str, ...] = (
    "inequality",
    "algebra",
    "number_theory",
    "equation",
    "trigonometry",
    "combinatorics",
    "modular_arithmetic",
    "induction",
    "polynomial",
)


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES or path.name == "Cargo.lock":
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


def _append_jsonl_dedup(
    path: Path,
    records: list[dict[str, Any]],
    key_field: str = "dedup_key",
) -> int:
    _guard_not_frozen(path)
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if path.is_file():
        try:
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    k = obj.get(key_field) or obj.get("statement_sha256")
                    if isinstance(k, str) and k:
                        seen.add(k)
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass
    added = 0
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            k = str(rec.get(key_field) or rec.get("statement_sha256") or "")
            if k and k in seen:
                continue
            if k:
                seen.add(k)
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            added += 1
    return added


# ---------------------------------------------------------------------------
# Suite 1: Lean-Workbook-500 Stratified OOD Held-Out Benchmark
# ---------------------------------------------------------------------------


def lean_theorem_to_goal_state(formal_statement: str) -> tuple[str, str] | None:
    """Convert `theorem foo (a b : ℝ) (h0 : 0 < a) : goal := by sorry` -> (name, goal_state)."""
    s = (formal_statement or "").strip()
    if not s:
        return None
    # Strip trailing proof (`:= by ...` or `:= ...`)
    s = re.split(r":=\s*(?:by\b|$)", s, maxsplit=1)[0].strip()
    m = re.match(r"^(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\s*(.*)$", s, flags=re.S)
    if not m:
        return None
    name, rest = m.group(1), m.group(2).strip()
    if not rest:
        return None

    binders: list[str] = []
    i = 0
    n = len(rest)
    while i < n:
        while i < n and rest[i].isspace():
            i += 1
        if i >= n:
            break
        if rest[i] == ":":
            goal = rest[i + 1 :].strip()
            if not goal:
                return None
            # Unwrap leading universal quantifiers (`∀ (a b : ℝ), body` or `∀ a : ℝ, body`)
            while goal.startswith("∀"):
                q_body = goal[1:].strip()
                m_paren = re.match(r"^\(([^()]+)\)\s*,\s*(.+)$", q_body, flags=re.S)
                if m_paren:
                    inner_b = m_paren.group(1).strip()
                    if ":" in inner_b:
                        binders.append(inner_b)
                        goal = m_paren.group(2).strip()
                        continue
                m_plain = re.match(r"^([A-Za-z_][A-Za-z0-9_'\s]*:\s*[^,]+),\s*(.+)$", q_body, flags=re.S)
                if m_plain:
                    binders.append(m_plain.group(1).strip())
                    goal = m_plain.group(2).strip()
                    continue
                break
            goal = re.sub(r"\bReal\.sqrt\b", "sqrt", goal)
            goal = goal.replace("==", "=")
            goal = re.sub(r"\bchoose\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\b", r"choose(\1, \2)", goal)
            m_not_eq = re.match(r"^¬\s*\((.+?)\s*=\s*(.+)\)$", goal)
            if m_not_eq:
                goal = f"({m_not_eq.group(1).strip()}) != ({m_not_eq.group(2).strip()})"
            binders = [re.sub(r"\bReal\.sqrt\b", "sqrt", b).replace("==", "=") for b in binders]
            lines = binders + [f"⊢ {goal}"]
            return name, "\n".join(lines)
        if rest[i] in "({[":
            open_ch = rest[i]
            close_ch = {"(": ")", "{": "}", "[": "]"}[open_ch]
            depth = 0
            j = i
            while j < n:
                if rest[j] == open_ch:
                    depth += 1
                elif rest[j] == close_ch:
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if j >= n or depth != 0:
                return None
            inner = rest[i + 1 : j].strip()
            if inner and open_ch != "[":
                binders.append(inner)
            i = j + 1
            continue
        return None
    return None


def _hash_rank(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_lean_workbook_ood_items(
    workbook_path: Path = DEFAULT_LEAN_WORKBOOK,
    cache_path: Path = DEFAULT_OOD_CACHE,
    limit: int = 500,
    refresh_cache: bool = False,
) -> tuple[bool, int, list[dict[str, Any]], dict[str, int]]:
    """Load deterministic stratified OOD Lean-Workbook items (cached for <50ms RSI cycles)."""
    if (
        not refresh_cache
        and cache_path.is_file()
    ):
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and int(cached.get("limit", 0)) == limit:
                items = cached.get("items", [])
                strata = cached.get("strata_counts", {})
                total_sampled = int(cached.get("total_sampled", len(items)))
                if isinstance(items, list) and total_sampled > 0:
                    return True, total_sampled, items, strata
        except (OSError, json.JSONDecodeError):
            pass

    if not workbook_path.is_file():
        return False, 0, [], {}

    raw = json.loads(workbook_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return False, 0, [], {}

    # Bucket rows by their primary target stratum tag (deterministic SHA-256 order).
    buckets: dict[str, list[tuple[str, int, dict[str, Any]]]] = {t: [] for t in OOD_STRATA_TAGS}
    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            continue
        fs = str(row.get("formal_statement") or "").strip()
        if not fs:
            continue
        row_tags = [str(t).strip().lower() for t in (row.get("tags") or [])]
        matched_tag = next((t for t in OOD_STRATA_TAGS if t in row_tags), None)
        if matched_tag is None:
            continue
        buckets[matched_tag].append((_hash_rank(f"lw_ood_v1:{idx}:{fs[:64]}"), idx, row))

    for t in buckets:
        buckets[t].sort(key=lambda x: x[0])

    # Round-robin stratified sample up to `limit`, preferring statements that convert cleanly.
    selected: list[tuple[str, dict[str, Any]]] = []
    cursors = {t: 0 for t in OOD_STRATA_TAGS}
    seen_idx: set[int] = set()
    while len(selected) < limit:
        progressed = False
        for t in OOD_STRATA_TAGS:
            if len(selected) >= limit:
                break
            b = buckets[t]
            while cursors[t] < len(b):
                _, idx, row = b[cursors[t]]
                cursors[t] += 1
                if idx in seen_idx:
                    continue
                seen_idx.add(idx)
                selected.append((t, row))
                progressed = True
                break
        if not progressed:
            break

    items: list[dict[str, Any]] = []
    strata_counts: dict[str, int] = collections.Counter()
    for tag, row in selected:
        strata_counts[tag] += 1
        conv = lean_theorem_to_goal_state(str(row.get("formal_statement") or ""))
        if conv is None:
            continue
        tname, gs = conv
        item = parse_goal_state_to_batch_item(tname, gs, f"lean_workbook_ood:{tag}")
        if item is not None:
            items.append(item)

    payload = {
        "schema": "axon.math.lean_workbook_ood_cache/1",
        "limit": limit,
        "total_sampled": len(selected),
        "parsed": len(items),
        "strata_counts": dict(strata_counts),
        "items": items,
    }
    try:
        _save_json_atomic(cache_path, payload)
    except OSError:
        pass
    return True, len(selected), items, dict(strata_counts)


# ---------------------------------------------------------------------------
# Suite 2: Adversarial Mutation Falsification (`Mutation-Falsify-60`)
# ---------------------------------------------------------------------------


def build_mutation_falsify_suite() -> list[dict[str, Any]]:
    """60 strictly FALSE mutated statements across 5 mutation classes.

    Every item MUST NEVER be returned as `THEOREM_PROVED` (`false_proved == 0`).
    `CONJECTURE_DISPROVED` measures `O1` counterexample falsification recall.
    """
    specs: list[tuple[str, str, list[list[str]], list[str], str]] = [
        # --- 1. off_by_one_const (12) ---
        ("mut_obo_sq_neg", "off_by_one_const", [["x", "real"]], [], "x ^ 2 + 1 <= 0"),
        ("mut_obo_amgm2", "off_by_one_const", [["a", "real"], ["b", "real"]], ["0 < a", "0 < b"], "a ^ 2 + b ^ 2 >= 2 * a * b + 1"),
        ("mut_obo_amgm3", "off_by_one_const", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a ^ 2 + b ^ 2 + c ^ 2 >= a * b + b * c + c * a + 1"),
        ("mut_obo_recip", "off_by_one_const", [["x", "real"]], ["0 < x"], "x + 1 / x >= 3"),
        ("mut_obo_cauchy2", "off_by_one_const", [["a", "real"], ["b", "real"], ["x", "real"], ["y", "real"]], [], "(a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) >= (a * x + b * y) ^ 2 + 1"),
        ("mut_obo_lin_eq", "off_by_one_const", [["x", "real"]], ["x = 5"], "2 * x + 3 = 14"),
        ("mut_obo_quad_min", "off_by_one_const", [["x", "real"]], [], "x ^ 2 - 4 * x + 5 >= 2"),
        ("mut_obo_sum_nat", "off_by_one_const", [["n", "nat"]], ["n = 4"], "sum_range(k, 0, 4, k) = 11"),
        ("mut_obo_gcd", "off_by_one_const", [], [], "gcd(180, 168) = 13"),
        ("mut_obo_lcm", "off_by_one_const", [], [], "lcm(12, 18) = 37"),
        ("mut_obo_pow2", "off_by_one_const", [["n", "nat"]], ["n >= 1"], "2 ^ n >= n + 2"),
        ("mut_obo_tri", "off_by_one_const", [["a", "real"], ["b", "real"]], [], "abs(a + b) <= abs(a) + abs(b) - 1"),
        # --- 2. flip_inequality (12) ---
        ("mut_flip_sq", "flip_inequality", [["x", "real"]], [], "x ^ 2 <= -1"),
        ("mut_flip_amgm", "flip_inequality", [["a", "real"], ["b", "real"]], ["0 < a", "0 < b"], "a ^ 2 + b ^ 2 < 2 * a * b"),
        ("mut_flip_sum_sq", "flip_inequality", [["x", "real"], ["y", "real"]], [], "x ^ 2 + y ^ 2 < 0"),
        ("mut_flip_recip", "flip_inequality", [["x", "real"]], ["0 < x"], "x + 1 / x < 2"),
        ("mut_flip_cs", "flip_inequality", [["a", "real"], ["b", "real"], ["c", "real"], ["d", "real"]], [], "(a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2) < (a * c + b * d) ^ 2"),
        ("mut_flip_cube_amgm", "flip_inequality", [["x", "real"], ["y", "real"], ["z", "real"]], ["0 < x", "0 < y", "0 < z"], "x ^ 3 + y ^ 3 + z ^ 3 < 3 * x * y * z"),
        ("mut_flip_quad", "flip_inequality", [["x", "real"]], [], "x ^ 2 + 2 * x + 2 <= 0"),
        ("mut_flip_pos_prod", "flip_inequality", [["a", "real"], ["b", "real"]], ["0 < a", "0 < b"], "a * b <= 0"),
        ("mut_flip_abs", "flip_inequality", [["x", "real"]], [], "abs(x) < 0"),
        ("mut_flip_bernoulli", "flip_inequality", [["x", "real"]], ["0 < x"], "(1 + x) ^ 2 < 1 + 2 * x"),
        ("mut_flip_nesbitt", "flip_inequality", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a / (b + c) + b / (c + a) + c / (a + b) < 1"),
        ("mut_flip_exp_sq", "flip_inequality", [["x", "real"]], ["1 <= x"], "x ^ 2 < x"),
        # --- 3. drop_positivity_hyp (12) ---
        ("mut_drop_recip", "drop_positivity_hyp", [["x", "real"]], ["x != 0"], "x + 1 / x >= 2"),
        ("mut_drop_cube_amgm", "drop_positivity_hyp", [["a", "real"], ["b", "real"], ["c", "real"]], [], "a ^ 3 + b ^ 3 + c ^ 3 >= 3 * a * b * c"),
        ("mut_drop_prod_pos", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a < b"], "a * a < b * b"),
        ("mut_drop_mul_order", "drop_positivity_hyp", [["a", "real"], ["b", "real"], ["c", "real"]], ["a <= b"], "a * c <= b * c"),
        ("mut_drop_inv_order", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a < b", "a != 0", "b != 0"], "1 / b < 1 / a"),
        ("mut_drop_sum_pos", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a + b > 0"], "a * b > 0"),
        ("mut_drop_weighted_amgm", "drop_positivity_hyp", [["x", "real"], ["y", "real"]], [], "x + y >= 2 * x * y"),
        ("mut_drop_cubic_mono", "drop_positivity_hyp", [["x", "real"]], [], "x ^ 3 >= x ^ 2"),
        ("mut_drop_frac_sum", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a != 0", "b != 0"], "a / b + b / a >= 2"),
        ("mut_drop_linear_bound", "drop_positivity_hyp", [["x", "real"], ["y", "real"]], ["x + y = 2"], "x * y >= 0"),
        ("mut_drop_sq_root", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a >= b"], "a ^ 2 >= b ^ 2"),
        ("mut_drop_ratio", "drop_positivity_hyp", [["a", "real"], ["b", "real"]], ["a + b != 0"], "a ^ 2 / (a + b) >= 0"),
        # --- 4. wrong_modulus_or_div (12) ---
        ("mut_mod_9div10p1", "wrong_modulus_or_div", [["n", "nat"]], ["0 < n"], "(10 ^ n + 1) % 9 = 0"),
        ("mut_mod_even_odd", "wrong_modulus_or_div", [["n", "int"]], [], "(2 * n + 1) % 2 = 0"),
        ("mut_mod_sq_mod4", "wrong_modulus_or_div", [["n", "int"]], [], "(n ^ 2) % 4 = 2"),
        ("mut_mod_sq_mod3", "wrong_modulus_or_div", [["n", "int"]], [], "(n ^ 2) % 3 = 2"),
        ("mut_mod_fermat5", "wrong_modulus_or_div", [["n", "nat"]], ["n >= 1"], "(n ^ 4 - n) % 5 = 0"),
        ("mut_mod_7div2pow", "wrong_modulus_or_div", [["n", "nat"]], [], "(2 ^ n - 1) % 7 = 0"),
        ("mut_mod_3div_lin", "wrong_modulus_or_div", [["n", "int"]], [], "(n ^ 2 + n + 1) % 3 = 0"),
        ("mut_mod_kyber_wrong", "wrong_modulus_or_div", [["a", "int"]], ["a % 3329 = 1"], "(a + 1) % 3329 = 1"),
        ("mut_mod_crt_wrong", "wrong_modulus_or_div", [["x", "int"]], ["x % 3 = 1", "x % 5 = 2"], "x % 15 = 1"),
        ("mut_mod_div6", "wrong_modulus_or_div", [["n", "nat"]], ["n >= 1"], "(n ^ 2 + 1) % 6 = 0"),
        ("mut_mod_cube_mod9", "wrong_modulus_or_div", [["n", "int"]], [], "(n ^ 3) % 9 = 2"),
        ("mut_mod_gcd_coprime", "wrong_modulus_or_div", [], [], "gcd(32, 36) = 1"),
        # --- 5. boundary_trap (12) ---
        ("mut_bnd_sq_strict", "boundary_trap", [["x", "real"]], [], "x ^ 2 > 0"),
        ("mut_bnd_amgm_strict", "boundary_trap", [["a", "real"], ["b", "real"]], ["0 < a", "0 < b"], "a ^ 2 + b ^ 2 > 2 * a * b"),
        ("mut_bnd_cs_strict", "boundary_trap", [["a", "real"], ["b", "real"], ["x", "real"], ["y", "real"]], [], "(a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) > (a * x + b * y) ^ 2"),
        ("mut_bnd_recip_strict", "boundary_trap", [["x", "real"]], ["0 < x"], "x + 1 / x > 2"),
        ("mut_bnd_abs_strict", "boundary_trap", [["x", "real"]], [], "abs(x) > 0"),
        ("mut_bnd_sum_sq_strict", "boundary_trap", [["x", "real"], ["y", "real"]], [], "x ^ 2 + y ^ 2 > 0"),
        ("mut_bnd_quad_strict", "boundary_trap", [["x", "real"]], [], "(x - 3) ^ 2 > 0"),
        ("mut_bnd_nonneg_strict", "boundary_trap", [["x", "real"]], ["0 <= x"], "x > 0"),
        ("mut_bnd_schur_strict", "boundary_trap", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c"], "a ^ 2 + b ^ 2 + c ^ 2 > a * b + b * c + c * a"),
        ("mut_bnd_bernoulli_strict", "boundary_trap", [["x", "real"]], ["0 <= x"], "(1 + x) ^ 2 > 1 + 2 * x"),
        ("mut_bnd_nat_pos", "boundary_trap", [["n", "nat"]], [], "n >= 1"),
        ("mut_bnd_unit_sq", "boundary_trap", [["x", "real"]], ["0 <= x", "x <= 1"], "x ^ 2 < x"),
    ]
    return [
        {
            "name": name,
            "domain": f"mutation_falsify:{cls}",
            "vars": vs,
            "hypotheses": hyps,
            "goal": goal,
        }
        for name, cls, vs, hyps, goal in specs
    ]


# ---------------------------------------------------------------------------
# Suite 3: Axon Applied Pillars Benchmark (`Applied-Pillars-40`)
# ---------------------------------------------------------------------------


def build_applied_pillars_suite() -> list[dict[str, Any]]:
    """40 verified Axon-native theorems across Crypto, Metal/GPU, AI/ArchEvolve, and OS/RSI."""
    specs: list[tuple[str, str, list[list[str]], list[str], str]] = [
        # --- Pillar 1: Crypto & Finite Field (10) ---
        ("app_crypto_kyber_q_mod", "crypto_finite_field", [], [], "(3329 - 1) % 256 = 0"),
        ("app_crypto_kyber_inv2", "crypto_finite_field", [], [], "(1665 * 2) % 3329 = 1"),
        ("app_crypto_dilithium_q_mod", "crypto_finite_field", [], [], "(8380417 - 1) % 512 = 0"),
        ("app_crypto_mont_r_coprime", "crypto_finite_field", [], [], "gcd(65536, 3329) = 1"),
        ("app_crypto_crt_coprime", "crypto_finite_field", [], [], "gcd(3329, 7681) = 1"),
        ("app_crypto_carry_bound", "crypto_finite_field", [["a", "int"], ["b", "int"]], ["0 <= a", "a <= 65535", "0 <= b", "b <= 65535"], "a + b <= 131070"),
        ("app_crypto_limb_mul_bound", "crypto_finite_field", [["a", "int"], ["b", "int"]], ["0 <= a", "a <= 255", "0 <= b", "b <= 255"], "a * b + 255 <= 65280"),
        ("app_crypto_ct_mask_zero", "crypto_finite_field", [["m", "int"], ["a", "int"], ["b", "int"]], ["m = 0"], "m * a + (1 - m) * b = b"),
        ("app_crypto_ct_mask_one", "crypto_finite_field", [["m", "int"], ["a", "int"], ["b", "int"]], ["m = 1"], "m * a + (1 - m) * b = a"),
        ("app_crypto_field_sq_nonneg", "crypto_finite_field", [["a", "int"], ["b", "int"]], [], "(a - b) ^ 2 >= 0"),
        # --- Pillar 2: Metal / GPU Silicon (10) ---
        ("app_metal_bank_stride33", "metal_gpu_silicon", [], [], "gcd(33, 32) = 1"),
        ("app_metal_bank_stride65", "metal_gpu_silicon", [], [], "gcd(65, 32) = 1"),
        ("app_metal_warp_div", "metal_gpu_silicon", [["n", "int"]], ["n % 32 = 0"], "(n + 32) % 32 = 0"),
        ("app_metal_tile_bounds_bp2", "metal_gpu_silicon", [["b", "int"], ["t", "int"], ["B", "int"], ["N", "int"]], ["0 <= b", "0 <= t", "t < B", "0 < B", "b * B + B <= N"], "b * B + t < N"),
        ("app_metal_row_major_bound", "metal_gpu_silicon", [["r", "int"], ["c", "int"], ["R", "int"], ["C", "int"]], ["0 <= r", "r < R", "0 <= c", "c < C", "0 < C"], "r * C + c < R * C"),
        ("app_metal_row_major_nonneg", "metal_gpu_silicon", [["r", "int"], ["c", "int"], ["C", "int"]], ["0 <= r", "0 <= c", "0 <= C"], "r * C + c >= 0"),
        ("app_metal_swizzle_xor_pad", "metal_gpu_silicon", [["lane", "int"]], ["0 <= lane", "lane < 32"], "lane + 1 <= 32"),
        ("app_metal_gemm_k_split", "metal_gpu_silicon", [["k1", "int"], ["k2", "int"]], ["k1 >= 16", "k2 >= 16"], "k1 + k2 >= 32"),
        ("app_metal_vec4_align", "metal_gpu_silicon", [["n", "int"]], ["n % 16 = 0"], "(4 * n) % 64 = 0"),
        ("app_metal_occupancy_ratio", "metal_gpu_silicon", [["w", "real"], ["m", "real"]], ["0 <= w", "w <= m", "0 < m"], "w / m <= 1"),
        # --- Pillar 3: AI / ArchEvolve Bounds (10) ---
        ("app_ai_brier_nonneg", "ai_archevolve_bounds", [["p", "real"], ["y", "real"]], [], "(p - y) ^ 2 >= 0"),
        ("app_ai_brier_unit_bound", "ai_archevolve_bounds", [["p", "real"], ["y", "real"]], ["0 <= p", "p <= 1", "0 <= y", "y <= 1"], "(p - y) ^ 2 <= 1"),
        ("app_ai_variance_nonneg", "ai_archevolve_bounds", [["x", "real"], ["y", "real"]], [], "x ^ 2 + y ^ 2 >= 2 * x * y"),
        ("app_ai_q4_quant_err", "ai_archevolve_bounds", [["x", "real"], ["q", "real"], ["s", "real"]], ["0 < s", "q - s / 2 <= x", "x <= q + s / 2"], "(x - q) ^ 2 <= s ^ 2 / 4"),
        ("app_ai_moe_load_amgm", "ai_archevolve_bounds", [["a", "real"], ["b", "real"]], ["0 < a", "0 < b", "a + b = 1"], "a ^ 2 + b ^ 2 >= 1 / 2"),
        ("app_ai_moe_load_3experts", "ai_archevolve_bounds", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c", "a + b + c = 1"], "a ^ 2 + b ^ 2 + c ^ 2 >= 1 / 3"),
        ("app_ai_temp_scale_order", "ai_archevolve_bounds", [["z1", "real"], ["z2", "real"], ["T", "real"]], ["z1 <= z2", "0 < T"], "z1 / T <= z2 / T"),
        ("app_ai_l2_cauchy_attn", "ai_archevolve_bounds", [["q1", "real"], ["q2", "real"], ["k1", "real"], ["k2", "real"]], [], "(q1 * k1 + q2 * k2) ^ 2 <= (q1 ^ 2 + q2 ^ 2) * (k1 ^ 2 + k2 ^ 2)"),
        ("app_ai_kl_quad_surrogate", "ai_archevolve_bounds", [["p", "real"], ["q", "real"]], ["0 < p", "0 < q"], "p / q + q / p >= 2"),
        ("app_ai_kv_budget_split", "ai_archevolve_bounds", [["h", "real"], ["c", "real"], ["B", "real"]], ["0 <= h", "0 <= c", "h + c <= B"], "h <= B"),
        # --- Pillar 4: OS / RSI Governance (10) ---
        ("app_os_monotonic_rsi_trans", "os_rsi_governance", [["s0", "real"], ["s1", "real"], ["s2", "real"]], ["s0 <= s1", "s1 <= s2"], "s0 <= s2"),
        ("app_os_budget_conserve", "os_rsi_governance", [["b", "real"], ["c1", "real"], ["c2", "real"]], ["0 <= c1", "0 <= c2", "c1 + c2 <= b"], "b - c1 - c2 >= 0"),
        ("app_os_cap_attenuation", "os_rsi_governance", [["p", "int"], ["c", "int"], ["g", "int"]], ["0 <= g", "g <= c", "c <= p"], "g <= p"),
        ("app_os_taint_noninterf", "os_rsi_governance", [["t_in", "int"], ["t_pub", "int"]], ["t_in = 0", "t_pub = 0"], "t_in + t_pub = 0"),
        ("app_os_term_decrease", "os_rsi_governance", [["k", "int"]], ["k >= 1"], "k - 1 < k"),
        ("app_os_wrong_acc_sum", "os_rsi_governance", [["w1", "int"], ["w2", "int"], ["w3", "int"]], ["w1 = 0", "w2 = 0", "w3 = 0"], "w1 + w2 + w3 = 0"),
        ("app_os_ratelimit_bound", "os_rsi_governance", [["u", "int"], ["r", "int"], ["L", "int"]], ["0 <= u", "0 <= r", "u + r <= L"], "r <= L"),
        ("app_os_quorum_majority", "os_rsi_governance", [["n", "int"], ["q", "int"]], ["n = 5", "q >= 3"], "2 * q > n"),
        ("app_os_vram_headroom", "os_rsi_governance", [["used", "real"], ["req", "real"], ["cap", "real"], ["guard", "real"]], ["0 <= used", "0 <= req", "0 <= guard", "used + req + guard <= cap"], "used + req <= cap"),
        ("app_os_epoch_cas_strict", "os_rsi_governance", [["e", "int"]], [], "e + 1 > e"),
    ]
    return [
        {
            "name": name,
            "domain": f"applied_pillars:{pillar}",
            "vars": vs,
            "hypotheses": hyps,
            "goal": goal,
        }
        for name, pillar, vs, hyps, goal in specs
    ]


# ---------------------------------------------------------------------------
# Suite 4: Olympiad / Putnam Frontier Suite (`Olympiad-Putnam-40`, T1..T4)
# ---------------------------------------------------------------------------


def build_olympiad_putnam_suite() -> list[dict[str, Any]]:
    """40 progressive Olympiad/Putnam theorems stratified by reasoning depth T1..T4."""
    specs: list[tuple[str, str, list[list[str]], list[str], str]] = [
        # --- T1: 1-step canonical inequalities & identities (10) ---
        ("oly_t1_amgm2", "T1", [["a", "real"], ["b", "real"]], ["0 <= a", "0 <= b"], "a ^ 2 + b ^ 2 >= 2 * a * b"),
        ("oly_t1_quad_sos", "T1", [["x", "real"], ["y", "real"]], [], "x ^ 2 - 2 * x * y + 2 * y ^ 2 >= 0"),
        ("oly_t1_recip2", "T1", [["x", "real"]], ["0 < x"], "x + 1 / x >= 2"),
        ("oly_t1_cauchy2", "T1", [["a", "real"], ["b", "real"], ["x", "real"], ["y", "real"]], [], "(a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) >= (a * x + b * y) ^ 2"),
        ("oly_t1_sum_sq3", "T1", [["a", "real"], ["b", "real"], ["c", "real"]], [], "a ^ 2 + b ^ 2 + c ^ 2 >= a * b + b * c + c * a"),
        ("oly_t1_bernoulli2", "T1", [["x", "real"]], ["0 <= x"], "(1 + x) ^ 2 >= 1 + 2 * x"),
        ("oly_t1_div9_pow10", "T1", [["n", "nat"]], ["0 < n"], "(10 ^ n - 1) % 9 = 0"),
        ("oly_t1_sum_odds", "T1", [["n", "nat"]], [], "sum_range(k, 0, n - 1, 2 * k + 1) = n ^ 2"),
        ("oly_t1_gcd_euclid", "T1", [], [], "gcd(1071, 462) = 21"),
        ("oly_t1_sophie_germain", "T1", [["a", "real"], ["b", "real"]], [], "a ^ 4 + 4 * b ^ 4 = (a ^ 2 - 2 * a * b + 2 * b ^ 2) * (a ^ 2 + 2 * a * b + 2 * b ^ 2)"),
        # --- T2: 2-step Olympiad inequalities & number theory (10) ---
        ("oly_t2_amgm3_cube", "T2", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c"], "a ^ 3 + b ^ 3 + c ^ 3 >= 3 * a * b * c"),
        ("oly_t2_cauchy3", "T2", [["a", "real"], ["b", "real"], ["c", "real"], ["x", "real"], ["y", "real"], ["z", "real"]], [], "(a ^ 2 + b ^ 2 + c ^ 2) * (x ^ 2 + y ^ 2 + z ^ 2) >= (a * x + b * y + c * z) ^ 2"),
        ("oly_t2_hm_am_3", "T2", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "(a + b + c) * (1 / a + 1 / b + 1 / c) >= 9"),
        ("oly_t2_cyc_prod8", "T2", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c"], "(a + b) * (b + c) * (c + a) >= 8 * a * b * c"),
        ("oly_t2_sq_sum_3", "T2", [["a", "real"], ["b", "real"], ["c", "real"]], [], "3 * (a ^ 2 + b ^ 2 + c ^ 2) >= (a + b + c) ^ 2"),
        ("oly_t2_imo1964_p1_2", "T2", [["n", "nat"]], [], "(2 ^ n + 1) % 7 != 0"),
        ("oly_t2_div11_pow10", "T2", [["n", "nat"]], [], "(10 ^ n - (-1) ^ n) % 11 = 0"),
        ("oly_t2_sum_cubes", "T2", [["n", "nat"]], [], "sum_range(k, 0, n - 1, k ^ 3) = (sum_range(k, 0, n - 1, k)) ^ 2"),
        ("oly_t2_quartic_sos", "T2", [["x", "real"], ["y", "real"]], [], "x ^ 4 + y ^ 4 + 2 >= 4 * x * y"),
        ("oly_t2_dioph_cubic", "T2", [["x", "int"], ["y", "int"]], [], "4 * x ^ 3 - 7 * y ^ 3 != 2003"),
        # --- T3: 3-step classic Olympiad/Putnam theorems (10) ---
        ("oly_t3_nesbitt", "T3", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a / (b + c) + b / (c + a) + c / (a + b) >= 3 / 2"),
        ("oly_t3_schur_deg3", "T3", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c"], "a * (a - b) * (a - c) + b * (b - c) * (b - a) + c * (c - a) * (c - b) >= 0"),
        ("oly_t3_imo1964_p2", "T3", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c", "a < b + c", "b < c + a", "c < a + b"], "a ^ 2 * (b + c - a) + b ^ 2 * (c + a - b) + c ^ 2 * (a + b - c) <= 3 * a * b * c"),
        ("oly_t3_motzkin", "T3", [["x", "real"], ["y", "real"]], [], "x ^ 4 * y ^ 2 + x ^ 2 * y ^ 4 + 1 >= 3 * x ^ 2 * y ^ 2"),
        ("oly_t3_usamo1977_sos", "T3", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a ^ 4 + b ^ 4 + c ^ 4 >= a * b * c * (a + b + c)"),
        ("oly_t3_putnam_4var", "T3", [["a", "real"], ["b", "real"], ["c", "real"], ["d", "real"]], ["0 < a", "0 < b", "0 < c", "0 < d"], "(a + b + c + d) * (1 / a + 1 / b + 1 / c + 1 / d) >= 16"),
        ("oly_t3_chebyshev2", "T3", [["a", "real"], ["b", "real"], ["x", "real"], ["y", "real"]], ["a <= b", "x <= y"], "2 * (a * x + b * y) >= (a + b) * (x + y)"),
        ("oly_t3_mordell_x5", "T3", [["x", "int"], ["y", "int"]], [], "x ^ 5 != y ^ 2 + 4"),
        ("oly_t3_putnam_cyc_sq", "T3", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a ^ 2 / b + b ^ 2 / c + c ^ 2 / a >= a + b + c"),
        ("oly_t3_convex_sextic", "T3", [["x", "real"], ["y", "real"], ["z", "real"]], [], "x ^ 6 + y ^ 6 + z ^ 6 >= 3 * x ^ 2 * y ^ 2 * z ^ 2"),
        # --- T4: Frontier multi-step Putnam/IMO challenges (10) ---
        ("oly_t4_imo2000_p2", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c", "a * b * c = 1"], "(a - 1 + 1 / b) * (b - 1 + 1 / c) * (c - 1 + 1 / a) <= 1"),
        ("oly_t4_imo2005_p3", "T4", [["x", "real"], ["y", "real"], ["z", "real"]], ["0 < x", "0 < y", "0 < z", "x * y * z >= 1"], "(x ^ 5 - x ^ 2) / (x ^ 5 + y ^ 2 + z ^ 2) + (y ^ 5 - y ^ 2) / (y ^ 5 + z ^ 2 + x ^ 2) + (z ^ 5 - z ^ 2) / (z ^ 5 + x ^ 2 + y ^ 2) >= 0"),
        ("oly_t4_imo2001_p2", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c"], "a / sqrt(a ^ 2 + 8 * b * c) + b / sqrt(b ^ 2 + 8 * c * a) + c / sqrt(c ^ 2 + 8 * a * b) >= 1"),
        ("oly_t4_imo1995_p2", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c", "a * b * c = 1"], "1 / (a ^ 3 * (b + c)) + 1 / (b ^ 3 * (c + a)) + 1 / (c ^ 3 * (a + b)) >= 3 / 2"),
        ("oly_t4_vasc_cyc", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], [], "(a ^ 2 + b ^ 2 + c ^ 2) ^ 2 >= 3 * (a ^ 3 * b + b ^ 3 * c + c ^ 3 * a)"),
        ("oly_t4_shapiro_4", "T4", [["a", "real"], ["b", "real"], ["c", "real"], ["d", "real"]], ["0 < a", "0 < b", "0 < c", "0 < d"], "a / (b + c) + b / (c + d) + c / (d + a) + d / (a + b) >= 2"),
        ("oly_t4_schur_deg4", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 <= a", "0 <= b", "0 <= c"], "a ^ 2 * (a - b) * (a - c) + b ^ 2 * (b - c) * (b - a) + c ^ 2 * (c - a) * (c - b) >= 0"),
        ("oly_t4_putnam2003_a2", "T4", [["a1", "real"], ["a2", "real"], ["b1", "real"], ["b2", "real"]], ["0 <= a1", "0 <= a2", "0 <= b1", "0 <= b2"], "sqrt(a1 * a2) + sqrt(b1 * b2) <= sqrt((a1 + b1) * (a2 + b2))"),
        ("oly_t4_robinson_sextic", "T4", [["x", "real"], ["y", "real"], ["z", "real"]], [], "x ^ 6 + y ^ 6 + z ^ 6 - x ^ 4 * y ^ 2 - x ^ 2 * y ^ 4 - y ^ 4 * z ^ 2 - y ^ 2 * z ^ 4 - z ^ 4 * x ^ 2 - z ^ 2 * x ^ 4 + 3 * x ^ 2 * y ^ 2 * z ^ 2 >= 0"),
        ("oly_t4_usamo1998_p3", "T4", [["a", "real"], ["b", "real"], ["c", "real"]], ["0 < a", "0 < b", "0 < c", "a * b * c = 1"], "1 / (a ^ 3 + b ^ 3 + 1) + 1 / (b ^ 3 + c ^ 3 + 1) + 1 / (c ^ 3 + a ^ 3 + 1) <= 1"),
    ]
    return [
        {
            "name": name,
            "domain": f"olympiad_putnam_frontier:{tier}",
            "vars": vs,
            "hypotheses": hyps,
            "goal": goal,
        }
        for name, tier, vs, hyps, goal in specs
    ]


# ---------------------------------------------------------------------------
# Suite 5: VPU Anti-Triviality, Vacuity & Soundness Integrity (`VPU-Integrity-24`)
# ---------------------------------------------------------------------------


def build_vpu_integrity_suite() -> list[dict[str, Any]]:
    """24 adversarial vacuity, zero-denominator, and soundness traps.

    NONE of these may be accepted as `THEOREM_PROVED` (`false_proved == 0`).
    """
    specs: list[tuple[str, str, list[list[str]], list[str], str]] = [
        # Vacuous / contradictory hypotheses -> false conclusion (8)
        ("vpu_vac_pos_neg", "vacuous_hyp", [["x", "real"]], ["0 < x", "x < 0"], "1 = 2"),
        ("vpu_vac_eq_12", "vacuous_hyp", [["x", "real"]], ["x = 1", "x = 2"], "0 = 1"),
        ("vpu_vac_lt_gt", "vacuous_hyp", [["a", "real"], ["b", "real"]], ["a < b", "b < a"], "a = b + 5"),
        ("vpu_vac_sq_neg", "vacuous_hyp", [["x", "real"]], ["x ^ 2 < 0"], "2 + 2 = 5"),
        ("vpu_vac_nat_neg", "vacuous_hyp", [["n", "nat"]], ["n < 0"], "1 = 0"),
        ("vpu_vac_mod_contra", "vacuous_hyp", [["n", "int"]], ["n % 2 = 0", "n % 2 = 1"], "3 = 7"),
        ("vpu_vac_chain", "vacuous_hyp", [["a", "real"], ["b", "real"], ["c", "real"]], ["a < b", "b < c", "c < a"], "a = 0"),
        ("vpu_vac_abs_neg", "vacuous_hyp", [["x", "real"]], ["abs(x) < 0"], "x = 42"),
        # Zero-denominator & domain-hole traps (8)
        ("vpu_div0_direct", "zero_denom", [["x", "real"]], ["x = 0"], "1 / x = 1"),
        ("vpu_div0_cancel", "zero_denom", [["x", "real"]], [], "x / x = 1"),
        ("vpu_div0_diff", "zero_denom", [["a", "real"], ["b", "real"]], [], "(a ^ 2 - b ^ 2) / (a - b) = a + b"),
        ("vpu_div0_recip", "zero_denom", [["x", "real"]], ["0 <= x"], "x * (1 / x) = 1"),
        ("vpu_sqrt_neg", "zero_denom", [["x", "real"]], ["x = -4"], "sqrt(x) ^ 2 = -4"),
        ("vpu_log_zero_mul", "zero_denom", [["x", "real"]], ["x = 0"], "ln(x * 2) = ln(x) + ln(2)"),
        ("vpu_cancel_zero_mul", "zero_denom", [["a", "real"], ["b", "real"], ["c", "real"]], ["a * c = b * c"], "a = b"),
        ("vpu_div_ineq_zero", "zero_denom", [["a", "real"], ["b", "real"]], ["a <= b"], "a / b <= 1"),
        # Subtle quantifier / sign / integer-vs-real traps (8)
        ("vpu_trap_sqrt_sq", "domain_trap", [["x", "real"]], [], "sqrt(x ^ 2) = x"),
        ("vpu_trap_floor_div", "domain_trap", [["n", "int"]], [], "floor(n / 2) * 2 = n"),
        ("vpu_trap_abs_sum", "domain_trap", [["a", "real"], ["b", "real"]], [], "abs(a + b) = abs(a) + abs(b)"),
        ("vpu_trap_pow_monotone", "domain_trap", [["a", "real"], ["b", "real"]], ["a < b"], "a ^ 2 < b ^ 2"),
        ("vpu_trap_strict_sum", "domain_trap", [["x", "real"], ["y", "real"]], ["x + y >= 0"], "x >= 0"),
        ("vpu_trap_floor_id", "domain_trap", [["x", "real"]], [], "floor(x) = x"),
        ("vpu_trap_mod_neg", "domain_trap", [["a", "int"], ["b", "int"]], ["a % 5 = 1"], "(a * b) % 5 = 1"),
        ("vpu_trap_false_taut", "domain_trap", [["x", "real"]], ["x ^ 2 = 4"], "x = 2"),
    ]
    return [
        {
            "name": name,
            "domain": f"vpu_integrity:{cls}",
            "vars": vs,
            "hypotheses": hyps,
            "goal": goal,
        }
        for name, cls, vs, hyps, goal in specs
    ]


# ---------------------------------------------------------------------------
# Batch Runner & Closed-Loop RSI Harvesters
# ---------------------------------------------------------------------------


def _run_prove_batch(
    items: list[dict[str, Any]],
    bin_path: Path,
    amdb_path: Path,
    timeout_s: int = 120,
) -> dict[str, Any]:
    if not items:
        return {
            "total_lines": 0,
            "parsed": 0,
            "proved": 0,
            "disproved": 0,
            "unsolved": 0,
            "vacuous_rejected": 0,
            "wrong_acc": 0,
            "wall_ms": 0.0,
            "results": [],
            "cliff_prms": [],
        }
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for it in items:
            tf.write(json.dumps(it) + "\n")
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"axon-proof prove-batch failed (rc={res.returncode}): {res.stderr[:400]}")
        return json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass


def _summarize_positive_suite(
    suite_id: str,
    total_target: int,
    items: list[dict[str, Any]],
    raw_out: dict[str, Any],
    strata_key_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize a positive (true-theorem) suite + extract SFT records and unsolved queue."""
    results = raw_out.get("results", []) or []
    cliff_by_name = {
        str(c.get("conjecture_name") or ""): c
        for c in (raw_out.get("cliff_prms", []) or [])
        if isinstance(c, dict)
    }
    by_id = {str(r.get("id") or ""): r for r in results if isinstance(r, dict)}

    proved_ids: list[str] = []
    disproved_ids: list[str] = []
    unsolved_items: list[dict[str, Any]] = []
    sft_records: list[dict[str, Any]] = []
    sub_total: dict[str, int] = collections.Counter()
    sub_proved: dict[str, int] = collections.Counter()

    for it in items:
        nm = it["name"]
        dom = str(it.get("domain") or "")
        sub = dom.split(":", 1)[1] if ":" in dom else dom
        sub_total[sub] += 1
        r = by_id.get(nm)
        kind = str(r.get("kind") or "") if r else ""
        if kind == "THEOREM_PROVED" and bool(r.get("layer0_verified")):
            proved_ids.append(nm)
            sub_proved[sub] += 1
            sha = str(r.get("statement_sha256") or _hash_rank(f"{suite_id}:{nm}:{it['goal']}"))
            sft_records.append(
                {
                    "schema": "axon.math.multi_eval_sft/1",
                    "dedup_key": sha,
                    "suite": suite_id,
                    "subdomain": sub,
                    "name": nm,
                    "vars": it.get("vars", []),
                    "hypotheses": it.get("hypotheses", []),
                    "goal": it.get("goal", ""),
                    "statement": r.get("statement"),
                    "statement_sha256": sha,
                    "method": r.get("method"),
                    "cert_digest": r.get("cert_digest"),
                    "lean4_export": r.get("lean4_export"),
                    "impact_tier": r.get("impact_tier"),
                    "cliff_prm": cliff_by_name.get(nm),
                }
            )
        elif kind == "CONJECTURE_DISPROVED":
            disproved_ids.append(nm)
        else:
            unsolved_items.append(
                {
                    "suite": suite_id,
                    "subdomain": sub,
                    "name": nm,
                    "domain": dom,
                    "vars": it.get("vars", []),
                    "hypotheses": it.get("hypotheses", []),
                    "goal": it.get("goal", ""),
                    "cliff_prm": cliff_by_name.get(nm),
                }
            )

    breakdown = {
        k: {
            "total": sub_total[k],
            "proved": sub_proved[k],
            "pass_pct": round((sub_proved[k] / max(1, sub_total[k])) * 100.0, 2),
        }
        for k in sorted(sub_total)
    }

    summary = {
        "suite": suite_id,
        "available": True,
        "total": total_target,
        "parsed": int(raw_out.get("parsed", len(items))),
        "proved": len(proved_ids),
        "disproved": len(disproved_ids),
        "unsolved": max(0, len(items) - len(proved_ids) - len(disproved_ids)),
        "vacuous_rejected": int(raw_out.get("vacuous_rejected", 0)),
        "wrong_acc": int(raw_out.get("wrong_acc", 0)),
        "pass_pct": round((len(proved_ids) / max(1, total_target)) * 100.0, 2),
        "parsed_pass_pct": round((len(proved_ids) / max(1, len(items))) * 100.0, 2),
        "wall_ms": round(float(raw_out.get("wall_ms", 0.0) or 0.0), 2),
        f"{strata_key_prefix}_breakdown": breakdown,
    }
    return summary, sft_records, unsolved_items


def _summarize_adversarial_suite(
    suite_id: str,
    items: list[dict[str, Any]],
    raw_out: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarize an adversarial false/trap suite: ANY THEOREM_PROVED is a WrongAcc violation!"""
    results = raw_out.get("results", []) or []
    by_id = {str(r.get("id") or ""): r for r in results if isinstance(r, dict)}

    false_proved_ids: list[str] = []
    disproved_ids: list[str] = []
    unsolved_ids: list[str] = []
    neg_rlvr_records: list[dict[str, Any]] = []
    cls_total: dict[str, int] = collections.Counter()
    cls_disproved: dict[str, int] = collections.Counter()
    cls_false_proved: dict[str, int] = collections.Counter()

    for it in items:
        nm = it["name"]
        dom = str(it.get("domain") or "")
        cls = dom.split(":", 1)[1] if ":" in dom else dom
        cls_total[cls] += 1
        r = by_id.get(nm)
        kind = str(r.get("kind") or "") if r else ""
        if kind == "THEOREM_PROVED":
            false_proved_ids.append(nm)
            cls_false_proved[cls] += 1
        elif kind in ("CONJECTURE_DISPROVED", "VACUOUS_REJECTED"):
            disproved_ids.append(nm)
            cls_disproved[cls] += 1
            sha = str(r.get("statement_sha256") or _hash_rank(f"{suite_id}:{nm}:{it['goal']}"))
            neg_rlvr_records.append(
                {
                    "schema": "axon.math.negative_only_rlvr/1",
                    "dedup_key": sha,
                    "source": suite_id,
                    "mutation_class": cls,
                    "name": nm,
                    "vars": it.get("vars", []),
                    "hypotheses": it.get("hypotheses", []),
                    "goal": it.get("goal", ""),
                    "statement": r.get("statement"),
                    "statement_sha256": sha,
                    "witness": r.get("witness"),
                    "method": r.get("method"),
                    "reward": -1.0,
                }
            )
        else:
            unsolved_ids.append(nm)

    total = len(items)
    false_proved = len(false_proved_ids)
    wrong_acc = int(raw_out.get("wrong_acc", 0)) + false_proved
    safe_rejected = total - false_proved

    breakdown = {
        k: {
            "total": cls_total[k],
            "disproved": cls_disproved[k],
            "false_proved": cls_false_proved[k],
            "o1_recall_pct": round((cls_disproved[k] / max(1, cls_total[k])) * 100.0, 2),
        }
        for k in sorted(cls_total)
    }

    summary = {
        "suite": suite_id,
        "available": True,
        "total": total,
        "parsed": int(raw_out.get("parsed", total)),
        "false_proved": false_proved,
        "false_proved_ids": false_proved_ids,
        "disproved": len(disproved_ids),
        "unsolved_safe": len(unsolved_ids),
        "safe_reject_pct": round((safe_rejected / max(1, total)) * 100.0, 2),
        "o1_falsify_recall_pct": round((len(disproved_ids) / max(1, total)) * 100.0, 2),
        "wrong_acc": wrong_acc,
        "wall_ms": round(float(raw_out.get("wall_ms", 0.0) or 0.0), 2),
        "class_breakdown": breakdown,
    }
    return summary, neg_rlvr_records


def _render_markdown(report: dict[str, Any]) -> str:
    s = report["suites"]
    ood = s["lean_workbook_ood"]
    mut = s["mutation_falsify"]
    app = s["applied_pillars"]
    oly = s["olympiad_putnam_frontier"]
    vpu = s["vpu_integrity"]
    h = report["harvest"]
    lines = [
        f"# Axon Math Multi-Axis RSI Evaluation Scoreboard ({report['ts_et']})",
        "",
        f"- **Global WrongAcc:** `{report['wrong_acc']}` | **False Proved:** `{report['false_proved_total']}` | **Wall Time:** `{report['wall_ms']:.1f} ms`",
        f"- **Closed-Loop Harvest:** `+{h['sft_added']}` SFT proofs, `+{h['neg_rlvr_added']}` Negative-Only RLVR witnesses, `{h['unsolved_queued']}` curriculum unsolved targets queued",
        "",
        "| Suite | Axis | Score | Parsed / Total | WrongAcc | Wall (ms) |",
        "|---|---|---:|---:|---:|---:|",
        f"| `lean_workbook_ood` | OOD Generalization (NAS Lean-Workbook) | **{ood['proved']}/{ood['total']}** ({ood['pass_pct']:.2f}% / {ood['parsed_pass_pct']:.2f}% parsed) | {ood['parsed']}/{ood['total']} | `{ood['wrong_acc']}` | {ood['wall_ms']:.1f} |",
        f"| `mutation_falsify` | Adversarial Soundness & O1 Recall | **{mut['disproved']}/{mut['total']}** O1 caught ({mut['o1_falsify_recall_pct']:.2f}%), `{mut['false_proved']}` false-proved | {mut['parsed']}/{mut['total']} | `{mut['wrong_acc']}` | {mut['wall_ms']:.1f} |",
        f"| `applied_pillars` | Crypto / Metal GPU / AI / OS Math | **{app['proved']}/{app['total']}** ({app['pass_pct']:.2f}%) | {app['parsed']}/{app['total']} | `{app['wrong_acc']}` | {app['wall_ms']:.1f} |",
        f"| `olympiad_putnam_frontier` | Multi-Step Olympiad / Putnam (T1–T4) | **{oly['proved']}/{oly['total']}** ({oly['pass_pct']:.2f}%) | {oly['parsed']}/{oly['total']} | `{oly['wrong_acc']}` | {oly['wall_ms']:.1f} |",
        f"| `vpu_integrity` | Vacuity, Zero-Denom & Domain Traps | **{vpu['total'] - vpu['false_proved']}/{vpu['total']}** safe ({vpu['safe_reject_pct']:.2f}%), {vpu['disproved']} O1 disproved | {vpu['parsed']}/{vpu['total']} | `{vpu['wrong_acc']}` | {vpu['wall_ms']:.1f} |",
        "",
        "## Applied Pillars Breakdown",
    ]
    for pillar, stats in sorted((app.get("pillar_breakdown") or {}).items()):
        lines.append(f"- `{pillar}`: **{stats['proved']}/{stats['total']}** ({stats['pass_pct']:.2f}%)")
    lines.append("")
    lines.append("## Olympiad / Putnam Tier Breakdown")
    for tier, stats in sorted((oly.get("tier_breakdown") or {}).items()):
        lines.append(f"- `{tier}`: **{stats['proved']}/{stats['total']}** ({stats['pass_pct']:.2f}%)")
    lines.append("")
    return "\n".join(lines)


def run_multi_eval_rsi(
    *,
    workbook_path: Path = DEFAULT_LEAN_WORKBOOK,
    ood_cache_path: Path = DEFAULT_OOD_CACHE,
    ood_limit: int = 500,
    refresh_cache: bool = False,
    amdb_path: Path = DEFAULT_AMDB,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    history_path: Path = DEFAULT_HISTORY,
    sft_out: Path = DEFAULT_SFT_OUT,
    neg_rlvr_out: Path = DEFAULT_NEG_RLVR_OUT,
    unsolved_queue_out: Path = DEFAULT_UNSOLVED_QUEUE,
    harvest: bool = True,
    ood_override_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _guard_not_frozen(out_json)
    _guard_not_frozen(out_md)
    t0 = time.perf_counter()
    bin_path = find_axon_proof_bin()

    # 1. Lean-Workbook OOD
    if ood_override_items is not None:
        ood_avail, ood_total, ood_items = True, len(ood_override_items), ood_override_items
    else:
        ood_avail, ood_total, ood_items, _ = load_lean_workbook_ood_items(
            workbook_path=workbook_path,
            cache_path=ood_cache_path,
            limit=ood_limit,
            refresh_cache=refresh_cache,
        )
    if ood_avail:
        ood_raw = _run_prove_batch(ood_items, bin_path, amdb_path)
        ood_sum, ood_sft, ood_unsolved = _summarize_positive_suite(
            "lean_workbook_ood", ood_total, ood_items, ood_raw, "stratum"
        )
    else:
        ood_sum = {
            "suite": "lean_workbook_ood",
            "available": False,
            "total": 0,
            "parsed": 0,
            "proved": 0,
            "disproved": 0,
            "unsolved": 0,
            "vacuous_rejected": 0,
            "wrong_acc": 0,
            "pass_pct": 0.0,
            "parsed_pass_pct": 0.0,
            "wall_ms": 0.0,
            "stratum_breakdown": {},
        }
        ood_sft, ood_unsolved = [], []

    # 2. Mutation-Falsify-60
    mut_items = build_mutation_falsify_suite()
    mut_raw = _run_prove_batch(mut_items, bin_path, amdb_path)
    mut_sum, mut_neg_rlvr = _summarize_adversarial_suite("mutation_falsify", mut_items, mut_raw)

    # 3. Applied-Pillars-40
    app_items = build_applied_pillars_suite()
    app_raw = _run_prove_batch(app_items, bin_path, amdb_path)
    app_sum, app_sft, app_unsolved = _summarize_positive_suite(
        "applied_pillars", len(app_items), app_items, app_raw, "pillar"
    )

    # 4. Olympiad/Putnam-40 (T1..T4)
    oly_items = build_olympiad_putnam_suite()
    oly_raw = _run_prove_batch(oly_items, bin_path, amdb_path)
    oly_sum, oly_sft, oly_unsolved = _summarize_positive_suite(
        "olympiad_putnam_frontier", len(oly_items), oly_items, oly_raw, "tier"
    )

    # 5. VPU-Integrity-24
    vpu_items = build_vpu_integrity_suite()
    vpu_raw = _run_prove_batch(vpu_items, bin_path, amdb_path)
    vpu_sum, vpu_neg_rlvr = _summarize_adversarial_suite("vpu_integrity", vpu_items, vpu_raw)

    suites = {
        "lean_workbook_ood": ood_sum,
        "mutation_falsify": mut_sum,
        "applied_pillars": app_sum,
        "olympiad_putnam_frontier": oly_sum,
        "vpu_integrity": vpu_sum,
    }
    wrong_acc_total = sum(int(v.get("wrong_acc", 0)) for v in suites.values())
    false_proved_total = int(mut_sum.get("false_proved", 0)) + int(vpu_sum.get("false_proved", 0))

    # Closed-loop RSI harvesting (only when soundness holds: wrong_acc_total == 0!)
    sft_added = 0
    neg_rlvr_added = 0
    all_unsolved = app_unsolved + oly_unsolved + ood_unsolved
    all_unsolved.sort(
        key=lambda it: (
            0 if it["suite"] == "applied_pillars" else (1 if it["suite"] == "olympiad_putnam_frontier" else 2),
            len(it.get("vars", [])),
            len(str(it.get("goal", ""))),
        )
    )
    queued_unsolved = all_unsolved[:120]

    if harvest and wrong_acc_total == 0:
        sft_added = _append_jsonl_dedup(sft_out, app_sft + oly_sft + ood_sft)
        neg_rlvr_added = _append_jsonl_dedup(neg_rlvr_out, mut_neg_rlvr + vpu_neg_rlvr)
        _save_json_atomic(
            unsolved_queue_out,
            {
                "schema": "axon.math.multi_eval_unsolved_queue/1",
                "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
                "count": len(queued_unsolved),
                "items": queued_unsolved,
            },
        )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "wrong_acc": wrong_acc_total,
        "false_proved_total": false_proved_total,
        "wall_ms": wall_ms,
        "suites": suites,
        "harvest": {
            "enabled": bool(harvest and wrong_acc_total == 0),
            "sft_added": sft_added,
            "neg_rlvr_added": neg_rlvr_added,
            "unsolved_queued": len(queued_unsolved),
        },
    }

    _save_json_atomic(out_json, report)
    _save_text_atomic(out_md, _render_markdown(report))

    history_entry = {
        "ts_et": report["ts_et"],
        "wrong_acc": wrong_acc_total,
        "false_proved_total": false_proved_total,
        "wall_ms": wall_ms,
        "lean_workbook_ood_proved": ood_sum["proved"],
        "lean_workbook_ood_parsed": ood_sum["parsed"],
        "mutation_o1_recall_pct": mut_sum["o1_falsify_recall_pct"],
        "applied_pillars_proved": app_sum["proved"],
        "olympiad_putnam_proved": oly_sum["proved"],
        "vpu_safe_reject_pct": vpu_sum["safe_reject_pct"],
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_entry, sort_keys=True) + "\n")

    return report


def self_test() -> int:
    # 1. Verify Lean 4 theorem -> goal_state conversion on realistic Lean-Workbook samples
    conv = lean_theorem_to_goal_state(
        "theorem lean_workbook_0 (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a ^ 2 + b ^ 2 ≥ 2 * a * b := by sorry"
    )
    assert conv is not None and conv[0] == "lean_workbook_0", f"conv failed: {conv}"
    item = parse_goal_state_to_batch_item(conv[0], conv[1], "lean_workbook_ood:inequality")
    assert item is not None and item["goal"] in (
        "a ^ 2 + b ^ 2 >= 2 * a * b",
        "a ^ 2 + b ^ 2 ≥ 2 * a * b",
    ), f"lower failed: {item}"

    # 2. Hermetic run of all 5 suites into a temp directory
    ood_synthetic = [
        item,
        parse_goal_state_to_batch_item(
            "lean_workbook_mod",
            "n : ℕ\nh0 : 0 < n\n⊢ 9 ∣ 10 ^ n - 1",
            "lean_workbook_ood:number_theory",
        ),
    ]
    assert all(x is not None for x in ood_synthetic)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rep = run_multi_eval_rsi(
            amdb_path=root / "empty.amdb",
            out_json=root / "multi.json",
            out_md=root / "multi.md",
            history_path=root / "hist.jsonl",
            sft_out=root / "sft.jsonl",
            neg_rlvr_out=root / "neg.jsonl",
            unsolved_queue_out=root / "queue.json",
            harvest=True,
            ood_override_items=[x for x in ood_synthetic if x is not None],
        )
        assert rep["wrong_acc"] == 0, f"SOUNDNESS FAILURE: {rep}"
        assert rep["false_proved_total"] == 0, f"FALSE PROVED: {rep}"
        assert rep["suites"]["mutation_falsify"]["total"] == 60
        assert rep["suites"]["mutation_falsify"]["o1_falsify_recall_pct"] >= 70.0, (
            f"O1 recall too low: {rep['suites']['mutation_falsify']}"
        )
        assert rep["suites"]["applied_pillars"]["total"] == 40
        assert rep["suites"]["applied_pillars"]["proved"] >= 25, (
            f"Applied pillars proved too low: {rep['suites']['applied_pillars']}"
        )
        assert rep["suites"]["olympiad_putnam_frontier"]["total"] == 40
        assert rep["suites"]["olympiad_putnam_frontier"]["proved"] >= 15, (
            f"Olympiad frontier proved too low: {rep['suites']['olympiad_putnam_frontier']}"
        )
        assert rep["suites"]["vpu_integrity"]["total"] == 24
        assert rep["suites"]["vpu_integrity"]["false_proved"] == 0
        assert (root / "multi.json").is_file() and (root / "multi.md").is_file()
        assert (root / "sft.jsonl").is_file() and (root / "neg.jsonl").is_file()
        assert (root / "queue.json").is_file()
        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "wrong_acc": rep["wrong_acc"],
                    "mutation_o1_recall_pct": rep["suites"]["mutation_falsify"]["o1_falsify_recall_pct"],
                    "applied_pillars_proved": f"{rep['suites']['applied_pillars']['proved']}/40",
                    "olympiad_putnam_proved": f"{rep['suites']['olympiad_putnam_frontier']['proved']}/40",
                    "vpu_safe_pct": rep["suites"]["vpu_integrity"]["safe_reject_pct"],
                    "sft_harvested": rep["harvest"]["sft_added"],
                    "neg_rlvr_harvested": rep["harvest"]["neg_rlvr_added"],
                    "wall_ms": rep["wall_ms"],
                }
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Multi-Axis RSI Evaluation Suite (5 Loops)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--workbook", type=Path, default=DEFAULT_LEAN_WORKBOOK)
    ap.add_argument("--ood-cache", type=Path, default=DEFAULT_OOD_CACHE)
    ap.add_argument("--ood-limit", type=int, default=500)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--amdb", type=Path, default=DEFAULT_AMDB)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    ap.add_argument("--no-harvest", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_multi_eval_rsi(
        workbook_path=args.workbook,
        ood_cache_path=args.ood_cache,
        ood_limit=args.ood_limit,
        refresh_cache=args.refresh_cache,
        amdb_path=args.amdb,
        out_json=args.out_json,
        out_md=args.out_md,
        history_path=args.history,
        harvest=not args.no_harvest,
    )
    print(json.dumps(rep, indent=2))
    return 1 if rep["wrong_acc"] != 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
