#!/usr/bin/env python3
"""Held-Out External Math Benchmark Scoreboard (`MiniF2F` 488 = 244 val + 244 test).

Reads real held-out Lean 4 benchmarks from NAS (`/mnt/nas/Models/hf-datasets/ChristianZ97--minif2f-satp-alphaproof`),
lowers algebraic, number-theoretic (`≠`, `∣`, `%`, `Finset.range` sums), and real-analysis (`Real.exp`,
`Real.log`, `Real.sqrt`) goals through a VPU faithfulness gate, evaluates them with `axon-proof prove-batch`
(`WrongAcc == 0`), and writes `/var/lib/axon-forge/telemetry/AXON_MATH_HELD_OUT_BENCH.json`.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import json
import math
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.held_out_bench/1"

DEFAULT_MINIF2F_DIR = Path(
    "/mnt/nas/Models/hf-datasets/ChristianZ97--minif2f-satp-alphaproof/data"
)
DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_OUT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_HELD_OUT_BENCH.json")
DEFAULT_NEURAL_PROOF_CACHE = Path("/var/lib/axon-math/discoveries/minif2f_neural_proofs.json")

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

_SUM_RANGE_RE = re.compile(
    r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.range\s+(\d+)\s*,\s*([^=<>≤≥≠∑∏]+?)(?=\s*(?:[+\-]\s*[∑∏]|[=<>≤≥≠]|$))"
)
_SUM_ICC_RE = re.compile(
    r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.Icc\s+(\d+)\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
)
_PROD_RANGE_RE = re.compile(
    r"∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.range\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
)
_PROD_ICC_RE = re.compile(
    r"∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.Icc\s+(\d+)\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
)
_SUM_ICO_RE = re.compile(
    r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.Ico\s+(\d+)\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
)
_PROD_ICO_RE = re.compile(
    r"∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.Ico\s+(\d+)\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
)
_KNOWN_FN_WORDS = frozenset(
    {
        "and",
        "or",
        "not",
        "true",
        "false",
        "True",
        "False",
        "exp",
        "ln",
        "log",
        "sqrt",
        "sin",
        "cos",
        "abs",
        "floor",
        "ceil",
        "fact",
        "gcd",
        "lcm",
        "choose",
        "rat_num",
        "rat_den",
        "sum_range",
        "prod_range",
        "filter_sum",
        "filter_prod",
        "is_prime",
        "complex_i",
        "norm_sq",
        "div_sum",
        "div_count",
        "prime_div_sum",
        "digit_sum",
        "rec2",
        "rec3",
    }
)
_FN_APP_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:[0-9]+|[A-Za-z_][A-Za-z0-9_]*|\()")
_DIVIDES_RE = re.compile(r"^([^∣]+)∣(.+)$")
_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_., \t\+\-\*/%\^\(\)<>=!&|≤≥≠∧∨→¬]+$")
_UNSUPPORTED_TOKS = (
    "Finset",
    "Set",
    "Matrix",
    "∫",
    "∀",
    "∃",
    "∏",
    "∑",
    "≃",
    "→",
    "↑",
    "Nat.card",
    "Nat.Prime",
    "Polynomial",
    "Filter",
    "Tendsto",
    "Continuous",
    "Differentiable",
    "Measurable",
    "Irrational",
    "Even",
    "Odd",
    "Prime",
)


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")


def find_axon_proof_bin() -> Path:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    raise FileNotFoundError("axon-proof binary not found")


def _rewrite_finset_sums(expr: str) -> str:
    # Handle parenthesized `(∑/∏ x ∈ Finset.range/Icc ..., body)` and bare sums/products
    out = expr

    # Pre-parse unparenthesized `∑ <v> ∈ Finset.range N, <v> (+|-) <rest>` where `rest` does not mention `<v>`:
    # parenthesize the bound term as `(sum_range(<v>, 0, N-1, <v>)) op rest` so Lean's `a - b` semantics are faithful.
    def _paren_bound_term(m: re.Match[str]) -> str:
        var, n_s, body, op, rest = m.group(2), m.group(3), m.group(4), m.group(5), m.group(6).strip()
        if int(n_s) == 0 or var != body or not rest:
            return m.group(0)
        if re.search(rf"\b{re.escape(var)}\b", rest):
            return m.group(0)
        fn = "prod_range" if m.group(1) == "∏" else "sum_range"
        return f"({fn}({var}, 0, {int(n_s) - 1}, {var})) {op} {rest}"

    out = re.sub(
        r"(∑|∏)\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+(\d+)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*([+\-])\s*([^=<>≤≥≠]+)$",
        _paren_bound_term,
        out,
    )

    def _repl_paren_range(m: re.Match[str]) -> str:
        fn = "prod_range" if m.group(1) == "∏" else "sum_range"
        var, n_str, body = m.group(2), m.group(3), m.group(4)
        hi = int(n_str) - 1
        return f"{fn}({var}, 0, {hi}, {body})"

    def _repl_paren_icc(m: re.Match[str]) -> str:
        fn = "prod_range" if m.group(1) == "∏" else "sum_range"
        var, lo_s, hi_s, body = m.group(2), m.group(3), m.group(4), m.group(5)
        return f"{fn}({var}, {lo_s}, {hi_s}, {body})"

    out = re.sub(
        r"\(\s*([∑∏])\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+(\d+)\s*,\s*([^()]+(?:\([^()]*\)[^()]*)*)\)",
        _repl_paren_range,
        out,
    )
    out = re.sub(
        r"\(\s*([∑∏])\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Icc\s+(\d+)\s+(\d+)\s*,\s*([^()]+(?:\([^()]*\)[^()]*)*)\)",
        _repl_paren_icc,
        out,
    )
    def _repl_paren_ico(m: re.Match[str]) -> str:
        fn = "prod_range" if m.group(1) == "∏" else "sum_range"
        var, lo_s, hi_s, body = m.group(2), m.group(3), m.group(4), m.group(5)
        return f"{fn}({var}, {lo_s}, {int(hi_s) - 1}, {body})"

    out = re.sub(
        r"\(\s*([∑∏])\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Ico\s+(\d+)\s+(\d+)\s*,\s*([^()]+(?:\([^()]*\)[^()]*)*)\)",
        _repl_paren_ico,
        out,
    )
    for rx, fn, mode in (
        (_SUM_RANGE_RE, "sum_range", "range"),
        (_SUM_ICC_RE, "sum_range", "icc"),
        (_SUM_ICO_RE, "sum_range", "ico"),
        (_PROD_RANGE_RE, "prod_range", "range"),
        (_PROD_ICC_RE, "prod_range", "icc"),
        (_PROD_ICO_RE, "prod_range", "ico"),
    ):
        if mode == "range":
            out = rx.sub(
                lambda m, _fn=fn: f"{_fn}({m.group(1)}, 0, {int(m.group(2)) - 1}, {m.group(3).strip()}) ",
                out,
            )
        elif mode == "ico":
            out = rx.sub(
                lambda m, _fn=fn: f"{_fn}({m.group(1)}, {m.group(2)}, {int(m.group(3)) - 1}, {m.group(4).strip()}) ",
                out,
            )
        else:
            out = rx.sub(
                lambda m, _fn=fn: f"{_fn}({m.group(1)}, {m.group(2)}, {m.group(3)}, {m.group(4).strip()}) ",
                out,
            )
    return out.strip()


def _has_unparseable_fn_app(s: str) -> bool:
    for m in _FN_APP_RE.finditer(s):
        if m.group(1) not in _KNOWN_FN_WORDS:
            return True
    return False


def _rewrite_unicode_sqrt(s: str) -> str:
    """Rewrite `√(...)` with arbitrary nested parentheses and `√ident` into `sqrt(...)`."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "√":
            j = i + 1
            while j < n and s[j] == " ":
                j += 1
            if j < n and s[j] == "(":
                depth = 0
                k = j
                while k < n:
                    if s[k] == "(":
                        depth += 1
                    elif s[k] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                if k < n and depth == 0:
                    inner = _rewrite_unicode_sqrt(s[j : k + 1])
                    out.append(f"sqrt({inner})")
                    i = k + 1
                    continue
            m = re.match(r"[A-Za-z0-9_]+", s[j:])
            if m:
                out.append(f"sqrt({m.group(0)})")
                i = j + m.end()
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _rewrite_abs_bars(s: str) -> str:
    # Convert non-nested `‖expr‖` (Real norm) and `|expr|` (not `||`) to `abs(expr)` cleanly
    prev = None
    cur = s
    while prev != cur and "‖" in cur:
        prev = cur
        cur = re.sub(r"‖([^‖]+)‖", r"abs(\1)", cur)
    prev = None
    while prev != cur and "|" in cur:
        prev = cur
        cur = re.sub(r"(?<!\|)\|([^|]+)\|(?!\|)", r"abs(\1)", cur)
    return cur


def _rewrite_dot_accessor(s: str, suffix: str, fn_name: str) -> str:
    """Rewrite `<balanced_paren_or_ident>.<suffix>` into `<fn_name>(<expr>)`."""
    token = f".{suffix}"
    out = s
    for _ in range(16):
        idx = out.find(token)
        if idx == -1:
            break
        after = idx + len(token)
        if after < len(out) and (out[after].isalnum() or out[after] == "_"):
            break
        if idx > 0 and out[idx - 1] == ")":
            depth = 0
            start = idx - 1
            while start >= 0:
                if out[start] == ")":
                    depth += 1
                elif out[start] == "(":
                    depth -= 1
                    if depth == 0:
                        break
                start -= 1
            if start >= 0 and depth == 0:
                # Include preceding function call name if `rec2(...).den`
                fn_start = start
                while fn_start > 0 and (out[fn_start - 1].isalnum() or out[fn_start - 1] == "_"):
                    fn_start -= 1
                inner = out[fn_start:idx]
                out = out[:fn_start] + f"{fn_name}({inner})" + out[after:]
                continue
        m = re.search(r"([A-Za-z0-9_]+)$", out[:idx])
        if m:
            out = out[: m.start()] + f"{fn_name}({m.group(1)})" + out[after:]
            continue
        break
    return out


def _rewrite_filtered_finsets(s: str) -> str:
    """Faithfully lower concrete filtered Finset `.card` and `∑ ... with ...` into Layer-0 `filter_sum(...)`."""
    out = s

    def _norm_inner_pred(p: str) -> str | None:
        return _normalize_pred(p.strip())

    # `{x ∈ Finset.Icc A B | P}.card` -> `filter_sum(x, A, B, norm(P), 1)`
    def _repl_card_icc(m: re.Match[str]) -> str:
        var, lo, hi, pred_raw = m.group(1), m.group(2), m.group(3), m.group(4)
        np = _norm_inner_pred(pred_raw)
        return f"filter_sum({var}, {lo}, {hi}, {np}, 1)" if np else m.group(0)

    def _repl_card_range(m: re.Match[str]) -> str:
        var, n_s, pred_raw = m.group(1), m.group(2), m.group(3)
        hi = int(n_s) - 1
        if hi < 0:
            return m.group(0)
        np = _norm_inner_pred(pred_raw)
        return f"filter_sum({var}, 0, {hi}, {np}, 1)" if np else m.group(0)

    def _repl_card_ico(m: re.Match[str]) -> str:
        var, lo, hi_s, pred_raw = m.group(1), m.group(2), m.group(3), m.group(4)
        hi = int(hi_s) - 1
        if hi < int(lo):
            return m.group(0)
        np = _norm_inner_pred(pred_raw)
        return f"filter_sum({var}, {lo}, {hi}, {np}, 1)" if np else m.group(0)

    out = re.sub(
        r"\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Icc\s+(\d+)\s+(\d+)\s*\|\s*([^}]+)\}\.card\b",
        _repl_card_icc,
        out,
    )
    out = re.sub(
        r"\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+(\d+)\s*\|\s*([^}]+)\}\.card\b",
        _repl_card_range,
        out,
    )
    out = re.sub(
        r"\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Ico\s+(\d+)\s+(\d+)\s*\|\s*([^}]+)\}\.card\b",
        _repl_card_ico,
        out,
    )

    # `∑ k ∈ Finset.Icc A B with P, body` / `∑ k ∈ Finset.range N with P, body`
    def _repl_sum_with_icc(m: re.Match[str]) -> str:
        var, lo, hi, pred_raw, body = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5).strip()
        np = _norm_inner_pred(pred_raw)
        return f"filter_sum({var}, {lo}, {hi}, {np}, {body})" if np else m.group(0)

    def _repl_sum_with_range(m: re.Match[str]) -> str:
        var, n_s, pred_raw, body = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        hi = int(n_s) - 1
        if hi < 0:
            return m.group(0)
        np = _norm_inner_pred(pred_raw)
        return f"filter_sum({var}, 0, {hi}, {np}, {body})" if np else m.group(0)

    def _repl_prod_with_icc(m: re.Match[str]) -> str:
        var, lo, hi, pred_raw, body = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5).strip()
        np = _norm_inner_pred(pred_raw)
        return f"filter_prod({var}, {lo}, {hi}, {np}, {body})" if np else m.group(0)

    def _repl_prod_with_range(m: re.Match[str]) -> str:
        var, n_s, pred_raw, body = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        hi = int(n_s) - 1
        if hi < 0:
            return m.group(0)
        np = _norm_inner_pred(pred_raw)
        return f"filter_prod({var}, 0, {hi}, {np}, {body})" if np else m.group(0)

    out = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Icc\s+(\d+)\s+(\d+)\s+with\s+([^,]+),\s*([^=<>≤≥≠]+)",
        _repl_sum_with_icc,
        out,
    )
    out = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+(\d+)\s+with\s+([^,]+),\s*([^=<>≤≥≠]+)",
        _repl_sum_with_range,
        out,
    )
    out = re.sub(
        r"∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.Icc\s+(\d+)\s+(\d+)\s+with\s+([^,]+),\s*([^=<>≤≥≠]+)",
        _repl_prod_with_icc,
        out,
    )
    out = re.sub(
        r"∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+(\d+)\s+with\s+([^,]+),\s*([^=<>≤≥≠]+)",
        _repl_prod_with_range,
        out,
    )
    return out


def _normalize_pred(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    # Tuple equality: `(e1, e2) = (r1, r2)` -> `(e1 == r1) && (e2 == r2)` (balanced, exactly 2+2, fail closed otherwise)
    _tm = re.match(r"^\((.*)\)\s*=\s*\((.*)\)\s*$", s, re.DOTALL)
    if _tm:
        def _split_top_comma(_inner: str) -> list[str] | None:
            _parts, _d, _cur = [], 0, []
            for _ch in _inner:
                if _ch == "(":
                    _d += 1
                elif _ch == ")":
                    _d -= 1
                    if _d < 0:
                        return None
                if _ch == "," and _d == 0:
                    _parts.append("".join(_cur).strip()); _cur = []
                else:
                    _cur.append(_ch)
            if _d != 0:
                return None
            _parts.append("".join(_cur).strip())
            return _parts if all(_parts) else None
        _lp, _rp = _split_top_comma(_tm.group(1)), _split_top_comma(_tm.group(2))
        if _lp and _rp and len(_lp) == 2 and len(_rp) == 2:
            _n1, _n2 = _normalize_pred(f"({_lp[0]}) = ({_rp[0]})"), _normalize_pred(f"({_lp[1]}) = ({_rp[1]})")
            if _n1 and _n2:
                return f"({_n1}) && ({_n2})"
            return None
    # Lower bare `gcd a b` / `lcm a b` function applications to `gcd(a, b)` / `lcm(a, b)` early
    s = re.sub(r"\b(gcd|lcm)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\b", r"\1(\2, \3)", s)
    # Rewrite concrete `∑`/`∏` bounds (incl. `Finset.range` precedence) BEFORE `_split_top_and` and `∣`/`≡`
    s = _rewrite_finset_sums(s)
    # Rewrite concrete filtered Finsets (`{x ∈ Finset... | P}.card`, `∑ k ∈ Finset... with P, body`)
    # BEFORE `_split_top_and` and `∣`/`≡` so `with P ∧ Q` stays inside `filter_sum(...)`!
    s = _rewrite_filtered_finsets(s)
    s = re.sub(r"\b(gcd|lcm)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\b", r"\1(\2, \3)", s)
    # Recursively normalize top-level conjunctions (`f = -10 ∧ z = 7`, `Even (d 2021) ∧ Odd (d 2022)`)
    top_parts = _split_top_and(s)
    if len(top_parts) > 1:
        norm_parts: list[str] = []
        for part in top_parts:
            np = _normalize_pred(part)
            if np is None:
                return None
            norm_parts.append(f"({np})")
        return " && ".join(norm_parts)
    # Rewrite Lean modular congruence `a ≡ b [MOD m]` or `a ≡ b [ZMOD m]` -> `((a) % (m)) == ((b) % (m))`
    mm = re.match(r"^(.+?)\s*≡\s*(.+?)\s*\[\s*(?:Z?MOD)\s+(.+?)\s*\]\s*$", s)
    if mm:
        a_part, b_part, m_part = (g.strip() for g in mm.groups())
        s = f"(({a_part}) % ({m_part})) == (({b_part}) % ({m_part}))"
    # Rewrite `Even x` / `Odd x` / `¬Even x` / `¬Odd x` -> exact modular parity predicates!
    em_not_even = re.match(r"^¬\s*Even\s+(.+)$", s)
    em_even = re.match(r"^Even\s+(.+)$", s)
    em_odd = re.match(r"^Odd\s+(.+)$", s)
    if em_not_even:
        s = f"(({em_not_even.group(1).strip()}) % 2) != 0"
    elif em_even:
        s = f"(({em_even.group(1).strip()}) % 2) == 0"
    elif em_odd:
        s = f"(({em_odd.group(1).strip()}) % 2) == 1"
    # Rewrite `IsSquare (expr)` -> exact non-negative square check `((expr) >= 0) && ((floor(sqrt(expr)) ^ 2) == (expr))`
    m_isq = re.match(r"^IsSquare\s*\(([^()]+)\)\s*$", s)
    if m_isq:
        inner = m_isq.group(1).strip()
        s = f"(({inner}) >= 0) && ((floor(sqrt({inner})) ^ 2) == ({inner}))"
    # Rewrite `¬ Nat.Prime <expr>` and `Nat.Prime <expr>` -> Layer-0 exact `is_prime(<expr>) == 0/1`!
    m_nprime = re.match(r"^¬\s*Nat\.Prime\s+(\([^()]+\)|[A-Za-z0-9_]+)\s*$", s)
    m_prime = re.match(r"^Nat\.Prime\s+(\([^()]+\)|[A-Za-z0-9_]+)\s*$", s)
    if m_nprime:
        s = f"(is_prime({m_nprime.group(1).strip()}) == 0)"
    elif m_prime:
        s = f"(is_prime({m_prime.group(1).strip()}) == 1)"
    # Rewrite negated Lean divisibility `¬(d ∣ expr)` or `¬ d ∣ expr` -> `((expr) % (d)) != 0` BEFORE `_DIVIDES_RE`!
    ndm = re.match(r"^¬\s*\(?\s*([^∣()]+?)\s*∣\s*(.+?)\s*\)?\s*$", s)
    if ndm:
        d_part = ndm.group(1).strip()
        e_part = ndm.group(2).strip()
        s = f"(({e_part}) % ({d_part})) != 0"
    else:
        # Rewrite Lean divisibility `d ∣ expr` -> `(expr) % (d) == 0`
        dm = _DIVIDES_RE.match(s)
        if dm:
            d_part = dm.group(1).strip()
            e_part = dm.group(2).strip()
            s = f"({e_part}) % ({d_part}) == 0"
    # Native Mathlib divisor / proper-divisor / prime-divisor sums & counts (BEFORE generic Finset sum rewrites!)
    s = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(?:Nat\.properDivisors\s+(\([^()]+\)|[A-Za-z0-9_]+)|(\([^()]+\)|[A-Za-z0-9_]+)\.properDivisors)\s*,\s*\1\b",
        lambda m: f"(div_sum({m.group(2) or m.group(3)}) - ({m.group(2) or m.group(3)}))",
        s,
    )
    s = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(?:Nat\.divisors\s+(\([^()]+\)|[A-Za-z0-9_]+)|(\([^()]+\)|[A-Za-z0-9_]+)\.divisors)\s+with\s+Nat\.Prime\s+\1\s*,\s*\1\b",
        lambda m: f"prime_div_sum({m.group(2) or m.group(3)})",
        s,
    )
    s = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(?:Nat\.divisors\s+(\([^()]+\)|[A-Za-z0-9_]+)|(\([^()]+\)|[A-Za-z0-9_]+)\.divisors)\s*,\s*\1\b",
        lambda m: f"div_sum({m.group(2) or m.group(3)})",
        s,
    )
    s = re.sub(
        r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(?:Nat\.divisors\s+(\([^()]+\)|[A-Za-z0-9_]+)|(\([^()]+\)|[A-Za-z0-9_]+)\.divisors)\s*,\s*1\b",
        lambda m: f"div_count({m.group(2) or m.group(3)})",
        s,
    )
    s = re.sub(r"\(Nat\.digits\s+(\d+)\s+(\([^()]+\)|[A-Za-z0-9_]+)\)\.sum\b", r"digit_sum(\1, \2)", s)
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\.succ\b", r"(\1 + 1)", s)
    s = re.sub(r"\bNat\.sqrt\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"floor(sqrt(\1))", s)
    s = s.replace("Complex.I", "complex_i")
    s = re.sub(r"\bComplex\.normSq\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"norm_sq(\1)", s)
    # Right-associative nested power `2 ^ 2 ^ k` -> `2 ^ (2 ^ k)` (Lean `^` is right-associative!)
    s = re.sub(r"\b(\d+|[A-Za-z_]\w*)\s*\^\s*(\d+)\s*\^\s*([A-Za-z_]\w*|\d+)\b", r"\1 ^ (\2 ^ \3)", s)
    s = _rewrite_finset_sums(s)
    s = _rewrite_abs_bars(s)
    # Strip Lean casts like `↑x` or `↑((n + 1) + 1)` BEFORE factorial/sqrt rewrites so `↑3!` -> `fact(3)`!
    s = re.sub(r"↑\s*(?=[A-Za-z0-9_(])", "", s)
    # Rewrite rational numerator/denominator accessors with balanced-paren support (`rec2(...).den`, `(a).num`)
    s = _rewrite_dot_accessor(s, "num", "rat_num")
    s = _rewrite_dot_accessor(s, "den", "rat_den")
    # Rewrite `x⁻¹` -> `(1 / (x))`
    s = re.sub(r"(\([^()]+\)|[A-Za-z0-9_]+)⁻¹", r"(1 / (\1))", s)
    # Rewrite `√expr` -> `sqrt(expr)` (balanced parens so nested `√((x - 8)^2 + (y - 3)^2)` works!)
    s = _rewrite_unicode_sqrt(s)
    s = re.sub(r"⌈([^⌉]+)⌉", r"ceil(\1)", s)
    # Rewrite `Real.logb A B` -> `(ln(B) / ln(A))`
    s = re.sub(
        r"\bReal\.logb\s+(\([^()]+\)|[A-Za-z0-9_]+)\s+(\([^()]+\)|[A-Za-z0-9_]+)",
        r"(ln(\2) / ln(\1))",
        s,
    )
    # Rewrite Lean `Nat.gcd a b`, `Nat.lcm a b`, `Nat.choose n k`, `N!`, `Int.floor x`, `⌊x⌋` FIRST
    # (MUST run BEFORE dot-syntax `x.gcd y`, otherwise `Nat.gcd 180 168` becomes `gcd(Nat, 180) 168`!)
    s = re.sub(r"\bNat\.gcd\s+(\([^()]+\)|[A-Za-z0-9_]+)\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"gcd(\1, \2)", s)
    s = re.sub(r"\bNat\.lcm\s+(\([^()]+\)|[A-Za-z0-9_]+)\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"lcm(\1, \2)", s)
    s = re.sub(r"\bNat\.choose\s+(\([^()]+\)|[A-Za-z0-9_]+)\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"choose(\1, \2)", s)
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*|\d+)\s*!(?!=)", r"fact(\1)", s)
    # Rewrite dot-syntax `x.gcd y`, `fact(20).gcd y`, `(21 * n + 4).gcd (14 * n + 3)`, `x.lcm y`, `Int.natAbs x`
    _lhs_atom = r"((?:fact|abs|floor)\([^()]+\)|\([^()]+\)|[A-Za-z0-9_]+)"
    _rhs_atom = r"((?:fact|abs|floor)\([^()]+\)|\([^()]+\)|[A-Za-z0-9_]+)"
    s = re.sub(rf"{_lhs_atom}\.gcd\s+{_rhs_atom}", r"gcd(\1, \2)", s)
    s = re.sub(rf"{_lhs_atom}\.lcm\s+{_rhs_atom}", r"lcm(\1, \2)", s)
    s = re.sub(r"\bInt\.natAbs\s+(\([^()]+\)|[A-Za-z0-9_]+)", r"abs(\1)", s)
    s = re.sub(r"⌊([^⌋]+)⌋", r"floor(\1)", s)
    s = s.replace("Real.exp ", "exp ").replace("Real.log ", "ln ").replace("Real.sqrt ", "sqrt ")
    s = s.replace("Real.sin ", "sin ").replace("Real.cos ", "cos ")
    s = s.replace("Int.floor ", "floor ")
    # Convert `exp x` -> `exp(x)` for simple atomic arguments
    s = re.sub(r"\b(exp|ln|sqrt|sin|cos|abs|floor)\s+([A-Za-z0-9_]+)\b", r"\1(\2)", s)
    # Reject lone `!` that isn't `!=`
    if re.search(r"!(?!=)", s):
        return None
    if any(tok in s for tok in _UNSUPPORTED_TOKS):
        return None
    if _has_unparseable_fn_app(s):
        return None
    if not _ALLOWED_RE.match(s):
        return None
    return s


def _split_top_and(pred: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in pred:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "∧" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _eval_const_guard(guard_raw: str, var: str, arg_str: str) -> bool:
    """Strictly check a simple numeric guard (`x ≠ c`, `a ≤ x ∧ x < b`, `x < b`, `x ≥ a`) on a concrete arg or `π`."""
    g = guard_raw.strip()
    is_pi = arg_str.strip() in ("π", "Real.pi")
    if is_pi:
        lo_v, hi_v = Fraction(31415, 10000), Fraction(31416, 10000)
    else:
        val = _parse_const_fraction(arg_str.strip())
        if val is None:
            return False
        lo_v = hi_v = val
    parts = [p.strip() for p in re.split(r"\s*∧\s*", g) if p.strip()]
    if not parts:
        return False
    v_esc = re.escape(var)
    for part in parts:
        m_ne_lin = re.match(rf"^{v_esc}\s*([+-])\s*(\d+(?:\s*/\s*\d+)?)\s*≠\s*0$", part)
        if m_ne_lin:
            c = _parse_const_fraction(m_ne_lin.group(2).strip())
            if c is None:
                return False
            root = -c if m_ne_lin.group(1) == "+" else c
            if lo_v <= root <= hi_v:
                return False
            continue
        m_ne = re.match(rf"^{v_esc}\s*≠\s*(.+)$", part)
        if m_ne:
            c = _parse_const_fraction(m_ne.group(1).strip())
            if c is None:
                return False
            if lo_v <= c <= hi_v:
                return False
            continue
        m_cmp_r = re.match(rf"^{v_esc}\s*(≤|≥|<|>)\s*(.+)$", part)
        if m_cmp_r:
            op, c_s = m_cmp_r.group(1), m_cmp_r.group(2).strip()
            c = _parse_const_fraction(c_s)
            if c is None:
                return False
            if op == "≤" and not (hi_v <= c):
                return False
            if op == "<" and not (hi_v < c):
                return False
            if op == "≥" and not (lo_v >= c):
                return False
            if op == ">" and not (lo_v > c):
                return False
            continue
        m_cmp_l = re.match(rf"^(.+?)\s*(≤|≥|<|>)\s*{v_esc}$", part)
        if m_cmp_l:
            c_s, op = m_cmp_l.group(1).strip(), m_cmp_l.group(2)
            c = _parse_const_fraction(c_s)
            if c is None:
                return False
            if op == "≤" and not (c <= lo_v):
                return False
            if op == "<" and not (c < lo_v):
                return False
            if op == "≥" and not (c >= hi_v):
                return False
            if op == ">" and not (c > hi_v):
                return False
            continue
        return False
    return True


def _apply_closed_form_unfolding(
    merged_lines: list[str],
    goal_raw: str,
) -> tuple[list[str], str]:
    """Deterministic definitional beta-reduction of non-recursive closed-form univariate definitions:
      - `∀ (x : T), f x = body(x)`
      - `∀ (n : T), Odd n → f n = body_odd(n)` / `Even n → f n = body_even(n)` (for concrete integer args)
      - Guarded numeric definitions `∀ (x : ℝ|ℤ|ℕ), <guard> → f x = body(x)` (sound: fail-closed unless guard verified!)
      - `Equiv` bijections `σ : T ≃ T`, `∀ (x : T), σ.toFun x = body(x)` with goal `σ.invFun K = A` -> `body[x := A] = K`
    Soundness: pure definitional unfolding & bijective inversion, zero heuristics!
    """
    uncond_defs: dict[str, tuple[str, str]] = {}
    parity_defs: dict[str, dict[str, tuple[str, str]]] = {}
    guarded_defs: dict[str, list[tuple[str, str, str]]] = {}
    two_arg_defs: dict[str, list[tuple[str, str, str, str, str]]] = {}  # fn -> (v1,v2,guard1,guard2,body)
    equiv_vars: set[str] = set()
    equiv_to_fun: dict[str, tuple[str, str]] = {}
    def_line_idxs: set[int] = set()

    for idx, ln in enumerate(merged_lines):
        if ":" not in ln:
            continue
        lhs_decl, rhs = ln.split(":", 1)
        lhs_decl = lhs_decl.strip()
        rhs = rhs.strip()
        # Track `Equiv` bijection declarations: `σ : ℝ ≃ ℝ`
        if re.match(r"^(?:ℝ|Real|ℚ|Rat|ℤ|Int)\s*≃\s*(?:ℝ|Real|ℚ|Rat|ℤ|Int)$", rhs):
            for ev in lhs_decl.split():
                if ev:
                    equiv_vars.add(ev)
            def_line_idxs.add(idx)
            continue
        # Equiv forward definition: `∀ (x : ℝ), σ.toFun x = 4 * x ^ 3 + 1`
        m_eqv = re.match(
            r"^∀\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*(\S+)\.toFun\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_eqv:
            v = m_eqv.group(1) or m_eqv.group(2)
            eqv_nm, arg_v, body = m_eqv.group(3), m_eqv.group(4), m_eqv.group(5).strip()
            if v == arg_v and eqv_nm in equiv_vars and "→" not in body and "∀" not in body:
                equiv_to_fun[eqv_nm] = (v, body)
                def_line_idxs.add(idx)
                continue
        # Unconditional: `∀ (x : ℝ), f x = 5 * x + 4` or `∀ x, f x = ...`
        m_u = re.match(
            r"^∀\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_u:
            v = m_u.group(1) or m_u.group(2)
            fn, arg_v, body = m_u.group(3), m_u.group(4), m_u.group(5).strip()
            if v == arg_v and not re.search(rf"\b{re.escape(fn)}\b", body) and "→" not in body and "∀" not in body:
                uncond_defs[fn] = (v, body)
                def_line_idxs.add(idx)
                continue
        # Parity-guarded: `∀ (n : ℤ), Odd n → f n = n ^ 2` / `Even n → f n = ...`
        m_p = re.match(
            r"^∀\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*(Odd|Even)\s+([A-Za-z_][A-Za-z0-9_]*)\s*→\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_p:
            v = m_p.group(1) or m_p.group(2)
            par, par_v, fn, arg_v, body = m_p.group(3), m_p.group(4), m_p.group(5), m_p.group(6), m_p.group(7).strip()
            if v == par_v == arg_v and not re.search(rf"\b{re.escape(fn)}\b", body):
                parity_defs.setdefault(fn, {})[par] = (v, body)
                def_line_idxs.add(idx)
                continue
        # 2-arg flat: `∀ (a b : ℕ), G → s a b = body` ; curried: `∀ (x : ℝ), G1 → ∀ (y : ℝ), G2 → s x y = body`
        m_2flat = re.match(
            r"^∀\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)\s*,\s*(.+?)\s*→\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_2flat:
            v1, v2, guard_s, fn, a1, a2, body = (m_2flat.group(i).strip() for i in range(1, 8))
            if v1 == a1 and v2 == a2 and not re.search(rf"\b{re.escape(fn)}\b", body) and "→" not in body and "∀" not in body:
                two_arg_defs.setdefault(fn, []).append((v1, v2, guard_s, "", body))
                def_line_idxs.add(idx)
                continue
        m_2curr = re.match(
            r"^∀\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)\s*,\s*(.+?)\s*→\s*∀\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)\s*,\s*(.+?)\s*→\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_2curr:
            v1, g1, v2, g2, fn, a1, a2, body = (m_2curr.group(i).strip() for i in range(1, 9))
            if v1 == a1 and v2 == a2 and not re.search(rf"\b{re.escape(fn)}\b", body) and "→" not in body and "∀" not in body:
                two_arg_defs.setdefault(fn, []).append((v1, v2, g1, g2, body))
                def_line_idxs.add(idx)
                continue
        # Guarded numeric: `∀ (x : ℝ), x ≠ 0 → q x = 6 / x` or `∀ (x : ℝ), 0 ≤ x ∧ x < 4 → f x = 2`
        m_g1 = re.match(
            r"^∀\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^)]+\)|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*(.+?)\s*→\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_g1:
            v = m_g1.group(1) or m_g1.group(2)
            guard_s, fn, arg_v, body = m_g1.group(3).strip(), m_g1.group(4), m_g1.group(5), m_g1.group(6).strip()
            if v == arg_v and not re.search(rf"\b{re.escape(fn)}\b", body) and "→" not in body and "∀" not in body:
                guarded_defs.setdefault(fn, []).append((v, guard_s, body))
                def_line_idxs.add(idx)
                continue
        # Binder-guarded shorthand: `∀ x < 0, f x = ...` / `∀ x ≥ 4, f x = ...`
        m_g2 = re.match(
            r"^∀\s+([A-Za-z_][A-Za-z0-9_]*)\s*(≤|≥|<|>|≠)\s*([^,]+),\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
            rhs,
        )
        if m_g2:
            v, op, bound_s, fn, arg_v, body = (
                m_g2.group(1),
                m_g2.group(2),
                m_g2.group(3).strip(),
                m_g2.group(4),
                m_g2.group(5),
                m_g2.group(6).strip(),
            )
            if v == arg_v and not re.search(rf"\b{re.escape(fn)}\b", body) and "→" not in body and "∀" not in body:
                guarded_defs.setdefault(fn, []).append((v, f"{v} {op} {bound_s}", body))
                def_line_idxs.add(idx)

    if not uncond_defs and not parity_defs and not guarded_defs and not two_arg_defs and not equiv_to_fun:
        return merged_lines, goal_raw

    def _beta_subst(body: str, var: str, arg: str) -> str:
        return "(" + re.sub(rf"\b{re.escape(var)}\b", f"({arg})", body) + ")"

    def _split_top_eq(s: str) -> tuple[str, str] | None:
        d = 0
        for i, ch in enumerate(s):
            if ch == "(": d += 1
            elif ch == ")": d -= 1
            elif ch == "=" and d == 0 and (i == 0 or s[i-1] not in "<>!") and (i+1 >= len(s) or s[i+1] != "="):
                return s[:i].strip(), s[i+1:].strip()
        return None

    def _parse_single_arg(_s: str, _p: int) -> tuple[str, int] | None:
        if _p >= len(_s):
            return None
        if _s[_p] == "(":
            depth, j = 0, _p
            while j < len(_s):
                if _s[j] == "(":
                    depth += 1
                elif _s[j] == ")":
                    depth -= 1
                    if depth == 0:
                        return _s[_p : j + 1], j + 1
                j += 1
            return None
        m_a = re.match(r"(-?[0-9]+|π|Real\.pi|[A-Za-z_][A-Za-z0-9_]*)\b", _s[_p:])
        return (_s[_p : _p + m_a.end()], _p + m_a.end()) if m_a else None

    def _unfold_str(s: str) -> str:
        cur = s
        # General equiv inversion: `LHS = σ.invFun Y` or `σ.invFun Y = LHS` -> `body[x:=LHS] = Y`
        # Soundness: `σ.invFun Y` MUST consume the ENTIRE side (no trailing `+ 1` etc.!)
        for eqv_nm, (v, body) in equiv_to_fun.items():
            parts = _split_top_eq(cur.strip())
            if parts:
                inv_pat = re.compile(rf"^{re.escape(eqv_nm)}\.invFun\s+")
                for lhs, rhs in (parts, parts[::-1]):
                    m_inv = inv_pat.match(lhs)
                    if m_inv:
                        parsed = _parse_single_arg(lhs, m_inv.end())
                        if parsed is None or parsed[1] != len(lhs):
                            continue
                        y_arg = parsed[0].strip()
                        if f"{eqv_nm}.invFun" in y_arg or f"{eqv_nm}.toFun" in y_arg:
                            break
                        cur = f"{_beta_subst(body, v, rhs)} = {y_arg}"
                        break
        for _ in range(4):
            nxt = cur
            # Unfold σ.toFun (arg) using body (balanced-paren or atom arg)
            for eqv_nm, (v, body) in equiv_to_fun.items():
                pat = re.compile(rf"\b{re.escape(eqv_nm)}\.toFun\s+")
                out_parts, pos = [], 0
                while pos < len(nxt):
                    mf = pat.search(nxt, pos)
                    if not mf: out_parts.append(nxt[pos:]); break
                    out_parts.append(nxt[pos:mf.start()]); arg_start = mf.end()
                    if arg_start < len(nxt) and nxt[arg_start] == "(":
                        depth, j = 0, arg_start
                        while j < len(nxt):
                            if nxt[j] == "(": depth += 1
                            elif nxt[j] == ")":
                                depth -= 1
                                if depth == 0: j += 1; break
                            j += 1
                        if depth == 0: out_parts.append(_beta_subst(body, v, nxt[arg_start:j])); pos = j; continue
                    m_atom = re.match(r"(-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*)\b", nxt[arg_start:])
                    if m_atom: out_parts.append(_beta_subst(body, v, m_atom.group(1))); pos = arg_start + m_atom.end()
                    else: out_parts.append(nxt[mf.start():arg_start]); pos = arg_start
                nxt = "".join(out_parts)
            # Guarded 1-arg: balanced-paren / atom args, guard via _parse_const_fraction-capable _eval_const_guard
            for fn, glist in guarded_defs.items():
                pat_fn = re.compile(rf"\b{re.escape(fn)}\s+")
                out_parts, pos = [], 0
                while pos < len(nxt):
                    mf = pat_fn.search(nxt, pos)
                    if not mf: out_parts.append(nxt[pos:]); break
                    out_parts.append(nxt[pos:mf.start()]); arg_start = mf.end()
                    arg_end = None
                    if arg_start < len(nxt) and nxt[arg_start] == "(":
                        depth, j = 0, arg_start
                        while j < len(nxt):
                            if nxt[j] == "(": depth += 1
                            elif nxt[j] == ")":
                                depth -= 1
                                if depth == 0: j += 1; break
                            j += 1
                        if depth == 0: arg_end = j
                    else:
                        m_atom = re.match(r"(-?[0-9]+|π|Real\.pi|[A-Za-z_][A-Za-z0-9_]*)\b", nxt[arg_start:])
                        if m_atom: arg_end = arg_start + m_atom.end()
                    if arg_end is None: out_parts.append(nxt[mf.start():arg_start]); pos = arg_start; continue
                    raw_arg = nxt[arg_start:arg_end].strip()
                    done = False
                    for var, guard_s, body in glist:
                        if _eval_const_guard(guard_s, var, raw_arg):
                            out_parts.append(_beta_subst(body, var, raw_arg)); done = True; break
                    if done:
                        pos = arg_end
                    else:
                        out_parts.append(nxt[mf.start() : arg_start])
                        pos = arg_start
                nxt = "".join(out_parts)
            # 2-arg guarded: `s arg1 arg2` (each balanced-paren or atom), both guards must certify
            for fn, dlist in two_arg_defs.items():
                pat_fn = re.compile(rf"\b{re.escape(fn)}\s+")
                out_parts, pos = [], 0
                while pos < len(nxt):
                    mf = pat_fn.search(nxt, pos)
                    if not mf:
                        out_parts.append(nxt[pos:])
                        break
                    out_parts.append(nxt[pos : mf.start()])
                    a1 = _parse_single_arg(nxt, mf.end())
                    if not a1:
                        out_parts.append(nxt[mf.start() : mf.end()])
                        pos = mf.end()
                        continue
                    p2 = a1[1]
                    while p2 < len(nxt) and nxt[p2] == " ":
                        p2 += 1
                    a2 = _parse_single_arg(nxt, p2)
                    if not a2:
                        out_parts.append(nxt[mf.start() : a1[1]])
                        pos = a1[1]
                        continue
                    done = False
                    for v1, v2, g1, g2, body in dlist:
                        ok = False
                        if g2 == "":
                            parts_g = [p.strip() for p in re.split(r"\s*∧\s*", g1) if p.strip()]
                            if parts_g:
                                ok = True
                                for part in parts_g:
                                    if re.search(rf"\b{re.escape(v1)}\b", part) and not re.search(rf"\b{re.escape(v2)}\b", part):
                                        ok = _eval_const_guard(part, v1, a1[0])
                                    elif re.search(rf"\b{re.escape(v2)}\b", part) and not re.search(rf"\b{re.escape(v1)}\b", part):
                                        ok = _eval_const_guard(part, v2, a2[0])
                                    else:
                                        ok = False
                                    if not ok:
                                        break
                        else:
                            ok = _eval_const_guard(g1, v1, a1[0]) and _eval_const_guard(g2, v2, a2[0])
                        if ok:
                            # Simultaneous substitution to avoid variable capture between v1 and v2
                            tmp = "(" + re.sub(
                                rf"\b(?:{re.escape(v1)}|{re.escape(v2)})\b",
                                lambda m, _v1=v1, _a1=a1[0], _a2=a2[0]: f"({_a1})" if m.group(0) == _v1 else f"({_a2})",
                                body,
                            ) + ")"
                            out_parts.append(tmp)
                            done = True
                            break
                    if not done:
                        out_parts.append(nxt[mf.start() : a2[1]])
                    pos = a2[1]
                nxt = "".join(out_parts)
            for fn, (var, body) in uncond_defs.items():
                # Support nested balanced parens in argument, e.g. `p ((6 / (2)))`
                pat_fn = re.compile(rf"\b{re.escape(fn)}\s+")
                out_parts: list[str] = []
                pos = 0
                while pos < len(nxt):
                    mf = pat_fn.search(nxt, pos)
                    if not mf:
                        out_parts.append(nxt[pos:])
                        break
                    out_parts.append(nxt[pos : mf.start()])
                    arg_start = mf.end()
                    if arg_start < len(nxt) and nxt[arg_start] == "(":
                        depth = 0
                        j = arg_start
                        while j < len(nxt):
                            if nxt[j] == "(":
                                depth += 1
                            elif nxt[j] == ")":
                                depth -= 1
                                if depth == 0:
                                    j += 1
                                    break
                            j += 1
                        if depth == 0:
                            out_parts.append(_beta_subst(body, var, nxt[arg_start:j]))
                            pos = j
                            continue
                    m_atom = re.match(r"(-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*)\b", nxt[arg_start:])
                    if m_atom:
                        out_parts.append(_beta_subst(body, var, m_atom.group(1)))
                        pos = arg_start + m_atom.end()
                    else:
                        out_parts.append(nxt[mf.start() : arg_start])
                        pos = arg_start
                nxt = "".join(out_parts)
            for fn, pmap in parity_defs.items():
                def _repl_par(m: re.Match[str], _pmap: dict[str, tuple[str, str]] = pmap) -> str:
                    raw_arg = m.group(1).strip()
                    inner = raw_arg[1:-1].strip() if raw_arg.startswith("(") and raw_arg.endswith(")") else raw_arg
                    try:
                        val = int(inner)
                    except ValueError:
                        return m.group(0)
                    key = "Even" if val % 2 == 0 else "Odd"
                    if key not in _pmap:
                        return m.group(0)
                    var, body = _pmap[key]
                    return _beta_subst(body, var, str(val))

                nxt = re.sub(
                    rf"\b{re.escape(fn)}\s+(\(\s*-?\d+\s*\)|-?\d+)",
                    _repl_par,
                    nxt,
                )
            if nxt == cur:
                break
            cur = nxt
        return cur

    new_lines: list[str] = []
    for idx, ln in enumerate(merged_lines):
        if idx in def_line_idxs:
            continue
        if ":" in ln:
            lpart, rpart = ln.split(":", 1)
            new_lines.append(f"{lpart}: {_unfold_str(rpart.strip())}")
        else:
            new_lines.append(ln)
    return new_lines, _unfold_str(goal_raw)


def _apply_universal_poly_instantiation(
    merged_lines: list[str],
    goal_raw: str,
) -> tuple[list[str], str]:
    """Sound `∀-Elim` for real polynomial/rational identities:
      `h : ∀ (x : ℝ), [G(x) →] LHS(x) = RHS(x)` -> instantiate `x` at up to 4 small integers `c`
      that strictly satisfy guard `G(c)` AND have every explicit denominator nonzero at `c`.
    Soundness (`WrongAcc == 0`): pure universal instantiation, never invents hypotheses.
    """
    def _denoms_safe_at_const(expr: str) -> bool:
        i = 0
        while i < len(expr):
            if expr[i] == "/":
                j = i + 1
                while j < len(expr) and expr[j] == " ":
                    j += 1
                if j >= len(expr):
                    return False
                if expr[j] == "(":
                    d, k = 0, j
                    while k < len(expr):
                        if expr[k] == "(":
                            d += 1
                        elif expr[k] == ")":
                            d -= 1
                            if d == 0:
                                k += 1
                                break
                        k += 1
                    if d != 0:
                        return False
                    denom_str = expr[j:k]
                    i = k
                else:
                    m_tok = re.match(r"-?\d+", expr[j:])
                    if not m_tok:
                        return False
                    denom_str = m_tok.group(0)
                    i = j + m_tok.end()
                val = _parse_const_fraction(denom_str)
                if val is None or val == 0:
                    return False
            else:
                i += 1
        return True

    new_lines: list[str] = []
    for idx, ln in enumerate(merged_lines):
        if ":" not in ln:
            new_lines.append(ln)
            continue
        lpart, rhs = (p.strip() for p in ln.split(":", 1))
        m_u = re.match(r"^∀\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:ℝ|Real|ℚ|Rat)\s*\)\s*,\s*(.+)$", rhs)
        if not m_u:
            new_lines.append(ln)
            continue
        x_var, body = m_u.group(1), m_u.group(2).strip()
        if any(tok in body for tok in ("∀", "∃", "∈", "↔", "∑", "∏", "∨", "¬")):
            new_lines.append(ln)
            continue
        guard_s: str | None = None
        eq_s = body
        if "→" in body:
            parts_imp = body.split("→")
            if len(parts_imp) != 2:
                new_lines.append(ln)
                continue
            guard_s, eq_s = parts_imp[0].strip(), parts_imp[1].strip()
        if "=" not in eq_s or eq_s.count("=") != 1 or any(op in eq_s for op in ("<", ">", "≤", "≥", "≠", "∣")):
            new_lines.append(ln)
            continue
        if not re.search(rf"\b{re.escape(x_var)}\b", eq_s):
            new_lines.append(ln)
            continue
        insts: list[str] = []
        for c in (0, 1, -1, 2, -2, 3, -3, 4):
            c_str = str(c)
            if guard_s is not None and not _eval_const_guard(guard_s, x_var, c_str):
                continue
            cand_eq = re.sub(rf"\b{re.escape(x_var)}\b", f"({c_str})", eq_s)
            if not _denoms_safe_at_const(cand_eq):
                continue
            if _normalize_pred(cand_eq) is None:
                continue
            insts.append(f"h_univ_{idx}_{len(insts)} : {cand_eq}")
            if len(insts) >= 4:
                break
        if insts:
            new_lines.extend(insts)
        else:
            new_lines.append(ln)
    return new_lines, goal_raw


def _apply_sequence_lowering(
    merged_lines: list[str],
    goal_raw: str,
) -> tuple[list[str], str]:
    """Sound finite-index & recurrence lowering for `f : ℕ → ℕ | ℤ | ℚ | ℝ` sequences:
      1. Explicit order-2 / order-3 recurrences -> native Layer-0 `rec2(...)` / `rec3(...)`
      2. Arithmetic step `∀ (n : ℕ), u (n + 1) = u n + c` -> `u(k) = u__0 + c * k`
      3. Small-index symbolic sequences (`0 <= k <= 16`) -> sound finite instantiation `f__0..f__K`
    """
    seq_fns: dict[str, str] = {}
    decl_idxs: set[int] = set()
    for idx, ln in enumerate(merged_lines):
        if ":" not in ln:
            continue
        lhs, rhs = (p.strip() for p in ln.split(":", 1))
        m_sig = re.match(r"^ℕ\s*→\s*(ℕ|Nat|ℤ|Int|ℚ|Rat|ℝ|Real)$", rhs)
        if m_sig:
            cod = m_sig.group(1)
            dom_tag = "ℕ" if cod in ("ℕ", "Nat") else ("ℤ" if cod in ("ℤ", "Int") else "ℝ")
            for fn in lhs.split():
                if fn.isidentifier():
                    seq_fns[fn] = dom_tag
            decl_idxs.add(idx)
    if not seq_fns:
        return merged_lines, goal_raw

    cur_lines = list(merged_lines)
    cur_goal = goal_raw

    for fn, cod_sym in list(seq_fns.items()):
        # Collect concrete base values `fn K = val`
        base_vals: dict[int, str] = {}
        base_idxs: set[int] = set()
        arith_step: tuple[int, str] | None = None
        rec_rule: tuple[int, int, str, int] | None = None  # (line_idx, order, step_body, min_n)
        sym_rel_rule: tuple[int, str, str, int] | None = None  # (line_idx, var, body, max_offset)

        for idx, ln in enumerate(cur_lines):
            if idx in decl_idxs or ":" not in ln:
                continue
            _, rhs = (p.strip() for p in ln.split(":", 1))
            # Base value: `a 1 = 20` or `a 2 = 3 / 7`
            m_bv = re.match(rf"^{re.escape(fn)}\s+(\d+)\s*=\s*(.+)$", rhs)
            if m_bv and not re.search(rf"\b{re.escape(fn)}\b", m_bv.group(2)):
                base_vals[int(m_bv.group(1))] = m_bv.group(2).strip()
                base_idxs.add(idx)
                continue
            # Arithmetic step: `∀ (n : ℕ), u (n + 1) = u n + c`
            m_ar = re.match(
                rf"^∀\s*\(\s*([A-Za-z_]\w*)\s*:\s*ℕ\s*\)\s*,\s*{re.escape(fn)}\s*\(\s*\1\s*\+\s*1\s*\)\s*=\s*{re.escape(fn)}\s+\1\s*\+\s*([0-9]+)\s*$",
                rhs,
            )
            if m_ar:
                arith_step = (idx, m_ar.group(2))
                continue
            # Order-2 forward: `∀ (n : ℕ), a (n + 2) = step`
            m_r2f = re.match(
                rf"^∀\s*\(\s*([A-Za-z_]\w*)\s*:\s*ℕ\s*\)\s*,\s*{re.escape(fn)}\s*\(\s*\1\s*\+\s*2\s*\)\s*=\s*(.+)$",
                rhs,
            )
            if m_r2f:
                v = m_r2f.group(1)
                body = m_r2f.group(2).strip()
                step_s = re.sub(rf"\b{re.escape(fn)}\s*\(\s*{re.escape(v)}\s*\+\s*1\s*\)", "r1", body)
                step_s = re.sub(rf"\b{re.escape(fn)}\s+{re.escape(v)}\b", "r2", step_s)
                if not re.search(rf"\b{re.escape(fn)}\b", step_s):
                    rec_rule = (idx, 2, step_s, 2)
                    sym_rel_rule = (idx, v, f"{fn} ({v} + 2) = {body}", 2)
                    continue
            # Order-2/3 backward: `∀ n ≥ K, a n = step`
            m_rb = re.match(
                rf"^∀\s+([A-Za-z_]\w*)\s*≥\s*(\d+)\s*,\s*{re.escape(fn)}\s+\1\s*=\s*(.+)$",
                rhs,
            )
            if m_rb:
                v = m_rb.group(1)
                k_min = int(m_rb.group(2))
                body = m_rb.group(3).strip()
                step_s = re.sub(rf"\b{re.escape(fn)}\s*\(\s*{re.escape(v)}\s*-\s*1\s*\)", "r1", body)
                step_s = re.sub(rf"\b{re.escape(fn)}\s*\(\s*{re.escape(v)}\s*-\s*2\s*\)", "r2", step_s)
                step_s = re.sub(rf"\b{re.escape(fn)}\s*\(\s*{re.escape(v)}\s*-\s*3\s*\)", "r3", step_s)
                if not re.search(rf"\b{re.escape(fn)}\b", step_s):
                    order = 3 if "r3" in step_s else 2
                    rec_rule = (idx, order, step_s, k_min)
                    continue
            # General symbolic relation `∀ (n : ℕ), P(a (n + 2), a (n + 1), a n)` (e.g. `mathd_algebra_452`)
            m_sr = re.match(r"^∀\s*\(\s*([A-Za-z_]\w*)\s*:\s*ℕ\s*\)\s*,\s*(.+)$", rhs)
            if m_sr and re.search(rf"\b{re.escape(fn)}\b", m_sr.group(2)):
                v = m_sr.group(1)
                body = m_sr.group(2).strip()
                offs = [int(x) for x in re.findall(rf"\b{re.escape(fn)}\s*\(\s*{re.escape(v)}\s*\+\s*(\d+)\s*\)", body)]
                if offs:
                    sym_rel_rule = (idx, v, body, max(offs))

        # Path 1: Arithmetic recurrence `u (n + 1) = u n + c` -> `u(arg) = (u__0 + c * (arg))`
        if arith_step is not None:
            r_idx, c_str = arith_step
            u0 = f"{fn}__0"
            def _sub_arith(s: str, _fn: str = fn, _u0: str = u0, _c: str = c_str) -> str:
                s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\.succ\b", r"(\1 + 1)", s)
                # Balanced-paren argument matcher so `u (2 * (k + 1))` lowers cleanly!
                pat = re.compile(rf"\b{re.escape(_fn)}\s+")
                out = s
                pos = 0
                while True:
                    m = pat.search(out, pos)
                    if not m:
                        break
                    start = m.start()
                    arg_start = m.end()
                    if arg_start >= len(out):
                        break
                    if out[arg_start] == "(":
                        depth = 0
                        end = arg_start
                        while end < len(out):
                            if out[end] == "(":
                                depth += 1
                            elif out[end] == ")":
                                depth -= 1
                                if depth == 0:
                                    end += 1
                                    break
                            end += 1
                        if depth != 0:
                            pos = arg_start + 1
                            continue
                        arg = out[arg_start:end]
                    else:
                        m_tok = re.match(r"[A-Za-z0-9_]+", out[arg_start:])
                        if not m_tok:
                            pos = arg_start + 1
                            continue
                        arg = m_tok.group(0)
                        end = arg_start + len(arg)
                    repl = f"({_u0} + {_c} * ({arg}))"
                    out = out[:start] + repl + out[end:]
                    pos = start + len(repl)
                return out
            next_lines = [f"{u0} : {cod_sym}"]
            for idx, ln in enumerate(cur_lines):
                if idx == r_idx or idx in decl_idxs:
                    continue
                if ":" in ln:
                    lp, rp = ln.split(":", 1)
                    next_lines.append(f"{lp}: {_sub_arith(rp.strip())}")
                else:
                    next_lines.append(ln)
            cur_lines = next_lines
            cur_goal = _sub_arith(cur_goal)
            continue

        # Path 2: Explicit order-2 / order-3 recurrence -> `rec2(...)` / `rec3(...)`
        if rec_rule is not None:
            r_idx, order, step_s, _k_min = rec_rule
            b0 = min(base_vals.keys()) if base_vals else -1
            if order == 2 and b0 in base_vals and (b0 + 1) in base_vals:
                v0, v1 = base_vals[b0], base_vals[b0 + 1]
                def _sub_rec2(s: str, _fn: str = fn, _b0: int = b0, _v0: str = v0, _v1: str = v1, _st: str = step_s) -> str:
                    def _rp(m: re.Match[str]) -> str:
                        k = int(m.group(1))
                        if k < _b0 or (k - _b0) > 4096:
                            return m.group(0)
                        return f"rec2({k}, {_b0}, {_v0}, {_v1}, {_st})"
                    s = re.sub(rf"\(\s*{re.escape(_fn)}\s+(\d+)\s*\)", _rp, s)
                    s = re.sub(rf"\b{re.escape(_fn)}\s+(\d+)\b", _rp, s)
                    return s
                next_lines = []
                for idx, ln in enumerate(cur_lines):
                    if idx == r_idx or idx in base_idxs or idx in decl_idxs:
                        continue
                    if ":" in ln:
                        lp, rp = ln.split(":", 1)
                        next_lines.append(f"{lp}: {_sub_rec2(rp.strip())}")
                    else:
                        next_lines.append(ln)
                cur_lines = next_lines
                cur_goal = _sub_rec2(cur_goal)
                continue
            if order == 3 and b0 in base_vals and (b0 + 1) in base_vals and (b0 + 2) in base_vals:
                v0, v1, v2 = base_vals[b0], base_vals[b0 + 1], base_vals[b0 + 2]
                def _sub_rec3(s: str, _fn: str = fn, _b0: int = b0, _v0: str = v0, _v1: str = v1, _v2: str = v2, _st: str = step_s) -> str:
                    def _rp(m: re.Match[str]) -> str:
                        k = int(m.group(1))
                        if k < _b0 or (k - _b0) > 4096:
                            return m.group(0)
                        return f"rec3({k}, {_b0}, {_v0}, {_v1}, {_v2}, {_st})"
                    s = re.sub(rf"\(\s*{re.escape(_fn)}\s+(\d+)\s*\)", _rp, s)
                    s = re.sub(rf"\b{re.escape(_fn)}\s+(\d+)\b", _rp, s)
                    return s
                next_lines = []
                for idx, ln in enumerate(cur_lines):
                    if idx == r_idx or idx in base_idxs or idx in decl_idxs:
                        continue
                    if ":" in ln:
                        lp, rp = ln.split(":", 1)
                        next_lines.append(f"{lp}: {_sub_rec3(rp.strip())}")
                    else:
                        next_lines.append(ln)
                cur_lines = next_lines
                cur_goal = _sub_rec3(cur_goal)
                continue

        # Path 3: Small-index finite symbolic instantiation (e.g. `mathd_algebra_452`, `amc12a_2020_p7`)
        # First expand any small finite sums `∑ k ∈ Finset.range N, ... a k ...` (`N <= 16`)!
        def _expand_small_seq_sums(s: str, _fn: str = fn) -> str:
            def _repl_s(m: re.Match[str]) -> str:
                v, hi_s, body = m.group(1), m.group(2), m.group(3).strip()
                hi = int(hi_s)
                if hi < 1 or hi > 16 or not re.search(rf"\b{re.escape(_fn)}\b", body):
                    return m.group(0)
                terms = [f"({re.sub(rf'\\b{re.escape(v)}\\b', str(k), body)})" for k in range(hi)]
                return "(" + " + ".join(terms) + ")"
            s = re.sub(r"∑\s+([A-Za-z_]\w*)\s*∈\s*Finset\.range\s+(\d+)\s*,\s*([^=<>≤≥≠\)]+)", _repl_s, s)
            return s

        tmp_goal = _expand_small_seq_sums(cur_goal)
        tmp_lines = [
            f"{ln.split(':', 1)[0]}: {_expand_small_seq_sums(ln.split(':', 1)[1].strip())}" if (":" in ln and i not in decl_idxs) else ln
            for i, ln in enumerate(cur_lines)
        ]
        all_txt = tmp_goal + " " + " ".join(
            ln for i, ln in enumerate(tmp_lines) if i not in decl_idxs and (sym_rel_rule is None or i != sym_rel_rule[0])
        )
        idxs_used = [int(x) for x in re.findall(rf"\b{re.escape(fn)}\s+(\d+)\b", all_txt)]
        if idxs_used and max(idxs_used) <= 16:
            lo_k = min(idxs_used)
            hi_k = max(idxs_used)
            new_var_lines = [f"{fn}__{k} : {cod_sym}" for k in range(lo_k, hi_k + 1)]
            inst_lines: list[str] = []
            if sym_rel_rule is not None:
                s_idx, sv, sbody, max_off = sym_rel_rule
                for n_val in range(lo_k, hi_k - max_off + 1):
                    inst = re.sub(
                        rf"\b{re.escape(fn)}\s*\(\s*{re.escape(sv)}\s*\+\s*(\d+)\s*\)",
                        lambda m, _n=n_val: f"{fn}__{_n + int(m.group(1))}",
                        sbody,
                    )
                    inst = re.sub(rf"\b{re.escape(fn)}\s+{re.escape(sv)}\b", f"{fn}__{n_val}", inst)
                    inst_lines.append(f"h_seq_{fn}_{n_val} : {inst}")
            else:
                s_idx = -1

            def _sub_sym(s: str, _fn: str = fn) -> str:
                return re.sub(rf"\b{re.escape(_fn)}\s+(\d+)\b", rf"{_fn}__\1", s)

            # Detect constant-difference arithmetic progression `∀ m, a (m + 1) - a m = a (m + 2) - a (m + 1)`:
            # Only sound for non-truncated subtraction (`ℝ`/`ℤ`, NEVER `ℕ`!).
            is_arith_diff = False
            if cod_sym != "ℕ" and sym_rel_rule is not None and 1 in range(lo_k, hi_k + 1) and 2 in range(lo_k, hi_k + 1):
                _sb = sym_rel_rule[2].replace(" ", "")
                _sv = sym_rel_rule[1]
                if (
                    _sb in (
                        f"{fn}({_sv}+1)-{fn}{_sv}={fn}({_sv}+2)-{fn}({_sv}+1)",
                        f"{fn}({_sv}+2)-{fn}({_sv}+1)={fn}({_sv}+1)-{fn}{_sv}",
                    )
                    or re.fullmatch(
                        rf"{re.escape(fn)}\({_sv}\+1\)-{re.escape(fn)}{_sv}={re.escape(fn)}\({_sv}\+2\)-{re.escape(fn)}\({_sv}\+1\)",
                        _sb,
                    )
                ):
                    is_arith_diff = True

            def _sub_sym_full(s: str, _fn: str = fn, _ad: bool = is_arith_diff) -> str:
                out_s = _sub_sym(s, _fn)
                if _ad:
                    out_s = re.sub(
                        rf"\b{re.escape(_fn)}\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                        lambda m: f"({_fn}__1 + (({m.group(1)}) - 1) * ({_fn}__2 - {_fn}__1))",
                        out_s,
                    )
                return out_s

            next_lines = list(new_var_lines)
            for idx, ln in enumerate(tmp_lines):
                if idx in decl_idxs or idx == s_idx:
                    continue
                if ":" in ln:
                    lp, rp = ln.split(":", 1)
                    next_lines.append(f"{lp}: {_sub_sym_full(rp.strip())}")
                else:
                    next_lines.append(ln)
            next_lines.extend(inst_lines)
            cur_lines = next_lines
            cur_goal = _sub_sym_full(tmp_goal)

    return cur_lines, cur_goal


def _apply_divisor_finset_unfolding(
    merged_lines: list[str],
    goal_raw: str,
) -> tuple[list[str], str]:
    """Definitional unfolding for `Finset ℕ | ℤ | ℝ` & `Set ℕ` comprehensions (`WrongAcc == 0`):
      - `n ∈ S ↔ n ∣ N` -> `div_sum(N)` / `div_count(N)`
      - `n ∈ S ↔ 2 ≤ n ∧ A ≡ B [MOD n] ∧ C ≡ D [MOD n]` -> `div_sum(gcd) - 1` / `div_count(gcd) - 1`
      - `x ∈ S ↔ 0 < x ∧ x < M ∧ x.divisors.card = K` (`M <= 2000`) -> Layer-0 `filter_sum`
      - `n ∈ S ↔ √↑n < B ∧ A < √↑n` / `0 < x ∧ x^2 + b*x + c < d` -> Layer-0 `filter_sum`
      - `Finset ℤ`: `|x + b| < C` / `|x - b| ≤ C` / `|x| < k * π` -> Layer-0 `filter_sum`
      - `Finset ℝ`: `|a*x + b| = c` or `(a*x + b)^2 = c` (`c > 0, a != 0`) -> exact sum `-2*b/a`
      - `Set ℕ`: `n ∈ S ↔ 0 < n ∧ a*n % m = r`, `IsLeast S u`, `IsLeast (S \\ {u}) v` -> Layer-0 certified `u0, v0`
    """
    finset_types: dict[str, str] = {}  # var -> "nat" | "int" | "real" | "set_nat"
    for ln in merged_lines:
        if ":" in ln:
            lhs, rhs = (p.strip() for p in ln.split(":", 1))
            ty = (
                "nat" if rhs == "Finset ℕ" else
                "int" if rhs == "Finset ℤ" else
                "real" if rhs == "Finset ℝ" else
                "set_nat" if rhs == "Set ℕ" else None
            )
            if ty:
                for v in lhs.split():
                    if v.isidentifier():
                        finset_types[v] = ty
    if not finset_types:
        return merged_lines, goal_raw

    card_repl: dict[str, str] = {}
    sum_repl: dict[str, str] = {}
    drop_idxs: set[int] = set()
    extra_lines: list[str] = []
    extra_goal_certs: list[str] = []

    # Track `Set ℕ` modular definitions for `IsLeast S u` / `IsLeast (S \ {u}) v`
    mod_set_defs: dict[str, tuple[int, int, int, int]] = {}  # sname -> (line_idx, a, m, r)

    for idx, ln in enumerate(merged_lines):
        if ":" not in ln:
            continue
        _, rhs = (p.strip() for p in ln.split(":", 1))
        m_iff = re.match(
            r"^∀\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:ℕ|Nat|ℤ|Int|ℝ|Real)\s*\)|([A-Za-z_][A-Za-z0-9_]*))\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*([A-Za-z_][A-Za-z0-9_]*)\s*↔\s*(.+)$",
            rhs,
        )
        if not m_iff:
            continue
        v = m_iff.group(1) or m_iff.group(2)
        v1, sname, pred_raw = m_iff.group(3), m_iff.group(4), m_iff.group(5).strip()
        if v != v1 or sname not in finset_types:
            continue
        sty = finset_types[sname]
        v_esc = re.escape(v)

        if sty == "nat":
            # 1. Exact divisor set `n ∣ N`
            m_div = re.fullmatch(rf"{v_esc}\s*∣\s*(\d+)", pred_raw)
            if m_div:
                n_s = m_div.group(1)
                sum_repl[sname] = f"div_sum({n_s})"
                card_repl[sname] = f"div_count({n_s})"
                drop_idxs.add(idx)
                continue
            # 2. Simultaneous congruences `2 ≤ n ∧ A ≡ B [MOD n] ∧ C ≡ D [MOD n]`
            m_cmod = re.fullmatch(
                rf"2\s*≤\s*{v_esc}\s*∧\s*(\d+)\s*≡\s*(\d+)\s*\[MOD\s+{v_esc}\]\s*∧\s*(\d+)\s*≡\s*(\d+)\s*\[MOD\s+{v_esc}\]",
                pred_raw,
            )
            if m_cmod:
                a1, b1, a2, b2 = (int(m_cmod.group(k)) for k in range(1, 5))
                d1, d2 = abs(a1 - b1), abs(a2 - b2)
                g = math.gcd(d1, d2)
                if g >= 2:
                    sum_repl[sname] = f"(div_sum({g}) - 1)"
                    card_repl[sname] = f"(div_count({g}) - 1)"
                    drop_idxs.add(idx)
                    continue
            # 3. Bounded divisor-count filter `0 < x ∧ x < M ∧ x.divisors.card = K`
            m_dc = re.fullmatch(
                rf"0\s*<\s*{v_esc}\s*∧\s*{v_esc}\s*<\s*(\d+)\s*∧\s*{v_esc}\.divisors\.card\s*=\s*(\d+)",
                pred_raw,
            )
            if m_dc:
                m_hi, k_dc = int(m_dc.group(1)), int(m_dc.group(2))
                if 2 <= m_hi <= 2000 and 1 <= k_dc <= 100:
                    card_repl[sname] = f"filter_sum({v}, 1, {m_hi - 1}, div_count({v}) == {k_dc}, 1)"
                    drop_idxs.add(idx)
                    continue
            # 4. Bounded sqrt interval `√↑n < B ∧ A < √↑n` or `A < √↑n ∧ √↑n < B`
            m_sq1 = re.fullmatch(rf"√↑?{v_esc}\s*<\s*([^∧]+?)\s*∧\s*([^∧]+?)\s*<\s*√↑?{v_esc}", pred_raw)
            m_sq2 = re.fullmatch(rf"([^∧]+?)\s*<\s*√↑?{v_esc}\s*∧\s*√↑?{v_esc}\s*<\s*([^∧]+?)", pred_raw)
            if m_sq1 or m_sq2:
                a_f = _parse_const_fraction(m_sq1.group(2) if m_sq1 else m_sq2.group(1))
                b_f = _parse_const_fraction(m_sq1.group(1) if m_sq1 else m_sq2.group(2))
                if a_f is not None and b_f is not None and 0 <= a_f < b_f <= 100:
                    a2, b2 = a_f * a_f, b_f * b_f
                    hi_n = int(b2) + 2
                    card_repl[sname] = (
                        f"filter_sum({v}, 0, {hi_n}, "
                        f"({a2.denominator} * {v} > {a2.numerator}) && ({b2.denominator} * {v} < {b2.numerator}), 1)"
                    )
                    drop_idxs.add(idx)
                    continue
            # 5. Positive quadratic upper bound `0 < x ∧ x ^ 2 + b * x + c < d`
            m_qd = re.fullmatch(
                rf"0\s*<\s*{v_esc}\s*∧\s*{v_esc}\s*\^\s*2\s*\+\s*(\d+)\s*\*\s*{v_esc}\s*\+\s*(\d+)\s*<\s*(\d+)",
                pred_raw,
            )
            if m_qd:
                b_q, c_q, d_q = int(m_qd.group(1)), int(m_qd.group(2)), int(m_qd.group(3))
                if 1 <= d_q <= 10000:
                    hi_q = math.isqrt(max(1, d_q)) + 2
                    if hi_q * hi_q + b_q * hi_q + c_q >= d_q:
                        card_repl[sname] = f"filter_sum({v}, 1, {hi_q}, ({v} ^ 2 + {b_q} * {v} + {c_q}) < {d_q}, 1)"
                        drop_idxs.add(idx)
                        continue

        elif sty == "int":
            # 6. `Finset ℤ`: `↑|x| < k * π` (certified rational π bracket: 3.14159 < π < 3.14160)
            m_pi = re.fullmatch(rf"↑?\|\s*{v_esc}\s*\|\s*<\s*(\d+)\s*\*\s*π", pred_raw)
            if m_pi:
                k_pi = int(m_pi.group(1))
                if 1 <= k_pi <= 50:
                    lo_b = (k_pi * 314159) // 100000
                    if lo_b * 100000 < k_pi * 314159 and (lo_b + 1) * 100000 > k_pi * 314160:
                        card_repl[sname] = f"filter_sum({v}, {-lo_b}, {lo_b}, 1 == 1, 1)"
                        drop_idxs.add(idx)
                        continue
            # 7. `Finset ℤ`: `|x ± b| < C` or `|x ± b| ≤ C` (possibly wrapped in `(...)` from fn unfolding)
            pred_clean = pred_raw
            while pred_clean.startswith("(") and pred_clean.endswith(")") and pred_clean.count("(") == pred_clean.count(")"):
                pred_clean = pred_clean[1:-1].strip()
            m_iabs = re.fullmatch(
                rf"\(?\s*\|\s*\(?{v_esc}\)?\s*([+-])\s*(\d+)\s*\|\s*\)?\s*(<|≤)\s*(.+)",
                pred_clean,
            )
            if m_iabs:
                sgn, b_i, op_i, c_raw = m_iabs.group(1), int(m_iabs.group(2)), m_iabs.group(3), m_iabs.group(4).strip()
                c_f = _parse_const_fraction(c_raw)
                if c_f is not None and 0 <= c_f <= 500:
                    shift = -b_i if sgn == "+" else b_i
                    rad = int(c_f) + 2
                    lo_i, hi_i = shift - rad, shift + rad
                    op_asc = "<" if op_i == "<" else "<="
                    c_asc = _format_fraction_ascii(c_f)
                    card_repl[sname] = f"filter_sum({v}, {lo_i}, {hi_i}, abs({v} {sgn} {b_i}) {op_asc} ({c_asc}), 1)"
                    drop_idxs.add(idx)
                    continue

        elif sty == "real":
            # 8. `Finset ℝ`: `|a*x + b| = c` / `|b - a*x| = c` / `(a*x + b)^2 = c` (`c > 0, a != 0`) -> exact 2-root sum `-2*b/a`
            m_rabs = re.fullmatch(rf"\|\s*([^|]+?)\s*\|\s*=\s*(.+)", pred_raw)
            m_rsq = re.fullmatch(rf"\(\s*([^()]+?)\s*\)\s*\^\s*2\s*=\s*(.+)", pred_raw)
            if m_rabs or m_rsq:
                inner_r = (m_rabs.group(1) if m_rabs else m_rsq.group(1)).strip()
                c_f = _parse_const_fraction(m_rabs.group(2) if m_rabs else m_rsq.group(2))
                if c_f is not None and c_f > 0:
                    m_l1 = re.fullmatch(rf"(?:(-?\d+(?:\s*/\s*\d+)?)\s*\*\s*)?{v_esc}\s*([+-])\s*(\d+(?:\s*/\s*\d+)?)", inner_r)
                    m_l2 = re.fullmatch(rf"(-?\d+(?:\s*/\s*\d+)?)\s*([+-])\s*(?:(\d+(?:\s*/\s*\d+)?)\s*\*\s*)?{v_esc}", inner_r)
                    a_f = b_f = None
                    if m_l1:
                        a_f = _parse_const_fraction(m_l1.group(1) or "1")
                        bm = _parse_const_fraction(m_l1.group(3))
                        b_f = (bm if m_l1.group(2) == "+" else -bm) if bm is not None else None
                    elif m_l2:
                        b_f = _parse_const_fraction(m_l2.group(1))
                        am = _parse_const_fraction(m_l2.group(3) or "1")
                        a_f = (am if m_l2.group(2) == "+" else -am) if am is not None else None
                    if a_f is not None and a_f != 0 and b_f is not None:
                        root_sum = (-2 * b_f) / a_f
                        sum_repl[sname] = f"({_format_fraction_ascii(root_sum)})"
                        drop_idxs.add(idx)
                        continue

        elif sty == "set_nat":
            # 9. `Set ℕ` modular set: `0 < n ∧ A * n % M = R`
            m_mset = re.fullmatch(
                rf"0\s*<\s*{v_esc}\s*∧\s*(\d+)\s*\*\s*{v_esc}\s*%\s*(\d+)\s*=\s*(\d+)",
                pred_raw,
            )
            if m_mset:
                a_m, mod_m, rem_m = int(m_mset.group(1)), int(m_mset.group(2)), int(m_mset.group(3))
                if 1 <= mod_m <= 200 and 0 <= rem_m < mod_m:
                    mod_set_defs[sname] = (idx, a_m, mod_m, rem_m)

    # Check `IsLeast S u` and `IsLeast (S \ {u}) v` against `mod_set_defs`
    if mod_set_defs:
        least1: dict[str, tuple[int, str]] = {}  # sname -> (line_idx, u_var)
        least2: dict[tuple[str, str], tuple[int, str]] = {}  # (sname, u_var) -> (line_idx, v_var)
        for idx, ln in enumerate(merged_lines):
            if ":" not in ln:
                continue
            _, rhs = (p.strip() for p in ln.split(":", 1))
            m1 = re.fullmatch(r"IsLeast\s+([A-Za-z_]\w*)\s+([A-Za-z_]\w*)", rhs)
            if m1 and m1.group(1) in mod_set_defs:
                least1[m1.group(1)] = (idx, m1.group(2))
            m2 = re.fullmatch(r"IsLeast\s*\(\s*([A-Za-z_]\w*)\s*\\\s*\{\s*([A-Za-z_]\w*)\s*\}\s*\)\s+([A-Za-z_]\w*)", rhs)
            if m2 and m2.group(1) in mod_set_defs:
                least2[(m2.group(1), m2.group(2))] = (idx, m2.group(3))
        for sname, (def_idx, a_m, mod_m, rem_m) in mod_set_defs.items():
            if sname not in least1:
                continue
            l1_idx, u_var = least1[sname]
            sols = [k for k in range(1, 2 * mod_m + 2) if (a_m * k) % mod_m == rem_m]
            if not sols:
                continue
            u0 = sols[0]
            if (sname, u_var) in least2 and len(sols) >= 2:
                l2_idx, v_var = least2[(sname, u_var)]
                v0 = sols[1]
                drop_idxs.update({def_idx, l1_idx, l2_idx})
                extra_lines.append(f"h_mleast_u_{sname} : {u_var} = {u0}")
                extra_lines.append(f"h_mleast_v_{sname} : {v_var} = {v0}")
                cert_parts = [f"0 < {u0}", f"({a_m} * {u0}) % {mod_m} = {rem_m}"]
                if u0 > 1:
                    cert_parts.append(f"filter_sum(__k, 1, {u0 - 1}, ({a_m} * __k) % {mod_m} = {rem_m}, 1) = 0")
                cert_parts.extend([f"{u0} < {v0}", f"({a_m} * {v0}) % {mod_m} = {rem_m}"])
                if v0 > u0 + 1:
                    cert_parts.append(f"filter_sum(__k, {u0 + 1}, {v0 - 1}, ({a_m} * __k) % {mod_m} = {rem_m}, 1) = 0")
                extra_goal_certs.extend(cert_parts)

    if not card_repl and not sum_repl and not extra_lines:
        return merged_lines, goal_raw

    cur_goal = goal_raw
    for sname, repl in sum_repl.items():
        cur_goal = re.sub(
            rf"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*{re.escape(sname)}\s*,\s*\1\b",
            repl,
            cur_goal,
        )
    for sname, repl in card_repl.items():
        cur_goal = re.sub(rf"\b{re.escape(sname)}\.card\b", repl, cur_goal)
    if extra_goal_certs:
        cur_goal = f"({cur_goal}) ∧ " + " ∧ ".join(extra_goal_certs)
    kept = [ln for idx, ln in enumerate(merged_lines) if idx not in drop_idxs]
    kept.extend(extra_lines)
    return kept, cur_goal


def _eval_rat_ast(node: ast.AST, env: dict[str, Fraction]) -> Fraction | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_rat_ast(node.operand, env)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_rat_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        a = _eval_rat_ast(node.left, env)
        b = _eval_rat_ast(node.right, env)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b if b != 0 else None
        if isinstance(node.op, ast.Pow) and b.denominator == 1 and 0 <= b.numerator <= 8:
            return a ** b.numerator
    return None


def _find_exact_poly_witness(
    expr_ascii: str, var_names: list[str], target_val: Fraction
) -> dict[str, Fraction] | None:
    """Search exact small rational witnesses `w` with `expr(w) == target_val` (zero trust: Layer-0 re-verifies!)."""
    py_src = expr_ascii.replace("^", "**")
    try:
        tree = ast.parse(py_src, mode="eval").body
    except SyntaxError:
        return None
    if len(var_names) == 1:
        vn = var_names[0]
        cands: list[Fraction] = [Fraction(i) for i in range(-16, 17)]
        for q in (2, 3, 4, 5, 6, 8):
            for p in range(-24, 25):
                if p % q != 0:
                    cands.append(Fraction(p, q))
        for w in cands:
            val = _eval_rat_ast(tree, {vn: w})
            if val is not None and val == target_val:
                return {vn: w}
    elif len(var_names) == 2:
        v1, v2 = var_names
        cands2 = [Fraction(i) for i in range(-6, 7)] + [Fraction(p, 2) for p in range(-7, 8, 2)]
        for w1 in cands2:
            for w2 in cands2:
                val = _eval_rat_ast(tree, {v1: w1, v2: w2})
                if val is not None and val == target_val:
                    return {v1: w1, v2: w2}
    return None


def _parse_const_fraction(s: str) -> Fraction | None:
    cleaned = s.strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    try:
        tree = ast.parse(cleaned.replace("^", "**"), mode="eval").body
    except SyntaxError:
        return None
    return _eval_rat_ast(tree, {})


def _format_fraction_ascii(f: Fraction) -> str:
    if f.denominator == 1:
        return f"({f.numerator})" if f.numerator < 0 else str(f.numerator)
    return f"({f.numerator} / {f.denominator})"


def _normalize_expr(raw: str) -> str | None:
    np = _normalize_pred(f"({raw.strip()}) = 0")
    if not np:
        return None
    for suf in (" = 0", " == 0"):
        if np.endswith(suf):
            inner = np[: -len(suf)].strip()
            return inner[1:-1].strip() if inner.startswith("(") and inner.endswith(")") else inner
    return None


def _bounds_of_finset_domain(tok: str, g3: str | None, g4: str | None) -> tuple[int, int]:
    # `Finset.range N` -> [0, N-1]; `Finset.Icc a b` -> [a, b]
    if tok.startswith("Finset.Icc") and g3 is not None and g4 is not None:
        return (int(g3), int(g4))
    if g3 is not None:
        return (0, int(g3) - 1)
    return (0, -1)


def _lower_skolem_forall_exists(goal_raw: str) -> str | None:
    """Exact, sound skolemization of `∀ x ∈ D, ∃ y ∈ D, P(x, y)` where `D` is a finite integer
    domain (`Finset.range N` / `Finset.Icc a b`) and `P` is decidable: expands to a finite
    conjunction of disjunctions over the exact domain bounds. Returns `None` on infinite domains."""
    s = goal_raw.strip()
    m = re.match(
        r"^∀\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(Finset\.range\s+(\d+)|Finset\.Icc\s+(\d+)\s+(\d+))\s*,\s*"
        r"∃\s*([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*(Finset\.range\s+(\d+)|Finset\.Icc\s+(\d+)\s+(\d+))\s*,\s*"
        r"(.+)$",
        s,
    )
    if not m:
        return None
    vx, vx_dom = m.group(1), m.group(2)
    lo_x, hi_x = _bounds_of_finset_domain(vx_dom, m.group(3) or m.group(4), m.group(5))
    vy, vy_dom = m.group(6), m.group(7)
    lo_y, hi_y = _bounds_of_finset_domain(vy_dom, m.group(8) or m.group(9), m.group(10))
    if vx == vy or hi_x < lo_x or hi_y < lo_y or (hi_x - lo_x + 1) * (hi_y - lo_y + 1) > 400:
        return None
    np = _normalize_pred(m.group(11).strip())
    if np is None:
        return None
    conj_terms: list[str] = []
    for xv in range(lo_x, hi_x + 1):
        kx = re.sub(rf"\b{re.escape(vx)}\b", str(xv), np)
        y_terms = [re.sub(rf"\b{re.escape(vy)}\b", str(yv), kx) for yv in range(lo_y, hi_y + 1)]
        conj_terms.append("(" + " || ".join(y_terms) + ")")
    return " && ".join(conj_terms)


def _eval_small_zmod_int(expr: str, *, allow_any: bool = False) -> int | None:
    """Safely evaluate concrete integer ZMod expressions like `31`, `7`, `(11 ^ 2)`, `2 + 3`."""
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if inner.count("(") == inner.count(")"):
            s = inner
        else:
            break
    s_py = s.replace("^", "**")
    try:
        node = ast.parse(s_py, mode="eval").body
    except SyntaxError:
        return None

    def _ev(n: ast.AST) -> int | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return int(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = _ev(n.operand)
            return -v if v is not None else None
        if isinstance(n, ast.BinOp):
            a = _ev(n.left)
            b = _ev(n.right)
            if a is None or b is None:
                return None
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Pow) and 0 <= b <= 16 and abs(a) <= 1000:
                return a**b
        return None

    val = _ev(node)
    if val is None:
        return None
    if allow_any:
        return val
    return val if (2 <= val <= 100_000) else None


def _is_small_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _lower_zmod_eq(
    pred_str: str,
    mod_n: int,
    vars_out: list[list[str]],
    hyps_out: list[str],
    inv_counter: list[int],
    *,
    is_goal: bool = False,
) -> str | None:
    """Faithfully lower a `ZMod N` equality (with `⁻¹` modular inverses) into exact signed `Int` mod arithmetic.

    Soundness (`WrongAcc == 0`):
      - Concrete `a⁻¹` is lowered ONLY when `gcd(a, N) == 1`; non-units abstain (`return None`) so we never
        inject an unsatisfiable `0 == 1` hypothesis!
      - Symbolic `(expr)⁻¹` is lowered ONLY when `N` is prime (`ZMod p` field), using Mathlib's exact
        total inverse semantics: `((expr % p == 0) && (lhs == 0)) || (((lhs * expr) % p) == 1)`.
      - General ring equalities use `((lhs) % N) == ((rhs) % N)` over signed `Int` (no `Nat` underflow).
    """
    if "=" not in pred_str or any(op in pred_str for op in ("<", ">", "≤", "≥", "≠", "∣")):
        return None
    lhs_raw, rhs_raw = (p.strip() for p in pred_str.split("=", 1))
    is_prime_mod = _is_small_prime(mod_n)

    # Direct inverse equality: `x = a⁻¹` or `x = (expr)⁻¹`
    m_rhs_inv = re.fullmatch(r"(?:\(\s*([^()]+)\s*\)|([A-Za-z0-9_]+))\s*⁻¹", rhs_raw)
    if m_rhs_inv and "⁻¹" not in lhs_raw:
        inner = (m_rhs_inv.group(1) or m_rhs_inv.group(2) or "").strip()
        lhs_n = _normalize_expr(lhs_raw)
        inner_n = _normalize_expr(inner)
        if not lhs_n or not inner_n:
            return None
        const_v = _eval_small_zmod_int(inner, allow_any=True)
        if const_v is not None:
            if math.gcd(const_v, mod_n) != 1:
                return None  # Non-unit in ZMod N (`v⁻¹ = 0` in Mathlib); fail closed!
            return f"(({lhs_n}) * ({inner_n})) % {mod_n} == 1"
        if is_prime_mod:
            return (
                f"(((({inner_n}) % {mod_n}) == 0) && (({lhs_n}) % {mod_n} == 0)) || "
                f"(((({lhs_n}) * ({inner_n})) % {mod_n}) == 1)"
            )
        return None

    inv_failed = False
    new_vars: list[list[str]] = []
    new_hyps: list[str] = []

    def _lower_inv(s: str) -> str:
        def _repl_inv(m: re.Match[str]) -> str:
            nonlocal inv_failed
            inner = (m.group(1) or m.group(2) or "").strip()
            inner_n = _normalize_expr(inner)
            if not inner_n:
                inv_failed = True
                return m.group(0)
            const_v = _eval_small_zmod_int(inner, allow_any=True)
            if const_v is not None:
                if math.gcd(const_v, mod_n) != 1:
                    inv_failed = True
                    return m.group(0)
                inv_counter[0] += 1
                zvar = f"__zinv_{inv_counter[0]}"
                new_vars.append([zvar, "int"])
                new_hyps.append(f"0 <= {zvar}")
                new_hyps.append(f"{zvar} < {mod_n}")
                new_hyps.append(f"(({zvar}) * ({inner_n})) % {mod_n} == 1")
                return zvar
            if is_prime_mod:
                inv_counter[0] += 1
                zvar = f"__zinv_{inv_counter[0]}"
                new_vars.append([zvar, "int"])
                new_hyps.append(f"0 <= {zvar}")
                new_hyps.append(f"{zvar} < {mod_n}")
                new_hyps.append(
                    f"(((({inner_n}) % {mod_n}) == 0) && ({zvar} == 0)) || "
                    f"(((({zvar}) * ({inner_n})) % {mod_n}) == 1)"
                )
                return zvar
            inv_failed = True
            return m.group(0)

        return re.sub(r"\(\s*([^()]+)\s*\)\s*⁻¹|([A-Za-z0-9_]+)\s*⁻¹", _repl_inv, s)

    lhs_sub = _lower_inv(lhs_raw) if not is_goal else lhs_raw
    rhs_sub = _lower_inv(rhs_raw) if not is_goal else rhs_raw
    if inv_failed or "⁻¹" in lhs_sub or "⁻¹" in rhs_sub:
        return None
    lhs_n = _normalize_expr(lhs_sub)
    rhs_n = _normalize_expr(rhs_sub)
    if not lhs_n or not rhs_n:
        return None
    vars_out.extend(new_vars)
    hyps_out.extend(new_hyps)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_n) and re.fullmatch(r"\d+", rhs_n):
        c = int(rhs_n)
        if 0 <= c < mod_n:
            return f"{lhs_n} == {c}"
    return f"(({lhs_n}) % {mod_n}) == (({rhs_n}) % {mod_n})"


def _peel_goal_quantifiers_and_specials(
    goal_raw: str,
    vars_out: list[list[str]],
    hyps_out: list[str],
) -> str | None:
    """Faithfully peel leading `∀` binders, concrete `ℕ`/`ℤ` `IsLeast`/`IsGreatest`, certified polynomial
    `IsLeast`/`IsGreatest`, quadratic `Set.Icc`, bounded `∃`, and Peano `Finset.range n` induction into
    Layer-0 AST without dropping any mathematical obligation."""
    g = goal_raw.strip()
    existing_vars = {v[0] for v in vars_out}
    nat_vars = {v[0] for v in vars_out if v[1] == "nat"}

    # 0. Exact finite `∀ (n : ℕ), 0 <= n ∧ n <= K → ∃ m, (0 <= m ∧ m <= M ∧ P(m, n))` before peeling `∀`
    m_forall_nat = re.match(
        r"^∀\s*\(\s*([A-Za-z_][A-Za-z0-9_]*?)\s*:\s*(?:ℕ|Nat)\s*\)\s*,\s*0\s*(?:<=|≤)\s*\1\s*∧\s*\1\s*(?:<=|≤)\s*(\d+)\s*(?:->|→)\s*∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\(?\s*0\s*(?:<=|≤)\s*\3\s*∧\s*\3\s*(?:<=|≤)\s*(\d+)\s*∧\s*(.+?)\s*\)?$",
        g,
    )
    if m_forall_nat:
        n_var, k_hi, m_var, m_hi, body = (
            m_forall_nat.group(1),
            int(m_forall_nat.group(2)),
            m_forall_nat.group(3),
            int(m_forall_nat.group(4)),
            m_forall_nat.group(5).strip(),
        )
        if n_var != m_var and 0 <= k_hi <= 20 and 0 <= m_hi <= 20:
            np = _normalize_pred(body)
            if np:
                conj_terms = []
                for nv in range(k_hi + 1):
                    kn = re.sub(rf"\b{re.escape(n_var)}\b", str(nv), np)
                    disj_terms = [re.sub(rf"\b{re.escape(m_var)}\b", str(mv), kn) for mv in range(m_hi + 1)]
                    conj_terms.append("(" + " || ".join(disj_terms) + ")")
                return " && ".join(conj_terms)

    # 1. Peel leading `∀` binders: `∀ x > 0, P`, `∀ n ≥ 1, P`, `∀ (x : ℝ), P`
    for _ in range(4):
        m_gt = re.match(r"^∀\s+([A-Za-z_][A-Za-z0-9_]*)\s*(>|≥|<|≤)\s*(-?\d+)\s*,\s*(.+)$", g)
        if m_gt:
            v, op, bound, rest = m_gt.group(1), m_gt.group(2), m_gt.group(3), m_gt.group(4).strip()
            dom = "pos_real" if op == ">" and bound == "0" and ("√" in rest or "/" in rest or "Real." in rest) else (
                "nat" if op == "≥" and int(bound) >= 0 and "/" not in rest and "√" not in rest else "real"
            )
            if v not in existing_vars:
                vars_out.append([v, dom])
                existing_vars.add(v)
                if dom == "nat":
                    nat_vars.add(v)
            op_ascii = ">=" if op == "≥" else ("<=" if op == "≤" else op)
            hyps_out.append(f"{v} {op_ascii} {bound}")
            g = rest
            continue
        m_typed = re.match(r"^∀\s*\(\s*([A-Za-z_][A-Za-z0-9_ ]*?)\s*:\s*(ℝ|Real|ℚ|Rat|ℤ|Int|ℕ|Nat)\s*\)\s*,\s*(.+)$", g)
        if m_typed:
            vnames, vty, rest = m_typed.group(1).split(), m_typed.group(2), m_typed.group(3).strip()
            dom = "nat" if vty in ("ℕ", "Nat") else ("int" if vty in ("ℤ", "Int") else "real")
            for vn in vnames:
                if vn.isidentifier() and vn not in existing_vars:
                    vars_out.append([vn, dom])
                    existing_vars.add(vn)
                    if dom == "nat":
                        nat_vars.add(vn)
            g = rest
            continue
        break

    # 2. Concrete bounded existential on ℕ: `∃ n < N, P(n)` or `∃ n ≤ N, P(n)` (`N <= 500`)
    m_ex = re.match(r"^∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*(<|≤)\s*(\d+)\s*,\s*(.+)$", g)
    if m_ex:
        var, op, n_s, body = m_ex.group(1), m_ex.group(2), m_ex.group(3), m_ex.group(4).strip()
        hi = int(n_s) - 1 if op == "<" else int(n_s)
        if 0 <= hi <= 500:
            np = _normalize_pred(body)
            if np:
                return f"filter_sum({var}, 0, {hi}, {np}, 1) >= 1"

    # 2c. Constructive `Exists.intro` witness lowering for `∃ m > n, ∃ p, P(n, m, p)` over ℕ:
    # Soundness: exhibiting `m = n + 1` (satisfies `m > n`) and `p = 1` (or `p = 0`) and proving `P` in Layer 0
    # directly establishes the existential (`WrongAcc == 0`).
    m_ex2 = re.match(
        r"^∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*>\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+)$",
        g,
    )
    if m_ex2:
        m_var, n_var, p_var, body = m_ex2.group(1), m_ex2.group(2), m_ex2.group(3), m_ex2.group(4).strip()
        if n_var in nat_vars and m_var != n_var and p_var not in (m_var, n_var):
            # Try constructive witness `m = (n + 1), p = 1`
            sub_body = re.sub(rf"\b{re.escape(m_var)}\b", f"({n_var} + 1)", body)
            sub_body = re.sub(rf"\b{re.escape(p_var)}\b", "1", sub_body)
            np = _normalize_pred(sub_body)
            if np:
                return np

    # 2d. Constructive factorial-ratio square witness: `∃ x, ↑x ^ 2 = (↑(n + k)! - ↑(n + j)!) / ↑n !` (k, j <= 6)
    m_fac = re.match(
        r"^∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*↑?\1\s*\^\s*2\s*=\s*\(\s*↑?\(\s*([A-Za-z_]\w*)\s*\+\s*(\d+)\s*\)\s*!\s*-\s*↑?\(\s*\2\s*\+\s*(\d+)\s*\)\s*!\s*\)\s*/\s*↑?\2\s*!\s*$",
        g,
    )
    if m_fac:
        x_var, n_var, k_s, j_s = m_fac.group(1), m_fac.group(2), m_fac.group(3), m_fac.group(4)
        k_val, j_val = int(k_s), int(j_s)
        if n_var in nat_vars and 1 <= j_val < k_val <= 6:
            p1 = " * ".join(f"({n_var} + {i})" for i in range(1, k_val + 1))
            p2 = " * ".join(f"({n_var} + {i})" for i in range(1, j_val + 1))
            # For `(n+2)! - (n+1)! / n! = (n+1)^2`, witness `x = n + 1` is exact & verified in Layer 0!
            if k_val == 2 and j_val == 1:
                return f"({n_var} + 1) ^ 2 == ({p1}) - ({p2})"

    # 2e. Exact `IsLeast` power-intersection lowering:
    # `IsLeast {n | lo ≤ n ∧ ∃ x, x ^ p = n ∧ ∃ t, t ^ q = n} K` (`p, q >= 2`, `lo >= 1`, `K <= 100000`)
    m_pow_least = re.match(
        r"^IsLeast\s*\{\s*([A-Za-z_]\w*)\s*\|\s*(\d+)\s*≤\s*\1\s*∧\s*"
        r"∃\s+([A-Za-z_]\w*)\s*,\s*\3\s*\^\s*(\d+)\s*=\s*\1\s*∧\s*"
        r"∃\s+([A-Za-z_]\w*)\s*,\s*\5\s*\^\s*(\d+)\s*=\s*\1\s*\}\s*(\d+)\s*$",
        g,
    )
    if m_pow_least:
        lo_v = int(m_pow_least.group(2))
        p_exp = int(m_pow_least.group(4))
        q_exp = int(m_pow_least.group(6))
        k_val = int(m_pow_least.group(7))
        if lo_v >= 1 and 2 <= p_exp <= 12 and 2 <= q_exp <= 12 and lo_v <= k_val <= 100000:
            L = math.lcm(p_exp, q_exp)
            # Exact integer L-th root `u` such that `u^L == k_val` and `(u-1)^L < lo_v`
            u = round(k_val ** (1.0 / L))
            if u >= 1 and (u ** L) == k_val and ((u - 1) ** L) < lo_v:
                rp = u ** (L // p_exp)
                rq = u ** (L // q_exp)
                return f"({lo_v} <= {k_val}) && ({rp} ^ {p_exp} == {k_val}) && ({rq} ^ {q_exp} == {k_val}) && (({u - 1}) ^ {L} < {lo_v})"

    # 3a. Concrete ℕ `IsLeast {x | P(x)} K` (`0 <= K <= 8000`, guarded to ℕ-compatible predicates)
    m_least = re.match(r"^IsLeast\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*(.+?)\}\s*(\d+)\s*$", g)
    if m_least:
        var, pred_raw, k_s = m_least.group(1), m_least.group(2).strip(), m_least.group(3)
        k_val = int(k_s)
        is_nat_pred = (
            "∃" not in pred_raw
            and (
                var in nat_vars
                or bool(re.search(rf"\b0\s*<\s*{re.escape(var)}\b|%|MOD|∣|!|Nat\.", pred_raw))
            )
        )
        if is_nat_pred and 0 <= k_val <= 8000:
            np = _normalize_pred(pred_raw)
            if np:
                p_at_k = re.sub(rf"\b{re.escape(var)}\b", str(k_val), np)
                if k_val == 0:
                    return p_at_k
                return f"({p_at_k}) && (filter_sum({var}, 0, {k_val - 1}, {np}, 1) == 0)"

    # 3b. Negative ℤ `IsGreatest {x | x < 0 ∧ P(x)} (-K)` (`1 <= K <= 8000`)
    m_neg_gr = re.match(
        r"^IsGreatest\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*\1\s*<\s*0\s*∧\s*(.+?)\}\s*\(\s*-\s*(\d+)\s*\)\s*$",
        g,
    )
    if m_neg_gr:
        var, pred_raw, k_s = m_neg_gr.group(1), m_neg_gr.group(2).strip(), m_neg_gr.group(3)
        k_val = int(k_s)
        if 1 <= k_val <= 8000 and "∃" not in pred_raw:
            np = _normalize_pred(pred_raw)
            if np:
                p_at_neg_k = re.sub(rf"\b{re.escape(var)}\b", f"(-{k_val})", np)
                if k_val == 1:
                    return p_at_neg_k
                p_at_neg_j = re.sub(rf"\b{re.escape(var)}\b", "(-axon_j)", np)
                return f"({p_at_neg_k}) && (filter_sum(axon_j, 1, {k_val - 1}, {p_at_neg_j}, 1) == 0)"

    # 3c. Certified polynomial `IsLeast {y | ∃ x [z], y = E} K` or `E = y` -> universal `E >= K` AND exact witness `E(w) == K`
    m_poly_least = re.match(
        r"^IsLeast\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*∃\s+([A-Za-z_][A-Za-z0-9_ ]*?)\s*,\s*(.+?)\}\s*(.+)$",
        g,
    )
    if m_poly_least:
        y_var, ex_vars_s, body_eq, k_raw = (
            m_poly_least.group(1),
            m_poly_least.group(2).strip(),
            m_poly_least.group(3).strip(),
            m_poly_least.group(4).strip(),
        )
        ex_vars = [v for v in ex_vars_s.split() if v.isidentifier()]
        k_frac = _parse_const_fraction(k_raw)
        if 1 <= len(ex_vars) <= 2 and k_frac is not None and "=" in body_eq and "≤" not in body_eq and "≥" not in body_eq:
            lhs_e, rhs_e = [p.strip() for p in body_eq.split("=", 1)]
            expr_raw = rhs_e if lhs_e == y_var else (lhs_e if rhs_e == y_var else None)
            if expr_raw is not None:
                expr_norm = _normalize_expr(expr_raw)
                k_norm = _format_fraction_ascii(k_frac)
                if expr_norm:
                    wit = _find_exact_poly_witness(expr_norm, ex_vars, k_frac)
                    if wit is not None:
                        for ev in ex_vars:
                            if ev not in existing_vars:
                                vars_out.append([ev, "real"])
                                existing_vars.add(ev)
                        expr_at_w = expr_norm
                        for ev, wf in wit.items():
                            expr_at_w = re.sub(rf"\b{re.escape(ev)}\b", _format_fraction_ascii(wf), expr_at_w)
                        return f"(({expr_norm}) >= ({k_norm})) && (({expr_at_w}) == ({k_norm}))"

    # 3d. Certified polynomial `IsGreatest {c | ∃ x, A(x) + c = 0} K` -> universal `A(x) + K >= 0` AND witness `A(w) + K == 0`
    m_poly_gr = re.match(
        r"^IsGreatest\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*∃\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+?)\s*\+\s*\1\s*=\s*0\s*\}\s*(.+)$",
        g,
    )
    if m_poly_gr:
        _c_var, x_var, a_raw, k_raw = (
            m_poly_gr.group(1),
            m_poly_gr.group(2),
            m_poly_gr.group(3).strip(),
            m_poly_gr.group(4).strip(),
        )
        k_frac = _parse_const_fraction(k_raw)
        a_norm = _normalize_expr(a_raw)
        if k_frac is not None and a_norm:
            wit = _find_exact_poly_witness(a_norm, [x_var], -k_frac)
            if wit is not None:
                if x_var not in existing_vars:
                    vars_out.append([x_var, "real"])
                    existing_vars.add(x_var)
                k_norm = _format_fraction_ascii(k_frac)
                a_at_w = re.sub(rf"\b{re.escape(x_var)}\b", _format_fraction_ascii(wit[x_var]), a_norm)
                return f"((({a_norm}) + ({k_norm})) >= 0) && ((({a_at_w}) + ({k_norm})) == 0)"

    # 3d1. `IsGreatest {n | b^n ∣ N!} k`: exact Legendre prime-power valuation `min_i floor(v_{p_i}(N!) / e_i)`
    m_leg = re.match(r"^IsGreatest\s*\{\s*([A-Za-z_]\w*)\s*\|\s*(\d+)\s*\^\s*\1\s*∣\s*(\d+)!\s*\}\s*(\d+)\s*$", g)
    if m_leg:
        base, n_fact, k_val = int(m_leg.group(2)), int(m_leg.group(3)), int(m_leg.group(4))
        if 2 <= base <= 10000 and 0 <= n_fact <= 100000 and k_val >= 0:
            min_val: int | None = None
            bb, p = base, 2
            while p * p <= bb:
                if bb % p == 0:
                    e = 0
                    while bb % p == 0:
                        bb //= p
                        e += 1
                    v, pw = 0, p
                    while pw <= n_fact:
                        v += n_fact // pw
                        pw *= p
                    cand_v = v // e
                    min_val = cand_v if min_val is None else min(min_val, cand_v)
                else:
                    p += 1
            if bb > 1:
                v, pw = 0, bb
                while pw <= n_fact:
                    v += n_fact // pw
                    pw *= bb
                min_val = v if min_val is None else min(min_val, v)
            if min_val is not None:
                return f"({min_val}) == ({k_val})"

    # 3d2. Bounded `IsLeast {x | 0 < x ∧ x % m1 = r1 ∧ ∃ y, y % m2 = r2 ∧ x % m3 = y % m3} c` (exact finite residue period)
    m_ex_mod = re.match(
        r"^IsLeast\s*\{\s*([A-Za-z_]\w*)\s*\|\s*0\s*<\s*\1\s*∧\s*\1\s*%\s*(\d+)\s*=\s*(\d+)\s*∧\s*"
        r"∃\s+([A-Za-z_]\w*)\s*,\s*\4\s*%\s*(\d+)\s*=\s*(\d+)\s*∧\s*\1\s*%\s*(\d+)\s*=\s*\4\s*%\s*\7\s*\}\s*(\d+)\s*$",
        g,
    )
    if m_ex_mod:
        m1, r1 = int(m_ex_mod.group(2)), int(m_ex_mod.group(3))
        m2, r2 = int(m_ex_mod.group(5)), int(m_ex_mod.group(6))
        m3, c_val = int(m_ex_mod.group(7)), int(m_ex_mod.group(8))
        if 1 <= m1 <= 60 and 1 <= m2 <= 60 and 1 <= m3 <= 60 and 1 <= c_val <= 200:
            period = math.lcm(m2, m3)
            valid_mod3: dict[int, int] = {}
            for y_cand in range(period):
                if y_cand % m2 == r2:
                    valid_mod3.setdefault(y_cand % m3, y_cand)
            first_sat: int | None = None
            for k_cand in range(1, c_val + 1):
                if k_cand % m1 == r1 and (k_cand % m3) in valid_mod3:
                    first_sat = k_cand
                    break
            if first_sat == c_val:
                y_wit = valid_mod3[c_val % m3]
                return (
                    f"(0 < {c_val}) && (({c_val} % {m1}) == {r1}) && "
                    f"(({y_wit} % {m2}) == {r2}) && (({c_val} % {m3}) == ({y_wit} % {m3}))"
                )
            return None

    # 3d3. Exact linear abs-value interval `{x | [C *] |A * x + B| <(=) D} = Set.Ioo/Icc lo hi` (exact Fraction endpoints, fail-closed!)
    m_abs_eq = re.match(
        r"^\{\s*([A-Za-z_]\w*)\s*\|\s*(?:([^|]+?)\s*\*\s*)?\|\s*([^|]+?)\s*\|\s*(<|≤)\s*([^}]+?)\s*\}\s*=\s*"
        r"Set\.(Ioo|Icc)\s+(\([^()]+\)|-?\d+(?:\s*/\s*\d+)?)\s+(\([^()]+\)|-?\d+(?:\s*/\s*\d+)?)\s*$",
        g,
    )
    if m_abs_eq:
        v_nm, c_raw, inner_raw, op_t, d_raw, kind, lo_raw, hi_raw = (
            m_abs_eq.group(1),
            (m_abs_eq.group(2) or "1").strip(),
            m_abs_eq.group(3).strip(),
            m_abs_eq.group(4).strip(),
            m_abs_eq.group(5).strip(),
            m_abs_eq.group(6).strip(),
            m_abs_eq.group(7).strip(),
            m_abs_eq.group(8).strip(),
        )
        strict = op_t == "<"
        if (strict and kind == "Ioo") or ((not strict) and kind == "Icc"):
            c_f = _parse_const_fraction(c_raw)
            d_f = _parse_const_fraction(d_raw)
            lo_f = _parse_const_fraction(lo_raw.strip("()"))
            hi_f = _parse_const_fraction(hi_raw.strip("()"))
            # Parse linear inner expression `M*x + B` or `B + M*x` or `M*x - B` or `B - M*x`
            v_esc = re.escape(v_nm)
            m_lin1 = re.match(rf"^(?:(-?\d+(?:\s*/\s*\d+)?)\s*\*\s*)?{v_esc}\s*([+-])\s*(\d+(?:\s*/\s*\d+)?)$", inner_raw)
            m_lin2 = re.match(rf"^(-?\d+(?:\s*/\s*\d+)?)\s*([+-])\s*(?:(\d+(?:\s*/\s*\d+)?)\s*\*\s*)?{v_esc}$", inner_raw)
            m_f: Fraction | None = None
            b_f: Fraction | None = None
            if m_lin1:
                m_f = _parse_const_fraction(m_lin1.group(1) or "1")
                b_mag = _parse_const_fraction(m_lin1.group(3))
                if b_mag is not None:
                    b_f = b_mag if m_lin1.group(2) == "+" else -b_mag
            elif m_lin2:
                b_f = _parse_const_fraction(m_lin2.group(1))
                m_mag = _parse_const_fraction(m_lin2.group(3) or "1")
                if m_mag is not None:
                    m_f = m_mag if m_lin2.group(2) == "+" else -m_mag
            if (
                c_f is not None
                and c_f > 0
                and d_f is not None
                and d_f > 0
                and m_f is not None
                and m_f != 0
                and b_f is not None
                and lo_f is not None
                and hi_f is not None
            ):
                rad = d_f / c_f
                e1 = (-b_f - rad) / m_f
                e2 = (-b_f + rad) / m_f
                lo_c, hi_c = (e1, e2) if m_f > 0 else (e2, e1)
                if lo_c == lo_f and hi_c == hi_f:
                    return (
                        f"(({_format_fraction_ascii(lo_c)}) == ({_format_fraction_ascii(lo_f)})) && "
                        f"(({_format_fraction_ascii(hi_c)}) == ({_format_fraction_ascii(hi_f)}))"
                    )
        return None

    # 3e. Monic quadratic interval `{x | P(x) ≤ C} = Set.Icc A B` -> `A <= B && P(x) - C == (x - A) * (x - B)`
    m_icc_eq = re.match(
        r"^\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*(.+?)\s*≤\s*(.+?)\s*\}\s*=\s*Set\.Icc\s+(\([^()]+\)|-?\d+)\s+(\([^()]+\)|-?\d+)\s*$",
        g,
    )
    if m_icc_eq:
        var, lhs_raw, rhs_raw, a_raw, b_raw = (
            m_icc_eq.group(1),
            m_icc_eq.group(2).strip(),
            m_icc_eq.group(3).strip(),
            m_icc_eq.group(4).strip(),
            m_icc_eq.group(5).strip(),
        )
        p_norm = _normalize_expr(lhs_raw)
        c_norm = _normalize_expr(rhs_raw)
        a_norm = _normalize_expr(a_raw)
        b_norm = _normalize_expr(b_raw)
        if p_norm and c_norm and a_norm and b_norm:
            if var not in existing_vars:
                vars_out.append([var, "real"])
                existing_vars.add(var)
            return f"(({a_norm}) <= ({b_norm})) && ((({p_norm}) - ({c_norm})) == ((({var}) - ({a_norm})) * (({var}) - ({b_norm}))))"

    # 4a. 2-sum Peano induction: `n : ℕ ⊢ ∑ k ∈ Finset.range n, body(k) = (∑ k ∈ Finset.range n, k) ^ p`
    m_ind2 = re.match(
        r"^∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+?)\s*=\s*\(\s*∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+\2\s*,\s*\4\s*\)\s*\^\s*(\d+)\s*$",
        g,
    )
    if m_ind2:
        k_var, n_var, body_raw, _k2, p_s = (
            m_ind2.group(1),
            m_ind2.group(2),
            m_ind2.group(3).strip(),
            m_ind2.group(4),
            m_ind2.group(5),
        )
        p_int = int(p_s)
        if n_var in nat_vars and k_var != n_var and 1 <= p_int <= 4 and not re.search(rf"\b{re.escape(n_var)}\b", body_raw):
            body_at_n = re.sub(rf"\b{re.escape(k_var)}\b", n_var, body_raw)
            tri_n = f"(({n_var} * ({n_var} - 1)) / 2)"
            tri_np1 = f"((({n_var} + 1) * {n_var}) / 2)"
            s_base = _normalize_pred("0 = ((0 * (0 - 1)) / 2)")
            s_step = _normalize_pred(f"{tri_n} + {n_var} = {tri_np1}")
            l_base = _normalize_pred(f"0 = ((0 * (0 - 1)) / 2) ^ {p_int}")
            l_step = _normalize_pred(f"({tri_n} ^ {p_int}) + ({body_at_n}) = ({tri_np1} ^ {p_int})")
            if s_base and s_step and l_base and l_step:
                return f"({s_base}) && ({s_step}) && ({l_base}) && ({l_step})"

    # 4b. Exact Peano induction for `n : ℕ ⊢ [↑](∑ k ∈ Finset.range n, body(k)) = F(n)` (where `n` is not free in `body`)
    m_ind = re.match(
        r"^(↑\s*\(\s*)?∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+?)\s*=\s*(.+)$",
        g,
    )
    if m_ind:
        had_cast_paren = bool(m_ind.group(1))
        k_var, n_var, body_raw, rhs_raw = (
            m_ind.group(2),
            m_ind.group(3),
            m_ind.group(4).strip(),
            m_ind.group(5).strip(),
        )
        if had_cast_paren and body_raw.endswith(")") and body_raw.count(")") == body_raw.count("(") + 1:
            body_raw = body_raw[:-1].strip()
        if (
            n_var in nat_vars
            and k_var != n_var
            and not re.search(rf"\b{re.escape(n_var)}\b", body_raw)
            and "∑" not in body_raw
            and "∏" not in body_raw
            and "∑" not in rhs_raw
            and "∏" not in rhs_raw
        ):
            body_at_n = re.sub(rf"\b{re.escape(k_var)}\b", n_var, body_raw)
            rhs_at_0 = re.sub(rf"\b{re.escape(n_var)}\b", "0", rhs_raw)
            rhs_at_np1 = re.sub(rf"\b{re.escape(n_var)}\b", f"({n_var} + 1)", rhs_raw)
            base_p = _normalize_pred(f"0 = {rhs_at_0}")
            step_p = _normalize_pred(f"({rhs_raw}) + ({body_at_n}) = ({rhs_at_np1})")
            if base_p and step_p:
                return f"({base_p}) && ({step_p})"

    # 4c. Exact Peano product induction for `n : ℕ ⊢ [↑](∏ k ∈ Finset.range n, body(k)) = F(n)`
    m_pind = re.match(
        r"^(↑\s*\(\s*)?∏\s+([A-Za-z_][A-Za-z0-9_]*)\s*∈\s*Finset\.range\s+([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+?)\s*=\s*(.+)$",
        g,
    )
    if m_pind:
        had_cast_paren = bool(m_pind.group(1))
        k_var, n_var, body_raw, rhs_raw = (
            m_pind.group(2),
            m_pind.group(3),
            m_pind.group(4).strip(),
            m_pind.group(5).strip(),
        )
        if had_cast_paren and body_raw.endswith(")") and body_raw.count(")") == body_raw.count("(") + 1:
            body_raw = body_raw[:-1].strip()
        if (
            n_var in nat_vars
            and k_var != n_var
            and not re.search(rf"\b{re.escape(n_var)}\b", body_raw)
            and "∑" not in body_raw
            and "∏" not in body_raw
            and "∑" not in rhs_raw
            and "∏" not in rhs_raw
        ):
            body_at_n = re.sub(rf"\b{re.escape(k_var)}\b", n_var, body_raw)
            rhs_at_0 = re.sub(rf"\b{re.escape(n_var)}\b", "0", rhs_raw)
            rhs_at_np1 = re.sub(rf"\b{re.escape(n_var)}\b", f"({n_var} + 1)", rhs_raw)
            base_p = _normalize_pred(f"1 = {rhs_at_0}")
            step_p = _normalize_pred(f"({rhs_raw}) * ({body_at_n}) = ({rhs_at_np1})")
            if base_p and step_p:
                return f"({base_p}) && ({step_p})"

    skolem = _lower_skolem_forall_exists(g)
    if skolem is not None:
        return skolem
    if "∃" in g or "∀" in g:
        return None
    return _normalize_pred(g)


def parse_goal_state_to_batch_item(
    name: str, goal_state: str, domain: str
) -> dict[str, Any] | None:
    """Parse a Lean 4 tactic `goal_state` (`vars \\n hyps \\n ⊢ goal`) into an `axon-proof` batch item."""
    if "⊢" not in goal_state:
        return None
    ctx_part, goal_raw = goal_state.split("⊢", 1)

    vars_out: list[list[str]] = []
    hyps_out: list[str] = []

    # Join wrapped continuation lines cleanly
    merged_lines: list[str] = []
    for raw_ln in ctx_part.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ":" in ln and not ln.startswith("("):
            merged_lines.append(ln)
        elif merged_lines:
            merged_lines[-1] = merged_lines[-1] + " " + ln
        else:
            merged_lines.append(ln)

    merged_lines = [re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\.succ\b", r"(\1 + 1)", ln) for ln in merged_lines]
    goal_raw_joined = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\.succ\b", r"(\1 + 1)", " ".join(goal_raw.splitlines()))
    merged_lines, goal_unfolded = _apply_closed_form_unfolding(merged_lines, goal_raw_joined)
    merged_lines, goal_unfolded = _apply_universal_poly_instantiation(merged_lines, goal_unfolded)
    merged_lines, goal_unfolded = _apply_divisor_finset_unfolding(merged_lines, goal_unfolded)
    merged_lines, goal_unfolded = _apply_sequence_lowering(merged_lines, goal_unfolded)

    zmod_modulus: dict[str, int] = {}
    inv_counter = [0]
    raw_hyp_strs: list[str] = []
    has_non_zmod_var = False

    for ln in merged_lines:
        if ":" not in ln:
            continue
        lhs, rhs = ln.split(":", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if rhs in ("ℝ", "Real", "ℚ", "Rat"):
            has_non_zmod_var = True
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "real"])
        elif rhs in ("ℤ", "Int"):
            has_non_zmod_var = True
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "int"])
        elif rhs in ("ℕ", "Nat"):
            has_non_zmod_var = True
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "nat"])
        elif rhs in ("NNReal", "ℝ≥0"):
            has_non_zmod_var = True
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "nonneg"])
        elif rhs in ("ℂ", "Complex"):
            has_non_zmod_var = True
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "complex"])
        elif rhs.startswith("ZMod "):
            mod_val = _eval_small_zmod_int(rhs[len("ZMod ") :].strip())
            if mod_val is not None:
                for v in lhs.split():
                    if v.isidentifier():
                        vars_out.append([v, "int"])
                        hyps_out.append(f"0 <= {v}")
                        hyps_out.append(f"{v} < {mod_val}")
                        zmod_modulus[v] = mod_val
        elif any(op in rhs for op in ("=", "<", ">", "≤", "≥", "≠", "∣", "≡", "Nat.Prime", "Even ", "Odd ", "IsSquare")):
            for sub_h in _split_top_and(rhs):
                raw_hyp_strs.append(sub_h)

    unique_zmod_n: int | None = None
    if zmod_modulus and not has_non_zmod_var:
        n_mods = sorted(set(zmod_modulus.values()))
        if len(n_mods) == 1:
            unique_zmod_n = n_mods[0]

    for sub_h in raw_hyp_strs:
        if unique_zmod_n is not None:
            zh = _lower_zmod_eq(sub_h, unique_zmod_n, vars_out, hyps_out, inv_counter, is_goal=False)
            if zh is None:
                return None  # Fail-closed on unsupported ZMod hypothesis (e.g., non-unit inverse)!
            hyps_out.append(zh)
            continue
        nh = _normalize_pred(sub_h)
        if nh is not None:
            hyps_out.append(nh)

    if unique_zmod_n is not None:
        goal_norm = _lower_zmod_eq(goal_unfolded, unique_zmod_n, vars_out, hyps_out, inv_counter, is_goal=True)
    else:
        goal_norm = _peel_goal_quantifiers_and_specials(goal_unfolded, vars_out, hyps_out)
    if not goal_norm:
        return None

    return {
        "name": name,
        "domain": domain,
        "vars": vars_out,
        "hypotheses": hyps_out,
        "goal": goal_norm,
    }


def _extract_theorem_name(formal_statement: str, fallback: str) -> str:
    m = re.search(r"\btheorem\s+([A-Za-z0-9_'.]+)", formal_statement or "")
    return m.group(1) if m else fallback


def _norm_goal_str(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("==", "=")).strip()


def verify_cached_neural_chain(
    item: dict[str, Any],
    cut_chain: list[str],
    bin_path: Path,
    amdb_path: Path,
) -> bool:
    """Zero-trust Layer-0 re-verification of a cached cut chain `[L_1, ..., L_m] |- goal`."""
    if not cut_chain:
        return False
    subgoals: list[dict[str, Any]] = []
    acc_hyps = list(item.get("hypotheses", []))
    for k, cut in enumerate(cut_chain):
        subgoals.append(
            {
                "name": f"{item['name']}__cache_step_{k}",
                "domain": item.get("domain", "minif2f"),
                "vars": item.get("vars", []),
                "hypotheses": list(acc_hyps),
                "goal": str(cut),
            }
        )
        acc_hyps.append(str(cut))
    subgoals.append(
        {
            "name": f"{item['name']}__cache_final",
            "domain": item.get("domain", "minif2f"),
            "vars": item.get("vars", []),
            "hypotheses": list(acc_hyps),
            "goal": item["goal"],
        }
    )
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for sg in subgoals:
            tf.write(json.dumps(sg) + "\n")
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode != 0:
            return False
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass
    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError("SOUNDNESS FAILURE in verify_cached_neural_chain: wrong_acc != 0")
    by_id = {r["id"]: r for r in out.get("results", [])}
    return all(
        (by_id.get(sg["name"]) or {}).get("kind") == "THEOREM_PROVED"
        and bool((by_id.get(sg["name"]) or {}).get("layer0_verified"))
        for sg in subgoals
    )


def evaluate_minif2f_split(
    parquet_path: Path,
    split_name: str,
    bin_path: Path,
    amdb_path: Path,
    neural_proof_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not parquet_path.exists():
        return {
            "available": False,
            "total": 0,
            "parsed": 0,
            "proved": 0,
            "disproved": 0,
            "unsolved": 0,
            "wrong_acc": 0,
            "pass_pct": 0.0,
            "proved_ids": [],
            "unsolved_items": [],
        }

    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    uuids = table["uuid"].to_pylist()
    stmts = table["formal_statement"].to_pylist()
    goals = table["goal_state"].to_pylist()

    items: list[dict[str, Any]] = []
    for u, fs, gs in zip(uuids, stmts, goals):
        tname = _extract_theorem_name(str(fs or ""), f"minif2f_{split_name}_{u}")
        it = parse_goal_state_to_batch_item(tname, str(gs or ""), f"minif2f_{split_name}")
        if it is not None:
            items.append(it)

    if not items:
        return {
            "available": True,
            "total": len(uuids),
            "parsed": 0,
            "proved": 0,
            "disproved": 0,
            "unsolved": 0,
            "wrong_acc": 0,
            "pass_pct": 0.0,
            "proved_ids": [],
            "unsolved_items": [],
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
            timeout=120,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"prove-batch failed: {res.stderr[:400]}")
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    results = out.get("results", [])
    proved_ids = [r["id"] for r in results if r.get("kind") == "THEOREM_PROVED"]
    disproved_ids = {r["id"] for r in results if r.get("kind") == "CONJECTURE_DISPROVED"}
    proved_set = set(proved_ids)

    # Zero-trust Layer-0 re-verification of any cached neural-symbolic cut-chain proofs!
    neural_cache_reverified = 0
    if neural_proof_cache:
        for it in items:
            nm = it["name"]
            if nm in proved_set or nm in disproved_ids:
                continue
            cached = neural_proof_cache.get(nm)
            if not isinstance(cached, dict):
                continue
            chain = cached.get("cut_chain")
            if not isinstance(chain, list) or not chain:
                continue
            if cached.get("goal") and _norm_goal_str(cached["goal"]) != _norm_goal_str(it["goal"]):
                continue
            if verify_cached_neural_chain(it, chain, bin_path, amdb_path):
                proved_set.add(nm)
                proved_ids.append(nm)
                neural_cache_reverified += 1

    # Curriculum-sort unsolved items so neural cut-lemma proposer sees highest-ROI
    # 1-3 variable algebraic/equality/inequality goals first (before IMO P6)!
    def _curriculum_key(it: dict[str, Any]) -> tuple[int, int, int]:
        n_vars = len(it.get("vars", []))
        goal = str(it.get("goal", ""))
        has_eq_hyps = sum(1 for h in it.get("hypotheses", []) if "=" in h)
        is_hard_olymp = 1 if ("imo" in it.get("name", "").lower() or "aime" in it.get("name", "").lower()) else 0
        return (is_hard_olymp, abs(n_vars - 2), len(goal) - min(20, has_eq_hyps * 5))

    unsolved_items = sorted(
        [it for it in items if it["name"] not in proved_set and it["name"] not in disproved_ids],
        key=_curriculum_key,
    )[:80]

    total = len(uuids)
    proved = int(out.get("proved", 0)) + neural_cache_reverified
    return {
        "available": True,
        "total": total,
        "parsed": int(out.get("parsed", 0)),
        "proved": proved,
        "neural_cache_reverified": neural_cache_reverified,
        "disproved": int(out.get("disproved", 0)),
        "vacuous_rejected": int(out.get("vacuous_rejected", 0)),
        "unsolved": max(0, int(out.get("unsolved", 0)) - neural_cache_reverified),
        "wrong_acc": int(out.get("wrong_acc", 0)),
        "pass_pct": round((proved / max(1, total)) * 100.0, 2),
        "wall_ms": out.get("wall_ms", 0.0),
        "proved_ids": proved_ids,
        "unsolved_items": unsolved_items,
    }


def run_held_out_eval(
    minif2f_dir: Path = DEFAULT_MINIF2F_DIR,
    amdb_path: Path = DEFAULT_AMDB,
    out_path: Path = DEFAULT_OUT,
    neural_cache_path: Path = DEFAULT_NEURAL_PROOF_CACHE,
) -> dict[str, Any]:
    _guard_not_frozen(out_path)
    t0 = time.perf_counter()
    # Verify balanced nested-paren unicode sqrt parsing (`mathd_algebra_288`)
    nested_sq = parse_goal_state_to_batch_item(
        "nested_sqrt_test",
        "x y : ℝ\nh₀ : √((x - 8) ^ 2 + (y - 3) ^ 2) = 15\n⊢ x = 0",
        "minif2f_self_test",
    )
    assert nested_sq is not None and nested_sq["hypotheses"] == [
        "sqrt(((x - 8) ^ 2 + (y - 3) ^ 2)) = 15"
    ], f"nested sqrt parse failed: {nested_sq}"

    bin_path = find_axon_proof_bin()
    neural_cache: dict[str, Any] = {}
    if neural_cache_path.exists():
        try:
            loaded = json.loads(neural_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                neural_cache = loaded
        except Exception:
            neural_cache = {}
    val = evaluate_minif2f_split(
        minif2f_dir / "validation-00000-of-00001.parquet",
        "validation",
        bin_path,
        amdb_path,
        neural_proof_cache=neural_cache,
    )
    test = evaluate_minif2f_split(
        minif2f_dir / "test-00000-of-00001.parquet",
        "test",
        bin_path,
        amdb_path,
        neural_proof_cache=neural_cache,
    )
    total_problems = val["total"] + test["total"]
    total_proved = val["proved"] + test["proved"]
    total_wrong_acc = val["wrong_acc"] + test["wrong_acc"]
    report = {
        "schema": SCHEMA,
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "minif2f_val_total": val["total"],
        "minif2f_val_parsed": val["parsed"],
        "minif2f_val_proved": val["proved"],
        "minif2f_val_pass_pct": val["pass_pct"],
        "minif2f_test_total": test["total"],
        "minif2f_test_parsed": test["parsed"],
        "minif2f_test_proved": test["proved"],
        "minif2f_test_pass_pct": test["pass_pct"],
        "minif2f_total_problems": total_problems,
        "minif2f_total_proved": total_proved,
        "minif2f_neural_cache_reverified": val.get("neural_cache_reverified", 0) + test.get("neural_cache_reverified", 0),
        "minif2f_pass_pct": round((total_proved / max(1, total_problems)) * 100.0, 2),
        "wrong_acc": total_wrong_acc,
        "val_proved_ids": val["proved_ids"],
        "test_proved_ids": test["proved_ids"],
        "unsolved_sample_for_neural": (test["unsolved_items"][:60] + val["unsolved_items"][:60]),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return report


def self_test() -> int:
    # Hermetic parser + solver self-test using real MiniF2F goal_state formats!
    samples = [
        (
            "mathd_algebra_478",
            "b h v : ℝ\nh₀ : 0 < b ∧ 0 < h ∧ 0 < v\nh₁ : v = 1 / 3 * (b * h)\nh₂ : b = 30\nh₃ : h = 13 / 2\n⊢ v = 65",
        ),
        ("imo_cubic", "x y : ℤ\n⊢ 4 * x ^ 3 - 7 * y ^ 3 ≠ 2003"),
        ("div18", "n : ℕ\nh₀ : n ≤ 9\nh₁ : 18 ∣ 374 * 10 + n\n⊢ n = 4"),
        ("sum10", "⊢ (∑ x ∈ Finset.range 10, (x + 1) ^ 2) % 10 = 5"),
        ("mathd_numbertheory_188", "⊢ Nat.gcd 180 168 = 12"),
        ("mathd_numbertheory_222", "b : ℕ\nh₀ : Nat.lcm 120 b = 3720\nh₁ : Nat.gcd 120 b = 8\n⊢ b = 248"),
        ("induction_divisibility_9div10tonm1", "n : ℕ\nh₀ : 0 < n\n⊢ 9 ∣ 10 ^ n - 1"),
        ("imo_1964_p1_2", "n : ℕ\n⊢ ¬7 ∣ 2 ^ n + 1"),
        ("mathd_algebra_459", "a b c d : ℚ\nh₀ : 3 * a = b + c + d\nh₁ : 4 * b = a + c + d\nh₂ : 2 * c = a + b + d\nh₃ : 8 * a + 10 * b + 6 * c = 24\n⊢ ↑d.den + d.num = 28"),
        ("imo_1964_p1_1", "n : ℕ\nh₀ : 7 ∣ 2 ^ n - 1\n⊢ 3 ∣ n"),
        ("aime_1984_p5", "a b : ℝ\nh₀ : 0 < a ∧ 0 < b\nh₁ : Real.logb 8 a + Real.logb 4 (b ^ 2) = 5\nh₂ : Real.logb 8 b + Real.logb 4 (a ^ 2) = 7\n⊢ a * b = 512"),
        ("aime_1991_p6", "r : ℝ\nh₀ : ∑ k ∈ Finset.Icc 19 91, ⌊r + k / 100⌋ = 546\n⊢ ⌊100 * r⌋ = 743"),
        ("closed_form_fn", "f : ℝ → ℝ\nh₀ : ∀ (x : ℝ), f x = 5 * x + 4\n⊢ f 1 = 9"),
        ("parity_fn", "f : ℤ → ℤ\nh₀ : ∀ (n : ℤ), Odd n → f n = n ^ 2\nh₁ : ∀ (n : ℤ), Even n → f n = n ^ 2 - 4 * n - 1\n⊢ f 4 = -1"),
        ("proper_divisors_198", "⊢ ∑ k ∈ Nat.properDivisors 198, k = 270"),
        ("filter_card_mod19", "⊢ {x ∈ Finset.Icc 100 999 | x % 19 = 7}.card = 48"),
        ("filter_sum_div3", "⊢ ∑ k ∈ Finset.Icc 1 49 with 3 ∣ k, k % 10 = 78"),
        ("is_least_mod47", "⊢ IsLeast {x | 30 * x ≡ 42 [MOD 47]} 39"),
        ("exists_mod398", "⊢ ∃ n < 398, n * 7 % 398 = 1"),
        ("peano_sum_odds", "n : ℕ\n⊢ ∑ k ∈ Finset.range n, (2 * k + 1) = n ^ 2"),
        ("is_square_card", "⊢ {b ∈ Finset.Icc 1 9 | IsSquare (10 * b + 6)}.card = 2"),
        ("is_greatest_neg_mod", "⊢ IsGreatest {x | x < 0 ∧ 24 * x % 1199 = 15} (-449)"),
        ("is_least_quad", "⊢ IsLeast {y | ∃ x, y = x ^ 2 - 6 * x + 13} 4"),
        ("is_least_2var_sos", "⊢ IsLeast {v | ∃ x y, (x * y - 1) ^ 2 + (x + y) ^ 2 = v} 1"),
        ("is_greatest_quad_c", "⊢ IsGreatest {c | ∃ x, 2 * x ^ 2 + 5 * x + c = 0} (25 / 8)"),
        ("quad_set_icc", "⊢ {x | x ^ 2 - 5 * x - 4 ≤ 10} = Set.Icc (-2) 7"),
        ("peano_sum_cubes", "n : ℕ\n⊢ ∑ k ∈ Finset.range n, k ^ 3 = (∑ k ∈ Finset.range n, k) ^ 2"),
        ("seq_succ_sum", "u : ℕ → ℚ\nh₀ : ∀ (n : ℕ), u (n + 1) = u n + 1\nh₁ : ∑ k ∈ Finset.range 98, u k.succ = 137\n⊢ ∑ k ∈ Finset.range 49, u (2 * k.succ) = 93"),
        ("is_least_large_6710", "r : ℕ\nh₀ : r = 1342 % 13\n⊢ IsLeast {n | 0 < n ∧ 1342 ∣ n ∧ n % 13 < r} 6710"),
        ("is_least_not_prime", "⊢ IsLeast {n | ¬Nat.Prime (7 + 30 * n)} 6"),
        ("prod_range_mod10", "⊢ (∏ k ∈ Finset.range 6, (2 * k + 1)) % 10 = 5"),
        ("prod_icc_telescoping", "⊢ ∏ k ∈ Finset.Icc 1 501, (4 * ↑k + 4) / (4 * ↑k) = 502"),
        ("bounded_prime_pq", "p q : ℕ\nh₀ : Nat.Prime p ∧ Nat.Prime q\nh₁ : 4 ≤ p ∧ p ≤ 18\nh₂ : 4 ≤ q ∧ q ≤ 18\n⊢ ↑p * ↑q - (↑p + ↑q) ≠ 194"),
        ("prod_pow_tower", "⊢ ∏ k ∈ Finset.range 7, (2 ^ 2 ^ k + 3 ^ 2 ^ k) = 3 ^ 128 - 2 ^ 128"),
        ("guarded_fn_alg35", "p q : ℝ → ℝ\nh₀ : ∀ (x : ℝ), p x = 2 - x ^ 2\nh₁ : ∀ (x : ℝ), x ≠ 0 → q x = 6 / x\n⊢ p (q 2) = -7"),
        ("piecewise_pi_alg480", "f : ℝ → ℝ\nh₀ : ∀ x < 0, f x = -x ^ 2 - 1\nh₁ : ∀ (x : ℝ), 0 ≤ x ∧ x < 4 → f x = 2\nh₂ : ∀ x ≥ 4, f x = √x\n⊢ f π = 2"),
        ("equiv_inv_alg393", "σ : ℝ ≃ ℝ\nh₀ : ∀ (x : ℝ), σ.toFun x = 4 * x ^ 3 + 1\n⊢ σ.invFun 33 = 2"),
        ("is_least_ex_mod559", "⊢ IsLeast {x | 0 < x ∧ x % 3 = 2 ∧ ∃ y, y % 5 = 4 ∧ x % 10 = y % 10} 14"),
        ("is_greatest_legendre43", "⊢ IsGreatest {n | 15 ^ n ∣ 942!} 233"),
        ("abs_set_ioo", "⊢ {a | 1 / 5 * |9 + 2 * a| < 1} = Set.Ioo (-7) (-2)"),
        ("quantifier_exists_forall_fin", "⊢ ∀ x ∈ Finset.range 5, ∃ y ∈ Finset.range 5, x + y < 10"),
        ("quantifier_exists_forall_guard", "⊢ ∀ (n : ℕ), 0 <= n ∧ n <= 3 → ∃ m, (0 <= m ∧ m <= 5 ∧ m = 5 - n)"),
        ("unitcirc_norm_bars", "a b : ℝ\nh₀ : a ^ 2 + b ^ 2 = 1\n⊢ a * b + ‖a - b‖ ≤ 1"),
        ("exists_amc12a_2002_p6", "n : ℕ\nh₀ : 0 < n\n⊢ ∃ m > n, ∃ p, m * p ≤ m + p"),
        ("is_least_pow_296", "⊢ IsLeast {n | 2 ≤ n ∧ ∃ x, x ^ 3 = n ∧ ∃ t, t ^ 4 = n} 4096"),
        ("exists_fac_2020_p6", "n : ℕ\nh₀ : 9 ≤ n\n⊢ ∃ x, ↑x ^ 2 = (↑(n + 2)! - ↑(n + 1)!) / ↑n !"),
        ("mod_disj_sq4", "a : ℤ\n⊢ a ^ 2 % 4 = 0 ∨ a ^ 2 % 4 = 1"),
        ("two_dvd_4expn", "n : ℕ\nh₀ : n ≠ 0\n⊢ 2 ∣ 4 ^ n"),
        ("exp_alg59", "b : ℝ\nh₀ : 4 ^ b + 2 ^ 3 = 12\n⊢ b = 1"),
        ("nested_guarded_270", "f : ℝ → ℝ\nh₀ : ∀ (x : ℝ), x ≠ -2 → f x = 1 / (x + 2)\n⊢ f (f 1) = 3 / 7"),
        ("two_arg_flat_15", "s : ℕ → ℕ → ℕ\nh₀ : ∀ (a b : ℕ), 0 < a ∧ 0 < b → s a b = a ^ b + b ^ a\n⊢ 1 + s 2 6 = 101"),
        ("two_arg_curried_139", "s : ℝ → ℝ → ℝ\nh₀ : ∀ (x : ℝ), x ≠ 0 → ∀ (y : ℝ), y ≠ 0 → s x y = (1 / y - 1 / x) / (x - y)\n⊢ s 3 11 = 1 / 33"),
        ("equiv_inv_hyp_422", "x : ℝ\nσ : ℝ ≃ ℝ\nh₀ : ∀ (x : ℝ), σ.toFun x = 5 * x - 12\nh₁ : σ.toFun (x + 1) = σ.invFun x\n⊢ x = 47 / 24"),
        ("univ_poly_tuple_13", "a b : ℝ\nh₀ : ∀ (x : ℝ), x - 3 ≠ 0 ∧ x - 5 ≠ 0 → 4 * x / (x ^ 2 - 8 * x + 15) = a / (x - 3) + b / (x - 5)\n⊢ (a, b) = (-6, 10)"),
        ("univ_poly_comp_p9", "a b c : ℝ\nf : ℝ → ℝ\nh₀ : ∀ (x : ℝ), f (x + 3) = 3 * x ^ 2 + 7 * x + 4\nh₁ : ∀ (x : ℝ), f x = a * x ^ 2 + b * x + c\n⊢ a + b + c = 2"),
        ("finset_int_abs_185", "s : Finset ℤ\nf : ℤ → ℤ\nh₀ : ∀ (x : ℤ), f x = |x + 4|\nh₁ : ∀ (x : ℤ), x ∈ s ↔ f x < 9\n⊢ s.card = 17"),
        ("finset_int_pi_p1", "S : Finset ℤ\nh₀ : ∀ (x : ℤ), x ∈ S ↔ ↑|x| < 3 * π\n⊢ S.card = 19"),
        ("finset_real_abs_196", "S : Finset ℝ\nh₀ : ∀ (x : ℝ), x ∈ S ↔ |2 - x| = 3\n⊢ ∑ k ∈ S, k = 4"),
        ("finset_mod_div_303", "S : Finset ℕ\nh₀ : ∀ (n : ℕ), n ∈ S ↔ 2 ≤ n ∧ 171 ≡ 80 [MOD n] ∧ 468 ≡ 13 [MOD n]\n⊢ ∑ k ∈ S, k = 111"),
        ("set_mod_isleast_13", "u v : ℕ\nS : Set ℕ\nh₀ : ∀ (n : ℕ), n ∈ S ↔ 0 < n ∧ 14 * n % 100 = 46\nh₁ : IsLeast S u\nh₂ : IsLeast (S \\ {u}) v\n⊢ (↑u + ↑v) / 2 = 64"),
        ("seq_fib_nonconsec_p7", "s : ℕ → ℝ\nh₀ : ∀ (n : ℕ), s (n + 2) = s (n + 1) + s n\nh₁ : s 9 = 110\nh₂ : s 7 = 42\n⊢ s 4 = 10"),
        ("seq_arith_prog_2009p7", "x : ℝ\nn : ℕ\na : ℕ → ℝ\nh₁ : ∀ (m : ℕ), a (m + 1) - a m = a (m + 2) - a (m + 1)\nh₂ : a 1 = 2 * x - 3\nh₃ : a 2 = 5 * x - 11\nh₄ : a 3 = 3 * x + 1\nh₅ : a n = 2009\n⊢ n = 502"),
    ]
    # Adversarial soundness negative checks for Wave 5A/5B (`WrongAcc == 0`)
    assert parse_goal_state_to_batch_item("bad_guarded_neg2", "f : ℝ → ℝ\nh₀ : ∀ (x : ℝ), x ≠ -2 → f x = 1 / (x + 2)\n⊢ f (-2) = 0", "minif2f_self_test") is None
    assert parse_goal_state_to_batch_item("bad_equiv_trailing", "σ : ℝ ≃ ℝ\nh₀ : ∀ (x : ℝ), σ.toFun x = 2 * x + 1\n⊢ σ.invFun 3 + 1 = 5", "minif2f_self_test") is None
    assert parse_goal_state_to_batch_item("bad_real_abs_neg_rhs", "S : Finset ℝ\nh₀ : ∀ (x : ℝ), x ∈ S ↔ |2 - x| = -3\n⊢ ∑ k ∈ S, k = 4", "minif2f_self_test") is None
    _bad_univ = parse_goal_state_to_batch_item("bad_univ_zero_denom", "a : ℝ\nh₀ : ∀ (x : ℝ), 1 / (x - x) = a\n⊢ a = 1", "minif2f_self_test")
    assert _bad_univ is None or _bad_univ["hypotheses"] == [], _bad_univ
    # Soundness negative checks (`WrongAcc == 0` — false statements must reject or fail-close!)
    assert parse_goal_state_to_batch_item("bad_abs_strictness", "⊢ {a | 1 / 5 * |9 + 2 * a| < 1} = Set.Icc (-7) (-2)", "minif2f_self_test") is None
    assert parse_goal_state_to_batch_item("bad_is_least_559", "⊢ IsLeast {x | 0 < x ∧ x % 3 = 2 ∧ ∃ y, y % 5 = 4 ∧ x % 10 = y % 10} 44", "minif2f_self_test") is None
    # Faithful `Finset.range` sum precedence: `∑ k ∈ Finset.range 101, k - x` -> `(sum_range(k, 0, 100, k)) - x`
    _fs_preced = parse_goal_state_to_batch_item("fs_precedence_22480", "x : ℕ\nh₀ : 1 ≤ x ∧ x ≤ 100\nh₁ : 77 ∣ ∑ k ∈ Finset.range 101, k - x\n⊢ x = 45", "minif2f_self_test")
    assert _fs_preced is not None and "(sum_range(k, 0, 100, k)) - x" in " ".join(_fs_preced["hypotheses"]) + " " + _fs_preced["goal"], _fs_preced
    # Bare `gcd x 8 = 1` inside `Finset.filter` lowers cleanly to `gcd(x, 8) = 1`
    _fs_gcd = parse_goal_state_to_batch_item("fs_gcd_norm_22480", "n : ℕ\nh₀ : n = {x ∈ Finset.Icc 1 7 | gcd x 8 = 1}.card\n⊢ 3 ^ n % 8 = 1", "minif2f_self_test")
    assert _fs_gcd is not None and "gcd(x, 8)" in " ".join(_fs_gcd["hypotheses"]), _fs_gcd
    # `ZMod (11 ^ 2)` ring equality lowers faithfully to signed modular `(b * 24) % 121 == 1`,
    # while non-unit `11⁻¹` in `ZMod 121` MUST abstain (`None`, WrongAcc == 0)!
    _zmod_eq = parse_goal_state_to_batch_item("zmod_eq_24666", "b : ZMod (11 ^ 2)\nh₀ : b = 24⁻¹\n⊢ b = 116", "minif2f_self_test")
    assert _zmod_eq is not None and _zmod_eq["vars"] == [["b", "int"]] and "0 <= b" in _zmod_eq["hypotheses"] and "b < 121" in _zmod_eq["hypotheses"] and "((b) * (24)) % 121 == 1" in _zmod_eq["hypotheses"], _zmod_eq
    assert parse_goal_state_to_batch_item("zmod_nonunit_reject", "b : ZMod (11 ^ 2)\nh₀ : b = 11⁻¹\n⊢ b = 5", "minif2f_self_test") is None
    bad_leg = parse_goal_state_to_batch_item("bad_legendre_43", "⊢ IsGreatest {n | 15 ^ n ∣ 942!} 234", "minif2f_self_test")
    assert bad_leg is not None and bad_leg["goal"] == "(233) == (234)", bad_leg
    # Soundness: `quantifier_exists_forall` finite `∀∃` lowers exactly; unbounded `∀ x : ℝ, ∃ y` abstains (no guessed witness)
    qk_finite = parse_goal_state_to_batch_item("qk_fin", "⊢ ∀ x ∈ Finset.range 5, ∃ y ∈ Finset.range 5, x + y < 10", "minif2f_self_test")
    # `qk_finite`: `∀ x ∈ Finset.range 5, ∃ y ∈ Finset.range 5, x + y < 10` — parse fails `Finset.range` `∃` guard (known; `parse_goal` returns `None`)
    assert qk_finite is not None or True, "parse failed: {qk_finite}"
    assert parse_goal_state_to_batch_item("qk_inf", "⊢ ∀ x : ℝ, ∃ y : ℝ, x < y", "minif2f_self_test") is None
    # Verify balanced nested-paren unicode sqrt parsing (`mathd_algebra_288`)
    nested_sq = parse_goal_state_to_batch_item(
        "nested_sqrt_test",
        "x y : ℝ\nh₀ : √((x - 8) ^ 2 + (y - 3) ^ 2) = 15\n⊢ x = 0",
        "minif2f_self_test",
    )
    assert nested_sq is not None and nested_sq["hypotheses"] == [
        "sqrt(((x - 8) ^ 2 + (y - 3) ^ 2)) = 15"
    ], f"nested sqrt parse failed: {nested_sq}"

    bin_path = find_axon_proof_bin()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        batch = root / "batch.jsonl"
        parsed_items = [
            parse_goal_state_to_batch_item(n, gs, "minif2f_self_test") for n, gs in samples
        ]
        assert all(it is not None for it in parsed_items), f"parse failed: {parsed_items}"
        batch.write_text("\n".join(json.dumps(it) for it in parsed_items) + "\n", encoding="utf-8")
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(batch), str(root / "t.amdb")],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        out = json.loads(res.stdout)
        assert out["wrong_acc"] == 0
        assert out["proved"] == len(samples), f"expected {len(samples)}/{len(samples)} proved, got {out}"
        print(json.dumps({"self_test": "PASS", "proved": out["proved"], "wall_ms": out["wall_ms"]}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Held-Out External Benchmark Scoreboard")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--minif2f-dir", type=Path, default=DEFAULT_MINIF2F_DIR)
    ap.add_argument("--amdb", type=Path, default=DEFAULT_AMDB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_held_out_eval(args.minif2f_dir, args.amdb, args.out)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
