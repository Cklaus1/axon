#!/usr/bin/env python3
"""Held-Out External Math Benchmark Scoreboard (`MiniF2F` 488 = 244 val + 244 test).

Reads real held-out Lean 4 benchmarks from NAS (`/mnt/nas/Models/hf-datasets/ChristianZ97--minif2f-satp-alphaproof`),
lowers algebraic, number-theoretic (`≠`, `∣`, `%`, `Finset.range` sums), and real-analysis (`Real.exp`,
`Real.log`, `Real.sqrt`) goals through a VPU faithfulness gate, evaluates them with `axon-proof prove-batch`
(`WrongAcc == 0`), and writes `/var/lib/axon-forge/telemetry/AXON_MATH_HELD_OUT_BENCH.json`.
"""
from __future__ import annotations

import argparse
import json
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
    r"∑\s+([A-Za-z_][A-Za-z0-9_]*)\s*[∈in]+\s*Finset\.range\s+(\d+)\s*,\s*([^=<>≤≥≠]+)"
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
        "fact",
        "gcd",
        "lcm",
        "choose",
        "rat_num",
        "rat_den",
        "sum_range",
        "prod_range",
    }
)
_FN_APP_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:[0-9]+|[A-Za-z_][A-Za-z0-9_]*|\()")
_DIVIDES_RE = re.compile(r"^([^∣]+)∣(.+)$")
_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_., \t\+\-\*/%\^\(\)<>=!≤≥≠∧∨→¬]+$")
_UNSUPPORTED_TOKS = (
    "ℂ",
    "Complex",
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
    # Convert non-nested `|expr|` (not `||`) to `abs(expr)` cleanly
    prev = None
    cur = s
    while prev != cur and "|" in cur:
        prev = cur
        cur = re.sub(r"(?<!\|)\|([^|]+)\|(?!\|)", r"abs(\1)", cur)
    return cur


def _normalize_pred(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    # Rewrite Lean modular congruence `a ≡ b [MOD m]` or `a ≡ b [ZMOD m]` -> `((a) % (m)) == ((b) % (m))`
    mm = re.match(r"^(.+?)\s*≡\s*(.+?)\s*\[\s*(?:Z?MOD)\s+(.+?)\s*\]\s*$", s)
    if mm:
        a_part, b_part, m_part = (g.strip() for g in mm.groups())
        s = f"(({a_part}) % ({m_part})) == (({b_part}) % ({m_part}))"
    # Rewrite `Even x` / `Odd x` / `¬Even x` / `¬Odd x` -> exact modular parity predicates!
    em_not_even = re.match(r"^¬\s*Even\s+(\([^()]+\)|[A-Za-z0-9_]+)\s*$", s)
    em_even = re.match(r"^Even\s+(\([^()]+\)|[A-Za-z0-9_]+)\s*$", s)
    em_odd = re.match(r"^Odd\s+(\([^()]+\)|[A-Za-z0-9_]+)\s*$", s)
    if em_not_even:
        s = f"(({em_not_even.group(1)}) % 2) != 0"
    elif em_even:
        s = f"(({em_even.group(1)}) % 2) == 0"
    elif em_odd:
        s = f"(({em_odd.group(1)}) % 2) == 1"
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
    s = _rewrite_finset_sums(s)
    s = _rewrite_abs_bars(s)
    # Strip Lean casts like `↑x` or `(↑x : ℝ)` BEFORE factorial/sqrt rewrites so `↑3!` -> `fact(3)`!
    s = re.sub(r"↑([A-Za-z0-9_]+)", r"\1", s)
    s = re.sub(r"↑(\([^()]+\))", r"\1", s)
    # Rewrite rational numerator/denominator accessors `x.num`, `(expr).num`, `x.den`, `(expr).den` -> `rat_num(...)`/`rat_den(...)`!
    s = re.sub(r"(\([^()]+\)|[A-Za-z0-9_]+)\.num\b", r"rat_num(\1)", s)
    s = re.sub(r"(\([^()]+\)|[A-Za-z0-9_]+)\.den\b", r"rat_den(\1)", s)
    # Rewrite `x⁻¹` -> `(1 / (x))`
    s = re.sub(r"(\([^()]+\)|[A-Za-z0-9_]+)⁻¹", r"(1 / (\1))", s)
    # Rewrite `√expr` -> `sqrt(expr)` (balanced parens so nested `√((x - 8)^2 + (y - 3)^2)` works!)
    s = _rewrite_unicode_sqrt(s)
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
    s = re.sub(r"(\d+)\s*!", r"fact(\1)", s)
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


def _apply_closed_form_unfolding(
    merged_lines: list[str],
    goal_raw: str,
) -> tuple[list[str], str]:
    """Deterministic definitional beta-reduction of non-recursive closed-form univariate definitions:
      - `∀ (x : T), f x = body(x)`
      - `∀ (n : T), Odd n → f n = body_odd(n)` / `Even n → f n = body_even(n)` (for concrete integer args)
    Soundness: pure definitional unfolding (`(λ x, body) arg ≡ body[x := arg]`), zero heuristics!
    """
    uncond_defs: dict[str, tuple[str, str]] = {}
    parity_defs: dict[str, dict[str, tuple[str, str]]] = {}
    def_line_idxs: set[int] = set()

    for idx, ln in enumerate(merged_lines):
        if ":" not in ln:
            continue
        _, rhs = ln.split(":", 1)
        rhs = rhs.strip()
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

    if not uncond_defs and not parity_defs:
        return merged_lines, goal_raw

    def _beta_subst(body: str, var: str, arg: str) -> str:
        return "(" + re.sub(rf"\b{re.escape(var)}\b", f"({arg})", body) + ")"

    def _unfold_str(s: str) -> str:
        cur = s
        for _ in range(4):
            nxt = cur
            for fn, (var, body) in uncond_defs.items():
                nxt = re.sub(
                    rf"\b{re.escape(fn)}\s+(\([^()]+\)|-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*)\b",
                    lambda m, _b=body, _v=var: _beta_subst(_b, _v, m.group(1)),
                    nxt,
                )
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

    merged_lines, goal_unfolded = _apply_closed_form_unfolding(merged_lines, " ".join(goal_raw.splitlines()))
    goal_norm = _normalize_pred(goal_unfolded)
    if not goal_norm:
        return None

    for ln in merged_lines:
        if ":" not in ln:
            continue
        lhs, rhs = ln.split(":", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if rhs in ("ℝ", "Real", "ℚ", "Rat"):
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "real"])
        elif rhs in ("ℤ", "Int"):
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "int"])
        elif rhs in ("ℕ", "Nat"):
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "nat"])
        elif rhs in ("NNReal", "ℝ≥0"):
            for v in lhs.split():
                if v.isidentifier():
                    vars_out.append([v, "nonneg"])
        elif rhs in ("ℂ", "Complex"):
            return None
        elif any(op in rhs for op in ("=", "<", ">", "≤", "≥", "≠", "∣", "≡")):
            for sub_h in _split_top_and(rhs):
                nh = _normalize_pred(sub_h)
                if nh is not None:
                    hyps_out.append(nh)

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
    ]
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
        assert out["proved"] == 14, f"expected 14/14 proved, got {out}"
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
