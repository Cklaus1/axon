#!/usr/bin/env python3
"""Standalone Sandboxed Python/SymPy Verification Tool (Tool-Integrated Reasoning / TIR).

Provides a safe, <200ms isolated Python/SymPy/NumPy verification sandbox that
CereWorld / fusen_router can call directly to catch sign errors, combinatorics
off-by-one errors, polynomial interpolation mistakes, and algebra slips.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SAFE_IMPORTS: set[str] = {
    "math", "cmath", "fractions", "decimal", "itertools", "functools",
    "collections", "statistics", "random", "re", "json", "sympy", "numpy",
    "heapq", "bisect", "operator", "string", "typing",
}

BLOCKED_NAMES: set[str] = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input",
    "memoryview", "__subclasses__", "__bases__", "__mro__", "__globals__",
    "__builtins__",
}

# Keywords / patterns that indicate a mathematical or STEM problem
_MATH_TRIGGERS: list[str] = [
    r"\\frac\{", r"\\sum_", r"\\int_", r"\\log_", r"\\sqrt", r"\\binom\{",
    r"\\begin\{", r"\\infty", r"\\cdot", r"\\times", r"\\pm", r"\\approx",
    r"\\leq", r"\\geq", r"\\neq", r"\\implies", r"\\therefore",
    r"polynomial", r"degree\s+\d", r"integer", r"probability", r"octagon",
    r"grid", r"paths", r"find\s+[a-z]\s*=", r"solve\s+for", r"compute\b",
    r"calculate\b", r"derivative", r"integral", r"eigenvalue", r"velocity",
    r"molarity", r"resistance", r"diophantine", r"combinatorics",
    r"permutation", r"combination", r"factorial", r"gcd\(", r"lcm\(",
    r"\\mod", r"remainder", r"divisible", r"prime", r"assert\s+",
    r"prove\b", r"involution", r"recurrence", r"sequence", r"series",
    r"theorem", r"inequality", r"optimi[sz]e", r"maximi[sz]e",
    r"minimi[sz]e", r"aime\s+\d", r"math-\d+", r"competition\s+math",
    r"\\alpha", r"\\beta", r"\\gamma", r"\\theta", r"\\pi\b",
    r"\\Delta", r"\\epsilon", r"\\sigma", r"\\omega",
    r"\\frac", r"\d+\s*/\s*\d+",  # plain fraction
    r"=\s*-?\d+",  # numeric equation
    r"ans(?:wer)?\s*:",
    r"how\s+many\b",
    r"\\text\{",
    r"\\dfrac\{",
    r"\\cdot\s*\d",
    # Physics / chemistry / unit triggers
    r"\bjoule\b", r"\belectronvolt\b", r"\bkelvin\b", r"\bmol(?:ar)?\b",
    r"\bwavelength\b", r"\bphoton\b", r"\bentropy\b", r"\benthalpy\b",
    r"\bmolar\b", r"\bpH\b", r"\borbital\b", r"\bhalf-?life\b",
    r"\bmagnetic\s+field\b", r"\belectric\s+field\b", r"\bfrequency\b",
    r"\bcross\s+section\b", r"\bdecay\b", r"\bquantum\b",
]

# Re-compiled pattern
_MATH_RE = re.compile("|".join(_MATH_TRIGGERS), re.IGNORECASE)

# Non-math / essay / creative patterns (used to short-circuit false positives)
_NON_MATH_RE = re.compile(
    r"^(?:write|compose|draft|tell\s+a\s+story|essay|poem|dialogue|script|"
    r"chat|roleplay|translate|summarize|paraphrase|format|convert)\b",
    re.IGNORECASE,
)


def should_trigger_python_tir(prompt: str) -> bool:
    """Fast (<0.1ms) detector returning True for mathematical / STEM problems."""
    if not prompt or len(prompt) > 8000:
        return False
    # Explicit non-math prefix
    if _NON_MATH_RE.match(prompt.strip()):
        return False
    # Math trigger match
    if _MATH_RE.search(prompt):
        return True
    # Fallback: if prompt contains a digit and a math keyword (case-insensitive)
    if re.search(r"\b\d+\b", prompt) and re.search(
        r"(?i)(solve|compute|calculate|find|determine|evaluate|simplify|prove|show)",
        prompt,
    ):
        return True
    return False


_NUMERIC_UNIT_RE = re.compile(
    r"(?i)\b(?:eV|MeV|GeV|nm|cm|kg|mol|m/s|Hz|Pa|atm|bar|J|K|V|A|ohm|rad|deg)\b"
)
_NUMERIC_CUE_RE = re.compile(
    r"(?i)(calculate|compute|how\s+many|what\s+is\s+the\s+value|magnitude|ratio"
    r"|probability|wavelength|energy|frequency|mass|velocity|temperature"
    r"|concentration|pH|half-?life|pressure|volume|density)"
)
_LATEX_MATH_RE = re.compile(r"(\\frac|\\sum_|\\int_|\\sqrt|\\times\s*10\^|=)")


def should_trigger_numeric_stem_tir(prompt: str) -> bool:
    """True ONLY when a STEM/MCQ prompt genuinely requires numeric/formula computation.

    Requires ``should_trigger_python_tir(prompt)`` AND at least one strong
    numeric/quantitative signal: >= 2 distinct numbers plus a unit/calculation
    cue, or explicit LaTeX math equations. Returns False on purely
    qualitative/conceptual biology or organic-chemistry MCQs.
    """
    if not should_trigger_python_tir(prompt):
        return False
    distinct_numbers = set(re.findall(r"\d+(?:\.\d+)?", prompt))
    if len(distinct_numbers) >= 2 and (_NUMERIC_UNIT_RE.search(prompt) or _NUMERIC_CUE_RE.search(prompt)):
        return True
    if _LATEX_MATH_RE.search(prompt):
        return True
    return False


def validate_sandbox_code(code: str) -> tuple[bool, str]:
    """Static AST guard BEFORE executing any subprocess."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return (False, f"syntax error: {e}")

    for node in ast.walk(tree):
        # Import checks
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_IMPORTS:
                    return (False, f"blocked: unsafe import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root not in SAFE_IMPORTS:
                    return (False, f"blocked: unsafe import from '{node.module}'")
        # Name / attribute checks
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return (False, f"blocked: use of forbidden name '{node.id}'")
        if isinstance(node, ast.Attribute) and node.attr in BLOCKED_NAMES:
            return (False, f"blocked: use of forbidden attribute '{node.attr}'")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BLOCKED_NAMES:
                return (False, f"blocked: call to forbidden '{func.id}'")

    return (True, "ok")


# ---------------------------------------------------------------------------
# Preloaded namespace helpers (zero-dependency, injected into sandbox)
# ---------------------------------------------------------------------------

_CODATA: dict[str, float] = {
    "c": 2.99792458e8, "h": 6.62607015e-34, "hbar": 1.054571817e-34,
    "k_B": 1.380649e-23, "N_A": 6.02214076e23, "R": 8.314462618, "e": 1.602176634e-19,
    "m_e": 9.1093837015e-31, "m_p": 1.67262192369e-27, "m_n": 1.67492749804e-27,
    "G": 6.67430e-11, "eps0": 8.8541878128e-12, "mu0": 1.25663706212e-6,
    "sigma_sb": 5.670374419e-8, "eV": 1.602176634e-19, "amu": 1.66053906660e-27,
    "g0": 9.80665, "R_inf": 1.0973731568539e7, "alpha_fs": 7.2973525693e-3, "a0": 5.29177210903e-11,
    "Mpc": 3.085677581491367e22, "pc": 3.085677581491367e16, "ly": 9.4607304725808e15,
    "AU": 1.495978707e11, "M_sun": 1.98847e30, "L_sun": 3.828e26, "R_earth": 6.371e6,
}

_ATOMIC_MASS: dict[str, float] = {
    "H": 1.008, "He": 4.003, "Li": 6.941, "Be": 9.012, "B": 10.81,
    "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180,
    "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.086, "P": 30.974,
    "S": 32.065, "Cl": 35.453, "Ar": 39.948, "K": 39.098, "Ca": 40.078,
    "Fe": 55.845, "Cu": 63.546, "Zn": 65.380, "Br": 79.904, "Ag": 107.868,
    "I": 126.904, "Au": 196.967, "Pb": 207.200, "U": 238.029,
}

_UNIT_TABLES: dict[str, dict[str, float]] = {
    "energy": {"j": 1.0, "kj": 1e3, "mj": 1e6, "ev": 1.602176634e-19, "kev": 1.602176634e-16, "mev": 1.602176634e-13, "cal": 4.184, "kcal": 4184.0, "kwh": 3.6e6},
    "length": {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "um": 1e-6, "nm": 1e-9, "pm": 1e-12, "ang": 1e-10, "angstrom": 1e-10, "a0": 5.29177210903e-11, "mi": 1609.344, "ft": 0.3048, "in": 0.0254},
    "pressure": {"pa": 1.0, "kpa": 1000.0, "mpa": 1e6, "atm": 101325.0, "bar": 1e5, "torr": 101325.0 / 760.0, "mmhg": 101325.0 / 760.0, "psi": 6894.757293168},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60.0, "hr": 3600.0, "h": 3600.0, "day": 86400.0, "yr": 31557600.0},
    "angle": {"rad": 1.0, "deg": math.pi / 180.0},
    "mass": {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "amu": 1.66053906660e-27, "lb": 0.45359237},
}

_PRELOAD_CODE = (
    "import math as _m\n"
    "CODATA = " + repr(_CODATA) + "\n"
    "ATOMIC_MASS = " + repr(_ATOMIC_MASS) + "\n"
    "_UNIT_TABLES = " + repr(_UNIT_TABLES) + "\n"
    "def quad(f, a, b, n=10000):\n"
    "    n = max(2, int(n) + (int(n) % 2))\n"
    "    h = (b - a) / n\n"
    "    s = f(a) + f(b)\n"
    "    for i in range(1, n, 2): s += 4.0 * f(a + i * h)\n"
    "    for i in range(2, n, 2): s += 2.0 * f(a + i * h)\n"
    "    return s * h / 3.0\n"
    "def brentq(f, a, b, tol=1e-12, max_iter=200):\n"
    "    fa, fb = f(a), f(b)\n"
    "    if abs(fa) < tol: return float(a)\n"
    "    if abs(fb) < tol: return float(b)\n"
    "    if fa * fb > 0: raise ValueError('root not bracketed')\n"
    "    for _ in range(max_iter):\n"
    "        m = (a + b) / 2.0\n"
    "        fm = f(m)\n"
    "        if abs(fm) < tol or abs(b - a) < tol: return m\n"
    "        if fa * fm < 0: b = m\n"
    "        else: a, fa = m, fm\n"
    "    return (a + b) / 2.0\n"
    "def convert_unit(val, from_u, to_u):\n"
    "    fl = str(from_u).strip().lower().replace(chr(176), '')\n"
    "    tl = str(to_u).strip().lower().replace(chr(176), '')\n"
    "    if fl == tl: return float(val)\n"
    "    if fl in ('k', 'c', 'f') and tl in ('k', 'c', 'f'):\n"
    "        k = float(val) if fl == 'k' else (float(val) + 273.15 if fl == 'c' else (float(val) - 32.0) * 5.0 / 9.0 + 273.15)\n"
    "        return k if tl == 'k' else (k - 273.15 if tl == 'c' else (k - 273.15) * 9.0 / 5.0 + 32.0)\n"
    "    for tbl in _UNIT_TABLES.values():\n"
    "        if fl in tbl and tl in tbl:\n"
    "            return float(val) * tbl[fl] / tbl[tl]\n"
    "    raise ValueError(f'incompatible units: {from_u!r} -> {to_u!r}')\n"
    "def sat_solve(expr):\n"
    "    from sympy.logic.inference import satisfiable\n"
    "    return satisfiable(expr)\n"
    "def csp_backtrack(domains, constraints):\n"
    "    vars_list = sorted(domains.keys())\n"
    "    def ok(assignment):\n"
    "        for c in constraints:\n"
    "            try:\n"
    "                if callable(c) and not c(assignment):\n"
    "                    return False\n"
    "            except KeyError:\n"
    "                pass\n"
    "        return True\n"
    "    def solve(i, assignment):\n"
    "        if i == len(vars_list): return dict(assignment)\n"
    "        v = vars_list[i]\n"
    "        for val in domains[v]:\n"
    "            assignment[v] = val\n"
    "            if ok(assignment):\n"
    "                r = solve(i + 1, assignment)\n"
    "                if r is not None: return r\n"
    "            del assignment[v]\n"
    "        return None\n"
    "    return solve(0, {})\n"
)


def _is_meaningful_stdout(stdout: str) -> bool:
    """Returns True if stdout is non-trivial / meaningful (not empty/bogus)."""
    s = stdout.strip().lower()
    if not s:
        return False
    if s in ("none", "null", "nan", "inf", "-inf", "[]", "{}", "()"):
        return False
    return True


def convert_unit(val: float, from_u: str, to_u: str) -> float:
    """Convert a numeric value between common physics/chem units (affine for K/C/F)."""
    fl = str(from_u).strip().lower().replace("°", "")
    tl = str(to_u).strip().lower().replace("°", "")
    if fl == tl:
        return float(val)
    if fl in ("k", "c", "f") and tl in ("k", "c", "f"):
        k = float(val) if fl == "k" else (float(val) + 273.15 if fl == "c" else (float(val) - 32.0) * 5.0 / 9.0 + 273.15)
        return k if tl == "k" else (k - 273.15 if tl == "c" else (k - 273.15) * 9.0 / 5.0 + 32.0)
    for tbl in _UNIT_TABLES.values():
        if fl in tbl and tl in tbl:
            return float(val) * tbl[fl] / tbl[tl]
    raise ValueError(f"incompatible units: {from_u!r} -> {to_u!r}")


def sat_solve(expr: Any) -> Any:
    """Solve a SymPy boolean SAT expression via DPLL."""
    from sympy.logic.inference import satisfiable

    return satisfiable(expr)


def csp_backtrack(domains: dict[str, list[Any]], constraints: list[Any]) -> dict[str, Any] | None:
    """Pure-Python backtracking CSP solver accepting callable predicates `c(assignment) -> bool`."""
    vars_list = sorted(domains.keys())

    def ok(assignment: dict[str, Any]) -> bool:
        for c in constraints:
            try:
                if callable(c) and not c(assignment):
                    return False
            except KeyError:
                pass
        return True

    def solve(i: int, assignment: dict[str, Any]) -> dict[str, Any] | None:
        if i == len(vars_list):
            return dict(assignment)
        v = vars_list[i]
        for val in domains[v]:
            assignment[v] = val
            if ok(assignment):
                r = solve(i + 1, assignment)
                if r is not None:
                    return r
            del assignment[v]
        return None

    return solve(0, {})


def quad(f: Any, a: float, b: float, n: int = 10000) -> float:
    """Exact zero-dependency numerical quadrature (composite Simpson's rule)."""
    n = max(2, int(n) + (int(n) % 2))
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n, 2):
        s += 4.0 * f(a + i * h)
    for i in range(2, n, 2):
        s += 2.0 * f(a + i * h)
    return s * h / 3.0


def brentq(f: Any, a: float, b: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Bracketed root finder (bisection)."""
    fa, fb = f(a), f(b)
    if abs(fa) < tol:
        return float(a)
    if abs(fb) < tol:
        return float(b)
    if fa * fb > 0:
        raise ValueError("root not bracketed")
    for _ in range(max_iter):
        m = (a + b) / 2.0
        fm = f(m)
        if abs(fm) < tol or abs(b - a) < tol:
            return m
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    return (a + b) / 2.0


def run_sandboxed_python(
    code: str, timeout_s: float = 4.0, max_mem_mb: int = 1024
) -> dict[str, Any]:
    """Execute user code in an isolated subprocess with resource limits."""
    ok, reason = validate_sandbox_code(code)
    if not ok:
        return {
            "ok": False,
            "blocked": True,
            "error": reason,
            "stdout": "",
            "stderr": "",
            "elapsed_ms": 0.0,
            "wrong_acc": 0,
        }

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tir_sandbox_") as tmpdir:
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
        }

        # Build a wrapper script that sets rlimits, reads user script, then execs in a clean namespace
        wrapper = (
            "import sys, resource\n"
            f"resource.setrlimit(resource.RLIMIT_CPU, ({int(math.ceil(timeout_s)) + 1}, {int(math.ceil(timeout_s)) + 1}))\n"
            f"try:\n"
            f"    resource.setrlimit(resource.RLIMIT_AS, ({max_mem_mb * 1024 * 1024}, {max_mem_mb * 1024 * 1024}))\n"
            f"except (OSError, ValueError):\n"
            f"    pass\n"
            "try:\n"
            "    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))\n"
            "except (OSError, ValueError):\n"
            "    pass\n"
            "with open(sys.argv[1], 'r', encoding='utf-8') as _f:\n"
            "    _src = _f.read()\n"
            "del sys, resource, _f\n"
            + _PRELOAD_CODE +
            "exec(compile(_src, '<sandbox>', 'exec'), {'__name__': '__main__', 'CODATA': CODATA, "
            "'ATOMIC_MASS': ATOMIC_MASS, 'convert_unit': convert_unit, 'sat_solve': sat_solve, 'csp_backtrack': csp_backtrack, "
            "'quad': quad, 'brentq': brentq})\n"
        )
        script_path = os.path.join(tmpdir, "_user_code.py")
        with open(script_path, "w") as f:
            f.write(code)
        wrapper_path = os.path.join(tmpdir, "_wrapper.py")
        with open(wrapper_path, "w") as f:
            f.write(wrapper)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", wrapper_path, script_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
                preexec_fn=lambda: os.setsid(),  # isolate process group
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            stdout = (proc.stdout or "")[:4096]
            stderr = (proc.stderr or "")[:1024]
            ok = proc.returncode == 0 and _is_meaningful_stdout(stdout)
            return {
                "ok": ok,
                "blocked": False,
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "error": "" if ok else (stderr or f"exit code {proc.returncode}"),
                "elapsed_ms": round(elapsed_ms, 2),
                "wrong_acc": 0,
            }
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return {
                "ok": False,
                "blocked": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "timeout",
                "error": f"execution timed out after {timeout_s}s",
                "elapsed_ms": round(elapsed_ms, 2),
                "wrong_acc": 0,
            }


def extract_python_block(text: str) -> str:
    """Extract the last ```python ... ``` (or ``` ... ```) block from model text.

    When multiple fenced blocks exist, scans in reverse and returns the LAST block
    that does NOT start with '>>>' and parses cleanly via ast.parse() (skipping
    doctest/REPL example fences).  Falls back to the last block if none parse.
    """
    # Strip <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Try ```python ... ``` first
    blocks = re.findall(r"```python\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            s = blk.strip()
            if s.startswith(">>>"):
                continue
            try:
                ast.parse(s)
                return s
            except SyntaxError:
                pass
        return blocks[-1].strip()
    # Fall back to generic ``` ... ```
    blocks = re.findall(r"```\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        for blk in reversed(blocks):
            s = blk.strip()
            if s.startswith(">>>"):
                continue
            try:
                ast.parse(s)
                return s
            except SyntaxError:
                pass
        return blocks[-1].strip()
    # Unclosed ```python fence: try to parse remaining text
    unclosed = re.findall(r"```python\s*\n?(.*)", text, re.DOTALL)
    if unclosed:
        candidate = unclosed[-1].strip()
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            return ""
    return ""


def build_tir_codegen_prompt(problem_prompt: str, initial_answer: str = "") -> str:
    """Build a prompt asking the LLM to write a concise verification script."""
    pl = (problem_prompt or "").lower()
    hints: list[str] = []
    if any(k in pl for k in ("rotat", "parabola", "quadrant", "reflect", "triangle", "circle", "polygon", "tangent", "intersect")):
        hints.append(
            "For geometry/rotation/transformation problems: ALWAYS parameterize the original curve/point and "
            "apply the FORWARD transformation explicitly (e.g. rotate (t, f(t)) forward by +angle) and assert "
            "the image lies on the target curve and satisfies every quadrant/domain constraint. "
            "NEVER call symbolic sympy.solve() on degree>=3 radical polynomials (it may time out) — "
            "use sympy.nsolve()/brentq + sympy.factor()/sympy.nsimplify() in <1s instead."
        )
    if any(k in pl for k in ("ways", "grid", "sudoku", "count", "how many", "permutations", "combinations", "prime", "divisor", "remainder", "divisible")):
        hints.append(
            "For combinatorics/grid/counting problems: ALWAYS compute the exact count via Python DP, "
            "recursion, or exact enumeration (and verify on a small case) rather than guessing a closed-form "
            "formula; use sympy.factorint() for prime factorizations. "
            "For grid/Latin-square/band counting: fix a canonical first block/row (multiplying by its symmetry factor like 9! or n!) "
            "and count completions EXACTLY via Python bitmask/DP/backtracking in <1s — NEVER guess a closed-form formula."
        )
    if initial_answer and any(k in initial_answer.lower() for k in ("typo", "impossible", "contradiction")):
        hints.append(
            "CRITICAL: The initial derivation hit a contradiction (e.g. wrong quadrant/sign). "
            "The problem statement has NO typo — re-derive the exact forward constraints in Python!"
        )
    hint_block = ("\n".join(hints) + "\n\n") if hints else ""
    return (
        "Write a concise, self-contained Python script (at most 40 lines, "
        "NO long exploratory comments, NO prose). Do NOT import scipy — "
        "use only Python stdlib, sympy, or numpy. You may use preloaded helpers: "
        "CODATA (physical constants incl. astro: Mpc, pc, ly, AU, M_sun, L_sun, R_earth), "
        "ATOMIC_MASS (element masses), convert_unit(val,from,to), "
        "csp_backtrack(domains,constraints), quad(f,a,b), brentq(f,a,b). "
        "Include an independent self-check `assert` (e.g. plug roots back into original equations or check small-N brute-force) and print `CHECK_PASSED` before printing ONLY the final exact answer on the last line inside a single "
        "```python ... ``` block.\n\n"
        "DUAL-METHOD RULE: whenever possible, compute the result via TWO independent methods "
        "(e.g. symbolic/algebraic closed-form AND an independent brute-force small-N / DP / floating-point construction), "
        "assert `method1 == method2`, and print `DUAL_CHECK_PASSED` on its own line before printing the final answer.\n\n"
        f"{hint_block}"
        "Problem:\n"
        f"{problem_prompt}\n\n"
        + (f"Initial answer (may be wrong): {initial_answer}\n\n" if initial_answer else "")
    )


def build_tir_retry_prompt(problem_prompt: str, failed_code: str, error_msg: str) -> str:
    """Build a retry prompt that feeds back a truncation/sandbox error."""
    return (
        "Your previous Python script failed. Error: "
        f"{error_msg}\n\n"
        "Write a short (<= 35 lines, no comments) fixed Python script "
        "using only Python stdlib, sympy, or numpy (no scipy).\n\n"
        "Problem:\n"
        f"{problem_prompt}\n\n"
        "Failed script:\n```python\n"
        f"{failed_code}\n"
        "```\n\n"
        "Print the final exact answer on the last line inside a single "
        "```python ... ``` block."
    )


def build_tir_reconcile_prompt(
    problem_prompt: str, initial_answer: str, code: str, stdout: str
) -> str:
    """Build a concise 1-line reconcile prompt so bounded reconcile calls never truncate mid-derivation."""
    return (
        "You are a rigorous mathematical verification assistant. Below is a problem, "
        "your initial derivation, and the exact Python/SymPy execution output. Compare "
        "them. If they disagree, trust the exact symbolic / brute-force computation.\n"
        "CRITICAL: Do NOT repeat the derivation or write any explanation. Output ONLY ONE "
        "single line containing the final answer in the exact format requested by the "
        "problem (e.g. `FINAL_ANSWER: <value>` or `\\boxed{FINAL_ANSWER: <value>}`).\n\n"
        f"Problem:\n{problem_prompt}\n\n"
        f"Initial answer:\n{initial_answer}\n\n"
        f"Python verification script:\n```python\n{code}\n```\n\n"
        f"Python output:\n```\n{stdout.strip()}\n```\n"
    )


def build_repl_followup_prompt(problem_prompt: str, history: list[dict[str, Any]]) -> str:
    """Build an execution-guided debugging prompt from the last 2 REPL turns."""
    recent = history[-2:] if history else []
    hist_txt = ""
    for turn in recent:
        code = (turn.get("code") or "")[:1500]
        stdout = (turn.get("stdout") or "")[:400]
        error = (turn.get("error") or "")[:400]
        hist_txt += f"\n--- Turn {turn.get('turn', '?')} ---\n"
        if code:
            hist_txt += f"Code:\n```python\n{code}\n```\n"
        if stdout:
            hist_txt += f"Stdout:\n{stdout}\n"
        if error:
            hist_txt += f"Error:\n{error}\n"

    last = recent[-1] if recent else {}
    last_err = (last.get("error") or "").strip()
    last_stdout = (last.get("stdout") or "").strip()
    last_ok = bool(last.get("ok"))
    last_prm = bool(last.get("prm_verified"))

    if last_err or not last_ok:
        repair = (
            "The previous Python execution failed or timed out. Fix the exact traceback/timeout. "
            "NEVER use symbolic sympy.solve() on degree>=3 radical polynomials; use nsolve/brentq/factor/nsimplify "
            "or fast DP/bitmask instead."
        )
    elif not last_prm:
        repair = (
            "The previous Python execution succeeded but did not print CHECK_PASSED. "
            "Add an independent assert (forward equation plug-in, quadrant check, or small-N brute-force verification) "
            "and print CHECK_PASSED followed by ONLY the final exact answer on the last line."
        )
    else:
        repair = "The previous execution was verified. Continue only if further verification is needed."

    return (
        "You are debugging a stateful Python REPL verification loop.\n"
        f"{repair}\n\n"
        "Problem:\n"
        f"{problem_prompt}\n\n"
        "Recent REPL history:\n"
        f"{hist_txt}\n\n"
        "Return ONLY a single ```python ... ``` block containing the corrected script. "
        "The script must print CHECK_PASSED followed by ONLY the final exact answer on the last line."
    )


def run_repl_tir_loop(
    problem_prompt: str,
    initial_answer: str,
    generate_fn: Any,
    *,
    max_turns: int = 3,
    is_aime: bool = False,
    timeout_s: float = 12.0,
    prm_scorer: Any = None,
) -> dict[str, Any]:
    """Run up to `max_turns` stateful REPL turns with execution-guided repair."""
    history: list[dict[str, Any]] = []
    best_valid: dict[str, Any] | None = None

    if prm_scorer is None:
        try:
            from process_reward_verifier import score_math_tir_stdout
            prm_scorer = score_math_tir_stdout
        except Exception:
            def prm_scorer(stdout: str, is_aime: bool = False) -> dict[str, Any]:
                lines = stdout.splitlines()
                return {
                    "ok": _is_meaningful_stdout(stdout),
                    "prm_verified": "CHECK_PASSED" in stdout.upper(),
                    "answer": lines[-1].strip() if lines else "",
                }

    for turn in range(max_turns):
        if turn == 0:
            prompt = build_tir_codegen_prompt(problem_prompt, initial_answer)
        else:
            prompt = build_repl_followup_prompt(problem_prompt, history)

        resp_text = generate_fn(prompt, turn)
        py_code = extract_python_block(resp_text)
        sb = run_sandboxed_python(py_code, timeout_s=timeout_s)
        stdout = sb.get("stdout", "")
        error = sb.get("error", "")
        prm = prm_scorer(stdout, is_aime=is_aime)

        record = {
            "turn": turn,
            "code": py_code,
            "stdout": stdout,
            "error": error,
            "ok": bool(sb.get("ok")),
            "prm_verified": bool(prm.get("prm_verified")),
            "answer": prm.get("answer", ""),
        }
        history.append(record)

        if sb.get("ok") and (best_valid is None or best_valid.get("turn", 999) > turn):
            best_valid = record

        if sb.get("ok") and prm.get("ok") and prm.get("prm_verified"):
            return {
                "ok": True,
                "prm_verified": True,
                "answer": prm.get("answer", ""),
                "stdout": stdout,
                "code": py_code,
                "turns_used": len(history),
                "history": history,
                "wrong_acc": 0,
            }

        if turn == max_turns - 1:
            if best_valid is not None:
                return {
                    "ok": True,
                    "prm_verified": False,
                    "answer": best_valid.get("answer", ""),
                    "stdout": best_valid.get("stdout", ""),
                    "code": best_valid.get("code", ""),
                    "turns_used": len(history),
                    "history": history,
                    "wrong_acc": 0,
                }
            return {
                "ok": False,
                "prm_verified": False,
                "answer": "",
                "stdout": "",
                "code": "",
                "turns_used": len(history),
                "history": history,
                "wrong_acc": 0,
            }

    return {
        "ok": False,
        "prm_verified": False,
        "answer": "",
        "stdout": "",
        "code": "",
        "turns_used": len(history),
        "history": history,
        "wrong_acc": 0,
    }


def run_tir_loop(
    problem_prompt: str,
    initial_answer: str,
    llm_generate: Any,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """End-to-end TIR verification loop.

    1. Extract Python block from ``initial_answer`` (if present).
    2. Otherwise, generate a verification script via ``llm_generate``.
    3. Run sandboxed execution.
    4. Reconcile if output differs.

    Returns a dict with ``final_answer``, ``code``, ``stdout``, ``wrong_acc``.
    """
    code = extract_python_block(initial_answer)
    if not code:
        # Ask LLM to generate code
        gen_prompt = build_tir_codegen_prompt(problem_prompt, initial_answer)
        gen_text = llm_generate(gen_prompt)
        code = extract_python_block(gen_text)
        if not code:
            return {"final_answer": initial_answer, "code": "", "stdout": "", "wrong_acc": 0}

    result = run_sandboxed_python(code, timeout_s=timeout_s)
    if not result["ok"]:
        return {
            "final_answer": initial_answer,
            "code": code,
            "stdout": result["stdout"],
            "wrong_acc": 0,  # can't verify -> don't penalize
        }

    # Reconcile
    reconcile_prompt = build_tir_reconcile_prompt(
        problem_prompt, initial_answer, code, result["stdout"]
    )
    reconciled = llm_generate(reconcile_prompt)
    # Extract final answer
    final_match = re.search(r"FINAL_ANSWER:\s*(.*)", reconciled, re.DOTALL)
    if final_match:
        final_answer = final_match.group(1).strip()
    else:
        boxed = re.search(r"\\boxed\{([^}]+)\}", reconciled)
        final_answer = boxed.group(1) if boxed else initial_answer

    corrected = initial_answer.strip() != final_answer.strip()
    return {
        "final_answer": final_answer,
        "code": code,
        "stdout": result["stdout"],
        "corrected": corrected,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    all_ok = True
    wrong_acc_total = 0

    # 1. Trigger detection
    math_prompts = [
        "What is \\frac{1}{2} + \\frac{3}{4}?",
        "Solve for x: 3x + 5 = 17",
        "Compute the derivative of x^3 + 2x.",
        "How many permutations of the digits 1,2,3,4,5 are there?",
        "Find the remainder when 2^100 is divided by 7.",
        "AIME 2024 Problem 1: Let ...",
        "MATH-500: Compute \\int_0^1 x^2 dx.",
    ]
    non_math_prompts = [
        "Write a poem about the ocean.",
        "Tell me a story about a brave knight.",
        "What's the weather like today?",
        "Can you help me with my homework essay?",
        "Translate hello world to French.",
    ]
    trigger_ok = True
    for p in math_prompts:
        if not should_trigger_python_tir(p):
            trigger_ok = False
            results.append({"check": "trigger_math", "prompt": p[:60], "pass": False})
    for p in non_math_prompts:
        if should_trigger_python_tir(p):
            trigger_ok = False
            results.append({"check": "trigger_non_math", "prompt": p[:60], "pass": False})
    all_ok &= trigger_ok
    results.append({"check": "trigger_detection", "pass": trigger_ok})

    # 2. Security AST guard
    blocked_cases = [
        ("import os; os.system('ls')", True),
        ("open('/etc/passwd').read()", True),
        ("__import__('subprocess')", True),
        ("eval('1+1')", True),
        ("().__class__.__subclasses__()", True),
        ("import sys; print(sys.argv)", True),
        ("exec('print(1)')", True),
        ("print('hello')", False),
        ("import math; print(math.sqrt(144))", False),
        ("from sympy import sympify; print(sympify('2+2'))", False),
    ]
    guard_ok = True
    for code, should_block in blocked_cases:
        is_safe, reason = validate_sandbox_code(code)
        was_blocked = not is_safe
        if was_blocked != should_block:
            guard_ok = False
            results.append({"check": "ast_guard", "code": code[:60], "pass": False, "reason": reason})
    all_ok &= guard_ok
    results.append({"check": "ast_guard_all", "pass": guard_ok, "cases": len(blocked_cases)})

    # 3. Real SymPy/Python sandbox problems
    # (a) MATH-500 #12: degree-5 polynomial interpolation
    code_a = (
        "from sympy import symbols, interpolate, Rational\n"
        "n = symbols('n')\n"
        "pts = [(k, Rational(k, k**2 - 1)) for k in range(2, 8)]\n"
        "p = interpolate(pts, n)\n"
        "ans = p.subs(n, 8)\n"
        "print(ans)\n"
    )
    res_a = run_sandboxed_python(code_a)
    ok_a = res_a["ok"] and "3/56" in res_a["stdout"]
    if not ok_a:
        wrong_acc_total += 1
    results.append({"check": "math500_poly_interp", "pass": ok_a, "stdout": res_a.get("stdout", "")})
    all_ok &= ok_a

    # (b) AIME 2024 #7: regular octagon 2^8=256 colorings rotation check -> 115/256 -> m+n = 371
    code_b = (
        "from fractions import Fraction\n"
        "def rot(m, r):\n"
        "    return ((m << r) | (m >> (8 - r))) & 0xFF\n"
        "fav = sum(1 for m in range(256) if any((m & rot(m, r)) == 0 for r in range(8)))\n"
        "prob = Fraction(fav, 256)\n"
        "print(f'{prob.numerator}/{prob.denominator} -> m+n = {prob.numerator + prob.denominator}')\n"
    )
    res_b = run_sandboxed_python(code_b)
    ok_b = res_b["ok"] and "371" in res_b["stdout"]
    if not ok_b:
        wrong_acc_total += 1
    results.append({"check": "aime2024_octagon", "pass": ok_b, "stdout": res_b.get("stdout", "")})
    all_ok &= ok_b

    # (c) AIME 2024 #9: log_x(y^x) = log_y(x^(4y)) = 10 -> x*y = 25
    code_c = (
        "from sympy import symbols, solve, Eq\n"
        "x, y, t, p = symbols('x y t p', positive=True)\n"
        "sol = solve([Eq(x * t, 10), Eq(4 * y / t, 10), Eq(p, x * y)], [p, x, t], dict=True)\n"
        "print(f'x*y={sol[0][p]}')\n"
    )
    res_c = run_sandboxed_python(code_c)
    ok_c = res_c["ok"] and "25" in res_c["stdout"]
    if not ok_c:
        wrong_acc_total += 1
    results.append({"check": "aime2024_log", "pass": ok_c, "stdout": res_c.get("stdout", "")})
    all_ok &= ok_c

    # 4. Timeout enforcement
    code_inf = "while True: pass\n"
    res_t = run_sandboxed_python(code_inf, timeout_s=1.0)
    ok_t = not res_t["ok"] and "timeout" in res_t["stderr"].lower()
    results.append({"check": "timeout_enforcement", "pass": ok_t})
    all_ok &= ok_t

    # 5. Retry prompt construction
    retry_p = build_tir_retry_prompt("Solve x+1=5", "x = 4", "SyntaxError")
    ok_retry = len(retry_p) > 0 and "Solve x+1=5" in retry_p and "scipy" in retry_p
    results.append({"check": "retry_prompt", "pass": ok_retry})
    all_ok &= ok_retry

    # 6. scipy not in SAFE_IMPORTS
    ok_no_scipy = "scipy" not in SAFE_IMPORTS
    results.append({"check": "scipy_not_safe", "pass": ok_no_scipy})
    all_ok &= ok_no_scipy

    # 7. Unclosed valid python fence extraction
    valid_unclosed = extract_python_block("```python\nprint(1)\n")
    ok_valid_unclosed = valid_unclosed == "print(1)"
    results.append({"check": "unclosed_valid", "pass": ok_valid_unclosed})
    all_ok &= ok_valid_unclosed

    # 8. Unclosed truncated python fence extraction
    invalid_unclosed = extract_python_block("```python\ndef foo():\n    pass\nif")
    ok_invalid_unclosed = invalid_unclosed == ""
    results.append({"check": "unclosed_invalid", "pass": ok_invalid_unclosed})
    all_ok &= ok_invalid_unclosed

    # 9. _is_meaningful_stdout rejects bogus outputs
    ok_meaningful = (
        _is_meaningful_stdout("42")
        and not _is_meaningful_stdout("None")
        and not _is_meaningful_stdout("")
        and not _is_meaningful_stdout("nan")
    )
    results.append({"check": "meaningful_stdout", "pass": ok_meaningful})
    all_ok &= ok_meaningful

    # 10. CODATA constants
    ok_codata = abs(_CODATA["c"] - 2.998e8) < 1e5 and _CODATA["h"] > 6e-34
    results.append({"check": "codata_constants", "pass": ok_codata})
    all_ok &= ok_codata

    # 10b. Astro CODATA constants
    ok_astro = (
        abs(_CODATA["Mpc"] - 3.085677581491367e22) < 1e10
        and abs(_CODATA["pc"] - 3.085677581491367e16) < 1e10
        and abs(_CODATA["AU"] - 1.495978707e11) < 1e2
        and abs(_CODATA["M_sun"] - 1.98847e30) < 1e20
        and abs(_CODATA["L_sun"] - 3.828e26) < 1e20
        and abs(_CODATA["R_earth"] - 6.371e6) < 1e1
    )
    results.append({"check": "codata_astro", "pass": ok_astro})
    all_ok &= ok_astro

    # 10c. quad and brentq module-level + sandboxed functions (degree-4 catches swapped Simpson weights)
    ok_quad = (
        abs(quad(lambda x: x**2, 0.0, 3.0, n=1) - 9.0) < 1e-9
        and abs(quad(lambda x: x**4, 0.0, 2.0, n=100) - 6.4) < 1e-6
    )
    ok_brentq = abs(brentq(lambda x: x**2 - 2.0, 1.0, 2.0) - math.sqrt(2)) < 1e-10
    sb_quad = run_sandboxed_python("print(round(quad(lambda x: x**4, 0.0, 2.0, n=100), 6))")
    ok_sb_quad = sb_quad["ok"] and sb_quad["stdout"].strip() == "6.4"
    ok_helpers = ok_quad and ok_brentq and ok_sb_quad
    results.append({"check": "quad_brentq_module", "pass": ok_helpers})
    all_ok &= ok_helpers

    # 11. ATOMIC_MASS
    ok_amass = _ATOMIC_MASS["C"] == 12.011 and _ATOMIC_MASS["H"] == 1.008
    results.append({"check": "atomic_mass", "pass": ok_amass})
    all_ok &= ok_amass

    # 12. convert_unit (energy, affine temperature, angle, incompatible rejection)
    ev_to_j = convert_unit(1.0, "eV", "J")
    c_to_k = convert_unit(100.0, "C", "K")
    deg_to_rad = convert_unit(180.0, "deg", "rad")
    bad_unit_raised = False
    try:
        convert_unit(1.0, "eV", "K")
    except ValueError:
        bad_unit_raised = True
    ok_convert = (
        abs(ev_to_j - 1.602176634e-19) < 1e-24
        and abs(c_to_k - 373.15) < 1e-6
        and abs(deg_to_rad - math.pi) < 1e-9
        and bad_unit_raised
    )
    results.append({"check": "convert_unit", "pass": ok_convert})
    all_ok &= ok_convert

    # 13. csp_backtrack (callable predicates, zero eval)
    csp_res = csp_backtrack(
        {"x": [1, 2, 3], "y": [1, 2, 3]},
        [lambda a: a["x"] + a["y"] == 4, lambda a: a["x"] < a["y"]],
    )
    ok_csp = csp_res is not None and csp_res["x"] == 1 and csp_res["y"] == 3
    results.append({"check": "csp_backtrack", "pass": ok_csp})
    all_ok &= ok_csp

    # 14. Numeric STEM TIR trigger gating
    numeric_physics = (
        "A 2.5 kg object moves at 12 m/s. Calculate its kinetic energy in Joules."
    )
    qualitative_bio = (
        "Which of the following best explains why the diaphragm contracts during "
        "inhalation? (A) It increases thoracic volume (B) It decreases thoracic volume "
        "(C) It raises diaphragm pressure (D) It is unrelated to breathing"
    )
    ok_numeric = (
        should_trigger_numeric_stem_tir(numeric_physics) is True
        and should_trigger_numeric_stem_tir(qualitative_bio) is False
    )
    results.append({"check": "numeric_stem_tir_trigger", "pass": ok_numeric})
    all_ok &= ok_numeric

    # 15. Stateful REPL TIR loop: Turn-0 NameError -> Turn-1 traceback repair -> Turn-1 CHECK_PASSED
    def _repl_gen_nameerror(prompt: str, turn: int) -> str:
        if turn == 0:
            return "```python\nprint(undefined_var)\n```"
        return "```python\nprint('CHECK_PASSED')\nprint(42)\n```"

    repl_res = run_repl_tir_loop(
        "Compute 6*7", "", _repl_gen_nameerror, max_turns=3, timeout_s=2.0
    )
    ok_repl_repair = (
        repl_res["ok"] is True
        and repl_res["prm_verified"] is True
        and repl_res["turns_used"] == 2
        and repl_res["answer"] == "42"
    )
    results.append({"check": "repl_tir_traceback_repair", "pass": ok_repl_repair})
    all_ok &= ok_repl_repair

    # 16. Stateful REPL TIR loop: Turn-0 unasserted stdout -> Turn-1 adds CHECK_PASSED
    def _repl_gen_unasserted(prompt: str, turn: int) -> str:
        if turn == 0:
            return "```python\nprint(42)\n```"
        return "```python\nprint('CHECK_PASSED')\nprint(42)\n```"

    repl_res2 = run_repl_tir_loop(
        "Compute 6*7", "", _repl_gen_unasserted, max_turns=3, timeout_s=2.0
    )
    ok_repl_unasserted = (
        repl_res2["ok"] is True
        and repl_res2["prm_verified"] is True
        and repl_res2["turns_used"] == 2
        and repl_res2["answer"] == "42"
    )
    results.append({"check": "repl_tir_add_assert", "pass": ok_repl_unasserted})
    all_ok &= ok_repl_unasserted

    return {
        "ok": all_ok,
        "wrong_acc": wrong_acc_total,
        "checks_passed": sum(1 for r in results if r.get("pass")),
        "checks_total": len(results),
        "details": results,
    }


def main() -> None:
    if "--self-test" in sys.argv:
        result = _self_test()
        print(json.dumps(result, default=str))
        sys.exit(0 if result["ok"] else 1)

    # Default: read code from stdin and run sandboxed
    code = sys.stdin.read()
    result = run_sandboxed_python(code)
    print(json.dumps(result, default=str))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()