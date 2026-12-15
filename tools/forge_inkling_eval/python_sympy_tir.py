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
    "scipy", "heapq", "bisect", "operator", "string", "typing",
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
            "exec(compile(_src, '<sandbox>', 'exec'), {'__name__': '__main__'})\n"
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
            ok = proc.returncode == 0 and len(stdout.strip()) > 0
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
    """Extract the last ```python ... ``` (or ``` ... ```) block from model text."""
    # Strip <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Try ```python ... ``` first (last occurrence)
    blocks = re.findall(r"```python\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    # Fall back to generic ``` ... ```
    blocks = re.findall(r"```\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return ""


def build_tir_codegen_prompt(problem_prompt: str, initial_answer: str = "") -> str:
    """Build a prompt asking the LLM to write a verification script."""
    return (
        "You are a rigorous mathematical verification assistant. Write a short, "
        "self-contained Python script that independently computes or verifies the "
        "exact answer to the following problem. Use only math, fractions, itertools, "
        "sympy, or numpy. Print the final numeric or symbolic answer clearly on the "
        "last line.\n\n"
        "Problem:\n"
        f"{problem_prompt}\n\n"
        + (f"Initial answer (may be wrong): {initial_answer}\n\n" if initial_answer else "")
        + "Write your script inside a ```python ... ``` block. Do not write any "
        "explanation outside the code block."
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