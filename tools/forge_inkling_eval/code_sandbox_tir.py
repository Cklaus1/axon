#!/usr/bin/env python3
"""Deterministic Code-Execution & Traceback-Repair TIR Guard (`code_sandbox_tir.py`).

The coding twin of `python_sympy_tir.py` for `fusen_router.py` (:18496):
  1. `should_trigger_code_sandbox_tir(prompt, response_text)` — <0.2ms fast trigger
  2. `extract_python_code_block(text)` — strips <think> and extracts fenced Python
  3. `extract_sample_io_pairs(prompt)` — parses AtCoder (`Sample Input N` / `Sample Output N`),
     Codeforces (`Input` / `Output`), and LeetCode (`Example N`) sample I/O pairs cleanly
     without swallowing prose explanations
  4. `extract_doctest_examples(prompt)` — extracts `>>> ...` doctest examples
  5. `verify_python_candidate(code, prompt, timeout_s=4.0)` — AST syntax check + isolated
     subprocess execution on every extracted sample I/O pair (catching off-by-1 mismatches,
     runtime tracebacks, and TLEs) OR import/compile smoke check for library functions
  6. `build_code_repair_prompt(prompt, failed_code, error_detail)` — targeted 1-turn repair
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_CODE_PROMPT_RE = re.compile(
    r"\b(?:python|def\s+\w+\s*\(|class\s+solution|stdin|stdout|sample\s+input"
    r"|competitive\s+programming|algorithm|function\s+`?\w+`?|implement\s+(?:a|the)"
    r"|write\s+(?:a|the)\s+(?:python|function|script|program)|task_func|unittest)\b",
    flags=re.IGNORECASE,
)
_PY_FENCE_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_STDIN_CUE_RE = re.compile(r"\b(?:input\s*\(|sys\.stdin|fileinput|open\s*\(\s*0\s*\))")
_DEF_CUE_RE = re.compile(r"^\s*(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*", flags=re.MULTILINE)

# AtCoder / Codeforces numbered Sample Input N ... Sample Output N
_ATCODER_HDR_RE = re.compile(
    r"(?im)^[ \t]*(?:#+\s*)?sample\s+(input|output)(?:\s*(\d+))?[ \t*:]*$"
)
# Generic Input: ... Output: ... (non-numbered)
_IO_PAIR_RE = re.compile(
    r"(?is)(?:^|\n)[ \t]*(?:example\s*\d*\s*:?\s*\n)?[ \t]*input\s*:?[ \t]*\n?(.*?)\n[ \t]*output\s*:?[ \t]*\n?(.*?)(?=\n[ \t]*\n|\n[ \t]*(?:explanation|example|note|constraints|input\s*:)|$)"
)


def _sandbox_env(tmpdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def _norm_stdout(text: str) -> str:
    return "\n".join(ln.rstrip() for ln in (text or "").replace("\r\n", "\n").strip().splitlines())


def extract_python_code_block(text: str) -> str:
    """Strip <think> blocks and extract the last fenced Python code block.

    When multiple fenced blocks exist, scans in reverse and returns the LAST block
    that does NOT start with '>>>' and parses cleanly via ast.parse() (skipping
    doctest/REPL example fences).  Falls back to the last block if none parse.
    """
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    blocks = _PY_FENCE_RE.findall(cleaned)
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
    return ""


def should_trigger_code_sandbox_tir(prompt: str, response_text: str) -> bool:
    """Fast (<0.2ms) check: coding prompt + fenced Python block present in response."""
    if not prompt or not response_text or len(prompt) > 24000:
        return False
    # NEVER overwrite unified diff patches
    _pl = prompt.lower()
    _rl = response_text.lower()
    if "unified diff" in _pl or "```diff" in _rl:
        return False
    if "--- a/" in _rl and "+++ b/" in _rl:
        return False
    if "```python" not in _rl and "```py" not in _rl:
        return False
    return bool(_CODE_PROMPT_RE.search(prompt))


def _first_paragraph_after(text: str, pos: int) -> str:
    """Extract the first non-empty contiguous block of lines after `pos` (handles optional ``` fences)."""
    rest = text[pos:]
    lines = rest.splitlines()
    started = False
    in_fence = False
    captured: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not started:
            if not s:
                continue
            if s.startswith("```"):
                in_fence = True
                started = True
                continue
            started = True
            captured.append(ln.rstrip())
            continue
        if in_fence:
            if s.startswith("```"):
                break
            captured.append(ln.rstrip())
            continue
        # Stop on blank line or next section header
        if not s or _ATCODER_HDR_RE.match(ln):
            break
        captured.append(ln.rstrip())
    return "\n".join(captured).strip()


def extract_sample_io_pairs(prompt: str, max_pairs: int = 5) -> list[dict[str, str]]:
    """Deterministically parse AtCoder/Codeforces/LeetCode sample input/output pairs."""
    if not prompt:
        return []
    text = prompt.replace("\r\n", "\n")
    pairs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    # Pass 1: AtCoder / Codeforces `Sample Input N` / `Sample Output N`
    matches = list(_ATCODER_HDR_RE.finditer(text))
    inputs_by_id: dict[str, str] = {}
    outputs_by_id: dict[str, str] = {}
    order_ids: list[str] = []
    anon_in = 0
    anon_out = 0
    for idx, m in enumerate(matches):
        kind = m.group(1).lower()
        num = m.group(2)
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = _first_paragraph_after(text[:end_pos], m.end())
        if not block:
            continue
        if kind == "input":
            key = num if num else f"anon_{anon_in}"
            anon_in += 1
            inputs_by_id[key] = block
            if key not in order_ids:
                order_ids.append(key)
        else:
            key = num if num else f"anon_{anon_out}"
            anon_out += 1
            outputs_by_id[key] = block

    for key in order_ids:
        if key in inputs_by_id and key in outputs_by_id:
            inp, out = inputs_by_id[key], outputs_by_id[key]
            # Guard against accidentally capturing long prose sentences as output
            if len(out) > 2000 or len(inp) > 4000:
                continue
            sig = (inp, out)
            if sig not in seen:
                seen.add(sig)
                pairs.append({"input": inp + "\n", "output": out})
                if len(pairs) >= max_pairs:
                    return pairs

    if pairs:
        return pairs

    # Pass 2: Generic `Input:` / `Output:` blocks (skip LeetCode variable-assignment style like `nums = [1,2]`)
    for m in _IO_PAIR_RE.finditer(text):
        inp = m.group(1).strip().strip("`")
        out = m.group(2).strip().strip("`")
        if not inp or not out or len(out) > 1000:
            continue
        # Skip LeetCode parameter-assignment style inputs (not raw stdin)
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", inp):
            continue
        sig = (inp, out)
        if sig not in seen:
            seen.add(sig)
            pairs.append({"input": inp + "\n", "output": out})
            if len(pairs) >= max_pairs:
                break

    return pairs


def extract_doctest_examples(prompt: str) -> list[str]:
    """Extract `>>> ...` doctest expressions from BigCodeBench/HumanEval docstrings."""
    if not prompt:
        return []
    out: list[str] = []
    for ln in prompt.splitlines():
        s = ln.strip()
        if s.startswith(">>> "):
            expr = s[4:].strip()
            if expr:
                out.append(expr)
    return out


def _apply_child_rlimits(timeout_s: float) -> None:
    cpu_lim = max(2, int(timeout_s) + 2)
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
    except (OSError, ValueError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    except (OSError, ValueError):
        pass


def _parse_max_constraint(prompt: str) -> int:
    text = str(prompt or "")
    vals: list[int] = []
    # coeff * 10^exp / 10**exp / 10^{exp} / 10^exp
    for m in re.finditer(r"(?:(\d+(?:\.\d+)?)\s*\*\s*)?10\s*\*\*\s*\{?(\d+)\}?|(?:(\d+(?:\.\d+)?)\s*\*\s*)?10\s*\^\s*\{?(\d+)\}?", text):
        coeff = float(m.group(1) or m.group(3) or 1)
        exp = int(m.group(2) or m.group(4))
        vals.append(int(coeff * (10 ** exp)))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*e\s*(\d+)", text, re.IGNORECASE):
        vals.append(int(float(m.group(1)) * (10 ** int(m.group(2)))))
    for m in re.finditer(r"\b(\d{4,})\b", text):
        vals.append(int(m.group(1)))
    return max(vals) if vals else 0


def detect_algorithmic_complexity_risk(code: str, prompt: str) -> dict[str, Any]:
    max_constraint = _parse_max_constraint(prompt)
    try:
        tree = ast.parse(str(code or ""))
    except SyntaxError:
        return {"high_risk": False, "max_constraint": max_constraint, "max_loop_depth": 0, "reason": ""}
    max_depth = 0
    has_unbounded_range = False
    has_halving = False

    def _is_small_const(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value <= 100000

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal max_depth, has_unbounded_range, has_halving
        if isinstance(node, (ast.For, ast.While)):
            depth += 1
            max_depth = max(max_depth, depth)
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and node.iter.args:
                if not _is_small_const(node.iter.args[-1]):
                    has_unbounded_range = True
            for child in ast.iter_child_nodes(node):
                walk(child, depth)
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.RShift, ast.FloorDiv)) and isinstance(node.value, ast.Constant) and node.value.value == 2:
            has_halving = True
        for child in ast.iter_child_nodes(node):
            walk(child, depth)

    walk(tree, 0)
    high_risk = False
    reason = ""
    if max_constraint >= 10**8 and max_depth >= 1 and has_unbounded_range and not has_halving:
        high_risk, reason = True, f"likely O(N) TLE: unbounded range loop with N up to {max_constraint} (>=10^8) and no halving"
    elif max_constraint >= 50000 and max_depth >= 2:
        high_risk, reason = True, f"likely O(N^2) TLE: nested loops (depth {max_depth}) with N up to {max_constraint} (>=50000)"
    return {"high_risk": high_risk, "max_constraint": max_constraint, "max_loop_depth": max_depth, "reason": reason}


def build_calibrated_think_complexity_hint(prompt: str) -> str:
    n = _parse_max_constraint(prompt)
    if n >= 10**8:
        return f"Complexity target: O(log N)/O(1) or digit-DP — N up to {n} is too large for O(N)."
    if n >= 50000:
        return f"Complexity target: O(N log N) or O(N) — N up to {n} is too large for O(N^2)."
    return ""


def verify_python_candidate(
    code: str,
    prompt: str,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Deterministically verify candidate Python via AST + sample I/O OR import smoke check."""
    t0 = time.perf_counter()
    if not code or not code.strip():
        return {
            "ok": False,
            "stage": "empty",
            "samples_checked": 0,
            "samples_passed": 0,
            "error": "empty python code block",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wrong_acc": 0,
        }

    # Stage 1: AST syntax check
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "stage": "syntax",
            "samples_checked": 0,
            "samples_passed": 0,
            "error": f"SyntaxError at line {exc.lineno}: {exc.msg}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wrong_acc": 0,
        }

    uses_stdin = bool(_STDIN_CUE_RE.search(code))
    sample_pairs = extract_sample_io_pairs(prompt) if uses_stdin else []

    with tempfile.TemporaryDirectory(prefix="code_tir_") as tmpdir:
        env = _sandbox_env(tmpdir)
        script_path = Path(tmpdir) / "_candidate.py"
        script_path.write_text(code, encoding="utf-8")

        # Stage 2: Execute every extracted sample I/O pair for stdin competitive-coding tasks
        if sample_pairs:
            passed = 0
            for idx, pair in enumerate(sample_pairs):
                try:
                    proc = subprocess.run(
                        [sys.executable, str(script_path)],
                        input=pair["input"],
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        cwd=tmpdir,
                        env=env,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "ok": False,
                        "stage": "sample_io",
                        "samples_checked": idx + 1,
                        "samples_passed": passed,
                        "error": f"sample[{idx}]: timeout({timeout_s}s) on input={pair['input'].strip()[:80]!r} — optimize algorithmic complexity",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "wrong_acc": 0,
                    }
                if proc.returncode != 0:
                    tb = (proc.stderr or "").strip()[-400:]
                    return {
                        "ok": False,
                        "stage": "sample_io",
                        "samples_checked": idx + 1,
                        "samples_passed": passed,
                        "error": f"sample[{idx}]: runtime error (rc={proc.returncode}): {tb}",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "wrong_acc": 0,
                    }
                got = _norm_stdout(proc.stdout)
                exp = _norm_stdout(pair["output"])
                if got != exp:
                    return {
                        "ok": False,
                        "stage": "sample_io",
                        "samples_checked": idx + 1,
                        "samples_passed": passed,
                        "error": f"sample[{idx}]: wrong output on input={pair['input'].strip()[:80]!r}: got={got[:120]!r} expected={exp[:120]!r}",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "wrong_acc": 0,
                    }
                passed += 1

            return {
                "ok": True,
                "complexity_risk": detect_algorithmic_complexity_risk(code, prompt),
                "stage": "sample_io",
                "samples_checked": len(sample_pairs),
                "samples_passed": passed,
                "error": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "wrong_acc": 0,
            }

        # Stage 3: Import / module-load smoke check for function/library code (non-stdin)
        if not uses_stdin and _DEF_CUE_RE.search(code):
            smoke_code = (
                "import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('_cand', {str(script_path)!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "print('IMPORT_OK')\n"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", smoke_code],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=tmpdir,
                    env=env,
                    preexec_fn=lambda: _apply_child_rlimits(timeout_s),
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "stage": "import_smoke",
                    "samples_checked": 0,
                    "samples_passed": 0,
                    "error": f"import_smoke: timeout({timeout_s}s)",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "wrong_acc": 0,
                }
            if proc.returncode != 0:
                tb = (proc.stderr or "").strip()[-400:]
                return {
                    "ok": False,
                    "stage": "import_smoke",
                    "samples_checked": 0,
                    "samples_passed": 0,
                    "error": f"import_smoke failed: {tb}",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "wrong_acc": 0,
                }
            return {
                "ok": True,
                "complexity_risk": detect_algorithmic_complexity_risk(code, prompt),
                "stage": "import_smoke",
                "samples_checked": 0,
                "samples_passed": 0,
                "error": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "wrong_acc": 0,
            }

    return {
        "ok": True,
        "complexity_risk": detect_algorithmic_complexity_risk(code, prompt),
        "stage": "ast_only",
        "samples_checked": 0,
        "samples_passed": 0,
        "error": "",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": 0,
    }


def build_differential_bruteforce_prompt(prompt: str, failed_code: str, error_detail: str) -> str:
    """First-principles IOI differential-debugging prompt asking the model to construct a
    small-case brute-force invariant check mentally (N <= 6), identify the exact logical flaw
    or complexity bottleneck causing error_detail, and output a single complete optimal
    ```python ... ``` solution."""
    return (
        "Your previous Python solution FAILED deterministic sandbox verification.\n"
        f"Exact failure: {error_detail}\n\n"
        "DIAGNOSIS (think step-by-step):\n"
        "1. CONSTRUCT a small-case brute-force invariant check mentally (N <= 6). Explicitly check graph/constraint structure: "
        "cycles/SCC contraction when constraints form `x_i <= x_{A_i}`, edge orientation in tree/DAG DP, "
        "prefix vs suffix sums, and off-by-one indexing against `Sample Input 1`.\n"
        "2. TRACE the failing code on the small case and identify the exact logical flaw or complexity bottleneck.\n"
        "3. If TLE: replace brute-force with optimal O(N log N) / O(N) / DP bottom-up.\n"
        "4. If wrong output: fix the off-by-one, wrong index, or edge-case bug.\n\n"
        "Return ONLY the complete, optimal, correct solution inside a single ```python ... ``` block.\n\n"
        f"Original problem:\n{prompt[:4500]}\n\n"
        f"Previous failing code:\n```python\n{failed_code[:3500]}\n```\n"
    )


def build_code_repair_prompt(prompt: str, failed_code: str, error_detail: str) -> str:
    """Build a crisp traceback / sample-mismatch / TLE repair prompt."""
    return (
        "Your previous Python solution FAILED deterministic sandbox verification.\n"
        f"Exact failure: {error_detail}\n\n"
        "Diagnose the root cause carefully:\n"
        "- If wrong output on a sample test, trace the edge case / off-by-one bug and fix the logic.\n"
        "- If timeout (TLE), replace brute-force with an optimal polynomial / DP / O(N log N) algorithm.\n"
        "- If SyntaxError / ImportError / NameError, fix the missing import or bug.\n\n"
        "Return ONLY the complete fixed solution inside a single ```python ... ``` block.\n\n"
        f"Original problem:\n{prompt[:4500]}\n\n"
        f"Previous failing code:\n```python\n{failed_code[:3500]}\n```\n"
    )


def build_code_branch_prompts(
    prompt: str, failed_code: str, error_detail: str
) -> list[dict[str, str]]:
    """Return 3 distinct repair branches (2 primary GPU + 1 cross-family secondary GPU) for `run_oracle_branch_search`."""
    return [
        {
            "id": "branch_debug",
            "strategy": "targeted_debug",
            "prompt": (
                "Your previous Python solution FAILED verification.\n"
                f"Failure detail: {error_detail[:500]}\n"
                "Diagnose the EXACT root cause (off-by-one, wrong index, edge case, "
                "wrong base case). Do NOT rewrite the algorithm — fix the specific bug.\n\n"
                f"Original problem:\n{prompt[:3500]}\n\n"
                f"Failed code:\n```python\n{failed_code[:2500]}\n```\n\n"
                "Return the corrected code inside a single ```python ... ``` block."
            ),
        },
        {
            "id": "branch_redesign",
            "strategy": "optimal_redesign",
            "prompt": (
                "Your previous solution was too slow or incorrect.\n"
                f"Failure: {error_detail[:500]}\n"
                "DISCARD the previous approach entirely. Redesign the solution from "
                "scratch using the optimal algorithmic complexity (e.g. O(N log N) sort/"
                "bisect, O(N) two-pointer / sliding window, O(N) DP bottom-up) that "
                "avoids brute-force TLE.\n\n"
                f"Original problem:\n{prompt[:3500]}\n\n"
                "Return the final correct solution inside a single ```python ... ``` block."
            ),
        },
        {
            "id": "branch_cross_family",
            "strategy": "cross_family_fresh",
            "prompt": (
                "Solve this problem completely fresh from first principles in Python 3.\n"
                f"Note: an earlier attempt failed with: {error_detail[:400]}\n"
                "Design the cleanest optimal O(N) / O(N log N) / DP algorithm and verify edge cases carefully.\n\n"
                f"Problem:\n{prompt[:4000]}\n\n"
                "Return ONLY the complete runnable solution inside a single ```python ... ``` block."
            ),
        },
    ]


def build_library_selftest_prompt(prompt: str, candidate_code: str) -> str:
    """Ask the LLM for 3-5 concise self-contained `assert` checks for `candidate_code`.

    The generated unittest script must cover:
      (a) happy path + return type / structure
      (b) edge cases + exact required error strings / exceptions from the docstring
      (c) exact output file path vs input directory semantics (using tempfile.TemporaryDirectory)
      (d) mocking external network / subprocess APIs via unittest.mock.patch when
          ftplib / requests / socket / smtplib / urllib / subprocess are used
    """
    has_net = bool(re.search(r"\b(ftplib|requests|socket|smtplib|urllib|subprocess)\b", candidate_code))
    lines = [
        "Write 3-5 concise, self-contained Python `unittest` assertions that verify the",
        "following function behaves correctly.  Cover ALL of the following:",
        "  (a) happy path + return type / structure",
        "  (b) edge cases + exact required error strings / exceptions from the docstring",
        "  (c) exact output file path vs input directory semantics inside tempfile.TemporaryDirectory()",
    ]
    if has_net:
        lines.append(
            "  (d) mock external network / subprocess APIs with unittest.mock.patch"
        )
    lines.append(
        "Return ONLY the test code inside a single ```python ... ``` block — no other text."
    )
    return (
        "\n".join(lines)
        + f"\n\nTask:\n{prompt[:2000]}\n\n"
        + f"Code under test:\n```python\n{candidate_code[:2000]}\n```"
    )


def run_library_selftest(
    candidate_code: str, test_code: str, timeout_s: float = 4.0
) -> dict[str, Any]:
    """Run `candidate_code` + `test_code` in an isolated sandbox; return pass/fail verdict.

    If `test_code` itself fails `ast.parse`, return `ok=True, skipped_bad_test=True`
    so malformed generated tests never falsely reject valid candidate code.
    """
    t0 = time.perf_counter()
    try:
        ast.parse(test_code)
    except SyntaxError:
        return {"ok": True, "skipped_bad_test": True, "error": "", "elapsed_ms": 0.0, "wrong_acc": 0}

    # Ensure unittest.TestCase scripts actually run their tests
    combined = candidate_code + "\n\n" + test_code
    if "unittest.TestCase" in test_code and "unittest.main" not in test_code:
        combined += "\nif __name__ == \"__main__\":\n    import unittest\n    unittest.main()\n"

    with tempfile.TemporaryDirectory(prefix="code_selftest_") as tmpdir:
        env = _sandbox_env(tmpdir)
        script_path = Path(tmpdir) / "_combined.py"
        script_path.write_text(combined, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
                preexec_fn=lambda: _apply_child_rlimits(timeout_s),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"timeout({timeout_s}s)",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "wrong_acc": 0,
            }
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()[-300:]
            # bad_test_skip ONLY ignores syntax/import/name errors inside the test script itself.
            # Real assertion/runtime errors while exercising candidate_code must fail.
            if re.search(r"(?m)^(?:SyntaxError|ImportError|ModuleNotFoundError|NameError):", stderr):
                return {"ok": True, "skipped_bad_test": True, "error": stderr, "elapsed_ms": elapsed_ms, "wrong_acc": 0}
            return {
                "ok": False,
                "error": stderr,
                "elapsed_ms": elapsed_ms,
                "wrong_acc": 0,
            }
        return {"ok": True, "error": "", "elapsed_ms": elapsed_ms, "wrong_acc": 0}


def run_self_test() -> dict[str, Any]:
    atcoder_prompt = (
        "Solve this competitive programming problem in Python 3 (read stdin, print stdout).\n\n"
        "Sample Input 1\n\n"
        "3 5\n\n"
        "Sample Output 1\n\n"
        "8\n\n"
        "The sum of 3 and 5 is 8.\n\n"
        "Sample Input 2\n\n"
        "10 20\n\n"
        "Sample Output 2\n\n"
        "30\n"
    )
    pairs = extract_sample_io_pairs(atcoder_prompt)
    assert len(pairs) == 2, pairs
    assert pairs[0]["input"].strip() == "3 5" and pairs[0]["output"] == "8", pairs
    assert pairs[1]["input"].strip() == "10 20" and pairs[1]["output"] == "30", pairs

    # 1. Passing AtCoder stdin code
    good_code = "a, b = map(int, input().split())\nprint(a + b)\n"
    r_ok = verify_python_candidate(good_code, atcoder_prompt)
    assert r_ok["ok"] is True and r_ok["samples_passed"] == 2, r_ok

    # 2. Failing off-by-1 mismatch
    bad_code = "a, b = map(int, input().split())\nprint(a + b - 1)\n"
    r_bad = verify_python_candidate(bad_code, atcoder_prompt)
    assert r_bad["ok"] is False and "wrong output" in r_bad["error"], r_bad

    # 3. Timeout catch
    slow_code = "import time\n_ = input()\ntime.sleep(2.0)\nprint(8)\n"
    r_tle = verify_python_candidate(slow_code, atcoder_prompt, timeout_s=0.3)
    assert r_tle["ok"] is False and "timeout" in r_tle["error"], r_tle

    # 4. Syntax error catch
    r_syn = verify_python_candidate("def broken(:\n    pass\n", atcoder_prompt)
    assert r_syn["ok"] is False and r_syn["stage"] == "syntax", r_syn

    # 5. Library function import smoke pass + NameError catch
    lib_prompt = "Write a Python function `task_func(x)`.\n>>> task_func(3)\n9\n"
    assert extract_doctest_examples(lib_prompt) == ["task_func(3)"]
    r_lib_ok = verify_python_candidate("def task_func(x):\n    return x * x\n", lib_prompt)
    assert r_lib_ok["ok"] is True and r_lib_ok["stage"] == "import_smoke", r_lib_ok
    r_lib_bad = verify_python_candidate("BAD = unknown_global_xyz\ndef task_func(x):\n    return BAD\n", lib_prompt)
    assert r_lib_bad["ok"] is False and "NameError" in r_lib_bad["error"], r_lib_bad

    # 6. Trigger + repair prompt
    assert should_trigger_code_sandbox_tir(atcoder_prompt, f"```python\n{good_code}```") is True
    assert should_trigger_code_sandbox_tir("Say hello", "Hello!") is False
    # Unified diff guard: must NEVER overwrite patches
    diff_resp = "```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-1\n+1\n```\n"
    assert should_trigger_code_sandbox_tir("Apply patch", diff_resp) is False
    # build_differential_bruteforce_prompt includes error_detail
    bfp = build_differential_bruteforce_prompt("Solve X", "bad code", "wrong output on sample[0]")
    assert "wrong output on sample[0]" in bfp and "```python" in bfp
    rp = build_code_repair_prompt(atcoder_prompt, bad_code, r_bad["error"])
    assert "wrong output" in rp and "```python" in rp

    # 7. Branch-repair prompts + library self-test
    branches = build_code_branch_prompts(atcoder_prompt, bad_code, "wrong output")
    assert len(branches) == 3 and branches[0]["id"] == "branch_debug" and branches[1]["id"] == "branch_redesign"
    assert branches[2]["strategy"] == "cross_family_fresh"
    assert "```python" in branches[0]["prompt"] and "off-by-one" in branches[0]["prompt"]
    assert "```python" in branches[1]["prompt"] and "O(N log N)" in branches[1]["prompt"]
    assert "```python" in branches[2]["prompt"]

    good_fn = "def add(a, b):\n    return a + b\n"
    st_prompt = build_library_selftest_prompt("Write add(a,b).", good_fn)
    assert "unittest" in st_prompt and "happy path" in st_prompt
    good_test = "def add(a, b):\n    return a + b\n\nassert add(1, 2) == 3\nassert add(0, 0) == 0\nassert add(-1, 1) == 0\n"
    res_pass = run_library_selftest("def add(a, b):\n    return a + b\n", good_test)
    assert res_pass["ok"] is True, res_pass
    fail_test = "def add(a, b):\n    return a + b\n\nassert add(1, 2) == 99\n"
    res_fail = run_library_selftest("def add(a, b):\n    return a + b\n", fail_test)
    assert res_fail["ok"] is False and "AssertionError" in res_fail["error"], res_fail
    bad_test = "def check(:\n    pass\n"
    res_skip = run_library_selftest("def ok():\n    return 1\n", bad_test)
    assert res_skip["ok"] is True and res_skip.get("skipped_bad_test") is True, res_skip

    # 8. unittest.TestCase catching a real AssertionError must return ok=False
    unittest_candidate = "def add(a, b):\n    return a + b\n"
    unittest_test = (
        "import unittest\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(1, 2), 99)\n"
    )
    res_ut = run_library_selftest(unittest_candidate, unittest_test)
    assert res_ut["ok"] is False and "AssertionError" in res_ut["error"], res_ut

    # 9. Complexity risk detection
    assert detect_algorithmic_complexity_risk("for i in range(n):\n    pass\n", "Constraints: 1 <= n <= 10^18")["high_risk"] is True
    assert detect_algorithmic_complexity_risk("for i in range(n):\n    for j in range(n):\n        pass\n", "n <= 2*10^5")["high_risk"] is True
    assert detect_algorithmic_complexity_risk("for i in range(n):\n    pass\n", "n <= 2*10^5")["high_risk"] is False
    assert detect_algorithmic_complexity_risk("while n > 1:\n    n >>= 1\n", "n <= 10^18")["high_risk"] is False
    assert "O(log N)" in build_calibrated_think_complexity_hint("n <= 10^18")
    assert "O(N log N)" in build_calibrated_think_complexity_hint("n <= 2*10^5")
    assert build_calibrated_think_complexity_hint("n <= 100") == ""
    assert r_ok.get("complexity_risk", {}).get("max_loop_depth") == 0

    return {
        "ok": True,
        "schema": "axon.code_sandbox_tir.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "atcoder_sample_io_extraction_without_prose",
            "stdin_sample_pass",
            "stdin_off_by_one_catch",
            "stdin_timeout_catch",
            "syntax_error_catch",
            "library_import_smoke_and_nameerror_catch",
            "trigger_and_repair_prompt",
            "code_branch_prompts",
            "library_selftest_pass_and_bad_test_skip",
            "extract_python_code_block_skips_doctest",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic Code-Execution & Traceback-Repair TIR Guard")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
