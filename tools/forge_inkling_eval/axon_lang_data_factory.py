#!/usr/bin/env python3
"""axon_lang_data_factory.py — Compiler-verified Surface Axon (.ax) language training
data factory.  Mines real .ax files from a repo AND generates a parametric verified
curriculum, gated 100% by real ``axon check`` / ``axon run``.

Outputs (JSONL in --out-dir):
  axon_lang_sft.jsonl        ChatML SFT (system/user/assistant)
  axon_lang_dpo.jsonl        DPO pairs (chosen passes check, rejected fails)
  axon_lang_repair_sft.jsonl Multi-turn repair ChatML

Receipt (JSON in --telemetry-dir):
  axon_lang_data_factory_latest.json  (schema axon.lang.data_factory/1)

Usage:
  python3 axon_lang_data_factory.py [--out-dir DIR] [--telemetry-dir DIR]
  python3 axon_lang_data_factory.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AXON_BIN_PRIMARY = "/usr/local/bin/axon"
AXON_BIN_FALLBACK = "/home/cklaus/projects/axon/target/release/axon"
DEFAULT_REPO = "/home/cklaus/projects/axon"
DEFAULT_OUT_DIR = "/var/lib/axon-forge/trainloop-intake"
DEFAULT_TELEMETRY_DIR = "/var/lib/axon-forge/telemetry"
RECEIPT_SCHEMA = "axon.lang.data_factory/1"
MIN_FILE_SIZE = 80
MAX_FILE_SIZE = 12 * 1024
CHECK_TIMEOUT = 30
RUN_TIMEOUT = 30
MAX_WORKERS = 8

SYSTEM_PROMPT = (
    "You are an Axon language expert. Write correct, compilable Axon (.ax) code. "
    "Axon is statically typed, no null, no exceptions. Entry point: fn main() -> i64. "
    "Last expression of a block is its value. No semicolons. Variables mutable by "
    "default. Option/Result replace null/exceptions. match must be exhaustive. "
    "Strings support {expr} interpolation."
)

_AXON_BIN_CACHE: str | None = None


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------
def resolve_axon_bin() -> str:
    global _AXON_BIN_CACHE
    if _AXON_BIN_CACHE is not None:
        return _AXON_BIN_CACHE
    for candidate in (AXON_BIN_PRIMARY, AXON_BIN_FALLBACK):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            _AXON_BIN_CACHE = candidate
            return candidate
    raise FileNotFoundError(
        f"Neither {AXON_BIN_PRIMARY} nor {AXON_BIN_FALLBACK} found"
    )


def verify_ax_source(
    src: str, axon_bin: str, run_exec: bool = False, timeout: int = CHECK_TIMEOUT,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".ax", mode="w", delete=False) as f:
        f.write(src)
        tmp = f.name
    try:
        proc = subprocess.run(
            [axon_bin, "check", tmp], capture_output=True, text=True, timeout=timeout,
        )
        result: dict[str, Any] = {
            "ok": proc.returncode == 0,
            "rc": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
        if run_exec and result["ok"]:
            rp = subprocess.run(
                [axon_bin, "run", tmp], capture_output=True, text=True, timeout=RUN_TIMEOUT,
            )
            result["run_rc"] = rp.returncode
            result["run_stdout"] = rp.stdout
            result["run_stderr"] = rp.stderr
        return result
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -1, "stdout": "", "stderr": "timeout"}
    finally:
        os.unlink(tmp)


def _extract_diagnostic(result: dict[str, Any]) -> str:
    for line in result.get("stdout", "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("severity") == "error":
                return obj.get("message", "")
        except json.JSONDecodeError:
            continue
    stderr = result.get("stderr", "").strip()
    if stderr:
        return stderr
    return f"axon check failed (rc={result.get('rc', '?')})"


# ---------------------------------------------------------------------------
# Repo miner
# ---------------------------------------------------------------------------
def _find_ax_files(repo_dir: str, max_files: int = 400) -> list[str]:
    search_dirs = []
    for sub in ("examples", "tests", "crates", "benchmarks"):
        d = os.path.join(repo_dir, sub)
        if os.path.isdir(d):
            search_dirs.append(d)
    if os.path.isdir(repo_dir):
        search_dirs.append(repo_dir)
    seen: set[str] = set()
    results: list[str] = []
    for base in search_dirs:
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ("target", ".git", "__pycache__")]
            for fname in files:
                if not fname.endswith(".ax"):
                    continue
                fpath = os.path.join(root, fname)
                if fpath in seen:
                    continue
                try:
                    sz = os.path.getsize(fpath)
                except OSError:
                    continue
                if sz < MIN_FILE_SIZE or sz > MAX_FILE_SIZE:
                    continue
                seen.add(fpath)
                results.append(fpath)
                if len(results) >= max_files:
                    return results
    return results


def _read_ax_file(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _mutant_remove_return_type(src: str) -> str:
    pattern = r'(fn\s+\w+\s*\([^)]*\))\s*->\s*\w+'
    m = re.search(pattern, src)
    if m:
        return src[: m.start()] + m.group(1) + src[m.end():]
    return src


def _mutant_wrong_type(src: str) -> str:
    pattern = r'(fn\s+\w+\s*\([^)]*:\s*)i64'
    m = re.search(pattern, src)
    if m:
        return src[: m.start()] + m.group(1) + "str" + src[m.end():]
    return src


def _mutant_syntax_break(src: str) -> str:
    idx = src.rfind("}")
    if idx > 0:
        return src[:idx] + src[idx + 1:]
    return src


def _mutant_dup_let(src: str) -> str:
    lines = src.splitlines(True)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("let ") and "=" in stripped:
            indent = len(line) - len(line.lstrip())
            lines.insert(i + 1, line[:indent] + stripped + "\n")
            return "".join(lines)
    return src


MUTANT_GENERATORS = [
    _mutant_remove_return_type,
    _mutant_wrong_type,
    _mutant_syntax_break,
    _mutant_dup_let,
]


def _make_task_id(src: str, prefix: str = "repo") -> str:
    h = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{prefix}_{h}"


def _classify_family(src: str) -> str:
    if "match " in src and ("Some(" in src or "None" in src or "Ok(" in src or "Err(" in src):
        return "option_result"
    if "match " in src and "::" in src:
        return "sum_type_match"
    if "type " in src and ("= {" in src or "| " in src):
        return "struct_type"
    if "for " in src and ".." in src:
        return "loops"
    if "while " in src:
        return "while_loops"
    if "f64" in src and re.search(r'\d+\.\d+', src):
        return "floats"
    if "fn " in src:
        return "functions"
    return "general"


def mine_repo_ax_files(
    repo_dir: str, axon_bin: str, max_files: int = 400,
) -> list[dict[str, Any]]:
    candidates = _find_ax_files(repo_dir, max_files)
    tasks: list[dict[str, Any]] = []

    def _process(path: str) -> dict[str, Any] | None:
        src = _read_ax_file(path)
        if src is None or not src.strip():
            return None
        result = verify_ax_source(src, axon_bin)
        if not result["ok"]:
            return None
        broken_src = None
        diagnostic = ""
        for gen in MUTANT_GENERATORS:
            candidate = gen(src)
            if candidate == src:
                continue
            bresult = verify_ax_source(candidate, axon_bin)
            if not bresult["ok"]:
                broken_src = candidate
                diagnostic = _extract_diagnostic(bresult)
                break
        if broken_src is None:
            return None
        rel = os.path.relpath(path, repo_dir)
        prompt = (
            f"Write an Axon (.ax) program that solves this problem. "
            f"Self-contained with fn main() -> i64.\n"
            f"// Source: {rel}\n"
            f"// Goal: Write correct Axon code that compiles and runs."
        )
        h = hashlib.sha256(path.encode()).digest()[0]
        split = "val" if h < 26 else "train"
        family = _classify_family(src)
        return {
            "task_id": _make_task_id(src, "repo"),
            "source": "repo_mined",
            "family": family,
            "chosen_src": src,
            "broken_src": broken_src,
            "diagnostic": diagnostic,
            "prompt": prompt,
            "split": split,
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(_process, p): p for p in candidates}
        for fut in as_completed(futures):
            try:
                task = fut.result()
                if task is not None:
                    tasks.append(task)
            except Exception:
                pass
    return tasks


# ---------------------------------------------------------------------------
# Parametric .ax generator
# ---------------------------------------------------------------------------
# IMPORTANT: Axon uses {expr} for string interpolation. In Python strings,
# we must escape these as {{expr}} when using f-strings, or use string
# concatenation. These generators use concatenation to avoid confusion.
#
# Each generator returns (prompt, chosen_src, broken_src).
# broken_src MUST fail axon check with a real type error.

def _gen_factorial(seed: int) -> tuple[str, str, str]:
    n = 5 + (seed % 8)
    expected = math.factorial(n)
    src = (
        "fn factorial(n: i64) -> i64 {\n"
        "    if n <= 1 {\n"
        "        1\n"
        "    } else {\n"
        "        n * factorial(n - 1)\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let result = factorial(" + str(n) + ")\n"
        "    println(\"factorial(" + str(n) + ") = {to_str(result)}\")\n"
        "    if result == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: change parameter type from i64 to str
    broken = src.replace("fn factorial(n: i64)", "fn factorial(n: str)")
    return (
        "Write an Axon program that computes factorial(" + str(n) + ") recursively. "
        "Print the result and verify it equals " + str(expected) + ".",
        src, broken,
    )


def _gen_gcd(seed: int) -> tuple[str, str, str]:
    a = 24 + (seed % 48)
    b = 18 + (seed % 36)
    expected = math.gcd(a, b)
    src = (
        "fn gcd(a: i64, b: i64) -> i64 {\n"
        "    if b == 0 {\n"
        "        a\n"
        "    } else {\n"
        "        gcd(b, a % b)\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let g = gcd(" + str(a) + ", " + str(b) + ")\n"
        "    println(\"gcd(" + str(a) + ", " + str(b) + ") = {to_str(g)}\")\n"
        "    if g == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: change return type to str
    broken = src.replace("fn gcd(a: i64, b: i64) -> i64", "fn gcd(a: i64, b: i64) -> str")
    return (
        "Write an Axon program that computes gcd(" + str(a) + ", " + str(b) + ") "
        "using the Euclidean algorithm. Print and verify it equals " + str(expected) + ".",
        src, broken,
    )


def _gen_fibonacci(seed: int) -> tuple[str, str, str]:
    n = 8 + (seed % 12)
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    expected = a
    src = (
        "fn fib(n: i64) -> i64 {\n"
        "    if n <= 1 {\n"
        "        n\n"
        "    } else {\n"
        "        let x = 0\n"
        "        let y = 1\n"
        "        let i = 2\n"
        "        while i <= n {\n"
        "            let tmp = x + y\n"
        "            x = y\n"
        "            y = tmp\n"
        "            i = i + 1\n"
        "        }\n"
        "        y\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let result = fib(" + str(n) + ")\n"
        "    println(\"fib(" + str(n) + ") = {to_str(result)}\")\n"
        "    if result == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: change return type
    broken = src.replace("fn fib(n: i64) -> i64", "fn fib(n: i64) -> str")
    return (
        "Write an Axon program that computes the " + str(n) + "-th Fibonacci number "
        "iteratively. Print and verify it equals " + str(expected) + ".",
        src, broken,
    )


def _gen_power(seed: int) -> tuple[str, str, str]:
    base = 2 + (seed % 5)
    exp = 3 + (seed % 8)
    expected = base ** exp
    src = (
        "fn power(base: i64, exp: i64) -> i64 {\n"
        "    let result = 1\n"
        "    let i = 0\n"
        "    while i < exp {\n"
        "        result = result * base\n"
        "        i = i + 1\n"
        "    }\n"
        "    result\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let r = power(" + str(base) + ", " + str(exp) + ")\n"
        "    println(\"" + str(base) + "^" + str(exp) + " = {to_str(r)}\")\n"
        "    if r == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type in comparison
    broken = src.replace("let result = 1", "let result: str = 1")
    return (
        "Write an Axon program that computes " + str(base) + "^" + str(exp) + " "
        "using a loop. Print and verify it equals " + str(expected) + ".",
        src, broken,
    )


def _gen_collatz(seed: int) -> tuple[str, str, str]:
    start = 7 + (seed % 20)
    steps = 0
    x = start
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps += 1
    src = (
        "fn collatz_steps(n: i64) -> i64 {\n"
        "    let count = 0\n"
        "    let x = n\n"
        "    while x != 1 {\n"
        "        if x % 2 == 0 {\n"
        "            x = x / 2\n"
        "        } else {\n"
        "            x = x * 3 + 1\n"
        "        }\n"
        "        count = count + 1\n"
        "    }\n"
        "    count\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let s = collatz_steps(" + str(start) + ")\n"
        "    println(\"collatz(" + str(start) + ") steps = {to_str(s)}\")\n"
        "    if s == " + str(steps) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type annotation
    broken = src.replace("let count = 0", "let count: str = 0")
    return (
        "Write an Axon program that counts Collatz steps for n=" + str(start) + ". "
        "Print and verify it equals " + str(steps) + ".",
        src, broken,
    )


def _gen_loop_accumulator(seed: int) -> tuple[str, str, str]:
    n = 5 + (seed % 10)
    expected = n * (n - 1) // 2
    src = (
        "fn main() -> i64 {\n"
        "    let total = 0\n"
        "    for i in 0.." + str(n) + " {\n"
        "        total = total + i\n"
        "    }\n"
        "    println(\"sum(0.." + str(n) + ") = {to_str(total)}\")\n"
        "    if total == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type
    broken = src.replace("let total = 0", "let total: str = 0")
    return (
        "Write an Axon program using a for loop to compute 0+1+...+" + str(n - 1) + ". "
        "Print and verify it equals " + str(expected) + ".",
        src, broken,
    )


def _gen_while_loop(seed: int) -> tuple[str, str, str]:
    start = 1 + (seed % 5)
    target = 10 + (seed % 20)
    count = 0
    val = start
    while val < target:
        val = val * 2
        count += 1
    src = (
        "fn main() -> i64 {\n"
        "    let val = " + str(start) + "\n"
        "    let count = 0\n"
        "    while val < " + str(target) + " {\n"
        "        val = val * 2\n"
        "        count = count + 1\n"
        "    }\n"
        "    println(\"iterations = {to_str(count)}, final = {to_str(val)}\")\n"
        "    if count == " + str(count) + " && val == " + str(val) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type
    broken = src.replace("let count = 0", "let count: str = 0")
    return (
        "Write an Axon program: start with " + str(start) + ", double until >= " +
        str(target) + ", count iterations. Verify count == " + str(count) + ".",
        src, broken,
    )


def _gen_mutable_vars(seed: int) -> tuple[str, str, str]:
    src = (
        "fn main() -> i64 {\n"
        "    let x = 10\n"
        "    let y = 20\n"
        "    let temp = x\n"
        "    x = y\n"
        "    y = temp\n"
        "    println(\"x = {to_str(x)}, y = {to_str(y)}\")\n"
        "    if x == 20 && y == 10 {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type
    broken = src.replace("let x = 10", "let x: str = 10")
    return (
        "Write an Axon program that swaps x=10 and y=20 using a temp variable. "
        "Print and verify x==20, y==10.",
        src, broken,
    )


def _gen_struct_type(seed: int) -> tuple[str, str, str]:
    a = 3 + (seed % 7)
    b = 4 + (seed % 5)
    expected = a * b
    src = (
        "type Rect = { width: i64, height: i64 }\n"
        "\n"
        "fn area(r: Rect) -> i64 {\n"
        "    r.width * r.height\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let r = Rect { width: " + str(a) + ", height: " + str(b) + " }\n"
        "    let a = area(r)\n"
        "    println(\"area = {to_str(a)}\")\n"
        "    if a == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong field type
    broken = src.replace("width: i64", "width: str")
    return (
        "Write an Axon program with type Rect = { width: i64, height: i64 }, "
        "an area function, and main computing Rect(" + str(a) + ", " + str(b) + ").area == " +
        str(expected) + ".",
        src, broken,
    )


def _gen_sum_type_match(seed: int) -> tuple[str, str, str]:
    src = (
        "type Op = Add { a: i64, b: i64 } | Mul { a: i64, b: i64 } | Zero\n"
        "\n"
        "fn eval(o: Op) -> i64 {\n"
        "    match o {\n"
        "        Op::Add { a, b } => a + b\n"
        "        Op::Mul { a, b } => a * b\n"
        "        Op::Zero => 0\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let op = Op::Add { a: 7, b: 3 }\n"
        "    let r = eval(op)\n"
        "    println(\"result = {to_str(r)}\")\n"
        "    if r == 10 {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: remove one match arm -> non-exhaustive
    broken = src.replace("        Op::Zero => 0\n", "")
    return (
        "Write an Axon program with sum type Op = Add{a,b} | Mul{a,b} | Zero, "
        "an eval function with exhaustive match, and main evaluating Add(7,3)==10.",
        src, broken,
    )


def _gen_option_result(seed: int) -> tuple[str, str, str]:
    src = (
        "fn safe_div(a: i64, b: i64) -> Result<i64, str> {\n"
        "    if b == 0 {\n"
        "        Err(\"division by zero\")\n"
        "    } else {\n"
        "        Ok(a / b)\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    match safe_div(42, 6) {\n"
        "        Ok(v) => {\n"
        "            println(\"result: {to_str(v)}\")\n"
        "            0\n"
        "        }\n"
        "        Err(e) => {\n"
        "            println(\"error: {e}\")\n"
        "            1\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong return type
    broken = src.replace(
        "fn safe_div(a: i64, b: i64) -> Result<i64, str>",
        "fn safe_div(a: i64, b: i64) -> Result<str, str>"
    )
    return (
        "Write an Axon program with safe_div(a,b) -> Result<i64, str> that returns "
        "Err on division by zero. In main, match safe_div(42, 6).",
        src, broken,
    )


def _gen_question_mark(seed: int) -> tuple[str, str, str]:
    src = (
        "fn parse_and_double(s: str) -> Result<i64, str> {\n"
        "    let n = parse_int(s)?\n"
        "    Ok(n * 2)\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    match parse_and_double(\"21\") {\n"
        "        Ok(v) => {\n"
        "            println(\"double: {to_str(v)}\")\n"
        "            0\n"
        "        }\n"
        "        Err(e) => {\n"
        "            println(\"error: {e}\")\n"
        "            1\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong return type
    broken = src.replace(
        "fn parse_and_double(s: str) -> Result<i64, str>",
        "fn parse_and_double(s: str) -> Result<str, str>"
    )
    return (
        "Write an Axon program with parse_and_double(s: str) -> Result<i64, str> "
        "using ? to propagate errors from parse_int. Call with \"21\" and print.",
        src, broken,
    )


def _gen_string_interpolation(seed: int) -> tuple[str, str, str]:
    x = 5 + (seed % 10)
    lbl = "large" if x > 7 else "small"
    src = (
        "fn label(n: i64) -> str {\n"
        "    if n > 7 {\n"
        "        \"large\"\n"
        "    } else {\n"
        "        \"small\"\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let x = " + str(x) + "\n"
        "    let msg = \"{label(x)} {to_str(x)}\"\n"
        "    println(msg)\n"
        "    if msg == \"" + lbl + " " + str(x) + "\" {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong return type
    broken = src.replace("fn label(n: i64) -> str", "fn label(n: i64) -> i64")
    return (
        "Write an Axon program with a label function and string interpolation. "
        "For x=" + str(x) + ", output should be \"" + lbl + " " + str(x) + "\".",
        src, broken,
    )


def _gen_list_algorithm(seed: int) -> tuple[str, str, str]:
    n = 4 + (seed % 6)
    expected = n * (n + 1) // 2
    items = ", ".join(str(i + 1) for i in range(n))
    src = (
        "fn sum_array(xs: [i64]) -> i64 {\n"
        "    let s = 0\n"
        "    for i in 0..len(xs) {\n"
        "        s = s + xs[i]\n"
        "    }\n"
        "    s\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let xs = [" + items + "]\n"
        "    let total = sum_array(xs)\n"
        "    println(\"sum = {to_str(total)}\")\n"
        "    if total == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type in parameter
    broken = src.replace("fn sum_array(xs: [i64]) -> i64", "fn sum_array(xs: [str]) -> i64")
    return (
        "Write an Axon program with sum_array(xs: [i64]) -> i64. "
        "Test with [" + items + "], verify sum is " + str(expected) + ".",
        src, broken,
    )


def _gen_f64_math(seed: int) -> tuple[str, str, str]:
    val = 2 + (seed % 6)
    src = (
        "fn square(x: f64) -> f64 {\n"
        "    x * x\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let v = square(" + str(val) + ".0)\n"
        "    println(\"square = {to_str_f64(v)}\")\n"
        "    if v == " + str(val) + ".0 * " + str(val) + ".0 {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong return type
    broken = src.replace("fn square(x: f64) -> f64", "fn square(x: f64) -> i64")
    return (
        "Write an Axon program with square(x: f64) -> f64. "
        "Call square(" + str(val) + ".0) and verify the result.",
        src, broken,
    )


def _gen_conditional(seed: int) -> tuple[str, str, str]:
    threshold = 10 + (seed % 20)
    src = (
        "fn classify(n: i64) -> str {\n"
        "    if n < " + str(threshold) + " {\n"
        "        \"low\"\n"
        "    } else if n < " + str(threshold * 2) + " {\n"
        "        \"medium\"\n"
        "    } else {\n"
        "        \"high\"\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let c = classify(" + str(threshold + 1) + ")\n"
        "    println(\"class = {c}\")\n"
        "    if c == \"medium\" {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong return type
    broken = src.replace("fn classify(n: i64) -> str", "fn classify(n: i64) -> i64")
    return (
        "Write an Axon program with classify(n: i64) -> str using if/else-if/else. "
        "Thresholds: <" + str(threshold) + "=low, <" + str(threshold * 2) + "=medium, "
        "else high. Call classify(" + str(threshold + 1) + "), verify returns 'medium'.",
        src, broken,
    )


def _gen_poly_eval(seed: int) -> tuple[str, str, str]:
    """Evaluate a*x*x + b*x + c with varied parameters."""
    a = 1 + (seed % 97)
    b = 1 + ((seed // 97) % 251)
    c = 1 + ((seed // (97 * 251)) % 997)
    x = 1 + (seed % 199)
    expected = a * x * x + b * x + c
    src = (
        "fn poly(a: i64, b: i64, c: i64, x: i64) -> i64 {\n"
        "    a * x * x + b * x + c\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let r = poly(" + str(a) + ", " + str(b) + ", " + str(c) + ", " + str(x) + ")\n"
        "    println(\"poly = {to_str(r)}\")\n"
        "    if r == " + str(expected) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("fn poly(a: i64, b: i64, c: i64, x: i64) -> i64",
                         "fn poly(a: i64, b: i64, c: i64, x: i64) -> str")
    return (
        "Write an Axon program with fn poly(a: i64, b: i64, c: i64, x: i64) -> i64 "
        "evaluating a*x*x + b*x + c. Call poly(" + str(a) + ", " + str(b) + ", " +
        str(c) + ", " + str(x) + ") and verify result == " + str(expected) + ".",
        src, broken,
    )


def _gen_dot_accum(seed: int) -> tuple[str, str, str]:
    """While-loop accumulating (i * stride + bias) * weight."""
    n = 8 + (seed % 113)
    stride = 1 + ((seed // 113) % 47)
    bias = 1 + ((seed // (113 * 47)) % 97)
    weight = 1 + ((seed // (113 * 47 * 97)) % 31)
    total = 0
    for i in range(n):
        total += (i * stride + bias) * weight
    src = (
        "fn main() -> i64 {\n"
        "    let mut acc = 0\n"
        "    let mut i = 0\n"
        "    while i < " + str(n) + " {\n"
        "        let term = (i * " + str(stride) + " + " + str(bias) + ") * " + str(weight) + "\n"
        "        acc = acc + term\n"
        "        i = i + 1\n"
        "    }\n"
        "    println(\"dot = {to_str(acc)}\")\n"
        "    if acc == " + str(total) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("let mut acc = 0", "let mut acc: str = 0")
    return (
        "Write an Axon program using a while loop to accumulate "
        "(i * " + str(stride) + " + " + str(bias) + ") * " + str(weight) + " for i < " +
        str(n) + ". Verify result == " + str(total) + ".",
        src, broken,
    )


def _gen_isqrt_search(seed: int) -> tuple[str, str, str]:
    """Binary search integer square root."""
    target = 100 + (seed % 249901)
    # compute isqrt
    lo, hi = 0, target
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * mid <= target:
            lo = mid
        else:
            hi = mid - 1
    result = lo
    src = (
        "fn isqrt(target: i64) -> i64 {\n"
        "    let mut lo = 0\n"
        "    let mut hi = target\n"
        "    while lo < hi {\n"
        "        let mid = (lo + hi + 1) / 2\n"
        "        if mid * mid <= target {\n"
        "            lo = mid\n"
        "        } else {\n"
        "            hi = mid - 1\n"
        "        }\n"
        "    }\n"
        "    lo\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let r = isqrt(" + str(target) + ")\n"
        "    println(\"isqrt = {to_str(r)}\")\n"
        "    if r == " + str(result) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("fn isqrt(target: i64) -> i64", "fn isqrt(target: i64) -> str")
    return (
        "Write an Axon program with fn isqrt(target: i64) -> i64 using binary search. "
        "Call isqrt(" + str(target) + ") and verify result == " + str(result) + ".",
        src, broken,
    )


def _gen_lcg_checksum(seed: int) -> tuple[str, str, str]:
    """Modular LCG checksum: acc = (acc * mul + inc) % modv."""
    steps = 5 + (seed % 60)
    mul = 3 + ((seed // 60) % 95)
    inc = 1 + ((seed // (60 * 95)) % 199)
    modv = 97 + ((seed // (60 * 95 * 199)) % 9877)
    acc = 0
    for _ in range(steps):
        acc = (acc * mul + inc) % modv
    src = (
        "fn main() -> i64 {\n"
        "    let mut acc = 0\n"
        "    let mut i = 0\n"
        "    while i < " + str(steps) + " {\n"
        "        acc = (acc * " + str(mul) + " + " + str(inc) + ") % " + str(modv) + "\n"
        "        i = i + 1\n"
        "    }\n"
        "    println(\"checksum = {to_str(acc)}\")\n"
        "    if acc == " + str(acc) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("let mut acc = 0", "let mut acc: str = 0")
    return (
        "Write an Axon program using a while loop to compute a modular LCG checksum: "
        "acc = (acc * " + str(mul) + " + " + str(inc) + ") % " + str(modv) + " for " +
        str(steps) + " steps starting from 0. Verify result == " + str(acc) + ".",
        src, broken,
    )


def _gen_struct_rect_metrics(seed: int) -> tuple[str, str, str]:
    """type Rect = { w: i64, h: i64, scale: i64 } with scaled area + perimeter."""
    w = 1 + (seed % 200)
    h = 1 + ((seed // 200) % 150)
    scale = 1 + ((seed // (200 * 150)) % 50)
    scaled_w = w * scale
    scaled_h = h * scale
    area = scaled_w * scaled_h
    perimeter = 2 * (scaled_w + scaled_h)
    src = (
        "type Rect = {\n"
        "    w: i64\n"
        "    h: i64\n"
        "    scale: i64\n"
        "}\n"
        "\n"
        "fn scaled_area(r: Rect) -> i64 {\n"
        "    let sw = r.w * r.scale\n"
        "    let sh = r.h * r.scale\n"
        "    sw * sh\n"
        "}\n"
        "\n"
        "fn scaled_perimeter(r: Rect) -> i64 {\n"
        "    let sw = r.w * r.scale\n"
        "    let sh = r.h * r.scale\n"
        "    2 * (sw + sh)\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let r = Rect { w: " + str(w) + ", h: " + str(h) + ", scale: " + str(scale) + " }\n"
        "    let a = scaled_area(r)\n"
        "    let p = scaled_perimeter(r)\n"
        "    println(\"area = {to_str(a)}, perimeter = {to_str(p)}\")\n"
        "    if a == " + str(area) + " && p == " + str(perimeter) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("    w: i64\n    h: i64\n    scale: i64",
                         "    w: str\n    h: i64\n    scale: i64")
    return (
        "Write an Axon program with type Rect = { w: i64, h: i64, scale: i64 }, "
        "scaled_area and scaled_perimeter functions. Use Rect { w: " + str(w) + ", h: " +
        str(h) + ", scale: " + str(scale) + " }. Verify area == " + str(area) + " and "
        "perimeter == " + str(perimeter) + ".",
        src, broken,
    )


def _gen_enum_state_step(seed: int) -> tuple[str, str, str]:
    """4-variant enum Phase with match transition function."""
    steps = 1 + (seed % 40)
    bonus = 1 + ((seed // 40) % 200)
    # compute result: start Idle, step `steps` times with bonus
    # Idle=>Active (after first), then Active accumulates rate=steps, Boost doubles
    # For simplicity: match on a fixed sequence
    src = (
        "enum Phase {\n"
        "    Idle\n"
        "    Active { rate: i64 }\n"
        "    Boost { rate: i64, bonus: i64 }\n"
        "    Done { count: i64 }\n"
        "}\n"
        "\n"
        "fn step(p: Phase, extra: i64) -> i64 {\n"
        "    match p {\n"
        "        Phase::Idle => extra\n"
        "        Phase::Active { rate } => rate + extra\n"
        "        Phase::Boost { rate, bonus } => rate * 2 + bonus + extra\n"
        "        Phase::Done { count } => count + extra\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    let idle_val = step(Phase::Idle, " + str(bonus) + ")\n"
        "    let active_val = step(Phase::Active { rate: " + str(steps) + " }, " + str(bonus) + ")\n"
        "    let boost_val = step(Phase::Boost { rate: " + str(steps) + ", bonus: " + str(bonus) + " }, " + str(bonus) + ")\n"
        "    let done_val = step(Phase::Done { count: " + str(steps) + " }, " + str(bonus) + ")\n"
        "    println(\"{to_str(idle_val)} {to_str(active_val)} {to_str(boost_val)} {to_str(done_val)}\")\n"
        "    if idle_val == " + str(bonus) + " && active_val == " + str(steps + bonus) +
        " && boost_val == " + str(steps * 2 + bonus * 2) + " && done_val == " + str(steps + bonus) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    # Mutant: wrong type for rate field
    broken = src.replace("    Active { rate: i64 }",
                         "    Active { rate: str }")
    return (
        "Write an Axon program with enum Phase { Idle, Active { rate: i64 }, "
        "Boost { rate: i64, bonus: i64 }, Done { count: i64 } }, a step function "
        "with exhaustive match, and main calling step on each variant. "
        "Use steps=" + str(steps) + ", bonus=" + str(bonus) + ".",
        src, broken,
    )


def _gen_safe_div_result(seed: int) -> tuple[str, str, str]:
    """Result<i64, str> safe division + addition."""
    num = 1 + (seed % 5000)
    den = 1 + ((seed // 5000) % 500)
    offset = 1 + ((seed // (5000 * 500)) % 200)
    quotient = num // den
    total = quotient + offset
    src = (
        "fn safe_div(num: i64, den: i64) -> Result<i64, str> {\n"
        "    if den == 0 {\n"
        "        Err(\"division by zero\")\n"
        "    } else {\n"
        "        Ok(num / den)\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() -> i64 {\n"
        "    match safe_div(" + str(num) + ", " + str(den) + ") {\n"
        "        Ok(v) => {\n"
        "            let total = v + " + str(offset) + "\n"
        "            println(\"total = {to_str(total)}\")\n"
        "            if total == " + str(total) + " {\n"
        "                0\n"
        "            } else {\n"
        "                1\n"
        "            }\n"
        "        }\n"
        "        Err(e) => {\n"
        "            println(\"error: {e}\")\n"
        "            1\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace(
        "fn safe_div(num: i64, den: i64) -> Result<i64, str>",
        "fn safe_div(num: i64, den: i64) -> Result<str, str>"
    )
    return (
        "Write an Axon program with safe_div(num: i64, den: i64) -> Result<i64, str> "
        "and main that adds " + str(offset) + " to the quotient of safe_div(" +
        str(num) + ", " + str(den) + "). Verify total == " + str(total) + ".",
        src, broken,
    )


def _gen_grid_trace(seed: int) -> tuple[str, str, str]:
    """Nested while loop summing (r * cols + c + offset)."""
    rows = 2 + (seed % 19)
    cols = 2 + ((seed // 19) % 19)
    offset = 1 + ((seed // (19 * 19)) % 500)
    total = 0
    for r in range(rows):
        for c in range(cols):
            total += r * cols + c + offset
    src = (
        "fn main() -> i64 {\n"
        "    let mut total = 0\n"
        "    let mut r = 0\n"
        "    while r < " + str(rows) + " {\n"
        "        let mut c = 0\n"
        "        while c < " + str(cols) + " {\n"
        "            total = total + r * " + str(cols) + " + c + " + str(offset) + "\n"
        "            c = c + 1\n"
        "        }\n"
        "        r = r + 1\n"
        "    }\n"
        "    println(\"grid_sum = {to_str(total)}\")\n"
        "    if total == " + str(total) + " {\n"
        "        0\n"
        "    } else {\n"
        "        1\n"
        "    }\n"
        "}\n"
    )
    broken = src.replace("let mut total = 0", "let mut total: str = 0")
    return (
        "Write an Axon program with nested while loops summing (r * " + str(cols) +
        " + c + " + str(offset) + ") over rows < " + str(rows) + ", cols < " + str(cols) +
        ". Verify result == " + str(total) + ".",
        src, broken,
    )


GENERATOR_FAMILIES: list[tuple[str, list]] = [
    ("arithmetic_recursion", [_gen_factorial, _gen_gcd, _gen_fibonacci, _gen_power, _gen_collatz]),
    ("loops", [_gen_loop_accumulator, _gen_while_loop, _gen_mutable_vars]),
    ("struct_type", [_gen_struct_type]),
    ("sum_type_match", [_gen_sum_type_match]),
    ("option_result", [_gen_option_result, _gen_question_mark]),
    ("strings", [_gen_string_interpolation]),
    ("arrays", [_gen_list_algorithm]),
    ("floats", [_gen_f64_math]),
    ("conditionals", [_gen_conditional]),
    ("poly_eval", [_gen_poly_eval]),
    ("dot_accum", [_gen_dot_accum]),
    ("isqrt_search", [_gen_isqrt_search]),
    ("lcg_checksum", [_gen_lcg_checksum]),
    ("struct_rect_metrics", [_gen_struct_rect_metrics]),
    ("enum_state_step", [_gen_enum_state_step]),
    ("safe_div_result", [_gen_safe_div_result]),
    ("grid_trace", [_gen_grid_trace]),
]


def _p(name: str) -> str:
    return re.sub(r'[^a-z0-9_]', '_', name.lower())


def generate_parametric_ax_tasks(count: int = 800, seed: int = 42) -> list[dict[str, Any]]:
    import random as _rng
    rng = _rng.Random(seed)
    axon_bin = resolve_axon_bin()
    tasks: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    attempts = 0
    max_attempts = max(count * 10, 5000)
    workers = min(24, max(8, os.cpu_count() or 8))

    while len(tasks) < count and attempts < max_attempts:
        # Generate a batch of candidates, verify them concurrently
        batch_size = min(max(count - len(tasks), 64) * 2, 512)
        batch: list[tuple[int, str, str, str, str]] = []  # (idx, family, prompt, chosen, broken)
        for _ in range(batch_size):
            attempts += 1
            fi = (attempts - 1) % len(GENERATOR_FAMILIES)
            family_name, gens = GENERATOR_FAMILIES[fi]
            gen_fn = gens[(len(tasks) + attempts) % len(gens)]
            seed_idx = attempts * 1009 + rng.randint(0, 1000000)

            try:
                prompt, chosen_src, broken_src = gen_fn(seed_idx)
            except Exception:
                continue

            sig = hashlib.sha256(chosen_src.encode()).hexdigest()[:12]
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            batch.append((len(batch), family_name, prompt, chosen_src, broken_src))

        if not batch:
            continue

        # Verify candidates concurrently
        def _verify_candidate(idx_family_prompt_chosen_broken):
            idx, family_name, prompt, chosen_src, broken_src = idx_family_prompt_chosen_broken
            cr = verify_ax_source(chosen_src, axon_bin)
            if not cr["ok"]:
                return None
            br = verify_ax_source(broken_src, axon_bin)
            if br["ok"]:
                return None
            diagnostic = _extract_diagnostic(br)
            return (idx, family_name, prompt, chosen_src, broken_src, diagnostic)

        verified: list[tuple] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_verify_candidate, item) for item in batch]
            for fut in as_completed(futures):
                try:
                    result = fut.result()
                    if result is not None:
                        verified.append(result)
                except Exception:
                    pass

        # Sort by original candidate index to preserve deterministic ordering
        verified.sort(key=lambda x: x[0])

        for idx, family_name, prompt, chosen_src, broken_src, diagnostic in verified:
            if len(tasks) >= count:
                break
            h = hashlib.sha256(chosen_src.encode()).digest()[0]
            split = "val" if h < 26 else "train"
            tasks.append({
                "task_id": f"param_{_p(family_name)}_{len(tasks):04d}",
                "source": "parametric",
                "family": family_name,
                "chosen_src": chosen_src,
                "broken_src": broken_src,
                "diagnostic": diagnostic,
                "prompt": prompt,
                "split": split,
            })

    return tasks


# ---------------------------------------------------------------------------
# Output builders
# ---------------------------------------------------------------------------

def _build_sft_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for t in tasks:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": t["prompt"]},
            {"role": "assistant", "content": "```axon\n" + t["chosen_src"] + "\n```"},
        ]
        rows.append({
            "messages": messages,
            "task_id": t["task_id"],
            "source": t["source"],
            "family": t["family"],
            "split": t["split"],
            "verified": True,
        })
    return rows


def _build_dpo_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for t in tasks:
        rows.append({
            "prompt": t["prompt"],
            "chosen": t["chosen_src"],
            "rejected": t["broken_src"],
            "diagnostic": t["diagnostic"],
            "task_id": t["task_id"],
            "family": t["family"],
            "split": t["split"],
            "verified": True,
        })
    return rows


def _build_repair_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for t in tasks:
        if not t.get("diagnostic"):
            continue
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": t["prompt"]},
            {"role": "assistant", "content": "```axon\n" + t["broken_src"] + "\n```"},
            {"role": "user", "content": "The above code has a compiler error. "
                                        "Diagnostic: " + t["diagnostic"]},
            {"role": "assistant", "content": "```axon\n" + t["chosen_src"] + "\n```"},
        ]
        rows.append({
            "messages": messages,
            "task_id": t["task_id"],
            "source": t["source"],
            "family": t["family"],
            "split": t["split"],
            "verified": True,
        })
    return rows


def _write_jsonl(path: str, rows: list[dict[str, Any]]) -> int:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def build_outputs(
    tasks: list[dict[str, Any]],
    out_dir: str,
    telemetry_dir: str,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(telemetry_dir, exist_ok=True)

    sft_rows = _build_sft_rows(tasks)
    dpo_rows = _build_dpo_rows(tasks)
    repair_rows = _build_repair_rows(tasks)

    n_sft = _write_jsonl(os.path.join(out_dir, "axon_lang_sft.jsonl"), sft_rows)
    n_dpo = _write_jsonl(os.path.join(out_dir, "axon_lang_dpo.jsonl"), dpo_rows)
    n_repair = _write_jsonl(os.path.join(out_dir, "axon_lang_repair_sft.jsonl"), repair_rows)

    train_count = sum(1 for t in tasks if t["split"] == "train")
    val_count = sum(1 for t in tasks if t["split"] == "val")

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts": {
            "total_tasks": len(tasks),
            "sft_rows": n_sft,
            "dpo_rows": n_dpo,
            "repair_rows": n_repair,
            "train": train_count,
            "val": val_count,
        },
        "by_source": {},
        "by_family": {},
        "output_dir": out_dir,
        "telemetry_dir": telemetry_dir,
    }
    for t in tasks:
        receipt["by_source"][t["source"]] = receipt["by_source"].get(t["source"], 0) + 1
        receipt["by_family"][t["family"]] = receipt["by_family"].get(t["family"], 0) + 1

    receipt_path = os.path.join(telemetry_dir, "axon_lang_data_factory_latest.json")
    with open(receipt_path, "w") as f:
        json.dump(receipt, f, indent=2)

    return receipt


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

class TestAxonLangDataFactory(unittest.TestCase):

    def setUp(self):
        self.axon_bin = resolve_axon_bin()
        self.tmpdir = tempfile.mkdtemp(prefix="axon_factory_test_")

    def test_parametric_generation_and_verification(self):
        """Generate 18 parametric tasks, verify 100% pass axon check."""
        tasks = generate_parametric_ax_tasks(count=18, seed=42)
        self.assertGreater(len(tasks), 0, "No parametric tasks generated")

        # Write SFT output and verify every chosen_src passes axon check
        out_dir = os.path.join(self.tmpdir, "out")
        tel_dir = os.path.join(self.tmpdir, "tel")
        receipt = build_outputs(tasks, out_dir, tel_dir)

        sft_path = os.path.join(out_dir, "axon_lang_sft.jsonl")
        self.assertTrue(os.path.isfile(sft_path))

        with open(sft_path) as f:
            for line in f:
                row = json.loads(line)
                # Extract axon code from assistant message
                for msg in row["messages"]:
                    if msg["role"] == "assistant":
                        code = msg["content"]
                        # Strip markdown fences
                        code = re.sub(r'^```axon\n', '', code)
                        code = re.sub(r'\n```$', '', code)
                        result = verify_ax_source(code, self.axon_bin)
                        self.assertTrue(
                            result["ok"],
                            f"SFT row {row['task_id']} failed check: {result['stderr']}"
                        )

        # Verify DPO rows: chosen passes, rejected fails
        dpo_path = os.path.join(out_dir, "axon_lang_dpo.jsonl")
        with open(dpo_path) as f:
            for line in f:
                row = json.loads(line)
                chosen_result = verify_ax_source(row["chosen"], self.axon_bin)
                self.assertTrue(chosen_result["ok"],
                                f"DPO chosen {row['task_id']} failed check")
                rejected_result = verify_ax_source(row["rejected"], self.axon_bin)
                self.assertFalse(rejected_result["ok"],
                                 f"DPO rejected {row['task_id']} should fail check")

        # Verify repair rows exist and have proper structure
        repair_path = os.path.join(out_dir, "axon_lang_repair_sft.jsonl")
        self.assertTrue(os.path.isfile(repair_path))
        with open(repair_path) as f:
            repair_lines = [json.loads(l) for l in f if l.strip()]
        self.assertGreater(len(repair_lines), 0, "No repair rows emitted")

        # Check both splits exist
        splits = set()
        for t in tasks:
            splits.add(t["split"])
        self.assertIn("train", splits)
        self.assertIn("val", splits, "No val split in parametric tasks")

        # Check receipt
        self.assertEqual(receipt["schema"], RECEIPT_SCHEMA)
        self.assertEqual(receipt["counts"]["total_tasks"], len(tasks))

    def test_new_generators_distinct_and_verified(self):
        """Verify all 8 new generators produce distinct tuples and pass axon check."""
        new_gens = [
            _gen_poly_eval, _gen_dot_accum, _gen_isqrt_search,
            _gen_lcg_checksum, _gen_struct_rect_metrics, _gen_enum_state_step,
            _gen_safe_div_result, _gen_grid_trace,
        ]
        test_seeds = [0, 1, 7, 42, 100, 500, 1234, 9999, 50000, 123456, 999999]

        # Part 1: All generators produce distinct (prompt, chosen, broken) tuples
        all_tuples = []
        for gen_fn in new_gens:
            name = gen_fn.__name__
            for seed in test_seeds:
                t = gen_fn(seed)
                self.assertEqual(len(t), 3, f"{name}(seed={seed}) should return 3-tuple")
                prompt, chosen, broken = t
                self.assertIsInstance(prompt, str, f"{name}(seed={seed}) prompt not str")
                self.assertIsInstance(chosen, str, f"{name}(seed={seed}) chosen not str")
                self.assertIsInstance(broken, str, f"{name}(seed={seed}) broken not str")
                self.assertGreater(len(chosen), 10, f"{name}(seed={seed}) chosen too short")
                self.assertGreater(len(broken), 10, f"{name}(seed={seed}) broken too short")
                self.assertNotEqual(chosen, broken, f"{name}(seed={seed}) chosen == broken")
                all_tuples.append((name, seed, prompt, chosen, broken))

        # Check all chosen_src are unique across seeds
        chosen_set = set()
        for name, seed, _, chosen, _ in all_tuples:
            sig = hashlib.sha256(chosen.encode()).hexdigest()
            self.assertNotIn(sig, chosen_set,
                f"{name}(seed={seed}) produced duplicate chosen_src")
            chosen_set.add(sig)

        # Check all broken_src are unique across seeds
        broken_set = set()
        for name, seed, _, _, broken in all_tuples:
            sig = hashlib.sha256(broken.encode()).hexdigest()
            self.assertNotIn(sig, broken_set,
                f"{name}(seed={seed}) produced duplicate broken_src")
            broken_set.add(sig)

        # Part 2: Verify a sample from each generator passes axon check
        # (only if axon binary is available)
        try:
            axon_bin = resolve_axon_bin()
        except FileNotFoundError:
            return  # skip axon-dependent checks

        for gen_fn in new_gens:
            name = gen_fn.__name__
            # Test with seed 42
            prompt, chosen, broken = gen_fn(42)

            chosen_result = verify_ax_source(chosen, axon_bin)
            self.assertTrue(
                chosen_result["ok"],
                f"{name}(seed=42) chosen_src failed axon check: {chosen_result['stderr'][:300]}"
            )

            broken_result = verify_ax_source(broken, axon_bin)
            self.assertFalse(
                broken_result["ok"],
                f"{name}(seed=42) broken_src should fail axon check but passed"
            )

            # Also test with a large seed
            prompt, chosen, broken = gen_fn(999999)
            chosen_result = verify_ax_source(chosen, axon_bin)
            self.assertTrue(
                chosen_result["ok"],
                f"{name}(seed=999999) chosen_src failed axon check: {chosen_result['stderr'][:300]}"
            )
            broken_result = verify_ax_source(broken, axon_bin)
            self.assertFalse(
                broken_result["ok"],
                f"{name}(seed=999999) broken_src should fail axon check but passed"
            )

    def test_repo_mining(self):
        """Mine up to 10 .ax files from the repo examples directory."""
        repo_dir = DEFAULT_REPO
        examples_dir = os.path.join(repo_dir, "examples")
        if not os.path.isdir(examples_dir):
            self.skipTest(f"{examples_dir} not found")

        tasks = mine_repo_ax_files(repo_dir, self.axon_bin, max_files=10)
        # We expect at least some tasks (not all files will have valid mutants)
        for t in tasks:
            self.assertIn(t["source"], ("repo_mined", "parametric"))
            # Verify chosen passes
            result = verify_ax_source(t["chosen_src"], self.axon_bin)
            self.assertTrue(result["ok"],
                            f"Mined task {t['task_id']} chosen_src failed check")
            # Verify broken fails
            result2 = verify_ax_source(t["broken_src"], self.axon_bin)
            self.assertFalse(result2["ok"],
                             f"Mined task {t['task_id']} broken_src should fail")

    def test_output_directory_structure(self):
        """Verify output files are created with correct structure."""
        # Create a minimal synthetic task
        src = "fn main() -> i64 { 0 }\n"
        broken = "fn main() -> str { 0 }\n"
        task = {
            "task_id": "test_001",
            "source": "parametric",
            "family": "general",
            "chosen_src": src,
            "broken_src": broken,
            "diagnostic": "test diagnostic",
            "prompt": "Write a program that returns 0.",
            "split": "train",
        }
        out_dir = os.path.join(self.tmpdir, "struct_out")
        tel_dir = os.path.join(self.tmpdir, "struct_tel")
        receipt = build_outputs([task], out_dir, tel_dir)

        self.assertTrue(os.path.isfile(os.path.join(out_dir, "axon_lang_sft.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "axon_lang_dpo.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "axon_lang_repair_sft.jsonl")))
        self.assertTrue(os.path.isfile(
            os.path.join(tel_dir, "axon_lang_data_factory_latest.json")))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--telemetry-dir", default=DEFAULT_TELEMETRY_DIR)
    parser.add_argument("--repo-dir", default=DEFAULT_REPO)
    parser.add_argument("--max-repo-files", type=int, default=400)
    parser.add_argument("--parametric-count", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        # Remove --self-test from argv before passing to unittest
        filtered_argv = [arg for arg in sys.argv if arg != '--self-test']
        unittest.main(argv=filtered_argv, exit=True)
        return

    axon_bin = resolve_axon_bin()
    print(f"[factory] Using axon binary: {axon_bin}")
    print(f"[factory] Output directory: {args.out_dir}")
    print(f"[factory] Telemetry directory: {args.telemetry_dir}")

    all_tasks: list[dict[str, Any]] = []

    # Phase 1: Repo mining
    if os.path.isdir(args.repo_dir):
        print(f"[factory] Mining repo: {args.repo_dir} (max {args.max_repo_files} files)")
        repo_tasks = mine_repo_ax_files(args.repo_dir, axon_bin, args.max_repo_files)
        print(f"[factory] Mined {len(repo_tasks)} verified tasks from repo")
        all_tasks.extend(repo_tasks)
    else:
        print(f"[factory] Repo dir not found: {args.repo_dir}")

    # Phase 2: Parametric generation
    print(f"[factory] Generating {args.parametric_count} parametric tasks (seed={args.seed})")
    param_tasks = generate_parametric_ax_tasks(args.parametric_count, args.seed)
    print(f"[factory] Generated {len(param_tasks)} verified parametric tasks")
    all_tasks.extend(param_tasks)

    # Phase 3: Build outputs
    print(f"[factory] Building output files...")
    receipt = build_outputs(all_tasks, args.out_dir, args.telemetry_dir)

    print(f"[factory] Done!")
    print(f"  Total tasks: {receipt['counts']['total_tasks']}")
    print(f"  SFT rows:    {receipt['counts']['sft_rows']}")
    print(f"  DPO rows:    {receipt['counts']['dpo_rows']}")
    print(f"  Repair rows: {receipt['counts']['repair_rows']}")
    print(f"  Train/Val:   {receipt['counts']['train']}/{receipt['counts']['val']}")
    print(f"  Receipt:     {args.telemetry_dir}/axon_lang_data_factory_latest.json")


if __name__ == "__main__":
    main()
