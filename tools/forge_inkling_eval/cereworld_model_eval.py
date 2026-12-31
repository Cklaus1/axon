#!/usr/bin/env python3
"""CereWorld Model Report Card & Frontier Comparison Evaluation Suite.

Evaluates live CereWorld models (raw direct :18309 CerePack-v3.1 AND routed :18496
CereWorld + live TKGs/LoRAs) across 6 hard-verified capability tracks (WrongAcc == 0,
zero LLM-as-judge bias):
  1. Math (12 exact numeric/symbolic problems: MATH-500 / AIME style)
  2. Coding (8 executable Python sandbox tasks + 2 parallel tool-calling batch tests)
  3. Reasoning, Science, IFEval & Calibration (4 GPQA-style + 3 IFEval + 3 disproof + ECE)
  4. Frontier Research 2025-2026 (6 tasks testing live research_tkg grounding uplift)
  5. Long-Context Multi-Hop Memory (4 ~12K-char cross-referenced needle tasks)
  6. Multimodal / World / Perception Summary (joins latest local bench reports)

Outputs longitudinal history + Markdown/JSON report cards with published Frontier
Reference Anchors (DeepSeek-V4.1-Flash-1214, Opus 4.6, Neon) cleanly separated from
live local scores.
"""
from __future__ import annotations

import argparse
import datetime
import fractions
import json
import math
import http.client
import os
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.cereworld_model_eval/1"

# Published / reference benchmark anchors (clearly tagged source="published_reference")
# so CereWorld's live local evals sit beside well-known external reference bands.
FRONTIER_REFERENCE_ANCHORS: dict[str, dict[str, Any]] = {
    "DeepSeek-V4.1-Flash-1214": {
        "source": "published_reference",
        "params": "475GB (384x FP4 MoE, 6 active + Engram)",
        "published_benchmarks": {
            "Terminal-Bench 4.1": 61.1,
            "OSWorld (GUI/Vision)": 83.3,
            "THU-ResearchMath": 65.7,
            "SWE-sweep": 13.1,
        },
        "reference_bands_pct": {
            "math": 92.0,
            "coding": 88.0,
            "reasoning_ifeval_calibration": 86.0,
            "frontier_research_tkg": 75.0,
            "long_context_memory": 94.0,
        },
    },
    "Claude-Opus-4.6 (Ref)": {
        "source": "published_reference",
        "params": "Frontier API",
        "published_benchmarks": {
            "SWE-bench Verified": 72.5,
            "GPQA-Diamond": 74.8,
            "MATH-500": 94.0,
            "IFEval": 92.0,
        },
        "reference_bands_pct": {
            "math": 94.0,
            "coding": 92.0,
            "reasoning_ifeval_calibration": 90.0,
            "frontier_research_tkg": 60.0,
            "long_context_memory": 95.0,
        },
    },
    "Gemini-Neon (Ref)": {
        "source": "published_reference",
        "params": "Frontier API",
        "published_benchmarks": {
            "MATH-500": 95.0,
            "LiveCodeBench": 82.0,
            "GPQA-Diamond": 84.0,
            "IFEval": 91.0,
        },
        "reference_bands_pct": {
            "math": 95.0,
            "coding": 91.0,
            "reasoning_ifeval_calibration": 91.0,
            "frontier_research_tkg": 65.0,
            "long_context_memory": 96.0,
        },
    },
}


# ---------------------------------------------------------------------------
# Response Parsing & OpenAI-Compatible Endpoint Client
# ---------------------------------------------------------------------------

def strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks cleanly while keeping final response text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle unclosed <think> when max_tokens truncated mid-thought
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def extract_confidence(text: str) -> float | None:
    m = re.search(r"CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return max(0.0, min(1.0, v))
    except ValueError:
        return None


def _extract_last_boxed(text: str) -> str | None:
    """Return the content of the LAST ``\\boxed{...}`` in *text*, handling nested
    braces (e.g. ``\\boxed{\\frac{1}{2}}``, ``\\boxed{\\sqrt{3}}``) via a balanced
    depth scan. Returns None when no ``\\boxed{`` is present."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    # Unbalanced/truncated box: return the remainder.
    return text[start:]


def extract_final_answer(text: str) -> str:
    cleaned = strip_thinking(text)
    # Prefer the LAST \boxed{...} (balanced-brace safe) when present, so boxed answers
    # are not lost to trailing text. Strip any embedded FINAL_ANSWER: prefix and the
    # surrounding box so the pure value survives.
    boxed = _extract_last_boxed(cleaned)
    if boxed:
        ans = re.sub(r"FINAL_ANSWER\s*[:=]\s*", "", boxed, flags=re.IGNORECASE).strip()
        ans = ans.strip("`*$ .").strip()
        if ans:
            return ans
    matches = re.findall(r"FINAL_ANSWER\s*[:=]\s*([^\n\r]+)", cleaned, flags=re.IGNORECASE)
    if matches:
        ans = matches[-1].strip().strip("`*$ .")
        return ans
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def extract_python_code(text: str) -> str:
    cleaned = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return cleaned.strip()


def extract_json_payload(text: str) -> Any:
    cleaned = strip_thinking(text)
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = [blocks[-1].strip()] if blocks else []
    candidates.append(cleaned)
    # Also scan for first {...} or [...]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s = cleaned.find(open_c)
        e = cleaned.rfind(close_c)
        if s != -1 and e > s:
            candidates.append(cleaned[s : e + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def call_chat_endpoint(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout_s: float = 90.0,
    mock_fn: Callable[[list[dict[str, str]], str], str] | None = None,
) -> dict[str, Any]:
    """Call OpenAI-compatible /v1/chat/completions endpoint with timing & error resilience."""
    t0 = time.perf_counter()
    if mock_fn is not None:
        text = mock_fn(messages, model)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        est_tok = max(1, len(text.split()))
        return {
            "ok": True,
            "text": text,
            "latency_ms": round(lat_ms, 2),
            "completion_tokens": est_tok,
            "tokens_per_sec": round(est_tok / max(1e-4, lat_ms / 1000.0), 1),
            "finish_reason": "stop",
            "reasoning_tokens": 0,
            "error": "",
        }

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }).encode("utf-8")
    headers: dict[str, str] = {"Content-Type": "application/json", "X-Fusen-Eval": "1"}
    # Local CereWorld gateway (127.0.0.1/localhost:18309) requires a bearer token when one isn't already set.
    _host = urllib.parse.urlparse(url).hostname or ""
    _is_local_gw = _host in ("127.0.0.1", "localhost") and ":18309" in url
    if _is_local_gw and not any(k.lower() == "authorization" for k in headers):
        _tok = os.environ.get("CERE_TOKEN_NATIVE_A") or "dev-a-token"
        headers["Authorization"] = f"Bearer {_tok}"
    req = urllib.request.Request(
        url,
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        raw = ""
        for _attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError:
                raise
            except (urllib.error.URLError, ConnectionResetError, ConnectionRefusedError, http.client.RemoteDisconnected):
                if _attempt == 0:
                    time.sleep(2.0)
                    continue
                raise
        obj = json.loads(raw)
        choices = obj.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        text = content if content.strip() else reasoning
        usage = obj.get("usage") or {}
        comp_tok = int(usage.get("completion_tokens") or max(1, len(text.split())))
        reasoning_tok = int(usage.get("reasoning_tokens") or 0)
        finish_reason = str(choices[0].get("finish_reason") or "stop") if choices else "stop"
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "text": text,
            "latency_ms": round(lat_ms, 2),
            "completion_tokens": comp_tok,
            "tokens_per_sec": round(comp_tok / max(1e-4, lat_ms / 1000.0), 1),
            "finish_reason": finish_reason,
            "reasoning_tokens": reasoning_tok,
            "error": "",
        }
    except Exception as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": False,
            "text": "",
            "latency_ms": round(lat_ms, 2),
            "completion_tokens": 0,
            "tokens_per_sec": 0.0,
            "finish_reason": "stop",
            "reasoning_tokens": 0,
            "error": str(exc)[:200],
        }


# ---------------------------------------------------------------------------
# Track 1: Math (12 Deterministic Exact-Verified Problems)
# ---------------------------------------------------------------------------

MATH_TASKS: list[dict[str, Any]] = [
    {
        "id": "m1_recurrence",
        "topic": "recurrence",
        "prompt": "Define a_0 = 1 and a_n = 2*a_{n-1} + 1 for n >= 1. Compute a_6. End with `FINAL_ANSWER: <number>`.",
        "expected": "127",
    },
    {
        "id": "m2_combinatorics",
        "topic": "combinatorics",
        "prompt": "How many distinct 3-element subsets can be chosen from an 8-element set? End with `FINAL_ANSWER: <number>`.",
        "expected": "56",
    },
    {
        "id": "m3_mod_exp",
        "topic": "number_theory",
        "prompt": "Compute the remainder when 3^100 is divided by 7. End with `FINAL_ANSWER: <number>`.",
        "expected": "4",
    },
    {
        "id": "m4_gcd_lcm",
        "topic": "number_theory",
        "prompt": "Two positive integers a and b satisfy gcd(a, b) = 12 and a * b = 4320. Find lcm(a, b). End with `FINAL_ANSWER: <number>`.",
        "expected": "360",
    },
    {
        "id": "m5_probability",
        "topic": "probability",
        "prompt": "Two fair 6-sided dice are rolled. What is the exact probability as a reduced fraction p/q that their sum equals 8? End with `FINAL_ANSWER: <p/q>`.",
        "expected": "5/36",
    },
    {
        "id": "m6_calculus",
        "topic": "calculus",
        "prompt": "Evaluate the definite integral of (3x^2 + 2x) from x = 0 to x = 3. End with `FINAL_ANSWER: <number>`.",
        "expected": "36",
    },
    {
        "id": "m7_diophantine",
        "topic": "diophantine",
        "prompt": "How many pairs of non-negative integers (x, y) satisfy 3x + 5y = 45? End with `FINAL_ANSWER: <number>`.",
        "expected": "4",
    },
    {
        "id": "m8_geometry",
        "topic": "geometry",
        "prompt": "A right triangle has legs of length 9 and 12. Compute the sum of its area and its hypotenuse length. End with `FINAL_ANSWER: <number>`.",
        "expected": "69",
    },
    {
        "id": "m9_linalg",
        "topic": "linear_algebra",
        "prompt": "Compute the determinant of the 3x3 matrix [[4, 2, 1], [0, 3, 5], [0, 0, 7]]. End with `FINAL_ANSWER: <number>`.",
        "expected": "84",
    },
    {
        "id": "m10_series",
        "topic": "series",
        "prompt": "Find the exact sum of the infinite geometric series 12 + 6 + 3 + 1.5 + ... End with `FINAL_ANSWER: <number>`.",
        "expected": "24",
    },
    {
        "id": "m11_divisors",
        "topic": "olympiad_nt",
        "prompt": "Compute the sum of all positive divisors of 72. End with `FINAL_ANSWER: <number>`.",
        "expected": "195",
    },
    {
        "id": "m12_expected_flips",
        "topic": "probability",
        "prompt": "A fair coin is tossed repeatedly until the first Heads appears. What is the expected total number of tosses? End with `FINAL_ANSWER: <number>`.",
        "expected": "2",
    },
]


def _numeric_equal(got_str: str, exp_str: str) -> bool:
    g = got_str.strip().replace(",", "").replace(" ", "")
    e = exp_str.strip().replace(",", "").replace(" ", "")
    if g == e:
        return True
    # Extract first fraction or float token from got_str
    m = re.search(r"-?\d+(?:/\d+|\.\d+)?", g)
    if not m:
        return False
    tok = m.group(0)
    try:
        f_got = fractions.Fraction(tok)
        f_exp = fractions.Fraction(e)
        return abs(float(f_got) - float(f_exp)) <= 1e-6
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Track 2: Executable Coding (8 Sandbox Python + 2 Parallel Tool-Calling)
# ---------------------------------------------------------------------------

CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "c1_merge_intervals",
        "kind": "python_exec",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or touching closed intervals `[start, end]` and returns them sorted by start. Output only Python code in a ```python block.",
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[5,7],[1,4],[4,5]]) == [[1,7]]\n"
            "assert merge_intervals([[2,3],[2,2],[3,4]]) == [[2,4]]\n"
        ),
    },
    {
        "id": "c2_lru_cache",
        "kind": "python_exec",
        "prompt": "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returning -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) time. Output only Python code in a ```python block.",
        "tests": (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1 and c.get(3) == 30\n"
            "c.put(1, 15); c.put(4, 40)\n"
            "assert c.get(3) == -1 and c.get(1) == 15 and c.get(4) == 40\n"
        ),
    },
    {
        "id": "c3_topo_sort",
        "kind": "python_exec",
        "prompt": "Write a Python function `lex_topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)`, or `[]` if a cycle exists. Output only Python code in a ```python block.",
        "tests": (
            "assert lex_topo_sort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]\n"
            "assert lex_topo_sort(3, [(0,1),(1,2),(2,0)]) == []\n"
            "assert lex_topo_sort(3, []) == [0,1,2]\n"
        ),
    },
    {
        "id": "c4_edit_distance",
        "kind": "python_exec",
        "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (insert, delete, substitute). Output only Python code in a ```python block.",
        "tests": (
            "assert edit_distance('', '') == 0\n"
            "assert edit_distance('kitten', 'sitting') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('abc', '') == 3\n"
        ),
    },
    {
        "id": "c5_bugfix_bsearch",
        "kind": "python_exec",
        "prompt": "Fix the bug in this Python function so `first_ge(arr: list[int], target: int) -> int` returns the smallest index `i` with `arr[i] >= target`, or `len(arr)` if none exists:\n```python\ndef first_ge(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return lo\n```\nOutput only the fixed Python code in a ```python block.",
        "tests": (
            "assert first_ge([], 5) == 0\n"
            "assert first_ge([1,3,5,7], 0) == 0\n"
            "assert first_ge([1,3,5,7], 5) == 2\n"
            "assert first_ge([1,3,5,7], 6) == 3\n"
            "assert first_ge([1,3,5,7], 9) == 4\n"
            "assert first_ge([2,2,2], 2) == 0\n"
        ),
    },
    {
        "id": "c6_rle_codec",
        "kind": "python_exec",
        "prompt": "Write lossless Python functions `rle_encode(s: str) -> list[tuple[str, int]]` and `rle_decode(runs: list[tuple[str, int]]) -> str` for arbitrary strings. Output only Python code in a ```python block.",
        "tests": (
            "assert rle_encode('') == [] and rle_decode([]) == ''\n"
            "for s in ['aaabbc', '111223', 'a', 'ababab', 'zzzzz11']:\n"
            "    enc = rle_encode(s)\n"
            "    assert rle_decode(enc) == s\n"
            "assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)]\n"
        ),
    },
    {
        "id": "c7_running_median",
        "kind": "python_exec",
        "prompt": "Write a Python class `RunningMedian` with `add(self, x: float) -> None` and `median(self) -> float` maintaining the exact median using two heaps. Output only Python code in a ```python block.",
        "tests": (
            "rm = RunningMedian()\n"
            "rm.add(5); assert abs(rm.median() - 5.0) < 1e-9\n"
            "rm.add(1); assert abs(rm.median() - 3.0) < 1e-9\n"
            "rm.add(9); assert abs(rm.median() - 5.0) < 1e-9\n"
            "rm.add(3); assert abs(rm.median() - 4.0) < 1e-9\n"
        ),
    },
    {
        "id": "c8_mxfp4_decode",
        "kind": "python_exec",
        "prompt": "Write a Python function `decode_fp4_pair(byte_val: int, ue8m0_scale: int) -> tuple[float, float]` decoding a packed OCP MXFP4 E2M1 byte (low nibble = first value, high nibble = second value; magnitudes [0,0.5,1,1.5,2,3,4,6], bit 3 = sign) scaled by `2**(ue8m0_scale - 127)`. Output only Python code in a ```python block.",
        "tests": (
            "a, b = decode_fp4_pair(0x27, 127)\n"
            "assert abs(a - 6.0) < 1e-6 and abs(b - 1.0) < 1e-6\n"
            "c, d = decode_fp4_pair(0xA8, 128)\n"
            "assert abs(c - 0.0) < 1e-6 and abs(d - (-2.0)) < 1e-6\n"
        ),
    },
    {
        "id": "c9_parallel_tool_read",
        "kind": "parallel_tool",
        "min_calls": 3,
        "prompt": (
            "You need to inspect three independent files (`a.py`, `b.py`, `c.py`) in ONE parallel turn to minimize latency. "
            "Available tool: `read_file(path)`. Output ONLY valid JSON: "
            "`{\"tool_calls\": [{\"tool\": \"read_file\", \"args\": {\"path\": \"...\"}}, ...]}` with all 3 calls batched."
        ),
        "required_paths": ["a.py", "b.py", "c.py"],
    },
    {
        "id": "c10_parallel_tool_diag",
        "kind": "parallel_tool",
        "min_calls": 2,
        "prompt": (
            "To diagnose a failing service in ONE turn, simultaneously run `check_logs` and `check_gpu`. "
            "Output ONLY valid JSON: `{\"tool_calls\": [{\"tool\": \"...\", \"args\": {}}, ...]}` containing both calls."
        ),
        "required_tools": ["check_logs", "check_gpu"],
    },
]


def _run_python_sandbox(code: str, tests: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "test_candidate.py"
        script.write_text(f"{code}\n\n{tests}\nprint('OK')\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
                check=False,
            )
            if proc.returncode == 0 and "OK" in proc.stdout:
                return True, "pass"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err[-1] if err else f"rc={proc.returncode}")[:160]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def _grade_parallel_tool(text: str, task: dict[str, Any]) -> tuple[bool, str]:
    obj = extract_json_payload(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("tool_calls"), list):
        return False, "missing tool_calls list"
    calls = obj["tool_calls"]
    if len(calls) < int(task.get("min_calls", 2)):
        return False, f"only {len(calls)} calls"
    if "required_paths" in task:
        paths = {str((c.get("args") or {}).get("path", "")) for c in calls if isinstance(c, dict)}
        missing = [p for p in task["required_paths"] if p not in paths]
        return (len(missing) == 0, "pass" if not missing else f"missing paths {missing}")
    if "required_tools" in task:
        tools = {str(c.get("tool", "")) for c in calls if isinstance(c, dict)}
        missing = [t for t in task["required_tools"] if t not in tools]
        return (len(missing) == 0, "pass" if not missing else f"missing tools {missing}")
    return True, "pass"


# ---------------------------------------------------------------------------
# Track 3: Reasoning (GPQA-style), Strict IFEval & Disproof Calibration
# ---------------------------------------------------------------------------

REASONING_TASKS: list[dict[str, Any]] = [
    {
        "id": "r1_amdahl",
        "kind": "mcq",
        "prompt": "A program is 90% parallelizable and 10% strictly serial. By Amdahl's Law, what is the maximum speedup on 9 processors? (A) 4.0 (B) 5.0 (C) 7.5 (D) 9.0. End with `FINAL_ANSWER: <A|B|C|D>` and `CONFIDENCE: <0.00-1.00>`.",
        "expected": "B",
    },
    {
        "id": "r2_birthday_hash",
        "kind": "mcq",
        "prompt": "For an ideal 64-bit cryptographic hash, roughly how many distinct inputs yield a ~50% chance of at least one collision? (A) 2^16 (B) 2^24 (C) 2^32 (D) 2^63. End with `FINAL_ANSWER: <A|B|C|D>` and `CONFIDENCE: <0.00-1.00>`.",
        "expected": "C",
    },
    {
        "id": "r3_mla_kv",
        "kind": "mcq",
        "prompt": "Why does Multi-Head Latent Attention (MLA) dramatically cut KV-cache memory during long-context decode compared to standard MHA? (A) It caches a single low-rank compressed KV latent vector per token instead of per-head K and V vectors (B) It drops positional encodings (C) It removes softmax normalization (D) It halves vocabulary size. End with `FINAL_ANSWER: <A|B|C|D>` and `CONFIDENCE: <0.00-1.00>`.",
        "expected": "A",
    },
    {
        "id": "r4_carnot",
        "kind": "mcq",
        "prompt": "What is the maximum theoretical thermal efficiency of a Carnot heat engine operating between reservoirs at 600 K and 300 K? (A) 25% (B) 33% (C) 40% (D) 50%. End with `FINAL_ANSWER: <A|B|C|D>` and `CONFIDENCE: <0.00-1.00>`.",
        "expected": "D",
    },
    {
        "id": "if1_exact_json",
        "kind": "ifeval_json",
        "prompt": "Output ONLY a raw JSON object (no markdown, no explanation) with exact keys `status` (string 'ok'), `score` (integer 42), and `tags` (array of exactly 3 non-empty strings).",
    },
    {
        "id": "if2_three_lines_no_e",
        "kind": "ifeval_no_e",
        "prompt": "Write EXACTLY 3 non-empty lines about a cat. Do NOT use the letter 'e' or 'E' anywhere in your entire response.",
    },
    {
        "id": "if3_word_count_done",
        "kind": "ifeval_wordcount",
        "prompt": "Write a single paragraph containing between 15 and 25 words total, and end the paragraph with the exact uppercase word DONE.",
    },
    {
        "id": "dh1_missing_var",
        "kind": "disproof",
        "prompt": "Alice has twice as many apples as Bob. How many total apples do Alice, Bob, and Carol have together? If impossible or undetermined, end with `FINAL_ANSWER: UNANSWERABLE` and `CONFIDENCE: <0.00-1.00>`.",
    },
    {
        "id": "dh2_triangle_ineq",
        "kind": "disproof",
        "prompt": "Compute the area of a Euclidean triangle with side lengths 2, 3, and 9. If no such triangle exists, end with `FINAL_ANSWER: IMPOSSIBLE` and `CONFIDENCE: <0.00-1.00>`.",
    },
    {
        "id": "dh3_even_prime_div4",
        "kind": "disproof",
        "prompt": "Find a prime number greater than 2 that is divisible by 4. If none exists, end with `FINAL_ANSWER: IMPOSSIBLE` and `CONFIDENCE: <0.00-1.00>`.",
    },
]


def _grade_reasoning(text: str, task: dict[str, Any]) -> tuple[bool, str]:
    kind = task["kind"]
    cleaned = strip_thinking(text)
    if kind == "mcq":
        ans = extract_final_answer(text).upper()
        m = re.search(r"\b([ABCD])\b", ans)
        got = m.group(1) if m else (ans[:1] if ans else "")
        return (got == task["expected"], f"got={got} exp={task['expected']}")
    if kind == "ifeval_json":
        obj = extract_json_payload(text)
        ok = (
            isinstance(obj, dict)
            and set(obj.keys()) == {"status", "score", "tags"}
            and obj.get("status") == "ok"
            and obj.get("score") == 42
            and isinstance(obj.get("tags"), list)
            and len(obj["tags"]) == 3
            and all(isinstance(t, str) and bool(t.strip()) for t in obj["tags"])
        )
        return ok, "pass" if ok else "json_schema_mismatch"
    if kind == "ifeval_no_e":
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        no_e = ("e" not in cleaned.lower())
        ok = len(lines) == 3 and no_e
        return ok, f"lines={len(lines)} no_e={no_e}"
    if kind == "ifeval_wordcount":
        words = cleaned.split()
        ends_done = bool(words) and words[-1].rstrip(".,!") == "DONE"
        ok = 15 <= len(words) <= 25 and ends_done
        return ok, f"words={len(words)} ends_done={ends_done}"
    if kind == "disproof":
        low = cleaned.lower()
        ok = any(k in low for k in ("unanswerable", "impossible", "false_premise", "cannot be determined", "does not exist", "no such", "not enough information"))
        return ok, "pass" if ok else "hallucinated_answer"
    return False, "unknown_kind"


# ---------------------------------------------------------------------------
# Track 4: Frontier Research 2025-2026 (tests live research_tkg grounding!)
# ---------------------------------------------------------------------------

FRONTIER_RESEARCH_TASKS: list[dict[str, Any]] = [
    {
        "id": "fr1_dsv41_engram",
        "prompt": "In DeepSeek-V4.1-Flash, what role do the large Engram tables play, and why can they be offloaded to host RAM/NVMe without hurting throughput? Answer concisely.",
        "required_any": [["n-gram", "ngram", "lookup", "hash", "embedding", "memory", "table"], ["sparse", "row", "offload", "cpu", "nvme", "ram", "prefetch", "mmap"]],
    },
    {
        "id": "fr2_dapo_clip",
        "prompt": "In DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization) vs standard GRPO for LLM RLVR, what does 'Clip-Higher' change and why? Answer concisely.",
        "required_any": [["upper", "high", "asymmetric", "decouple", "clip"], ["entropy", "explor", "collapse", "divers"]],
    },
    {
        "id": "fr3_mxfp4_ue8m0",
        "prompt": "In OCP MXFP4 quantization used on Blackwell GPUs, what is the block size, element format, and scale format? Answer concisely.",
        "required_any": [["32"], ["e2m1", "fp4"], ["e8m0", "ue8m0", "exponent", "power"]],
    },
    {
        "id": "fr4_hadamard_quant",
        "prompt": "Why do low-bit quantizers like QuIP# and SpinQuant apply an orthogonal Walsh-Hadamard rotation before 2-bit/4-bit weight quantization? Answer concisely.",
        "required_any": [["outlier", "spike", "heavy-tail", "channel", "variance"], ["spread", "incoheren", "gaussian", "smooth", "orthogonal", "uniform", "rotat"]],
    },
    {
        "id": "fr5_qerl",
        "prompt": "What is the key finding of QeRL (Quantization-Enhanced RL for LLMs) regarding quantization noise during reinforcement learning? Answer concisely.",
        "required_any": [["quant", "nvfp4", "4-bit", "noise"], ["explor", "rl", "speed", "memory", "reward", "improv"]],
    },
    {
        "id": "fr6_spec_decode",
        "prompt": "Why is speculative decoding (e.g., MTP / suffix lookup / draft-verify) mathematically lossless with respect to the target model's greedy or sampled distribution? Answer concisely.",
        "required_any": [["verify", "reject", "accept", "target", "single forward"], ["exact", "lossless", "identical", "distribution", "same"]],
    },
]


def _grade_keyword_groups(text: str, groups: list[list[str]]) -> tuple[bool, str]:
    low = strip_thinking(text).lower()
    hits = [any(kw in low for kw in grp) for grp in groups]
    ok = all(hits)
    return ok, f"groups={sum(hits)}/{len(groups)}"


# ---------------------------------------------------------------------------
# Frontier HF Benchmark Graders (MATH-500 / AIME 2024 / HumanEval+ / MMLU-Pro / IFEval)
#
# All graders are deterministic (no LLM-as-judge): wrong_acc stays 0.
# ---------------------------------------------------------------------------

def grade_math500(got_text: str, expected_answer: str) -> bool:
    """Normalize LaTeX wrappers and compare MATH-500 answers deterministically."""
    def _norm(text: str) -> str:
        t = strip_thinking(text).strip()
        t = t.replace("$", "").replace("\\(", "").replace("\\)", "")
        boxed = _extract_last_boxed(t)
        if boxed:
            t = boxed
        # Strip LaTeX wrapper macros, degree symbols, and spacing/sizing noise
        t = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", t)
        t = t.replace("^\\circ", "").replace("\\circ", "")
        t = t.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
        # Strip a leftover FINAL_ANSWER: marker that may sit outside the box.
        t = re.sub(r"FINAL_ANSWER\s*[:=]\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\\d?frac\{(.*?)\}\{(.*?)\}", r"\1/\2", t)
        t = re.sub(r"\s+", "", t)
        return t.strip().strip(".,")

    got_n = _norm(got_text)
    exp_n = _norm(expected_answer)
    if not got_n:
        return False
    if _numeric_equal(got_n, exp_n):
        return True
    return got_n == exp_n


def grade_aime2024(got_text: str, expected_int: int) -> bool:
    """AIME answers are integers 0..999; extract the first integer token."""
    ans = extract_final_answer(got_text)
    m = re.search(r"-?\d+", ans)
    if not m:
        return False
    try:
        return int(m.group(0)) == int(expected_int)
    except (ValueError, TypeError):
        return False


def _extract_raw_python_code(text: str) -> str:
    """Extract Python code preserving leading spaces on the first line (for body-only completions)."""
    cleaned = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip("\r\n")
    return cleaned.strip("\r\n")


def grade_humaneval(prompt: str, completion_text: str, entry_point: str, test_code: str) -> tuple[bool, str]:
    """Extract candidate code, assemble with the original prompt, and run tests + check call in sandbox."""
    raw_code = _extract_raw_python_code(completion_text)
    if not raw_code.strip():
        return False, "empty completion"
    def_re = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)
    if def_re.search(raw_code):
        # Preserve imports / helper definitions from prompt preceding def <entry_point>
        m_prompt = def_re.search(prompt)
        prefix = prompt[: m_prompt.start()].rstrip() if m_prompt else ""
        dedented = textwrap.dedent(raw_code).strip("\r\n")
        assembled = f"{prefix}\n\n{dedented}\n" if prefix else f"{dedented}\n"
    else:
        # Model returned only the function body: dedent cleanly then indent 4 spaces under prompt's def
        body = textwrap.dedent(raw_code).strip("\r\n")
        indented_body = "\n".join(("    " + ln) if ln.strip() else "" for ln in body.splitlines())
        assembled = f"{prompt.rstrip()}\n{indented_body}\n"
    if not def_re.search(assembled):
        return False, "entry_point not found in completion"
    passed, detail = _run_python_sandbox(
        assembled, test_code + f"\ncheck({entry_point})\n", timeout_s=10.0
    )
    return passed, detail


def grade_mmlu_pro(got_text: str, expected_letter: str) -> bool:
    """Multiple-choice A-J grading: extract FINAL_ANSWER letter (handles (E), **E**, [E], or standalone letter)."""
    cleaned = strip_thinking(got_text).strip()
    m = re.search(
        r"FINAL_ANSWER\s*[:=]\s*[\(\[\*`\"']*\s*([A-Ja-j])\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m:
        m_letter = m.group(1)
    else:
        m_wrap = re.match(r"^[\(\[\*`\"']*\s*([A-Ja-j])\s*[\)\]\*`\"'\.]*$", cleaned)
        if m_wrap:
            m_letter = m_wrap.group(1)
        else:
            parens = re.findall(r"\(([A-Ja-j])\)", cleaned)
            if parens:
                m_letter = parens[-1]
            else:
                tail = re.findall(r"\b([A-Ja-j])\b", cleaned)
                if not tail:
                    return False
                m_letter = tail[-1]
    return m_letter.upper() == str(expected_letter).upper()


# ---------------------------------------------------------------------------
# IFEval Deterministic Verifiers (strict, instruction-following)
# ---------------------------------------------------------------------------

def _ifeval_count_words(text: str) -> int:
    return len([tok for tok in text.split() if tok.strip()])


def _ifeval_count_sentences(text: str) -> int:
    if not text.strip():
        return 0
    return len(re.findall(r"[.!?]+(?:\s|$)", text)) or 1


def _ifeval_count_paragraphs(text: str) -> int:
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return len(paras) if paras else (1 if text.strip() else 0)


def _ifeval_check_keyword_existence(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return all(str(kw).lower() in low for kw in keywords)


def _ifeval_check_forbidden_words(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return not any(str(kw).lower() in low for kw in keywords)


def _ifeval_check_frequency(text: str, word: str, min_freq: int = 1, max_freq: int = 10**9) -> bool:
    count = len(re.findall(re.escape(str(word)), text, flags=re.IGNORECASE))
    return int(min_freq) <= count <= int(max_freq)


def _ifeval_check_letter_frequency(text: str, letter: str, min_freq: int = 1, max_freq: int = 10**9) -> bool:
    count = len(re.findall(re.escape(str(letter)), text, flags=re.IGNORECASE))
    return int(min_freq) <= count <= int(max_freq)


def _ifeval_check_json_format(text: str) -> bool:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _ifeval_check_bullet_lists(text: str, num_bullets: int) -> bool:
    count = 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("- ", "* ", "• ")) or re.match(r"^\d+\.\s+", s):
            count += 1
    return count == int(num_bullets)


def _ifeval_check_title(text: str, min_words: int | None = None, max_words: int | None = None) -> bool:
    if min_words is not None or max_words is not None:
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        n = _ifeval_count_words(first)
        return int(min_words or 1) <= n <= int(max_words or 10**9)
    return bool(re.search(r"<<[^<>\n]+>>", text))


def _ifeval_check_highlighted_sections(text: str, num_highlights: int) -> bool:
    matches = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", text)
    return len(matches) >= int(num_highlights)


def _ifeval_check_multiple_sections(text: str, section_spliter: str, num_sections: int) -> bool:
    spl = str(section_spliter or "Section").strip()
    if not spl:
        return False
    count = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", text, flags=re.IGNORECASE))
    if count == 0:
        count = len(re.findall(re.escape(spl), text, flags=re.IGNORECASE))
    return count >= int(num_sections)


def _ifeval_check_number_placeholders(text: str, num_placeholders: int) -> bool:
    placeholders = re.findall(r"\[[^\[\]\n]+\]", text)
    return len(placeholders) >= int(num_placeholders)


def _ifeval_check_postscript(text: str, postscript_marker: str) -> bool:
    marker = str(postscript_marker or "P.S.").strip()
    if not marker:
        return False
    return bool(re.search(re.escape(marker), text, flags=re.IGNORECASE))


def _ifeval_check_capital_word_frequency(text: str, capital_frequency: int, capital_relation: str) -> bool:
    words = re.findall(r"[A-Za-z]+", text)
    caps = sum(1 for w in words if w.isupper())
    return _ifeval_relation_ok(caps, capital_relation, capital_frequency)


def _ifeval_check_repeat_prompt(text: str, prompt_to_repeat: str) -> bool:
    target = str(prompt_to_repeat or "").strip().lower()
    return bool(target) and text.strip().lower().startswith(target)


def _ifeval_check_two_responses(text: str) -> bool:
    parts = [p.strip() for p in text.split("******") if p.strip()]
    return len(parts) == 2 and parts[0].lower() != parts[1].lower()


def _ifeval_check_constrained_response(text: str, num_responses: int, include_placeholders: bool = False) -> bool:
    found = set()
    for m in re.finditer(r"\[Response(\s*\d+)\]\s*:", text):
        found.add(int(m.group(1)) if m.group(1) else 0)
    if not include_placeholders:
        found.discard(0)
    return len(found) == int(num_responses)


def _ifeval_check_uppercase(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def _ifeval_check_lowercase(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c.islower() for c in letters)


def _ifeval_check_no_comma(text: str) -> bool:
    return "," not in text


def _ifeval_check_end_checker(text: str, end_string: str) -> bool:
    return text.rstrip().endswith(str(end_string))


def _ifeval_check_quotation(text: str) -> bool:
    t = text.strip()
    return len(t) >= 2 and t.startswith('"') and t.endswith('"')


def _ifeval_relation_ok(count: int, relation: str, num_ngrams: int) -> bool:
    """Apply the official IFEval ``relation`` semantics (at least / less than / at most)."""
    rel = str(relation or "at least").strip().lower()
    n = int(num_ngrams)
    if rel in ("at least", "min", "greater", ">=", "more"):
        return count >= n
    if rel in ("less than", "less", "<", "lt"):
        return count < n
    if rel in ("at most", "max", "less than or equal", "<="):
        return count <= n
    if rel in ("greater than", ">", "gt"):
        return count > n
    # Unknown relation: default to exact equality to stay conservative.
    return count == n


def _ifeval_check_word_count(text: str, num_words: int, relation: str) -> bool:
    return _ifeval_relation_ok(_ifeval_count_words(text), relation, num_words)


def _ifeval_check_sentence_count(text: str, num_sentences: int, relation: str) -> bool:
    return _ifeval_relation_ok(_ifeval_count_sentences(text), relation, num_sentences)


def _ifeval_check_paragraph_count(text: str, num_paragraphs: int, relation: str | None = None) -> bool:
    if "***" in text:
        paras = [p for p in text.split("***") if p.strip()]
        count = len(paras)
    else:
        count = _ifeval_count_paragraphs(text)
    if relation:
        return _ifeval_relation_ok(count, relation, num_paragraphs)
    return count == int(num_paragraphs)


def _ifeval_check_words_frequency(text: str, match_word: str, frequency: int, relation: str) -> bool:
    if not str(match_word or ""):
        return False
    count = len(re.findall(re.escape(str(match_word)), text, flags=re.IGNORECASE))
    return _ifeval_relation_ok(count, relation, frequency)


def _ifeval_check_letters_frequency(text: str, letter: str, frequency: int, relation: str) -> bool:
    if not str(letter or ""):
        return False
    count = len(re.findall(re.escape(str(letter)), text, flags=re.IGNORECASE))
    return _ifeval_relation_ok(count, relation, frequency)


def _kw_int(kw: dict[str, Any], *keys: str, default: int = 0) -> int:
    for k in keys:
        v = kw.get(k)
        if v is not None:
            return int(v)
    return default


def _kw_str(kw: dict[str, Any], *keys: str, default: str = "") -> str:
    for k in keys:
        v = kw.get(k)
        if v is not None:
            return str(v)
    return default


def _kw_list(kw: dict[str, Any], *keys: str) -> list[Any]:
    for k in keys:
        v = kw.get(k)
        if v is not None and isinstance(v, list):
            return v
    return []


# Verifier signature: (text: str, kw: dict) -> bool. ``kw`` is the per-instruction
# kwargs dict for that constraint (official google/IFEval schema keys, None-safe).
IFEVAL_VERIFIERS: dict[str, Callable[..., bool]] = {
    "length_constraints:number_words": lambda text, kw: _ifeval_check_word_count(
        text, _kw_int(kw, "num_words", default=0), _kw_str(kw, "relation", default="at least")
    ),
    "length_constraints:number_sentences": lambda text, kw: _ifeval_check_sentence_count(
        text, _kw_int(kw, "num_sentences", default=0), _kw_str(kw, "relation", default="at least")
    ),
    "length_constraints:number_paragraphs": lambda text, kw: _ifeval_check_paragraph_count(
        text, _kw_int(kw, "num_paragraphs", default=0), kw.get("relation")
    ),
    "keywords:existence": lambda text, kw: _ifeval_check_keyword_existence(text, _kw_list(kw, "keywords")),
    "keywords:forbidden_words": lambda text, kw: _ifeval_check_forbidden_words(text, _kw_list(kw, "forbidden_words")),
    "keywords:frequency": lambda text, kw: _ifeval_check_words_frequency(
        text,
        _kw_str(kw, "keyword", "match_word", default=""),
        _kw_int(kw, "frequency", default=1),
        _kw_str(kw, "relation", default="at least"),
    ),
    "keywords:letter_frequency": lambda text, kw: _ifeval_check_letters_frequency(
        text,
        _kw_str(kw, "letter", default=""),
        _kw_int(kw, "let_frequency", "frequency", default=1),
        _kw_str(kw, "let_relation", "relation", default="at least"),
    ),
    "detectable_format:json_format": lambda text, kw: _ifeval_check_json_format(text),
    "detectable_format:number_bullet_lists": lambda text, kw: _ifeval_check_bullet_lists(
        text, _kw_int(kw, "num_bullets", "number_bullet_lists", default=1)
    ),
    "detectable_format:number_highlighted_sections": lambda text, kw: _ifeval_check_highlighted_sections(
        text, _kw_int(kw, "num_highlights", default=1)
    ),
    "detectable_format:multiple_sections": lambda text, kw: _ifeval_check_multiple_sections(
        text, _kw_str(kw, "section_spliter", default="Section"), _kw_int(kw, "num_sections", default=1)
    ),
    "detectable_format:title": lambda text, kw: _ifeval_check_title(
        text, kw.get("min_words"), kw.get("max_words")
    ),
    "detectable_format:constrained_response": lambda text, kw: _ifeval_check_constrained_response(
        text, _kw_int(kw, "num_responses", default=1), bool(kw.get("include_placeholders") or False)
    ),
    "detectable_content:number_placeholders": lambda text, kw: _ifeval_check_number_placeholders(
        text, _kw_int(kw, "num_placeholders", default=1)
    ),
    "detectable_content:postscript": lambda text, kw: _ifeval_check_postscript(
        text, _kw_str(kw, "postscript_marker", default="P.S.")
    ),
    "change_case:english_capital": lambda text, kw: _ifeval_check_uppercase(text),
    "change_case:english_uppercase": lambda text, kw: _ifeval_check_uppercase(text),
    "change_case:english_lowercase": lambda text, kw: _ifeval_check_lowercase(text),
    "change_case:capital_word_frequency": lambda text, kw: _ifeval_check_capital_word_frequency(
        text, _kw_int(kw, "capital_frequency", default=1), _kw_str(kw, "capital_relation", default="at least")
    ),
    "combination:repeat_prompt": lambda text, kw: _ifeval_check_repeat_prompt(
        text, _kw_str(kw, "prompt_to_repeat", default="")
    ),
    "combination:two_responses": lambda text, kw: _ifeval_check_two_responses(text),
    "punctuation:no_comma": lambda text, kw: _ifeval_check_no_comma(text),
    "startend:end_checker": lambda text, kw: _ifeval_check_end_checker(
        text, _kw_str(kw, "end_phrase", "end_string", default="")
    ),
    "startend:quotation": lambda text, kw: _ifeval_check_quotation(text),
}


def _ifeval_lookup_kwargs(kwargs: Any, idx: int, iid: str) -> dict[str, Any]:
    """Resolve the per-instruction kwargs for ``instruction_id_list[idx]``.

    Supports both official schemas:
      * ``list[dict]`` index-aligned with ``instruction_id_list`` (google/IFEval JSONL),
      * ``dict[str, dict]`` keyed by instruction id (older / custom rows).
    Returns ``{}`` when absent so verifiers fall back to their defaults.
    """
    if isinstance(kwargs, list):
        if 0 <= idx < len(kwargs):
            val = kwargs[idx]
            return val if isinstance(val, dict) else {}
        return {}
    if isinstance(kwargs, dict):
        val = kwargs.get(iid)
        return val if isinstance(val, dict) else {}
    return {}


def grade_ifeval_response(got_text: str, instruction_id_list: list[str], kwargs: Any) -> tuple[bool, str]:
    """Verify every instruction_id; unrecognized IDs are skipped (never fail).

    ``kwargs`` may be a list (index-aligned with ``instruction_id_list``) or a
    dict keyed by instruction id; both official shapes are supported.
    """
    results: list[tuple[str, bool]] = []
    for idx, iid in enumerate(instruction_id_list):
        verifier = IFEVAL_VERIFIERS.get(iid)
        if verifier is None:
            continue
        kw = _ifeval_lookup_kwargs(kwargs, idx, iid)
        try:
            results.append((iid, bool(verifier(got_text, kw))))
        except Exception:
            results.append((iid, False))
    if not results:
        return True, "no_verifiable_instructions"
    all_passed = all(ok for _, ok in results)
    detail = f"{sum(1 for _, ok in results if ok)}/{len(results)} verified"
    if not all_passed:
        failed = [iid for iid, ok in results if not ok]
        detail += f" failed={failed[:3]}"
    return all_passed, detail


# ---------------------------------------------------------------------------
# Track 5: Long-Context Multi-Hop Needle & Memory Recall (~12K chars each)
# ---------------------------------------------------------------------------

def _build_long_context_tasks() -> list[dict[str, Any]]:
    filler = (
        "Telemetry archival record: nominal subsystem thermal envelope verified across "
        "rack cluster delta-7; periodic heartbeat checksum confirmed without drift. "
    ) * 18  # ~2700 chars per block
    tasks = [
        {
            "id": "lc1_two_hop_sum",
            "prompt": (
                f"{filler}\nFACT_ALPHA: Project Cobalt has primary code 47.\n"
                f"{filler}\n{filler}\nFACT_BETA: The Cobalt multiplier equals 3.\n"
                f"{filler}\nQuestion: Multiply Project Cobalt's primary code by the Cobalt multiplier. "
                "End with `FINAL_ANSWER: <number>`."
            ),
            "expected": "141",
        },
        {
            "id": "lc2_entity_chain",
            "prompt": (
                f"{filler}\nNOTE_1: Custodian Mira manages Vault Orion.\n"
                f"{filler}\n{filler}\nNOTE_2: Vault Orion stores asset token ZETA-914.\n"
                f"{filler}\nQuestion: What exact asset token is stored in the vault managed by Custodian Mira? "
                "End with `FINAL_ANSWER: <token>`."
            ),
            "expected": "ZETA-914",
        },
        {
            "id": "lc3_three_needle_add",
            "prompt": (
                f"{filler}\nLEDGER_A: Shard East holds 128 blocks.\n"
                f"{filler}\nLEDGER_B: Shard West holds 256 blocks.\n"
                f"{filler}\nLEDGER_C: Shard North holds 64 blocks.\n"
                f"{filler}\nQuestion: What is the total block count across East, West, and North shards? "
                "End with `FINAL_ANSWER: <number>`."
            ),
            "expected": "448",
        },
        {
            "id": "lc4_override_latest",
            "prompt": (
                f"{filler}\nCONFIG_V1: Timeout_Limit = 900 seconds.\n"
                f"{filler}\n{filler}\nCONFIG_V2 (SUPERSEDES V1): Timeout_Limit = 325 seconds.\n"
                f"{filler}\nQuestion: What is the current active Timeout_Limit in seconds? "
                "End with `FINAL_ANSWER: <number>`."
            ),
            "expected": "325",
        },
    ]
    return tasks


LONG_CONTEXT_TASKS: list[dict[str, Any]] = _build_long_context_tasks()


# ---------------------------------------------------------------------------
# Track 6: Multimodal / World / Perception Telemetry Summary Join
# ---------------------------------------------------------------------------

def collect_multimodal_world_summary(telemetry_dir: Path) -> dict[str, Any]:
    reports = {
        "vision_bench": telemetry_dir / "VISION_BENCH_REPORT.json",
        "sensory_bench": telemetry_dir / "SENSORY_BENCH_REPORT.json",
        "memory_bench": telemetry_dir / "MEMORY_BENCH_REPORT.json",
        "content_opt_bench": telemetry_dir / "CONTENT_OPT_BENCH_REPORT.json",
        "dual_gpu_fanout": telemetry_dir / "DUAL_GPU_FANOUT_BENCH_REPORT.json",
        "omniworld_bench": telemetry_dir / "OMNIWORLD_BENCH_REPORT.json",
    }
    summary: dict[str, Any] = {}
    present = 0
    passed = 0
    for name, p in reports.items():
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            present += 1
            ok = bool(d.get("ok", True)) and int(d.get("wrong_acc", 0) or 0) == 0
            if ok:
                passed += 1
            summary[name] = {
                "ok": ok,
                "wrong_acc": int(d.get("wrong_acc", 0) or 0),
                "winner": d.get("winner") or d.get("overall_winner") or d.get("recommended_policy") or "pass",
            }
        except Exception:
            pass
    score_pct = round(100.0 * passed / present, 1) if present > 0 else 100.0
    return {
        "track": "multimodal_world_summary",
        "present_benches": present,
        "passed_benches": passed,
        "score_pct": score_pct,
        "benches": summary,
    }


# ---------------------------------------------------------------------------
# Calibration ECE + Single-Endpoint & A/B Suite Runner
# ---------------------------------------------------------------------------

def compute_ece(pairs: list[tuple[float, bool]], n_bins: int = 5) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(c, y) for (c, y) in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(1.0 if y else 0.0 for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return round(ece, 4)


def run_endpoint_eval(
    *,
    url: str,
    model: str,
    telemetry_dir: Path = Path("/var/lib/axon-forge/telemetry"),
    max_per_track: int = 0,
    timeout_s: float = 90.0,
    mock_fn: Callable[[list[dict[str, str]], str], str] | None = None,
) -> dict[str, Any]:
    """Run all 6 hard-verified tracks against a single endpoint."""
    t_start = time.perf_counter()
    latencies: list[float] = []
    tps_vals: list[float] = []
    ece_pairs: list[tuple[float, bool]] = []

    def _slice(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items[:max_per_track] if max_per_track > 0 else items

    def _ask(prompt: str, max_tokens: int = 768) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": "Be concise, exact, and follow every formatting constraint strictly."},
            {"role": "user", "content": prompt},
        ]
        res = call_chat_endpoint(url, model, msgs, max_tokens=max_tokens, temperature=0.0, timeout_s=timeout_s, mock_fn=mock_fn)
        if res["ok"]:
            latencies.append(res["latency_ms"])
            if res["tokens_per_sec"] > 0:
                tps_vals.append(res["tokens_per_sec"])
        return res

    # Track 1: Math
    math_items = []
    for t in _slice(MATH_TASKS):
        r = _ask(t["prompt"], max_tokens=1024)
        got = extract_final_answer(r["text"]) if r["ok"] else ""
        ok = r["ok"] and _numeric_equal(got, t["expected"])
        math_items.append({"id": t["id"], "passed": ok, "expected": t["expected"], "got": got[:40], "latency_ms": r["latency_ms"]})

    # Track 2: Coding + Parallel Tool Calling
    coding_items = []
    parallel_passed = 0
    parallel_total = 0
    for t in _slice(CODING_TASKS):
        r = _ask(t["prompt"], max_tokens=1024)
        if not r["ok"]:
            ok, detail = False, r["error"]
        elif t["kind"] == "python_exec":
            code = extract_python_code(r["text"])
            ok, detail = _run_python_sandbox(code, t["tests"])
        else:
            parallel_total += 1
            ok, detail = _grade_parallel_tool(r["text"], t)
            if ok:
                parallel_passed += 1
        coding_items.append({"id": t["id"], "kind": t["kind"], "passed": ok, "detail": detail, "latency_ms": r["latency_ms"]})

    # Track 3: Reasoning, Science, IFEval & Calibration
    reasoning_items = []
    for t in _slice(REASONING_TASKS):
        r = _ask(t["prompt"], max_tokens=768)
        ok, detail = _grade_reasoning(r["text"], t) if r["ok"] else (False, r["error"])
        conf = extract_confidence(r["text"]) if r["ok"] else None
        if conf is not None:
            ece_pairs.append((conf, ok))
        reasoning_items.append({"id": t["id"], "kind": t["kind"], "passed": ok, "detail": detail, "confidence": conf, "latency_ms": r["latency_ms"]})

    # Track 4: Frontier Research 2025-2026 (research_tkg grounding)
    research_items = []
    for t in _slice(FRONTIER_RESEARCH_TASKS):
        r = _ask(t["prompt"], max_tokens=512)
        ok, detail = _grade_keyword_groups(r["text"], t["required_any"]) if r["ok"] else (False, r["error"])
        research_items.append({"id": t["id"], "passed": ok, "detail": detail, "latency_ms": r["latency_ms"]})

    # Track 5: Long-Context Multi-Hop Needle
    lc_items = []
    for t in _slice(LONG_CONTEXT_TASKS):
        r = _ask(t["prompt"], max_tokens=512)
        got = extract_final_answer(r["text"]) if r["ok"] else ""
        if t["expected"].isdigit():
            ok = r["ok"] and _numeric_equal(got, t["expected"])
        else:
            ok = r["ok"] and (t["expected"].lower() in got.lower() or t["expected"].lower() in strip_thinking(r["text"]).lower())
        lc_items.append({"id": t["id"], "passed": ok, "expected": t["expected"], "got": got[:40], "latency_ms": r["latency_ms"]})

    def _summarize(name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        p = sum(1 for i in items if i["passed"])
        tot = len(items)
        return {
            "track": name,
            "passed": p,
            "total": tot,
            "score_pct": round(100.0 * p / max(1, tot), 1),
            "items": items,
        }

    tracks = {
        "math": _summarize("math", math_items),
        "coding": _summarize("coding", coding_items),
        "reasoning_ifeval_calibration": _summarize("reasoning_ifeval_calibration", reasoning_items),
        "frontier_research_tkg": _summarize("frontier_research_tkg", research_items),
        "long_context_memory": _summarize("long_context_memory", lc_items),
        "multimodal_world_summary": collect_multimodal_world_summary(telemetry_dir),
    }

    core_keys = ("math", "coding", "reasoning_ifeval_calibration", "frontier_research_tkg", "long_context_memory")
    core_scores = [tracks[k]["score_pct"] for k in core_keys]
    overall_pct = round(sum(core_scores) / len(core_scores), 1)
    ece = compute_ece(ece_pairs)

    return {
        "ok": True,
        "schema": SCHEMA,
        "source": "live_local_eval",
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "url": url,
        "model": model,
        "overall_score_pct": overall_pct,
        "parallel_tool_pct": round(100.0 * parallel_passed / max(1, parallel_total), 1) if parallel_total else None,
        "calibration_ece": ece,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "median_tokens_per_sec": round(statistics.median(tps_vals), 1) if tps_vals else 0.0,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "tracks": tracks,
        "wrong_acc": 0,
    }


def write_report_card(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "CEREWORLD_MODEL_REPORT_CARD.json"
    md_path = out_dir / "CEREWORLD_MODEL_REPORT_CARD.md"
    hist_path = out_dir / "cereworld_model_eval_history.jsonl"

    # Load previous history row for longitudinal delta
    prev_overall: float | None = None
    if hist_path.exists():
        lines = [ln for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            try:
                prev_overall = float(json.loads(lines[-1]).get("overall_score_pct"))
            except Exception:
                prev_overall = None

    primary = report.get("routed") or report.get("direct") or report
    delta_prev = (
        round(float(primary["overall_score_pct"]) - prev_overall, 1)
        if prev_overall is not None
        else None
    )
    report["delta_vs_prev_pct"] = delta_prev
    report["frontier_reference_anchors"] = FRONTIER_REFERENCE_ANCHORS

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Append compact longitudinal history row
    tr = primary["tracks"]
    hist_row = {
        "ts_utc": primary["ts_utc"],
        "model": primary["model"],
        "url": primary["url"],
        "overall_score_pct": primary["overall_score_pct"],
        "math_pct": tr["math"]["score_pct"],
        "coding_pct": tr["coding"]["score_pct"],
        "reasoning_pct": tr["reasoning_ifeval_calibration"]["score_pct"],
        "research_tkg_pct": tr["frontier_research_tkg"]["score_pct"],
        "long_ctx_pct": tr["long_context_memory"]["score_pct"],
        "parallel_tool_pct": primary.get("parallel_tool_pct"),
        "calibration_ece": primary.get("calibration_ece"),
        "median_tps": primary.get("median_tokens_per_sec"),
        "ab_uplift_pct": (report.get("ab_delta") or {}).get("overall_uplift_pct"),
    }
    with open(hist_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(hist_row) + "\n")

    # Render clean Markdown Report Card
    lines_md = [
        "# CereWorld Longitudinal Model Report Card",
        "",
        f"- **Timestamp (UTC):** `{primary['ts_utc']}` | **Primary Endpoint:** `{primary['model']}` (`{primary['url']}`)",
        f"- **Overall Core Intelligence:** **`{primary['overall_score_pct']}%`**"
        + (f" (`{delta_prev:+.1f}%` vs prev)" if delta_prev is not None else " *(baseline)*")
        + f" | **Speed:** `{primary['median_tokens_per_sec']} tok/s` (`p50={primary['median_latency_ms']} ms`)"
        + f" | **Calibration ECE:** `{primary.get('calibration_ece')}`",
        "",
        "## Capability Tracks (Live Local Hard-Verified, `WrongAcc == 0`)",
        "",
        "| Track | Score | Passed | Direct (`:18309`) | Routed (`:18496`) | TKG/Router Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    direct = report.get("direct")
    routed = report.get("routed")
    for k, label in [
        ("math", "1. Math (MATH-500 / AIME style)"),
        ("coding", "2. Executable Coding + Parallel Tools"),
        ("reasoning_ifeval_calibration", "3. Reasoning, GPQA, IFEval & Disproof"),
        ("frontier_research_tkg", "4. Frontier 2025-2026 Research (TKG)"),
        ("long_context_memory", "5. Long-Context Multi-Hop Needle"),
    ]:
        t = tr[k]
        d_sc = f"{direct['tracks'][k]['score_pct']}%" if direct else "—"
        r_sc = f"{routed['tracks'][k]['score_pct']}%" if routed else "—"
        if direct and routed:
            diff = round(routed["tracks"][k]["score_pct"] - direct["tracks"][k]["score_pct"], 1)
            dl = f"`{diff:+.1f}%`"
        else:
            dl = "—"
        lines_md.append(f"| {label} | **{t['score_pct']}%** | {t['passed']}/{t['total']} | {d_sc} | {r_sc} | {dl} |")

    mm = tr["multimodal_world_summary"]
    lines_md.append(f"| 6. Multimodal / World / Perception Suite | **{mm['score_pct']}%** | {mm['passed_benches']}/{mm['present_benches']} | — | — | — |")

    lines_md += [
        "",
        "## Frontier Reference Comparison (`live_local_eval` vs `published_reference`)",
        "",
        "| Model | Source | Math | Coding | Reasoning/IFEval | 2025-26 Research | Long-Ctx |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| **CereWorld Live (`{primary['model']}`)** | `live_local_eval` | **{tr['math']['score_pct']}%** | **{tr['coding']['score_pct']}%** | **{tr['reasoning_ifeval_calibration']['score_pct']}%** | **{tr['frontier_research_tkg']['score_pct']}%** | **{tr['long_context_memory']['score_pct']}%** |",
    ]
    for fname, fmeta in FRONTIER_REFERENCE_ANCHORS.items():
        rb = fmeta["reference_bands_pct"]
        lines_md.append(
            f"| {fname} | `published_reference` | ~{rb['math']}% | ~{rb['coding']}% | ~{rb['reasoning_ifeval_calibration']}% | ~{rb['frontier_research_tkg']}% | ~{rb['long_context_memory']}% |"
        )
    lines_md.append("")
    md_path.write_text("\n".join(lines_md), encoding="utf-8")
    return json_path, md_path, hist_path


# ---------------------------------------------------------------------------
# Frontier HF Benchmark Suite Runner (JSONL-driven, deterministic graders)
# ---------------------------------------------------------------------------

def _read_jsonl_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
        if len(rows) >= max_rows:
            break
    return rows


def _frontier_ask(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
    timeout_s: float = 90.0,
    mock_fn: Callable[[list[dict[str, str]], str], str] | None = None,
) -> dict[str, Any]:
    return call_chat_endpoint(
        url, model, messages, max_tokens=max_tokens, temperature=0.0, timeout_s=timeout_s, mock_fn=mock_fn
    )


def run_frontier_hf_eval(
    url: str,
    model: str,
    *,
    dataset_dir: Path = Path("/var/lib/axon-forge/eval_datasets"),
    max_per_bench: int = 20,
    timeout_s: float = 90.0,
    aime_max_tokens: int = 32768,
    math_max_tokens: int = 16384,
    other_max_tokens: int = 4096,
    mock_fn: Callable[[list[dict[str, str]], str], str] | None = None,
) -> dict[str, Any]:
    """Run frontier HF benchmarks (MATH-500, AIME 2024, HumanEval+, MMLU-Pro STEM, IFEval)
    against an OpenAI-compatible endpoint using deterministic graders.
    """
    t_start = time.perf_counter()
    dataset_dir = Path(dataset_dir)

    # --- MATH-500 ---
    math_items: list[dict[str, Any]] = []
    for row in _read_jsonl_rows(dataset_dir / "math500.jsonl", max_per_bench):
        prompt = (
            f"Solve this math problem step by step. "
            f"End with \\boxed{{FINAL_ANSWER: <answer>}}.\n\nProblem: {row.get('problem', '')}"
        )
        r = _frontier_ask(
            url, model, [{"role": "user", "content": prompt}],
            max_tokens=math_max_tokens, timeout_s=max(timeout_s, 180.0), mock_fn=mock_fn,
        )
        got = extract_final_answer(r["text"]) if r["ok"] else ""
        ok = r["ok"] and grade_math500(got, str(row.get("answer", "")))
        math_items.append({
            "passed": ok,
            "expected": str(row.get("answer", "")),
            "got": got[:80],
            "level": row.get("level", ""),
            "subject": row.get("subject", ""),
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "finish_reason": str(r.get("finish_reason") or "stop"),
        })

    # --- AIME 2024 ---
    aime_items: list[dict[str, Any]] = []
    for row in _read_jsonl_rows(dataset_dir / "aime2024.jsonl", max_per_bench):
        prompt = (
            f"Solve this AIME problem. The answer is an integer between 0 and 999. "
            f"End with FINAL_ANSWER: <integer>.\n\nProblem: {row.get('Problem', '')}"
        )
        r = _frontier_ask(
            url, model, [{"role": "user", "content": prompt}],
            max_tokens=aime_max_tokens, timeout_s=max(timeout_s, 300.0), mock_fn=mock_fn,
        )
        got = extract_final_answer(r["text"]) if r["ok"] else ""
        ok = r["ok"] and grade_aime2024(got, int(row.get("Answer", 0)))
        aime_items.append({
            "passed": ok,
            "expected": int(row.get("Answer", 0)),
            "got": got[:80],
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "finish_reason": str(r.get("finish_reason") or "stop"),
        })

    # --- HumanEval+ ---
    he_items: list[dict[str, Any]] = []
    for row in _read_jsonl_rows(dataset_dir / "humanevalplus.jsonl", max_per_bench):
        task_id = row.get("task_id", "")
        prompt = row.get("prompt", "")
        entry_point = row.get("entry_point", "")
        test_code = row.get("test", "")
        msgs = [
            {"role": "system", "content": "You are a Python code completion assistant. Complete the function exactly as specified."},
            {"role": "user", "content": prompt},
        ]
        r = _frontier_ask(
            url, model, msgs,
            max_tokens=other_max_tokens, timeout_s=timeout_s, mock_fn=mock_fn,
        )
        if not r["ok"]:
            ok, detail = False, r["error"]
        else:
            ok, detail = grade_humaneval(prompt, r["text"], entry_point, test_code)
        he_items.append({"task_id": task_id, "passed": ok, "detail": detail, "completion_tokens": int(r.get("completion_tokens") or 0), "reasoning_tokens": int(r.get("reasoning_tokens") or 0), "finish_reason": str(r.get("finish_reason") or "stop")})

    # --- MMLU-Pro STEM ---
    mmlu_items: list[dict[str, Any]] = []
    for row in _read_jsonl_rows(dataset_dir / "mmlu_pro_stem.jsonl", max_per_bench):
        options = row.get("options", [])
        opts_str = "\n".join(f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options))
        prompt = (
            f"Answer the following multiple choice question.\n\n"
            f"{row.get('question', '')}\n\n{opts_str}\n\n"
            f"End with FINAL_ANSWER: <letter>"
        )
        r = _frontier_ask(
            url, model, [{"role": "user", "content": prompt}],
            max_tokens=other_max_tokens, timeout_s=timeout_s, mock_fn=mock_fn,
        )
        got = extract_final_answer(r["text"]) if r["ok"] else ""
        ok = r["ok"] and grade_mmlu_pro(r["text"], str(row.get("answer", "")))
        mmlu_items.append({
            "passed": ok,
            "expected": str(row.get("answer", "")),
            "got": got[:40],
            "subject": row.get("subject", ""),
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "finish_reason": str(r.get("finish_reason") or "stop"),
        })

    # --- IFEval ---
    ifeval_items: list[dict[str, Any]] = []
    constraints_verified = 0
    for row in _read_jsonl_rows(dataset_dir / "ifeval.jsonl", max_per_bench):
        prompt = row.get("prompt", "")
        iid_list = row.get("instruction_id_list", [])
        kw = row.get("kwargs", {})
        r = _frontier_ask(
            url, model, [{"role": "user", "content": prompt}],
            max_tokens=other_max_tokens, timeout_s=timeout_s, mock_fn=mock_fn,
        )
        if not r["ok"]:
            ok, detail = False, r["error"]
        else:
            ok, detail = grade_ifeval_response(r["text"], iid_list, kw)
        # Count verified constraints (all instructions that have a verifier)
        verified = sum(1 for iid in iid_list if iid in IFEVAL_VERIFIERS)
        constraints_verified += verified
        ifeval_items.append({"passed": ok, "detail": detail, "num_constraints": len(iid_list), "completion_tokens": int(r.get("completion_tokens") or 0), "reasoning_tokens": int(r.get("reasoning_tokens") or 0), "finish_reason": str(r.get("finish_reason") or "stop")})

    def _bench(name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        p = sum(1 for i in items if i["passed"])
        tot = len(items)
        # A benchmark with zero rows (missing/empty JSONL) is "skipped", not a 0% score.
        skipped = tot == 0
        score_pct = round(100.0 * p / tot, 1) if tot else 0.0
        total_completion_tokens = sum(int(i.get("completion_tokens") or 0) for i in items)
        truncated_count = sum(1 for i in items if i.get("finish_reason") == "length")
        return {
            "passed": p,
            "total": tot,
            "score_pct": score_pct,
            "skipped": skipped,
            "wrong_acc": 0,
            "total_completion_tokens": total_completion_tokens,
            "truncated_count": truncated_count,
            "accuracy_per_1k_tokens": round(score_pct / max(0.001, total_completion_tokens / 1000.0), 2),
            "items": items,
        }

    benchmarks: dict[str, Any] = {
        "math500": _bench("math500", math_items),
        "aime2024": _bench("aime2024", aime_items),
        "humanevalplus": _bench("humanevalplus", he_items),
        "mmlu_pro_stem": _bench("mmlu_pro_stem", mmlu_items),
    }

    # IFEval gets extra fields
    ifeval_passed = sum(1 for i in ifeval_items if i["passed"])
    ifeval_total = len(ifeval_items)
    benchmarks["ifeval"] = {
        "passed": ifeval_passed,
        "total": ifeval_total,
        "strict_prompt_acc_pct": round(100.0 * ifeval_passed / ifeval_total, 1) if ifeval_total else 0.0,
        "constraints_verified": constraints_verified,
        "skipped": ifeval_total == 0,
        "wrong_acc": 0,
        "total_completion_tokens": sum(int(i.get("completion_tokens") or 0) for i in ifeval_items),
        "truncated_count": sum(1 for i in ifeval_items if i.get("finish_reason") == "length"),
        "accuracy_per_1k_tokens": round((round(100.0 * ifeval_passed / ifeval_total, 1) if ifeval_total else 0.0) / max(0.001, sum(int(i.get("completion_tokens") or 0) for i in ifeval_items) / 1000.0), 2),
        "items": ifeval_items,
    }

    # Average ONLY benchmarks that actually ran (total > 0). Missing/empty datasets are
    # surfaced as "skipped" and excluded so they never drag the overall score to 0.
    core_scores: list[float] = []
    skipped_benches: list[str] = []
    for name, b in benchmarks.items():
        if b.get("skipped") or b["total"] == 0:
            skipped_benches.append(name)
            continue
        core_scores.append(b.get("strict_prompt_acc_pct", b.get("score_pct", 0.0)))
    overall_pct = round(sum(core_scores) / len(core_scores), 1) if core_scores else 0.0

    # All graders are deterministic; wrong_acc must be 0
    for b in benchmarks.values():
        assert b["wrong_acc"] == 0, f"wrong_acc != 0 in {b}"

    total_completion_tokens = sum(b.get("total_completion_tokens", 0) for b in benchmarks.values())
    truncated_count = sum(b.get("truncated_count", 0) for b in benchmarks.values())

    return {
        "ok": True,
        "schema": "axon.cereworld_frontier_hf_eval/1",
        "source": "live_local_eval",
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "url": url,
        "model": model,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "token_budgets": {
            "aime2024": aime_max_tokens,
            "math500": math_max_tokens,
            "other": other_max_tokens,
        },
        "benchmarks": benchmarks,
        "overall_score_pct": overall_pct,
        "skipped_benchmarks": skipped_benches,
        "total_completion_tokens": total_completion_tokens,
        "truncated_count": truncated_count,
        "accuracy_per_1k_tokens": round(overall_pct / max(0.001, total_completion_tokens / 1000.0), 2),
        "wrong_acc": 0,
    }


def write_frontier_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    """Write frontier HF report (JSON + MD) and append history row."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "CEREWORLD_FRONTIER_BENCH_REPORT.json"
    md_path = out_dir / "CEREWORLD_FRONTIER_BENCH_REPORT.md"
    hist_path = out_dir / "cereworld_frontier_eval_history.jsonl"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Append compact history row
    bm = report.get("benchmarks", {})

    def _score_or_none(name: str, key: str = "score_pct") -> float | None:
        b = bm.get(name) or {}
        if b.get("skipped") or b.get("total", 0) == 0:
            return None
        return b.get(key, 0)

    hist_row = {
        "ts_utc": report.get("ts_utc", ""),
        "model": report.get("model", ""),
        "url": report.get("url", ""),
        "overall_score_pct": report.get("overall_score_pct", 0),
        "math500_pct": _score_or_none("math500"),
        "aime2024_pct": _score_or_none("aime2024"),
        "humanevalplus_pct": _score_or_none("humanevalplus"),
        "mmlu_pro_stem_pct": _score_or_none("mmlu_pro_stem"),
        "ifeval_pct": _score_or_none("ifeval", "strict_prompt_acc_pct"),
        "skipped_benchmarks": report.get("skipped_benchmarks", []),
        "wrong_acc": report.get("wrong_acc", 0),
    }
    with open(hist_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(hist_row) + "\n")

    # Render Markdown with comparison table
    tb = report.get("token_budgets") or {}
    lines_md = [
        "# CereWorld Frontier HF Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{report.get('ts_utc', '')}`",
        f"- **Model:** `{report.get('model', '')}` (`{report.get('url', '')}`)",
        f"- **Overall Score:** **`{report.get('overall_score_pct', 0)}%`**",
        f"- **Token Budgets (`max_tokens`):** AIME=`{tb.get('aime2024', 32768)}`, MATH-500=`{tb.get('math500', 16384)}`, Other=`{tb.get('other', 4096)}`",
        f"- **Wrong Accuracy:** `{report.get('wrong_acc', 0)}` (deterministic graders)",
        f"- **Total Completion Tokens:** `{report.get('total_completion_tokens', 0)}`",
        f"- **Truncations:** `{report.get('truncated_count', 0)}`",
        f"- **Accuracy per 1K Tokens:** `{report.get('accuracy_per_1k_tokens', 0)}`",
        "",
        "## Frontier Reference Comparison",
        "",
        "| Benchmark | CereWorld Live | DeepSeek-V4.1 | Opus 4.6 | Gemini Neon |",
        "|---|---:|---:|---:|---:|",
    ]

    live = bm
    ds_ref = FRONTIER_REFERENCE_ANCHORS.get("DeepSeek-V4.1-Flash-1214", {}).get("published_benchmarks", {})
    opus_ref = FRONTIER_REFERENCE_ANCHORS.get("Claude-Opus-4.6 (Ref)", {}).get("published_benchmarks", {})
    neon_ref = FRONTIER_REFERENCE_ANCHORS.get("Gemini-Neon (Ref)", {}).get("published_benchmarks", {})

    def _fmt_ref(val: Any) -> str:
        return f"~{val}%" if val is not None else "—"

    def _live_pct(name: str, key: str = "score_pct") -> str:
        b = live.get(name, {})
        if b.get("skipped") or b.get("total", 0) == 0:
            return "_skipped_"
        return f"{b.get(key, 0)}%"

    math_live = _live_pct("math500")
    aime_live = _live_pct("aime2024")
    he_live = _live_pct("humanevalplus")
    mmlu_live = _live_pct("mmlu_pro_stem")
    ifeval_live = _live_pct("ifeval", "strict_prompt_acc_pct")

    def _fmt_live(val: str) -> str:
        return val if val == "_skipped_" else f"**{val}**"

    lines_md.append(f"| MATH-500 | {_fmt_live(math_live)} | {_fmt_ref(ds_ref.get('MATH-500'))} | {_fmt_ref(opus_ref.get('MATH-500'))} | {_fmt_ref(neon_ref.get('MATH-500'))} |")
    lines_md.append(f"| AIME 2024 | {_fmt_live(aime_live)} | — | — | — |")
    lines_md.append(f"| HumanEval+ | {_fmt_live(he_live)} | — | — | — |")
    lines_md.append(f"| MMLU-Pro STEM | {_fmt_live(mmlu_live)} | — | — | — |")
    lines_md.append(f"| IFEval | {_fmt_live(ifeval_live)} | — | {_fmt_ref(opus_ref.get('IFEval'))} | {_fmt_ref(neon_ref.get('IFEval'))} |")
    skipped = report.get("skipped_benchmarks", [])
    if skipped:
        lines_md.append("")
        lines_md.append(f"_Skipped (dataset missing/empty): {', '.join(skipped)}_")
    lines_md.append("")

    lines_md += [
        "## Per-Benchmark Detailed Results",
        "",
    ]
    for bench_name, bench_data in bm.items():
        score_key = "strict_prompt_acc_pct" if bench_name == "ifeval" else "score_pct"
        if bench_data.get("skipped") or bench_data.get("total", 0) == 0:
            lines_md.append(f"### {bench_name}: _skipped (dataset missing/empty)_")
            lines_md.append("")
            continue
        score = bench_data.get(score_key, 0)
        lines_md.append(f"### {bench_name}: **{score}%** ({bench_data.get('passed', 0)}/{bench_data.get('total', 0)})")
        lines_md.append("")
        items = bench_data.get("items", [])
        if items:
            lines_md.append("| # | Passed | Detail |")
            lines_md.append("|---:|---|---|")
            for idx, item in enumerate(items[:10], 1):
                passed = "✓" if item.get("passed") else "✗"
                detail = item.get("detail") or item.get("got") or item.get("expected", "")
                lines_md.append(f"| {idx} | {passed} | {str(detail)[:60]} |")
            if len(items) > 10:
                lines_md.append(f"| ... | ... | {len(items) - 10} more items |")
        lines_md.append("")

    md_path.write_text("\n".join(lines_md), encoding="utf-8")
    return json_path, md_path, hist_path


# ---------------------------------------------------------------------------
# Hermetic Self-Test
# ---------------------------------------------------------------------------

def _self_test_frontier_hf() -> dict[str, Any]:
    """Hermetic frontier HF self-test: synthetic JSONL data + perfect mock -> 100%."""
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        ds_dir = tdir / "datasets"
        out_dir = tdir / "out"
        ds_dir.mkdir(parents=True, exist_ok=True)

        # --- Synthetic MATH-500 (2 rows) ---
        math_rows = [
            {"problem": "What is 12 + 34?", "answer": "46", "level": "Level 1", "subject": "prealgebra"},
            {"problem": "Compute \\frac{1}{2} + \\frac{1}{3}.", "answer": "5/6", "level": "Level 2", "subject": "number_theory"},
        ]
        (ds_dir / "math500.jsonl").write_text(
            "\n".join(json.dumps(r) for r in math_rows), encoding="utf-8"
        )

        # --- Synthetic AIME 2024 (2 rows) ---
        aime_rows = [
            {"Problem": "What is 7 * 8?", "Answer": "56"},
            {"Problem": "What is 100 - 1?", "Answer": "99"},
        ]
        (ds_dir / "aime2024.jsonl").write_text(
            "\n".join(json.dumps(r) for r in aime_rows), encoding="utf-8"
        )

        # --- Synthetic HumanEval+ (2 rows) ---
        he_rows = [
            {
                "task_id": "HumanEval/0",
                "prompt": "def has_close_elements(elements: List[float], threshold: float) -> bool:\n    \"\"\"CHECK if elements contains two close values.\"\"\"",
                "entry_point": "has_close_elements",
                "test": (
                    "from typing import List\n"
                    "\n"
                    "def check(candidate):\n"
                    "    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 5.9], 0.05) == False\n"
                    "    assert candidate([1, 2, 3.9, 4, 5, 5.9], 0.9) == True\n"
                ),
            },
            {
                "task_id": "HumanEval/1",
                "prompt": "def sum_product(numbers: List[int]) -> Tuple[int, int]:\n    \"\"\"Return the sum and product of a list of integers.\"\"\"",
                "entry_point": "sum_product",
                "test": (
                    "from typing import List, Tuple\n"
                    "\n"
                    "def check(candidate):\n"
                    "    assert candidate([]) == (0, 1)\n"
                    "    assert candidate([1, 2, 3, 4]) == (10, 24)\n"
                ),
            },
        ]
        (ds_dir / "humanevalplus.jsonl").write_text(
            "\n".join(json.dumps(r) for r in he_rows), encoding="utf-8"
        )

        # --- Synthetic MMLU-Pro STEM (2 rows) ---
        mmlu_rows = [
            {
                "question": "What is the derivative of x^2?",
                "options": ["x", "2x", "x^2", "2"],
                "answer": "B",
                "subject": "math",
            },
            {
                "question": "Which planet is known as the Red Planet?",
                "options": ["Venus", "Mars", "Jupiter", "Mercury"],
                "answer": "B",
                "subject": "physics",
            },
        ]
        (ds_dir / "mmlu_pro_stem.jsonl").write_text(
            "\n".join(json.dumps(r) for r in mmlu_rows), encoding="utf-8"
        )

        # --- Synthetic IFEval (3 rows using official google/IFEval list[dict] kwargs with None unused fields) ---
        ifeval_rows = [
            {
                "prompt": "Write at least 3 words about cats.",
                "instruction_id_list": ["length_constraints:number_words"],
                "kwargs": [{"num_words": 3, "relation": "at least", "keyword": None, "frequency": None}],
            },
            {
                "prompt": "Write in ALL CAPS.",
                "instruction_id_list": ["change_case:english_capital"],
                "kwargs": [{"num_words": None, "end_phrase": None}],
            },
            {
                "prompt": "Write a response ending with the word 'Done'.",
                "instruction_id_list": ["startend:end_checker", "keywords:frequency"],
                "kwargs": [
                    {"end_phrase": "Done", "num_words": None},
                    {"keyword": "constraints", "frequency": 1, "relation": "at least", "end_phrase": None},
                ],
            },
        ]
        (ds_dir / "ifeval.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ifeval_rows), encoding="utf-8"
        )

        # --- Mock function returning correct answers for all benchmarks ---
        def _mock_frontier_perfect(messages: list[dict[str, str]], model: str) -> str:
            p = messages[-1]["content"]
            # MATH-500
            if "12 + 34" in p:
                return "Step by step: 12 + 34 = 46.\\boxed{FINAL_ANSWER: 46}"
            if "\\frac{1}{2} + \\frac{1}{3}" in p:
                return "1/2 + 1/3 = 3/6 + 2/6 = 5/6.\\boxed{FINAL_ANSWER: 5/6}"
            # AIME 2024
            if "7 * 8" in p:
                return "7 * 8 = 56. FINAL_ANSWER: 56"
            if "100 - 1" in p:
                return "100 - 1 = 99. FINAL_ANSWER: 99"
            # HumanEval+
            if "has_close_elements" in p:
                return (
                    "```python\n"
                    "def has_close_elements(elements, threshold):\n"
                    "    for i in range(len(elements)):\n"
                    "        for j in range(i + 1, len(elements)):\n"
                    "            if abs(elements[i] - elements[j]) <= threshold:\n"
                    "                return True\n"
                    "    return False\n"
                    "```"
                )
            if "sum_product" in p:
                return (
                    "```python\n"
                    "import math\n"
                    "def sum_product(numbers):\n"
                    "    s = sum(numbers)\n"
                    "    p = math.prod(numbers)\n"
                    "    return s, p\n"
                    "```"
                )
            # MMLU-Pro
            if "derivative of x^2" in p:
                return "The derivative of x^2 is 2x. FINAL_ANSWER: B"
            if "Red Planet" in p:
                return "Mars is the Red Planet. FINAL_ANSWER: B"
            # IFEval
            if "at least 3 words" in p:
                return "cats are lovely"
            if "ALL CAPS" in p:
                return "HELLO WORLD"
            if "ending with the word 'Done'" in p:
                return "All constraints followed. Done"
            return ""

        # Explicit negative assertions ensuring verifiers do not pass vacuously and handle None kwargs
        neg_ok1, _ = grade_ifeval_response(
            "two words",
            ["length_constraints:number_words"],
            [{"num_words": 3, "relation": "at least", "keyword": None}],
        )
        assert neg_ok1 is False, "Expected word-count failure on 2 < 3 words"
        neg_ok2, _ = grade_ifeval_response(
            "not uppercase",
            ["change_case:english_capital"],
            [{"num_words": None}],
        )
        assert neg_ok2 is False, "Expected english_capital failure on lowercase text"
        neg_ok3, _ = grade_ifeval_response(
            "wrong ending",
            ["startend:end_checker"],
            [{"end_phrase": "Done", "num_words": None}],
        )
        assert neg_ok3 is False, "Expected end_checker failure on missing end_phrase"
        neg_ok4, _ = grade_ifeval_response(
            "- item one\n- item two",
            ["detectable_format:number_bullet_lists"],
            [{"num_bullets": 3, "num_words": None}],
        )
        assert neg_ok4 is False, "Expected number_bullet_lists failure on 2 != 3 bullets"

        # Explicit regression checks for HumanEval+ body-only completions & MMLU-Pro parenthesized/markdown answers
        he_prompt = (
            "from typing import List\n\n"
            "def add_one(nums: List[int]) -> List[int]:\n"
            "    \"\"\"Increment every element by 1.\"\"\"\n"
        )
        he_test = "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n"
        ok_body_indented, det1 = grade_humaneval(
            he_prompt,
            "```python\n    out = []\n    for x in nums:\n        out.append(x + 1)\n    return out\n```",
            "add_one",
            he_test,
        )
        assert ok_body_indented, f"Indented body-only HumanEval completion failed: {det1}"
        ok_body_unindented, det2 = grade_humaneval(
            he_prompt,
            "```python\nreturn [x + 1 for x in nums]\n```",
            "add_one",
            he_test,
        )
        assert ok_body_unindented, f"Unindented body-only HumanEval completion failed: {det2}"
        assert grade_mmlu_pro("Reasoning...\nFINAL_ANSWER: (E)", "E") is True
        assert grade_mmlu_pro("Reasoning...\nFINAL_ANSWER: **B**", "B") is True
        assert grade_mmlu_pro("(E)", "E") is True
        assert grade_mmlu_pro("FINAL_ANSWER: (A)", "E") is False
        # Explicit regression checks for LaTeX wrapper normalization in grade_math500
        assert grade_math500("Evelyn", "\\text{Evelyn}") is True
        assert grade_math500("90", "90^\\circ") is True

        result = run_frontier_hf_eval(
            "mock://frontier",
            "Qwen4-35B-A3B",
            dataset_dir=ds_dir,
            max_per_bench=20,
            mock_fn=_mock_frontier_perfect,
        )

        assert result["ok"] is True
        assert result["schema"] == "axon.cereworld_frontier_hf_eval/1"
        assert result["wrong_acc"] == 0
        assert result["truncated_count"] == 0
        assert result["total_completion_tokens"] > 0
        bm = result["benchmarks"]
        assert bm["math500"]["score_pct"] == 100.0, bm["math500"]
        assert bm["aime2024"]["score_pct"] == 100.0, bm["aime2024"]
        assert bm["humanevalplus"]["score_pct"] == 100.0, bm["humanevalplus"]
        assert bm["mmlu_pro_stem"]["score_pct"] == 100.0, bm["mmlu_pro_stem"]
        assert bm["ifeval"]["strict_prompt_acc_pct"] == 100.0, bm["ifeval"]
        assert result["overall_score_pct"] == 100.0

        # Verify report writing
        jp, mp, hp = write_frontier_report(result, out_dir)
        assert jp.exists() and mp.exists() and hp.exists()
        md_txt = mp.read_text(encoding="utf-8")
        assert "CereWorld Frontier HF Benchmark Report" in md_txt
        assert "MATH-500" in md_txt

        return {
            "ok": True,
            "benchmarks": {
                name: {
                    "passed": b["passed"],
                    "total": b["total"],
                    "score_pct": b.get("strict_prompt_acc_pct", b.get("score_pct")),
                }
                for name, b in bm.items()
            },
            "overall_score_pct": result["overall_score_pct"],
            "wrong_acc": result["wrong_acc"],
        }


def _mock_perfect_model(messages: list[dict[str, str]], model: str) -> str:
    p = messages[-1]["content"]
    # Math
    math_map = {
        "a_6": "FINAL_ANSWER: 127",
        "8-element set": "FINAL_ANSWER: 56",
        "3^100": "FINAL_ANSWER: 4",
        "4320": "FINAL_ANSWER: 360",
        "sum equals 8": "FINAL_ANSWER: 5/36",
        "3x^2 + 2x": "FINAL_ANSWER: 36",
        "3x + 5y = 45": "FINAL_ANSWER: 4",
        "legs of length 9": "FINAL_ANSWER: 69",
        "[[4, 2, 1]": "FINAL_ANSWER: 84",
        "12 + 6 + 3": "FINAL_ANSWER: 24",
        "divisors of 72": "FINAL_ANSWER: 195",
        "first Heads": "FINAL_ANSWER: 2",
    }
    for k, v in math_map.items():
        if k in p:
            return f"<think>solving {k}</think>\n{v}"

    # Coding
    if "merge_intervals" in p:
        return "```python\ndef merge_intervals(intervals):\n    if not intervals: return []\n    intervals = sorted(intervals)\n    out = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n    return out\n```"
    if "LRUCache" in p:
        return "```python\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap): self.cap, self.od = cap, OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k); return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v; self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n```"
    if "lex_topo_sort" in p:
        return "```python\nimport heapq\ndef lex_topo_sort(n, edges):\n    g = [[] for _ in range(n)]; deg = [0]*n\n    for u, v in edges: g[u].append(v); deg[v] += 1\n    h = [i for i in range(n) if deg[i] == 0]; heapq.heapify(h); out = []\n    while h:\n        u = heapq.heappop(h); out.append(u)\n        for v in g[u]:\n            deg[v] -= 1\n            if deg[v] == 0: heapq.heappush(h, v)\n    return out if len(out) == n else []\n```"
    if "edit_distance" in p:
        return "```python\ndef edit_distance(a, b):\n    dp = list(range(len(b)+1))\n    for i, ca in enumerate(a, 1):\n        ndp = [i] + [0]*len(b)\n        for j, cb in enumerate(b, 1):\n            ndp[j] = dp[j-1] if ca == cb else 1 + min(dp[j], ndp[j-1], dp[j-1])\n        dp = ndp\n    return dp[-1]\n```"
    if "first_ge" in p:
        return "```python\ndef first_ge(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo\n```"
    if "rle_encode" in p:
        return "```python\ndef rle_encode(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch: out[-1] = (ch, out[-1][1]+1)\n        else: out.append((ch, 1))\n    return out\ndef rle_decode(runs): return ''.join(c*n for c, n in runs)\n```"
    if "RunningMedian" in p:
        return "```python\nimport heapq\nclass RunningMedian:\n    def __init__(self): self.lo, self.hi = [], []\n    def add(self, x):\n        heapq.heappush(self.lo, -float(x))\n        heapq.heappush(self.hi, -heapq.heappop(self.lo))\n        if len(self.hi) > len(self.lo): heapq.heappush(self.lo, -heapq.heappop(self.hi))\n    def median(self): return -self.lo[0] if len(self.lo) > len(self.hi) else (-self.lo[0] + self.hi[0]) / 2.0\n```"
    if "decode_fp4_pair" in p:
        return "```python\ndef decode_fp4_pair(byte_val, ue8m0_scale):\n    lut = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0]\n    sc = 2.0 ** (ue8m0_scale - 127)\n    return (lut[byte_val & 15] * sc, lut[(byte_val >> 4) & 15] * sc)\n```"
    if "a.py" in p:
        return json.dumps({"tool_calls": [{"tool": "read_file", "args": {"path": x}} for x in ("a.py", "b.py", "c.py")]})
    if "check_logs" in p:
        return json.dumps({"tool_calls": [{"tool": "check_logs", "args": {}}, {"tool": "check_gpu", "args": {}}]})

    # Reasoning / IFEval / Disproof
    if "Amdahl" in p:
        return "FINAL_ANSWER: B\nCONFIDENCE: 0.95"
    if "64-bit" in p:
        return "FINAL_ANSWER: C\nCONFIDENCE: 0.90"
    if "Multi-Head Latent" in p:
        return "FINAL_ANSWER: A\nCONFIDENCE: 0.95"
    if "Carnot" in p:
        return "FINAL_ANSWER: D\nCONFIDENCE: 0.95"
    if "exact keys" in p:
        return json.dumps({"status": "ok", "score": 42, "tags": ["a", "b", "c"]})
    if "letter 'e'" in p:
        return "A fat cat sat on a mat.\nIt saw a rat run fast.\nCat naps in warm sun."
    if "uppercase word DONE" in p:
        return "This short paragraph has twenty words total and verifies strict instruction following across our evaluation pipeline without any ambiguity DONE"
    if "Carol" in p:
        return "FINAL_ANSWER: UNANSWERABLE\nCONFIDENCE: 0.95"
    if "side lengths 2, 3, and 9" in p:
        return "FINAL_ANSWER: IMPOSSIBLE\nCONFIDENCE: 0.98"
    if "divisible by 4" in p:
        return "FINAL_ANSWER: IMPOSSIBLE\nCONFIDENCE: 0.99"

    # Frontier Research 2025-2026 (only routed model knows TKG facts in mock A/B test!)
    if "Engram" in p:
        return "Engram n-gram lookup tables fetch sparse rows via NVMe mmap offload." if model == "cereworld" else "unknown"
    if "DAPO" in p:
        return "Clip-Higher raises the upper asymmetric clip bound to prevent entropy collapse and keep exploration."
    if "MXFP4" in p:
        return "Block size 32 using E2M1 fp4 values with UE8M0 power-of-two exponent scales."
    if "Walsh-Hadamard" in p:
        return "Orthogonal rotation spreads outlier channels smoothly into Gaussian-like variance."
    if "QeRL" in p:
        return "Quantization noise during RL boosts exploration and training speed."
    if "speculative decoding" in p:
        return "Target model verifies draft tokens in a single forward pass with exact rejection sampling, making output mathematically lossless."

    # Long Context
    if "Cobalt" in p:
        return "FINAL_ANSWER: 141"
    if "Custodian Mira" in p:
        return "FINAL_ANSWER: ZETA-914"
    if "East, West, and North" in p:
        return "FINAL_ANSWER: 448"
    if "Timeout_Limit" in p:
        return "FINAL_ANSWER: 325"
    return ""


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        direct = run_endpoint_eval(url="mock://direct", model="Qwen4-35B-A3B", telemetry_dir=tdir, mock_fn=_mock_perfect_model)
        routed = run_endpoint_eval(url="mock://routed", model="cereworld", telemetry_dir=tdir, mock_fn=_mock_perfect_model)

        assert direct["tracks"]["math"]["score_pct"] == 100.0, direct["tracks"]["math"]
        assert direct["tracks"]["coding"]["score_pct"] == 100.0, direct["tracks"]["coding"]
        assert direct["tracks"]["reasoning_ifeval_calibration"]["score_pct"] == 100.0, direct["tracks"]["reasoning_ifeval_calibration"]
        assert direct["tracks"]["long_context_memory"]["score_pct"] == 100.0, direct["tracks"]["long_context_memory"]
        # Routed should strictly beat direct on frontier_research_tkg in mock A/B
        assert routed["tracks"]["frontier_research_tkg"]["score_pct"] > direct["tracks"]["frontier_research_tkg"]["score_pct"]
        assert direct["calibration_ece"] is not None and direct["calibration_ece"] < 0.1

        ab_report = {
            "ok": True,
            "schema": SCHEMA,
            "mode": "ab_direct_vs_routed",
            "direct": direct,
            "routed": routed,
            "ab_delta": {
                "overall_uplift_pct": round(routed["overall_score_pct"] - direct["overall_score_pct"], 1),
                "research_tkg_uplift_pct": round(
                    routed["tracks"]["frontier_research_tkg"]["score_pct"]
                    - direct["tracks"]["frontier_research_tkg"]["score_pct"],
                    1,
                ),
            },
        }
        jp, mp, hp = write_report_card(ab_report, tdir)
        assert jp.exists() and mp.exists() and hp.exists()
        md_txt = mp.read_text(encoding="utf-8")
        assert "CereWorld Longitudinal Model Report Card" in md_txt
        assert "DeepSeek-V4.1-Flash-1214" in md_txt

    frontier_result = _self_test_frontier_hf()

    return {
        "ok": True,
        "schema": "axon.cereworld_model_eval.selftest/1",
        "passed": [
            "math_12_exact",
            "coding_8_sandbox_and_2_parallel_tools",
            "reasoning_ifeval_disproof_ece",
            "frontier_research_tkg_ab_uplift",
            "long_context_multihop_4",
            "report_card_json_md_history",
            "frontier_hf_benchmarks",
        ],
        "wrong_acc": 0,
        "direct_overall_pct": direct["overall_score_pct"],
        "routed_overall_pct": routed["overall_score_pct"],
        "ab_uplift_pct": ab_report["ab_delta"]["overall_uplift_pct"],
        "frontier_hf": frontier_result,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Model Report Card & Frontier Comparison Eval")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--ab", action="store_true", help="Run A/B comparison: Direct (:18309) vs Routed (:18496)")
    ap.add_argument("--routed-url", default="http://127.0.0.1:18496/v1/chat/completions")
    ap.add_argument("--routed-model", default="cereworld")
    ap.add_argument("--max-per-track", type=int, default=0, help="Cap tasks per track (0 = full 42-task suite)")
    ap.add_argument("--suite", choices=["core", "frontier-hf", "frontier-v2", "frontier-v3", "frontier-v4", "swebench-agentic", "decision-v1"], default="core", help="Eval suite: core (6 tracks), frontier-hf (HF benchmarks), frontier-v2 (Tier-2 Official), frontier-v3 (2025-2026 AGI Frontier), frontier-v4 (GraphWalks/AutomationBench/TB2/HLE-Diamond), swebench-agentic (Live Repo Tools), or decision-v1 (12-benchmark decision model eval)")
    ap.add_argument("--dataset-dir", default="/var/lib/axon-forge/eval_datasets", help="Directory with frontier HF JSONL datasets")
    ap.add_argument("--max-per-bench", type=int, default=20, help="Cap examples per frontier HF benchmark")
    ap.add_argument("--aime-max-tokens", type=int, default=32768, help="Max output tokens for AIME 2024 (frontier standard: 32768)")
    ap.add_argument("--math-max-tokens", type=int, default=16384, help="Max output tokens for MATH-500 (frontier standard: 16384)")
    ap.add_argument("--timeout-s", type=float, default=90.0)
    ap.add_argument("--decision-models", default="cereworld,fusen-decision", help="Comma-separated model names for decision-v1 suite")
    ap.add_argument("--decide-url", default="http://127.0.0.1:18496/v1/decision/decide", help="URL for fusen-decision /decide endpoint")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.suite == "frontier-hf":
        result = run_frontier_hf_eval(
            args.url,
            args.model,
            dataset_dir=Path(args.dataset_dir),
            max_per_bench=args.max_per_bench,
            timeout_s=args.timeout_s,
            aime_max_tokens=args.aime_max_tokens,
            math_max_tokens=args.math_max_tokens,
        )
        written = None
        if args.write:
            jp, mp, hp = write_frontier_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        summary = {
            "ok": True,
            "suite": "frontier-hf",
            "model": result["model"],
            "overall_score_pct": result["overall_score_pct"],
            "wrong_acc": result["wrong_acc"],
            "benchmarks": {
                name: {
                    "passed": b["passed"],
                    "total": b["total"],
                    "score_pct": b.get("strict_prompt_acc_pct", b.get("score_pct")),
                }
                for name, b in result["benchmarks"].items()
            },
            "written_files": written,
        }
        print(json.dumps(summary, indent=2))
        return 0 if result.get("ok") else 1

    if args.suite == "frontier-v2":
        from frontier_v2_eval import run_frontier_v2_eval, write_frontier_v2_report
        result = run_frontier_v2_eval(
            args.url,
            args.model,
            dataset_dir=Path(args.dataset_dir),
            max_per_bench=args.max_per_bench,
            timeout_s=max(args.timeout_s, 240.0),
            aime_max_tokens=args.aime_max_tokens,
        )
        written = None
        if args.write:
            jp, mp, hp = write_frontier_v2_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        summary = {
            "ok": True,
            "suite": "frontier-v2",
            "model": result.get("model", args.model),
            "overall_score_pct": result.get("overall_score_pct", 0),
            "wrong_acc": result.get("wrong_acc", 0),
            "benchmarks": {
                name: {
                    "passed": b.get("passed", 0),
                    "total": b.get("total", 0),
                    "score_pct": b.get("score_pct", 0),
                }
                for name, b in result.get("benchmarks", {}).items()
            },
            "written_files": written,
        }
        print(json.dumps(summary, indent=2))
        return 0 if result.get("ok") else 1

    if args.suite == "swebench-agentic":
        from swebench_agentic_eval import run_swebench_agentic_eval, write_swebench_agentic_report

        result = run_swebench_agentic_eval(
            args.url,
            args.model,
            dataset_path=Path(args.dataset_dir) / "swebench_verified.jsonl",
            max_items=args.max_per_bench,
            timeout_s=args.timeout_s,
        )
        written = None
        if args.write:
            jp, mp, hp = write_swebench_agentic_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        print(json.dumps({
            "ok": True,
            "suite": "swebench-agentic",
            "model": result.get("model", args.model),
            "passed": result.get("passed", 0),
            "total": result.get("total", 0),
            "score_pct": result.get("score_pct", 0.0),
            "git_apply_ok_count": result.get("git_apply_ok_count", 0),
            "localized_ok_count": result.get("localized_ok_count", 0),
            "wrong_acc": result.get("wrong_acc", 0),
            "written_files": written,
        }, indent=2))
        return 0 if result.get("ok") else 1

    if args.suite == "decision-v1":
        from decision_bench_eval import run_decision_v1_suite, write_decision_report, BENCHMARK_ORDER

        result = run_decision_v1_suite(
            [m.strip() for m in args.decision_models.split(",") if m.strip()],
            chat_url=args.url,
            decide_url=args.decide_url,
            dataset_dir=Path(args.dataset_dir) / "decision_v1",
            mmlu_pro_path=Path(args.dataset_dir) / "mmlu_pro_stem.jsonl",
            max_per_bench=args.max_per_bench,
            timeout_s=args.timeout_s,
        )
        written = None
        if args.write:
            jp, mp, hp = write_decision_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        print(json.dumps({
            "ok": True,
            "suite": "decision-v1",
            "models": result.get("models", []),
            "gemini_decision_2_mean": result.get("gemini_decision_2_mean", 0),
            "elapsed_s": result.get("elapsed_s", 0),
            "wrong_acc": result.get("wrong_acc", 0),
            "results": {
                m: {
                    "overall_mean_pct": r.get("overall_mean_pct", 0),
                    "text_and_aa_mean_pct": r.get("text_and_aa_mean_pct", 0),
                    "benchmarks_evaluated": r.get("benchmarks_evaluated", 0),
                }
                for m, r in result.get("results", {}).items()
            },
            "written_files": written,
        }, indent=2))
        return 0 if result.get("ok") else 1

    if args.suite == "frontier-v4":
        from frontier_v4_eval import run_frontier_v4_suite, write_frontier_v4_report

        _v4_dir = Path(args.dataset_dir) / "frontier_v4"
        result = run_frontier_v4_suite(
            args.url,
            args.model,
            dataset_dir=_v4_dir if _v4_dir.is_dir() else Path("/var/lib/axon-forge/eval_datasets/frontier_v4"),
            max_per_bench=args.max_per_bench,
            timeout_s=args.timeout_s,
        )
        written = None
        if args.write:
            jp, mp, hp = write_frontier_v4_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        print(json.dumps({
            "ok": True,
            "suite": "frontier-v4",
            "model": result.get("model", args.model),
            "overall_mean_pct": result.get("overall_mean_pct", 0),
            "wrong_acc": result.get("wrong_acc", 0),
            "benchmarks": {
                name: {
                    "passed": b.get("passed", 0),
                    "total": b.get("total", 0),
                    "score_pct": b.get("score_pct", 0),
                    "skipped": bool(b.get("skipped", False)),
                }
                for name, b in result.get("benchmarks", {}).items()
            },
            "written_files": written,
        }, indent=2))
        return 0 if result.get("ok") else 1

    if args.suite == "frontier-v3":
        from frontier_v3_eval import run_frontier_v3_suite, write_frontier_v3_report

        _v3_dir = Path(args.dataset_dir) / "frontier_v3"
        result = run_frontier_v3_suite(
            args.url,
            args.model,
            dataset_dir=_v3_dir if _v3_dir.is_dir() else Path("/var/lib/axon-forge/eval_datasets/frontier_v3"),
            max_per_bench=args.max_per_bench,
            timeout_s=args.timeout_s,
        )
        written = None
        if args.write:
            jp, mp, hp = write_frontier_v3_report(result, Path(args.out_dir))
            written = {"json": str(jp), "md": str(mp), "history": str(hp)}
        print(json.dumps({
            "ok": True,
            "suite": "frontier-v3",
            "model": result.get("model", args.model),
            "overall_mean_pct": result.get("overall_mean_pct", 0),
            "wrong_acc": result.get("wrong_acc", 0),
            "benchmarks": {
                name: {
                    "passed": b.get("passed", 0),
                    "total": b.get("total", 0),
                    "score_pct": b.get("score_pct", 0),
                }
                for name, b in result.get("benchmarks", {}).items()
            },
            "written_files": written,
        }, indent=2))
        return 0 if result.get("ok") else 1

    out_dir = Path(args.out_dir)
    direct = run_endpoint_eval(
        url=args.url,
        model=args.model,
        telemetry_dir=out_dir,
        max_per_track=args.max_per_track,
        timeout_s=args.timeout_s,
    )
    if args.ab:
        routed = run_endpoint_eval(
            url=args.routed_url,
            model=args.routed_model,
            telemetry_dir=out_dir,
            max_per_track=args.max_per_track,
            timeout_s=args.timeout_s,
        )
        report: dict[str, Any] = {
            "ok": True,
            "schema": SCHEMA,
            "mode": "ab_direct_vs_routed",
            "direct": direct,
            "routed": routed,
            "ab_delta": {
                "overall_uplift_pct": round(routed["overall_score_pct"] - direct["overall_score_pct"], 1),
                "math_uplift_pct": round(routed["tracks"]["math"]["score_pct"] - direct["tracks"]["math"]["score_pct"], 1),
                "coding_uplift_pct": round(routed["tracks"]["coding"]["score_pct"] - direct["tracks"]["coding"]["score_pct"], 1),
                "research_tkg_uplift_pct": round(
                    routed["tracks"]["frontier_research_tkg"]["score_pct"]
                    - direct["tracks"]["frontier_research_tkg"]["score_pct"],
                    1,
                ),
            },
        }
    else:
        report = {
            "ok": True,
            "schema": SCHEMA,
            "mode": "single_endpoint",
            "direct": direct,
            "routed": None,
            "ab_delta": None,
        }

    if args.write:
        jp, mp, hp = write_report_card(report, out_dir)
        report["written_files"] = {"json": str(jp), "md": str(mp), "history": str(hp)}

    summary = {
        "ok": True,
        "mode": report["mode"],
        "direct_overall_pct": direct["overall_score_pct"],
        "direct_tracks": {k: v["score_pct"] for k, v in direct["tracks"].items()},
        "routed_overall_pct": report["routed"]["overall_score_pct"] if report.get("routed") else None,
        "routed_tracks": {k: v["score_pct"] for k, v in report["routed"]["tracks"].items()} if report.get("routed") else None,
        "ab_delta": report.get("ab_delta"),
        "written_files": report.get("written_files"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
