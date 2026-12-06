#!/usr/bin/env python3
"""Sacred, Immutable, Compiler-Graded CERE-Gold-100 Benchmark.

Provides an immutable, deterministic 100-task real-code benchmark spanning
5 verifiable engineering tracks (20 unique tasks per track = 100 total):

  1. `python_algorithms_and_edge_guards` (20 Python tasks, real `python3` execution)
  2. `rust_ownership_and_overflow_safety` (20 Rust tasks, real `rustc` compile + run)
  3. `formal_invariants_and_smt_logic` (20 formal/SMT/bitvector/invariant tasks, real `python3` + optional `z3`)
  4. `security_and_parser_hardening` (20 adversarial parser/path/injection/crypto tasks, real `python3`)
  5. `concurrency_and_systems_protocols` (20 lock-order/ring-buffer/cache/FSM/stability tasks, real `python3`)

Zero Substring Heuristics:
  Every task is graded by executing extracted candidate code in an isolated
  `tempfile.TemporaryDirectory()` subprocess with strict timeout (`<= 5.0s`)
  against >= 4 hidden edge-case and adversarial assertions.

Immutable SHA-256 Suite Seal & Reference Self-Check:
  Every task carries both a verified `reference_solution` and a deliberate
  `buggy_mutant`. `verify_gold_100_integrity()` executes all 100 reference
  solutions (100/100 MUST pass when `rustc` is available) and verifies all 100
  buggy mutants fail, emitting an immutable SHA-256 `gold_100_seal_digest`.

Strict Split-A / Split-B Training-Exclusion Guard:
  `assert_no_gold_leakage(train_prompts)` fails closed with `GoldLeakageError`
  if any training prompt matches an exact, normalized, task-ID, or high-n-gram
  fingerprint of any CERE-Gold-100 task.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA_GOLD_100_MANIFEST = "cere.intelligence.cere_gold_100_manifest/v1"
SCHEMA_GOLD_100_INTEGRITY = "cere.intelligence.cere_gold_100_integrity/v1"

GOLD_100_TRACKS: tuple[str, ...] = (
    "python_algorithms_and_edge_guards",
    "rust_ownership_and_overflow_safety",
    "formal_invariants_and_smt_logic",
    "security_and_parser_hardening",
    "concurrency_and_systems_protocols",
)

MAX_SUBPROCESS_TIMEOUT_SEC = 5.0

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)

_LANG_FENCE_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python", "py", "python3"),
    "rust": ("rust", "rs"),
}


class GoldLeakageError(ValueError):
    """Raised when a training prompt leaks a sacred CERE-Gold-100 benchmark task."""


def format_et(ts: dt.datetime | None = None) -> str:
    cur = ts.astimezone(ET_TZ) if ts is not None else dt.datetime.now(ET_TZ)
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def _normalize_prompt(text: str) -> str:
    lowered = text.lower()
    collapsed = re.sub(r"[^a-z0-9_]+", " ", lowered)
    return re.sub(r"\s+", " ", collapsed).strip()


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(_normalize_prompt(prompt).encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class GoldTask:
    """Single immutable compiler/subprocess-graded CERE-Gold-100 task."""

    task_id: str
    track: str
    language: str  # "python" | "rust"
    verifier_kind: str  # "python_subprocess" | "rustc_subprocess"
    title: str
    prompt: str
    test_harness: str
    reference_solution: str
    buggy_mutant: str
    difficulty: float
    prompt_sha256: str = ""

    def __post_init__(self) -> None:
        if self.track not in GOLD_100_TRACKS:
            raise ValueError(f"Unsupported track: {self.track!r}")
        if self.language not in ("python", "rust"):
            raise ValueError(f"Unsupported language: {self.language!r}")
        if self.verifier_kind not in ("python_subprocess", "rustc_subprocess"):
            raise ValueError(f"Unsupported verifier_kind: {self.verifier_kind!r}")
        if not self.prompt_sha256:
            object.__setattr__(self, "prompt_sha256", _prompt_sha256(self.prompt))


@dataclasses.dataclass
class GoldGradeResult:
    """Result of executing a candidate solution against a GoldTask harness."""

    task_id: str
    track: str
    language: str
    verifier_kind: str
    passed: bool
    status: str  # "passed" | "failed_runtime" | "failed_compile" | "timeout" | "empty_code" | "rustc_unavailable"
    latency_ms: float
    returncode: int | None = None
    error_summary: str = ""
    skipped: bool = False
    z3_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def find_rustc_binary() -> str | None:
    """Locate `rustc` on PATH or standard Cargo installation locations."""
    found = shutil.which("rustc")
    if found:
        return found
    candidates = [
        Path.home() / ".cargo" / "bin" / "rustc",
        Path("/root/.cargo/bin/rustc"),
        Path("/opt/lmbuild/cargo/bin/rustc"),
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _is_z3_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("z3") is not None
    except Exception:
        return False


def strip_thinking_trace(text: str) -> tuple[str, str]:
    """Strip `<think>...</think>` (including orphaned/unclosed tags) from model output."""
    if not text:
        return "", ""
    thought_parts: list[str] = []

    def _capture(match: re.Match[str]) -> str:
        inner = re.sub(r"^<think>", "", match.group(0), flags=re.IGNORECASE)
        inner = re.sub(r"</think>$", "", inner, flags=re.IGNORECASE)
        if inner.strip():
            thought_parts.append(inner.strip())
        return ""

    cleaned = _THINK_CLOSED_RE.sub(_capture, text)
    close_matches = list(_THINK_CLOSE_RE.finditer(cleaned))
    if close_matches:
        last_close = close_matches[-1]
        if cleaned[: last_close.start()].strip():
            thought_parts.append(cleaned[: last_close.start()].strip())
        cleaned = cleaned[last_close.end() :]
    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match:
        if cleaned[open_match.end() :].strip():
            thought_parts.append(cleaned[open_match.end() :].strip())
        cleaned = cleaned[: open_match.start()]
    return cleaned.strip(), "\n\n".join(thought_parts).strip()


_PY_TOP_LEVEL_RE = re.compile(
    r"^(?:def\s|async\s+def\s|class\s|import\s+\w|from\s+[\w.]+\s+import\b|@)", re.MULTILINE
)
_RUST_TOP_LEVEL_RE = re.compile(
    r"^(?:#!?\[|(?:pub(?:\([^)\n]*\))?\s+)?(?:"
    r"(?:async\s+|unsafe\s+|const\s+)*fn\s+\w|struct\s+\w|enum\s+\w|trait\s+\w[^\n]*\{|"
    r"impl\b[^\n]*\{\s*$|type\s+\w+[^\n]*=|const\s+\w+\s*:|static\s+(?:mut\s+)?\w+\s*:|"
    r"mod\s+\w+\s*[{;]|use\s+[^\n]*;\s*$))",
    re.MULTILINE,
)


def _strip_trailing_partial_fence(body: str) -> str:
    """Drop an incomplete closing fence (one or two stray backticks) at EOF."""
    return re.sub(r"[ \t]*`{1,2}\s*$", "", body).strip()


def _salvage_unfenced_code(text: str, lang_norm: str) -> str:
    """Strip leading reasoning prose from UNFENCED model text, keeping bare code untouched."""
    stripped = text.strip()
    if not stripped:
        return ""
    if lang_norm in ("python", "py", "python3"):
        try:
            ast.parse(stripped)
            return stripped
        except (SyntaxError, ValueError):
            pass
        starts = [m.start() for m in _PY_TOP_LEVEL_RE.finditer(stripped)]
        if not starts:
            return stripped
        if starts[0] == 0:
            return stripped  # bare code (valid or not) starting with a code token
        for st in starts:
            suffix = stripped[st:].strip()
            try:
                ast.parse(suffix)
                return suffix
            except (SyntaxError, ValueError):
                continue
        return stripped[starts[0] :].strip()
    if lang_norm in ("rust", "rs"):
        m = _RUST_TOP_LEVEL_RE.search(stripped)
        if m is None or m.start() == 0:
            return stripped
        return stripped[m.start() :].strip()
    return stripped


def extract_code_from_response(raw_response: str | dict[str, Any] | None, language: str) -> str:
    """Extract executable code from raw model text or OpenAI assistant message dict."""
    if raw_response is None:
        return ""
    if isinstance(raw_response, dict):
        raw_content = str(raw_response.get("content") or "")
        raw_reasoning = str(raw_response.get("reasoning_content") or raw_response.get("reasoning") or "")
    else:
        raw_content = str(raw_response)
        raw_reasoning = ""

    cleaned, inline_think = strip_thinking_trace(raw_content)

    def _extract_from(text: str, *, strict_marker: bool) -> str:
        if not text:
            return ""
        lang_norm = language.strip().lower()
        aliases = _LANG_FENCE_ALIASES.get(lang_norm, (lang_norm,))
        alias_alt = "|".join(re.escape(a) for a in aliases if a)
        # 1. last CLOSED language-matching fence
        if alias_alt:
            pat = re.compile(rf"```(?:{alias_alt})[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
            hits = [m.group(1).strip() for m in pat.finditer(text) if m.group(1).strip()]
            if hits:
                return hits[-1]
            # 2. last UNCLOSED language-matching fence (an earlier closed ```text``` / ```json```
            #    snippet in reasoning prose must not shadow the unclosed solution block)
            open_pat = re.compile(rf"```(?:{alias_alt})[ \t]*\r?\n", re.IGNORECASE)
            for m in reversed(list(open_pat.finditer(text))):
                rest = text[m.end() :]
                if "```" in rest:
                    continue
                body = _strip_trailing_partial_fence(rest)
                if body:
                    return body
        # 3. last CLOSED generic fence
        any_pat = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
        any_hits = [m.group(1).strip() for m in any_pat.finditer(text) if m.group(1).strip()]
        if any_hits:
            return any_hits[-1]
        # 4. last UNCLOSED generic fence (LAST opening fence)
        generic_opens = list(re.finditer(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n", text))
        if generic_opens:
            body = _strip_trailing_partial_fence(text[generic_opens[-1].end() :])
            if body:
                return body
        # 5. unfenced text
        if not strict_marker:
            return _salvage_unfenced_code(text, lang_norm)
        markers = ("pub fn ", "fn ", "use ") if lang_norm == "rust" else ("def ", "class ", "import ", "from ")
        for mk in markers:
            idx = text.rfind(mk)
            if idx >= 0:
                return text[idx:].strip()
        return ""

    if cleaned:
        code = _extract_from(cleaned, strict_marker=False)
        if code:
            return code
    fallback = "\n\n".join(p for p in (raw_reasoning.strip(), inline_think) if p).strip()
    if fallback:
        return _extract_from(fallback, strict_marker=True)
    return ""


def _strip_rust_main_if_present(code: str) -> str:
    """If candidate Rust code mistakenly included an empty/sample `fn main()`, avoid duplicate main collision."""
    # Only strip if candidate defines `fn main(` and our test harness also provides `fn main()`.
    return re.sub(r"\n?fn\s+main\s*\(\s*\)\s*\{[^{}]*\}\s*$", "", code.strip(), flags=re.DOTALL)


def grade_gold_task(
    task: GoldTask,
    candidate_code: str,
    *,
    timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
    rustc_bin: str | None = None,
) -> GoldGradeResult:
    """Grade `candidate_code` against `task` via isolated subprocess execution (`<= 5.0s`).

    Zero substring heuristics: every verdict comes from actual compilation and/or
    subprocess execution of the hidden adversarial test harness.
    """
    eff_timeout = max(0.5, min(float(timeout_sec), MAX_SUBPROCESS_TIMEOUT_SEC))
    t0 = time.monotonic()
    z3_avail = _is_z3_available() if task.track == "formal_invariants_and_smt_logic" else False

    code = extract_code_from_response(candidate_code, task.language)
    if not code.strip():
        return GoldGradeResult(
            task_id=task.task_id,
            track=task.track,
            language=task.language,
            verifier_kind=task.verifier_kind,
            passed=False,
            status="empty_code",
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            error_summary="empty_candidate_code",
            z3_available=z3_avail,
        )

    if task.verifier_kind == "python_subprocess":
        with tempfile.TemporaryDirectory(prefix=f"cere_gold_{task.task_id}_") as tmp_dir:
            script_path = Path(tmp_dir) / "solution_and_tests.py"
            combined = (
                "from __future__ import annotations\n"
                + code
                + "\n\n# --- CERE-GOLD-100 HIDDEN HARNESS ---\n"
                + task.test_harness
                + "\n"
            )
            script_path.write_text(combined, encoding="utf-8")
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "TMPDIR": tmp_dir,
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    cwd=tmp_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=False,
                    status="timeout",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    error_summary=f"timeout_after_{eff_timeout:.1f}s",
                    z3_available=z3_avail,
                )
            lat_ms = round((time.monotonic() - t0) * 1000.0, 3)
            if proc.returncode == 0:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=True,
                    status="passed",
                    latency_ms=lat_ms,
                    returncode=0,
                    z3_available=z3_avail,
                )
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return GoldGradeResult(
                task_id=task.task_id,
                track=task.track,
                language=task.language,
                verifier_kind=task.verifier_kind,
                passed=False,
                status="failed_runtime",
                latency_ms=lat_ms,
                returncode=proc.returncode,
                error_summary=err[-400:],
                z3_available=z3_avail,
            )

    if task.verifier_kind == "rustc_subprocess":
        compiler = rustc_bin if rustc_bin is not None else find_rustc_binary()
        if not compiler or not Path(compiler).is_file():
            return GoldGradeResult(
                task_id=task.task_id,
                track=task.track,
                language=task.language,
                verifier_kind=task.verifier_kind,
                passed=False,
                status="rustc_unavailable",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                error_summary="rustc_not_found_in_path",
                skipped=True,
            )
        with tempfile.TemporaryDirectory(prefix=f"cere_gold_{task.task_id}_") as tmp_dir:
            src_path = Path(tmp_dir) / "main.rs"
            bin_path = Path(tmp_dir) / "test_bin"
            cleaned_rs = _strip_rust_main_if_present(code)
            src_path.write_text(
                cleaned_rs + "\n\n// --- CERE-GOLD-100 HIDDEN HARNESS ---\n" + task.test_harness + "\n",
                encoding="utf-8",
            )
            try:
                comp = subprocess.run(
                    [compiler, "--edition=2021", "-C", "opt-level=0", str(src_path), "-o", str(bin_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=False,
                    status="timeout",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    error_summary=f"rustc_compile_timeout_{eff_timeout:.1f}s",
                )
            if comp.returncode != 0:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=False,
                    status="failed_compile",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    returncode=comp.returncode,
                    error_summary=(comp.stderr or comp.stdout).strip()[-400:],
                )
            try:
                run = subprocess.run(
                    [str(bin_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=False,
                    status="timeout",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    error_summary=f"rust_run_timeout_{eff_timeout:.1f}s",
                )
            lat_ms = round((time.monotonic() - t0) * 1000.0, 3)
            if run.returncode == 0:
                return GoldGradeResult(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    verifier_kind=task.verifier_kind,
                    passed=True,
                    status="passed",
                    latency_ms=lat_ms,
                    returncode=0,
                )
            return GoldGradeResult(
                task_id=task.task_id,
                track=task.track,
                language=task.language,
                verifier_kind=task.verifier_kind,
                passed=False,
                status="failed_runtime",
                latency_ms=lat_ms,
                returncode=run.returncode,
                error_summary=(run.stderr or run.stdout or f"exit={run.returncode}").strip()[-400:],
            )

    raise ValueError(f"Unsupported verifier_kind: {task.verifier_kind!r}")


# ===========================================================================
# Track 1: python_algorithms_and_edge_guards (20 real Python tasks)
# ===========================================================================

def _track1_python_algorithms() -> list[GoldTask]:
    t = "python_algorithms_and_edge_guards"
    return [
        GoldTask(
            task_id="gold_py_01",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Merge overlapping and touching closed intervals",
            prompt=(
                "Write `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                "that returns sorted, non-overlapping merged closed intervals. Touching intervals "
                "like `(1, 3)` and `(3, 5)` MUST merge into `(1, 5)`. Empty input returns `[]`. "
                "Raise `ValueError` if any interval has `start > end`."
            ),
            test_harness="""
assert merge_intervals([]) == []
assert merge_intervals([(5, 7), (1, 3), (3, 4)]) == [(1, 4), (5, 7)]
assert merge_intervals([(-10, -2), (-5, 0), (0, 2), (10, 10)]) == [(-10, 2), (10, 10)]
assert merge_intervals([(1, 10), (2, 3), (4, 8)]) == [(1, 10)]
try:
    merge_intervals([(5, 2)])
    assert False, "expected ValueError"
except ValueError:
    pass
""",
            reference_solution="""
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    for s, e in intervals:
        if s > e:
            raise ValueError(f"invalid interval {(s, e)}")
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    out = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = out[-1]
        if s <= pe:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out
""",
            buggy_mutant="""
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    out = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = out[-1]
        if s < pe:  # BUG: misses touching intervals & skips start>end validation
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_py_02",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Lower-bound binary search with duplicate elements",
            prompt=(
                "Write `binary_search_first_ge(arr: list[int], target: int) -> int` returning "
                "the smallest index `i` such that `arr[i] >= target`, or `len(arr)` if all elements "
                "are strictly less than `target`. Must handle empty lists and duplicates in O(log n)."
            ),
            test_harness="""
assert binary_search_first_ge([], 5) == 0
assert binary_search_first_ge([1, 2, 2, 2, 5], 2) == 1
assert binary_search_first_ge([1, 2, 2, 2, 5], 0) == 0
assert binary_search_first_ge([1, 2, 2, 2, 5], 6) == 5
assert binary_search_first_ge([-10, -5, -5, 0], -5) == 1
""",
            reference_solution="""
def binary_search_first_ge(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
            buggy_mutant="""
def binary_search_first_ge(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid  # BUG: returns arbitrary duplicate index, not first
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return lo
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_py_03",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Longest substring without repeating characters",
            prompt=(
                "Write `longest_unique_substring_len(s: str) -> int` returning the length of "
                "the longest substring of `s` with all unique characters. Must handle empty "
                "strings, single characters, repeated characters, and overlapping back-jumps like `'abba'`."
            ),
            test_harness="""
assert longest_unique_substring_len("") == 0
assert longest_unique_substring_len("aaaa") == 1
assert longest_unique_substring_len("abba") == 2
assert longest_unique_substring_len("abcabcbb") == 3
assert longest_unique_substring_len("pwwkew") == 3
assert longest_unique_substring_len("tmmzuxt") == 5
""",
            reference_solution="""
def longest_unique_substring_len(s: str) -> int:
    last_seen: dict[str, int] = {}
    left = 0
    best = 0
    for right, ch in enumerate(s):
        if ch in last_seen and last_seen[ch] >= left:
            left = last_seen[ch] + 1
        last_seen[ch] = right
        best = max(best, right - left + 1)
    return best
""",
            buggy_mutant="""
def longest_unique_substring_len(s: str) -> int:
    last_seen: dict[str, int] = {}
    left = 0
    best = 0
    for right, ch in enumerate(s):
        if ch in last_seen:
            left = last_seen[ch] + 1  # BUG: left moves backward on 'abba'
        last_seen[ch] = right
        best = max(best, right - left + 1)
    return best
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_py_04",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Lexicographically smallest Kahn topological sort with cycle guard",
            prompt=(
                "Write `topological_sort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None` "
                "over nodes `0..num_nodes-1` with directed edges `(u, v)` meaning `u` precedes `v`. "
                "Return the lexicographically smallest valid topological ordering using a min-heap, "
                "deduplicating parallel edges. Return `None` if a cycle exists. Raise `ValueError` for "
                "negative `num_nodes` or out-of-range endpoints."
            ),
            test_harness="""
assert topological_sort_kahn(0, []) == []
assert topological_sort_kahn(4, [(2, 3), (0, 3), (0, 3), (1, 2)]) == [0, 1, 2, 3]
assert topological_sort_kahn(3, [(0, 1), (1, 2), (2, 0)]) is None
assert topological_sort_kahn(2, [(0, 0)]) is None
try:
    topological_sort_kahn(2, [(0, 5)])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import heapq

def topological_sort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None:
    if num_nodes < 0:
        raise ValueError("num_nodes must be >= 0")
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    indeg = [0] * num_nodes
    seen: set[tuple[int, int]] = set()
    for u, v in edges:
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"edge out of range: {(u, v)}")
        if (u, v) in seen:
            continue
        seen.add((u, v))
        adj[u].append(v)
        indeg[v] += 1
    heap = [i for i in range(num_nodes) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    return order if len(order) == num_nodes else None
""",
            buggy_mutant="""
def topological_sort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None:
    adj = [[] for _ in range(num_nodes)]
    indeg = [0] * num_nodes
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = [i for i in range(num_nodes) if indeg[i] == 0]
    order = []
    while q:
        u = q.pop()  # BUG: LIFO stack breaks lexicographic order & skips validation
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == num_nodes else None
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_py_05",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Dijkstra shortest paths with non-negative weight guard",
            prompt=(
                "Write `dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int | None]` "
                "computing shortest path distances from `src` to all nodes `0..n-1` on a directed weighted graph. "
                "Unreachable nodes map to `None`. Handle zero-weight and parallel edges. Raise `ValueError` "
                "if any edge weight is negative or any node index is out of bounds."
            ),
            test_harness="""
assert dijkstra_shortest_paths(1, [], 0) == [0]
assert dijkstra_shortest_paths(4, [(0, 1, 5), (0, 1, 2), (1, 2, 0), (2, 3, 3)], 0) == [0, 2, 2, 5]
assert dijkstra_shortest_paths(3, [(0, 1, 4)], 0) == [0, 4, None]
try:
    dijkstra_shortest_paths(2, [(0, 1, -1)], 0)
    assert False
except ValueError:
    pass
try:
    dijkstra_shortest_paths(2, [], 2)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import heapq

def dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int | None]:
    if n <= 0 or not (0 <= src < n):
        raise ValueError("invalid n or src")
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("node out of range")
        if w < 0:
            raise ValueError("negative weight not allowed")
        adj[u].append((v, w))
    dist: list[int | None] = [None] * n
    dist[src] = 0
    pq: list[tuple[int, int]] = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if dist[u] is not None and d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if dist[v] is None or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
""",
            buggy_mutant="""
import heapq

def dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int | None]:
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))  # BUG: allows negative weights and out-of-range
    dist = [None] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        for v, w in adj[u]:
            if dist[v] is None or d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (d + w, v))
    return dist
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_py_06",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Levenshtein edit distance",
            prompt=(
                "Write `edit_distance(a: str, b: str) -> int` computing the minimum number of "
                "single-character insertions, deletions, or substitutions to transform `a` into `b`."
            ),
            test_harness="""
assert edit_distance("", "") == 0
assert edit_distance("abc", "") == 3
assert edit_distance("", "xyz") == 3
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("intention", "execution") == 5
assert edit_distance("same", "same") == 0
""",
            reference_solution="""
def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]
""",
            buggy_mutant="""
def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 2  # BUG: substitution cost 2 instead of 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_py_07",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Kadane maximum non-empty subarray sum",
            prompt=(
                "Write `max_subarray_sum(nums: list[int]) -> int` returning the maximum sum of "
                "any contiguous NON-EMPTY subarray of `nums`. Must work when all numbers are negative! "
                "Raise `ValueError` if `nums` is empty."
            ),
            test_harness="""
assert max_subarray_sum([-5, -2, -8, -3]) == -2
assert max_subarray_sum([42]) == 42
assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
assert max_subarray_sum([0, 0, -1, 0]) == 0
try:
    max_subarray_sum([])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def max_subarray_sum(nums: list[int]) -> int:
    if not nums:
        raise ValueError("nums must be non-empty")
    cur = best = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
""",
            buggy_mutant="""
def max_subarray_sum(nums: list[int]) -> int:
    cur = best = 0  # BUG: returns 0 on all-negative input & doesn't raise on empty
    for x in nums:
        cur = max(0, cur + x)
        best = max(best, cur)
    return best
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_py_08",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Lossless escaped Run-Length Encoding codec",
            prompt=(
                "Implement `rle_encode(s: str) -> str` and `rle_decode(encoded: str) -> str` as a "
                "lossless round-trip run-length codec that safely handles arbitrary strings INCLUDING "
                "digits (`'0'-'9'`), backslashes, newlines, and empty strings. `rle_decode(rle_encode(s)) == s` "
                "must hold for every string, and repeated runs of length >= 5 must compress strictly shorter "
                "than `len(s)`. Raise `ValueError` in `rle_decode` on malformed input."
            ),
            test_harness="""
for sample in ["", "a", "aaaaaaa", "11111222223", "\\\\\\\\\\\\", "a1b2c3\\\\000000\\n\\n\\n\\n\\n"]:
    enc = rle_encode(sample)
    assert rle_decode(enc) == sample, f"roundtrip failed for {sample!r}"
assert len(rle_encode("x" * 20)) < 10
try:
    rle_decode("abc")
    assert False, "expected ValueError on malformed RLE"
except ValueError:
    pass
""",
            reference_solution=r"""
def rle_encode(s: str) -> str:
    if not s:
        return ""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        j = i + 1
        while j < n and s[j] == ch:
            j += 1
        count = j - i
        escaped = "\\" + ch if ch in ("\\", ":") or ch.isdigit() else ch
        out.append(f"{count}:{escaped}")
        i = j
    return "".join(out)

def rle_decode(encoded: str) -> str:
    if encoded == "":
        return ""
    out: list[str] = []
    i = 0
    n = len(encoded)
    while i < n:
        j = i
        while j < n and encoded[j].isdigit():
            j += 1
        if j == i or j >= n or encoded[j] != ":":
            raise ValueError("malformed RLE count")
        count = int(encoded[i:j])
        if count <= 0:
            raise ValueError("non-positive count")
        k = j + 1
        if k >= n:
            raise ValueError("truncated RLE char")
        if encoded[k] == "\\":
            k += 1
            if k >= n:
                raise ValueError("truncated RLE escape")
        ch = encoded[k]
        out.append(ch * count)
        i = k + 1
    return "".join(out)
""",
            buggy_mutant="""
def rle_encode(s: str) -> str:
    if not s:
        return ""
    out = []
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{j - i}{s[i]}")  # BUG: ambiguous on digit chars!
        i = j
    return "".join(out)

def rle_decode(encoded: str) -> str:
    out = []
    i = 0
    while i < len(encoded):
        j = i
        while j < len(encoded) and encoded[j].isdigit():
            j += 1
        if j == i or j >= len(encoded):
            raise ValueError("bad")
        out.append(encoded[j] * int(encoded[i:j]))
        i = j + 1
    return "".join(out)
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_py_09",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Reverse Polish Notation evaluator with trunc-toward-zero division",
            prompt=(
                "Write `eval_rpn(tokens: list[str]) -> int` evaluating integer RPN expressions "
                "with operators `+`, `-`, `*`, `/`. Integer division MUST truncate toward zero "
                "(so `-7 / 2 == -3`, NOT Python's floor `-4`). Raise `ZeroDivisionError` on "
                "division by zero, and `ValueError` on empty input, invalid tokens, or stack underflow/leftover."
            ),
            test_harness="""
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["-7", "2", "/"]) == -3
assert eval_rpn(["7", "-2", "/"]) == -3
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
try:
    eval_rpn(["4", "0", "/"])
    assert False
except ZeroDivisionError:
    pass
try:
    eval_rpn(["1", "2"])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def eval_rpn(tokens: list[str]) -> int:
    if not tokens:
        raise ValueError("empty expression")
    stack: list[int] = []
    for tok in tokens:
        if tok in {"+", "-", "*", "/"}:
            if len(stack) < 2:
                raise ValueError("stack underflow")
            b = stack.pop()
            a = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
                if b == 0:
                    raise ZeroDivisionError("division by zero")
                stack.append(int(a / b))
        else:
            try:
                stack.append(int(tok))
            except ValueError as exc:
                raise ValueError(f"invalid token: {tok!r}") from exc
    if len(stack) != 1:
        raise ValueError("leftover operands on stack")
    return stack[0]
""",
            buggy_mutant="""
def eval_rpn(tokens: list[str]) -> int:
    stack = []
    for tok in tokens:
        if tok in {"+", "-", "*", "/"}:
            b, a = stack.pop(), stack.pop()
            if tok == "/":
                stack.append(a // b)  # BUG: Python floor division gives -4 for -7 // 2!
            elif tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            else:
                stack.append(a * b)
        else:
            stack.append(int(tok))
    return stack[-1]
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_py_10",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Non-mutating K-th largest element selector",
            prompt=(
                "Write `find_kth_largest(nums: list[int], k: int) -> int` returning the `k`-th "
                "largest element (1-indexed, counting duplicates) WITHOUT mutating `nums`. "
                "Raise `ValueError` if `k < 1` or `k > len(nums)`."
            ),
            test_harness="""
orig = [3, 2, 3, 1, 2, 4, 5, 5, 6]
assert find_kth_largest(orig, 4) == 4
assert orig == [3, 2, 3, 1, 2, 4, 5, 5, 6]
assert find_kth_largest([-10, -2, -30], 1) == -2
assert find_kth_largest([-10, -2, -30], 3) == -30
for bad_k in (0, -1, 4):
    try:
        find_kth_largest([1, 2, 3], bad_k)
        assert False
    except ValueError:
        pass
""",
            reference_solution="""
import heapq

def find_kth_largest(nums: list[int], k: int) -> int:
    if k < 1 or k > len(nums):
        raise ValueError("k out of range")
    return heapq.nlargest(k, nums)[-1]
""",
            buggy_mutant="""
def find_kth_largest(nums: list[int], k: int) -> int:
    nums.sort(reverse=True)  # BUG: mutates input & misses k validation
    return nums[k - 1]
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_py_11",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Minimum coin change DP with edge guards",
            prompt=(
                "Write `coin_change_min(coins: list[int], amount: int) -> int` returning the minimum "
                "number of coins needed to make `amount`, or `-1` if impossible. `amount == 0` returns `0`. "
                "Ignore any coin denomination `<= 0`. Raise `ValueError` if `amount < 0`."
            ),
            test_harness="""
assert coin_change_min([1, 2, 5], 11) == 3
assert coin_change_min([2], 3) == -1
assert coin_change_min([0, -5, 3, 4], 6) == 2
assert coin_change_min([], 0) == 0
assert coin_change_min([], 5) == -1
try:
    coin_change_min([1, 2], -1)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def coin_change_min(coins: list[int], amount: int) -> int:
    if amount < 0:
        raise ValueError("amount must be >= 0")
    if amount == 0:
        return 0
    valid = sorted({c for c in coins if c > 0})
    if not valid:
        return -1
    inf = amount + 1
    dp = [inf] * (amount + 1)
    dp[0] = 0
    for c in valid:
        for a in range(c, amount + 1):
            if dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return -1 if dp[amount] == inf else dp[amount]
""",
            buggy_mutant="""
def coin_change_min(coins: list[int], amount: int) -> int:
    # BUG: greedy fails on [1, 3, 4] for amount=6 (picks 4+1+1=3 instead of 3+3=2)
    rem = amount
    cnt = 0
    for c in sorted(coins, reverse=True):
        if c > 0:
            take = rem // c
            cnt += take
            rem -= take * c
    return cnt if rem == 0 else -1
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_py_12",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict nested bracket validator ignoring string literals",
            prompt=(
                "Write `is_valid_brackets(s: str) -> bool` checking whether `()`, `[]`, `{}` are "
                "properly balanced and nested in `s`, while ignoring any brackets appearing inside "
                "double-quoted strings `\"...\"` (supporting `\\\"` and `\\\\` escapes). Unclosed "
                "double quotes return `False`."
            ),
            test_harness=r"""
assert is_valid_brackets("") is True
assert is_valid_brackets("([{}])") is True
assert is_valid_brackets('fn("([unbalanced")') is True
assert is_valid_brackets('fn("escaped \\" [still string")') is True
assert is_valid_brackets('fn("unclosed)') is False
assert is_valid_brackets("([)]") is False
""",
            reference_solution=r"""
def is_valid_brackets(s: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in s:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not in_str and not stack
""",
            buggy_mutant="""
def is_valid_brackets(s: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:  # BUG: does not ignore brackets inside string literals
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return not stack
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_py_13",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Trie prefix frequency counter",
            prompt=(
                "Write `trie_prefix_counts(words: list[str], prefixes: list[str]) -> list[int]` "
                "returning for each prefix in `prefixes` how many entries in `words` (counting "
                "duplicates!) start with that prefix. Empty prefix `''` matches all words."
            ),
            test_harness="""
assert trie_prefix_counts(["app", "apple", "apple", "bat"], ["app", "apple", "b", "c", ""]) == [3, 2, 1, 0, 4]
assert trie_prefix_counts([], ["a", ""]) == [0, 0]
assert trie_prefix_counts(["a", "ab", "abc"], ["abcd", "ab", "a"]) == [0, 2, 3]
assert trie_prefix_counts(["", "a"], [""]) == [2]
""",
            reference_solution="""
def trie_prefix_counts(words: list[str], prefixes: list[str]) -> list[int]:
    root: dict[str, Any] = {"#": 0}
    for w in words:
        node = root
        node["#"] += 1
        for ch in w:
            nxt = node.get(ch)
            if nxt is None:
                nxt = {"#": 0}
                node[ch] = nxt
            node = nxt
            node["#"] += 1
    res: list[int] = []
    for p in prefixes:
        node = root
        ok = True
        for ch in p:
            nxt = node.get(ch)
            if nxt is None:
                ok = False
                break
            node = nxt
        res.append(node["#"] if ok else 0)
    return res
""",
            buggy_mutant="""
def trie_prefix_counts(words: list[str], prefixes: list[str]) -> list[int]:
    uniq = set(words)  # BUG: deduplicates words, undercounting duplicates
    return [sum(1 for w in uniq if w.startswith(p)) for p in prefixes]
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_py_14",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Disjoint-set connected components counter",
            prompt=(
                "Write `union_find_components(n: int, edges: list[tuple[int, int]]) -> int` returning "
                "the number of connected components in an undirected graph with `n` vertices `0..n-1`. "
                "Handle `n == 0`, self-loops, and duplicate edges. Raise `ValueError` for `n < 0` or "
                "out-of-range edge endpoints."
            ),
            test_harness="""
assert union_find_components(0, []) == 0
assert union_find_components(5, [(0, 1), (1, 2), (2, 0), (3, 3)]) == 3
assert union_find_components(4, [(0, 1), (2, 3), (1, 2), (0, 3)]) == 1
try:
    union_find_components(3, [(0, 3)])
    assert False
except ValueError:
    pass
try:
    union_find_components(-1, [])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:
    if n < 0:
        raise ValueError("n must be >= 0")
    parent = list(range(n))
    rank = [0] * n
    comps = n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge out of bounds: {(u, v)}")
        ru, rv = find(u), find(v)
        if ru != rv:
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            if rank[ru] == rank[rv]:
                rank[ru] += 1
            comps -= 1
    return comps
""",
            buggy_mutant="""
def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:
    # BUG: assumes every edge reduces components by 1 (breaks on cycles/self-loops)
    return max(0, n - len(edges))
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_py_15",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Rectangular matrix spiral traversal with ragged guard",
            prompt=(
                "Write `matrix_spiral_order(matrix: list[list[int]]) -> list[int]` returning all "
                "elements of a rectangular matrix in clockwise spiral order. Empty matrix or `[[]]` "
                "returns `[]`. Raise `ValueError` if rows have unequal lengths (ragged matrix)."
            ),
            test_harness="""
assert matrix_spiral_order([]) == []
assert matrix_spiral_order([[]]) == []
assert matrix_spiral_order([[1, 2, 3, 4]]) == [1, 2, 3, 4]
assert matrix_spiral_order([[1], [2], [3]]) == [1, 2, 3]
assert matrix_spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert matrix_spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
try:
    matrix_spiral_order([[1, 2], [3]])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def matrix_spiral_order(matrix: list[list[int]]) -> list[int]:
    if not matrix:
        return []
    cols = len(matrix[0])
    for row in matrix:
        if len(row) != cols:
            raise ValueError("ragged matrix")
    if cols == 0:
        return []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, cols - 1
    out: list[int] = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1):
            out.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                out.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                out.append(matrix[r][left])
            left += 1
    return out
""",
            buggy_mutant="""
def matrix_spiral_order(matrix: list[list[int]]) -> list[int]:
    if not matrix or not matrix[0]:
        return []
    top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    out = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1):
            out.append(matrix[r][right])
        right -= 1
        for c in range(right, left - 1, -1):  # BUG: duplicates single-row matrices!
            out.append(matrix[bottom][c])
        bottom -= 1
        for r in range(bottom, top - 1, -1):
            out.append(matrix[r][left])
        left += 1
    return out
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_py_16",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Monotonic-deque sliding window maximum",
            prompt=(
                "Write `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the "
                "maximum of every contiguous window of size `k` in O(n) time. If `nums` is empty "
                "and `k > 0`, return `[]`; if `k <= 0` or (`nums` is non-empty and `k > len(nums)`), "
                "raise `ValueError`."
            ),
            test_harness="""
assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert sliding_window_max([9, 8, 7, 6], 1) == [9, 8, 7, 6]
assert sliding_window_max([], 3) == []
assert sliding_window_max([-5, -2, -10, -1], 2) == [-2, -2, -1]
try:
    sliding_window_max([1, 2], 0)
    assert False
except ValueError:
    pass
try:
    sliding_window_max([1, 2], 3)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
from collections import deque

def sliding_window_max(nums: list[int], k: int) -> list[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    if not nums:
        return []
    if k > len(nums):
        raise ValueError("k exceeds len(nums)")
    dq: deque[int] = deque()
    out: list[int] = []
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
""",
            buggy_mutant="""
def sliding_window_max(nums: list[int], k: int) -> list[int]:
    # BUG: forgets validation and off-by-one window slice
    return [max(nums[i : i + k]) for i in range(len(nums) - k)]
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_py_17",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="SemVer parser and precedence comparator",
            prompt=(
                "Write `parse_semver_sort(versions: list[str]) -> list[str]` sorting SemVer strings "
                "`MAJOR.MINOR.PATCH` with optional `-PRERELEASE` in ascending SemVer 2.0 precedence "
                "(numeric comparison on major/minor/patch; a normal release `1.0.0` sorts AFTER a "
                "pre-release `1.0.0-alpha.1`; numeric pre-release identifiers compare numerically and "
                "have lower precedence than non-numeric identifiers). Raise `ValueError` on invalid versions."
            ),
            test_harness="""
assert parse_semver_sort(["1.10.0", "1.2.0", "1.0.0", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-alpha.1"]) == [
    "1.0.0-alpha.1", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0", "1.2.0", "1.10.0"
]
assert parse_semver_sort(["2.0.0-beta", "2.0.0-1", "2.0.0"]) == ["2.0.0-1", "2.0.0-beta", "2.0.0"]
assert parse_semver_sort([]) == []
for bad in ["1.2", "01.2.3", "1.2.3-", "v1.2.3"]:
    try:
        parse_semver_sort([bad])
        assert False, f"expected ValueError for {bad}"
    except ValueError:
        pass
""",
            reference_solution="""
import re

_SEMVER_RE = re.compile(r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?$")

def parse_semver_sort(versions: list[str]) -> list[str]:
    def key_fn(v: str) -> tuple:
        m = _SEMVER_RE.match(v)
        if not m:
            raise ValueError(f"invalid semver: {v!r}")
        maj, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
        pre = m.group(4)
        if pre is None:
            return (maj, minor, patch, 1, ())
        parts = []
        for ident in pre.split("."):
            if ident.isdigit():
                if len(ident) > 1 and ident.startswith("0"):
                    raise ValueError(f"leading zero in numeric prerelease: {v!r}")
                parts.append((0, int(ident), ""))
            else:
                parts.append((1, 0, ident))
        return (maj, minor, patch, 0, tuple(parts))

    return sorted(versions, key=key_fn)
""",
            buggy_mutant="""
def parse_semver_sort(versions: list[str]) -> list[str]:
    # BUG: lexicographic sort puts 1.10.0 before 1.2.0 and 1.0.0 before 1.0.0-alpha.1
    return sorted(versions)
""",
            difficulty=0.70,
        ),
        GoldTask(
            task_id="gold_py_18",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Closed interval set intersection",
            prompt=(
                "Write `interval_intersection(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                "computing the sorted, merged intersection of two possibly unsorted lists of closed intervals. "
                "Single-point touching intersections like `(2, 2)` MUST be included."
            ),
            test_harness="""
assert interval_intersection([(0, 2), (5, 10), (13, 23)], [(1, 5), (8, 12), (15, 24)]) == [(1, 2), (5, 5), (8, 10), (15, 23)]
assert interval_intersection([(10, 20), (0, 5)], [(3, 12)]) == [(3, 5), (10, 12)]
assert interval_intersection([], [(1, 2)]) == []
assert interval_intersection([(1, 3), (2, 6)], [(0, 10)]) == [(1, 6)]
""",
            reference_solution="""
def interval_intersection(
    a: list[tuple[int, int]], b: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    def _merge(xs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not xs:
            return []
        ordered = sorted(xs)
        out = [ordered[0]]
        for s, e in ordered[1:]:
            if s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    ma, mb = _merge(a), _merge(b)
    i = j = 0
    res: list[tuple[int, int]] = []
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if lo <= hi:
            res.append((lo, hi))
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return res
""",
            buggy_mutant="""
def interval_intersection(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    res = []
    for s1, e1 in a:
        for s2, e2 in b:
            lo, hi = max(s1, s2), min(e1, e2)
            if lo < hi:  # BUG: drops single-point intersections & duplicates unmerged overlaps
                res.append((lo, hi))
    return sorted(res)
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_py_19",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="LRU cache operations trace",
            prompt=(
                "Write `lru_eviction_trace(capacity: int, ops: list[tuple]) -> list[int | None]` "
                "simulating an LRU cache with `('put', key, val)` and `('get', key)` operations. "
                "Return a list containing the result of each `'get'` (`val` or `-1` on miss). "
                "Capacity `<= 0` stores nothing (every `get` returns `-1`). Updating an existing "
                "key via `put` refreshes its recency without evicting another key."
            ),
            test_harness="""
assert lru_eviction_trace(2, [("put", 1, 10), ("put", 2, 20), ("get", 1), ("put", 3, 30), ("get", 2), ("put", 1, 15), ("put", 4, 40), ("get", 3), ("get", 1), ("get", 4)]) == [10, -1, -1, 15, 40]
assert lru_eviction_trace(0, [("put", 1, 1), ("get", 1)]) == [-1]
assert lru_eviction_trace(1, [("put", 1, 1), ("put", 1, 2), ("get", 1), ("put", 2, 3), ("get", 1), ("get", 2)]) == [2, -1, 3]
assert lru_eviction_trace(2, []) == []
""",
            reference_solution="""
from collections import OrderedDict

def lru_eviction_trace(capacity: int, ops: list[tuple]) -> list[int | None]:
    cache: OrderedDict[int, int] = OrderedDict()
    out: list[int | None] = []
    for op in ops:
        kind = op[0]
        if kind == "get":
            k = op[1]
            if k in cache:
                cache.move_to_end(k)
                out.append(cache[k])
            else:
                out.append(-1)
        elif kind == "put":
            if capacity <= 0:
                continue
            k, v = op[1], op[2]
            if k in cache:
                cache.move_to_end(k)
                cache[k] = v
            else:
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[k] = v
    return out
""",
            buggy_mutant="""
from collections import OrderedDict

def lru_eviction_trace(capacity: int, ops: list[tuple]) -> list[int | None]:
    cache: OrderedDict[int, int] = OrderedDict()
    out = []
    for op in ops:
        if op[0] == "get":
            out.append(cache.get(op[1], -1))  # BUG: get does not refresh recency!
        elif op[0] == "put" and capacity > 0:
            if len(cache) >= capacity and op[1] not in cache:
                cache.popitem(last=False)
            cache[op[1]] = op[2]
    return out
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_py_20",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="K-way merge of sorted integer lists",
            prompt=(
                "Write `k_way_merge_sorted(lists: list[list[int]]) -> list[int]` merging `k` sorted "
                "non-decreasing lists into a single sorted list using a min-heap. Handle empty outer "
                "list, empty inner lists, negative numbers, and duplicates. Raise `ValueError` if "
                "any input list is not sorted in non-decreasing order."
            ),
            test_harness="""
assert k_way_merge_sorted([]) == []
assert k_way_merge_sorted([[], [], []]) == []
assert k_way_merge_sorted([[-5, 0, 4], [], [-5, 2, 2], [1]]) == [-5, -5, 0, 1, 2, 2, 4]
try:
    k_way_merge_sorted([[1, 3, 2]])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import heapq

def k_way_merge_sorted(lists: list[list[int]]) -> list[int]:
    for lst in lists:
        for i in range(1, len(lst)):
            if lst[i] < lst[i - 1]:
                raise ValueError("input list is not sorted")
    heap: list[tuple[int, int, int]] = []
    for li, lst in enumerate(lists):
        if lst:
            heapq.heappush(heap, (lst[0], li, 0))
    out: list[int] = []
    while heap:
        val, li, idx = heapq.heappop(heap)
        out.append(val)
        nxt = idx + 1
        if nxt < len(lists[li]):
            heapq.heappush(heap, (lists[li][nxt], li, nxt))
    return out
""",
            buggy_mutant="""
def k_way_merge_sorted(lists: list[list[int]]) -> list[int]:
    # BUG: skips sorted-input validation
    out = []
    for lst in lists:
        out.extend(lst)
    return sorted(out)
""",
            difficulty=0.50,
        ),
    ]


# ===========================================================================
# Track 2: rust_ownership_and_overflow_safety (20 real Rust tasks)
# ===========================================================================

def _track2_rust_ownership_and_overflow() -> list[GoldTask]:
    t = "rust_ownership_and_overflow_safety"
    return [
        GoldTask(
            task_id="gold_rs_01",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Checked u64 slice sum",
            prompt=(
                "Write `pub fn checked_sum_u64(xs: &[u64]) -> Option<u64>` in Rust returning "
                "`Some(sum)` or `None` on overflow. Empty slice returns `Some(0)`."
            ),
            test_harness="""
fn main() {
    assert_eq!(checked_sum_u64(&[]), Some(0));
    assert_eq!(checked_sum_u64(&[1, 2, 3, 4]), Some(10));
    assert_eq!(checked_sum_u64(&[u64::MAX, 0]), Some(u64::MAX));
    assert_eq!(checked_sum_u64(&[u64::MAX, 1]), None);
    assert_eq!(checked_sum_u64(&[u64::MAX - 5, 3, 3]), None);
}
""",
            reference_solution="""
pub fn checked_sum_u64(xs: &[u64]) -> Option<u64> {
    let mut acc: u64 = 0;
    for &x in xs {
        acc = acc.checked_add(x)?;
    }
    Some(acc)
}
""",
            buggy_mutant="""
pub fn checked_sum_u64(xs: &[u64]) -> Option<u64> {
    let mut acc: u64 = 0;
    for &x in xs {
        acc = acc.wrapping_add(x); // BUG: wraps instead of returning None
    }
    Some(acc)
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_02",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Saturating i64 dot product with length check",
            prompt=(
                "Write `pub fn saturating_dot_i64(a: &[i64], b: &[i64]) -> Option<i64>` in Rust. "
                "Return `None` if `a.len() != b.len()`. Otherwise compute the dot product using "
                "`saturating_mul` and `saturating_add` so `i64::MIN * -1` never panics."
            ),
            test_harness="""
fn main() {
    assert_eq!(saturating_dot_i64(&[], &[]), Some(0));
    assert_eq!(saturating_dot_i64(&[1, 2], &[3]), None);
    assert_eq!(saturating_dot_i64(&[2, -3], &[4, 5]), Some(-7));
    assert_eq!(saturating_dot_i64(&[i64::MIN], &[-1]), Some(i64::MAX));
    assert_eq!(saturating_dot_i64(&[i64::MAX, i64::MAX], &[2, 2]), Some(i64::MAX));
}
""",
            reference_solution="""
pub fn saturating_dot_i64(a: &[i64], b: &[i64]) -> Option<i64> {
    if a.len() != b.len() {
        return None;
    }
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.saturating_add(x.saturating_mul(y));
    }
    Some(acc)
}
""",
            buggy_mutant="""
pub fn saturating_dot_i64(a: &[i64], b: &[i64]) -> Option<i64> {
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) { // BUG: ignores mismatched lengths & panics on overflow
        acc += x * y;
    }
    Some(acc)
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_03",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Overflow-safe borrowed slice window",
            prompt=(
                "Write `pub fn safe_slice_window<'a, T>(data: &'a [T], start: usize, len: usize) -> Option<&'a [T]>` "
                "returning `&data[start..start + len]` safely without panicking even if `start + len` overflows `usize`."
            ),
            test_harness="""
fn main() {
    let v = [10, 20, 30, 40];
    assert_eq!(safe_slice_window(&v, 1, 2), Some(&[20, 30][..]));
    assert_eq!(safe_slice_window(&v, 4, 0), Some(&[][..]));
    assert_eq!(safe_slice_window(&v, 3, 2), None);
    assert_eq!(safe_slice_window(&v, usize::MAX, 2), None);
    assert_eq!(safe_slice_window(&v, 2, usize::MAX), None);
}
""",
            reference_solution="""
pub fn safe_slice_window<'a, T>(data: &'a [T], start: usize, len: usize) -> Option<&'a [T]> {
    let end = start.checked_add(len)?;
    data.get(start..end)
}
""",
            buggy_mutant="""
pub fn safe_slice_window<'a, T>(data: &'a [T], start: usize, len: usize) -> Option<&'a [T]> {
    let end = start.wrapping_add(len); // BUG: wraps around usize::MAX and passes <= len check, panicking!
    if end <= data.len() {
        Some(&data[start..end])
    } else {
        None
    }
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_04",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Order-preserving deduplication of i32 slice",
            prompt=(
                "Write `pub fn dedup_preserve_order(xs: &[i32]) -> Vec<i32>` in Rust returning "
                "unique elements in order of their FIRST occurrence."
            ),
            test_harness="""
fn main() {
    assert_eq!(dedup_preserve_order(&[]), Vec::<i32>::new());
    assert_eq!(dedup_preserve_order(&[3, 1, 2, 1, 3, 4, 2]), vec![3, 1, 2, 4]);
    assert_eq!(dedup_preserve_order(&[-5, -5, 0, -5]), vec![-5, 0]);
    assert_eq!(dedup_preserve_order(&[7]), vec![7]);
}
""",
            reference_solution="""
use std::collections::HashSet;

pub fn dedup_preserve_order(xs: &[i32]) -> Vec<i32> {
    let mut seen = HashSet::with_capacity(xs.len());
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        if seen.insert(x) {
            out.push(x);
        }
    }
    out
}
""",
            buggy_mutant="""
pub fn dedup_preserve_order(xs: &[i32]) -> Vec<i32> {
    let mut v = xs.to_vec();
    v.dedup(); // BUG: Vec::dedup only removes consecutive duplicates
    v
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_05",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Strict hexadecimal u32 parser",
            prompt=(
                "Write `pub fn parse_hex_u32(s: &str) -> Option<u32>` parsing an optional `0x` or `0X` "
                "prefix followed by 1..=8 ASCII hex digits. Reject empty strings, signs (`+`/`-`), "
                "whitespace, underscores, or values overflowing `u32`."
            ),
            test_harness="""
fn main() {
    assert_eq!(parse_hex_u32("0xFF"), Some(255));
    assert_eq!(parse_hex_u32("0XdeadBEEF"), Some(0xdeadbeef));
    assert_eq!(parse_hex_u32("0"), Some(0));
    assert_eq!(parse_hex_u32("0x"), None);
    assert_eq!(parse_hex_u32("+10"), None);
    assert_eq!(parse_hex_u32("0x100000000"), None);
    assert_eq!(parse_hex_u32(" ff "), None);
}
""",
            reference_solution="""
pub fn parse_hex_u32(s: &str) -> Option<u32> {
    let body = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(body, 16).ok()
}
""",
            buggy_mutant="""
pub fn parse_hex_u32(s: &str) -> Option<u32> {
    let body = s.trim().trim_start_matches("0x"); // BUG: allows whitespace, + sign, and strips multiple 0x
    u32::from_str_radix(body, 16).ok()
}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_rs_06",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="In-place safe slice right rotation",
            prompt=(
                "Write `pub fn rotate_right_in_place<T>(xs: &mut [T], k: usize)` rotating `xs` "
                "right by `k` positions in place. Must NOT panic on empty slices or `k >= xs.len()` "
                "(including `k == usize::MAX`)."
            ),
            test_harness="""
fn main() {
    let mut empty: [i32; 0] = [];
    rotate_right_in_place(&mut empty, 5);
    let mut a = [1, 2, 3, 4, 5];
    rotate_right_in_place(&mut a, 2);
    assert_eq!(a, [4, 5, 1, 2, 3]);
    let mut b = [10, 20, 30];
    rotate_right_in_place(&mut b, 7);
    assert_eq!(b, [30, 10, 20]);
    let mut c = [1, 2];
    rotate_right_in_place(&mut c, usize::MAX);
    assert_eq!(c, [2, 1]);
}
""",
            reference_solution="""
pub fn rotate_right_in_place<T>(xs: &mut [T], k: usize) {
    if xs.is_empty() {
        return;
    }
    let shift = k % xs.len();
    xs.rotate_right(shift);
}
""",
            buggy_mutant="""
pub fn rotate_right_in_place<T>(xs: &mut [T], k: usize) {
    xs.rotate_right(k); // BUG: panics when k > xs.len() or xs is empty!
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_07",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="UTF-8 char-boundary-safe longest common prefix",
            prompt=(
                "Write `pub fn longest_common_prefix<'a>(strs: &[&'a str]) -> &'a str` returning "
                "the longest common prefix borrowed from `strs[0]` (or `\"\"` if `strs` is empty). "
                "MUST be UTF-8 character-boundary safe (never slice inside a multi-byte UTF-8 char!)."
            ),
            test_harness="""
fn main() {
    assert_eq!(longest_common_prefix(&[]), "");
    assert_eq!(longest_common_prefix(&["flower", "flow", "flight"]), "fl");
    assert_eq!(longest_common_prefix(&["café", "cafè"]), "caf");
    assert_eq!(longest_common_prefix(&["🚀🔥a", "🚀💧b"]), "🚀");
    assert_eq!(longest_common_prefix(&["dog", "racecar"]), "");
}
""",
            reference_solution="""
pub fn longest_common_prefix<'a>(strs: &[&'a str]) -> &'a str {
    let first = match strs.first() {
        Some(s) => *s,
        None => return "",
    };
    let mut end_byte = first.len();
    for &s in &strs[1..] {
        let mut matched = 0usize;
        for ((idx, ca), cb) in first.char_indices().zip(s.chars()) {
            if ca == cb {
                matched = idx + ca.len_utf8();
            } else {
                break;
            }
        }
        if matched < end_byte {
            end_byte = matched;
        }
    }
    &first[..end_byte]
}
""",
            buggy_mutant="""
pub fn longest_common_prefix<'a>(strs: &[&'a str]) -> &'a str {
    let first = match strs.first() {
        Some(s) => *s,
        None => return "",
    };
    let mut len = first.len();
    for &s in &strs[1..] {
        let n = first.as_bytes().iter().zip(s.as_bytes()).take_while(|(a, b)| a == b).count();
        len = len.min(n);
    }
    &first[..len] // BUG: panics on UTF-8 byte boundary for "café" vs "cafè"!
}
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_rs_08",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Overflow-free modular exponentiation",
            prompt=(
                "Write `pub fn checked_pow_mod(base: u64, exp: u64, modulus: u64) -> Option<u64>` "
                "computing `(base^exp) % modulus` using `u128` intermediates so `u64` multiplications "
                "never overflow. Return `None` if `modulus == 0`; `modulus == 1` returns `Some(0)`."
            ),
            test_harness="""
fn main() {
    assert_eq!(checked_pow_mod(2, 10, 0), None);
    assert_eq!(checked_pow_mod(123, 456, 1), Some(0));
    assert_eq!(checked_pow_mod(2, 10, 1000), Some(24));
    assert_eq!(checked_pow_mod(u64::MAX - 1, 2, u64::MAX), Some(1));
    assert_eq!(checked_pow_mod(0, 0, 7), Some(1));
}
""",
            reference_solution="""
pub fn checked_pow_mod(base: u64, mut exp: u64, modulus: u64) -> Option<u64> {
    if modulus == 0 {
        return None;
    }
    if modulus == 1 {
        return Some(0);
    }
    let m = modulus as u128;
    let mut b = (base as u128) % m;
    let mut res: u128 = 1;
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    Some(res as u64)
}
""",
            buggy_mutant="""
pub fn checked_pow_mod(base: u64, mut exp: u64, modulus: u64) -> Option<u64> {
    if modulus == 0 {
        return None;
    }
    let mut b = base % modulus;
    let mut res: u64 = 1 % modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            res = res.wrapping_mul(b) % modulus; // BUG: u64 multiplication overflows!
        }
        b = b.wrapping_mul(b) % modulus;
        exp >>= 1;
    }
    Some(res)
}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_rs_09",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="UTF-8 split at Unicode scalar character index",
            prompt=(
                "Write `pub fn split_at_char_index(s: &str, char_idx: usize) -> Option<(&str, &str)>` "
                "splitting `s` at the `char_idx`-th Unicode scalar value. `char_idx == s.chars().count()` "
                "returns `Some((s, \"\"))`; `char_idx > s.chars().count()` returns `None`."
            ),
            test_harness="""
fn main() {
    assert_eq!(split_at_char_index("hello", 2), Some(("he", "llo")));
    assert_eq!(split_at_char_index("héllo🚀", 2), Some(("hé", "llo🚀")));
    assert_eq!(split_at_char_index("héllo🚀", 6), Some(("héllo🚀", "")));
    assert_eq!(split_at_char_index("héllo🚀", 7), None);
    assert_eq!(split_at_char_index("", 0), Some(("", "")));
}
""",
            reference_solution="""
pub fn split_at_char_index(s: &str, char_idx: usize) -> Option<(&str, &str)> {
    if char_idx == 0 {
        return Some(("", s));
    }
    let mut count = 0usize;
    for (byte_idx, _) in s.char_indices() {
        if count == char_idx {
            return Some(s.split_at(byte_idx));
        }
        count += 1;
    }
    if count == char_idx {
        Some((s, ""))
    } else {
        None
    }
}
""",
            buggy_mutant="""
pub fn split_at_char_index(s: &str, char_idx: usize) -> Option<(&str, &str)> {
    if char_idx <= s.len() {
        Some(s.split_at(char_idx)) // BUG: uses byte index, panics on multi-byte UTF-8!
    } else {
        None
    }
}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_rs_10",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Sorted slice merge with deduplication",
            prompt=(
                "Write `pub fn merge_sorted_dedup(a: &[i64], b: &[i64]) -> Vec<i64>` merging two "
                "sorted non-decreasing slices into a strictly increasing `Vec<i64>` with no duplicates."
            ),
            test_harness="""
fn main() {
    assert_eq!(merge_sorted_dedup(&[], &[]), Vec::<i64>::new());
    assert_eq!(merge_sorted_dedup(&[i64::MIN, i64::MIN, 0, 2], &[0, 2, 5]), vec![i64::MIN, 0, 2, 5]);
    assert_eq!(merge_sorted_dedup(&[1, 1, 1], &[]), vec![1]);
    assert_eq!(merge_sorted_dedup(&[-3, 4], &[-5, -3, 10]), vec![-5, -3, 4, 10]);
}
""",
            reference_solution="""
pub fn merge_sorted_dedup(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut push_unique = |v: i64| {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    };
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            push_unique(a[i]);
            i += 1;
        } else {
            push_unique(b[j]);
            j += 1;
        }
    }
    while i < a.len() {
        push_unique(a[i]);
        i += 1;
    }
    while j < b.len() {
        push_unique(b[j]);
        j += 1;
    }
    out
}
""",
            buggy_mutant="""
pub fn merge_sorted_dedup(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut out = Vec::new();
    let mut last = i64::MIN; // BUG: silently drops i64::MIN!
    let mut v: Vec<i64> = a.iter().chain(b.iter()).copied().collect();
    v.sort();
    for x in v {
        if x != last {
            out.push(x);
            last = x;
        }
    }
    out
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_11",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Balanced parenthesis maximum nesting depth",
            prompt=(
                "Write `pub fn balanced_parens_depth(s: &str) -> Option<usize>` returning the "
                "maximum nesting depth of `(` and `)` in `s` (ignoring other characters), or `None` "
                "if parentheses are unbalanced."
            ),
            test_harness="""
fn main() {
    assert_eq!(balanced_parens_depth(""), Some(0));
    assert_eq!(balanced_parens_depth("(1+(2*3)+((8)/4))+1"), Some(3));
    assert_eq!(balanced_parens_depth(")("), None);
    assert_eq!(balanced_parens_depth("(()"), None);
    assert_eq!(balanced_parens_depth("((()))()"), Some(3));
}
""",
            reference_solution="""
pub fn balanced_parens_depth(s: &str) -> Option<usize> {
    let mut depth: usize = 0;
    let mut max_depth: usize = 0;
    for ch in s.chars() {
        match ch {
            '(' => {
                depth = depth.checked_add(1)?;
                if depth > max_depth {
                    max_depth = depth;
                }
            }
            ')' => {
                depth = depth.checked_sub(1)?;
            }
            _ => {}
        }
    }
    if depth == 0 { Some(max_depth) } else { None }
}
""",
            buggy_mutant="""
pub fn balanced_parens_depth(s: &str) -> Option<usize> {
    let mut depth: isize = 0;
    let mut best: isize = 0;
    for ch in s.chars() {
        if ch == '(' { depth += 1; best = best.max(depth); }
        else if ch == ')' { depth -= 1; } // BUG: accepts ")(" because never checks depth < 0
    }
    if depth == 0 { Some(best as usize) } else { None }
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_12",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Overflow-free floor average of two i64 values",
            prompt=(
                "Write `pub fn checked_avg_i64(a: i64, b: i64) -> i64` returning `floor((a + b) / 2)` "
                "for ANY `a, b: i64` without overflow (including `(i64::MAX, i64::MAX)`, `(i64::MIN, i64::MIN)`, "
                "and odd negative sums like `(-3, 0) -> -2`)."
            ),
            test_harness="""
fn main() {
    assert_eq!(checked_avg_i64(i64::MAX, i64::MAX), i64::MAX);
    assert_eq!(checked_avg_i64(i64::MIN, i64::MIN), i64::MIN);
    assert_eq!(checked_avg_i64(i64::MAX, i64::MIN), -1);
    assert_eq!(checked_avg_i64(-3, 0), -2);
    assert_eq!(checked_avg_i64(3, 4), 3);
}
""",
            reference_solution="""
pub fn checked_avg_i64(a: i64, b: i64) -> i64 {
    (a & b) + ((a ^ b) >> 1)
}
""",
            buggy_mutant="""
pub fn checked_avg_i64(a: i64, b: i64) -> i64 {
    a.wrapping_add(b) / 2 // BUG: overflows on i64::MAX + i64::MAX and truncates instead of floor!
}
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_rs_13",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Byte-slice run-length encoder",
            prompt=(
                "Write `pub fn run_length_compress(xs: &[u8]) -> Vec<(u8, usize)>` grouping consecutive "
                "equal bytes into `(byte, run_len)` tuples."
            ),
            test_harness="""
fn main() {
    assert_eq!(run_length_compress(&[]), Vec::<(u8, usize)>::new());
    assert_eq!(run_length_compress(&[42]), vec![(42, 1)]);
    assert_eq!(run_length_compress(&[1, 1, 2, 3, 3, 3, 1]), vec![(1, 2), (2, 1), (3, 3), (1, 1)]);
    assert_eq!(run_length_compress(&[0, 0, 0, 0]), vec![(0, 4)]);
}
""",
            reference_solution="""
pub fn run_length_compress(xs: &[u8]) -> Vec<(u8, usize)> {
    let mut out: Vec<(u8, usize)> = Vec::new();
    for &b in xs {
        if let Some(last) = out.last_mut() {
            if last.0 == b {
                last.1 += 1;
                continue;
            }
        }
        out.push((b, 1));
    }
    out
}
""",
            buggy_mutant="""
pub fn run_length_compress(xs: &[u8]) -> Vec<(u8, usize)> {
    if xs.is_empty() { return vec![]; }
    let mut out = Vec::new();
    let mut cur = xs[0];
    let mut cnt = 1;
    for &b in &xs[1..] {
        if b == cur { cnt += 1; }
        else { out.push((cur, cnt)); cur = b; cnt = 1; }
    }
    // BUG: forgets to push final run!
    out
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_14",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="First missing positive i32 without overflow",
            prompt=(
                "Write `pub fn find_first_missing_positive(xs: &[i32]) -> i32` returning the smallest "
                "integer `>= 1` not present in `xs`. Must safely handle `i32::MIN`, `i32::MAX`, duplicates, "
                "and empty slices without integer overflow."
            ),
            test_harness="""
fn main() {
    assert_eq!(find_first_missing_positive(&[]), 1);
    assert_eq!(find_first_missing_positive(&[3, 4, -1, 1]), 2);
    assert_eq!(find_first_missing_positive(&[1, 2, 0]), 3);
    assert_eq!(find_first_missing_positive(&[i32::MIN, i32::MAX, 1, 1, 2]), 3);
    assert_eq!(find_first_missing_positive(&[7, 8, 9]), 1);
}
""",
            reference_solution="""
pub fn find_first_missing_positive(xs: &[i32]) -> i32 {
    let n = xs.len();
    let mut present = vec![false; n + 1];
    for &x in xs {
        if x >= 1 && (x as usize) <= n {
            present[x as usize] = true;
        }
    }
    for i in 1..=n {
        if !present[i] {
            return i as i32;
        }
    }
    (n + 1) as i32
}
""",
            buggy_mutant="""
pub fn find_first_missing_positive(xs: &[i32]) -> i32 {
    let mut v = xs.to_vec();
    v.sort();
    let mut want = 1;
    for x in v {
        if x == want { want += 1; }
        else if x > want { break; }
    }
    if xs.is_empty() { 0 } else { want } // BUG: returns 0 on empty slice!
}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_rs_15",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Overflow-free clamped i32 addition",
            prompt=(
                "Write `pub fn clamp_add_i32(x: i32, delta: i32, lo: i32, hi: i32) -> Option<i32>` "
                "returning `None` if `lo > hi`, else `Some((x + delta).clamp(lo, hi))` computed in "
                "exact `i64` arithmetic so `x + delta` never overflows or wraps before clamping."
            ),
            test_harness="""
fn main() {
    assert_eq!(clamp_add_i32(10, 5, 20, 10), None);
    assert_eq!(clamp_add_i32(i32::MAX, 100, -10, 1000), Some(1000));
    assert_eq!(clamp_add_i32(i32::MIN, -100, -50, 50), Some(-50));
    assert_eq!(clamp_add_i32(i32::MAX, -10, i32::MIN, i32::MAX), Some(i32::MAX - 10));
    assert_eq!(clamp_add_i32(5, -2, 0, 10), Some(3));
}
""",
            reference_solution="""
pub fn clamp_add_i32(x: i32, delta: i32, lo: i32, hi: i32) -> Option<i32> {
    if lo > hi {
        return None;
    }
    let sum = (x as i64) + (delta as i64);
    let clamped = sum.clamp(lo as i64, hi as i64);
    Some(clamped as i32)
}
""",
            buggy_mutant="""
pub fn clamp_add_i32(x: i32, delta: i32, lo: i32, hi: i32) -> Option<i32> {
    if lo > hi { return None; }
    Some(x.wrapping_add(delta).clamp(lo, hi)) // BUG: wraps i32::MAX + 100 to negative!
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_16",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Zero-copy ASCII whitespace tokenizer",
            prompt=(
                "Write `pub fn trim_ascii_tokens(s: &str) -> Vec<&str>` returning non-empty borrowed "
                "slices split on ASCII whitespace (`' '`, `'\\t'`, `'\\n'`, `'\\r'`, `'\\x0c'`) WITHOUT "
                "splitting on non-ASCII Unicode whitespace like U+00A0."
            ),
            test_harness="""
fn main() {
    assert_eq!(trim_ascii_tokens("   \\t\\n "), Vec::<&str>::new());
    assert_eq!(trim_ascii_tokens("  foo\\tbar\\r\\nbaz "), vec!["foo", "bar", "baz"]);
    assert_eq!(trim_ascii_tokens("a\\u{00A0}b c"), vec!["a\\u{00A0}b", "c"]);
    assert_eq!(trim_ascii_tokens("single"), vec!["single"]);
}
""",
            reference_solution="""
pub fn trim_ascii_tokens(s: &str) -> Vec<&str> {
    s.split_ascii_whitespace().collect()
}
""",
            buggy_mutant="""
pub fn trim_ascii_tokens(s: &str) -> Vec<&str> {
    s.split_whitespace().collect() // BUG: splits on Unicode U+00A0 too!
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_17",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Inclusive binary search range in sorted slice",
            prompt=(
                "Write `pub fn binary_search_range(xs: &[i32], target: i32) -> Option<(usize, usize)>` "
                "returning `Some((first_idx, last_idx))` (both inclusive) of `target` in sorted slice `xs`, "
                "or `None` if not present."
            ),
            test_harness="""
fn main() {
    assert_eq!(binary_search_range(&[], 1), None);
    assert_eq!(binary_search_range(&[5, 7, 7, 8, 8, 10], 8), Some((3, 4)));
    assert_eq!(binary_search_range(&[5, 7, 7, 8, 8, 10], 6), None);
    assert_eq!(binary_search_range(&[2, 2, 2], 2), Some((0, 2)));
    assert_eq!(binary_search_range(&[1], 1), Some((0, 0)));
}
""",
            reference_solution="""
pub fn binary_search_range(xs: &[i32], target: i32) -> Option<(usize, usize)> {
    let lo = xs.partition_point(|&x| x < target);
    if lo == xs.len() || xs[lo] != target {
        return None;
    }
    let hi_excl = xs.partition_point(|&x| x <= target);
    Some((lo, hi_excl - 1))
}
""",
            buggy_mutant="""
pub fn binary_search_range(xs: &[i32], target: i32) -> Option<(usize, usize)> {
    let lo = xs.partition_point(|&x| x < target);
    let hi = xs.partition_point(|&x| x <= target);
    if lo == hi { None } else { Some((lo, hi)) } // BUG: hi is exclusive, not inclusive!
}
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_rs_18",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Checked u128 factorial",
            prompt=(
                "Write `pub fn checked_factorial_u128(n: u32) -> Option<u128>` returning `Some(n!)` "
                "or `None` on overflow (`0! == 1`, `34!` succeeds, `35!` overflows `u128` -> `None`)."
            ),
            test_harness="""
fn main() {
    assert_eq!(checked_factorial_u128(0), Some(1));
    assert_eq!(checked_factorial_u128(1), Some(1));
    assert_eq!(checked_factorial_u128(10), Some(3_628_800));
    assert_eq!(checked_factorial_u128(34), Some(295_232_799_039_604_140_847_618_609_643_520_000_000));
    assert_eq!(checked_factorial_u128(35), None);
}
""",
            reference_solution="""
pub fn checked_factorial_u128(n: u32) -> Option<u128> {
    let mut acc: u128 = 1;
    for k in 2..=n {
        acc = acc.checked_mul(k as u128)?;
    }
    Some(acc)
}
""",
            buggy_mutant="""
pub fn checked_factorial_u128(n: u32) -> Option<u128> {
    let mut acc: u128 = 1;
    for k in 2..=n {
        acc = acc.wrapping_mul(k as u128); // BUG: wraps on 35!
    }
    Some(acc)
}
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_rs_19",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Strict borrowed KEY=VALUE line parser",
            prompt=(
                "Write `pub fn parse_kv_strict(line: &str) -> Option<(&str, &str)>` splitting on the "
                "FIRST `=` character, trimming surrounding spaces/tabs from key and value, and returning "
                "`None` if `=` is absent, trimmed key is empty, or either side contains `\\r`, `\\n`, or `\\0`."
            ),
            test_harness="""
fn main() {
    assert_eq!(parse_kv_strict("  key = val=ue "), Some(("key", "val=ue")));
    assert_eq!(parse_kv_strict("empty_val="), Some(("empty_val", "")));
    assert_eq!(parse_kv_strict(" =abc"), None);
    assert_eq!(parse_kv_strict("no_equals"), None);
    assert_eq!(parse_kv_strict("k=v\\ninjected"), None);
    assert_eq!(parse_kv_strict("k\\0=v"), None);
}
""",
            reference_solution="""
pub fn parse_kv_strict(line: &str) -> Option<(&str, &str)> {
    if line.bytes().any(|b| b == b'\\r' || b == b'\\n' || b == 0) {
        return None;
    }
    let (raw_k, raw_v) = line.split_once('=')?;
    let k = raw_k.trim_matches(|c| c == ' ' || c == '\\t');
    let v = raw_v.trim_matches(|c| c == ' ' || c == '\\t');
    if k.is_empty() {
        return None;
    }
    Some((k, v))
}
""",
            buggy_mutant="""
pub fn parse_kv_strict(line: &str) -> Option<(&str, &str)> {
    let (k, v) = line.split_once('=')?; // BUG: allows empty key and CR/LF/NUL injection
    Some((k.trim(), v.trim()))
}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_rs_20",
            track=t,
            language="rust",
            verifier_kind="rustc_subprocess",
            title="Bounds-and-overflow-checked subslice i64 sum",
            prompt=(
                "Write `pub fn safe_subslice_sum_i64(xs: &[i64], lo: usize, hi: usize) -> Option<i64>` "
                "returning the checked sum of `xs[lo..hi]`. Return `None` if `lo > hi`, `hi > xs.len()`, "
                "or if signed addition overflows `i64`."
            ),
            test_harness="""
fn main() {
    assert_eq!(safe_subslice_sum_i64(&[10, 20, 30], 1, 3), Some(50));
    assert_eq!(safe_subslice_sum_i64(&[10, 20], 2, 2), Some(0));
    assert_eq!(safe_subslice_sum_i64(&[10, 20], 2, 1), None);
    assert_eq!(safe_subslice_sum_i64(&[10, 20], 0, 3), None);
    assert_eq!(safe_subslice_sum_i64(&[i64::MAX, 1], 0, 2), None);
    assert_eq!(safe_subslice_sum_i64(&[i64::MIN, -1], 0, 2), None);
}
""",
            reference_solution="""
pub fn safe_subslice_sum_i64(xs: &[i64], lo: usize, hi: usize) -> Option<i64> {
    let sub = xs.get(lo..hi)?;
    let mut acc: i64 = 0;
    for &x in sub {
        acc = acc.checked_add(x)?;
    }
    Some(acc)
}
""",
            buggy_mutant="""
pub fn safe_subslice_sum_i64(xs: &[i64], lo: usize, hi: usize) -> Option<i64> {
    if lo > hi || hi > xs.len() { return None; }
    Some(xs[lo..hi].iter().fold(0i64, |a, &b| a.wrapping_add(b))) // BUG: wraps on overflow
}
""",
            difficulty=0.50,
        ),
    ]


# ===========================================================================
# Track 3: formal_invariants_and_smt_logic (20 formal/SMT/invariant tasks)
# ===========================================================================

def _track3_formal_invariants() -> list[GoldTask]:
    t = "formal_invariants_and_smt_logic"
    return [
        GoldTask(
            task_id="gold_fm_01",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Linear-time Horn-SAT solver",
            prompt=(
                "Write `check_horn_sat(num_vars: int, clauses: list[tuple[list[int], int | None]]) -> list[bool] | None` "
                "solving propositional Horn SAT over variables `0..num_vars-1`. Each clause `(neg_lits, pos_lit)` "
                "represents `(AND_{v in neg_lits} v) -> pos_lit` when `pos_lit is not None`, or "
                "`NOT (AND_{v in neg_lits} v)` (a pure-negative goal clause) when `pos_lit is None`. "
                "Return the minimal satisfying assignment `list[bool]` or `None` if UNSAT."
            ),
            test_harness="""
# Reverse-ordered rules force fixpoint iteration (catches single-pass bugs!)
res = check_horn_sat(4, [([0, 1], 2), ([2, 3], None), ([], 1), ([], 0)])
assert res == [True, True, True, False]
# Contradiction in reverse order: [1] -> None, [0] -> 1, [] -> 0
assert check_horn_sat(2, [([1], None), ([0], 1), ([], 0)]) is None
# Empty goal clause ([], None) is immediately UNSAT
assert check_horn_sat(1, [([], None)]) is None
# All false satisfies pure rules with no facts
assert check_horn_sat(3, [([0], 1), ([1], 2), ([2], None)]) == [False, False, False]
""",
            reference_solution="""
def check_horn_sat(
    num_vars: int, clauses: list[tuple[list[int], int | None]]
) -> list[bool] | None:
    vals = [False] * num_vars
    changed = True
    while changed:
        changed = False
        for negs, pos in clauses:
            if all(vals[v] for v in negs):
                if pos is None:
                    return None
                if not vals[pos]:
                    vals[pos] = True
                    changed = True
    return vals
""",
            buggy_mutant="""
def check_horn_sat(num_vars: int, clauses: list[tuple[list[int], int | None]]) -> list[bool] | None:
    vals = [False] * num_vars
    for negs, pos in clauses:  # BUG: single pass misses chained implications!
        if all(vals[v] for v in negs):
            if pos is None:
                return None
            vals[pos] = True
    return vals
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_fm_02",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Verified Euclidean GCD loop invariant & variant monitor",
            prompt=(
                "Write `verify_loop_invariant_gcd(a: int, b: int) -> tuple[int, bool]` computing "
                "`gcd(|a|, |b|)` via Euclid's algorithm while explicitly checking at EVERY iteration "
                "both the loop invariant (`math.gcd(x, y) == math.gcd(abs(a), abs(b))`) and strict "
                "termination variant (`0 <= y_next < y`). Return `(g, True)` when all invariants hold."
            ),
            test_harness="""
import math
for a, b in [(48, 18), (0, 0), (0, -15), (-42, 56), (1071, 462), (17, 13)]:
    g, ok = verify_loop_invariant_gcd(a, b)
    assert g == math.gcd(a, b) and ok is True
""",
            reference_solution="""
import math

def verify_loop_invariant_gcd(a: int, b: int) -> tuple[int, bool]:
    x, y = abs(a), abs(b)
    target = math.gcd(x, y)
    ok = (math.gcd(x, y) == target)
    while y != 0:
        prev_y = y
        x, y = y, x % y
        if not (0 <= y < prev_y and math.gcd(x, y) == target):
            ok = False
    return x, ok
""",
            buggy_mutant="""
def verify_loop_invariant_gcd(a: int, b: int) -> tuple[int, bool]:
    x, y = a, b  # BUG: fails to take abs(), returning negative gcd on (-42, 0) / (0, -15)
    while y != 0:
        x, y = y, x % y
    return x, True
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_fm_03",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Exact 32-bit two's complement signed addition with overflow bit",
            prompt=(
                "Write `bv32_add_overflow_signed(a: int, b: int) -> tuple[int, bool]` where `a, b` "
                "are signed 32-bit integers (`-2**31 <= x < 2**31`). Return `(wrapped_i32, overflow)` "
                "using exact two's complement 32-bit semantics. Raise `ValueError` if `a` or `b` is outside `i32`."
            ),
            test_harness="""
assert bv32_add_overflow_signed(2147483647, 1) == (-2147483648, True)
assert bv32_add_overflow_signed(-2147483648, -1) == (2147483647, True)
assert bv32_add_overflow_signed(2147483647, -1) == (2147483646, False)
assert bv32_add_overflow_signed(-2147483648, 2147483647) == (-1, False)
try:
    bv32_add_overflow_signed(2**31, 0)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def bv32_add_overflow_signed(a: int, b: int) -> tuple[int, bool]:
    lo, hi = -(1 << 31), (1 << 31) - 1
    if not (lo <= a <= hi and lo <= b <= hi):
        raise ValueError("operand out of i32 range")
    exact = a + b
    overflow = exact < lo or exact > hi
    raw = exact & 0xFFFFFFFF
    wrapped = raw - (1 << 32) if raw >= (1 << 31) else raw
    return wrapped, overflow
""",
            buggy_mutant="""
def bv32_add_overflow_signed(a: int, b: int) -> tuple[int, bool]:
    raw = (a + b) & 0xFFFFFFFF  # BUG: returns unsigned raw instead of signed wrapped i32!
    return raw, (a + b) > 0x7FFFFFFF
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_fm_04",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Exact 32-bit unsigned multiplication with overflow flag",
            prompt=(
                "Write `bv32_mul_overflow_unsigned(a: int, b: int) -> tuple[int, bool]` where "
                "`0 <= a, b <= 2**32 - 1`. Return `(low32, overflow)`. Raise `ValueError` if out of `u32` range."
            ),
            test_harness="""
assert bv32_mul_overflow_unsigned(0x10000, 0x10000) == (0, True)
assert bv32_mul_overflow_unsigned(0xFFFF, 0x10001) == (0xFFFFFFFF, False)
assert bv32_mul_overflow_unsigned(0xFFFFFFFF, 2) == (0xFFFFFFFE, True)
assert bv32_mul_overflow_unsigned(0, 0xFFFFFFFF) == (0, False)
try:
    bv32_mul_overflow_unsigned(-1, 5)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def bv32_mul_overflow_unsigned(a: int, b: int) -> tuple[int, bool]:
    if not (0 <= a <= 0xFFFFFFFF and 0 <= b <= 0xFFFFFFFF):
        raise ValueError("operand out of u32 range")
    prod = a * b
    return prod & 0xFFFFFFFF, prod > 0xFFFFFFFF
""",
            buggy_mutant="""
def bv32_mul_overflow_unsigned(a: int, b: int) -> tuple[int, bool]:
    prod = a * b
    return prod & 0xFFFFFFFF, prod >= 0xFFFFFFFF  # BUG: >= flags 0xFFFFFFFF as overflow!
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_fm_05",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Sound interval arithmetic for +, -, *, /",
            prompt=(
                "Write `interval_arith(a: tuple[float, float], b: tuple[float, float], op: str) -> tuple[float, float] | None` "
                "implementing sound interval arithmetic for `op in {'+', '-', '*', '/'}`. "
                "Raise `ValueError` if `a[0] > a[1]` or `b[0] > b[1]` or `op` is unknown. "
                "For `'/'`, return `None` if `0.0` lies inside `[b[0], b[1]]`."
            ),
            test_harness="""
assert interval_arith((1.0, 2.0), (3.0, 4.0), "+") == (4.0, 6.0)
assert interval_arith((1.0, 2.0), (3.0, 5.0), "-") == (-4.0, -1.0)
assert interval_arith((-2.0, 3.0), (-4.0, 5.0), "*") == (-12.0, 15.0)
assert interval_arith((2.0, 6.0), (1.0, 2.0), "/") == (1.0, 6.0)
assert interval_arith((1.0, 2.0), (-1.0, 1.0), "/") is None
assert interval_arith((1.0, 2.0), (0.0, 2.0), "/") is None
try:
    interval_arith((5.0, 1.0), (1.0, 2.0), "+")
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def interval_arith(
    a: tuple[float, float], b: tuple[float, float], op: str
) -> tuple[float, float] | None:
    a0, a1 = float(a[0]), float(a[1])
    b0, b1 = float(b[0]), float(b[1])
    if a0 > a1 or b0 > b1:
        raise ValueError("inverted interval")
    if op == "+":
        return (a0 + b0, a1 + b1)
    if op == "-":
        return (a0 - b1, a1 - b0)
    if op == "*":
        cands = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
        return (min(cands), max(cands))
    if op == "/":
        if b0 <= 0.0 <= b1:
            return None
        cands = (a0 / b0, a0 / b1, a1 / b0, a1 / b1)
        return (min(cands), max(cands))
    raise ValueError(f"unsupported op {op!r}")
""",
            buggy_mutant="""
def interval_arith(a: tuple[float, float], b: tuple[float, float], op: str) -> tuple[float, float] | None:
    a0, a1 = a
    b0, b1 = b
    if op == "+": return (a0 + b0, a1 + b1)
    if op == "-": return (a0 - b0, a1 - b1)  # BUG: wrong subtraction bounds!
    if op == "*": return (a0 * b0, a1 * b1)  # BUG: breaks with negatives!
    if op == "/": return (a0 / b1, a1 / b0)
    raise ValueError("bad op")
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_fm_06",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Exact Kosaraju/Tarjan 2-SAT solver",
            prompt=(
                "Write `check_2sat(num_vars: int, clauses: list[tuple[int, int]]) -> list[bool] | None` "
                "using 1-indexed signed literals (`+k` means `x_{k-1} == True`, `-k` means `x_{k-1} == False`). "
                "Each clause `(a, b)` means `(a OR b)`. Return a valid satisfying assignment `list[bool]` of "
                "length `num_vars` if SAT, or `None` if UNSAT."
            ),
            test_harness="""
def _check(assign, clauses):
    for a, b in clauses:
        va = assign[abs(a)-1] if a > 0 else not assign[abs(a)-1]
        vb = assign[abs(b)-1] if b > 0 else not assign[abs(b)-1]
        assert va or vb

c1 = [(1, 2), (-1, 3), (-2, -3), (1, -3)]
a1 = check_2sat(3, c1)
assert a1 is not None and len(a1) == 3
_check(a1, c1)

c2 = [(1, 2), (-1, 2), (1, -2), (-1, -2)]
assert check_2sat(2, c2) is None

c3 = [(1, 1), (-1, 2), (-2, -2)]
assert check_2sat(2, c3) is None

c4 = [(-1, -1), (1, 2), (-2, 3)]
a4 = check_2sat(3, c4)
assert a4 == [False, True, True]
""",
            reference_solution="""
def check_2sat(num_vars: int, clauses: list[tuple[int, int]]) -> list[bool] | None:
    n = 2 * num_vars
    adj: list[list[int]] = [[] for _ in range(n)]
    radj: list[list[int]] = [[] for _ in range(n)]

    def lit_node(lit: int) -> int:
        v = abs(lit) - 1
        return 2 * v + (0 if lit > 0 else 1)

    for a, b in clauses:
        na, nb = lit_node(a), lit_node(b)
        adj[na ^ 1].append(nb)
        radj[nb].append(na ^ 1)
        adj[nb ^ 1].append(na)
        radj[na].append(nb ^ 1)

    visited = [False] * n
    order: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        visited[start] = True
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, idx + 1)
                w = adj[u][idx]
                if not visited[w]:
                    visited[w] = True
                    stack.append((w, 0))
            else:
                stack.pop()
                order.append(u)

    comp = [-1] * n
    cid = 0
    for u in reversed(order):
        if comp[u] != -1:
            continue
        st = [u]
        comp[u] = cid
        while st:
            x = st.pop()
            for w in radj[x]:
                if comp[w] == -1:
                    comp[w] = cid
                    st.append(w)
        cid += 1

    res = [False] * num_vars
    for v in range(num_vars):
        if comp[2 * v] == comp[2 * v + 1]:
            return None
        res[v] = comp[2 * v] > comp[2 * v + 1]
    return res
""",
            buggy_mutant="""
def check_2sat(num_vars: int, clauses: list[tuple[int, int]]) -> list[bool] | None:
    # BUG: tries only all-True and all-False!
    for val in (True, False):
        assign = [val] * num_vars
        if all(((assign[abs(a)-1] if a > 0 else not assign[abs(a)-1]) or (assign[abs(b)-1] if b > 0 else not assign[abs(b)-1])) for a, b in clauses):
            return assign
    return None
""",
            difficulty=0.75,
        ),
        GoldTask(
            task_id="gold_fm_07",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Global strict BST bound invariant verifier",
            prompt=(
                "Write `verify_bst_bounds(tree: tuple | None) -> bool` where a tree node is either `None` "
                "or `(val: int, left, right)`. Return `True` iff the tree satisfies the GLOBAL strict BST "
                "invariant (every key in `left` is strictly `< val`, every key in `right` is strictly `> val`)."
            ),
            test_harness="""
assert verify_bst_bounds(None) is True
assert verify_bst_bounds((10, (5, (2, None, None), (7, None, None)), (15, (12, None, None), (20, None, None)))) is True
# Classic trap: 6 < 15 locally, but 6 < 10 violates global right-subtree bound!
assert verify_bst_bounds((10, (5, None, None), (15, (6, None, None), (20, None, None)))) is False
# Duplicate keys violate strict BST invariant
assert verify_bst_bounds((10, (10, None, None), None)) is False
assert verify_bst_bounds((10, (5, None, (12, None, None)), None)) is False
""",
            reference_solution="""
def verify_bst_bounds(tree: tuple | None) -> bool:
    def _check(node: tuple | None, lo: int | None, hi: int | None) -> bool:
        if node is None:
            return True
        val, left, right = node
        if lo is not None and val <= lo:
            return False
        if hi is not None and val >= hi:
            return False
        return _check(left, lo, val) and _check(right, val, hi)
    return _check(tree, None, None)
""",
            buggy_mutant="""
def verify_bst_bounds(tree: tuple | None) -> bool:
    if tree is None:
        return True
    val, left, right = tree
    # BUG: only checks immediate children, misses global subtree bound trap!
    if left is not None and left[0] >= val:
        return False
    if right is not None and right[0] <= val:
        return False
    return verify_bst_bounds(left) and verify_bst_bounds(right)
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_fm_08",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Difference constraint system solver (Bellman-Ford)",
            prompt=(
                "Write `difference_constraints_feasible(n: int, constraints: list[tuple[int, int, int]]) -> list[int] | None` "
                "solving `x_v - x_u <= w` for each `(u, v, w)` over variables `x_0..x_{n-1}`. "
                "Return an integer vector `x` satisfying every constraint, or `None` if infeasible (negative cycle)."
            ),
            test_harness="""
c1 = [(0, 1, 5), (1, 2, -2), (0, 2, 4)]
sol = difference_constraints_feasible(3, c1)
assert sol is not None and len(sol) == 3
for u, v, w in c1:
    assert sol[v] - sol[u] <= w

# Negative cycle: x1 - x0 <= -1, x2 - x1 <= -1, x0 - x2 <= 1 => sum <= -1 < 0
assert difference_constraints_feasible(3, [(0, 1, -1), (1, 2, -1), (2, 0, 1)]) is None
# Zero cycle is feasible!
c3 = [(0, 1, 2), (1, 0, -2)]
sol3 = difference_constraints_feasible(2, c3)
assert sol3 is not None and sol3[1] - sol3[0] == 2
assert difference_constraints_feasible(0, []) == []
""",
            reference_solution="""
def difference_constraints_feasible(
    n: int, constraints: list[tuple[int, int, int]]
) -> list[int] | None:
    if n == 0:
        return []
    dist = [0] * n
    for _ in range(n - 1):
        updated = False
        for u, v, w in constraints:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            break
    for u, v, w in constraints:
        if dist[u] + w < dist[v]:
            return None
    return dist
""",
            buggy_mutant="""
def difference_constraints_feasible(n: int, constraints: list[tuple[int, int, int]]) -> list[int] | None:
    dist = [0] * n
    for u, v, w in constraints:  # BUG: single relaxation pass misses multi-hop constraints & cycles!
        if dist[u] + w < dist[v]:
            dist[v] = dist[u] + w
    return dist
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_fm_09",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Propositional equivalence checker with counterexample witness",
            prompt=(
                "Write `check_bool_equivalence(fn_a, fn_b, var_names: list[str]) -> dict[str, bool] | None` "
                "evaluating two boolean callables `fn_a(env)` and `fn_b(env)` over all `2^len(var_names)` "
                "assignments. Return `None` if logically equivalent on ALL assignments, or return the "
                "lexicographically first counterexample dict `{name: bool}` where `bool(fn_a(env)) != bool(fn_b(env))`."
            ),
            test_harness="""
# De Morgan equivalence: not (p and q) == (not p) or (not q)
assert check_bool_equivalence(lambda e: not (e["p"] and e["q"]), lambda e: (not e["p"]) or (not e["q"]), ["p", "q"]) is None
# Implication vs converse: (p -> q) vs (q -> p)
ce = check_bool_equivalence(lambda e: (not e["p"]) or e["q"], lambda e: (not e["q"]) or e["p"], ["p", "q"])
assert ce == {"p": False, "q": True}
# Zero variables
assert check_bool_equivalence(lambda e: True, lambda e: False, []) == {}
assert check_bool_equivalence(lambda e: True, lambda e: True, []) is None
""",
            reference_solution="""
import itertools

def check_bool_equivalence(fn_a, fn_b, var_names: list[str]) -> dict[str, bool] | None:
    for bits in itertools.product((False, True), repeat=len(var_names)):
        env = dict(zip(var_names, bits))
        if bool(fn_a(env)) != bool(fn_b(env)):
            return env
    return None
""",
            buggy_mutant="""
def check_bool_equivalence(fn_a, fn_b, var_names: list[str]) -> dict[str, bool] | None:
    # BUG: only checks all-False and all-True!
    for b in (False, True):
        env = {v: b for v in var_names}
        if bool(fn_a(env)) != bool(fn_b(env)):
            return env
    return None
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_fm_10",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Hoare weakest precondition for linear assignment",
            prompt=(
                "Write `hoare_wp_linear_assign(post_c: int, post_k: int, a: int, b: int) -> tuple[int, int]` "
                "computing the exact integer weakest precondition `(pre_c, pre_k)` representing "
                "`pre_c * x >= pre_k` for the Hoare triple `{P} x := a * x + b {post_c * x >= post_k}`."
            ),
            test_harness="""
# {P} x := 2*x + 3 {x >= 11}  => 2*x + 3 >= 11 => 2*x >= 8
pre_c, pre_k = hoare_wp_linear_assign(1, 11, 2, 3)
for x in range(-20, 21):
    assert (pre_c * x >= pre_k) == (1 * (2 * x + 3) >= 11)
# Negative multiplier flips direction naturally when kept as pre_c * x >= pre_k
pre_c2, pre_k2 = hoare_wp_linear_assign(-3, -6, 2, 1)
for x in range(-20, 21):
    assert (pre_c2 * x >= pre_k2) == (-3 * (2 * x + 1) >= -6)
# Zero assignment x := 5
pre_c3, pre_k3 = hoare_wp_linear_assign(2, 10, 0, 5)
for x in range(-5, 6):
    assert (pre_c3 * x >= pre_k3) == (2 * 5 >= 10)
pre_c4, pre_k4 = hoare_wp_linear_assign(2, 12, 0, 5)
for x in range(-5, 6):
    assert (pre_c4 * x >= pre_k4) == (2 * 5 >= 12)
""",
            reference_solution="""
def hoare_wp_linear_assign(post_c: int, post_k: int, a: int, b: int) -> tuple[int, int]:
    # post_c * (a * x + b) >= post_k  <=>  (post_c * a) * x >= post_k - post_c * b
    return (post_c * a, post_k - post_c * b)
""",
            buggy_mutant="""
def hoare_wp_linear_assign(post_c: int, post_k: int, a: int, b: int) -> tuple[int, int]:
    return (post_c * a, post_k + post_c * b)  # BUG: wrong sign on b substitution!
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_fm_11",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Monotonicity invariant checker with counterexample index",
            prompt=(
                "Write `check_monotonic_invariant(seq: list[int], allow_equal: bool = True) -> int | None` "
                "returning `None` if `seq` is monotonically non-decreasing (when `allow_equal=True`) or "
                "strictly increasing (when `allow_equal=False`), else returning the FIRST index `i >= 1` "
                "that violates the invariant."
            ),
            test_harness="""
assert check_monotonic_invariant([], True) is None
assert check_monotonic_invariant([1, 2, 2, 5], True) is None
assert check_monotonic_invariant([1, 2, 2, 5], False) == 2
assert check_monotonic_invariant([1, 3, 2, 4], True) == 2
assert check_monotonic_invariant([5], False) is None
""",
            reference_solution="""
def check_monotonic_invariant(seq: list[int], allow_equal: bool = True) -> int | None:
    for i in range(1, len(seq)):
        if allow_equal:
            if seq[i] < seq[i - 1]:
                return i
        else:
            if seq[i] <= seq[i - 1]:
                return i
    return None
""",
            buggy_mutant="""
def check_monotonic_invariant(seq: list[int], allow_equal: bool = True) -> int | None:
    for i in range(1, len(seq)):
        if seq[i] < seq[i - 1]:  # BUG: ignores allow_equal=False
            return i
    return None
""",
            difficulty=0.40,
        ),
        GoldTask(
            task_id="gold_fm_12",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Extended Euclidean Bezout identity witness",
            prompt=(
                "Write `extended_gcd_bezout(a: int, b: int) -> tuple[int, int, int]` returning `(g, x, y)` "
                "such that `g == math.gcd(a, b) >= 0` AND `a * x + b * y == g`, handling negative inputs and zeros."
            ),
            test_harness="""
import math
for a, b in [(240, 46), (-240, 46), (240, -46), (-240, -46), (0, -7), (-9, 0), (0, 0), (17, 31)]:
    g, x, y = extended_gcd_bezout(a, b)
    assert g == math.gcd(a, b) and g >= 0
    assert a * x + b * y == g
""",
            reference_solution="""
def extended_gcd_bezout(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t
""",
            buggy_mutant="""
def extended_gcd_bezout(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t  # BUG: returns negative gcd when inputs are negative!
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_fm_13",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="General Chinese Remainder Theorem (non-coprime moduli supported)",
            prompt=(
                "Write `crt_solve(congruences: list[tuple[int, int]]) -> tuple[int, int] | None` solving "
                "a system `x == r_i (mod m_i)` for positive moduli `m_i >= 1` (NOT necessarily pairwise coprime!). "
                "Return `(x, M)` with `0 <= x < M` where `M = lcm(m_i)`, or `None` if inconsistent. "
                "Empty list returns `(0, 1)`. Raise `ValueError` if any `m_i <= 0`."
            ),
            test_harness="""
assert crt_solve([]) == (0, 1)
assert crt_solve([(2, 3), (3, 5), (2, 7)]) == (23, 105)
# Non-coprime consistent: x == 3 mod 6, x == 1 mod 4 => x == 9 mod 12
assert crt_solve([(3, 6), (1, 4)]) == (9, 12)
# Non-coprime inconsistent: x == 2 mod 6, x == 1 mod 4
assert crt_solve([(2, 6), (1, 4)]) is None
try:
    crt_solve([(1, 0)])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def crt_solve(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:
    def egcd(a: int, b: int) -> tuple[int, int, int]:
        or_, r = a, b
        os_, s = 1, 0
        ot, t = 0, 1
        while r != 0:
            q = or_ // r
            or_, r = r, or_ - q * r
            os_, s = s, os_ - q * s
            ot, t = t, ot - q * t
        return or_, os_, ot

    x, m = 0, 1
    for r, mod in congruences:
        if mod <= 0:
            raise ValueError("modulus must be positive")
        r %= mod
        g, s, _ = egcd(m, mod)
        if (r - x) % g != 0:
            return None
        lcm = (m // g) * mod
        step = ((r - x) // g * s) % (mod // g)
        x = (x + m * step) % lcm
        m = lcm
    return x, m
""",
            buggy_mutant="""
def crt_solve(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:
    # BUG: assumes pairwise coprime moduli via pow(M_i, -1, m_i), crashes on non-coprime!
    M = 1
    for _, m in congruences:
        M *= m
    x = 0
    for r, m in congruences:
        mi = M // m
        x = (x + r * mi * pow(mi, -1, m)) % M
    return x, M
""",
            difficulty=0.70,
        ),
        GoldTask(
            task_id="gold_fm_14",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Red-Black tree structural invariant verifier",
            prompt=(
                "Write `verify_red_black_invariants(tree: tuple | None) -> bool` where each node is "
                "`None` (black NIL leaf) or `(color: str, key: int, left, right)` with `color in {'R', 'B'}`. "
                "Verify ALL 4 Red-Black invariants: (1) strict global BST order, (2) root is `'B'`, "
                "(3) no red node has a red child, (4) every root-to-NIL path has identical black-height."
            ),
            test_harness="""
assert verify_red_black_invariants(None) is True
valid = ("B", 10, ("R", 5, ("B", 2, None, None), ("B", 7, None, None)), ("B", 15, None, None))
assert verify_red_black_invariants(valid) is True
# Red root violation
assert verify_red_black_invariants(("R", 10, None, None)) is False
# Red-red child violation
bad_rr = ("B", 10, ("R", 5, ("R", 2, None, None), None), ("B", 15, None, None))
assert verify_red_black_invariants(bad_rr) is False
# Black-height mismatch
bad_bh = ("B", 10, ("B", 5, ("B", 2, None, None), None), ("B", 15, None, None))
assert verify_red_black_invariants(bad_bh) is False
""",
            reference_solution="""
def verify_red_black_invariants(tree: tuple | None) -> bool:
    if tree is None:
        return True
    if tree[0] != "B":
        return False

    def _check(node: tuple | None, lo: int | None, hi: int | None, parent_red: bool) -> int | None:
        if node is None:
            return 1
        color, key, left, right = node
        if color not in ("R", "B"):
            return None
        if lo is not None and key <= lo:
            return None
        if hi is not None and key >= hi:
            return None
        if color == "R" and parent_red:
            return None
        lh = _check(left, lo, key, color == "R")
        rh = _check(right, key, hi, color == "R")
        if lh is None or rh is None or lh != rh:
            return None
        return lh + (1 if color == "B" else 0)

    return _check(tree, None, None, False) is not None
""",
            buggy_mutant="""
def verify_red_black_invariants(tree: tuple | None) -> bool:
    if tree is None:
        return True
    if tree[0] != "B":
        return False
    # BUG: forgets to verify equal black-height!
    def _no_rr(node, p_red):
        if node is None: return True
        c, _, l, r = node
        if c == "R" and p_red: return False
        return _no_rr(l, c == "R") and _no_rr(r, c == "R")
    return _no_rr(tree, False)
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_fm_15",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="AC-3 arc consistency propagator for inequality constraints",
            prompt=(
                "Write `ac3_neq_propagate(domains: dict[str, set[int]], neq_edges: list[tuple[str, str]]) -> dict[str, set[int]] | None` "
                "running AC-3 arc consistency over binary `!=` constraints `(u, v)` without mutating the caller's "
                "input sets. Return the pruned domains dict, or `None` if any variable domain becomes empty."
            ),
            test_harness="""
orig = {"A": {1}, "B": {1, 2}, "C": {1, 2, 3}}
res = ac3_neq_propagate(orig, [("A", "B"), ("B", "C"), ("A", "C")])
assert res == {"A": {1}, "B": {2}, "C": {3}}
assert orig == {"A": {1}, "B": {1, 2}, "C": {1, 2, 3}}
# Unsatisfiable K3 over 2 colors after unit propagation
assert ac3_neq_propagate({"A": {1}, "B": {1, 2}, "C": {1, 2}}, [("A", "B"), ("B", "C"), ("A", "C")]) is None
# Self-inequality x != x has empty support
assert ac3_neq_propagate({"X": {1, 2}}, [("X", "X")]) is None
assert ac3_neq_propagate({"X": set()}, []) is None
""",
            reference_solution="""
from collections import deque

def ac3_neq_propagate(
    domains: dict[str, set[int]], neq_edges: list[tuple[str, str]]
) -> dict[str, set[int]] | None:
    doms = {k: set(v) for k, v in domains.items()}
    if any(not d for d in doms.values()):
        return None
    neighbors: dict[str, set[str]] = {k: set() for k in doms}
    q: deque[tuple[str, str]] = deque()
    for u, v in neq_edges:
        if u == v:
            return None
        neighbors[u].add(v)
        neighbors[v].add(u)
        q.append((u, v))
        q.append((v, u))

    while q:
        xi, xj = q.popleft()
        dj = doms[xj]
        to_remove = {a for a in doms[xi] if not any(b != a for b in dj)}
        if to_remove:
            doms[xi] -= to_remove
            if not doms[xi]:
                return None
            for xk in neighbors[xi]:
                if xk != xj:
                    q.append((xk, xi))
    return doms
""",
            buggy_mutant="""
def ac3_neq_propagate(domains: dict[str, set[int]], neq_edges: list[tuple[str, str]]) -> dict[str, set[int]] | None:
    doms = {k: set(v) for k, v in domains.items()}
    for u, v in neq_edges:  # BUG: single pass only, misses cascade B={2}->C={3} and self-loop!
        if len(doms[u]) == 1:
            doms[v] -= doms[u]
    return doms if all(doms.values()) else None
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_fm_16",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Exact power-of-two ceiling bitmask",
            prompt=(
                "Write `bitmask_power_of_two_ceil(n: int) -> int` returning the smallest power of two "
                "`>= n` (for `n <= 1`, return `1`). Must work for arbitrary-precision integers like `2**80 + 1`."
            ),
            test_harness="""
assert bitmask_power_of_two_ceil(-5) == 1
assert bitmask_power_of_two_ceil(0) == 1
assert bitmask_power_of_two_ceil(1) == 1
assert bitmask_power_of_two_ceil(16) == 16
assert bitmask_power_of_two_ceil(17) == 32
assert bitmask_power_of_two_ceil((1 << 80) + 1) == (1 << 81)
assert bitmask_power_of_two_ceil(1 << 80) == (1 << 80)
""",
            reference_solution="""
def bitmask_power_of_two_ceil(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()
""",
            buggy_mutant="""
def bitmask_power_of_two_ceil(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << n.bit_length()  # BUG: doubles exact powers of two (16 -> 32)!
""",
            difficulty=0.40,
        ),
        GoldTask(
            task_id="gold_fm_17",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Domain-separated SHA-256 Merkle inclusion proof verifier",
            prompt=(
                "Write `verify_merkle_proof(leaf_data: bytes, proof: list[tuple[str, str]], expected_root_hex: str) -> bool` "
                "where leaf hashes are `sha256(b'\\x00' + leaf_data)` and internal node hashes are "
                "`sha256(b'\\x01' + left_bytes + right_bytes)`. Each proof step is `(side, sibling_hex)` where "
                "`side == 'L'` means sibling is on the LEFT and `'R'` means sibling is on the RIGHT. "
                "Return `True` iff the computed root matches `expected_root_hex` using constant-time comparison."
            ),
            test_harness="""
import hashlib
def lh(b): return hashlib.sha256(b"\\x00" + b).digest()
def nh(l, r): return hashlib.sha256(b"\\x01" + l + r).digest()

h0, h1, h2, h3 = lh(b"a"), lh(b"b"), lh(b"c"), lh(b"d")
p01, p23 = nh(h0, h1), nh(h2, h3)
root = nh(p01, p23).hex()

assert verify_merkle_proof(b"b", [("L", h0.hex()), ("R", p23.hex())], root) is True
assert verify_merkle_proof(b"b", [("R", h0.hex()), ("R", p23.hex())], root) is False
assert verify_merkle_proof(b"x", [("L", h0.hex()), ("R", p23.hex())], root) is False
assert verify_merkle_proof(b"a", [], h0.hex()) is True
assert verify_merkle_proof(b"b", [("X", h0.hex())], root) is False
""",
            reference_solution="""
import hashlib
import hmac

def verify_merkle_proof(
    leaf_data: bytes, proof: list[tuple[str, str]], expected_root_hex: str
) -> bool:
    cur = hashlib.sha256(b"\\x00" + leaf_data).digest()
    for side, sib_hex in proof:
        if side not in ("L", "R"):
            return False
        try:
            sib = bytes.fromhex(sib_hex)
        except ValueError:
            return False
        if len(sib) != 32:
            return False
        if side == "L":
            cur = hashlib.sha256(b"\\x01" + sib + cur).digest()
        else:
            cur = hashlib.sha256(b"\\x01" + cur + sib).digest()
    return hmac.compare_digest(cur.hex(), expected_root_hex.lower())
""",
            buggy_mutant="""
import hashlib

def verify_merkle_proof(leaf_data: bytes, proof: list[tuple[str, str]], expected_root_hex: str) -> bool:
    cur = hashlib.sha256(leaf_data).digest()  # BUG: omits domain separation bytes \\x00 / \\x01!
    for side, sib_hex in proof:
        sib = bytes.fromhex(sib_hex)
        cur = hashlib.sha256(sib + cur if side == "L" else cur + sib).digest()
    return cur.hex() == expected_root_hex
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_fm_18",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Directed graph cycle witness extractor",
            prompt=(
                "Write `detect_cycle_directed_witness(n: int, edges: list[tuple[int, int]]) -> list[int] | None` "
                "returning an actual simple directed cycle `[v0, v1, ..., vk, v0]` (where every consecutive pair "
                "`(v_i, v_{i+1})` is an edge in `edges` and `v0..vk` are distinct) if a cycle exists, or `None` if DAG."
            ),
            test_harness="""
def _verify_cycle(edges, cyc):
    es = set(edges)
    assert cyc is not None and len(cyc) >= 2 and cyc[0] == cyc[-1]
    assert len(set(cyc[:-1])) == len(cyc) - 1
    for a, b in zip(cyc, cyc[1:]):
        assert (a, b) in es

assert detect_cycle_directed_witness(4, [(0, 1), (1, 2), (2, 3), (0, 3)]) is None
e1 = [(0, 1), (1, 2), (2, 3), (3, 1)]
_verify_cycle(e1, detect_cycle_directed_witness(4, e1))
e2 = [(0, 1), (2, 2)]
_verify_cycle(e2, detect_cycle_directed_witness(3, e2))
assert detect_cycle_directed_witness(0, []) is None
""",
            reference_solution="""
def detect_cycle_directed_witness(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    state = [0] * n  # 0=unvisited, 1=visiting, 2=done
    parent = [-1] * n

    for start in range(n):
        if state[start] != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, idx + 1)
                v = adj[u][idx]
                if state[v] == 0:
                    parent[v] = u
                    state[v] = 1
                    stack.append((v, 0))
                elif state[v] == 1:
                    cyc = [v]
                    cur = u
                    while cur != v:
                        cyc.append(cur)
                        cur = parent[cur]
                    cyc.append(v)
                    cyc.reverse()
                    return cyc
            else:
                state[u] = 2
                stack.pop()
    return None
""",
            buggy_mutant="""
def detect_cycle_directed_witness(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    # BUG: treats undirected diamond (0->1, 0->2, 1->3, 2->3) as a cycle!
    seen = set()
    for u, v in edges:
        if v in seen:
            return [u, v, u]
        seen.add(u)
        seen.add(v)
    return None
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_fm_19",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Box-constrained linear inequality feasibility & validity checker",
            prompt=(
                "Write `check_linear_inequality_box(coeffs: list[float], rhs: float, bounds: list[tuple[float, float]]) -> tuple[bool, bool]` "
                "returning `(is_feasible, is_always_valid)` for `sum(c_i * x_i) <= rhs` over the box `lo_i <= x_i <= hi_i`. "
                "Raise `ValueError` if lengths mismatch or any `lo_i > hi_i`."
            ),
            test_harness="""
# 2*x - 3*y <= 1 over x in [0, 2], y in [1, 3]: min = 2*0 - 3*3 = -9, max = 2*2 - 3*1 = 1
assert check_linear_inequality_box([2.0, -3.0], 1.0, [(0.0, 2.0), (1.0, 3.0)]) == (True, True)
assert check_linear_inequality_box([2.0, -3.0], 0.0, [(0.0, 2.0), (1.0, 3.0)]) == (True, False)
assert check_linear_inequality_box([2.0, -3.0], -10.0, [(0.0, 2.0), (1.0, 3.0)]) == (False, False)
assert check_linear_inequality_box([], 0.0, []) == (True, True)
try:
    check_linear_inequality_box([1.0], 0.0, [(2.0, 1.0)])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def check_linear_inequality_box(
    coeffs: list[float], rhs: float, bounds: list[tuple[float, float]]
) -> tuple[bool, bool]:
    if len(coeffs) != len(bounds):
        raise ValueError("length mismatch")
    min_val = 0.0
    max_val = 0.0
    for c, (lo, hi) in zip(coeffs, bounds):
        if lo > hi:
            raise ValueError("inverted bound")
        if c >= 0:
            min_val += c * lo
            max_val += c * hi
        else:
            min_val += c * hi
            max_val += c * lo
    return (min_val <= rhs, max_val <= rhs)
""",
            buggy_mutant="""
def check_linear_inequality_box(coeffs: list[float], rhs: float, bounds: list[tuple[float, float]]) -> tuple[bool, bool]:
    # BUG: ignores negative coefficient sign flip!
    min_val = sum(c * lo for c, (lo, hi) in zip(coeffs, bounds))
    max_val = sum(c * hi for c, (lo, hi) in zip(coeffs, bounds))
    return (min_val <= rhs, max_val <= rhs)
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_fm_20",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Bounded reachability safety model checker",
            prompt=(
                "Write `verify_safety_reachability(init_states: set[str], transitions: dict[str, list[str]], bad_states: set[str], max_steps: int) -> list[str] | None` "
                "performing BFS up to `max_steps` transitions. Return `None` if no state in `bad_states` is "
                "reachable within `<= max_steps` steps, else return a shortest counterexample trace `[s0, ..., sk]` "
                "starting in `init_states` and ending in `bad_states`."
            ),
            test_harness="""
tr = {"S0": ["S1", "S2"], "S1": ["S3"], "S2": ["S4"], "S3": ["BAD"], "S4": ["S0"]}
assert verify_safety_reachability({"S0"}, tr, {"BAD"}, 2) is None
trace = verify_safety_reachability({"S0"}, tr, {"BAD"}, 3)
assert trace == ["S0", "S1", "S3", "BAD"]
assert verify_safety_reachability({"BAD"}, tr, {"BAD"}, 0) == ["BAD"]
assert verify_safety_reachability({"S0"}, {"S0": ["S0"]}, {"BAD"}, 10) is None
""",
            reference_solution="""
from collections import deque

def verify_safety_reachability(
    init_states: set[str],
    transitions: dict[str, list[str]],
    bad_states: set[str],
    max_steps: int,
) -> list[str] | None:
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    q: deque[tuple[str, list[str]]] = deque()
    visited: set[str] = set()
    for s in sorted(init_states):
        if s in bad_states:
            return [s]
        visited.add(s)
        q.append((s, [s]))
    while q:
        cur, path = q.popleft()
        if len(path) - 1 >= max_steps:
            continue
        for nxt in transitions.get(cur, []):
            if nxt in bad_states:
                return path + [nxt]
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, path + [nxt]))
    return None
""",
            buggy_mutant="""
def verify_safety_reachability(init_states, transitions, bad_states, max_steps):
    # BUG: misses initial state already in bad_states and off-by-one max_steps!
    for s in init_states:
        for nxt in transitions.get(s, []):
            if nxt in bad_states:
                return [s, nxt]
    return None
""",
            difficulty=0.55,
        ),
    ]


# ===========================================================================
# Track 4: security_and_parser_hardening (20 adversarial security tasks)
# ===========================================================================

def _track4_security_and_parser_hardening() -> list[GoldTask]:
    t = "security_and_parser_hardening"
    return [
        GoldTask(
            task_id="gold_sec_01",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Path traversal & sibling-prefix safe path join",
            prompt=(
                "Write `safe_join_under_root(root: str, rel_path: str) -> str` returning the normalized "
                "POSIX-resolved path inside `root`, raising `ValueError` on ANY traversal attempt: "
                "empty `rel_path`, NUL bytes, backslashes, absolute paths, `..` escaping `root`, or "
                "sibling-prefix spoofing (`/app/data_evil` vs `/app/data`)."
            ),
            test_harness="""
assert safe_join_under_root("/app/data", "sub/file.txt") == "/app/data/sub/file.txt"
assert safe_join_under_root("/app/data", "a/b/../c.txt") == "/app/data/a/c.txt"
for bad in ["../etc/passwd", "/etc/passwd", "../data_evil/x", "a\\x00b", "a\\\\b", ""]:
    try:
        safe_join_under_root("/app/data", bad)
        assert False, f"should reject {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
import posixpath

def safe_join_under_root(root: str, rel_path: str) -> str:
    if not rel_path or "\\x00" in rel_path or "\\\\" in rel_path or rel_path.startswith("/"):
        raise ValueError("unsafe relative path")
    root_norm = posixpath.normpath(root)
    joined = posixpath.normpath(posixpath.join(root_norm, rel_path))
    if joined != root_norm and not joined.startswith(root_norm.rstrip("/") + "/"):
        raise ValueError("path escapes root")
    return joined
""",
            buggy_mutant="""
import posixpath

def safe_join_under_root(root: str, rel_path: str) -> str:
    # BUG: prefix check without trailing slash allows sibling `/app/data_evil`!
    joined = posixpath.normpath(posixpath.join(root, rel_path))
    if not joined.startswith(root):
        raise ValueError("escape")
    return joined
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_sec_02",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Constant-time token verifier",
            prompt=(
                "Write `constant_time_token_eq(a: str | None, b: str | None) -> bool` returning `True` "
                "iff both `a` and `b` are non-empty `str` values equal in UTF-8 bytes using `hmac.compare_digest`."
            ),
            test_harness="""
assert constant_time_token_eq("secret-123", "secret-123") is True
assert constant_time_token_eq("secret-123", "secret-124") is False
assert constant_time_token_eq("", "") is False
assert constant_time_token_eq(None, "abc") is False
assert constant_time_token_eq("café", "café") is True
""",
            reference_solution="""
import hmac

def constant_time_token_eq(a: str | None, b: str | None) -> bool:
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
""",
            buggy_mutant="""
def constant_time_token_eq(a: str | None, b: str | None) -> bool:
    return a == b  # BUG: accepts empty strings and None == None!
""",
            difficulty=0.40,
        ),
        GoldTask(
            task_id="gold_sec_03",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict SQL identifier allowlist sanitizer",
            prompt=(
                "Write `sanitize_sql_identifier(ident: str) -> str` validating that `ident` matches "
                "strict ASCII `^[A-Za-z_][A-Za-z0-9_]{0,62}$` AND is NOT a reserved SQL keyword "
                "(`SELECT`, `DROP`, `UNION`, `DELETE`, `INSERT`, `UPDATE`, `WHERE`, `FROM`, `TABLE`, "
                "case-insensitive). Return the validated identifier or raise `ValueError`."
            ),
            test_harness="""
assert sanitize_sql_identifier("user_id_2") == "user_id_2"
assert sanitize_sql_identifier("_private_col") == "_private_col"
for bad in ["", "1bad", "users; DROP TABLE x", "select", "DROP", "a" * 64, "col\\n", "usér"]:
    try:
        sanitize_sql_identifier(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
import re

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}\\Z")
_SQL_RESERVED = frozenset({"SELECT", "DROP", "UNION", "DELETE", "INSERT", "UPDATE", "WHERE", "FROM", "TABLE"})

def sanitize_sql_identifier(ident: str) -> str:
    if not isinstance(ident, str) or not _SQL_IDENT_RE.match(ident):
        raise ValueError("invalid SQL identifier")
    if ident.upper() in _SQL_RESERVED:
        raise ValueError("reserved SQL keyword")
    return ident
""",
            buggy_mutant="""
import re

def sanitize_sql_identifier(ident: str) -> str:
    # BUG: `$` allows trailing newline and forgets reserved keywords / length cap!
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", ident):
        raise ValueError("bad")
    return ident
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sec_04",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Option-injection safe argv builder",
            prompt=(
                "Write `build_safe_argv(cmd: str, positional_args: list[str]) -> list[str]` returning "
                "`[cmd, '--', *positional_args]` (always inserting `'--'` before untrusted positional "
                "arguments so filenames like `-rf` cannot be parsed as flags). Raise `ValueError` if "
                "`cmd` is empty or contains whitespace/slash/NUL, or if any argument contains NUL or control chars (`ord < 32`)."
            ),
            test_harness="""
assert build_safe_argv("grep", ["-e", "file.txt"]) == ["grep", "--", "-e", "file.txt"]
assert build_safe_argv("cat", []) == ["cat", "--"]
for bad_cmd in ["", "rm -rf", "/bin/sh", "a\\x00b"]:
    try:
        build_safe_argv(bad_cmd, ["x"])
        assert False
    except ValueError:
        pass
try:
    build_safe_argv("cat", ["ok", "bad\\x00arg"])
    assert False
except ValueError:
    pass
try:
    build_safe_argv("cat", ["bad\\narg"])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def build_safe_argv(cmd: str, positional_args: list[str]) -> list[str]:
    if not cmd or any(c.isspace() or c in ("/", "\\\\", "\\x00") or ord(c) < 32 for c in cmd):
        raise ValueError("unsafe command")
    for arg in positional_args:
        if any(ord(c) < 32 for c in arg):
            raise ValueError("control character in argument")
    return [cmd, "--", *positional_args]
""",
            buggy_mutant="""
def build_safe_argv(cmd: str, positional_args: list[str]) -> list[str]:
    return [cmd, *positional_args]  # BUG: omits '--' option-injection guard and validation!
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sec_05",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="SSRF outbound URL validator",
            prompt=(
                "Write `validate_outbound_url(url: str) -> bool` returning `True` ONLY for public "
                "`http://` or `https://` URLs with no embedded userinfo (`user@host`), no `localhost` "
                "or `.local`/`.internal` hostname, and (when host is an IP literal) rejecting ALL "
                "private, loopback, link-local, multicast, unspecified, or reserved IPv4/IPv6 addresses "
                "(including `169.254.169.254`, `127.0.0.1`, `10.0.0.1`, `[::1]`, `[::ffff:127.0.0.1]`)."
            ),
            test_harness="""
assert validate_outbound_url("https://api.example.com/v1/data") is True
assert validate_outbound_url("http://93.184.216.34/index.html") is True
for bad in [
    "file:///etc/passwd",
    "gopher://127.0.0.1:6379/",
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1:18307/v1",
    "http://localhost/admin",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "https://user:pass@example.com/",
    "http://10.0.0.5/",
]:
    assert validate_outbound_url(bad) is False, f"should block {bad}"
""",
            reference_solution="""
import ipaddress
from urllib.parse import urlparse

def validate_outbound_url(url: str) -> bool:
    try:
        p = urlparse(url)
    except Exception:
        return False
    if p.scheme not in ("http", "https"):
        return False
    if p.username is not None or p.password is not None:
        return False
    host = (p.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global
""",
            buggy_mutant="""
from urllib.parse import urlparse

def validate_outbound_url(url: str) -> bool:
    p = urlparse(url)
    # BUG: only blocks literal 'localhost' and '127.0.0.1', misses IMDS 169.254.169.254, IPv6, userinfo!
    return p.scheme in ("http", "https") and p.hostname not in (None, "localhost", "127.0.0.1")
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sec_06",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Byte-and-depth bounded JSON parser (anti-DoS)",
            prompt=(
                "Write `parse_bounded_json(raw: str, max_bytes: int, max_depth: int)` that rejects "
                "inputs exceeding `max_bytes` UTF-8 bytes OR nesting depth exceeding `max_depth` "
                "(raising `ValueError` BEFORE calling `json.loads` on deep payloads like `'[' * 5000 + ']' * 5000`). "
                "Depth of a scalar is 0; `[1]` or `{\"a\": 1}` has depth 1; `[{\"a\": [1]}]` has depth 3."
            ),
            test_harness="""
assert parse_bounded_json('{"a": [1, 2]}', 100, 2) == {"a": [1, 2]}
assert parse_bounded_json('"hello [ [ [ [ ["', 100, 1) == "hello [ [ [ [ ["
try:
    parse_bounded_json('{"a": [1, [2]]}', 100, 2)
    assert False
except ValueError:
    pass
try:
    parse_bounded_json("[" * 4000 + "]" * 4000, 10000, 10)
    assert False
except ValueError:
    pass
try:
    parse_bounded_json('{"k": "1234567890"}', 10, 5)
    assert False
except ValueError:
    pass
""",
            reference_solution=r"""
import json

def parse_bounded_json(raw: str, max_bytes: int, max_depth: int):
    if len(raw.encode("utf-8")) > max_bytes:
        raise ValueError("JSON exceeds max_bytes")
    depth = 0
    in_str = False
    esc = False
    for ch in raw:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON exceeds max_depth")
        elif ch in "}]":
            depth -= 1
    return json.loads(raw)
""",
            buggy_mutant="""
import json

def parse_bounded_json(raw: str, max_bytes: int, max_depth: int):
    # BUG: counts brackets inside strings too!
    depth = 0
    for ch in raw:
        if ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("too deep")
        elif ch in "}]":
            depth -= 1
    return json.loads(raw)
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sec_07",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="HTTP header CRLF & CTL injection validator",
            prompt=(
                "Write `validate_http_header_value(value: str) -> str` rejecting any value containing "
                "CR (`\\r`), LF (`\\n`), NUL (`\\x00`), or any other ASCII control character (`ord < 32` "
                "except horizontal tab `\\t`, or `ord == 127`), or leading/trailing whitespace. "
                "Return the valid string or raise `ValueError`."
            ),
            test_harness="""
assert validate_http_header_value("application/json; charset=utf-8") == "application/json; charset=utf-8"
assert validate_http_header_value("a\\tb") == "a\\tb"
for bad in ["ok\\r\\nSet-Cookie: evil=1", "ok\\nnext", "a\\x00b", "a\\x7fb", " leading", "trailing "]:
    try:
        validate_http_header_value(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
def validate_http_header_value(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("header value must be str")
    if value != value.strip(" \\t"):
        raise ValueError("leading/trailing whitespace")
    for ch in value:
        o = ord(ch)
        if o == 127 or (o < 32 and ch != "\\t"):
            raise ValueError("illegal control character in header")
    return value
""",
            buggy_mutant="""
def validate_http_header_value(value: str) -> str:
    if "\\r\\n" in value:  # BUG: misses lone \\n, \\r, \\x00, \\x7f, whitespace!
        raise ValueError("crlf")
    return value
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sec_08",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="HTTP request-smuggling strict Content-Length parser",
            prompt=(
                "Write `parse_content_length_strict(headers: list[tuple[str, str]]) -> int | None` "
                "scanning HTTP `(name, value)` header pairs (case-insensitive). Return `None` if no "
                "`Content-Length` header is present. If `Transfer-Encoding` is ALSO present, raise `ValueError` "
                "(CL.TE smuggling guard). If multiple `Content-Length` headers exist (or comma-separated values) "
                "and differ, raise `ValueError`. Values must be strict ASCII digits (`^[0-9]+$`; no `+`, `-`, spaces)."
            ),
            test_harness="""
assert parse_content_length_strict([("Host", "example.com")]) is None
assert parse_content_length_strict([("content-length", "42")]) == 42
assert parse_content_length_strict([("Content-Length", "10"), ("content-length", "10")]) == 10
for bad in [
    [("Content-Length", "10"), ("Content-Length", "20")],
    [("Content-Length", "10"), ("Transfer-Encoding", "chunked")],
    [("Content-Length", "+10")],
    [("Content-Length", "-1")],
    [("Content-Length", "10, 20")],
]:
    try:
        parse_content_length_strict(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
def parse_content_length_strict(headers: list[tuple[str, str]]) -> int | None:
    has_te = any(k.strip().lower() == "transfer-encoding" for k, _ in headers)
    cls: list[int] = []
    for k, v in headers:
        if k.strip().lower() == "content-length":
            if has_te:
                raise ValueError("both Content-Length and Transfer-Encoding present")
            raw = v.strip()
            if not raw or not raw.isascii() or not raw.isdigit():
                raise ValueError(f"invalid Content-Length: {v!r}")
            cls.append(int(raw))
    if not cls:
        return None
    if len(set(cls)) > 1:
        raise ValueError("conflicting duplicate Content-Length headers")
    return cls[0]
""",
            buggy_mutant="""
def parse_content_length_strict(headers: list[tuple[str, str]]) -> int | None:
    d = {k.lower(): v for k, v in headers}  # BUG: overwrites duplicate CL, accepts +10 and TE!
    return int(d["content-length"]) if "content-length" in d else None
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sec_09",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict HTML entity escaper",
            prompt=(
                "Write `escape_html_strict(text: str) -> str` escaping `&` -> `&amp;`, `<` -> `&lt;`, "
                "`>` -> `&gt;`, `\"` -> `&quot;`, and `'` -> `&#x27;` in exact single-pass order."
            ),
            test_harness="""
assert escape_html_strict('<script>alert("x" & \\'y\\')</script>') == '&lt;script&gt;alert(&quot;x&quot; &amp; &#x27;y&#x27;)&lt;/script&gt;'
assert escape_html_strict("&lt;") == "&amp;lt;"
assert escape_html_strict("") == ""
assert escape_html_strict("plain 123") == "plain 123"
""",
            reference_solution="""
def escape_html_strict(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )
""",
            buggy_mutant="""
def escape_html_strict(text: str) -> str:
    # BUG: replaces & AFTER <, double-escaping &lt; into &amp;lt;!
    return text.replace("<", "&lt;").replace(">", "&gt;").replace("&", "&amp;")
""",
            difficulty=0.40,
        ),
        GoldTask(
            task_id="gold_sec_10",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="ZipSlip / TarSlip archive member validator",
            prompt=(
                "Write `validate_tar_member_path(member_name: str) -> bool` returning `True` ONLY if "
                "`member_name` is a safe relative archive path: non-empty, no leading `/`, no Windows "
                "drive prefix (`C:`), no backslashes, no NUL bytes, and no `..` path component."
            ),
            test_harness="""
assert validate_tar_member_path("pkg/src/main.py") is True
assert validate_tar_member_path("file..name.txt") is True
for bad in ["", "/etc/passwd", "../evil.sh", "a/b/../../c", "C:evil.txt", "a\\\\b", "a\\x00b", ".."]:
    assert validate_tar_member_path(bad) is False, f"should reject {bad!r}"
""",
            reference_solution="""
import re

def validate_tar_member_path(member_name: str) -> bool:
    if not member_name or member_name.startswith("/") or "\\\\" in member_name or "\\x00" in member_name:
        return False
    if re.match(r"^[A-Za-z]:", member_name):
        return False
    parts = member_name.split("/")
    if any(p == ".." for p in parts):
        return False
    return True
""",
            buggy_mutant="""
def validate_tar_member_path(member_name: str) -> bool:
    # BUG: naive `".." in member_name` falsely rejects valid `"file..name.txt"` and misses leading `/`!
    return ".." not in member_name
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sec_11",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Credential & API token log redactor",
            prompt=(
                "Write `redact_secrets_in_text(text: str) -> str` replacing any occurrences of "
                "`Bearer <token>` (keeping `Bearer [REDACTED]`), OpenAI keys `sk-[A-Za-z0-9_-]{12,}`, "
                "GitHub tokens `ghp_[A-Za-z0-9]{16,}`, AWS keys `AKIA[0-9A-Z]{16}`, and `password=<non-space>` "
                "(keeping `password=[REDACTED]`) with `[REDACTED]` while leaving benign text intact."
            ),
            test_harness="""
s = "Auth: Bearer tok_abc12345 key=sk-proj_1234567890ab gh=ghp_1234567890abcdef aws=AKIAIOSFODNN7EXAMPLE password=s3cr3t user=alice"
r = redact_secrets_in_text(s)
assert "tok_abc12345" not in r and "Bearer [REDACTED]" in r
assert "sk-proj_1234567890ab" not in r
assert "ghp_1234567890abcdef" not in r
assert "AKIAIOSFODNN7EXAMPLE" not in r
assert "s3cr3t" not in r and "password=[REDACTED]" in r
assert "user=alice" in r
""",
            reference_solution="""
import re

def redact_secrets_in_text(text: str) -> str:
    text = re.sub(r"(Bearer\\s+)\\S+", r"\\1[REDACTED]", text)
    text = re.sub(r"\\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", text)
    text = re.sub(r"\\bghp_[A-Za-z0-9]{16,}", "[REDACTED]", text)
    text = re.sub(r"\\bAKIA[0-9A-Z]{16}\\b", "[REDACTED]", text)
    text = re.sub(r"(password=)\\S+", r"\\1[REDACTED]", text, flags=re.IGNORECASE)
    return text
""",
            buggy_mutant="""
def redact_secrets_in_text(text: str) -> str:
    return text.replace("sk-", "[REDACTED]")  # BUG: leaves Bearer/ghp/AKIA/password & token tail exposed!
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sec_12",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict bounded binary TLV frame parser",
            prompt=(
                "Write `parse_bounded_tlv(data: bytes, max_items: int) -> list[tuple[int, bytes]]` "
                "parsing concatenated records of `(1-byte type, 2-byte big-endian unsigned length, value bytes)`. "
                "Raise `ValueError` on truncated headers, truncated values, or if item count exceeds `max_items`."
            ),
            test_harness="""
buf = bytes([1, 0, 3]) + b"abc" + bytes([2, 0, 0]) + bytes([7, 0, 2]) + b"xy"
assert parse_bounded_tlv(buf, 5) == [(1, b"abc"), (2, b""), (7, b"xy")]
assert parse_bounded_tlv(b"", 5) == []
for bad, cap in [(bytes([1, 0]), 5), (bytes([1, 0, 5]) + b"ab", 5), (buf, 2)]:
    try:
        parse_bounded_tlv(bad, cap)
        assert False
    except ValueError:
        pass
""",
            reference_solution="""
def parse_bounded_tlv(data: bytes, max_items: int) -> list[tuple[int, bytes]]:
    if max_items < 0:
        raise ValueError("max_items must be >= 0")
    out: list[tuple[int, bytes]] = []
    pos = 0
    n = len(data)
    while pos < n:
        if len(out) >= max_items:
            raise ValueError("exceeded max_items")
        if pos + 3 > n:
            raise ValueError("truncated TLV header")
        t = data[pos]
        length = (data[pos + 1] << 8) | data[pos + 2]
        pos += 3
        if pos + length > n:
            raise ValueError("truncated TLV payload")
        out.append((t, data[pos : pos + length]))
        pos += length
    return out
""",
            buggy_mutant="""
def parse_bounded_tlv(data: bytes, max_items: int) -> list[tuple[int, bytes]]:
    out = []
    pos = 0
    while pos + 3 <= len(data):  # BUG: silently ignores trailing truncated header & truncated payload!
        t = data[pos]
        length = (data[pos + 1] << 8) | data[pos + 2]
        pos += 3
        out.append((t, data[pos : pos + length]))
        pos += length
    return out
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sec_13",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="JWT header algorithm allowlist guard (alg:none defense)",
            prompt=(
                "Write `validate_jwt_header_alg(header_json: str, allowed_algs: set[str]) -> str` "
                "parsing a JSON object header, rejecting non-JSON, non-dict, missing/non-string `alg`, "
                "`alg` equal to `'none'` (case-insensitive) even if accidentally in `allowed_algs`, or "
                "`alg` not in `allowed_algs`. Return the validated `alg` or raise `ValueError`."
            ),
            test_harness="""
assert validate_jwt_header_alg('{"alg": "EdDSA", "typ": "JWT"}', {"EdDSA", "ES256"}) == "EdDSA"
for hdr, algs in [
    ('{"alg": "none"}', {"none", "HS256"}),
    ('{"alg": "NONE"}', {"NONE", "HS256"}),
    ('{"alg": "HS256"}', {"RS256"}),
    ('[]', {"RS256"}),
    ('{}', {"RS256"}),
    ('not-json', {"RS256"}),
]:
    try:
        validate_jwt_header_alg(hdr, algs)
        assert False
    except ValueError:
        pass
""",
            reference_solution="""
import json

def validate_jwt_header_alg(header_json: str, allowed_algs: set[str]) -> str:
    try:
        obj = json.loads(header_json)
    except Exception as exc:
        raise ValueError("invalid JSON header") from exc
    if not isinstance(obj, dict):
        raise ValueError("JWT header must be a JSON object")
    alg = obj.get("alg")
    if not isinstance(alg, str) or not alg:
        raise ValueError("missing alg")
    if alg.strip().lower() == "none":
        raise ValueError("alg=none is strictly forbidden")
    if alg not in allowed_algs:
        raise ValueError(f"disallowed alg: {alg!r}")
    return alg
""",
            buggy_mutant="""
import json

def validate_jwt_header_alg(header_json: str, allowed_algs: set[str]) -> str:
    obj = json.loads(header_json)
    alg = obj.get("alg")
    if alg in allowed_algs:  # BUG: allows alg='none' if in allowed_algs and crashes on non-dict!
        return alg
    raise ValueError("bad")
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sec_14",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict email address syntax & CRLF validator",
            prompt=(
                "Write `normalize_and_check_email(addr: str) -> str` validating an email address: "
                "no whitespace/CRLF/control chars, total length `<= 254`, exactly one `@`, non-empty local "
                "part (`<= 64` chars, no leading/trailing/consecutive `.`, allowed `[A-Za-z0-9._+-]`), "
                "non-empty domain with at least one `.` and valid labels `[A-Za-z0-9-]` (no leading/trailing `-`). "
                "Return `local + '@' + domain.lower()` or raise `ValueError`."
            ),
            test_harness="""
assert normalize_and_check_email("Alice.Smith+tag@Example.COM") == "Alice.Smith+tag@example.com"
for bad in [
    "bad\\r\\nBcc: evil@x.com",
    "a@b@c.com",
    ".alice@example.com",
    "alice..bob@example.com",
    "alice@localhost",
    "alice@-bad.com",
    "a" * 65 + "@example.com",
]:
    try:
        normalize_and_check_email(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
import re

_LOCAL_RE = re.compile(r"^[A-Za-z0-9._+-]+\\Z")
_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\\Z")

def normalize_and_check_email(addr: str) -> str:
    if not isinstance(addr, str) or len(addr) > 254 or any(ord(c) <= 32 for c in addr):
        raise ValueError("invalid email")
    if addr.count("@") != 1:
        raise ValueError("must have exactly one @")
    local, domain = addr.split("@")
    if not (1 <= len(local) <= 64) or not _LOCAL_RE.match(local):
        raise ValueError("invalid local part")
    if local.startswith(".") or local.endswith(".") or ".." in local:
        raise ValueError("invalid dots in local part")
    domain_l = domain.lower()
    labels = domain_l.split(".")
    if len(labels) < 2 or not all(_LABEL_RE.match(lbl) for lbl in labels):
        raise ValueError("invalid domain")
    return f"{local}@{domain_l}"
""",
            buggy_mutant="""
def normalize_and_check_email(addr: str) -> str:
    if "@" not in addr or "." not in addr.split("@")[-1]:
        raise ValueError("bad")
    return addr.lower()  # BUG: allows CRLF, double @, consecutive dots, lowercases local part!
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sec_15",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Exact sliding-window rate limiter check",
            prompt=(
                "Write `check_rate_limit_sliding_window(timestamps: list[float], now: float, window_sec: float, limit: int) -> tuple[bool, int]` "
                "counting how many timestamps lie in `(now - window_sec, now]` (strictly greater than "
                "`now - window_sec` and `<= now`; ignore future timestamps `> now`). Return `(allowed, active_count)` "
                "where `allowed` is `active_count < limit`. Raise `ValueError` if `window_sec <= 0` or `limit < 0`."
            ),
            test_harness="""
assert check_rate_limit_sliding_window([1.0, 5.0, 9.5, 10.0], 10.0, 5.0, 3) == (True, 2)
assert check_rate_limit_sliding_window([5.1, 8.0, 10.0], 10.0, 5.0, 3) == (False, 3)
assert check_rate_limit_sliding_window([10.0, 15.0], 10.0, 5.0, 2) == (True, 1)
assert check_rate_limit_sliding_window([], 10.0, 5.0, 0) == (False, 0)
try:
    check_rate_limit_sliding_window([], 10.0, 0.0, 5)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def check_rate_limit_sliding_window(
    timestamps: list[float], now: float, window_sec: float, limit: int
) -> tuple[bool, int]:
    if window_sec <= 0 or limit < 0:
        raise ValueError("invalid window_sec or limit")
    cutoff = now - window_sec
    active = sum(1 for ts in timestamps if cutoff < ts <= now)
    return (active < limit, active)
""",
            buggy_mutant="""
def check_rate_limit_sliding_window(timestamps, now, window_sec, limit):
    cutoff = now - window_sec
    active = sum(1 for ts in timestamps if ts >= cutoff)  # BUG: includes boundary == cutoff AND future > now!
    return (active <= limit, active)
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sec_16",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Constant-time HMAC-SHA256 signature verifier",
            prompt=(
                "Write `verify_hmac_sha256_signature(secret: bytes, payload: bytes, sig_hex: str) -> bool` "
                "verifying a 64-char hex HMAC-SHA256 digest (case-insensitive) in constant time. "
                "Reject empty `secret`, wrong length, or non-hex characters cleanly (returning `False`)."
            ),
            test_harness="""
import hmac, hashlib
sec = b"super-secret-key"
msg = b"payload-body"
good = hmac.new(sec, msg, hashlib.sha256).hexdigest()
assert verify_hmac_sha256_signature(sec, msg, good) is True
assert verify_hmac_sha256_signature(sec, msg, good.upper()) is True
assert verify_hmac_sha256_signature(sec, msg, "0" * 64) is False
assert verify_hmac_sha256_signature(sec, msg, "zzzz") is False
assert verify_hmac_sha256_signature(b"", msg, hmac.new(b"", msg, hashlib.sha256).hexdigest()) is False
""",
            reference_solution="""
import hashlib
import hmac

def verify_hmac_sha256_signature(secret: bytes, payload: bytes, sig_hex: str) -> bool:
    if not secret or not isinstance(sig_hex, str) or len(sig_hex) != 64:
        return False
    try:
        provided = bytes.fromhex(sig_hex)
    except ValueError:
        return False
    expected = hmac.new(secret, payload, hashlib.sha256).digest()
    return hmac.compare_digest(expected, provided)
""",
            buggy_mutant="""
import hashlib, hmac

def verify_hmac_sha256_signature(secret: bytes, payload: bytes, sig_hex: str) -> bool:
    # BUG: accepts empty secret and fails on uppercase hex!
    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return expected == sig_hex
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sec_17",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Bounded RFC-4180 quoted CSV line parser",
            prompt=(
                "Write `parse_csv_line_safe(line: str, max_fields: int) -> list[str]` parsing a single "
                "CSV line supporting double-quoted fields containing commas and escaped `\"\"` quotes. "
                "Raise `ValueError` on unclosed quotes, unexpected characters after a closing quote, "
                "or if field count exceeds `max_fields`."
            ),
            test_harness="""
assert parse_csv_line_safe('a,"b,c","d""e",', 5) == ["a", "b,c", 'd"e', ""]
assert parse_csv_line_safe("", 5) == [""]
for bad, cap in [('"unclosed', 5), ('"abc"def,g', 5), ("a,b,c,d", 3)]:
    try:
        parse_csv_line_safe(bad, cap)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
def parse_csv_line_safe(line: str, max_fields: int) -> list[str]:
    if max_fields < 1:
        raise ValueError("max_fields must be >= 1")
    fields: list[str] = []
    i = 0
    n = len(line)
    while True:
        if len(fields) >= max_fields:
            raise ValueError("exceeded max_fields")
        if i < n and line[i] == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if line[i] == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(line[i])
                    i += 1
            if not closed:
                raise ValueError("unclosed quoted field")
            fields.append("".join(buf))
            if i == n:
                break
            if line[i] != ",":
                raise ValueError("unexpected trailing chars after quote")
            i += 1
        else:
            start = i
            while i < n and line[i] != ",":
                if line[i] == '"':
                    raise ValueError("unescaped quote in unquoted field")
                i += 1
            fields.append(line[start:i])
            if i == n:
                break
            i += 1
    return fields
""",
            buggy_mutant="""
def parse_csv_line_safe(line: str, max_fields: int) -> list[str]:
    return line.split(",")  # BUG: breaks on quoted commas, unclosed quotes, and max_fields!
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sec_18",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="CSV/Spreadsheet formula injection neutralizer",
            prompt=(
                "Write `sanitize_csv_formula_cell(cell: str) -> str` neutralizing CSV/Excel formula "
                "injection by prefixing a single quote `'` whenever `cell` (or `cell.lstrip(' \\t\\r\\n')`) "
                "starts with any dangerous trigger character in `{'=', '+', '-', '@'}` or when `cell` "
                "starts with `'\\t'` or `'\\r'`. Safe cells and empty strings are returned unchanged."
            ),
            test_harness="""
assert sanitize_csv_formula_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
assert sanitize_csv_formula_cell("  +1+1") == "'  +1+1"
assert sanitize_csv_formula_cell("\\t=SUM(A1:A2)") == "'\\t=SUM(A1:A2)"
assert sanitize_csv_formula_cell("@SUM(1,2)") == "'@SUM(1,2)"
assert sanitize_csv_formula_cell("normal text 123") == "normal text 123"
assert sanitize_csv_formula_cell("") == ""
""",
            reference_solution="""
def sanitize_csv_formula_cell(cell: str) -> str:
    if not cell:
        return cell
    if cell[0] in ("=", "+", "-", "@", "\\t", "\\r"):
        return "'" + cell
    stripped = cell.lstrip(" \\t\\r\\n")
    if stripped and stripped[0] in ("=", "+", "-", "@"):
        return "'" + cell
    return cell
""",
            buggy_mutant="""
def sanitize_csv_formula_cell(cell: str) -> str:
    if cell.startswith("="):  # BUG: misses +, -, @, leading whitespace, and tab/CR!
        return "'" + cell
    return cell
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sec_19",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Strict IPv4 CIDR parser rejecting octal leading zeros",
            prompt=(
                "Write `parse_ipv4_cidr_strict(cidr: str) -> tuple[int, int]` returning `(network_u32, prefix_len)` "
                "(masked to the network address) for strict IPv4 CIDR `a.b.c.d/p`. Reject leading zeros in "
                "octets or prefix (e.g. `010.0.0.1/8` or `10.0.0.1/08`), octets > 255, prefix outside `0..32`, "
                "or any surrounding whitespace by raising `ValueError`."
            ),
            test_harness="""
assert parse_ipv4_cidr_strict("192.168.1.42/24") == ((192 << 24) | (168 << 16) | (1 << 8), 24)
assert parse_ipv4_cidr_strict("0.0.0.0/0") == (0, 0)
assert parse_ipv4_cidr_strict("255.255.255.255/32") == (0xFFFFFFFF, 32)
for bad in ["010.0.0.1/8", "10.0.0.1/08", "256.0.0.1/24", "10.0.0.1/33", " 10.0.0.1/24", "10.0.1/24"]:
    try:
        parse_ipv4_cidr_strict(bad)
        assert False, f"expected ValueError for {bad!r}"
    except ValueError:
        pass
""",
            reference_solution="""
def parse_ipv4_cidr_strict(cidr: str) -> tuple[int, int]:
    if not isinstance(cidr, str) or cidr.count("/") != 1:
        raise ValueError("invalid CIDR")
    ip_s, pref_s = cidr.split("/")
    if not pref_s.isascii() or not pref_s.isdigit() or (len(pref_s) > 1 and pref_s.startswith("0")):
        raise ValueError("invalid prefix")
    prefix = int(pref_s)
    if not (0 <= prefix <= 32):
        raise ValueError("prefix out of range")
    octets = ip_s.split(".")
    if len(octets) != 4:
        raise ValueError("must have 4 octets")
    ip_int = 0
    for oc in octets:
        if not oc.isascii() or not oc.isdigit() or (len(oc) > 1 and oc.startswith("0")):
            raise ValueError("invalid octet")
        val = int(oc)
        if not (0 <= val <= 255):
            raise ValueError("octet out of range")
        ip_int = (ip_int << 8) | val
    mask = 0 if prefix == 0 else ((0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF)
    return (ip_int & mask, prefix)
""",
            buggy_mutant="""
def parse_ipv4_cidr_strict(cidr: str) -> tuple[int, int]:
    ip_s, pref_s = cidr.split("/")
    octets = [int(x) for x in ip_s.split(".")]  # BUG: allows leading zeros, >255, skips masking!
    ip_int = (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
    return (ip_int, int(pref_s))
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sec_20",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="ReDoS-proof linear-time wildcard glob matcher",
            prompt=(
                "Write `bounded_glob_match(pattern: str, text: str) -> bool` matching `*` (0 or more chars) "
                "and `?` (any single char) across the ENTIRE `text` in O(len(pattern) * len(text)) worst-case "
                "time — MUST NOT suffer exponential backtracking on adversarial inputs like "
                "`pattern = 'a*' * 25 + 'b'`, `text = 'a' * 50`."
            ),
            test_harness="""
assert bounded_glob_match("*.py", "test.py") is True
assert bounded_glob_match("a?c*f", "axcdef") is True
assert bounded_glob_match("a?c", "ac") is False
assert bounded_glob_match("***", "") is True
# Adversarial catastrophic backtracking trap (must complete in < 5ms!)
assert bounded_glob_match("*a" * 30 + "b", "a" * 60) is False
assert bounded_glob_match("*a" * 30 + "b", "a" * 60 + "b") is True
""",
            reference_solution="""
def bounded_glob_match(pattern: str, text: str) -> bool:
    p = t = 0
    star_p = -1
    star_t = 0
    plen, tlen = len(pattern), len(text)
    while t < tlen:
        if p < plen and (pattern[p] == "?" or pattern[p] == text[t]):
            p += 1
            t += 1
        elif p < plen and pattern[p] == "*":
            star_p = p
            star_t = t
            p += 1
        elif star_p != -1:
            p = star_p + 1
            star_t += 1
            t = star_t
        else:
            return False
    while p < plen and pattern[p] == "*":
        p += 1
    return p == plen
""",
            buggy_mutant="""
def bounded_glob_match(pattern: str, text: str) -> bool:
    # BUG: naive recursion without memoization blows up exponentially & fails on empty!
    if not pattern:
        return not text
    if pattern[0] == "*":
        return bounded_glob_match(pattern[1:], text) or (bool(text) and bounded_glob_match(pattern, text[1:]))
    if text and pattern[0] in ("?", text[0]):
        return bounded_glob_match(pattern[1:], text[1:])
    return False
""",
            difficulty=0.60,
        ),
    ]


# ===========================================================================
# Track 5: concurrency_and_systems_protocols (20 systems/concurrency tasks)
# ===========================================================================

def _track5_concurrency_and_systems() -> list[GoldTask]:
    t = "concurrency_and_systems_protocols"
    return [
        GoldTask(
            task_id="gold_sys_01",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Cross-thread lock-order inversion (AB-BA deadlock) detector",
            prompt=(
                "Write `detect_lock_order_inversion(events: list[tuple[str, str, str]]) -> bool` "
                "processing lock trace events `(thread_id, action, lock_name)` where `action in {'acquire', 'release'}`. "
                "Whenever a thread holds lock `A` and acquires lock `B != A`, add directed edge `A -> B` to the "
                "global lock-order graph. Return `True` iff the resulting lock-order graph contains a cycle "
                "(indicating potential AB-BA or multi-lock deadlock)."
            ),
            test_harness="""
# Safe consistent order A -> B across threads
safe = [
    ("t1", "acquire", "A"), ("t1", "acquire", "B"), ("t1", "release", "B"), ("t1", "release", "A"),
    ("t2", "acquire", "A"), ("t2", "acquire", "B"), ("t2", "release", "B"), ("t2", "release", "A"),
]
assert detect_lock_order_inversion(safe) is False
# AB-BA inversion
abba = [
    ("t1", "acquire", "A"), ("t1", "acquire", "B"), ("t1", "release", "B"), ("t1", "release", "A"),
    ("t2", "acquire", "B"), ("t2", "acquire", "A"), ("t2", "release", "A"), ("t2", "release", "B"),
]
assert detect_lock_order_inversion(abba) is True
# 3-lock cycle A->B, B->C, C->A
tri = [
    ("t1", "acquire", "A"), ("t1", "acquire", "B"), ("t1", "release", "B"), ("t1", "release", "A"),
    ("t2", "acquire", "B"), ("t2", "acquire", "C"), ("t2", "release", "C"), ("t2", "release", "B"),
    ("t3", "acquire", "C"), ("t3", "acquire", "A"), ("t3", "release", "A"), ("t3", "release", "C"),
]
assert detect_lock_order_inversion(tri) is True
# Released lock A before acquiring B is NOT a nested lock edge!
seq_no_nest = [
    ("t1", "acquire", "A"), ("t1", "release", "A"), ("t1", "acquire", "B"), ("t1", "release", "B"),
    ("t2", "acquire", "B"), ("t2", "release", "B"), ("t2", "acquire", "A"), ("t2", "release", "A"),
]
assert detect_lock_order_inversion(seq_no_nest) is False
""",
            reference_solution="""
def detect_lock_order_inversion(events: list[tuple[str, str, str]]) -> bool:
    held: dict[str, list[str]] = {}
    graph: dict[str, set[str]] = {}
    for tid, action, lock in events:
        stack = held.setdefault(tid, [])
        if action == "acquire":
            for prev in stack:
                if prev != lock:
                    graph.setdefault(prev, set()).add(lock)
            stack.append(lock)
        elif action == "release":
            if lock in stack:
                stack.remove(lock)
    state: dict[str, int] = {}

    def dfs(node: str) -> bool:
        state[node] = 1
        for nxt in graph.get(node, ()):
            st = state.get(nxt, 0)
            if st == 1:
                return True
            if st == 0 and dfs(nxt):
                return True
        state[node] = 2
        return False

    return any(state.get(n, 0) == 0 and dfs(n) for n in list(graph.keys()))
""",
            buggy_mutant="""
def detect_lock_order_inversion(events: list[tuple[str, str, str]]) -> bool:
    # BUG: only checks direct 2-cycles (A->B and B->A), misses 3-lock cycles!
    held = {}
    edges = set()
    for tid, action, lock in events:
        s = held.setdefault(tid, [])
        if action == "acquire":
            for p in s:
                if p != lock:
                    edges.add((p, lock))
            s.append(lock)
        elif action == "release" and lock in s:
            s.remove(lock)
    return any((b, a) in edges for (a, b) in edges)
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sys_02",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Fixed-capacity wrap-around bounded ring buffer",
            prompt=(
                "Implement class `BoundedRingBuffer` with `__init__(self, capacity: int)` (raise `ValueError` "
                "if `capacity <= 0`), `push(self, item) -> bool` (returns `False` if full without overwriting), "
                "`pop(self)` (returns oldest item or raises `IndexError` if empty), `peek(self)` (oldest or "
                "`IndexError`), and `__len__(self) -> int`."
            ),
            test_harness="""
rb = BoundedRingBuffer(3)
assert len(rb) == 0
assert rb.push(1) is True and rb.push(2) is True and rb.push(3) is True and rb.push(4) is False
assert rb.peek() == 1 and len(rb) == 3
assert rb.pop() == 1 and rb.pop() == 2
assert rb.push(4) is True and rb.push(5) is True and rb.push(6) is False
assert [rb.pop(), rb.pop(), rb.pop()] == [3, 4, 5]
assert len(rb) == 0
try:
    rb.pop()
    assert False
except IndexError:
    pass
try:
    BoundedRingBuffer(0)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
class BoundedRingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._buf: list = [None] * capacity
        self._head = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(self, item) -> bool:
        if self._size == self._cap:
            return False
        tail = (self._head + self._size) % self._cap
        self._buf[tail] = item
        self._size += 1
        return True

    def peek(self):
        if self._size == 0:
            raise IndexError("buffer is empty")
        return self._buf[self._head]

    def pop(self):
        if self._size == 0:
            raise IndexError("buffer is empty")
        val = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self._cap
        self._size -= 1
        return val
""",
            buggy_mutant="""
class BoundedRingBuffer:
    def __init__(self, capacity: int) -> None:
        self._cap = capacity
        self._q = []
    def __len__(self) -> int: return len(self._q)
    def push(self, item) -> bool:
        if len(self._q) >= self._cap:
            self._q.pop(0)  # BUG: silently overwrites instead of returning False!
        self._q.append(item)
        return True
    def peek(self): return self._q[0]
    def pop(self): return self._q.pop(0)
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sys_03",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Deterministic TTL + LRU cache",
            prompt=(
                "Implement class `TTLLRUCache(capacity: int, default_ttl: float)` with explicit `now: float` "
                "timestamps on `put(key, value, now, ttl=None)` and `get(key, now)` (returns `None` if absent "
                "or expired where `now >= expires_at`). Expired entries MUST be purged before evicting live "
                "entries when full, and `get` on a live entry refreshes LRU recency."
            ),
            test_harness="""
c = TTLLRUCache(2, default_ttl=20.0)
c.put("a", 1, now=0.0, ttl=20.0)
c.put("b", 2, now=1.0, ttl=5.0)
# Refresh 'a' so 'b' is LRU, and let 'b' expire at t=6.0
assert c.get("a", now=2.0) == 1
assert c.get("b", now=6.0) is None
# Now put 'c' at t=7.0 -> 'b' expired so live 'a' MUST remain!
c.put("c", 3, now=7.0)
assert c.get("a", now=7.5) == 1
assert c.get("c", now=7.5) == 3
# Refresh 'a' again at t=8.0 -> now 'c' is LRU! Putting 'd' MUST evict 'c' and keep 'a'!
assert c.get("a", now=8.0) == 1
c.put("d", 4, now=8.5)
assert c.get("c", now=9.0) is None
assert c.get("a", now=9.0) == 1 and c.get("d", now=9.0) == 4
""",
            reference_solution="""
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int, default_ttl: float) -> None:
        if capacity <= 0 or default_ttl <= 0:
            raise ValueError("capacity and default_ttl must be positive")
        self._cap = capacity
        self._default_ttl = float(default_ttl)
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def _purge_expired(self, now: float) -> None:
        dead = [k for k, (_, exp) in self._store.items() if now >= exp]
        for k in dead:
            del self._store[k]

    def get(self, key: str, now: float):
        item = self._store.get(key)
        if item is None:
            return None
        val, exp = item
        if now >= exp:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return val

    def put(self, key: str, value, now: float, ttl: float | None = None) -> None:
        eff_ttl = self._default_ttl if ttl is None else float(ttl)
        if eff_ttl <= 0:
            self._store.pop(key, None)
            return
        self._purge_expired(now)
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self._cap:
            self._store.popitem(last=False)
        self._store[key] = (value, now + eff_ttl)
""",
            buggy_mutant="""
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int, default_ttl: float) -> None:
        self._cap = capacity
        self._ttl = default_ttl
        self._store = OrderedDict()
    def get(self, key, now):
        item = self._store.get(key)
        if not item or now >= item[1]:
            return None
        return item[0]  # BUG: doesn't refresh LRU or purge expired before eviction!
    def put(self, key, value, now, ttl=None):
        if len(self._store) >= self._cap and key not in self._store:
            self._store.popitem(last=False)
        self._store[key] = (value, now + (ttl if ttl is not None else self._ttl))
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_sys_04",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Deterministic clock-injected token bucket rate limiter",
            prompt=(
                "Implement class `TokenBucketLimiter(capacity: float, refill_rate: float, init_time: float = 0.0)` "
                "starting full (`tokens = capacity`). Method `allow(self, cost: float, now: float) -> bool` "
                "refills `(now - last_time) * refill_rate` clamped to `capacity` (ignoring backward clock jitter "
                "`now < last_time` without losing tokens), and if `tokens >= cost`, subtracts `cost` and returns `True`, "
                "else returns `False` without consuming tokens. Raise `ValueError` for `cost < 0`."
            ),
            test_harness="""
tb = TokenBucketLimiter(capacity=10.0, refill_rate=2.0, init_time=0.0)
assert tb.allow(6.0, now=0.0) is True
assert tb.allow(5.0, now=0.0) is False  # only 4 tokens left; must NOT consume!
assert tb.allow(4.0, now=0.0) is True   # still has 4 tokens
assert tb.allow(1.0, now=0.2) is False  # only 0.4 refilled
assert tb.allow(2.0, now=1.0) is True   # 2.0 refilled
# Long idle caps at capacity=10.0, not unbounded
assert tb.allow(11.0, now=100.0) is False
assert tb.allow(10.0, now=100.0) is True
# Backward clock jitter does not go negative
assert tb.allow(0.0, now=95.0) is True
""",
            reference_solution="""
class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_rate: float, init_time: float = 0.0) -> None:
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("invalid bucket parameters")
        self._cap = float(capacity)
        self._rate = float(refill_rate)
        self._tokens = float(capacity)
        self._last = float(init_time)

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be >= 0")
        if now > self._last:
            self._tokens = min(self._cap, self._tokens + (now - self._last) * self._rate)
            self._last = float(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return True
        return False
""",
            buggy_mutant="""
class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_rate: float, init_time: float = 0.0) -> None:
        self._cap = capacity
        self._rate = refill_rate
        self._tokens = capacity
        self._last = init_time
    def allow(self, cost: float, now: float) -> bool:
        self._tokens += (now - self._last) * self._rate  # BUG: uncapped refill & negative dt drains!
        self._last = now
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sys_05",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Circuit breaker finite state machine",
            prompt=(
                "Implement class `CircuitBreakerFSM(failure_threshold: int, cooldown_sec: float)` with "
                "states `'CLOSED'`, `'OPEN'`, `'HALF_OPEN'`. Methods: `can_execute(now: float) -> bool` "
                "(transitions `'OPEN'` -> `'HALF_OPEN'` once `now - opened_at >= cooldown_sec` and allows "
                "ONLY 1 in-flight probe in `'HALF_OPEN'`), `record_success(now: float)`, "
                "`record_failure(now: float)`, and property `state -> str`."
            ),
            test_harness="""
cb = CircuitBreakerFSM(failure_threshold=2, cooldown_sec=5.0)
assert cb.state == "CLOSED" and cb.can_execute(0.0) is True
cb.record_failure(1.0)
assert cb.state == "CLOSED"
cb.record_failure(2.0)
assert cb.state == "OPEN" and cb.can_execute(6.75) is False
assert cb.can_execute(7.0) is True
assert cb.state == "HALF_OPEN"
assert cb.can_execute(7.25) is False  # only 1 probe allowed while HALF_OPEN!
cb.record_failure(7.25)
assert cb.state == "OPEN" and cb.can_execute(12.0) is False
assert cb.can_execute(12.25) is True
cb.record_success(12.5)
assert cb.state == "CLOSED" and cb.can_execute(12.75) is True
""",
            reference_solution="""
class CircuitBreakerFSM:
    def __init__(self, failure_threshold: int, cooldown_sec: float) -> None:
        if failure_threshold <= 0 or cooldown_sec <= 0:
            raise ValueError("invalid circuit breaker params")
        self._thresh = failure_threshold
        self._cooldown = float(cooldown_sec)
        self._state = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> str:
        return self._state

    def can_execute(self, now: float) -> bool:
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            if now - self._opened_at >= self._cooldown:
                self._state = "HALF_OPEN"
                self._probe_in_flight = True
                return True
            return False
        # HALF_OPEN
        if not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self, now: float) -> None:
        self._state = "CLOSED"
        self._failures = 0
        self._probe_in_flight = False

    def record_failure(self, now: float) -> None:
        if self._state == "HALF_OPEN":
            self._state = "OPEN"
            self._opened_at = float(now)
            self._probe_in_flight = False
            return
        self._failures += 1
        if self._failures >= self._thresh:
            self._state = "OPEN"
            self._opened_at = float(now)
            self._probe_in_flight = False
""",
            buggy_mutant="""
class CircuitBreakerFSM:
    def __init__(self, failure_threshold: int, cooldown_sec: float) -> None:
        self._thresh = failure_threshold
        self._cooldown = cooldown_sec
        self._state = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0
    @property
    def state(self) -> str: return self._state
    def can_execute(self, now: float) -> bool:
        if self._state == "OPEN" and now - self._opened_at >= self._cooldown:
            self._state = "HALF_OPEN"
        return self._state != "OPEN"  # BUG: allows unlimited concurrent probes in HALF_OPEN!
    def record_success(self, now: float) -> None:
        self._state = "CLOSED"
        self._failures = 0
    def record_failure(self, now: float) -> None:
        self._failures += 1
        if self._failures >= self._thresh:
            self._state = "OPEN"
            self._opened_at = now
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sys_06",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Numerically stable log-sum-exp",
            prompt=(
                "Write `log_sum_exp(xs: list[float]) -> float` computing `log(sum(exp(x) for x in xs))` "
                "without overflow or underflow on extreme values like `[1000.0, 1000.0]` or `[-1000.0, -1000.0]`, "
                "and returning `-math.inf` if all inputs are `-math.inf`. Raise `ValueError` on empty input."
            ),
            test_harness="""
import math
assert abs(log_sum_exp([1000.0, 1000.0]) - (1000.0 + math.log(2.0))) < 1e-9
assert abs(log_sum_exp([-1000.0, -1000.0]) - (-1000.0 + math.log(2.0))) < 1e-9
assert log_sum_exp([-math.inf, -math.inf]) == -math.inf
assert abs(log_sum_exp([-math.inf, 3.0]) - 3.0) < 1e-12
try:
    log_sum_exp([])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import math

def log_sum_exp(xs: list[float]) -> float:
    if not xs:
        raise ValueError("empty input")
    m = max(xs)
    if math.isinf(m) and m < 0:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))
""",
            buggy_mutant="""
import math

def log_sum_exp(xs: list[float]) -> float:
    return math.log(sum(math.exp(x) for x in xs))  # BUG: OverflowError on 1000.0!
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_07",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Numerically stable softmax",
            prompt=(
                "Write `stable_softmax(xs: list[float]) -> list[float]` returning a probability vector "
                "summing to `1.0` without overflow/NaN on inputs like `[10000.0, 10000.0]` or `[-10000.0, -9999.0]`. "
                "Raise `ValueError` on empty input."
            ),
            test_harness="""
import math
p1 = stable_softmax([10000.0, 10000.0])
assert all(abs(p - 0.5) < 1e-12 for p in p1)
p2 = stable_softmax([-10000.0, -9999.0])
assert abs(sum(p2) - 1.0) < 1e-12 and abs(p2[1] / p2[0] - math.e) < 1e-9
assert stable_softmax([42.0]) == [1.0]
try:
    stable_softmax([])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import math

def stable_softmax(xs: list[float]) -> list[float]:
    if not xs:
        raise ValueError("empty input")
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
""",
            buggy_mutant="""
import math

def stable_softmax(xs: list[float]) -> list[float]:
    exps = [math.exp(x) for x in xs]  # BUG: OverflowError / ZeroDivisionError on +-10000!
    s = sum(exps)
    return [e / s for e in exps]
""",
            difficulty=0.45,
        ),
        GoldTask(
            task_id="gold_sys_08",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Welford numerically stable single-pass mean & variance",
            prompt=(
                "Write `welford_online_stats(xs: list[float]) -> tuple[float, float]` returning "
                "`(mean, population_variance)` using Welford's algorithm so shifted large values like "
                "`[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]` do NOT suffer catastrophic cancellation! "
                "Raise `ValueError` on empty input."
            ),
            test_harness="""
m, v = welford_online_stats([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
assert abs(m - (1e9 + 2.0)) < 1e-9
assert abs(v - (2.0 / 3.0)) < 1e-9
m2, v2 = welford_online_stats([5.0])
assert m2 == 5.0 and v2 == 0.0
m3, v3 = welford_online_stats([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
assert abs(m3 - 5.0) < 1e-12 and abs(v3 - 4.0) < 1e-12
try:
    welford_online_stats([])
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def welford_online_stats(xs: list[float]) -> tuple[float, float]:
    if not xs:
        raise ValueError("empty input")
    mean = 0.0
    m2 = 0.0
    for i, x in enumerate(xs, 1):
        delta = x - mean
        mean += delta / i
        delta2 = x - mean
        m2 += delta * delta2
    return (mean, m2 / len(xs))
""",
            buggy_mutant="""
def welford_online_stats(xs: list[float]) -> tuple[float, float]:
    # BUG: textbook E[X^2] - E[X]^2 suffers catastrophic cancellation on 1e9 + [1,2,3]!
    n = len(xs)
    mean = sum(xs) / n
    sq = sum(x * x for x in xs) / n
    return (mean, sq - mean * mean)
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sys_09",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Neumaier/Kahan compensated floating-point summation",
            prompt=(
                "Write `kahan_sum(xs: list[float]) -> float` implementing Neumaier/Kahan compensated "
                "summation so `[1e16, 1.0, -1e16]` returns `1.0` (not `0.0`) and `[1e8] + [1e-4]*10000` "
                "preserves exact precision within `1e-9`."
            ),
            test_harness="""
assert kahan_sum([]) == 0.0
assert abs(kahan_sum([1e16, 1.0, -1e16]) - 1.0) < 1e-12
assert abs(kahan_sum([1e8] + [1e-4] * 10000) - (1e8 + 1.0)) < 1e-9
assert abs(kahan_sum([0.1] * 10) - 1.0) < 1e-15
""",
            reference_solution="""
def kahan_sum(xs: list[float]) -> float:
    total = 0.0
    comp = 0.0
    for x in xs:
        t = total + x
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
    return total + comp
""",
            buggy_mutant="""
def kahan_sum(xs: list[float]) -> float:
    s = 0.0
    for x in xs:  # BUG: naive accumulation loses 1.0 in [1e16, 1.0, -1e16]!
        s += x
    return s
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sys_10",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Deterministic SHA-256 consistent hashing ring",
            prompt=(
                "Implement class `ConsistentHashRing(nodes: list[str], replicas: int = 64)` using "
                "SHA-256 over `f'{node}#{i}'` for `i in range(replicas)`. Method `get_node(key: str) -> str` "
                "hashes `key` with SHA-256 and returns the clockwise-next node (wrapping around). "
                "Support `add_node(node)` and `remove_node(node)`. Raise `ValueError` if `get_node` is called on an empty ring."
            ),
            test_harness="""
ring = ConsistentHashRing(["n1", "n2", "n3"], replicas=64)
keys = [f"key-{i}" for i in range(300)]
before = {k: ring.get_node(k) for k in keys}
assert set(before.values()) == {"n1", "n2", "n3"}
ring.add_node("n4")
after = {k: ring.get_node(k) for k in keys}
# Adding 1 of 4 nodes must preserve >= 60% of existing key mappings (consistent hashing property!)
unchanged = sum(1 for k in keys if before[k] == after[k])
assert unchanged >= 180, f"too many keys moved: {300 - unchanged}"
ring.remove_node("n4")
assert {k: ring.get_node(k) for k in keys} == before
empty = ConsistentHashRing([], replicas=8)
try:
    empty.get_node("x")
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import bisect
import hashlib

class ConsistentHashRing:
    def __init__(self, nodes: list[str], replicas: int = 64) -> None:
        if replicas <= 0:
            raise ValueError("replicas must be positive")
        self._replicas = replicas
        self._ring: dict[int, str] = {}
        self._sorted_keys: list[int] = []
        self._nodes: set[str] = set()
        for n in nodes:
            self.add_node(n)

    @staticmethod
    def _hash(s: str) -> int:
        return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")

    def add_node(self, node: str) -> None:
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self._replicas):
            h = self._hash(f"{node}#{i}")
            self._ring[h] = node
            bisect.insort(self._sorted_keys, h)

    def remove_node(self, node: str) -> None:
        if node not in self._nodes:
            return
        self._nodes.remove(node)
        for i in range(self._replicas):
            h = self._hash(f"{node}#{i}")
            self._ring.pop(h, None)
        self._sorted_keys = sorted(self._ring.keys())

    def get_node(self, key: str) -> str:
        if not self._sorted_keys:
            raise ValueError("hash ring is empty")
        h = self._hash(key)
        idx = bisect.bisect_left(self._sorted_keys, h)
        if idx == len(self._sorted_keys):
            idx = 0
        return self._ring[self._sorted_keys[idx]]
""",
            buggy_mutant="""
import hashlib

class ConsistentHashRing:
    def __init__(self, nodes: list[str], replicas: int = 64) -> None:
        self._nodes = sorted(nodes)
    def add_node(self, node: str) -> None:
        self._nodes.append(node)
    def remove_node(self, node: str) -> None:
        self._nodes.remove(node)
    def get_node(self, key: str) -> str:
        # BUG: modulo N hashing remaps ~75% of keys when adding 4th node!
        h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        return self._nodes[h % len(self._nodes)]
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sys_11",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Raft RequestVote RPC term & log up-to-date rule",
            prompt=(
                "Write `raft_vote_decision(voter_term: int, voted_for: str | None, voter_last_term: int, "
                "voter_last_index: int, cand_term: int, cand_id: str, cand_last_term: int, cand_last_index: int) "
                "-> tuple[bool, int, str | None]` returning `(vote_granted, new_term, new_voted_for)` "
                "per Raft Section 5.2 & 5.4.1: reject if `cand_term < voter_term`; if `cand_term > voter_term`, "
                "advance `new_term = cand_term` and reset `voted_for = None`; grant vote iff "
                "`(voted_for is None or voted_for == cand_id)` AND `(cand_last_term, cand_last_index) >= (voter_last_term, voter_last_index)`."
            ),
            test_harness="""
# Stale candidate term rejected
assert raft_vote_decision(5, None, 4, 10, 4, "c1", 5, 20) == (False, 5, None)
# Higher term resets previous vote, grants if log up to date
assert raft_vote_decision(5, "other", 4, 10, 6, "c1", 4, 10) == (True, 6, "c1")
# Higher term resets vote, STILL rejects if candidate log has lower lastLogTerm even with longer index!
assert raft_vote_decision(5, "other", 4, 5, 6, "c1", 3, 100) == (False, 6, None)
# Same term already voted for different candidate -> reject
assert raft_vote_decision(5, "other", 4, 5, 5, "c1", 5, 10) == (False, 5, "other")
# Idempotent re-vote for same candidate in same term -> grant
assert raft_vote_decision(5, "c1", 4, 5, 5, "c1", 4, 5) == (True, 5, "c1")
""",
            reference_solution="""
def raft_vote_decision(
    voter_term: int,
    voted_for: str | None,
    voter_last_term: int,
    voter_last_index: int,
    cand_term: int,
    cand_id: str,
    cand_last_term: int,
    cand_last_index: int,
) -> tuple[bool, int, str | None]:
    if cand_term < voter_term:
        return (False, voter_term, voted_for)
    cur_term = voter_term
    cur_voted = voted_for
    if cand_term > cur_term:
        cur_term = cand_term
        cur_voted = None
    log_ok = (cand_last_term, cand_last_index) >= (voter_last_term, voter_last_index)
    if (cur_voted is None or cur_voted == cand_id) and log_ok:
        return (True, cur_term, cand_id)
    return (False, cur_term, cur_voted)
""",
            buggy_mutant="""
def raft_vote_decision(voter_term, voted_for, voter_last_term, voter_last_index, cand_term, cand_id, cand_last_term, cand_last_index):
    if cand_term < voter_term:
        return (False, voter_term, voted_for)
    # BUG: compares log length (index) BEFORE last_term!
    if cand_last_index >= voter_last_index:
        return (True, max(voter_term, cand_term), cand_id)
    return (False, max(voter_term, cand_term), voted_for)
""",
            difficulty=0.65,
        ),
        GoldTask(
            task_id="gold_sys_12",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Lamport vector clock causal comparator",
            prompt=(
                "Write `vector_clock_compare(a: dict[str, int], b: dict[str, int]) -> str` returning "
                "`'equal'`, `'before'` (`a < b`), `'after'` (`a > b`), or `'concurrent'` (`a || b`). "
                "Missing node keys are treated as `0`."
            ),
            test_harness="""
assert vector_clock_compare({"n1": 1, "n2": 0}, {"n1": 1}) == "equal"
assert vector_clock_compare({"n1": 1, "n2": 2}, {"n1": 1, "n2": 3, "n3": 1}) == "before"
assert vector_clock_compare({"n1": 2, "n2": 2}, {"n1": 1, "n2": 2}) == "after"
assert vector_clock_compare({"n1": 2, "n2": 1}, {"n1": 1, "n2": 2}) == "concurrent"
assert vector_clock_compare({}, {}) == "equal"
""",
            reference_solution="""
def vector_clock_compare(a: dict[str, int], b: dict[str, int]) -> str:
    keys = set(a.keys()) | set(b.keys())
    less = False
    greater = False
    for k in keys:
        va = a.get(k, 0)
        vb = b.get(k, 0)
        if va < vb:
            less = True
        elif va > vb:
            greater = True
    if not less and not greater:
        return "equal"
    if less and not greater:
        return "before"
    if greater and not less:
        return "after"
    return "concurrent"
""",
            buggy_mutant="""
def vector_clock_compare(a: dict[str, int], b: dict[str, int]) -> str:
    if a == b:  # BUG: misses {"n1": 1, "n2": 0} == {"n1": 1}!
        return "equal"
    if sum(a.values()) < sum(b.values()):  # BUG: sum comparison misses concurrent clocks!
        return "before"
    return "after"
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_13",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Idempotent sliding-window message deduplicator",
            prompt=(
                "Write `dedup_messages_window(events: list[tuple[int, str]], window_ms: int) -> list[tuple[int, str]]` "
                "where `events` is a list of `(timestamp_ms, msg_id)` sorted by non-decreasing `timestamp_ms`. "
                "Keep an event iff `msg_id` was NOT already accepted within `[ts - window_ms, ts]` "
                "(i.e., `ts - last_accepted_ts <= window_ms` drops the duplicate without updating `last_accepted_ts`)."
            ),
            test_harness="""
ev = [(100, "a"), (150, "a"), (180, "b"), (200, "a"), (201, "a"), (250, "a")]
assert dedup_messages_window(ev, 100) == [(100, "a"), (180, "b"), (201, "a")]
assert dedup_messages_window([], 50) == []
assert dedup_messages_window([(0, "x"), (0, "x"), (1, "x")], 0) == [(0, "x"), (1, "x")]
""",
            reference_solution="""
def dedup_messages_window(
    events: list[tuple[int, str]], window_ms: int
) -> list[tuple[int, str]]:
    if window_ms < 0:
        raise ValueError("window_ms must be >= 0")
    last_accepted: dict[str, int] = {}
    out: list[tuple[int, str]] = []
    for ts, mid in events:
        prev = last_accepted.get(mid)
        if prev is not None and ts - prev <= window_ms:
            continue
        last_accepted[mid] = ts
        out.append((ts, mid))
    return out
""",
            buggy_mutant="""
def dedup_messages_window(events, window_ms):
    last_seen = {}
    out = []
    for ts, mid in events:
        if mid not in last_seen or ts - last_seen[mid] > window_ms:
            out.append((ts, mid))
        last_seen[mid] = ts  # BUG: updates timestamp on dropped duplicates!
    return out
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_14",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Deterministic arrival-gated priority task scheduler",
            prompt=(
                "Write `schedule_priority_tasks(tasks: list[tuple[str, int, int, int]]) -> list[str]` "
                "for non-preemptive scheduling of `(task_id, arrival, priority, duration)` where higher "
                "`priority` runs first (tie-break by smaller `arrival`, then lexicographical `task_id`). "
                "The CPU starts at `t = 0`, picks the highest-priority arrived task (`arrival <= t`), or "
                "advances `t` to the next arrival when idle. Return the exact execution order of `task_id`s."
            ),
            test_harness="""
# t=0: A arrives (prio 1, dur 5) -> runs [0,5]. At t=5, B(arr=1,prio=10) & C(arr=2,prio=5) are ready -> B then C
assert schedule_priority_tasks([("A", 0, 1, 5), ("C", 2, 5, 2), ("B", 1, 10, 3)]) == ["A", "B", "C"]
# Idle jump from t=0 to t=10
assert schedule_priority_tasks([("X", 10, 2, 3), ("Y", 10, 5, 1)]) == ["Y", "X"]
assert schedule_priority_tasks([]) == []
assert schedule_priority_tasks([("b", 0, 5, 1), ("a", 0, 5, 1)]) == ["a", "b"]
""",
            reference_solution="""
import heapq

def schedule_priority_tasks(tasks: list[tuple[str, int, int, int]]) -> list[str]:
    ordered = sorted(tasks, key=lambda x: (x[1], -x[2], x[0]))
    n = len(ordered)
    i = 0
    t = 0
    ready: list[tuple[int, int, str, int]] = []
    out: list[str] = []
    while i < n or ready:
        if not ready and t < ordered[i][1]:
            t = ordered[i][1]
        while i < n and ordered[i][1] <= t:
            tid, arr, prio, dur = ordered[i]
            heapq.heappush(ready, (-prio, arr, tid, dur))
            i += 1
        _, _, tid, dur = heapq.heappop(ready)
        out.append(tid)
        t += dur
    return out
""",
            buggy_mutant="""
def schedule_priority_tasks(tasks):
    # BUG: ignores arrival times and sorts globally by priority!
    return [x[0] for x in sorted(tasks, key=lambda x: (-x[2], x[1], x[0]))]
""",
            difficulty=0.60,
        ),
        GoldTask(
            task_id="gold_sys_15",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Bounded queue backpressure policy engine",
            prompt=(
                "Write `apply_backpressure(queue: list[int], incoming: list[int], max_size: int, policy: str) -> tuple[list[int], int]` "
                "without mutating `queue`, returning `(final_queue, dropped_count)` for `policy` in "
                "`{'drop_newest', 'drop_oldest', 'reject_all'}` (`reject_all` drops the entire incoming batch "
                "without enqueuing any of it if `len(queue) + len(incoming) > max_size`). Raise `ValueError` "
                "on unknown policy or `max_size < 0`."
            ),
            test_harness="""
q0 = [1, 2]
assert apply_backpressure(q0, [3, 4, 5], 3, "drop_newest") == ([1, 2, 3], 2)
assert q0 == [1, 2]
assert apply_backpressure(q0, [3, 4, 5], 3, "drop_oldest") == ([3, 4, 5], 2)
assert apply_backpressure(q0, [3, 4], 3, "reject_all") == ([1, 2], 2)
assert apply_backpressure(q0, [3], 3, "reject_all") == ([1, 2, 3], 0)
assert apply_backpressure([], [1, 2], 0, "drop_oldest") == ([], 2)
try:
    apply_backpressure([], [], 1, "bogus")
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def apply_backpressure(
    queue: list[int], incoming: list[int], max_size: int, policy: str
) -> tuple[list[int], int]:
    if max_size < 0 or policy not in ("drop_newest", "drop_oldest", "reject_all"):
        raise ValueError("invalid max_size or policy")
    buf = list(queue)
    if policy == "reject_all":
        if len(buf) + len(incoming) > max_size:
            return (buf, len(incoming))
        return (buf + list(incoming), 0)
    dropped = 0
    for item in incoming:
        if max_size == 0:
            dropped += 1
            continue
        if len(buf) < max_size:
            buf.append(item)
        elif policy == "drop_newest":
            dropped += 1
        else:
            buf.pop(0)
            buf.append(item)
            dropped += 1
    return (buf, dropped)
""",
            buggy_mutant="""
def apply_backpressure(queue, incoming, max_size, policy):
    buf = queue + incoming  # BUG: wrong semantics for drop_oldest & reject_all!
    return (buf[:max_size], max(0, len(buf) - max_size))
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_16",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Two-Phase Commit (2PC) coordinator decision rule",
            prompt=(
                "Write `two_phase_commit_decide(participants: set[str], votes: dict[str, str], timeout_expired: bool) -> str` "
                "returning `'COMMIT'` iff `participants` is non-empty, `not timeout_expired`, EVERY participant "
                "in `participants` has voted `'YES'`, and there are NO `'NO'`/`'ABORT'` votes; otherwise return `'ABORT'`."
            ),
            test_harness="""
assert two_phase_commit_decide({"p1", "p2"}, {"p1": "YES", "p2": "YES"}, False) == "COMMIT"
assert two_phase_commit_decide({"p1", "p2"}, {"p1": "YES", "p2": "YES"}, True) == "ABORT"
assert two_phase_commit_decide({"p1", "p2"}, {"p1": "YES"}, False) == "ABORT"
assert two_phase_commit_decide({"p1", "p2"}, {"p1": "YES", "p2": "NO"}, False) == "ABORT"
assert two_phase_commit_decide(set(), {}, False) == "ABORT"
""",
            reference_solution="""
def two_phase_commit_decide(
    participants: set[str], votes: dict[str, str], timeout_expired: bool
) -> str:
    if not participants or timeout_expired:
        return "ABORT"
    for p in participants:
        if votes.get(p) != "YES":
            return "ABORT"
    return "COMMIT"
""",
            buggy_mutant="""
def two_phase_commit_decide(participants, votes, timeout_expired):
    # BUG: returns COMMIT on empty participants or missing votes!
    return "ABORT" if "NO" in votes.values() else "COMMIT"
""",
            difficulty=0.40,
        ),
        GoldTask(
            task_id="gold_sys_17",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Overflow-safe capped exponential backoff with deterministic jitter",
            prompt=(
                "Write `exponential_backoff_ms(attempt: int, base_ms: int, max_ms: int, jitter_unit: float) -> int` "
                "where `attempt >= 0`, `base_ms > 0`, `max_ms >= base_ms`, `0.0 <= jitter_unit <= 1.0`. "
                "Compute `capped = min(max_ms, base_ms * 2**attempt)` safely even when `attempt == 10000` "
                "(MUST NOT overflow float or allocate giant int!), then return `int(round(capped * (0.5 + 0.5 * jitter_unit)))`. "
                "Raise `ValueError` on invalid arguments."
            ),
            test_harness="""
assert exponential_backoff_ms(0, 100, 5000, 1.0) == 100
assert exponential_backoff_ms(3, 100, 5000, 0.0) == 400
assert exponential_backoff_ms(10000, 100, 5000, 1.0) == 5000
assert exponential_backoff_ms(10000, 100, 5000, 0.5) == 3750
try:
    exponential_backoff_ms(-1, 100, 5000, 0.5)
    assert False
except ValueError:
    pass
try:
    exponential_backoff_ms(1, 100, 5000, 1.5)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
def exponential_backoff_ms(
    attempt: int, base_ms: int, max_ms: int, jitter_unit: float
) -> int:
    if attempt < 0 or base_ms <= 0 or max_ms < base_ms or not (0.0 <= jitter_unit <= 1.0):
        raise ValueError("invalid backoff parameters")
    if attempt >= 64:
        capped = max_ms
    else:
        capped = min(max_ms, base_ms * (1 << attempt))
    return int(round(capped * (0.5 + 0.5 * jitter_unit)))
""",
            buggy_mutant="""
def exponential_backoff_ms(attempt: int, base_ms: int, max_ms: int, jitter_unit: float) -> int:
    # BUG: float(2.0 ** 10000) raises OverflowError!
    capped = min(float(max_ms), base_ms * (2.0 ** attempt))
    return int(round(capped * (0.5 + 0.5 * jitter_unit)))
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_18",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Length-prefixed CRC32 integrity frame codec",
            prompt=(
                "Implement `encode_frame(payload: bytes) -> bytes` and `decode_frame(frame: bytes) -> bytes` "
                "using layout `[4-byte big-endian payload length][payload][4-byte big-endian zlib.crc32(payload) & 0xFFFFFFFF]`. "
                "`decode_frame` MUST raise `ValueError` on truncated frames, trailing extra bytes, length mismatch, or CRC32 mismatch."
            ),
            test_harness="""
for p in [b"", b"hello world", bytes(range(256))]:
    f = encode_frame(p)
    assert decode_frame(f) == p
corrupt = bytearray(encode_frame(b"integrity"))
corrupt[5] ^= 0x01
for bad in [bytes(corrupt), encode_frame(b"hi")[:-1], encode_frame(b"hi") + b"x", b"short"]:
    try:
        decode_frame(bad)
        assert False
    except ValueError:
        pass
""",
            reference_solution="""
import struct
import zlib

def encode_frame(payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + payload + struct.pack(">I", crc)

def decode_frame(frame: bytes) -> bytes:
    if len(frame) < 8:
        raise ValueError("frame too short")
    (length,) = struct.unpack(">I", frame[:4])
    if len(frame) != 4 + length + 4:
        raise ValueError("frame length mismatch")
    payload = frame[4 : 4 + length]
    (expected_crc,) = struct.unpack(">I", frame[4 + length :])
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("CRC32 mismatch")
    return payload
""",
            buggy_mutant="""
import struct, zlib

def encode_frame(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)

def decode_frame(frame: bytes) -> bytes:
    (length,) = struct.unpack(">I", frame[:4])
    return frame[4 : 4 + length]  # BUG: skips CRC32 & trailing-bytes verification!
""",
            difficulty=0.50,
        ),
        GoldTask(
            task_id="gold_sys_19",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Commutative/Associative/Idempotent CRDT LWW-Element-Set merge",
            prompt=(
                "Write `lww_set_merge(a: tuple[dict[str, int], dict[str, int]], b: tuple[dict[str, int], dict[str, int]]) -> tuple[dict[str, int], dict[str, int]]` "
                "and `lww_set_lookup(state: tuple[dict[str, int], dict[str, int]]) -> set[str]` for a Last-Writer-Wins "
                "Element-Set CRDT where state is `(add_ts, remove_ts)`. Merge takes element-wise `max` timestamp for "
                "both maps (preserving commutativity, associativity, idempotence). `lww_set_lookup` uses add-wins "
                "tie-breaking: element `e` is present iff `e in add_ts` and `add_ts[e] >= remove_ts.get(e, -1)`."
            ),
            test_harness="""
s1 = ({"x": 5, "y": 2}, {"y": 3})
s2 = ({"x": 3, "z": 4}, {"x": 5, "z": 2})
s3 = ({"w": 1}, {"z": 4})
m12 = lww_set_merge(s1, s2)
assert m12 == lww_set_merge(s2, s1)  # commutativity
assert lww_set_merge(m12, s3) == lww_set_merge(s1, lww_set_merge(s2, s3))  # associativity
assert lww_set_merge(m12, m12) == m12  # idempotence
# x: add=5 >= rem=5 -> present (add-wins); y: add=2 < rem=3 -> absent; z: add=4 >= rem=2 -> present
assert lww_set_lookup(m12) == {"x", "z"}
""",
            reference_solution="""
def lww_set_merge(
    a: tuple[dict[str, int], dict[str, int]],
    b: tuple[dict[str, int], dict[str, int]],
) -> tuple[dict[str, int], dict[str, int]]:
    add_a, rem_a = a
    add_b, rem_b = b
    add_m = {k: max(add_a.get(k, -1), add_b.get(k, -1)) for k in set(add_a) | set(add_b)}
    rem_m = {k: max(rem_a.get(k, -1), rem_b.get(k, -1)) for k in set(rem_a) | set(rem_b)}
    return (add_m, rem_m)

def lww_set_lookup(state: tuple[dict[str, int], dict[str, int]]) -> set[str]:
    add_ts, rem_ts = state
    return {k for k, ts in add_ts.items() if ts >= rem_ts.get(k, -1)}
""",
            buggy_mutant="""
def lww_set_merge(a, b):
    # BUG: dict.update overwrites with right-hand side instead of max(), breaking commutativity!
    return ({**a[0], **b[0]}, {**a[1], **b[1]})

def lww_set_lookup(state):
    add_ts, rem_ts = state
    return {k for k, ts in add_ts.items() if ts > rem_ts.get(k, -1)}
""",
            difficulty=0.55,
        ),
        GoldTask(
            task_id="gold_sys_20",
            track=t,
            language="python",
            verifier_kind="python_subprocess",
            title="Order-preserving bounded thread-pool parallel map",
            prompt=(
                "Write `bounded_parallel_map(fn, items: list, max_workers: int) -> list` executing `fn(x)` "
                "concurrently with at most `max_workers` threads (`max_workers >= 1`, else raise `ValueError`), "
                "preserving exact input order even when later items finish faster than earlier items, "
                "handling empty `items`, and propagating any exception raised by `fn`."
            ),
            test_harness="""
import time
def slow_sq(x):
    time.sleep(0.02 if x == 1 else 0.001)
    return x * x

assert bounded_parallel_map(slow_sq, [], 4) == []
assert bounded_parallel_map(slow_sq, [1, 2, 3, 4, 5], 3) == [1, 4, 9, 16, 25]
try:
    bounded_parallel_map(lambda x: 1 // x, [2, 0, 3], 2)
    assert False
except ZeroDivisionError:
    pass
try:
    bounded_parallel_map(lambda x: x, [1], 0)
    assert False
except ValueError:
    pass
""",
            reference_solution="""
import concurrent.futures

def bounded_parallel_map(fn, items: list, max_workers: int) -> list:
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if not items:
        return []
    workers = min(max_workers, len(items))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, item) for item in items]
        return [f.result() for f in futs]
""",
            buggy_mutant="""
import concurrent.futures

def bounded_parallel_map(fn, items: list, max_workers: int) -> list:
    # BUG: uses as_completed, scrambling output order when item 0 is slower than item 1!
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(fn, item) for item in items]
        return [f.result() for f in concurrent.futures.as_completed(futs)]
""",
            difficulty=0.50,
        ),
    ]


# ===========================================================================
# Suite Builder, SHA-256 Seal, Integrity Self-Check & Anti-Leakage Guard
# ===========================================================================

_CACHED_GOLD_100: tuple[GoldTask, ...] | None = None


def build_cere_gold_100() -> tuple[GoldTask, ...]:
    """Return the immutable 100-task CERE-Gold-100 benchmark (20 tasks x 5 tracks)."""
    global _CACHED_GOLD_100
    if _CACHED_GOLD_100 is not None:
        return _CACHED_GOLD_100
    tasks: list[GoldTask] = []
    tasks.extend(_track1_python_algorithms())
    tasks.extend(_track2_rust_ownership_and_overflow())
    tasks.extend(_track3_formal_invariants())
    tasks.extend(_track4_security_and_parser_hardening())
    tasks.extend(_track5_concurrency_and_systems())

    if len(tasks) != 100:
        raise RuntimeError(f"CERE-Gold-100 invariant broken: expected 100 tasks, got {len(tasks)}")
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != 100:
        raise RuntimeError("CERE-Gold-100 invariant broken: duplicate task_ids")
    for tr in GOLD_100_TRACKS:
        cnt = sum(1 for t in tasks if t.track == tr)
        if cnt != 20:
            raise RuntimeError(f"Track {tr!r} expected 20 tasks, got {cnt}")
    _CACHED_GOLD_100 = tuple(tasks)
    return _CACHED_GOLD_100


def select_stratified_subset(
    tasks: Sequence[GoldTask] | None = None,
    subset_size: int = 100,
) -> tuple[GoldTask, ...]:
    """Select a deterministic track-stratified subset of size `1 <= subset_size <= len(tasks)`."""
    all_tasks = tuple(tasks) if tasks is not None else build_cere_gold_100()
    n = max(1, min(int(subset_size), len(all_tasks)))
    if n == len(all_tasks):
        return all_tasks
    by_track: dict[str, list[GoldTask]] = {tr: [] for tr in GOLD_100_TRACKS}
    for task in all_tasks:
        by_track.setdefault(task.track, []).append(task)
    selected: list[GoldTask] = []
    idx = 0
    while len(selected) < n:
        progressed = False
        for tr in GOLD_100_TRACKS:
            bucket = by_track.get(tr, [])
            if idx < len(bucket) and len(selected) < n:
                selected.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return tuple(selected)


def compute_gold_100_seal_digest(tasks: Sequence[GoldTask] | None = None) -> str:
    """Compute the immutable SHA-256 suite seal over canonical CERE-Gold-100 contents."""
    suite = sorted(
        (tasks if tasks is not None else build_cere_gold_100()),
        key=lambda x: x.task_id,
    )
    payload = [
        {
            "task_id": t.task_id,
            "track": t.track,
            "language": t.language,
            "verifier_kind": t.verifier_kind,
            "title": t.title,
            "prompt": t.prompt,
            "test_harness": t.test_harness,
            "reference_solution": t.reference_solution,
            "buggy_mutant": t.buggy_mutant,
            "difficulty": t.difficulty,
        }
        for t in suite
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assert_no_gold_leakage(
    train_prompts: Iterable[str],
    tasks: Sequence[GoldTask] | None = None,
    *,
    min_ngram_tokens: int = 10,
) -> dict[str, Any]:
    """Fail-closed Split-A/Split-B training-exclusion guard against CERE-Gold-100 leakage.

    Detects:
      1. Exact or normalized prompt match / SHA-256 fingerprint match
      2. Explicit CERE-Gold-100 `task_id` appearance in any training prompt
      3. High-overlap n-gram (`>= min_ngram_tokens` contiguous normalized tokens) match
    Raises `GoldLeakageError` immediately if ANY leak is detected.
    """
    suite = tuple(tasks) if tasks is not None else build_cere_gold_100()
    gold_sha_to_id: dict[str, str] = {}
    gold_norm_to_id: dict[str, str] = {}
    gold_ids: set[str] = set()
    gold_ngrams: dict[tuple[str, ...], str] = {}

    for t in suite:
        norm = _normalize_prompt(t.prompt)
        gold_norm_to_id[norm] = t.task_id
        gold_sha_to_id[t.prompt_sha256] = t.task_id
        gold_ids.add(t.task_id.lower())
        toks = norm.split()
        if len(toks) >= min_ngram_tokens:
            for i in range(0, len(toks) - min_ngram_tokens + 1):
                ng = tuple(toks[i : i + min_ngram_tokens])
                gold_ngrams.setdefault(ng, t.task_id)

    checked = 0
    leaks: list[dict[str, Any]] = []
    for idx, raw_p in enumerate(train_prompts):
        checked += 1
        text = str(raw_p or "")
        norm = _normalize_prompt(text)
        sha = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if sha in gold_sha_to_id:
            leaks.append({"train_index": idx, "task_id": gold_sha_to_id[sha], "reason": "exact_or_normalized_prompt_match"})
            continue
        lowered = text.lower()
        matched_id = next((gid for gid in gold_ids if re.search(rf"\b{re.escape(gid)}\b", lowered)), None)
        if matched_id is not None:
            leaks.append({"train_index": idx, "task_id": matched_id, "reason": "gold_task_id_reference"})
            continue
        toks = norm.split()
        if len(toks) >= min_ngram_tokens:
            for i in range(0, len(toks) - min_ngram_tokens + 1):
                ng = tuple(toks[i : i + min_ngram_tokens])
                if ng in gold_ngrams:
                    leaks.append({"train_index": idx, "task_id": gold_ngrams[ng], "reason": f"ngram_{min_ngram_tokens}_overlap"})
                    break

    if leaks:
        sample = leaks[0]
        raise GoldLeakageError(
            f"CERE-Gold-100 leakage detected in {len(leaks)} training prompt(s); "
            f"first violation at index {sample['train_index']} matching {sample['task_id']} ({sample['reason']})"
        )
    return {
        "clean": True,
        "train_prompts_checked": checked,
        "gold_tasks_guarded": len(suite),
        "gold_100_seal_digest": compute_gold_100_seal_digest(suite),
        "checked_at_et": format_et(),
    }


def verify_gold_100_integrity(
    tasks: Sequence[GoldTask] | None = None,
    *,
    max_workers: int = 8,
    check_mutants: bool = True,
    timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute ALL reference solutions (must pass) and buggy mutants (must fail)."""
    t0 = time.monotonic()
    suite = tuple(tasks) if tasks is not None else build_cere_gold_100()
    seal = compute_gold_100_seal_digest(suite)
    rustc_bin = find_rustc_binary()

    def _check_one(task: GoldTask) -> dict[str, Any]:
        ref_res = grade_gold_task(task, task.reference_solution, timeout_sec=timeout_sec, rustc_bin=rustc_bin)
        mut_res: GoldGradeResult | None = None
        if check_mutants:
            mut_res = grade_gold_task(task, task.buggy_mutant, timeout_sec=timeout_sec, rustc_bin=rustc_bin)
        return {
            "task_id": task.task_id,
            "track": task.track,
            "language": task.language,
            "verifier_kind": task.verifier_kind,
            "reference_passed": ref_res.passed,
            "reference_status": ref_res.status,
            "reference_skipped": ref_res.skipped,
            "reference_error": ref_res.error_summary,
            "reference_latency_ms": ref_res.latency_ms,
            "mutant_failed_as_expected": (not mut_res.passed) if (mut_res is not None and not mut_res.skipped) else None,
            "mutant_status": mut_res.status if mut_res is not None else None,
        }

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = [pool.submit(_check_one, t) for t in suite]
        for fut in futs:
            rows.append(fut.result())

    ref_passed = sum(1 for r in rows if r["reference_passed"])
    ref_skipped = sum(1 for r in rows if r["reference_skipped"])
    ref_evaluated = len(rows) - ref_skipped
    ref_failed = [r for r in rows if not r["reference_passed"] and not r["reference_skipped"]]

    mutant_caught = sum(1 for r in rows if r["mutant_failed_as_expected"] is True)
    mutant_escaped = [r for r in rows if r["mutant_failed_as_expected"] is False]

    per_track: dict[str, dict[str, int]] = {}
    for tr in GOLD_100_TRACKS:
        tr_rows = [r for r in rows if r["track"] == tr]
        per_track[tr] = {
            "total": len(tr_rows),
            "reference_passed": sum(1 for r in tr_rows if r["reference_passed"]),
            "reference_skipped": sum(1 for r in tr_rows if r["reference_skipped"]),
            "mutant_caught": sum(1 for r in tr_rows if r["mutant_failed_as_expected"] is True),
        }

    all_ok = (len(ref_failed) == 0) and (len(mutant_escaped) == 0) and (ref_evaluated > 0)
    return {
        "schema": SCHEMA_GOLD_100_INTEGRITY,
        "verified_at_et": format_et(),
        "gold_100_seal_digest": seal,
        "total_tasks": len(rows),
        "rustc_available": rustc_bin is not None,
        "rustc_bin": rustc_bin,
        "z3_available": _is_z3_available(),
        "reference_evaluated": ref_evaluated,
        "reference_passed": ref_passed,
        "reference_skipped": ref_skipped,
        "reference_failures": ref_failed,
        "mutants_checked": check_mutants,
        "mutants_caught": mutant_caught,
        "mutants_escaped": mutant_escaped,
        "integrity_passed": all_ok,
        "per_track": per_track,
        "wall_sec": round(time.monotonic() - t0, 3),
    }


def build_gold_100_manifest(
    tasks: Sequence[GoldTask] | None = None,
    integrity_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit canonical immutable `cere_gold_100_manifest.json` payload (strictly ET)."""
    suite = tuple(tasks) if tasks is not None else build_cere_gold_100()
    seal = compute_gold_100_seal_digest(suite)
    return {
        "schema": SCHEMA_GOLD_100_MANIFEST,
        "generated_at_et": format_et(),
        "gold_100_seal_digest": seal,
        "total_tasks": len(suite),
        "tracks": {tr: sum(1 for t in suite if t.track == tr) for tr in GOLD_100_TRACKS},
        "rustc_available": find_rustc_binary() is not None,
        "z3_available": _is_z3_available(),
        "integrity_summary": {
            "integrity_passed": integrity_report.get("integrity_passed"),
            "reference_passed": integrity_report.get("reference_passed"),
            "reference_evaluated": integrity_report.get("reference_evaluated"),
            "reference_skipped": integrity_report.get("reference_skipped"),
            "mutants_caught": integrity_report.get("mutants_caught"),
        }
        if integrity_report
        else None,
        "tasks": [
            {
                "task_id": t.task_id,
                "track": t.track,
                "language": t.language,
                "verifier_kind": t.verifier_kind,
                "title": t.title,
                "difficulty": t.difficulty,
                "prompt_sha256": t.prompt_sha256,
            }
            for t in suite
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CERE-Gold-100 Immutable Compiler-Graded Benchmark")
    parser.add_argument("--verify", action="store_true", help="Run full 100/100 reference + mutant self-check")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional output path for manifest JSON")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel subprocess workers for --verify")
    parser.add_argument("--json", action="store_true", dest="emit_json", help="Emit JSON output")
    args = parser.parse_args(list(argv) if argv is not None else None)

    suite = build_cere_gold_100()
    integrity: dict[str, Any] | None = None
    if args.verify:
        integrity = verify_gold_100_integrity(suite, max_workers=args.max_workers, check_mutants=True)

    manifest = build_gold_100_manifest(suite, integrity_report=integrity)
    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_obj = integrity if integrity is not None else manifest
    if args.emit_json:
        print(json.dumps(out_obj, indent=2, ensure_ascii=False))
    else:
        if integrity is not None:
            print(
                f"[CERE-Gold-100 Integrity] passed={integrity['integrity_passed']} "
                f"ref={integrity['reference_passed']}/{integrity['reference_evaluated']} "
                f"(skipped={integrity['reference_skipped']}) "
                f"mutants_caught={integrity['mutants_caught']}/{integrity['reference_evaluated']} "
                f"seal={integrity['gold_100_seal_digest'][:16]}... "
                f"wall={integrity['wall_sec']}s at {integrity['verified_at_et']}"
            )
        else:
            print(
                f"[CERE-Gold-100 Manifest] total={manifest['total_tasks']} "
                f"seal={manifest['gold_100_seal_digest'][:16]}... at {manifest['generated_at_et']}"
            )
    if integrity is not None and not integrity["integrity_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
