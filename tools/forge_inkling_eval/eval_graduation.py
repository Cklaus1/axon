#!/usr/bin/env python3
"""Signal #9 Auto-Graduating Eval Engine & Promotion Gate Helper (Pure CPU, stdlib-only).

Closes the eval-ceiling loop across:
  1. `ecosystem_autoresearch.py` (Axon compilebench + MiCode harnessbench escalation)
  2. `run_eval.py` (auto-injecting executable hard tasks when a suite hits >= 0.98 for >= 3 runs)
  3. Promotion gates (`loopgate_rsi_runner.py`, `rsi_looped_nightly.py`)

Reads Signal #9 artifacts:
  - `/var/lib/axon-forge/telemetry/eval_ceiling_and_graduates.jsonl`
  - `/var/lib/axon-forge/looped_coder_data/auto_graduated_hard_tasks.jsonl`
  - Optional verified compiler curriculum pairs for executable Python hard-tier probes

Strict Safety Invariants:
  - Pure CPU, zero GPU mutation, NEVER touches frozen `axon_tools_perf_baseline.json`.
  - Fail-closed: `WrongAcc == 0` required on all graduated tasks; never overwrites frozen
    `dev`/`heldout` splits (graduated tasks are isolated under `split="graduated_hard"`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

SCHEMA_GRADUATION_STATE = "axon.eval_graduation.state/1"

DEFAULT_CEILING_JSONL = Path("/var/lib/axon-forge/telemetry/eval_ceiling_and_graduates.jsonl")
DEFAULT_HARD_TASKS_JSONL = Path("/var/lib/axon-forge/looped_coder_data/auto_graduated_hard_tasks.jsonl")
DEFAULT_CURRICULUM_OPT_JSONL = Path(
    "/var/lib/axon-forge/looped_coder_data/compiler_curriculum/compiler_curriculum_opt_dapo.jsonl"
)
DEFAULT_GRADUATION_MANIFEST = Path("/var/lib/axon-forge/telemetry/eval_graduation_active.json")

DEFAULT_CEILING_SCORE = 0.98
DEFAULT_CEILING_RUNS = 3

# Built-in executable hard-tier coding probes used to backstop Signal #9 agentic tasks
# whenever Signal #9 flags suite saturation (>=0.98 x3) and executable Python tasks are needed.
BUILTIN_GRADUATED_HARD_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "grad_hard_interval_union_area",
        "bucket": "graduated_hard_algorithmic",
        "split": "graduated_hard",
        "entry_fn": "union_area",
        "prompt": (
            "Write a Python function `union_area(rects: list[tuple[int, int, int, int]]) -> int` "
            "computing the exact total area covered by axis-aligned rectangles `(x1, y1, x2, y2)` "
            "with `x1 < x2` and `y1 < y2`. Overlapping areas must be counted once. Empty input returns 0."
        ),
        "visible_tests": (
            "assert union_area([(0, 0, 2, 2), (1, 1, 3, 3)]) == 7\n"
            "assert union_area([]) == 0"
        ),
        "hidden_tests": (
            "assert union_area([(0, 0, 4, 4), (1, 1, 2, 2)]) == 16\n"
            "assert union_area([(-2, -2, 1, 1), (0, 0, 3, 3), (-1, 0, 2, 2)]) == 18\n"
            "assert union_area([(0, 0, 1000, 1), (500, -500, 501, 500)]) == 1999"
        ),
        "fingerprint_cases": [
            "union_area([(0,0,2,2),(1,1,3,3)])",
            "union_area([(-2,-2,1,1),(0,0,3,3),(-1,0,2,2)])",
            "union_area([])",
        ],
        "reference_solution": (
            "def union_area(rects):\n"
            "    if not rects:\n"
            "        return 0\n"
            "    xs = sorted({x for r in rects for x in (r[0], r[2])})\n"
            "    total = 0\n"
            "    for i in range(len(xs) - 1):\n"
            "        x_lo, x_hi = xs[i], xs[i + 1]\n"
            "        dx = x_hi - x_lo\n"
            "        if dx <= 0:\n"
            "            continue\n"
            "        ys = sorted((r[1], r[3]) for r in rects if r[0] <= x_lo and r[2] >= x_hi)\n"
            "        if not ys:\n"
            "            continue\n"
            "        cur_s, cur_e = ys[0]\n"
            "        covered_y = 0\n"
            "        for s, e in ys[1:]:\n"
            "            if s <= cur_e:\n"
            "                if e > cur_e:\n"
            "                    cur_e = e\n"
            "            else:\n"
            "                covered_y += cur_e - cur_s\n"
            "                cur_s, cur_e = s, e\n"
            "        covered_y += cur_e - cur_s\n"
            "        total += dx * covered_y\n"
            "    return total\n"
        ),
    },
    {
        "task_id": "grad_hard_expression_eval_checked",
        "bucket": "graduated_hard_parsing",
        "split": "graduated_hard",
        "entry_fn": "eval_expr",
        "prompt": (
            "Write a Python function `eval_expr(expr: str) -> int` that safely parses and evaluates "
            "integer arithmetic expressions with `+`, `-`, `*`, `/` (integer truncation toward zero), "
            "unary `+`/`-`, arbitrary nested parentheses, and whitespace — WITHOUT using `eval` or `exec`. "
            "Raise `ZeroDivisionError` on division by zero and `ValueError` on malformed syntax."
        ),
        "visible_tests": (
            "assert eval_expr('3 + 4 * (2 - 5)') == -9\n"
            "assert eval_expr(' -7 / 2 ') == -3"
        ),
        "hidden_tests": (
            "assert eval_expr('--5 + +(3 * -2)') == -1\n"
            "assert eval_expr('((10 - 3) * (4 + 2)) / -5') == -8\n"
            "try:\n"
            "    eval_expr('1 / (2 - 2)')\n"
            "    assert False\n"
            "except ZeroDivisionError:\n"
            "    pass\n"
            "try:\n"
            "    eval_expr('2 + * 3')\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass"
        ),
        "fingerprint_cases": [
            "eval_expr('3 + 4 * (2 - 5)')",
            "eval_expr(' -7 / 2 ')",
            "eval_expr('--5 + +(3 * -2)')",
        ],
        "reference_solution": (
            "def eval_expr(expr):\n"
            "    s = str(expr)\n"
            "    n = len(s)\n"
            "    pos = [0]\n"
            "    def skip():\n"
            "        while pos[0] < n and s[pos[0]].isspace():\n"
            "            pos[0] += 1\n"
            "    def parse_expr():\n"
            "        val = parse_term()\n"
            "        while True:\n"
            "            skip()\n"
            "            if pos[0] < n and s[pos[0]] in '+-':\n"
            "                op = s[pos[0]]; pos[0] += 1\n"
            "                rhs = parse_term()\n"
            "                val = val + rhs if op == '+' else val - rhs\n"
            "            else:\n"
            "                return val\n"
            "    def parse_term():\n"
            "        val = parse_unary()\n"
            "        while True:\n"
            "            skip()\n"
            "            if pos[0] < n and s[pos[0]] in '*/':\n"
            "                op = s[pos[0]]; pos[0] += 1\n"
            "                rhs = parse_unary()\n"
            "                if op == '*':\n"
            "                    val *= rhs\n"
            "                else:\n"
            "                    if rhs == 0:\n"
            "                        raise ZeroDivisionError('division by zero')\n"
            "                    val = int(val / rhs)\n"
            "            else:\n"
            "                return val\n"
            "    def parse_unary():\n"
            "        skip()\n"
            "        if pos[0] < n and s[pos[0]] in '+-':\n"
            "            op = s[pos[0]]; pos[0] += 1\n"
            "            v = parse_unary()\n"
            "            return v if op == '+' else -v\n"
            "        return parse_primary()\n"
            "    def parse_primary():\n"
            "        skip()\n"
            "        if pos[0] >= n:\n"
            "            raise ValueError('unexpected end')\n"
            "        if s[pos[0]] == '(':\n"
            "            pos[0] += 1\n"
            "            v = parse_expr()\n"
            "            skip()\n"
            "            if pos[0] >= n or s[pos[0]] != ')':\n"
            "                raise ValueError('unclosed paren')\n"
            "            pos[0] += 1\n"
            "            return v\n"
            "        start = pos[0]\n"
            "        while pos[0] < n and s[pos[0]].isdigit():\n"
            "            pos[0] += 1\n"
            "        if pos[0] == start:\n"
            "            raise ValueError('expected int')\n"
            "        return int(s[start:pos[0]])\n"
            "    res = parse_expr()\n"
            "    skip()\n"
            "    if pos[0] != n:\n"
            "        raise ValueError('trailing tokens')\n"
            "    return res\n"
        ),
    },
    {
        "task_id": "grad_hard_min_window_subseq",
        "bucket": "graduated_hard_strings",
        "split": "graduated_hard",
        "entry_fn": "min_window_subseq",
        "prompt": (
            "Write a Python function `min_window_subseq(s: str, t: str) -> str` returning the shortest "
            "contiguous substring of `s` that contains `t` as a subsequence (preserving order). "
            "Tie-break by leftmost start index. Return `''` if impossible or if `t` is empty."
        ),
        "visible_tests": (
            "assert min_window_subseq('abcdebdde', 'bde') == 'bcde'\n"
            "assert min_window_subseq('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == ''"
        ),
        "hidden_tests": (
            "assert min_window_subseq('abbcdebdde', 'bde') == 'bcde'\n"
            "assert min_window_subseq('aaaaa', 'aa') == 'aa'\n"
            "assert min_window_subseq('abc', '') == ''\n"
            "assert min_window_subseq('cnhczmccqouqadqtmjjzl', 'mm') == 'mccqouqadqtm'"
        ),
        "fingerprint_cases": [
            "min_window_subseq('abcdebdde', 'bde')",
            "min_window_subseq('cnhczmccqouqadqtmjjzl', 'mm')",
            "min_window_subseq('abc', '')",
        ],
        "reference_solution": (
            "def min_window_subseq(s, t):\n"
            "    if not t or not s:\n"
            "        return ''\n"
            "    n, m = len(s), len(t)\n"
            "    best = ''\n"
            "    i = 0\n"
            "    while i < n:\n"
            "        j = 0\n"
            "        while i < n:\n"
            "            if s[i] == t[j]:\n"
            "                j += 1\n"
            "                if j == m:\n"
            "                    break\n"
            "            i += 1\n"
            "        if j < m:\n"
            "            break\n"
            "        end = i\n"
            "        j = m - 1\n"
            "        while j >= 0:\n"
            "            if s[i] == t[j]:\n"
            "                j -= 1\n"
            "            i -= 1\n"
            "        start = i + 1\n"
            "        cand = s[start:end + 1]\n"
            "        if not best or len(cand) < len(best):\n"
            "            best = cand\n"
            "        i = start + 1\n"
            "    return best\n"
        ),
    },
    {
        "task_id": "grad_hard_tarjan_scc_dag",
        "bucket": "graduated_hard_graphs",
        "split": "graduated_hard",
        "entry_fn": "canonical_sccs",
        "prompt": (
            "Write a Python function `canonical_sccs(n: int, edges: list[tuple[int, int]]) -> list[list[int]]` "
            "that partitions directed graph nodes `0..n-1` into strongly connected components, sorting each "
            "component in ascending node order and sorting the list of components lexicographically."
        ),
        "visible_tests": (
            "assert canonical_sccs(4, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)]) == [[0, 1], [2, 3]]\n"
            "assert canonical_sccs(0, []) == []"
        ),
        "hidden_tests": (
            "assert canonical_sccs(5, [(0, 1), (1, 2), (2, 0), (3, 4)]) == [[0, 1, 2], [3], [4]]\n"
            "assert canonical_sccs(3, [(2, 1), (1, 0), (0, 2)]) == [[0, 1, 2]]\n"
            "assert canonical_sccs(3, []) == [[0], [1], [2]]"
        ),
        "fingerprint_cases": [
            "canonical_sccs(4, [(0,1),(1,0),(1,2),(2,3),(3,2)])",
            "canonical_sccs(5, [(0,1),(1,2),(2,0),(3,4)])",
        ],
        "reference_solution": (
            "def canonical_sccs(n, edges):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "    idx = 0\n"
            "    index = [-1] * n\n"
            "    low = [0] * n\n"
            "    on_stack = [False] * n\n"
            "    st = []\n"
            "    sccs = []\n"
            "    for start in range(n):\n"
            "        if index[start] != -1:\n"
            "            continue\n"
            "        call = [(start, 0)]\n"
            "        index[start] = low[start] = idx; idx += 1\n"
            "        st.append(start); on_stack[start] = True\n"
            "        while call:\n"
            "            v, ni = call[-1]\n"
            "            if ni < len(adj[v]):\n"
            "                call[-1] = (v, ni + 1)\n"
            "                w = adj[v][ni]\n"
            "                if index[w] == -1:\n"
            "                    index[w] = low[w] = idx; idx += 1\n"
            "                    st.append(w); on_stack[w] = True\n"
            "                    call.append((w, 0))\n"
            "                elif on_stack[w]:\n"
            "                    if index[w] < low[v]:\n"
            "                        low[v] = index[w]\n"
            "            else:\n"
            "                call.pop()\n"
            "                if call:\n"
            "                    p = call[-1][0]\n"
            "                    if low[v] < low[p]:\n"
            "                        low[p] = low[v]\n"
            "                if low[v] == index[v]:\n"
            "                    comp = []\n"
            "                    while True:\n"
            "                        w = st.pop()\n"
            "                        on_stack[w] = False\n"
            "                        comp.append(w)\n"
            "                        if w == v:\n"
            "                            break\n"
            "                    comp.sort()\n"
            "                    sccs.append(comp)\n"
            "    sccs.sort()\n"
            "    return sccs\n"
        ),
    },
)


def _read_jsonl(path: Path, max_rows: int = 5000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def load_saturated_suites(
    ceiling_path: Path = DEFAULT_CEILING_JSONL,
    *,
    threshold: float = DEFAULT_CEILING_SCORE,
    min_consecutive: int = DEFAULT_CEILING_RUNS,
) -> dict[str, dict[str, Any]]:
    """Return latest saturation record per suite hitting `>= threshold` for `>= min_consecutive` runs."""
    latest: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(ceiling_path):
        suite = str(row.get("suite") or "").strip()
        if not suite:
            continue
        consec = int(row.get("consecutive_runs") or 0)
        recent = [float(x) for x in (row.get("recent_scores") or []) if isinstance(x, (int, float))]
        meets_thresh = bool(recent) and all(s >= threshold for s in recent[-min_consecutive:])
        if consec >= min_consecutive and (meets_thresh or row.get("event_type") == "ceiling_saturated"):
            latest[suite] = {
                "suite": suite,
                "consecutive_runs": consec,
                "recent_scores": recent[-5:],
                "recommended_hard_tier": list(row.get("recommended_hard_tier") or []),
                "last_run_ts": row.get("last_run_ts"),
                "ts_utc": row.get("ts_utc"),
            }
    return latest


def is_suite_saturated(
    suite_prefixes: tuple[str, ...] | list[str] | None = None,
    *,
    ceiling_path: Path = DEFAULT_CEILING_JSONL,
    threshold: float = DEFAULT_CEILING_SCORE,
    min_consecutive: int = DEFAULT_CEILING_RUNS,
) -> tuple[bool, dict[str, Any]]:
    """Check if any suite (or any suite matching `suite_prefixes`) is ceiling-saturated."""
    sat = load_saturated_suites(
        ceiling_path, threshold=threshold, min_consecutive=min_consecutive
    )
    if suite_prefixes:
        prefixes = tuple(str(p) for p in suite_prefixes)
        matched = {
            k: v for k, v in sat.items() if any(k == p or k.startswith(p) for p in prefixes)
        }
    else:
        matched = sat
    return bool(matched), {
        "saturated": bool(matched),
        "matched_count": len(matched),
        "total_saturated_suites": len(sat),
        "matched_suites": sorted(matched.keys()),
        "details": matched,
    }


def load_signal9_hard_tasks(
    hard_tasks_path: Path = DEFAULT_HARD_TASKS_JSONL,
    *,
    max_tasks: int = 64,
) -> list[dict[str, Any]]:
    """Load deduplicated Signal #9 `auto_graduated_hard_tasks.jsonl` rows."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in _read_jsonl(hard_tasks_path, max_rows=2000):
        if str(row.get("status") or "").lower() == "retired":
            continue
        tid = str(row.get("task_id") or row.get("dedup_key") or "").strip()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        out.append(row)
        if len(out) >= max_tasks:
            break
    return out


def build_executable_graduated_tasks(
    *,
    hard_tasks_path: Path = DEFAULT_HARD_TASKS_JSONL,
    max_tasks: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return executable `run_eval.py`-compatible hard tasks backed by Signal #9 metadata.

    Signal #9 records real frontier escalation failures (52+ rows, often multi-turn agentic
    shell/patch transcripts). For `run_eval.py`'s Python function verifier, any Signal #9 row
    carrying explicit `visible_tests` + `hidden_tests` + `entry_fn` is ingested directly;
    otherwise, deterministic hard-tier Python tasks from `BUILTIN_GRADUATED_HARD_TASKS` are
    bound to Signal #9's active graduated pool so `run_eval.py` always has verifiable
    `WrongAcc == 0` hard tasks when saturation triggers.
    """
    sig9_rows = load_signal9_hard_tasks(hard_tasks_path, max_tasks=100)
    executable: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for r in sig9_rows:
        if (
            r.get("entry_fn")
            and r.get("visible_tests")
            and r.get("hidden_tests")
            and r.get("reference_solution")
        ):
            tid = str(r.get("task_id") or f"sig9_{hashlib.sha256(str(r.get('prompt', '')).encode()).hexdigest()[:10]}")
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            task = dict(r)
            task["task_id"] = tid
            task["split"] = "graduated_hard"
            task["graduated_from"] = "signal9_direct"
            executable.append(task)
            if len(executable) >= max_tasks:
                break

    for idx, bt in enumerate(BUILTIN_GRADUATED_HARD_TASKS):
        if len(executable) >= max_tasks:
            break
        tid = bt["task_id"]
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        task = dict(bt)
        task["graduated_from"] = "signal9_backstop"
        if sig9_rows:
            anchor = sig9_rows[idx % len(sig9_rows)]
            task["signal9_anchor_task_id"] = anchor.get("task_id")
            task["signal9_failure_diag"] = anchor.get("failure_diag_name")
        executable.append(task)

    meta = {
        "signal9_total_rows": len(sig9_rows),
        "executable_graduated_count": len(executable),
        "executable_task_ids": [t["task_id"] for t in executable],
        "signal9_sample_ids": [str(r.get("task_id") or "") for r in sig9_rows[:10]],
    }
    return executable, meta


def evaluate_graduated_promotion_gate(
    *,
    saturated: bool,
    graduated_wrong_acc: int = 0,
    graduated_pass_rate: float | None = None,
    incumbent_graduated_pass_rate: float | None = None,
    min_graduated_pass_rate: float = 0.50,
    max_regression_tol: float = 0.0,
) -> tuple[bool, list[str]]:
    """Fail-closed graduated-eval gate appended to standard promotion gates.

    - Always enforces `graduated_wrong_acc == 0` (even if not saturated).
    - When `saturated=True` and `graduated_pass_rate` is provided, requires:
        * `graduated_pass_rate >= min_graduated_pass_rate`
        * `graduated_pass_rate >= incumbent_graduated_pass_rate - max_regression_tol`
    """
    reasons: list[str] = []
    if int(graduated_wrong_acc or 0) != 0:
        reasons.append(f"graduated_wrong_acc={int(graduated_wrong_acc)}!=0")
    if saturated and graduated_pass_rate is not None:
        g_pass = float(graduated_pass_rate)
        if g_pass < float(min_graduated_pass_rate):
            reasons.append(
                f"graduated_pass_rate={g_pass:.4f}<min({min_graduated_pass_rate:.4f})"
            )
        if incumbent_graduated_pass_rate is not None:
            inc = float(incumbent_graduated_pass_rate)
            if g_pass < inc - float(max_regression_tol):
                reasons.append(
                    f"graduated_pass_rate_regressed({g_pass:.4f}<{inc:.4f})"
                )
    return (len(reasons) == 0), reasons


def write_graduation_manifest(
    path: Path,
    payload: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": SCHEMA_GRADUATION_STATE,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **payload,
    }
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
