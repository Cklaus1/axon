#!/usr/bin/env python3
"""EditPrecisionBench: Surgical Patch, Search-Replace, 3-Way Merge & AST-Validity Fidelity.

Hermetically stress-tests edit mechanics across tricky real-world failure modes:
  1. Disambiguating duplicate code blocks via surrounding context
  2. Preserving tabs vs spaces and CRLF line endings without corrupting indentation
  3. Non-overlapping multi-hunk atomic application
  4. Rejecting ambiguous / stale targets cleanly (fail-closed, zero partial corruption)
  5. Post-edit AST syntax validity (Python `ast.parse`) & unintended diff-churn ratio
  6. Clean 3-way merge resolution when base/ours/theirs touch disjoint lines vs conflict detection
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def apply_atomic_edits(source: str, edits: list[tuple[str, str]], *, require_unique: bool = True) -> tuple[bool, str, str]:
    """Apply a batch of (target, replacement) edits atomically against pre-call `source`."""
    spans: list[tuple[int, int, str]] = []
    for idx, (target, replacement) in enumerate(edits):
        if not target:
            return False, source, f"empty_target_{idx}"
        count = source.count(target)
        if count == 0:
            return False, source, f"target_not_found_{idx}"
        if require_unique and count > 1:
            return False, source, f"ambiguous_target_{idx}_matches_{count}"
        start = source.index(target)
        spans.append((start, start + len(target), replacement))

    spans.sort(key=lambda s: s[0])
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            return False, source, "overlapping_edits"

    out = source
    for start, end, rep in reversed(spans):
        out = out[:start] + rep + out[end:]
    return True, out, "ok"


def three_way_line_merge(base: str, ours: str, theirs: str) -> tuple[bool, str]:
    """Deterministic line-level 3-way merge: merges disjoint hunks cleanly, fails closed on true conflict."""
    b_lines = base.splitlines(keepends=True)
    o_lines = ours.splitlines(keepends=True)
    t_lines = theirs.splitlines(keepends=True)
    if len(b_lines) != len(o_lines) or len(b_lines) != len(t_lines):
        # Fallback for same-side-only length change
        if ours == base:
            return True, theirs
        if theirs == base:
            return True, ours
        return False, ""
    merged: list[str] = []
    for b, o, t in zip(b_lines, o_lines, t_lines):
        if o == t:
            merged.append(o)
        elif o == b:
            merged.append(t)
        elif t == b:
            merged.append(o)
        else:
            return False, ""
    return True, "".join(merged)


def compute_changed_lines(before: str, after: str) -> int:
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=0)
    return sum(1 for ln in diff if (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---")))


def run_edit_precision_corpus() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    # 1. Duplicate block disambiguation + Python AST check
    py_dup = (
        "def alpha(x):\n"
        "    return x + 1\n\n"
        "def beta(x):\n"
        "    return x + 1\n"
    )
    ok_ambig, out_ambig, reason_ambig = apply_atomic_edits(py_dup, [("    return x + 1", "    return x + 2")], require_unique=True)
    cases.append({"case": "reject_ambiguous_duplicate", "passed": (not ok_ambig) and out_ambig == py_dup and "ambiguous" in reason_ambig})

    ok_uniq, out_uniq, _ = apply_atomic_edits(
        py_dup, [("def beta(x):\n    return x + 1", "def beta(x):\n    return x * 2")], require_unique=True
    )
    ast_ok = False
    if ok_uniq:
        try:
            ast.parse(out_uniq)
            ast_ok = "def alpha(x):\n    return x + 1" in out_uniq and "return x * 2" in out_uniq
        except SyntaxError:
            ast_ok = False
    churn = compute_changed_lines(py_dup, out_uniq)
    cases.append({"case": "disambiguated_context_edit_ast_valid", "passed": ok_uniq and ast_ok and churn <= 2, "changed_lines": churn})

    # 2. CRLF + tabs preservation
    crlf_src = "fn main() {\r\n\tlet x = 1;\r\n\tprintln!(\"{}\", x);\r\n}\r\n"
    ok_crlf, out_crlf, _ = apply_atomic_edits(crlf_src, [("\tlet x = 1;\r\n", "\tlet x = 42;\r\n")])
    cases.append({"case": "preserve_tabs_and_crlf", "passed": ok_crlf and "\r\n\tlet x = 42;\r\n" in out_crlf})

    # 3. Atomic multi-hunk Python edit (non-overlapping) + rollback on overlap
    multi_src = "A = 1\nB = 2\nC = 3\nD = 4\n"
    ok_mh, out_mh, _ = apply_atomic_edits(multi_src, [("A = 1", "A = 10"), ("D = 4", "D = 40")])
    ast_mh = False
    try:
        ast.parse(out_mh)
        ast_mh = out_mh == "A = 10\nB = 2\nC = 3\nD = 40\n"
    except SyntaxError:
        ast_mh = False
    cases.append({"case": "atomic_multi_hunk_edit", "passed": ok_mh and ast_mh})

    ok_ov, out_ov, reason_ov = apply_atomic_edits(multi_src, [("A = 1\nB = 2", "X = 0"), ("B = 2\nC = 3", "Y = 0")])
    cases.append({"case": "reject_overlapping_hunks_atomically", "passed": (not ok_ov) and out_ov == multi_src and reason_ov == "overlapping_edits"})

    # 4. 3-way merge: disjoint succeeds, conflicting fails closed
    base = "line1\nline2\nline3\n"
    ours = "line1_ours\nline2\nline3\n"
    theirs = "line1\nline2\nline3_theirs\n"
    m_ok, m_out = three_way_line_merge(base, ours, theirs)
    cases.append({"case": "three_way_disjoint_merge", "passed": m_ok and m_out == "line1_ours\nline2\nline3_theirs\n"})

    c_ok, _ = three_way_line_merge(base, "line1_a\nline2\nline3\n", "line1_b\nline2\nline3\n")
    cases.append({"case": "three_way_conflict_fail_closed", "passed": not c_ok})

    passed = sum(1 for c in cases if c["passed"])
    rate = round((passed / len(cases)) * 100.0, 2) if cases else 100.0
    return {
        "total_cases": len(cases),
        "passed_cases": passed,
        "first_try_fidelity_pct": rate,
        "cases": cases,
    }


def run_edit_precision_bench(*, out_dir: Path | None = None) -> dict[str, Any]:
    corpus = run_edit_precision_corpus()
    gate_pass = bool(corpus["first_try_fidelity_pct"] == 100.0)
    report = {
        "schema": "axon.edit_precision_bench.report/1",
        "ts_et": _now_et(),
        "corpus": corpus,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "EDIT_PRECISION_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "EDIT_PRECISION_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    c = report["corpus"]
    return "\n".join(
        [
            "# EditPrecisionBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **First-Try Edit Fidelity:** `{c['first_try_fidelity_pct']}%` (`{c['passed_cases']}/{c['total_cases']}` cases)",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EditPrecisionBench: surgical patch, merge, and AST validity benchmark")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = run_edit_precision_bench(out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
