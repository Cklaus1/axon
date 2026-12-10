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

# Max characters after an anchor offset within which the anchored target must occur.
# Tight enough that duplicate targets in adjacent sibling functions stay disambiguated.
window_radius = 100


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def apply_atomic_edits(
    source: str,
    edits: list[tuple[str, str]],
    *,
    require_unique: bool = True,
) -> tuple[bool, str, str]:
    """Apply a batch of edits atomically against pre-call `source`.

    Each edit is `(target, replacement)` or `(target, replacement, anchor_start)`. With an anchor
    offset, the target must occur within `window_radius` characters after the anchor, so duplicate
    bare targets (e.g. two identical `return null;` lines) are disambiguated by surrounding
    function context. The batch stays atomic (no partial application on rejection).
    """
    spans: list[tuple[int, int, str]] = []
    for idx, edit in enumerate(edits):
        target, replacement = edit[0], edit[1]
        anchor = edit[2] if len(edit) > 2 else None
        if not target:
            return False, source, f"empty_target_{idx}"
        count = source.count(target)
        if count == 0:
            return False, source, f"target_not_found_{idx}"
        if anchor is not None:
            found: list[int] = []
            pos = source.find(target)
            while pos != -1:
                found.append(pos)
                pos = source.find(target, pos + 1)
            near = [p for p in found if anchor <= p < anchor + window_radius]
            if not near:
                return False, source, f"ambiguous_target_{idx}_no_anchor_match"
            if len(near) > 1:
                return False, source, f"ambiguous_target_{idx}_matches_{len(near)}"
            spans.append((near[0], near[0] + len(target), replacement))
            continue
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
        # diff3-style variable-length disjoint hunk merge
        sm_o = difflib.SequenceMatcher(None, b_lines, o_lines)
        sm_t = difflib.SequenceMatcher(None, b_lines, t_lines)
        o_hunks: list[tuple[int, int, list[str]]] = []
        t_hunks: list[tuple[int, int, list[str]]] = []
        for tag, i1, i2, j1, j2 in sm_o.get_opcodes():
            if tag != "equal":
                o_hunks.append((i1, i2, o_lines[j1:j2]))
        for tag, i1, i2, j1, j2 in sm_t.get_opcodes():
            if tag != "equal":
                t_hunks.append((i1, i2, t_lines[j1:j2]))
        # Check for overlapping hunks between ours and theirs
        for a1, a2, rep_a in o_hunks:
            for b1, b2, rep_b in t_hunks:
                if not (a2 < b1 or b2 < a1):
                    # Overlapping or touching — check if identical edit
                    if a1 == b1 and a2 == b2 and rep_a == rep_b:
                        continue  # deduplicate identical edit
                    return False, ""
        # Merge all disjoint hunks in base-index order (deduplicating identical edits so they are emitted only once)
        all_hunks: list[tuple[int, int, list[str]]] = []
        seen_hunks: set[tuple[int, int, tuple[str, ...]]] = set()
        for a1, a2, rep_a in o_hunks:
            key = (a1, a2, tuple(rep_a))
            if key not in seen_hunks:
                seen_hunks.add(key)
                all_hunks.append((a1, a2, rep_a))
        for b1, b2, rep_b in t_hunks:
            key = (b1, b2, tuple(rep_b))
            if key not in seen_hunks:
                seen_hunks.add(key)
                all_hunks.append((b1, b2, rep_b))
        all_hunks.sort(key=lambda h: h[0])
        out: list[str] = []
        cursor = 0
        for h_start, h_end, h_rep in all_hunks:
            out.extend(b_lines[cursor:h_start])
            out.extend(h_rep)
            cursor = h_end
        out.extend(b_lines[cursor:])
        return True, "".join(out)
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

    # 5. Hard real-world multi-language refactor cases (harder adversarial corpus)
    # 5a. Rust lifetime/trait multi-hunk: two non-overlapping edits, brace balance + churn cap.
    rust_src = (
        "impl<'a, T: Copy> Widget for &'a T {\n"
        "    fn render(&self) -> String {\n"
        "        match self {\n"
        "            T::A => \"a\".to_string(),\n"
        "            T::B => \"b\".to_string(),\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    ok_rs, out_rs, _ = apply_atomic_edits(
        rust_src,
        [
            ("impl<'a, T: Copy> Widget for &'a T {", "impl<'a, T: Copy + Clone> Widget for &'a T {"),
            ("T::A => \"a\".to_string(),", "T::A => \"A!\".to_string(),"),
        ],
    )
    rs_braces_balanced = ok_rs and out_rs.count("{") == out_rs.count("}")
    rs_churn = compute_changed_lines(rust_src, out_rs)
    cases.append(
        {
            "case": "rust_lifetime_trait_multi_hunk",
            "passed": ok_rs and rs_braces_balanced and rs_churn <= 4,
            "changed_lines": rs_churn,
        }
    )

    # 5b. C++20 template + #ifndef header guard: multi-hunk edit preserving macro line continuations.
    cpp_src = (
        "#ifndef LIB_UTIL_H\n"
        "#define LIB_UTIL_H\n"
        "#define SCALE(x) \\\n"
        "    ((x) * 2)\n"
        "template <typename T>\n"
        "T clamp(const T& v, const T& lo, const T& hi) {\n"
        "    return v < lo ? lo : (v > hi ? hi : v);\n"
        "}\n"
        "#endif  // LIB_UTIL_H\n"
    )
    ok_cpp, out_cpp, _ = apply_atomic_edits(
        cpp_src,
        [
            ("#ifndef LIB_UTIL_H\n#define LIB_UTIL_H\n", "#ifndef LIB_UTIL_H_V2\n#define LIB_UTIL_H_V2\n"),
            ("T clamp(const T& v, const T& lo, const T& hi) {", "T clamp(const T& v, const T& lo, const T& hi) noexcept {"),
        ],
    )
    cpp_ok = (
        ok_cpp
        and "#define SCALE(x) \\\n    ((x) * 2)" in out_cpp
        and "#ifndef LIB_UTIL_H_V2" in out_cpp
        and "noexcept {" in out_cpp
    )
    cases.append({"case": "cpp_template_macro_guard", "passed": cpp_ok})

    # 5c. TypeScript generic async refactor: duplicate `return null;` disambiguated by function context.
    ts_src = (
        "async function findUser(id: string): Promise<User | null> {\n"
        "  return null;\n"
        "}\n"
        "async function findOrder(id: string): Promise<Order | null> {\n"
        "  return null;\n"
        "}\n"
    )
    ok_ts, out_ts, reason_ts = apply_atomic_edits(
        ts_src,
        [("  return null;", "  return Promise.resolve(null);", ts_src.index("async function findUser"))],
    )
    ts_ok = (
        ok_ts
        and "Promise<User | null> {\n  return Promise.resolve(null);" in out_ts
        and out_ts.count("Promise.resolve(null);") == 1
        and "Promise<Order | null> {\n  return null;" in out_ts
    )
    cases.append({"case": "ts_async_generic_refactor", "passed": ts_ok})

    # 5d. Python nested decorator/dataclass edit verified with ast.parse + exact indentation preservation.
    py_nested = (
        "@dataclass\n"
        "class Cache:\n"
        "    @staticmethod\n"
        "    def wrap(fn):\n"
        "        def inner(*args, **kwargs):\n"
        "            return fn(*args, **kwargs)\n"
        "        return inner\n"
        "\n"
        "    @wrap\n"
        "    def get(self, key: str) -> str:\n"
        "        return key.strip()\n"
    )
    ok_pyn, out_pyn, _ = apply_atomic_edits(py_nested, [("        return key.strip()", "        return key.strip().lower()")])
    pyn_ast_ok = False
    if ok_pyn:
        try:
            ast.parse(out_pyn)
            pyn_ast_ok = "        return key.strip().lower()\n" in out_pyn
        except SyntaxError:
            pyn_ast_ok = False
    cases.append({"case": "python_nested_decorator_ast", "passed": ok_pyn and pyn_ast_ok})

    # 5e. Fail-closed partial batch: hunk 1 matches, hunk 2 missing -> zero partial mutation.
    partial_src = "first\nsecond\nthird\n"
    ok_pt, out_pt, reason_pt = apply_atomic_edits(partial_src, [("first", "FIRST"), ("absent_marker", "X")])
    cases.append(
        {
            "case": "fail_closed_partial_missing_second_hunk",
            "passed": (not ok_pt) and out_pt == partial_src and reason_pt == "target_not_found_1",
        }
    )

    # 5f. 3-way merge length change on one side only: ours +2 lines, theirs == base -> merges to ours.
    m_base = "a\nb\nc\n"
    m_ours = "a\na2\nb\nc\nc2\n"
    m_ok2, m_out2 = three_way_line_merge(m_base, m_ours, m_base)
    cases.append({"case": "three_way_merge_length_change_single_side", "passed": m_ok2 and m_out2 == m_ours})

    # 5g. Unicode comments preserved; empty target rejected fail-closed without mutating source.
    uni_src = "# コメント: へんしん\nvalue = 1\n"
    ok_uni, out_uni, _ = apply_atomic_edits(uni_src, [("# コメント: へんしん", "# 注釈: へんしん"), ("value = 1", "value = 2")])
    uni_ok = ok_uni and "# 注釈: へんしん" in out_uni and "value = 2" in out_uni
    ok_empty, out_empty, reason_empty = apply_atomic_edits(uni_src, [("", "x")])
    cases.append(
        {
            "case": "unicode_and_empty_target_rejection",
            "passed": uni_ok and (not ok_empty) and out_empty == uni_src and reason_empty == "empty_target_0",
        }
    )

    # 6. Case 15: three_way_disjoint_variable_length_inserts
    twn_base = (
        "fn compute(x: i32) -> i32 {\n"
        "    let y = x * 2;\n"
        "    y + 1\n"
        "}\n"
    )
    # ours inserts 2 header lines at the top
    twn_ours = (
        "// Header line 1\n"
        "// Header line 2\n"
        "fn compute(x: i32) -> i32 {\n"
        "    let y = x * 2;\n"
        "    y + 1\n"
        "}\n"
    )
    # theirs appends 2 footer lines at the bottom
    twn_theirs = (
        "fn compute(x: i32) -> i32 {\n"
        "    let y = x * 2;\n"
        "    y + 1\n"
        "}\n"
        "// Footer line 1\n"
        "// Footer line 2\n"
    )
    twn_ok, twn_out = three_way_line_merge(twn_base, twn_ours, twn_theirs)
    twn_both = (
        twn_ok
        and "// Header line 1\n" in twn_out
        and "// Header line 2\n" in twn_out
        and "// Footer line 1\n" in twn_out
        and "// Footer line 2\n" in twn_out
    )
    # conflicting variable-length edits on the same hunk must fail closed
    # Use genuinely variable-length edit (replace 1 line with 2) so it hits the diff3 branch, not the zip branch
    twn_conflict_ok, twn_conflict_out = three_way_line_merge(
        twn_base,
        "fn compute(x: i32) -> i32 {\n    let y = x * 3;\n    let z = y + 1;\n    y + 1\n}\n",
        "fn compute(x: i32) -> i32 {\n    let y = x * 4;\n    y + 1\n}\n",
    )
    twn_conflict_fail = (not twn_conflict_ok) and twn_conflict_out == ""

    # identical-hunk + disjoint-hunk merge: both sides insert identical header lines at top (must emit exactly once),
    # while theirs also adds a disjoint footer line -> merged output has single copy of header + footer
    twn_ident_ok, twn_ident_out = three_way_line_merge(
        twn_base,
        "// shared\n" + twn_base,
        "// shared\n" + twn_base + "// footer\n",
    )
    twn_ident_pass = (
        twn_ident_ok
        and twn_ident_out.count("// shared\n") == 1
        and "// footer\n" in twn_ident_out
        and twn_ident_out == "// shared\n" + twn_base + "// footer\n"
    )
    cases.append({"case": "three_way_disjoint_variable_length_inserts", "passed": twn_both and twn_conflict_fail and twn_ident_pass})

    # 7. Case 16: rust_generic_lifetime_multi_hunk_atomic
    rust_generic_src = (
        "fn select_ref<'a, T: Copy>(a: &'a T, b: &'a T) -> &'a T {\n"
        "    if *a > *b {\n"
        "        a\n"
        "    } else {\n"
        "        b\n"
        "    }\n"
        "}\n"
        "\n"
        "fn main() {\n"
        "    let x = select_ref(&5, &10);\n"
        "    println!(\"{}\", x);\n"
        "}\n"
    )
    ok_rg, out_rg, _ = apply_atomic_edits(
        rust_generic_src,
        [
            ("fn select_ref<'a, T: Copy>(a: &'a T, b: &'a T) -> &'a T {",
             "fn select_ref<'a, T: Copy + Ord>(a: &'a T, b: &'a T) -> &'a T {"),
            ("    if *a > *b {", "    if a.cmp(b) == std::cmp::Ordering::Greater {"),
            ("    let x = select_ref(&5, &10);", "    let x = select_ref(&10, &5);"),
        ],
    )
    rg_lifetime_intact = ok_rg and out_rg.count("'a") == rust_generic_src.count("'a")
    rg_paths_intact = ok_rg and out_rg.count("::") >= rust_generic_src.count("::")
    rg_churn = compute_changed_lines(rust_generic_src, out_rg)
    cases.append({
        "case": "rust_generic_lifetime_multi_hunk_atomic",
        "passed": ok_rg and rg_lifetime_intact and rg_paths_intact and rg_churn <= 6,
        "changed_lines": rg_churn,
    })

    # 8. Case 17: typescript_generic_anchored_disambiguation
    ts_generic_src = (
        "function first<T>(input: T): T {\n"
        "  let result = transform(input);\n"
        "  return result;\n"
        "}\n"
        "\n"
        "function second<T>(input: T): T {\n"
        "  let result = transform(input);\n"
        "  return result;\n"
        "}\n"
    )
    # bare edit fails closed (ambiguous)
    ok_tsbare, out_tsbare, reason_tsbare = apply_atomic_edits(
        ts_generic_src,
        [("  return result;", "  return result ?? fallback;")],
        require_unique=True,
    )
    tsbare_rejected = (not ok_tsbare) and out_tsbare == ts_generic_src and "ambiguous_target_0_matches_2" in reason_tsbare
    # anchored edit modifies ONLY the second function
    second_fn_idx = ts_generic_src.index("function second<T>")
    ok_tsanch, out_tsanch, _ = apply_atomic_edits(
        ts_generic_src,
        [("  return result;", "  return result ?? fallback;", second_fn_idx)],
    )
    tsanch_ok = (
        ok_tsanch
        and out_tsanch.count("return result ?? fallback;") == 1
        and "function first<T>(input: T): T {\n  let result = transform(input);\n  return result;" in out_tsanch
        and "function second<T>(input: T): T {\n  let result = transform(input);\n  return result ?? fallback;" in out_tsanch
    )
    cases.append({"case": "typescript_generic_anchored_disambiguation", "passed": tsbare_rejected and tsanch_ok})

    # 9. Case 18: adjacent_zero_gap_edits_succeed_overlap_fails
    adj_src = "AAAABBBB\n"
    # Two directly abutting spans (start2 == end1): succeed
    ok_adj, out_adj, _ = apply_atomic_edits(
        adj_src,
        [("AAAA", "XXXX"), ("BBBB", "YYYY")],
    )
    adj_ok = ok_adj and out_adj == "XXXXYYYY\n"
    # 1-char overlap: fails closed with zero partial mutation
    # "AAAB" at 0..4 and "ABBB" at 2..6 overlap at 2..4
    ovr_src = "AAABBBB\n"
    ok_adjov, out_adjov, reason_adjov = apply_atomic_edits(
        ovr_src,
        [("AAAB", "XAAA"), ("ABBB", "AAAB")],
    )
    adjov_fail = (not ok_adjov) and out_adjov == ovr_src and reason_adjov == "overlapping_edits"
    cases.append({"case": "adjacent_zero_gap_edits_succeed_overlap_fails", "passed": adj_ok and adjov_fail})

    # 10. Case 19: rust_match_arm_multi_hunk_preservation
    rust_match_src = (
        "fn classify(op: MetalOp) -> i64 {\n"
        "    match op {\n"
        "        MetalOp::Add(a, b) => {\n"
        "            a + b\n"
        "        }\n"
        "        MetalOp::Fma(a, b, c) => {\n"
        "            a * b + c\n"
        "        }\n"
        "        MetalOp::SignExtend(x) => {\n"
        "            x as i64\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    # 2-hunk atomic edit: (1) add guard to SignExtend, (2) insert Abs arm after SignExtend body
    e1t = "MetalOp::SignExtend(x) => {"
    e1r = "MetalOp::SignExtend(x) if x != 0 => {"
    e2t = "            x as i64\n        }\n    }\n}"
    e2r = "            x as i64\n        }\n        MetalOp::Abs(x) => {\n            x.abs()\n        }\n    }\n}"
    ok_rs19, out_rs19, _ = apply_atomic_edits(rust_match_src, [(e1t, e1r), (e2t, e2r)])
    rs19_add_intact = ok_rs19 and "MetalOp::Add(a, b) => {\n            a + b\n        }" in out_rs19
    rs19_fma_intact = ok_rs19 and "MetalOp::Fma(a, b, c) => {\n            a * b + c\n        }" in out_rs19
    rs19_se_guarded = ok_rs19 and "MetalOp::SignExtend(x) if x != 0 => {" in out_rs19
    rs19_abs_added = ok_rs19 and "MetalOp::Abs(x) => {\n            x.abs()\n        }" in out_rs19
    rs19_braces = ok_rs19 and out_rs19.count("{") == out_rs19.count("}")
    rs19_churn = compute_changed_lines(rust_match_src, out_rs19) if ok_rs19 else 999
    # Ambiguous duplicate arm edit fails closed with zero partial mutation
    ok_rs19_amb, out_rs19_amb, _ = apply_atomic_edits(
        rust_match_src, [("        MetalOp::", "        MetalOp2::")], require_unique=True
    )
    rs19_amb_fail = (not ok_rs19_amb) and out_rs19_amb == rust_match_src
    cases.append({
        "case": "rust_match_arm_multi_hunk_preservation",
        "passed": rs19_add_intact and rs19_fma_intact and rs19_se_guarded and rs19_abs_added and rs19_braces and rs19_churn <= 6 and rs19_amb_fail,
        "changed_lines": rs19_churn,
    })

    # 11. Case 20: c_macro_guard_three_way_merge_and_conflict
    c_base = (
        "#ifndef KERNEL_HELPERS_H\n"
        "#define KERNEL_HELPERS_H\n"
        "\n"
        "static inline int base_val(void) {\n"
        "    return 42;\n"
        "}\n"
        "\n"
        "static inline int helper_one(int x) {\n"
        "    return x + 1;\n"
        "}\n"
        "\n"
        "static inline int helper_two(int x) {\n"
        "    return x * 2;\n"
        "}\n"
        "\n"
        "#endif\n"
    )
    # Branch A: updates helper_one only
    c_ours = (
        "#ifndef KERNEL_HELPERS_H\n"
        "#define KERNEL_HELPERS_H\n"
        "\n"
        "static inline int base_val(void) {\n"
        "    return 42;\n"
        "}\n"
        "\n"
        "static inline int helper_one(int x) {\n"
        "    return x + 10;\n"
        "}\n"
        "\n"
        "static inline int helper_two(int x) {\n"
        "    return x * 2;\n"
        "}\n"
        "\n"
        "#endif\n"
    )
    # Branch B: updates helper_two only
    c_theirs = (
        "#ifndef KERNEL_HELPERS_H\n"
        "#define KERNEL_HELPERS_H\n"
        "\n"
        "static inline int base_val(void) {\n"
        "    return 42;\n"
        "}\n"
        "\n"
        "static inline int helper_one(int x) {\n"
        "    return x + 1;\n"
        "}\n"
        "\n"
        "static inline int helper_two(int x) {\n"
        "    return x * 20;\n"
        "}\n"
        "\n"
        "#endif\n"
    )
    # Disjoint edits: both updates applied, guard and base_val preserved
    m_ok20, m_out20 = three_way_line_merge(c_base, c_ours, c_theirs)
    c20_guard = "#ifndef KERNEL_HELPERS_H" in m_out20 and "#endif" in m_out20
    c20_h1 = "return x + 10;" in m_out20
    c20_h2 = "return x * 20;" in m_out20
    c20_base_intact = "return 42;" in m_out20
    c20_disjoint = m_ok20 and c20_guard and c20_h1 and c20_h2 and c20_base_intact
    # Conflict: both branches change base_val differently -> fails closed
    c_ours_cf = c_base.replace("return 42;", "return 100;")
    c_theirs_cf = c_base.replace("return 42;", "return 200;")
    c_ok20, c_out20 = three_way_line_merge(c_base, c_ours_cf, c_theirs_cf)
    c20_conflict_fail = (not c_ok20) and c_out20 == ""
    cases.append({"case": "c_macro_guard_three_way_merge_and_conflict", "passed": c20_disjoint and c20_conflict_fail})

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
