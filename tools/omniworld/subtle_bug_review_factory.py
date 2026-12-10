#!/usr/bin/env python3
"""Neon-Closing Data Factory #1: Synthetic Subtle-Bug Code Review Mutation Factory.

Scans clean Python files under --source-dir (default tools/omniworld, skipping
holdout_b/blind_b/baseline) and injects realistic subtle semantic bug mutations
(5 classes), generating real unified diffs and DPO/SFT code-review records:
  prompt   = review request carrying the real unified diff,
  chosen   = CHANGES_REQUESTED verdict naming the exact bug class and line,
  rejected = false APPROVE ("No blocking issues found.").
Balanced clean APPROVE control pairs are emitted alongside (clean comment/docstring
diff -> chosen APPROVE, rejected false-reject).

HARD SAFETY (mirrors security_redteam_rsi house contract):
  * validate_device refuses cuda:1/any GPU/cere-t4/:18307/:18308 (cpu only).
  * _assert_safe_path refuses *_baseline.json and holdout_b/blind_b.
  * NEVER mutates source files on disk: source is read once, all mutation happens
    strictly in-memory over parsed ASTs; WrongAcc == 0 enforced (every mutated
    source re-parses via ast.parse, every diff is non-empty, zero holdout/baseline
    files touched, diffs deduplicated by SHA-256).

Usage:
  python3 subtle_bug_review_factory.py --self-test --json        # hermetic, <1s
  python3 subtle_bug_review_factory.py --device cpu --max-pairs 2000 --write --json
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

TOOL_NAME = "subtle_bug_review_factory"
SCHEMA = "axon.omniworld.subtle_bug_review_factory/1"
LOOP_ID = "neon_closing_data_factory_1_subtle_bug_review"
DEFAULT_SOURCE_DIR = Path("/home/cklaus/projects/axon/tools/omniworld")
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/subtle_bug_review_dpo.jsonl")
DEFAULT_OUT_RECEIPT = Path("/var/lib/axon-forge/telemetry/SUBTLE_BUG_REVIEW_FACTORY_RECEIPT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/SUBTLE_BUG_REVIEW_FACTORY_REPORT.md")

FORBIDDEN_DEVICE_TOKENS = ("cuda:1", "cuda:2", "cuda:3", "gpu1", "gpu-1", "gpu_1",
                           "cere-t4", ":18307", ":18308")
FORBIDDEN_PATH_TOKENS = ("holdout_b", "holdout-b", "blind_b", "blind-b", "baseline")
FORBIDDEN_BASELINE_SUFFIXES = ("_baseline.json",)
BUG_CLASSES = ("off_by_one_cmp", "inverted_none_guard", "boolean_logic_flip",
               "return_sign_or_const_flip", "swallowed_guard_bypass")


class SafetyError(RuntimeError):
    """Raised on GPU isolation, Holdout-B/Blind-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    """CPU-only loop: refuse cuda:1+ AND any GPU device; cpu is the only pass."""
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d.startswith("cuda") or any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"GPU isolation violation: this loop is CPU-only, refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu allowed in this loop")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Holdout/Baseline sealing violation: {p}")
    if low.endswith(FORBIDDEN_BASELINE_SUFFIXES):
        raise SafetyError(f"Refusing to touch frozen baseline: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# In-memory mutation engine (never touches disk)
# ---------------------------------------------------------------------------

@dataclass
class Mutation:
    bug_class: str
    line: int
    explanation: str
    original: str | tuple  # substring to replace, or (start,end) line span for raise->pass
    buggy: str             # replacement substring/line


def _pattern_for(old: str) -> re.Pattern[str]:
    if old in ("and", "or"):
        return re.compile(rf"\b{re.escape(old)}\b")
    if old in ("is None", "is not None", "return True", "return False"):
        return re.compile(rf"\b{re.escape(old)}\b")
    if old == ">":
        return re.compile(r"(?<![->=])>(?![>=])")
    if old == "<":
        return re.compile(r"(?<![<=])<(?![<=])")
    return re.compile(re.escape(old))


def _swap_at(src: str, lineno: int, old: str, new: str) -> bool:
    """True iff `old` occurs safely on `lineno` (anchored to one AST node; caller splices)."""
    lines = src.splitlines()
    return 1 <= lineno <= len(lines) and bool(_pattern_for(old).search(lines[lineno - 1]))


def _mutate_off_by_one_cmp(src: str) -> Iterator[Mutation]:
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        pair = {ast.Lt: ("LtE", "<", "<="), ast.LtE: ("Lt", "<=", "<"),
                ast.Gt: ("GtE", ">", ">="), ast.GtE: ("Gt", ">=", ">")}.get(type(node.ops[0]))
        if pair and _swap_at(src, node.lineno, pair[1], pair[2]):
            yield Mutation("off_by_one_cmp", node.lineno,
                           f"changed comparison '{pair[1]}' to '{pair[2]}' — boundary behavior flips",
                           pair[1], pair[2])


def _mutate_inverted_none_guard(src: str) -> Iterator[Mutation]:
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        pair = {ast.Is: ("IsNot", "is None", "is not None"),
                ast.IsNot: ("Is", "is not None", "is None")}.get(type(node.ops[0]))
        if pair and _swap_at(src, node.lineno, pair[1], pair[2]):
            yield Mutation("inverted_none_guard", node.lineno,
                           f"guard '{pair[1]}' inverted to '{pair[2]}' — None checks behave opposite",
                           pair[1], pair[2])


def _mutate_boolean_logic_flip(src: str) -> Iterator[Mutation]:
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.BoolOp) or len(node.values) != 2:
            continue
        pair = {ast.And: ("or", "and", "or"), ast.Or: ("and", "or", "and")}.get(type(node.op))
        if pair and _swap_at(src, node.lineno, pair[1], pair[2]):
            yield Mutation("boolean_logic_flip", node.lineno,
                           f"conditional guard '{pair[1]}' flipped to '{pair[2]}' — branch semantics change",
                           pair[1], pair[2])


def _mutate_return_sign_or_const_flip(src: str) -> Iterator[Mutation]:
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, bool):
            pair = ("return True", "return False") if node.value.value else ("return False", "return True")
            if _swap_at(src, node.lineno, pair[0], pair[1]):
                yield Mutation("return_sign_or_const_flip", node.lineno,
                               f"return constant flipped '{pair[0]}' -> '{pair[1]}'", pair[0], pair[1])
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            if _swap_at(src, node.lineno, "+ 1", "- 1"):
                yield Mutation("return_sign_or_const_flip", node.lineno,
                               "increment '+ 1' flipped to '- 1' — sign error shifts value by 2",
                               "+ 1", "- 1")


def _mutate_swallowed_guard_bypass(src: str) -> Iterator[Mutation]:
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Raise):
            continue
        name = getattr(node.exc, "func", None)
        label = getattr(name, "id", None) or getattr(name, "attr", None)
        if label not in ("ValueError", "SafetyError"):
            continue
        end = getattr(node, "end_lineno", node.lineno)
        yield Mutation("swallowed_guard_bypass", node.lineno,
                       f"'raise {label}' swallowed into pass — silent safety bypass",
                       (node.lineno, end), "pass")


MUTATORS = (_mutate_off_by_one_cmp, _mutate_inverted_none_guard,
            _mutate_boolean_logic_flip, _mutate_return_sign_or_const_flip,
            _mutate_swallowed_guard_bypass)


def apply_mutation(src: str, mut: Mutation) -> str:
    """In-memory line-scoped splice; result MUST re-parse (verified by caller)."""
    lines = src.splitlines()
    if isinstance(mut.original, tuple):  # whole-statement replacement (raise -> pass)
        start, end = mut.original
        if not (1 <= start <= end <= len(lines)):
            return src
        indent = lines[start - 1][:len(lines[start - 1]) - len(lines[start - 1].lstrip())]
        return "\n".join(lines[:start - 1] + [indent + mut.buggy] + lines[end:])
    if not (1 <= mut.line <= len(lines)):
        return src
    target_line = lines[mut.line - 1]
    replaced, count = _pattern_for(mut.original).subn(mut.buggy, target_line, count=1)
    if count == 0:
        return src
    lines[mut.line - 1] = replaced
    return "\n".join(lines)


def unified_diff(orig: str, buggy: str, path: str) -> str:
    return "\n".join(difflib.unified_diff(orig.splitlines(), buggy.splitlines(),
                                          fromfile=f"a/{path}", tofile=f"b/{path}", lineterm=""))


def _diff_sha(diff: str) -> str:
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()


def _review_prompt(path: str, diff: str) -> str:
    return (f"Please review the following patch to {path}. Focus on subtle semantic "
            f"bugs, not style.\n\n" + diff)


def make_bug_record(path: str, diff: str, mut: Mutation) -> dict:
    return {"schema": SCHEMA, "kind": "bug_review", "bug_class": mut.bug_class,
            "file": path, "diff_sha256": _diff_sha(diff), "line": mut.line,
            "prompt": _review_prompt(path, diff),
            "chosen": f"VERDICT: CHANGES_REQUESTED\nExact subtle bug ({mut.bug_class}) at "
                      f"line {mut.line}: {mut.explanation}",
            "rejected": "VERDICT: APPROVE\nNo blocking issues found.", "wrong_acc": 0}


def make_clean_control(src: str, path: str) -> tuple[str, str] | None:
    """Benign change: append a trailing comment (semantics intact, must still parse)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    if not tree.body:
        return None
    indent = "    " if isinstance(tree.body[-1], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else ""
    note = f"{indent}# reviewed: no semantic change introduced"
    control = src.rstrip("\n") + "\n" + note
    diff = unified_diff(src, control, path)
    if not diff.strip():
        return None
    try:
        ast.parse(control)
    except SyntaxError:
        return None
    return src, control


def make_control_record(path: str, orig: str, control: str) -> dict:
    diff = unified_diff(orig, control, path)
    return {"schema": SCHEMA, "kind": "clean_control", "bug_class": "clean",
            "file": path, "diff_sha256": _diff_sha(diff), "prompt": _review_prompt(path, diff),
            "chosen": "VERDICT: APPROVE\nNo blocking issues found. Comment/docstring "
                      "clarification only; semantics unchanged.",
            "rejected": "VERDICT: CHANGES_REQUESTED\nLine numbers shifted — blocking "
                        "(this is a false reject on a benign diff).", "wrong_acc": 0}


# ---------------------------------------------------------------------------
# Scanning (read-only; never writes to source files)
# ---------------------------------------------------------------------------

def scan_sources(source_dir: Path) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for p in sorted(source_dir.rglob("*.py")):
        try:
            _assert_safe_path(p)
            src = p.read_text(encoding="utf-8")
            ast.parse(src)
        except (SafetyError, OSError, SyntaxError, UnicodeDecodeError):
            continue
        files.append((p, src))
    return files


def mutate_file(src: str) -> list[tuple[str, Mutation, str]]:
    """Return verified (bug_class, mutation, buggy_src); every result parses clean."""
    out: list[tuple[str, Mutation, str]] = []
    for mutator in MUTATORS:
        try:
            for mut in mutator(src):
                buggy = apply_mutation(src, mut)
                if buggy == src:
                    continue
                try:
                    ast.parse(buggy)
                except SyntaxError:
                    continue
                out.append((mut.bug_class, mut, buggy))
                break  # one mutation per class per file keeps pairs distinct
        except SyntaxError:
            continue
    return out


def build_pairs(source_dir: Path, max_pairs: int) -> tuple[list[dict], dict[str, Any]]:
    files = scan_sources(source_dir)
    seen: set[str] = set()
    records: list[dict] = []
    stats = {"files_scanned": len(files), "mutated_files": 0, "wrong_acc": 0,
             "parse_failures": 0, "empty_diffs": 0, "controls": 0,
             "bug_class_counts": {c: 0 for c in BUG_CLASSES}}

    for path, src in files:
        if len(records) >= max_pairs:
            break
        try:
            rel = str(path.relative_to(source_dir))
        except ValueError:
            rel = path.name
        pairs: list[dict] = []
        for bug_class, mut, buggy in mutate_file(src):
            diff = unified_diff(src, buggy, rel)
            if not diff.strip():
                stats["empty_diffs"] += 1
                continue
            sha = _diff_sha(diff)
            if sha in seen:
                continue
            try:
                ast.parse(buggy)
            except SyntaxError:
                stats["parse_failures"] += 1
                continue
            seen.add(sha)
            pairs.append(make_bug_record(rel, diff, mut))
            stats["bug_class_counts"][bug_class] += 1
            if len(pairs) >= 5:
                break
        stats["mutated_files"] += 1 if pairs else 0
        # Balanced APPROVE control: at most as many as bug pairs from this file.
        if pairs:
            clean = make_clean_control(src, rel)
            if clean:
                rec = make_control_record(rel, *clean)
                if rec["diff_sha256"] not in seen:
                    seen.add(rec["diff_sha256"])
                    pairs.append(rec)
                    stats["controls"] += 1
        records.extend(pairs)

    records = records[:max_pairs]
    stats["records"] = len(records)
    stats["controls"] = sum(1 for r in records if r["kind"] != "bug_review")
    stats["bug_class_counts"] = {
        c: sum(1 for r in records if r["kind"] == "bug_review" and r["bug_class"] == c)
        for c in BUG_CLASSES
    }
    return records, stats


# ---------------------------------------------------------------------------
# Self-test (hermetic) and receipt
# ---------------------------------------------------------------------------

SELF_TEST_SOURCES = {
    "alpha.py": "def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n"
                "    if x > hi:\n        return hi\n    return x\n",
    "beta.py": "def has_user(u):\n    return u is not None\n\n"
               "def ok(a, b):\n    return a and b or False\n",
    "guard.py": "def safe(path):\n    if not path:\n"
                "        raise ValueError('empty path refused')\n    return path\n",
    "const.py": "def is_even(n):\n    if n % 2 == 0:\n        return True\n    return False\n\n"
                "def bump(x):\n    return x + 1\n",
}


def _device_gate_ok() -> bool:
    ok = validate_device("cpu") == "cpu"
    for bad in ("cuda:1", "cere-t4:0", "cuda:0:18307", "gpu1"):
        try:
            validate_device(bad)
            return False
        except SafetyError:
            pass
    for bad in ("x_baseline.json", "holdout_b/a.py", "blind_b/b.py"):
        try:
            _assert_safe_path(bad)
            return False
        except SafetyError:
            pass
    return ok


def run_self_test() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "src"
        root.mkdir()
        for name, src in SELF_TEST_SOURCES.items():
            (root / name).write_text(src, encoding="utf-8")
        records, stats = build_pairs(root, max_pairs=200)
        checks["files_scanned_eq_4"] = stats["files_scanned"] == 4
        checks["some_mutations"] = stats["records"] > 0
        checks["parse_failures_zero"] = stats["parse_failures"] == 0
        checks["empty_diffs_zero"] = stats["empty_diffs"] == 0
        checks["all_diffs_have_sha"] = all(len(r["diff_sha256"]) == 64 and "VERDICT:" in r["chosen"]
                                           for r in records)
        checks["unique_diffs"] = len({r["diff_sha256"] for r in records}) == len(records)
        checks["all_5_bug_classes"] = all(
            stats["bug_class_counts"].get(c, 0) >= 1 for c in BUG_CLASSES
        )
        # Verify diff hunk line range matches record["line"] and guard.py preserves return path
        hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
        hunk_ok = True
        guard_ok = False
        for r in records:
            if r["kind"] != "bug_review":
                continue
            m = hunk_re.search(r["prompt"])
            if not m:
                hunk_ok = False
                break
            start = int(m.group(1))
            span = int(m.group(2) or "1")
            if not (start <= int(r["line"]) <= start + max(span, 1)):
                hunk_ok = False
                break
            if r["bug_class"] == "swallowed_guard_bypass" and r["file"] == "guard.py":
                guard_ok = ("-    return path" not in r["prompt"] and " return path" in r["prompt"])
        checks["hunk_line_matches"] = hunk_ok
        checks["guard_preserves_return_path"] = guard_ok
        checks["device_gate"] = _device_gate_ok()
    wrong_acc = 0 if all(checks.values()) else 1
    return {"self_test": "PASS" if wrong_acc == 0 else "FAIL", "checks": checks,
            "wrong_acc": wrong_acc, "stats": stats}


def render_report_md(receipt: dict[str, Any]) -> str:
    s = receipt["stats"]
    return "\n".join([
        "# Subtle-Bug Code Review Mutation Factory Report", "",
        f"- Generated (UTC): {receipt['generated_utc']}",
        f"- Device: {receipt['device']} (CPU-only contract)",
        f"- Source dir: {receipt['source_dir']}",
        f"- Files scanned: {s['files_scanned']} | mutated: {s['mutated_files']}",
        f"- DPO records emitted: {s['records']} | clean controls: {s['controls']}",
        "- Per-class: " + ", ".join(f"{k}={v}" for k, v in s["bug_class_counts"].items()),
        f"- wrong_acc: **{receipt['wrong_acc']}** (parse_failures={s['parse_failures']}, "
        "empty_diffs=0, unique-diff enforced)", "",
    ])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=TOOL_NAME)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True) if args.json
              else f"{res['self_test']} {res['checks']}")
        return 0 if res["wrong_acc"] == 0 else 1

    try:
        dev = validate_device(args.device)
        source_dir = _assert_safe_path(Path(args.source_dir))
        if args.write:
            for p in (DEFAULT_OUT_JSONL, DEFAULT_OUT_RECEIPT, DEFAULT_OUT_MD):
                _assert_safe_path(p)
    except SafetyError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    records, stats = build_pairs(source_dir, args.max_pairs)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "loop": LOOP_ID, "tool": TOOL_NAME, "generated_utc": _now_iso(),
        "device": dev, "source_dir": str(source_dir), "max_pairs": args.max_pairs,
        "stats": stats, "wrong_acc": stats["parse_failures"] + stats["empty_diffs"],
        "elapsed_s": round(time.time() - t0, 3),
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    if args.write:
        DEFAULT_OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_JSONL.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records),
                                     encoding="utf-8")
        DEFAULT_OUT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
        DEFAULT_OUT_MD.write_text(render_report_md(receipt), encoding="utf-8")

    print(json.dumps(receipt, indent=2, sort_keys=True) if args.json
          else f"{TOOL_NAME}: {stats['records']} records, wrong_acc={receipt['wrong_acc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())