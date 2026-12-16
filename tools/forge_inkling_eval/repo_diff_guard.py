#!/usr/bin/env python3
"""Repo-Grounded Unified Diff & Symbol Verifier (`repo_diff_guard.py`).

Prevents hallucinated file paths, line numbers, and function/class symbols in
SWE-bench & MiCode patches by verifying against the actual git repo (`git ls-files`,
Python `ast`, and non-mutating `git apply --check`).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def extract_diff_block(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    blocks = re.findall(r"```(?:diff|patch)?[ \t]*\r?\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        if "@@" in blk and ("---" in blk or "+++" in blk):
            return blk.strip("\n") + "\n"
    if "@@" in cleaned and "--- " in cleaned and "+++ " in cleaned:
        return cleaned.strip("\n") + "\n"
    return ""


def parse_unified_diff(diff_text: str) -> dict[str, Any]:
    """Deterministically parse target files, new files, hunk symbols, and edit counts."""
    files: list[str] = []
    new_files: set[str] = set()
    file_symbols: dict[str, list[str]] = {}
    current_file: str | None = None
    added = 0
    removed = 0
    hunks = 0
    prev_minus = ""

    for ln in (diff_text or "").splitlines():
        m_minus = re.match(r"^---\s+(?:a/)?(\S+)", ln)
        if m_minus:
            prev_minus = m_minus.group(1).strip()
            continue
        m_plus = re.match(r"^\+\+\+\s+(?:b/)?(\S+)", ln)
        if m_plus:
            p = m_plus.group(1).strip()
            if p and p != "/dev/null":
                current_file = p
                if p not in files:
                    files.append(p)
                if prev_minus == "/dev/null":
                    new_files.add(p)
            continue
        m_hunk = re.match(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@\s*(.*)$", ln)
        if m_hunk:
            hunks += 1
            ctx = m_hunk.group(1).strip()
            m_sym = re.search(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ctx)
            if m_sym and current_file:
                file_symbols.setdefault(current_file, [])
                if m_sym.group(1) not in file_symbols[current_file]:
                    file_symbols[current_file].append(m_sym.group(1))
            continue
        if ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            removed += 1

    valid_syntax = bool(files) and hunks > 0 and (added + removed) > 0
    return {
        "valid_syntax": valid_syntax,
        "files": files,
        "new_files": sorted(new_files),
        "file_symbols": file_symbols,
        "hunk_count": hunks,
        "added_lines": added,
        "removed_lines": removed,
    }


def _collect_python_ast_symbols(py_path: Path) -> set[str]:
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
    return syms


def verify_diff_against_repo(diff_text: str, repo_dir: str) -> dict[str, Any]:
    """Verify paths, Python AST hunk symbols, and non-mutating `git apply --check`."""
    parsed = parse_unified_diff(diff_text)
    if not parsed["valid_syntax"]:
        return {
            "ok": False,
            "parsed": parsed,
            "missing_files": [],
            "missing_symbols": [],
            "git_apply_ok": False,
            "error": "invalid unified diff structure",
            "wrong_acc": 0,
        }

    repo = Path(repo_dir)
    if not repo.is_dir():
        return {
            "ok": False,
            "parsed": parsed,
            "missing_files": [],
            "missing_symbols": [],
            "git_apply_ok": False,
            "error": f"repo_dir not found: {repo_dir}",
            "wrong_acc": 0,
        }

    # Check tracked / existing files
    tracked: set[str] = set()
    try:
        ls = subprocess.run(["git", "ls-files"], cwd=str(repo), capture_output=True, text=True, timeout=5.0)
        if ls.returncode == 0:
            tracked = {ln.strip() for ln in ls.stdout.splitlines() if ln.strip()}
    except Exception:
        pass

    new_files = set(parsed["new_files"])
    missing_files: list[str] = []
    missing_symbols: list[dict[str, str]] = []

    for rel in parsed["files"]:
        if rel in new_files:
            continue
        full = repo / rel
        if rel not in tracked and not full.is_file():
            missing_files.append(rel)
            continue
        if rel.endswith(".py") and full.is_file():
            wanted_syms = parsed["file_symbols"].get(rel) or []
            if wanted_syms:
                actual_syms = _collect_python_ast_symbols(full)
                for sym in wanted_syms:
                    if sym not in actual_syms:
                        missing_symbols.append({"file": rel, "symbol": sym})

    # Non-mutating `git apply --check`
    git_apply_ok = False
    apply_err = ""
    if not missing_files:
        try:
            proc = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=diff_text,
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            git_apply_ok = proc.returncode == 0
            apply_err = (proc.stderr or "").strip()[:300]
        except Exception as exc:
            apply_err = str(exc)[:200]

    ok = not missing_files and not missing_symbols and git_apply_ok
    err_parts = []
    if missing_files:
        err_parts.append(f"missing_files={missing_files}")
    if missing_symbols:
        err_parts.append(f"missing_symbols={missing_symbols}")
    if not git_apply_ok and apply_err:
        err_parts.append(f"git_apply:{apply_err}")

    return {
        "ok": ok,
        "parsed": parsed,
        "missing_files": missing_files,
        "missing_symbols": missing_symbols,
        "git_apply_ok": git_apply_ok,
        "error": "; ".join(err_parts),
        "wrong_acc": 0,
    }


def build_diff_repair_prompt(prompt: str, diff_text: str, audit: dict[str, Any]) -> str:
    return (
        "Your previous unified diff FAILED deterministic repository verification.\n"
        f"Audit error: {audit.get('error', '')}\n"
        f"Missing files: {audit.get('missing_files', [])}\n"
        f"Missing symbols: {audit.get('missing_symbols', [])}\n"
        f"git apply --check passed: {audit.get('git_apply_ok', False)}\n\n"
        "Fix the file paths, hunk headers, and context lines so `git apply --check` succeeds cleanly.\n"
        "Return ONLY the corrected unified diff inside a ```diff ... ``` block.\n\n"
        f"Original request:\n{prompt[:2500]}\n\n"
        f"Previous diff:\n```diff\n{diff_text[:2500]}\n```\n"
    )


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="repodiff_guard_") as tmp:
        repo = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
        src = repo / "pkg" / "math_util.py"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

        good_diff = (
            "--- a/pkg/math_util.py\n"
            "+++ b/pkg/math_util.py\n"
            "@@ -1,2 +1,2 @@ def add(a, b):\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
        )
        r_ok = verify_diff_against_repo(good_diff, str(repo))
        assert r_ok["ok"] and r_ok["git_apply_ok"], r_ok

        # Wrong file
        bad_file = good_diff.replace("pkg/math_util.py", "pkg/missing.py")
        r_bf = verify_diff_against_repo(bad_file, str(repo))
        assert not r_bf["ok"] and "pkg/missing.py" in r_bf["missing_files"], r_bf

        # Wrong symbol in hunk header
        bad_sym = good_diff.replace("def add(a, b):", "def hallucinated_fn():", 1)
        r_bs = verify_diff_against_repo(bad_sym, str(repo))
        assert not r_bs["ok"] and any(s["symbol"] == "hallucinated_fn" for s in r_bs["missing_symbols"]), r_bs

        # Bad hunk context -> git apply --check fails
        bad_ctx = good_diff.replace("-    return a - b", "-    return a * b")
        r_bc = verify_diff_against_repo(bad_ctx, str(repo))
        assert not r_bc["ok"] and not r_bc["git_apply_ok"], r_bc

        rp = build_diff_repair_prompt("Fix add", bad_file, r_bf)
        assert "pkg/missing.py" in rp

    return {
        "ok": True,
        "schema": "axon.repo_diff_guard.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "valid_diff_git_apply_and_ast_ok",
            "wrong_file_caught",
            "wrong_ast_symbol_caught",
            "bad_hunk_context_caught",
            "repair_prompt",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Repo-Grounded Diff & Symbol Verifier")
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
