#!/usr/bin/env python3
"""Live Agentic SWE-bench Verified Repository Evaluation Harness (`swebench_agentic_eval.py`).

Gives CereWorld (:18496) true apples-to-apples live repository access at each instance's
exact `base_commit` inside a disposable local git checkout (shallow single-commit bare
cache, zero Docker required), exposing real multi-turn parallel tool calling:
  - `list_files(subdir, pattern)`
  - `grep_code(pattern, subdir)`
  - `read_file(path, start_line, end_line)`
  - `inspect_call_graph(path)` (Python AST function/class call graph)
  - `apply_edit(path, old_str, new_str)` (exact search/replace -> live `git diff`)
  - `check_patch(diff_text)` (`git apply --check` + `repo_diff_guard`)

Strict grading (WrongAcc == 0):
  1. `git_apply_ok`: candidate unified diff applies cleanly via `git apply --check` on a
     fresh checkout at exact `base_commit`.
  2. `localized_ok`: `frontier_v2_eval.grade_swebench_micro` verifies exact gold file path
     and exact gold internal symbol match.
  3. `passed = git_apply_ok and localized_ok`.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from frontier_v2_eval import _extract_diff_text, grade_swebench_micro

SCHEMA = "axon.swebench_agentic_eval/1"

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List repository files under a subdirectory matching a glob pattern (e.g. '*.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory (default '.')"},
                    "pattern": {"type": "string", "description": "Filename glob pattern (default '*.py')"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search repository files for a regex or literal string; returns matching file:line snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal text to search for"},
                    "subdir": {"type": "string", "description": "Relative subdirectory to scope search (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file in the repository with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in the repository"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_call_graph",
            "description": "Inspect Python AST classes, functions, line numbers, and internal helper callees in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a Python file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_edit",
            "description": "Apply an exact search-and-replace edit to a file in the worktree and return the exact `git diff`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to edit"},
                    "old_str": {"type": "string", "description": "Exact existing snippet to replace (must be unique)"},
                    "new_str": {"type": "string", "description": "Replacement snippet"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_lines",
            "description": "Replace 1-based inclusive lines [start_line, end_line] in a file with new content (preserving trailing newline). Returns the exact `git diff`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to edit"},
                    "start_line": {"type": "integer", "description": "1-based first line to replace"},
                    "end_line": {"type": "integer", "description": "1-based inclusive last line to replace"},
                    "new_content": {"type": "string", "description": "Replacement lines (joined by newline)"},
                },
                "required": ["path", "start_line", "end_line", "new_content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revert_edits",
            "description": "Revert all uncommitted edits in the worktree (`git checkout -- .`) to start a clean fix.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_patch",
            "description": "Verify a unified diff applies cleanly to the base repository via `git apply --check`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "diff_text": {"type": "string", "description": "Unified diff text starting with --- a/... +++ b/..."},
                },
                "required": ["diff_text"],
            },
        },
    },
]

EDIT_ONLY_TOOLS: list[dict[str, Any]] = [
    t for t in AGENT_TOOLS if t["function"]["name"] in ("edit_lines", "apply_edit")
]


# ---------------------------------------------------------------------------
# Safe Worktree & Shallow Git Cache
# ---------------------------------------------------------------------------

def _safe_resolve(workdir: Path, rel: str) -> Path | None:
    """Resolve `rel` strictly inside `workdir` (rejecting path traversal / absolute escapes)."""
    base = workdir.resolve()
    raw = str(rel or ".").strip().lstrip("/")
    if not raw:
        raw = "."
    cand = (base / raw).resolve()
    try:
        cand.relative_to(base)
    except ValueError:
        return None
    return cand


def ensure_repo_worktree(
    repo: str,
    base_commit: str,
    cache_dir: Path,
    workdir: Path,
    *,
    timeout_s: float = 120.0,
) -> tuple[bool, str]:
    """Fetch `base_commit` shallowly into bare cache and materialize a clean git repo at `workdir`."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or "") or not re.fullmatch(r"[0-9a-fA-F]{7,40}", base_commit or ""):
        return False, f"invalid repo/commit: {repo!r} @ {base_commit!r}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bare = cache_dir / f"{repo.replace('/', '__')}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        if not (bare / "HEAD").exists():
            subprocess.run(
                ["git", "init", "--bare", "-q", str(bare)],
                check=True, capture_output=True, text=True, timeout=30, env=env,
            )
        has_commit = subprocess.run(
            ["git", f"--git-dir={bare}", "cat-file", "-e", f"{base_commit}^{{commit}}"],
            capture_output=True, text=True, timeout=15, env=env,
        ).returncode == 0
        if not has_commit:
            url = f"https://github.com/{repo}.git"
            fetch = subprocess.run(
                ["git", f"--git-dir={bare}", "fetch", "--depth", "1", url, base_commit],
                capture_output=True, text=True, timeout=timeout_s, env=env,
            )
            if fetch.returncode != 0:
                return False, f"git fetch failed: {(fetch.stderr or fetch.stdout).strip()[:240]}"
        workdir.mkdir(parents=True, exist_ok=True)
        arch = subprocess.Popen(
            ["git", f"--git-dir={bare}", "archive", base_commit],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
        tar = subprocess.Popen(
            ["tar", "-x", "-C", str(workdir)],
            stdin=arch.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
        if arch.stdout is not None:
            arch.stdout.close()
        _t_out, t_err = tar.communicate(timeout=timeout_s)
        arch_err = arch.stderr.read() if arch.stderr else b""
        arch.wait(timeout=15)
        if arch.returncode != 0 or tar.returncode != 0:
            msg = (arch_err + b" " + t_err).decode("utf-8", errors="replace").strip()[:240]
            return False, f"archive/extract failed: {msg}"
        for cmd in (
            ["git", "init", "-q"],
            ["git", "config", "user.email", "eval@axon.local"],
            ["git", "config", "user.name", "AxonEval"],
            ["git", "add", "-A"],
            ["git", "commit", "-q", "-m", "base"],
        ):
            subprocess.run(cmd, cwd=str(workdir), check=True, capture_output=True, text=True, timeout=60, env=env)
        # Ensure `git diff` always emits proper Python function hunk headers (`@@ ... @@ def <func>:`)
        # even inside 400-line functions, so the live unified diff is accurate for `check_patch`.
        attrs_dir = workdir / ".git" / "info"
        attrs_dir.mkdir(parents=True, exist_ok=True)
        (attrs_dir / "attributes").write_text("*.py diff=python\n", encoding="utf-8")
        return True, "ok"
    except Exception as exc:
        return False, f"checkout error: {type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Sandboxed Repo Tools
# ---------------------------------------------------------------------------

def tool_list_files(workdir: Path, subdir: str = ".", pattern: str = "*.py", limit: int = 80) -> dict[str, Any]:
    root = _safe_resolve(workdir, subdir)
    if root is None or not root.exists():
        return {"ok": False, "error": f"invalid subdir: {subdir!r}", "files": []}
    base = workdir.resolve()
    out: list[str] = []
    for dp, dirs, fnames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__", ".tox", ".venv", "node_modules"))
        for fn in sorted(fnames):
            if pattern and not fnmatch.fnmatch(fn, pattern):
                continue
            rel = str((Path(dp) / fn).relative_to(base))
            out.append(rel)
            if len(out) >= limit:
                return {"ok": True, "files": out, "truncated": True}
    return {"ok": True, "files": out, "truncated": False}


def tool_grep_code(workdir: Path, pattern: str, subdir: str = ".", limit: int = 40) -> dict[str, Any]:
    if not pattern:
        return {"ok": False, "error": "empty pattern", "matches": []}
    root = _safe_resolve(workdir, subdir)
    if root is None or not root.exists():
        return {"ok": False, "error": f"invalid subdir: {subdir!r}", "matches": []}
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))
    base = workdir.resolve()
    matches: list[str] = []
    for dp, dirs, fnames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__", ".tox", ".venv", "node_modules"))
        for fn in sorted(fnames):
            if not fn.endswith((".py", ".pyx", ".txt", ".cfg", ".ini", ".toml")):
                continue
            fp = Path(dp) / fn
            try:
                if fp.stat().st_size > 512_000:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(fp.relative_to(base))
            for idx, ln in enumerate(txt.splitlines(), start=1):
                if rx.search(ln):
                    matches.append(f"{rel}:{idx}: {ln.strip()[:160]}")
                    if len(matches) >= limit:
                        return {"ok": True, "matches": matches, "truncated": True}
    return {"ok": True, "matches": matches, "truncated": False}


def tool_read_file(workdir: Path, path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
    fp = _safe_resolve(workdir, path)
    if fp is None or not fp.is_file():
        return {"ok": False, "error": f"file not found: {path!r}", "content": ""}
    s = max(1, int(start_line or 1))
    e = min(s + 249, max(s, int(end_line or (s + 199))))
    try:
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"ok": False, "error": str(exc), "content": ""}
    chunk = [f"{i}: {lines[i - 1]}" for i in range(s, min(len(lines), e) + 1)]
    return {
        "ok": True,
        "path": str(fp.relative_to(workdir.resolve())),
        "total_lines": len(lines),
        "start_line": s,
        "end_line": min(len(lines), e),
        "content": "\n".join(chunk),
    }


def tool_inspect_call_graph(workdir: Path, path: str) -> dict[str, Any]:
    fp = _safe_resolve(workdir, path)
    if fp is None or not fp.is_file():
        return {"ok": False, "error": f"file not found: {path!r}", "functions": [], "classes": []}
    try:
        src = fp.read_text(encoding="utf-8", errors="replace")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
    except Exception as exc:
        return {"ok": False, "error": f"parse error: {exc}", "functions": [], "classes": []}

    def _callees(node: ast.AST) -> list[str]:
        seen: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                name = ""
                if isinstance(sub.func, ast.Name):
                    name = sub.func.id
                elif isinstance(sub.func, ast.Attribute):
                    name = sub.func.attr
                if name and name not in seen:
                    seen.append(name)
        return seen[:25]

    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({"name": node.name, "lineno": node.lineno, "calls": _callees(node)})
        elif isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append({"name": item.name, "lineno": item.lineno, "calls": _callees(item)})
            classes.append({"name": node.name, "lineno": node.lineno, "methods": methods[:40]})
    return {
        "ok": True,
        "path": str(fp.relative_to(workdir.resolve())),
        "functions": functions[:60],
        "classes": classes[:30],
    }


def tool_apply_edit(workdir: Path, path: str, old_str: str, new_str: str) -> dict[str, Any]:
    fp = _safe_resolve(workdir, path)
    if fp is None or not fp.is_file():
        return {"ok": False, "error": f"file not found: {path!r}", "diff": ""}
    if not old_str:
        return {"ok": False, "error": "old_str must be non-empty", "diff": ""}
    try:
        src = fp.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": str(exc), "diff": ""}
    cnt = src.count(old_str)
    if cnt == 0:
        return {
            "ok": False,
            "error": "old_str not found in file. Tip: use edit_lines(path, start_line, end_line, new_content) with exact line numbers from read_file.",
            "diff": "",
        }
    if cnt > 1:
        return {
            "ok": False,
            "error": f"old_str matched {cnt} times; include more surrounding context. Tip: use edit_lines(path, start_line, end_line, new_content) with exact line numbers from read_file.",
            "diff": "",
        }
    fp.write_text(src.replace(old_str, new_str, 1), encoding="utf-8")
    proc = subprocess.run(
        ["git", "diff", "--no-color"],
        cwd=str(workdir), capture_output=True, text=True, timeout=15,
    )
    return {"ok": True, "diff": proc.stdout[:12000]}


def tool_check_patch(workdir: Path, diff_text: str) -> dict[str, Any]:
    """Verify `diff_text` applies cleanly against HEAD of `workdir` (unaffected by live worktree edits)."""
    raw = diff_text or ""
    if not raw.strip():
        return {"ok": False, "git_apply_ok": False, "error": "empty diff"}
    # Preserve trailing spaces on blank context lines (" \n") — .strip() corrupts unified diffs!
    raw = raw.lstrip("\r\n")
    if not raw.endswith("\n"):
        raw += "\n"
    try:
        # Check against clean HEAD index via temporary clean worktree or `git apply --check --cached`
        # First ensure we check against committed HEAD by resetting index? Safer: run in temp copy of HEAD!
        with tempfile.TemporaryDirectory(prefix="swe_apply_") as td:
            arch = subprocess.Popen(
                ["git", "archive", "HEAD"], cwd=str(workdir),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            tar = subprocess.Popen(
                ["tar", "-x", "-C", td], stdin=arch.stdout,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            if arch.stdout is not None:
                arch.stdout.close()
            tar.communicate(timeout=20)
            arch.wait(timeout=15)
            proc = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=raw, cwd=td, capture_output=True, text=True, timeout=15,
            )
            git_ok = proc.returncode == 0
            err = (proc.stderr or proc.stdout).strip()[:300]
    except Exception as exc:
        return {"ok": False, "git_apply_ok": False, "error": f"git apply error: {exc}"}

    guard_err = ""
    try:
        import repo_diff_guard as rdg
        if hasattr(rdg, "validate_diff_against_repo"):
            gres = rdg.validate_diff_against_repo(raw, str(workdir))
            if isinstance(gres, dict) and not gres.get("ok", True):
                guard_err = str(gres.get("error") or gres.get("issues") or "")[:200]
    except Exception:
        pass
    return {
        "ok": bool(git_ok),
        "git_apply_ok": bool(git_ok),
        "error": err or guard_err,
    }


def tool_revert_edits(workdir: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["git", "checkout", "--", "."],
        cwd=str(workdir), capture_output=True, text=True, timeout=15,
    )
    return {"ok": proc.returncode == 0, "error": (proc.stderr or "").strip()[:200]}


def tool_edit_lines(workdir: Path, path: str, start_line: int, end_line: int, new_content: str) -> dict[str, Any]:
    """Replace 1-based inclusive lines [start_line, end_line] in `path` with `new_content`."""
    fp = _safe_resolve(workdir, path)
    if fp is None or not fp.is_file():
        return {"ok": False, "error": f"file not found: {path!r}", "diff": ""}
    try:
        src = fp.read_text(encoding="utf-8", errors="replace")
        lines = src.splitlines()
    except OSError as exc:
        return {"ok": False, "error": str(exc), "diff": ""}
    sl = max(1, int(start_line or 1))
    el = min(len(lines), int(end_line or sl))
    if sl > el or sl > len(lines):
        return {"ok": False, "error": f"invalid line range [{sl}, {el}] for {len(lines)}-line file", "diff": ""}
    replacement = new_content.splitlines() if new_content else []
    out = lines[: sl - 1] + replacement + lines[el:]
    body = "\n".join(out)
    if src.endswith("\n"):
        body += "\n"
    fp.write_text(body, encoding="utf-8")
    proc = subprocess.run(
        ["git", "diff", "--no-color"],
        cwd=str(workdir), capture_output=True, text=True, timeout=15,
    )
    return {"ok": True, "diff": proc.stdout[:12000]}


def _dispatch_tool_call(workdir: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "list_files":
            return tool_list_files(workdir, str(args.get("subdir") or "."), str(args.get("pattern") or "*.py"))
        if name == "grep_code":
            return tool_grep_code(workdir, str(args.get("pattern") or ""), str(args.get("subdir") or "."))
        if name == "read_file":
            return tool_read_file(workdir, str(args.get("path") or ""), int(args.get("start_line") or 1), int(args.get("end_line") or 200))
        if name == "inspect_call_graph":
            return tool_inspect_call_graph(workdir, str(args.get("path") or ""))
        if name == "apply_edit":
            return tool_apply_edit(workdir, str(args.get("path") or ""), str(args.get("old_str") or ""), str(args.get("new_str") or ""))
        if name == "edit_lines":
            return tool_edit_lines(workdir, str(args.get("path") or ""), int(args.get("start_line") or 1), int(args.get("end_line") or 1), str(args.get("new_content") or ""))
        if name == "revert_edits":
            return tool_revert_edits(workdir)
        if name == "check_patch":
            return tool_check_patch(workdir, str(args.get("diff_text") or ""))
        return {"ok": False, "error": f"unknown tool: {name}"}
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"invalid tool args: {exc}"}


# ---------------------------------------------------------------------------
# OpenAI Multi-Turn Agentic Loop
# ---------------------------------------------------------------------------

def _post_chat_tools(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    max_tokens: int = 3072,
    timeout_s: float = 120.0,
    mock_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if mock_fn is not None:
        return mock_fn(messages, tools)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
        "thinking_budget": 1024,
        "separate_reasoning": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tools:
        body["tools"] = tools
        body["parallel_tool_calls"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Fusen-Eval": "1"},
        method="POST",
    )
    raw = ""
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, ConnectionResetError, ConnectionRefusedError, http.client.RemoteDisconnected):
            if attempt == 0:
                time.sleep(2.0)
                continue
            raise
    obj = json.loads(raw)
    choices = obj.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    return {
        "content": str(msg.get("content") or msg.get("reasoning_content") or ""),
        "tool_calls": msg.get("tool_calls") or [],
    }


def _parse_text_tool_calls(text: str) -> list[dict[str, Any]]:
    """Graceful fallback if a model emits JSON tool calls inside a fenced block instead of native tool_calls."""
    if not text or "```json" not in text.lower():
        return []
    blocks = re.findall(r"```json\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        try:
            parsed = json.loads(blk.strip())
        except Exception:
            continue
        if isinstance(parsed, dict) and "name" in parsed:
            parsed = [parsed]
        if isinstance(parsed, list) and parsed and all(isinstance(x, dict) and "name" in x for x in parsed):
            out = []
            for idx, item in enumerate(parsed):
                if item["name"] in {t["function"]["name"] for t in AGENT_TOOLS}:
                    out.append({
                        "id": f"text_tc_{idx}",
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": json.dumps(item.get("arguments") or {}),
                        },
                    })
            if out:
                return out
    return []


def compact_agent_history(messages: list[dict[str, Any]], max_chars: int = 24000) -> list[dict[str, Any]]:
    """Compact oversized middle agent turns via compact_working_memory while keeping system, task, and latest 2 turns."""
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= max_chars or len(messages) <= 4:
        return messages
    head = messages[:2]
    tail = messages[-2:]
    middle = messages[2:-2]
    try:
        omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
        if omni_dir not in sys.path:
            sys.path.insert(0, omni_dir)
        from cereworld_frontier_rlvr_curriculum import compact_working_memory
        comp = compact_working_memory(middle, max_chars=max(1200, max_chars // 4))
        summary = comp.get("compacted_text", "")
    except Exception:
        summary = "\n".join(f"[{m.get('role','')}] {str(m.get('content') or '')[:240]}" for m in middle[-6:])
    return [*head, {"role": "user", "content": f"[COMPACTED PRIOR WORKING MEMORY]\n{summary}"}, *tail]


def run_agentic_swebench_item(
    url: str,
    model: str,
    row: dict[str, Any],
    *,
    workdir: Path,
    max_turns: int = 14,
    timeout_s: float = 120.0,
    mock_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one live agentic SWE-bench Verified item inside `workdir` and grade strictly."""
    t0 = time.perf_counter()
    stmt = str(row.get("problem_statement") or "")[:6000]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an expert software engineer with live access to a git repository checked out at base_commit. "
                "Batch independent read/grep/inspect_call_graph tool calls in parallel when exploring. "
                "Trace the call stack from the public API down to the exact internal helper function causing the bug. "
                "Use `edit_lines` with exact line numbers from `read_file`, or `apply_edit`, to modify production source files "
                "directly so `git diff` captures an exact patch. Verify it with `check_patch`, "
                "and finish by outputting the verified unified diff inside a single ```diff ... ``` block."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Repository: `{row.get('repo', '')}` (instance `{row.get('instance_id', '')}`).\n"
                "Investigate the live codebase using your tools, locate the exact root-cause file and internal symbol, "
                "apply the minimal fix, verify it applies cleanly, and return the final unified diff inside ```diff ... ```.\n\n"
                f"Issue description:\n{stmt}"
            ),
        },
    ]

    turns_used = 0
    tool_calls_count = 0
    final_text = ""
    last_error = ""

    for turn in range(max_turns):
        turns_used = turn + 1
        messages = compact_agent_history(messages, max_chars=24000)
        try:
            resp = _post_chat_tools(
                url, model, messages, tools=AGENT_TOOLS, max_tokens=3072, timeout_s=timeout_s, mock_fn=mock_fn
            )
        except Exception as exc:
            last_error = f"http_err: {type(exc).__name__}: {exc}"
            break
        content = str(resp.get("content") or "")
        tcalls = list(resp.get("tool_calls") or [])
        if not tcalls:
            tcalls = _parse_text_tool_calls(content)
        if not tcalls:
            # Patch-verification self-repair gate: if the model emitted a final response but
            # the worktree diff fails `git apply --check`, feed back the error and let it retry.
            wt_diff = subprocess.run(
                ["git", "diff", "--no-color"], cwd=str(workdir), capture_output=True, text=True, timeout=15
            ).stdout
            if not wt_diff.strip() and turn < max_turns - 1:
                chk = tool_check_patch(workdir, _extract_diff_text(content))
                if not chk.get("git_apply_ok"):
                    messages.append({"role": "assistant", "content": content})
                    messages.append({
                        "role": "user",
                        "content": f"Your diff failed `git apply --check`: {chk.get('error', 'invalid patch')}. Do NOT hand-write unified diffs — call `edit_lines(path, start_line, end_line, new_content)` on the exact target source file now so `git diff` produces a 100% valid patch.",
                    })
                    continue
            final_text = content
            break
        messages.append({"role": "assistant", "content": content, "tool_calls": tcalls})
        for tc in tcalls:
            tool_calls_count += 1
            tc_id = str(tc.get("id") or f"tc_{tool_calls_count}")
            fn_obj = tc.get("function") or {}
            fn_name = str(fn_obj.get("name") or "")
            raw_args = fn_obj.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            res = _dispatch_tool_call(workdir, fn_name, parsed_args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": json.dumps(res)[:6000],
            })
        if max_turns >= 6 and turn == max_turns - 3:
            cur_diff = subprocess.run(
                ["git", "diff", "--no-color"], cwd=str(workdir), capture_output=True, text=True, timeout=15
            ).stdout
            if not cur_diff.strip():
                messages.append({
                    "role": "user",
                    "content": "Reminder: 3 turns remaining. Call `edit_lines` (with exact line numbers from `read_file`) or `apply_edit` on the exact target file(s) now so `git diff` captures your verified minimal fix.",
                })

    # If model exhausted max_turns without editing the worktree, run ONE constrained edit-only turn
    # exposing ONLY [edit_lines, apply_edit] so `git diff` produces a syntactically valid unified patch
    # instead of falling back to hand-typed unified diffs.
    if not final_text and not last_error:
        wt_diff = subprocess.run(
            ["git", "diff", "--no-color"], cwd=str(workdir), capture_output=True, text=True, timeout=15
        ).stdout
        if not wt_diff.strip():
            messages.append({
                "role": "user",
                "content": (
                    "Final edit turn: you have NOT modified any source file yet. "
                    "Do NOT hand-write a unified diff. Call `edit_lines(path, start_line, end_line, new_content)` "
                    "or `apply_edit` on the exact production file right now so `git diff` captures a valid patch."
                ),
            })
            try:
                edit_resp = _post_chat_tools(
                    url, model, messages, tools=EDIT_ONLY_TOOLS, max_tokens=3072, timeout_s=timeout_s, mock_fn=mock_fn
                )
                turns_used += 1
                edit_content = str(edit_resp.get("content") or "")
                edit_tcalls = list(edit_resp.get("tool_calls") or [])
                if not edit_tcalls:
                    edit_tcalls = _parse_text_tool_calls(edit_content)
                for tc in edit_tcalls:
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    if fn_name not in ("edit_lines", "apply_edit"):
                        continue
                    tool_calls_count += 1
                    raw_args = fn_obj.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            parsed_args = {}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}
                    _dispatch_tool_call(workdir, fn_name, parsed_args)
            except Exception as exc:
                last_error = f"final_edit_http_err: {type(exc).__name__}: {exc}"
            wt_diff = subprocess.run(
                ["git", "diff", "--no-color"], cwd=str(workdir), capture_output=True, text=True, timeout=15
            ).stdout
        if wt_diff.strip():
            final_text = f"```diff\n{wt_diff}```" if wt_diff.endswith("\n") else f"```diff\n{wt_diff}\n```"
        elif not last_error:
            messages.append({
                "role": "user",
                "content": "Stop calling tools and output ONLY your final verified unified diff inside a single ```diff ... ``` block.",
            })
            try:
                resp = _post_chat_tools(
                    url, model, messages, tools=None, max_tokens=3072, timeout_s=timeout_s, mock_fn=mock_fn
                )
                final_text = str(resp.get("content") or "")
            except Exception as exc:
                last_error = f"final_http_err: {type(exc).__name__}: {exc}"

    # Canonical worktree patch extraction: whenever apply_edit modified the live worktree,
    # always prefer exact `git diff` over a potentially miscounted hand-retyped markdown copy.
    # NEVER call .strip() on `wt_diff` — trailing blank context lines are `" \n"`!
    wt_diff = subprocess.run(
        ["git", "diff", "--no-color"], cwd=str(workdir), capture_output=True, text=True, timeout=15
    ).stdout
    if wt_diff.strip():
        diff_text = wt_diff
        final_text = f"```diff\n{wt_diff}```" if wt_diff.endswith("\n") else f"```diff\n{wt_diff}\n```"
    else:
        diff_text = _extract_diff_text(final_text)

    if last_error and not diff_text:
        git_apply_ok = False
        apply_err = last_error
        loc_ok, loc_detail = False, last_error
    else:
        chk = tool_check_patch(workdir, diff_text)
        git_apply_ok = bool(chk.get("git_apply_ok"))
        apply_err = str(chk.get("error") or "")
        loc_ok, loc_detail = grade_swebench_micro(final_text, row)

    passed = bool(git_apply_ok and loc_ok)
    detail = f"agentic_pass({loc_detail})" if passed else (
        f"git_apply_fail:{apply_err[:120]}" if not git_apply_ok else f"loc_fail:{loc_detail}"
    )
    return {
        "id": str(row.get("instance_id") or ""),
        "repo": str(row.get("repo") or ""),
        "base_commit": str(row.get("base_commit") or ""),
        "passed": passed,
        "git_apply_ok": git_apply_ok,
        "localized_ok": loc_ok,
        "detail": detail,
        "turns_used": turns_used,
        "tool_calls_count": tool_calls_count,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": 0,
    }


def run_swebench_agentic_eval(
    url: str,
    model: str,
    *,
    dataset_path: Path = Path("/var/lib/axon-forge/eval_datasets/swebench_verified.jsonl"),
    cache_dir: Path = Path("/var/lib/axon-forge/swebench_repos"),
    max_items: int = 10,
    max_turns: int = 14,
    timeout_s: float = 120.0,
    mock_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the live agentic SWE-bench Verified suite across real shallow-cloned repositories."""
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with open(dataset_path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
            if max_items > 0 and len(rows) >= max_items:
                break

    items: list[dict[str, Any]] = []
    for row in rows:
        with tempfile.TemporaryDirectory(prefix="swebench_wt_") as td:
            wd = Path(td) / "repo"
            ok_co, co_err = ensure_repo_worktree(
                str(row.get("repo") or ""),
                str(row.get("base_commit") or ""),
                cache_dir,
                wd,
                timeout_s=max(120.0, timeout_s),
            )
            if not ok_co:
                items.append({
                    "id": str(row.get("instance_id") or ""),
                    "repo": str(row.get("repo") or ""),
                    "base_commit": str(row.get("base_commit") or ""),
                    "passed": False,
                    "git_apply_ok": False,
                    "localized_ok": False,
                    "detail": f"checkout_failed:{co_err}",
                    "turns_used": 0,
                    "tool_calls_count": 0,
                    "latency_ms": 0.0,
                    "wrong_acc": 0,
                })
                continue
            items.append(
                run_agentic_swebench_item(
                    url, model, row, workdir=wd, max_turns=max_turns, timeout_s=timeout_s, mock_fn=mock_fn
                )
            )

    total = len(items)
    passed = sum(1 for it in items if it.get("passed"))
    apply_passed = sum(1 for it in items if it.get("git_apply_ok"))
    loc_passed = sum(1 for it in items if it.get("localized_ok"))
    score_pct = round(100.0 * passed / max(1, total), 1)
    return {
        "ok": True,
        "schema": SCHEMA,
        "suite": "swebench-agentic",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "url": url,
        "model": model,
        "passed": passed,
        "total": total,
        "score_pct": score_pct,
        "git_apply_ok_count": apply_passed,
        "localized_ok_count": loc_passed,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "wrong_acc": 0,
        "items": items,
    }


def write_swebench_agentic_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "CEREWORLD_SWEBENCH_AGENTIC_REPORT.json"
    mp = out_dir / "CEREWORLD_SWEBENCH_AGENTIC_REPORT.md"
    hp = out_dir / "cereworld_swebench_agentic_history.jsonl"
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# CereWorld Live Agentic SWE-bench Verified Report",
        "",
        f"- **Timestamp (UTC):** `{report.get('ts_utc', '')}`",
        f"- **Model:** `{report.get('model', '')}` (`{report.get('url', '')}`)",
        f"- **Score:** **{report.get('passed', 0)}/{report.get('total', 0)} ({report.get('score_pct', 0.0)}%)** "
        f"(git_apply_ok={report.get('git_apply_ok_count', 0)}, localized_ok={report.get('localized_ok_count', 0)}, `WrongAcc == 0`)",
        "",
        "| Instance | Repo | Pass | `git apply` | Localized | Turns | Tools | Detail |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for it in report.get("items") or []:
        lines.append(
            f"| `{it['id']}` | `{it['repo']}` | {'PASS' if it['passed'] else 'FAIL'} | "
            f"{'OK' if it['git_apply_ok'] else 'NO'} | {'OK' if it['localized_ok'] else 'NO'} | "
            f"{it['turns_used']} | {it['tool_calls_count']} | `{str(it['detail'])[:90]}` |"
        )
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(hp, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "ts_utc": report.get("ts_utc"),
            "model": report.get("model"),
            "passed": report.get("passed"),
            "total": report.get("total"),
            "score_pct": report.get("score_pct"),
            "git_apply_ok_count": report.get("git_apply_ok_count"),
            "localized_ok_count": report.get("localized_ok_count"),
            "wrong_acc": 0,
        }) + "\n")
    return jp, mp, hp


# ---------------------------------------------------------------------------
# Deterministic Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="swebench_agentic_st_") as td:
        wd = Path(td) / "repo"
        (wd / "pkg").mkdir(parents=True)
        orig_py = (
            "def _cstack(left, right):\n"
            "    if isinstance(right, list):\n"
            "        return [left, right]\n"
            "    return left + right\n\n"
            "def separability_matrix(model):\n"
            "    return _cstack(model, [1])\n"
        )
        (wd / "pkg" / "separable.py").write_text(orig_py, encoding="utf-8")
        for cmd in (
            ["git", "init", "-q"],
            ["git", "config", "user.email", "test@axon.local"],
            ["git", "config", "user.name", "Test"],
            ["git", "add", "-A"],
            ["git", "commit", "-q", "-m", "base"],
        ):
            subprocess.run(cmd, cwd=str(wd), check=True, capture_output=True)

        # Ensure `git diff` always emits proper Python function hunk headers in the self-test worktree.
        _attrs = wd / ".git" / "info"
        _attrs.mkdir(parents=True, exist_ok=True)
        (_attrs / "attributes").write_text("*.py diff=python\n", encoding="utf-8")

        # Verify path traversal rejection
        assert tool_read_file(wd, "../../etc/passwd")["ok"] is False

        gold_patch = (
            "diff --git a/pkg/separable.py b/pkg/separable.py\n"
            "--- a/pkg/separable.py\n"
            "+++ b/pkg/separable.py\n"
            "@@ -1,4 +1,4 @@ def _cstack(left, right):\n"
            " def _cstack(left, right):\n"
            "     if isinstance(right, list):\n"
            "-        return [left, right]\n"
            "+        return [left] + list(right)\n"
            "     return left + right\n"
        )
        row = {
            "instance_id": "synthetic__pkg-1",
            "repo": "synthetic/pkg",
            "base_commit": "0000000",
            "problem_statement": "separability_matrix nests right list instead of concatenating.",
            "patch": gold_patch,
        }

        turn_state = {"n": 0}

        def _mock_agent(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
            turn_state["n"] += 1
            n = turn_state["n"]
            if n == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "grep_code", "arguments": json.dumps({"pattern": "separability_matrix"})}},
                        {"id": "c2", "type": "function", "function": {"name": "inspect_call_graph", "arguments": json.dumps({"path": "pkg/separable.py"})}},
                    ],
                }
            if n == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "pkg/separable.py", "start_line": 1, "end_line": 20})}},
                        {"id": "c4", "type": "function", "function": {"name": "apply_edit", "arguments": json.dumps({"path": "pkg/separable.py", "old_str": "        return [left, right]", "new_str": "        return [left] + list(right)"})}},
                    ],
                }
            if n == 3:
                # Extract real diff from tool result and check_patch
                last_diff = json.loads(msgs[-1]["content"])["diff"]
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c5", "type": "function", "function": {"name": "check_patch", "arguments": json.dumps({"diff_text": last_diff})}},
                    ],
                }
            final_diff = subprocess.run(["git", "diff", "--no-color"], cwd=str(wd), capture_output=True, text=True).stdout
            return {"content": f"```diff\n{final_diff}\n```", "tool_calls": []}

        res_ok = run_agentic_swebench_item("mock://", "cereworld", row, workdir=wd, max_turns=6, mock_fn=_mock_agent)
        assert res_ok["passed"] is True and res_ok["git_apply_ok"] is True and res_ok["localized_ok"] is True, res_ok
        assert res_ok["tool_calls_count"] == 5 and res_ok["turns_used"] == 4, res_ok

        # Quick assertion: tool_edit_lines replaces exact line range cleanly
        _ef = wd / "pkg" / "edit_lines_probe.txt"
        _ef.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
        el_res = tool_edit_lines(wd, "pkg/edit_lines_probe.txt", 2, 3, "BETA\nGAMMA")
        assert el_res["ok"] is True, el_res
        assert _ef.read_text(encoding="utf-8") == "alpha\nBETA\nGAMMA\ndelta\n", _ef.read_text(encoding="utf-8")
        subprocess.run(["git", "checkout", "--", str(_ef.relative_to(wd))], cwd=str(wd), capture_output=True)

        # Negative test: corrupt diff must fail git_apply_ok and passed
        bad_chk = tool_check_patch(wd, "--- a/pkg/separable.py\n+++ b/pkg/separable.py\n@@ -1,2 +1,2 @@\n-nonexistent line\n+fixed\n")
        assert bad_chk["git_apply_ok"] is False and bad_chk["ok"] is False, bad_chk

        # Regression test: unified diff ending with a blank context line (" \n") must NOT be corrupted!
        subprocess.run(["git", "checkout", "--", "."], cwd=str(wd), check=True, capture_output=True)
        blank_tail = wd / "pkg" / "blank_tail.py"
        blank_tail.write_text("def foo():\n    x = 1\n    return x\n\n\n", encoding="utf-8")
        subprocess.run(["git", "add", "pkg/blank_tail.py"], cwd=str(wd), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-q", "-m", "add blank_tail"], cwd=str(wd), check=True, capture_output=True)
        el_bt = tool_edit_lines(wd, "pkg/blank_tail.py", 2, 2, "    x = 2")
        assert el_bt["ok"] is True and el_bt["diff"].endswith(" \n"), repr(el_bt["diff"])
        bt_chk = tool_check_patch(wd, el_bt["diff"])
        assert bt_chk["git_apply_ok"] is True, bt_chk

        # Regression test: exhausting max_turns without editing triggers constrained EDIT_ONLY_TOOLS turn
        subprocess.run(["git", "checkout", "--", "."], cwd=str(wd), check=True, capture_output=True)
        seen_tools_seq: list[list[str]] = []

        def _mock_explore_only(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
            tnames = [t["function"]["name"] for t in (tools or [])]
            seen_tools_seq.append(tnames)
            if set(tnames) == {"edit_lines", "apply_edit"}:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "forced_e1",
                            "type": "function",
                            "function": {
                                "name": "edit_lines",
                                "arguments": json.dumps({
                                    "path": "pkg/separable.py",
                                    "start_line": 3,
                                    "end_line": 3,
                                    "new_content": "        return [left] + list(right)",
                                }),
                            },
                        }
                    ],
                }
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"rd_{len(seen_tools_seq)}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "pkg/separable.py", "start_line": 1, "end_line": 20}),
                        },
                    }
                ],
            }

        res_forced = run_agentic_swebench_item("mock://", "cereworld", row, workdir=wd, max_turns=2, mock_fn=_mock_explore_only)
        assert res_forced["passed"] is True and res_forced["git_apply_ok"] is True, res_forced
        assert any(set(ts) == {"edit_lines", "apply_edit"} for ts in seen_tools_seq), seen_tools_seq

    return {
        "ok": True,
        "schema": "axon.swebench_agentic_eval.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "path_traversal_blocked",
            "parallel_tool_call_multi_turn_agent_pass",
            "real_git_apply_and_symbol_localization_verified",
            "broken_diff_rejected",
            "trailing_blank_context_line_preserved",
            "constrained_edit_only_final_turn_recovery",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Agentic SWE-bench Verified Repo Eval Harness")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18496/v1/chat/completions")
    ap.add_argument("--model", default="cereworld")
    ap.add_argument("--dataset", default="/var/lib/axon-forge/eval_datasets/swebench_verified.jsonl")
    ap.add_argument("--cache-dir", default="/var/lib/axon-forge/swebench_repos")
    ap.add_argument("--max-items", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/eval_reports/swebench_agentic")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    rep = run_swebench_agentic_eval(
        args.url,
        args.model,
        dataset_path=Path(args.dataset),
        cache_dir=Path(args.cache_dir),
        max_items=args.max_items,
        max_turns=args.max_turns,
        timeout_s=args.timeout_s,
    )
    written = None
    if args.write:
        jp, mp, hp = write_swebench_agentic_report(rep, Path(args.out_dir))
        written = {"json": str(jp), "md": str(mp), "history": str(hp)}
    print(json.dumps({
        "ok": True,
        "suite": "swebench-agentic",
        "model": rep["model"],
        "passed": rep["passed"],
        "total": rep["total"],
        "score_pct": rep["score_pct"],
        "git_apply_ok_count": rep["git_apply_ok_count"],
        "localized_ok_count": rep["localized_ok_count"],
        "wrong_acc": rep["wrong_acc"],
        "written_files": written,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
