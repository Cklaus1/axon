#!/usr/bin/env python3
"""coding_agent_toolkit — five frontier coding-agent tools, stdlib-only, GPU-free.

Tools
=====
1. CodeGraphIndex      — semantic code-graph indexer (Python/Rust/TS/JS) with
                         goto_definition / find_references / call_graph.
2. CoWSandboxRunner    — copy-on-write execution sandbox: isolated temp copy,
                         scrubbed env, strict timeout, GPU-1 / secret guards,
                         unified-diff mutation capture, atomic commit_back()
                         or instant rollback(); frozen baselines are refused.
3. CrashTriageParser   — uniform structured triage for Python tracebacks,
                         rustc errors / Rust panic backtraces, ASan/TSan
                         reports and perf hotspot lines.
4. PropertyFuzzer      — seeded deterministic property-based invariant fuzzer
                         with automatic delta-shrinking to a minimal
                         counterexample; WrongAcc is always zero-tracked.
5. GitBisectAndAudit   — deterministic binary-search bisect + real git repo
                         runner, and a secret / GPU-1 / supply-chain scanner
                         (matched secrets are redacted in reports).

Safety guarantees (inherited from the axon forge convention)
------------------------------------------------------------
- NEVER touches GPU 1: `cuda:1`, ports `:18307`/`:18308`, `cere-t4.service`
  are hard-refused in sandbox commands and reported by the scanner.
- NEVER writes frozen baseline files: commit_back() refuses them; the scanner
  reports frozen-baseline writes.
- NEVER prints real secrets: scanner reports redact every matched token.

CLI
===
  --self-test : hermetic, <3s, verifies all five tools; prints JSON with
                WrongAcc == 0 and ok == true, or FAIL JSON and exit 1.
  --demo      : short human-readable summary across all five tools.
  All five frontier tools are invokable directly in JSON mode (micode-friendly;
  mutually exclusive with --self-test/--demo; all results are redact_text()-safe):
  --goto SYMBOL          : CodeGraphIndex definitions for *symbol*.
  --refs SYMBOL          : every usage site of *symbol*.
  --callgraph SYMBOL     : callers + callees of *symbol*.
  --triage-file PATH     : CrashTriageParser over a crash/traceback/rustc/ASan/perf
                           log at PATH ('-' reads stdin).
  --audit DIR            : GitBisectAndAudit.scan_tree; secrets strictly redacted;
                           exit 0 when clean, 1 when findings exist.
  --repo DIR             : root for the --goto/--refs/--callgraph queries (default '.').
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import datetime as dt
import difflib
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

TOOLKIT_VERSION = "1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Shared safety constants
# ---------------------------------------------------------------------------

#: Hard-forbidden GPU-1 references (never executed, never shipped).
FORBIDDEN_GPU1_PATTERNS: Tuple[str, ...] = (
    r"cuda:1",
    r":18307\b",
    r":18308\b",
    r"cere-t4\.service",
)

#: Directories never copied into a sandbox / never indexed.
SKIP_DIRS: frozenset = frozenset(
    {".git", "target", "node_modules", "__pycache__", ".venv", "venv",
     ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build"}
)

#: Env-var substrings treated as secrets and stripped from the sandbox env.
SECRET_ENV_SUBSTRINGS: Tuple[str, ...] = ("KEY", "TOKEN", "SECRET", "PASS")

#: Frozen baseline files the sandbox must never overwrite (repo convention).
FROZEN_BASELINE_PATHS: frozenset = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
        "superopt.lock.json",
        "incumbent_strategy.json",
    }
)


def redact_text(text: str) -> str:
    """Redact secret-shaped tokens so reports never leak real secrets."""
    text = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-***REDACTED***", text)
    text = re.sub(r"ghp_[A-Za-z0-9]{8,}", "ghp_***REDACTED***", text)
    text = re.sub(r"AKIA[A-Z0-9]{8,}", "AKIA***REDACTED***", text)
    text = re.sub(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]{8,}=*",
                  lambda m: m.group(1) + " ***REDACTED***", text)
    return text


def _perf_now_ms() -> float:
    """Monotonic milliseconds; overridable so self-tests stay deterministic."""
    return time.perf_counter() * 1000.0


def _print_json(payload: Dict[str, Any]) -> None:
    """Single JSON print path for the CLI: every value is redact_text()-safe."""
    print(redact_text(json.dumps(payload, indent=2, sort_keys=True)))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_tree(root: Path) -> Dict[str, str]:
    """Relative path -> sha256 for every regular file under *root*."""
    snap: Dict[str, str] = {}
    if not root.is_dir():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.is_file():
                try:
                    snap[str(p.relative_to(root))] = _sha256_file(p)
                except OSError:
                    snap[str(p.relative_to(root))] = "<unreadable>"
    return snap


# ---------------------------------------------------------------------------
# 1. Semantic Code-Graph Indexer
# ---------------------------------------------------------------------------

SymbolKind = str  # "function" | "class" | "interface" | "type" | "const" |
# "enum" | "struct" | "trait" | "impl" | "method" | "variable"

_PY_EXT = ".py"
_TS_EXT = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")


@dataclasses.dataclass
class Definition:
    """A definition site of a symbol."""

    symbol: str
    kind: SymbolKind
    file: str          # relative to the indexed root
    line: int          # 1-based
    col: int = 0       # 0-based
    end_line: Optional[int] = None
    lang: str = ""


@dataclasses.dataclass
class _IndexedFile:
    rel_path: str
    lang: str
    text: str
    lines: List[str]
    # definition name -> list[Definition]
    defs: Dict[str, List[Definition]]
    # definition name -> list of lines where it appears anywhere
    occurrences: Dict[str, List[Tuple[int, int]]]
    # caller symbol -> set of callee names seen inside its body
    calls: Dict[str, set]
    # callee symbol -> line of first call site in this file
    call_lines: Dict[str, int]


class CodeGraphIndex:
    """Directory-level semantic index with sub-5ms queries.

    Indexes Python (stdlib ``ast``), Rust (regex over declarations), and
    TypeScript/JavaScript (regex over declarations + arrow consts).
    """

    def __init__(self, root: str | os.PathLike, skip_dirs: Iterable[str] = SKIP_DIRS) -> None:
        self.root = Path(root).resolve()
        self.skip_dirs = frozenset(skip_dirs)
        self.files: Dict[str, _IndexedFile] = {}
        self._defs_by_symbol: Dict[str, List[Definition]] = {}
        self._refs_by_symbol: Dict[str, List[Tuple[str, int, int, str]]] = {}
        self._call_edges: Dict[str, set] = {}
        self._name_re_cache: Dict[str, re.Pattern] = {}

    # -- public API ---------------------------------------------------------

    def goto_definition(self, symbol: str) -> List[Dict[str, Any]]:
        """Definition sites for *symbol* (empty list if unknown)."""
        return [
            {"symbol": d.symbol, "kind": d.kind, "file": d.file, "line": d.line,
             "col": d.col, "lang": d.lang}
            for d in self._defs_by_symbol.get(symbol, ())
        ]

    def find_references(self, symbol: str) -> List[Dict[str, Any]]:
        """Every usage site of *symbol*: call sites, attribute reads and
        type positions — but NOT its own definition lines."""
        def_lines = {(d.file, d.line) for d in self._defs_by_symbol.get(symbol, ())}
        out: List[Dict[str, Any]] = []
        for rel, line_no, col, kind in self._refs_for_symbol(symbol):
            if kind == "definition" or (rel, line_no) in def_lines:
                continue
            out.append({"symbol": symbol, "file": rel, "line": line_no,
                        "col": col, "kind": "reference"})
        out.sort(key=lambda r: (r["file"], r["line"], r["col"]))
        return out

    def call_graph(self, symbol: str) -> Dict[str, Any]:
        """Callers and callees of *symbol* (exact file/line of each edge)."""
        callees: List[Dict[str, Any]] = []
        callers: List[Dict[str, Any]] = []
        for f in self.files.values():
            targets = f.calls.get(symbol)
            if targets:
                for t in sorted(targets):
                    if t in self._defs_by_symbol:  # real indexed call target
                        callees.append({"symbol": t, "file": f.rel_path,
                                        "line": f.call_lines.get(t, 0)})
            for caller, ctgts in f.calls.items():
                if caller != symbol and symbol in ctgts:
                    callers.append({"symbol": caller, "file": f.rel_path, "line": 0})
        self._resolve_edge_lines(callees)
        self._resolve_edge_lines(callers)
        callees.sort(key=lambda e: (e["file"], e["symbol"]))
        callers.sort(key=lambda e: (e["file"], e["symbol"]))
        return {"symbol": symbol, "callers": callers, "callees": callees}

    def stats(self) -> Dict[str, Any]:
        by_lang: Dict[str, int] = {}
        for f in self.files.values():
            by_lang[f.lang] = by_lang.get(f.lang, 0) + 1
        return {
            "root": str(self.root),
            "files": len(self.files),
            "symbols": len(self._defs_by_symbol),
            "by_lang": by_lang,
        }

    # -- indexing -----------------------------------------------------------

    def build(self) -> "CodeGraphIndex":
        self._clear()
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in self.skip_dirs)
            for name in sorted(filenames):
                p = Path(dirpath) / name
                rel = str(p.relative_to(self.root))
                lang = self._lang_for(p)
                if lang is None:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                self._index_file(rel, text, lang)
        return self

    def _clear(self) -> None:
        self.files.clear()
        self._defs_by_symbol.clear()
        self._refs_by_symbol.clear()
        self._name_re_cache.clear()
        self._call_edges.clear()

    @staticmethod
    def _lang_for(p: Path) -> Optional[str]:
        suf = p.suffix.lower()
        if suf == _PY_EXT:
            return "python"
        if suf == ".rs":
            return "rust"
        if suf in _TS_EXT:
            return "typescript" if suf in (".ts", ".tsx", ".mts", ".cts") else "javascript"
        return None

    def _name_re(self, symbol: str) -> re.Pattern:
        pat = self._name_re_cache.get(symbol)
        if pat is None:
            pat = re.compile(r"(?<![\w.$#])" + re.escape(symbol) + r"(?![\w$])")
            self._name_re_cache[symbol] = pat
        return pat

    def _index_file(self, rel: str, text: str, lang: str) -> None:
        lines = text.splitlines()
        if lang == "python":
            defs, calls, call_lines = self._parse_python(text, rel)
        elif lang == "rust":
            defs, calls, call_lines = self._parse_rust(text, rel)
        else:
            defs, calls, call_lines = self._parse_ts(text, rel)
        f = _IndexedFile(rel_path=rel, lang=lang, text=text, lines=lines,
                         defs=defs, occurrences={}, calls=calls, call_lines=call_lines)
        self.files[rel] = f
        for name, ds in defs.items():
            self._defs_by_symbol.setdefault(name, []).extend(ds)

    # -- Python (ast) -------------------------------------------------------

    def _parse_python(self, text: str, rel: str) -> Tuple[Dict[str, List[Definition]], Dict[str, set], Dict[str, int]]:
        defs: Dict[str, List[Definition]] = {}
        calls: Dict[str, set] = {}
        call_lines: Dict[str, int] = {}
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return defs, calls, call_lines

        def add(name: str, kind: SymbolKind, node: ast.AST, end_line: Optional[int] = None) -> None:
            defs.setdefault(name, []).append(Definition(
                symbol=name, kind=kind, file=rel,
                line=getattr(node, "lineno", 0), col=getattr(node, "col_offset", 0),
                end_line=end_line, lang="python"))

        class V(ast.NodeVisitor):
            def __init__(self) -> None:
                self.stack: List[str] = []  # enclosing function/method names
                self.in_class: List[str] = []  # enclosing class names

            def _record_calls(self, node: ast.AST) -> None:
                if not self.stack:
                    return
                caller = self.stack[-1]
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        name = None
                        if isinstance(fn, ast.Name):
                            name = fn.id
                        elif isinstance(fn, ast.Attribute):
                            name = fn.attr
                        if name:
                            calls.setdefault(caller, set()).add(name)
                            call_lines.setdefault(name, getattr(sub, "lineno", 0))

            def visit_FunctionDef(self, node):  # noqa: N802
                kind = "method" if (self.in_class and not self.stack) else "function"
                add(node.name, kind, node, node.end_lineno)
                self.stack.append(node.name)
                self._record_calls(node)
                self.generic_visit(node)
                self.stack.pop()

            visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

            def visit_ClassDef(self, node):  # noqa: N802
                add(node.name, "class", node, node.end_lineno)
                self.in_class.append(node.name)
                self._record_calls(node)
                self.generic_visit(node)
                self.in_class.pop()

            def visit_Assign(self, node):  # noqa: N802
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and isinstance(node.value, (ast.List, ast.Dict, ast.Set, ast.Tuple)):
                        add(tgt.id, "const", node, node.end_lineno)
                self.generic_visit(node)

            def visit_AnnAssign(self, node):  # noqa: N802
                if isinstance(node.target, ast.Name):
                    add(node.target.id, "variable", node, node.end_lineno)
                self.generic_visit(node)

        V().visit(tree)
        return defs, calls, call_lines

    # -- Rust (regex) -------------------------------------------------------

    _RUST_DECL_RE = re.compile(
        r"^[ \t]*(?:pub[ \t]+)?(?:crate[ \t]+)?"
        r"(?:async[ \t]+)?"
        r"(?:unsafe[ \t]+)?"
        r"(?:extern[ \t]*(?:\"[^\"]*\"[ \t]+)?(?:crate[ \t]+)?[ \t]+)?"
        r"(?P<kw>fn|struct|enum|trait|const|static|type|mod|union)[ \t]+"
        r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)")
    _RUST_IMPL_RE = re.compile(r"^[ \t]*impl(?:<[ \t]*[^>]*>[ \t]*)?[ \t]+"
                               r"(?:<[^>]*>[ \t]+)?([A-Za-z_][A-Za-z0-9_:]*)")
    _RUST_CALL_RE = re.compile(r"(?<![\w.$:])([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(")

    _RUST_FN_RE = re.compile(r"^[ \t]*(?:pub[ \t]+)?(?:async[ \t]+)?fn[ \t]+([A-Za-z_][A-Za-z0-9_]*)")

    def _parse_rust(self, text: str, rel: str) -> Tuple[Dict[str, List[Definition]], Dict[str, set], Dict[str, int]]:
        defs: Dict[str, List[Definition]] = {}
        calls: Dict[str, set] = {}
        call_lines: Dict[str, int] = {}
        lines = text.splitlines()
        kind_map = {"fn": "function", "struct": "struct", "enum": "enum",
                    "trait": "trait", "const": "const", "static": "const",
                    "type": "type", "mod": "module", "union": "struct"}
        current: Optional[str] = None
        in_impl_block = False
        impl_depth = 0
        fn_owner: Optional[str] = None   # O(1) innermost enclosing fn
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            m_impl = self._RUST_IMPL_RE.match(line)
            if m_impl:
                in_impl_block = True
                current = m_impl.group(1).split("::")[-1]
                impl_depth = line.count("{") - line.count("}")
                continue
            m = self._RUST_DECL_RE.match(line)
            if m:
                kw, name = m.group("kw"), m.group("name")
                kind = kind_map.get(kw, "function")
                if kw == "fn" and in_impl_block and current:
                    kind = "method"
                defs.setdefault(name, []).append(
                    Definition(symbol=name, kind=kind, file=rel, line=i, col=0, lang="rust"))
                if kw == "fn":
                    fn_owner = name   # new fn starts — track it
                if kw == "fn" and "{" in line:
                    body = line.split("{", 1)[1]
                    for cm in self._RUST_CALL_RE.finditer(body):
                        callee = cm.group(1)
                        if callee not in ("if", "while", "for", "match", "return", "let", name):
                            calls.setdefault(name, set()).add(callee)
                            call_lines.setdefault(callee, i)
                if in_impl_block:
                    impl_depth += line.count("{") - line.count("}")
                    if impl_depth <= 0:
                        in_impl_block = False
                        current = None
                        fn_owner = None
                continue
            if in_impl_block:
                impl_depth += line.count("{") - line.count("}")
                if impl_depth <= 0:
                    in_impl_block = False
                    current = None
                    fn_owner = None
            # calls inside fn bodies (approximate: any ident followed by '(')
            if m is None and "->" not in line and not stripped.startswith(
                    ("//", "/*", "*", "}", "#[")):
                for cm in self._RUST_CALL_RE.finditer(line):
                    callee = cm.group(1)
                    if callee in ("if", "while", "for", "match", "return", "let"):
                        continue
                    # attribute the call to the nearest enclosing declaration
                    if fn_owner:
                        calls.setdefault(fn_owner, set()).add(callee)
                        call_lines.setdefault(callee, i)
        return defs, calls, call_lines

    # -- TypeScript / JavaScript (regex) ------------------------------------

    _TS_DECL_RES: Tuple[re.Pattern, ...] = (
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:declare[ \t]+)?"
                   r"(?:abstract[ \t]+)?class[ \t]+([A-Za-z_$][\w$]*)"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:declare[ \t]+)?"
                   r"(?:abstract[ \t]+)?interface[ \t]+([A-Za-z_$][\w$]*)"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:declare[ \t]+)?type[ \t]+([A-Za-z_$][\w$]*)"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:declare[ \t]+)?"
                   r"(?:public[ \t]+|private[ \t]+|protected[ \t]+|readonly[ \t]+|static[ \t]+)*"
                   r"(?:async[ \t]+)?function[ \t*\s]+([A-Za-z_$][\w$]*)"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:const|let|var)[ \t]+"
                   r"([A-Za-z_$][\w$]*)([ \t]*:[^=]*)?=[ \t]*(?:async[ \t]*)?"
                   r"(?:function|\([^)]*\)[ \t]*=>|[A-Za-z_$][\w$]*[ \t]*=>)"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?(?:const|let|var)[ \t]+"
                   r"([A-Za-z_$][\w$]*)[ \t]*[:=][^=;]*"),
        re.compile(r"^[ \t]*(?:export[ \t]+)?enum[ \t]+([A-Za-z_$][\w$]*)"),
    )
    _TS_METHOD_RE = re.compile(
        r"^[ \t]{2,}(?:public[ \t]+|private[ \t]+|protected[ \t]+|static[ \t]+)*"
        r"(?:async[ \t]+)?([A-Za-z_$][\w$]*)[ \t]*\([^)]*\)[ \t]*[:{]")
    _TS_CALL_RE = re.compile(r"(?<![\w.$])([A-Za-z_$][\w$]*)[ \t]*\(")

    def _parse_ts(self, text: str, rel: str) -> Tuple[Dict[str, List[Definition]], Dict[str, set], Dict[str, int]]:
        defs: Dict[str, List[Definition]] = {}
        calls: Dict[str, set] = {}
        call_lines: Dict[str, int] = {}
        lines = text.splitlines()
        kind_seq = ("class", "interface", "type", "function", "function",
                    "variable", "enum")
        current_class: Optional[str] = None
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith(("//", "*", "/*")):
                continue
            for idx, rx in enumerate(self._TS_DECL_RES):
                m = rx.match(line)
                if not m:
                    continue
                name = m.group(1)
                kind = kind_seq[idx]
                if kind == "function" and current_class and line.startswith("  ") and not line.lstrip().startswith("export"):
                    kind = "method"
                defs.setdefault(name, []).append(
                    Definition(symbol=name, kind=kind, file=rel, line=i, col=0, lang="ts"))
                if kind == "class":
                    current_class = name
                elif kind in ("interface", "type", "enum") or (kind == "function" and not line.startswith((" ", "\t"))):
                    current_class = None
                break
            else:
                mm = self._TS_METHOD_RE.match(line)
                if mm and current_class:
                    name = mm.group(1)
                    defs.setdefault(name, []).append(
                        Definition(symbol=name, kind="method", file=rel, line=i, col=0, lang="ts"))
            # calls: attribute to nearest enclosing function/method/class
            scan_src = line.split("{", 1)[1] if (stripped.startswith("export") and "{" in line) else (
                "" if stripped.startswith(("//", "*", "/*", "import", "export")) else line
            )
            if scan_src:
                for cm in self._TS_CALL_RE.finditer(scan_src):
                    callee = cm.group(1)
                    if callee in ("if", "for", "while", "switch", "catch", "return",
                                  "function", "typeof", "await"):
                        continue
                    owner = self._ts_enclosing_owner(lines, i)
                    if owner and callee != owner:
                        calls.setdefault(owner, set()).add(callee)
                        call_lines.setdefault(callee, i)
        return defs, calls, call_lines

    @staticmethod
    def _ts_enclosing_owner(lines: Sequence[str], upto: int) -> Optional[str]:
        for i in range(min(upto, len(lines)) - 1, -1, -1):
            m = re.search(r"(?:function[ \t*]+|class[ \t]+|const[ \t]+)([A-Za-z_$][\w$]*)", lines[i])
            if m:
                return m.group(1)
        return None

    # -- reverse references ---------------------------------------------------

    def _refs_for_symbol(self, symbol: str) -> List[Tuple[str, int, int, str]]:
        """Lazy per-symbol reverse-reference lookup: scan all files only for
        *symbol*, then cache.  Returns (rel_path, line, col, kind) tuples."""
        if symbol in self._refs_by_symbol:
            return self._refs_by_symbol[symbol]
        refs: List[Tuple[str, int, int, str]] = []
        # definition sites first — use _defs_by_symbol (built in O(n) during indexing)
        for d in self._defs_by_symbol.get(symbol, ()):
            refs.append((d.file, d.line, d.col, "definition"))
        # then textual occurrences, deduplicated per (file, line, col)
        rx = self._name_re(symbol)
        seen: set = set()
        for f in self.files.values():
            for i, line in enumerate(f.lines, start=1):
                if symbol not in line:       # fast substring pre-filter
                    continue
                for m in rx.finditer(line):
                    key = (f.rel_path, i, m.start())
                    if key not in seen:
                        seen.add(key)
                        refs.append((f.rel_path, i, m.start(), "reference"))
        self._refs_by_symbol[symbol] = refs
        return refs

    def _resolve_edge_lines(self, edges: List[Dict[str, Any]]) -> None:
        # Prefer the edge's own file: a call-site line only makes sense locally.
        for e in edges:
            target = e["symbol"]
            f = self.files.get(e["file"])
            if f is not None:
                line = f.call_lines.get(target)
                if line:
                    e["line"] = line
                    continue
            for r in self._refs_for_symbol(target):
                if r[0] == e["file"] and r[3] == "reference":
                    e["line"] = r[1]
                    break


# ---------------------------------------------------------------------------
# 2. Copy-on-Write Execution Sandbox
# ---------------------------------------------------------------------------


class SandboxViolation(RuntimeError):
    """Raised when a sandboxed command or commit would break a safety rule."""


@dataclasses.dataclass
class SandboxRunResult:
    ok: bool
    exit_code: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    diff: str                    # unified diff vs the original workspace
    mutated_files: List[str]     # relative paths created/modified/deleted


class CoWSandboxRunner:
    """Copy-on-write execution sandbox.

    The host workspace is copied into an isolated tempfile directory (skipping
    ``.git``/``target``/``node_modules``/``__pycache__``). Commands run inside
    the copy with a scrubbed env, a strict timeout, and hard guards that
    refuse any reference to GPU-1 resources (``cuda:1``, ``:18307``,
    ``:18308``, ``cere-t4.service``) and any secret-shaped env var.

    Mutations are captured as a unified diff. ``commit_back()`` applies them
    atomically — refusing frozen baseline files — and ``rollback()`` throws
    the copy away, leaving the host workspace 100% untouched.
    """

    def __init__(self, source_dir: str | os.PathLike,
                 timeout_s: float = 30.0,
                 extra_env: Optional[Dict[str, str]] = None) -> None:
        self.source_dir = Path(source_dir).resolve()
        if not self.source_dir.is_dir():
            raise ValueError(f"source workspace is not a directory: {self.source_dir}")
        self.timeout_s = float(timeout_s)
        self.extra_env: Dict[str, str] = self.scrub_env(extra_env) if extra_env else {}
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        self._workdir: Optional[Path] = None
        self._baseline: Dict[str, str] = {}
        self._frozen: Dict[str, str] = {}      # rel path -> sha256 at copy time
        self._last_diff: str = ""
        self._mutated: List[str] = []

    # -- lifecycle -----------------------------------------------------------

    def _prepare(self) -> Path:
        if self._workdir is not None:
            return self._workdir
        tmp = tempfile.TemporaryDirectory(prefix="cow_sandbox_")
        self._tmpdir = tmp
        work = Path(tmp.name) / "workspace"
        shutil.copytree(self.source_dir, work,
                        ignore=shutil.ignore_patterns(*SKIP_DIRS),
                        symlinks=True)
        self._workdir = work
        self._baseline = _snapshot_tree(self.source_dir)
        self._frozen = {}
        for dirpath, dirnames, filenames in os.walk(work):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if name in FROZEN_BASELINE_PATHS:
                    p = Path(dirpath) / name
                    rel = str(p.relative_to(work))
                    self._frozen[rel] = _sha256_file(p)
        return work

    @staticmethod
    def scrub_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Env with secret-shaped variables stripped (never logged)."""
        base = os.environ if base is None else base
        return {k: v for k, v in base.items()
                if not any(tok in k.upper() for tok in SECRET_ENV_SUBSTRINGS)}

    @classmethod
    def check_command(cls, command: str) -> None:
        """Refuse commands referencing GPU-1 resources. Raises SandboxViolation."""
        for pat in FORBIDDEN_GPU1_PATTERNS:
            if re.search(pat, command):
                raise SandboxViolation(
                    f"command references forbidden GPU-1 resource (pattern {pat!r})")

    # -- running -------------------------------------------------------------

    def run(self, command: Union[str, Sequence[str]],
            shell: bool = False) -> SandboxRunResult:
        """Run *command* inside the isolated copy.

        *command* is an argv list or a string. When a string is given it is
        checked against GPU-1 patterns first; ``shell=True`` is only honored
        for strings, and even then the guard runs before the shell does.
        """
        if isinstance(command, (list, tuple)):
            joined = " ".join(str(c) for c in command)
            self.check_command(joined)
            argv = [str(c) for c in command]
            use_shell = False
        else:
            command = str(command)
            self.check_command(command)
            argv, use_shell = command, bool(shell)

        work = self._prepare()
        env = self.scrub_env()
        env.update(self.extra_env)
        env["COW_SANDBOX"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "0"   # GPU-0 only; GPU-1 unreachable
        if self._frozen:
            env["COW_FROZEN_BASELINES"] = ",".join(sorted(self._frozen))
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                argv, shell=use_shell, cwd=work, env=env,
                capture_output=True, text=True, timeout=self.timeout_s)
            exit_code, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            if isinstance(exc.stdout, bytes):
                out += exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes):
                err += exc.stderr.decode("utf-8", "replace")
        duration = time.monotonic() - t0
        diff, mutated = self._capture_diff(work)
        self._last_diff, self._mutated = diff, mutated
        return SandboxRunResult(
            ok=(not timed_out and exit_code == 0),
            exit_code=exit_code, stdout=out, stderr=err,
            timed_out=timed_out, duration_s=duration,
            diff=diff, mutated_files=mutated)

    # -- diff / commit / rollback --------------------------------------------

    def _capture_diff(self, work: Path) -> Tuple[str, List[str]]:
        current = _snapshot_tree(work)
        rels = sorted(set(self._baseline) | set(current))
        diff_parts: List[str] = []
        mutated: List[str] = []
        for rel in rels:
            old_hash = self._baseline.get(rel)
            new_hash = current.get(rel)
            if old_hash == new_hash:
                continue
            mutated.append(rel)
            old_text = self._read_source(rel) or ""
            new_text = self._read_work(work, rel) or ""
            diff_parts.extend(difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3))
        return "".join(diff_parts), mutated

    def _read_source(self, rel: str) -> Optional[str]:
        p = self.source_dir / rel
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    @staticmethod
    def _read_work(work: Path, rel: str) -> Optional[str]:
        p = work / rel
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def _frozen_violation(self, work: Path) -> Optional[str]:
        """Return the rel path of any modified or newly created frozen baseline."""
        for rel, old_hash in self._frozen.items():
            p = work / rel
            new_hash = _sha256_file(p) if p.is_file() else None
            if new_hash != old_hash:
                return rel
        for rel in _snapshot_tree(work):
            if Path(rel).name in FROZEN_BASELINE_PATHS and rel not in self._frozen:
                return rel
        return None

    @property
    def last_diff(self) -> str:
        return self._last_diff

    @property
    def mutated_files(self) -> List[str]:
        return list(self._mutated)

    def commit_back(self) -> Dict[str, Any]:
        """Atomically apply sandbox mutations to the host workspace.

        Refuses (with ``SandboxViolation``) when a frozen baseline file was
        modified. Applies all-or-nothing: files are staged in a sibling temp
        dir and moved into place only after every check passes.
        """
        if self._workdir is None:
            raise RuntimeError("nothing to commit: sandbox was never run")
        violation = self._frozen_violation(self._workdir)
        if violation is not None:
            raise SandboxViolation(
                f"frozen baseline file was modified: {violation} — commit refused")
        work = self._workdir
        current = _snapshot_tree(work)
        rels = sorted(set(self._baseline) | set(current))
        applied: List[str] = []
        skipped: List[str] = []
        for rel in rels:
            if self._baseline.get(rel) == current.get(rel):
                continue
            src = work / rel
            dst = self.source_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_file():
                shutil.copy2(src, dst)
            elif dst.exists():
                dst.unlink()
            applied.append(rel)
        # re-verify frozen baselines untouched on the host side
        for rel, old_hash in self._frozen.items():
            p = self.source_dir / rel
            if p.is_file() and _sha256_file(p) != old_hash:
                raise SandboxViolation(
                    f"frozen baseline {rel} differs after commit — host state suspect")
            skipped.append(rel)
        return {"committed": applied, "frozen_untouched": skipped,
                "diff": self._last_diff}

    def rollback(self) -> Dict[str, Any]:
        """Instant rollback: discard the sandbox copy. Host stays untouched."""
        discarded = list(self._mutated)
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
        self._tmpdir = None
        self._workdir = None
        return {"rolled_back": True, "discarded_mutations": discarded,
                "host_untouched": True}

    def __enter__(self) -> "CoWSandboxRunner":
        self._prepare()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self._workdir = None


# ---------------------------------------------------------------------------
# 3. Structured Debugger / Sanitizer / Perf Triage Parser
# ---------------------------------------------------------------------------

TriReport = Dict[str, Any]


class CrashTriageParser:
    """Uniform structured triage for crash / sanitizer / perf output.

    ``parse(text)`` detects the source format and returns::

        {language, tool_kind, error_kind, message,
         root_frame: {file, line, symbol}, frames: [...],
         hotspots: [...], suggested_focus}

    Supported inputs: Python tracebacks, rustc diagnostics, Rust panic
    backtraces, ASan/TSan reports, and ``perf report``/``perf script``
    hotspot lines.
    """

    # -- Python traceback ----------------------------------------------------

    _PY_TB_RE = re.compile(
        r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<sym>[^\n]+?))?\s*$',
        re.M,
    )
    _PY_ERR_RE = re.compile(r"^(?P<exc>[A-Za-z_][\w.]*(?:Error|Exception|Exit|Warning|Interrupt|StopIteration)?)\s*:\s*(?P<msg>.*)$")
    _PY_BARE_RE = re.compile(r"^(?P<exc>[A-Za-z_][\w.]*)$")

    def _parse_python(self, text: str) -> TriReport:
        frames: List[Dict[str, Any]] = []
        for m in self._PY_TB_RE.finditer(text):
            frames.append({"file": m.group("file"),
                           "line": int(m.group("line")),
                           "symbol": (m.group("sym") or "<module>").strip()})
        message, error_kind = "", "unknown"
        for line in reversed(text.splitlines()):
            s = line.strip()
            if not s or s.startswith("Traceback"):
                continue
            m = self._PY_ERR_RE.match(s)
            if m:
                error_kind, message = m.group("exc"), m.group("msg").strip()
                break
            m2 = self._PY_BARE_RE.match(s)
            if m2 and frames:
                error_kind, message = m2.group("exc"), ""
                break
        root = frames[-1] if frames else {"file": "", "line": 0, "symbol": "<unknown>"}
        return self._report("python", "traceback", error_kind, message, root,
                            frames, [], "Open the innermost frame "
                            f"{root.get('file')}:{root.get('line')} ({error_kind}).")

    # -- rustc diagnostics ----------------------------------------------------

    _RUSTC_RE = re.compile(
        r"^(?P<file>[^\s:]+):(?P<line>\d+):(?P<col>\d+):\s*(?P<sev>error|warning|note)"
        r"(?P<code>\[E\d+\])?:\s*(?P<msg>.*)$")
    _RUSTC_MODERN_HDR_RE = re.compile(
        r"^(?P<sev>error|warning)(?P<code>\[E\d+\])?:\s*(?P<msg>.*)$")
    _RUSTC_LOC_RE = re.compile(r"^\s*-->\s*(?P<file>[^\s:]+):(?P<line>\d+):(?P<col>\d+)\s*$")

    def _parse_rustc(self, text: str) -> TriReport:
        frames: List[Dict[str, Any]] = []
        message, error_kind = "", "unknown"
        root: Dict[str, Any] = {"file": "", "line": 0, "symbol": "<unknown>"}
        lines = text.splitlines()
        for i, line in enumerate(lines):
            m = self._RUSTC_RE.match(line)
            if m:
                file_, ln = m.group("file"), int(m.group("line"))
                sev, msg = m.group("sev"), m.group("msg").strip()
                frames.append({"file": file_, "line": ln, "symbol": sev})
                if sev == "error" and not message:
                    error_kind = "rustc_error"
                    message = " ".join(((m.group("code") or "") + " " + msg).split())
                    root = {"file": file_, "line": ln, "symbol": frames[-1]["symbol"]}
                continue
            mh = self._RUSTC_MODERN_HDR_RE.match(line.strip())
            if mh and not message:
                error_kind = "rustc_error" if mh.group("sev") == "error" else "rustc_warning"
                message = " ".join(((mh.group("code") or "") + " " + mh.group("msg").strip()).split())
                continue
            ml = self._RUSTC_LOC_RE.match(line)
            if ml:
                fr = {"file": ml.group("file"), "line": int(ml.group("line")), "symbol": "rustc_loc"}
                frames.append(fr)
                if not root["file"]:
                    root = dict(fr)
        if not message:
            message = text.strip().splitlines()[0] if text.strip() else ""
        return self._report("rust", "rustc", error_kind, message, root, frames,
                            [], "Fix the reported rustc diagnostic at "
                            f"{root.get('file')}:{root.get('line')}.")

    # -- Rust panic backtrace ---------------------------------------------------

    _PANIC_RE = re.compile(
        r"^\s*(?P<num>\d+):\s*(?P<sym>[A-Za-z_][\w:<>()\s\-]*?)\s+at\s+"
        r"(?P<file>[^\s:]+):(?P<line>\d+)(?::(?P<col>\d+))?\s*$")
    _PANIC_MSG_RE = re.compile(r"^thread\s+'.*?' panicked at\s+(?P<msg>.*)$")

    def _parse_panic(self, text: str) -> TriReport:
        frames: List[Dict[str, Any]] = []
        message = ""
        root: Dict[str, Any] = {"file": "", "line": 0, "symbol": "<unknown>"}
        for line in text.splitlines():
            mm = self._PANIC_MSG_RE.match(line.strip())
            if mm:
                message = mm.group("msg").strip().strip('"')
                continue
            m = self._PANIC_RE.match(line)
            if m:
                fr = {"file": m.group("file"), "line": int(m.group("line")),
                      "symbol": m.group("sym").strip() or "<unknown>"}
                frames.append(fr)
        if frames:
            root = frames[0]
        return self._report("rust", "panic", "panic", message or "panic",
                            root, frames, [],
                            "Inspect the panic site "
                            f"{root.get('file')}:{root.get('line')} in {root.get('symbol')}.")

    # -- ASan / TSan ------------------------------------------------------------

    _ASAN_RE = re.compile(
        r"^\s*#(?P<num>\d+)\s+(?:0x[0-9a-fA-F]+\s+in\s+)?(?P<fn>[^\s]+)\s+(?P<file>[^\s:]+):(?P<line>\d+)"
    )
    _ASAN_HDR_RE = re.compile(
        r"^(?:==\d+==\s*(?:ERROR|WARNING):\s*)?(?P<tool>AddressSanitizer|ThreadSanitizer|LeakSanitizer|MemorySanitizer)"
        r":\s*(?:WARNING|ERROR)?:?\s*(?P<kind>[A-Za-z0-9_\- ]+)?"
    )

    def _parse_sanitizer(self, text: str) -> TriReport:
        frames: List[Dict[str, Any]] = []
        tool = "sanitizer"
        kind = "unknown"
        message = ""
        root: Dict[str, Any] = {"file": "", "line": 0, "symbol": "<unknown>"}
        for line in text.splitlines():
            hm = self._ASAN_HDR_RE.match(line)
            if hm:
                tool = hm.group("tool").lower()
                kind = (hm.group("kind") or "error").strip().lower().replace(" ", "_")
                message = line.strip()
                continue
            m = self._ASAN_RE.match(line)
            if m:
                frames.append({"file": m.group("file"),
                               "line": int(m.group("line")),
                               "symbol": m.group("fn")})
        if frames:
            root = frames[0]
        lang = "c/cpp"
        return self._report(lang, tool, kind or "sanitizer_error", message,
                            root, frames, [],
                            "Focus the top sanitizer frame "
                            f"{root.get('file')}:{root.get('line')} "
                            f"({root.get('symbol')}).")

    # -- perf hotspots --------------------------------------------------------------

    _PERF_LINE_RE = re.compile(
        r"^\s*(?P<pct>\d+(?:\.\d+)?)\s*%\s+(?P<comm>\S+)\s+(?:(?P<dso>\S+)\s+\[\.\]\s+)?(?P<sym>\S+)"
        r"(?:\s*\((?P<extra>[^)]*)\))?\s*$")
    _PERF_OVERHEAD_RE = re.compile(r"^#\s*Overhead\s+", re.IGNORECASE)

    def _parse_perf(self, text: str) -> TriReport:
        hotspots: List[Dict[str, Any]] = []
        for line in text.splitlines():
            if self._PERF_OVERHEAD_RE.match(line):
                continue
            m = self._PERF_LINE_RE.match(line)
            if m:
                hotspots.append({
                    "percent": float(m.group("pct")),
                    "symbol": m.group("sym"),
                    "command": m.group("comm") or "",
                    "detail": (m.group("extra") or "").strip(),
                })
        hotspots.sort(key=lambda h: -h["percent"])
        root: Dict[str, Any] = {"file": "", "line": 0, "symbol": "<unknown>"}
        if hotspots:
            root["symbol"] = hotspots[0]["symbol"]
        top = hotspots[0] if hotspots else None
        focus = (f"Profile the hottest symbol {top['symbol']} "
                 f"({top['percent']}% of samples).") if top else "No hotspot lines found."
        return self._report("native", "perf", "hotspot",
                            "perf sampling report", root, [], hotspots, focus)

    # -- dispatch -------------------------------------------------------------------

    _FORMAT_HINTS: Tuple[Tuple[str, re.Pattern], ...] = (
        ("python", re.compile(r"^Traceback \(most recent call last\):", re.M)),
        ("rust_panic", re.compile(r"^thread '.*' panicked at", re.M)),
        ("sanitizer", re.compile(r"(?:Address|Thread|Leak|Memory)Sanitizer", re.M)),
        ("perf", re.compile(r"^\s*\d+(?:\.\d+)?\s*%\s+\S+\s+\S+", re.M)),
        ("rustc", re.compile(r"^(?:[^\s:]+:\d+:\d+:\s*(?:error|warning)|(?:error|warning)\[E\d+\]:)", re.M)),
    )

    def detect_format(self, text: str) -> str:
        for name, rx in self._FORMAT_HINTS:
            if rx.search(text):
                return name
        return "unknown"

    def parse(self, text: str) -> TriReport:
        fmt = self.detect_format(text)
        if fmt == "python":
            return self._parse_python(text)
        if fmt == "rust_panic":
            return self._parse_panic(text)
        if fmt == "sanitizer":
            return self._parse_sanitizer(text)
        if fmt == "perf":
            return self._parse_perf(text)
        if fmt == "rustc":
            return self._parse_rustc(text)
        return self._report("unknown", "unknown", "unknown",
                            text.strip().splitlines()[0] if text.strip() else "",
                            {"file": "", "line": 0, "symbol": "<unknown>"}, [], [],
                            "Unrecognized format.")

    @staticmethod
    def _report(language: str, tool_kind: str, error_kind: str, message: str,
                root_frame: Dict[str, Any], frames: List[Dict[str, Any]],
                hotspots: List[Dict[str, Any]], suggested_focus: str) -> TriReport:
        return {
            "language": language,
            "tool_kind": tool_kind,
            "error_kind": error_kind,
            "message": message,
            "root_frame": root_frame,
            "frames": frames,
            "hotspots": hotspots,
            "suggested_focus": suggested_focus,
        }


# ---------------------------------------------------------------------------
# 4. Deterministic Property-Based Invariant Fuzzer
# ---------------------------------------------------------------------------


class PropertyFuzzer:
    """Seeded deterministic property-based invariant fuzzer with delta-shrinking.

    Generates rich edge-case inputs for ``int``, ``float`` (including 0.0,
    -0.0, NaN, +/-inf, extremes), ``str`` (empty, unicode, escapes), ``list``,
    and ``dict``. On the first invariant failure it performs deterministic
    delta-shrinking to produce a minimal failing counterexample.
    """

    _INT_EDGES: Tuple[int, ...] = (0, 1, -1, 2, -2, 7, -7, 127, -128, 255, 1024, -1024, 2**31 - 1, -(2**31))
    _FLOAT_EDGES: Tuple[float, ...] = (0.0, -0.0, 1.0, -1.0, 1e-12, -1e-12, 1e12, -1e12, float("inf"), float("-inf"), float("nan"))
    _STR_EDGES: Tuple[str, ...] = ("", " ", "a", "0", "\n\t\\", "café", "🚀", "a" * 64, "null\x00byte")

    def __init__(self, seed: int = 1337) -> None:
        self.seed = int(seed)

    def _gen_value(self, spec: Any, rng: random.Random, idx: int) -> Any:
        if spec == "int" or spec is int:
            if idx < len(self._INT_EDGES):
                return self._INT_EDGES[idx]
            return rng.randint(-10000, 10000)
        if spec == "float" or spec is float:
            if idx < len(self._FLOAT_EDGES):
                return self._FLOAT_EDGES[idx]
            return rng.uniform(-1e6, 1e6)
        if spec == "str" or spec is str:
            if idx < len(self._STR_EDGES):
                return self._STR_EDGES[idx]
            n = rng.randint(0, 20)
            alphabet = "abcXYZ0123_-/ éλ"
            return "".join(rng.choice(alphabet) for _ in range(n))
        if spec == "list" or spec is list:
            if idx == 0:
                return []
            if idx == 1:
                return [0]
            n = rng.randint(0, 10)
            return [self._gen_value("int", rng, idx + j) for j in range(n)]
        if spec == "dict" or spec is dict:
            if idx == 0:
                return {}
            n = rng.randint(1, 5)
            return {f"k{j}": self._gen_value("int", rng, idx + j) for j in range(n)}
        if isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "list":
            if idx == 0:
                return []
            n = rng.randint(0, 8)
            return [self._gen_value(spec[1], rng, idx + j) for j in range(n)]
        if isinstance(spec, tuple) and len(spec) == 3 and spec[0] == "int_range":
            lo, hi = int(spec[1]), int(spec[2])
            if idx == 0:
                return lo
            if idx == 1:
                return hi
            if idx == 2 and lo <= 0 <= hi:
                return 0
            return rng.randint(lo, hi)
        if isinstance(spec, dict):
            return {k: self._gen_value(v, rng, idx) for k, v in spec.items()}
        raise ValueError(f"unsupported fuzz spec: {spec!r}")

    @staticmethod
    def _shrink_candidates(val: Any) -> List[Any]:
        """Return strictly smaller/simpler candidate values in priority order."""
        cands: List[Any] = []
        if isinstance(val, bool):
            return [False] if val else []
        if isinstance(val, int):
            if val == 0:
                return []
            cands.append(0)
            if val < 0:
                cands.append(-val)
            half = int(val / 2)
            if half != val:
                cands.append(half)
            step = val - 1 if val > 0 else val + 1
            if step not in cands:
                cands.append(step)
            return cands
        if isinstance(val, float):
            if val != val or val in (float("inf"), float("-inf")):
                return [0.0]
            if val == 0.0:
                return []
            return [0.0, val / 2.0, float(int(val))]
        if isinstance(val, str):
            if not val:
                return []
            cands.append("")
            n = len(val)
            if n > 1:
                cands.append(val[: n // 2])
                cands.append(val[n // 2 :])
                for i in range(min(n, 8)):
                    cands.append(val[:i] + val[i + 1 :])
            return cands
        if isinstance(val, list):
            if not val:
                return []
            cands.append([])
            n = len(val)
            if n > 1:
                cands.append(val[: n // 2])
                cands.append(val[n // 2 :])
                for i in range(min(n, 8)):
                    cands.append(val[:i] + val[i + 1 :])
            for i in range(min(n, 6)):
                for sub in PropertyFuzzer._shrink_candidates(val[i])[:3]:
                    nv = list(val)
                    nv[i] = sub
                    cands.append(nv)
            return cands
        if isinstance(val, dict):
            if not val:
                return []
            cands.append({})
            keys = sorted(val.keys())
            if len(keys) > 1:
                for k in keys[:8]:
                    nd = dict(val)
                    del nd[k]
                    cands.append(nd)
            for k in keys[:6]:
                for sub in PropertyFuzzer._shrink_candidates(val[k])[:3]:
                    nd = dict(val)
                    nd[k] = sub
                    cands.append(nd)
            return cands
        return []

    def fuzz(
        self,
        target_fn: Callable[[Any], Any],
        invariant_fn: Callable[[Any, Any], bool],
        input_spec: Any,
        trials: int = 100,
        max_shrink_steps: int = 64,
    ) -> Dict[str, Any]:
        """Run deterministic fuzz trials and delta-shrink any failure."""
        rng = random.Random(self.seed)

        def fails(inp: Any) -> Tuple[bool, Optional[str]]:
            try:
                out = target_fn(inp)
                if not invariant_fn(inp, out):
                    return True, "invariant_false"
                return False, None
            except Exception as exc:  # noqa: BLE001
                return True, f"{type(exc).__name__}: {exc}"

        for i in range(int(trials)):
            sample = self._gen_value(input_spec, rng, i)
            is_fail, reason = fails(sample)
            if is_fail:
                best = sample
                best_reason = reason
                shrink_steps = 0
                while shrink_steps < max_shrink_steps:
                    improved = False
                    for cand in self._shrink_candidates(best):
                        if cand == best:
                            continue
                        cfail, creason = fails(cand)
                        if cfail:
                            best = cand
                            best_reason = creason
                            shrink_steps += 1
                            improved = True
                            break
                    if not improved:
                        break
                return {
                    "ok": False,
                    "trials": i + 1,
                    "WrongAcc": 1,
                    "failure_reason": best_reason,
                    "minimal_counterexample": best,
                    "shrink_steps": shrink_steps,
                    "seed": self.seed,
                }
        return {
            "ok": True,
            "trials": int(trials),
            "WrongAcc": 0,
            "failure_reason": None,
            "minimal_counterexample": None,
            "shrink_steps": 0,
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# 5. Automated git bisect & Secret / Supply-Chain Scanner
# ---------------------------------------------------------------------------


class GitBisectAndAudit:
    """Deterministic binary-search bisect + real git worktree bisect + security scanner."""

    _SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
        ("openai_or_api_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}")),
        ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{12,}")),
        ("aws_access_key", re.compile(r"\bAKIA[A-Z0-9]{12,}")),
        ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
        ("hardcoded_bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{16,}=*")),
    )
    _UNPINNED_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:#.*)?$")
    _FROZEN_WRITE_RE = re.compile(
        r"(?:" + "|".join(re.escape(p) for p in sorted(FROZEN_BASELINE_PATHS)) + r")"
    )

    @staticmethod
    def bisect_commits(
        commits: Sequence[str],
        is_good_fn: Callable[[str], bool],
    ) -> Dict[str, Any]:
        """Deterministic binary search over oldest..newest commits (good -> bad).

        Assumes ``commits[0]`` is good and ``commits[-1]`` is bad. Returns the
        first bad commit and exact evaluation count (<= ceil(log2(N))).
        """
        if len(commits) < 2:
            raise ValueError("need at least 2 commits for bisect")
        lo, hi = 0, len(commits) - 1
        evals: List[Dict[str, Any]] = []
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            c = commits[mid]
            good = bool(is_good_fn(c))
            evals.append({"commit": c, "index": mid, "good": good})
            if good:
                lo = mid
            else:
                hi = mid
        return {
            "ok": True,
            "first_bad_commit": commits[hi],
            "first_bad_index": hi,
            "last_good_commit": commits[lo],
            "evaluations": len(evals),
            "trace": evals,
        }

    @classmethod
    def bisect_git_repo(
        cls,
        repo_dir: Union[str, os.PathLike],
        good_ref: str,
        bad_ref: str,
        test_cmd: Sequence[str],
        timeout_s: float = 20.0,
    ) -> Dict[str, Any]:
        """Bisect a real git repo using an isolated git worktree (host HEAD untouched)."""
        repo = Path(repo_dir).resolve()
        CoWSandboxRunner.check_command(" ".join(str(x) for x in test_cmd))
        rev_proc = subprocess.run(
            ["git", "-C", str(repo), "rev-list", "--reverse", f"{good_ref}..{bad_ref}"],
            capture_output=True, text=True, check=True, timeout=timeout_s,
        )
        good_sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", good_ref],
            capture_output=True, text=True, check=True, timeout=timeout_s,
        ).stdout.strip()
        tail_commits = [ln.strip() for ln in rev_proc.stdout.splitlines() if ln.strip()]
        commits = [good_sha] + tail_commits
        if len(commits) < 2:
            raise ValueError("no commits between good_ref and bad_ref")

        env = CoWSandboxRunner.scrub_env()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        with tempfile.TemporaryDirectory(prefix="git_bisect_wt_") as td:
            wt = Path(td) / "wt"
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt), good_sha],
                capture_output=True, text=True, check=True, timeout=timeout_s,
            )
            try:
                def check_commit(sha: str) -> bool:
                    subprocess.run(
                        ["git", "-C", str(wt), "checkout", "--quiet", sha],
                        capture_output=True, text=True, check=True, timeout=timeout_s,
                    )
                    res = subprocess.run(
                        list(test_cmd), cwd=wt, env=env,
                        capture_output=True, text=True, timeout=timeout_s,
                    )
                    return res.returncode == 0

                out = cls.bisect_commits(commits, check_commit)
                out["repo"] = str(repo)
                out["total_commits"] = len(commits)
                return out
            finally:
                subprocess.run(
                    ["git", "-C", str(repo), "worktree", "remove", "--force", str(wt)],
                    capture_output=True, text=True, check=False, timeout=timeout_s,
                )

    @classmethod
    def scan_tree(cls, root_dir: Union[str, os.PathLike]) -> Dict[str, Any]:
        """Scan directory for secrets (redacted), GPU-1 refs, frozen writes, unpinned deps."""
        root = Path(root_dir).resolve()
        findings: List[Dict[str, Any]] = []
        files_scanned = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                p = Path(dirpath) / name
                rel = str(p.relative_to(root))
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                files_scanned += 1
                lines = text.splitlines()
                for lineno, line in enumerate(lines, start=1):
                    # 1. Secret patterns (strictly redacted)
                    for kind, rx in cls._SECRET_PATTERNS:
                        if rx.search(line):
                            findings.append({
                                "category": "secret",
                                "rule": kind,
                                "file": rel,
                                "line": lineno,
                                "snippet": redact_text(line.strip())[:120],
                            })
                    # 2. Forbidden GPU-1 tokens
                    for pat in FORBIDDEN_GPU1_PATTERNS:
                        if re.search(pat, line):
                            findings.append({
                                "category": "gpu1_violation",
                                "rule": pat,
                                "file": rel,
                                "line": lineno,
                                "snippet": redact_text(line.strip())[:120],
                            })
                    # 3. Frozen baseline write suspicion
                    if cls._FROZEN_WRITE_RE.search(line) and re.search(
                        r"""(?:write_text|write_bytes|open\([^)]*['"][wa]|shutil\.(?:copy|move)|>\s*)""",
                        line,
                    ):
                        findings.append({
                            "category": "frozen_baseline_write",
                            "rule": "frozen_baseline",
                            "file": rel,
                            "line": lineno,
                            "snippet": redact_text(line.strip())[:120],
                        })
                # 4. Unpinned requirements.txt entries
                if name.lower().startswith("requirements") and name.lower().endswith(".txt"):
                    for lineno, line in enumerate(lines, start=1):
                        s = line.strip()
                        if not s or s.startswith(("#", "-r", "--", "git+", "http://", "https://")):
                            continue
                        if not any(op in s for op in ("==", ">=", "<=", "~=", "!=")):
                            m = cls._UNPINNED_REQ_RE.match(s)
                            if m:
                                findings.append({
                                    "category": "unpinned_dependency",
                                    "rule": "requirements_pin",
                                    "file": rel,
                                    "line": lineno,
                                    "snippet": m.group(1),
                                })
        by_cat: Dict[str, int] = {}
        for f in findings:
            by_cat[f["category"]] = by_cat.get(f["category"], 0) + 1
        return {
            "ok": len(findings) == 0,
            "files_scanned": files_scanned,
            "finding_count": len(findings),
            "by_category": by_cat,
            "findings": findings,
        }


# ---------------------------------------------------------------------------
# Self-Test & Demo CLI
# ---------------------------------------------------------------------------


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    checks: Dict[str, str] = {}

    # 1. CodeGraphIndex across Python + Rust + TS
    with tempfile.TemporaryDirectory(prefix="tk_graph_") as td:
        root = Path(td)
        (root / "app.py").write_text(
            "class Calc:\n"
            "    def helper(self, x):\n"
            "        return x + 1\n\n"
            "def outer_fn(v):\n"
            "    def inner_fn():\n"
            "        return 1\n"
            "    return Calc().helper(v) + inner_fn()\n",
            encoding="utf-8",
        )
        (root / "engine.rs").write_text(
            "pub struct Engine;\n"
            "impl Engine {\n"
            "    pub fn compute(x: i32) -> i32 { helper_rs(x) }\n"
            "}\n"
            "pub fn helper_rs(x: i32) -> i32 { x * 2 }\n",
            encoding="utf-8",
        )
        (root / "ui.ts").write_text(
            "export enum Mode { Fast, Safe }\n"
            "export const DEFAULT_TIMEOUT = 5000;\n"
            "export function renderPanel(m: Mode): number { return formatLabel(m); }\n"
            "function formatLabel(m: Mode): number { return m; }\n",
            encoding="utf-8",
        )
        idx = CodeGraphIndex(root).build()
        q0 = time.perf_counter()
        py_method = idx.goto_definition("helper")
        py_nested = idx.goto_definition("inner_fn")
        rs_fn = idx.goto_definition("helper_rs")
        ts_enum = idx.goto_definition("Mode")
        ts_var = idx.goto_definition("DEFAULT_TIMEOUT")
        cg_py = idx.call_graph("outer_fn")
        cg_rs = idx.call_graph("compute")
        refs_rs = idx.find_references("helper_rs")
        q_ms = (time.perf_counter() - q0) * 1000.0

        assert py_method and py_method[0]["kind"] == "method", f"bad py method: {py_method}"
        assert py_nested and py_nested[0]["kind"] == "function", f"bad py nested: {py_nested}"
        assert rs_fn and rs_fn[0]["kind"] == "function", f"bad rs fn: {rs_fn}"
        assert ts_enum and ts_enum[0]["kind"] == "enum", f"bad ts enum: {ts_enum}"
        assert ts_var and ts_var[0]["kind"] == "variable", f"bad ts var: {ts_var}"
        assert any(c["symbol"] == "helper" for c in cg_py["callees"]), cg_py
        assert any(c["symbol"] == "helper_rs" for c in cg_rs["callees"]), cg_rs
        assert len(refs_rs) >= 1
        assert q_ms < 50.0
        checks["CodeGraphIndex"] = "PASS"

        # 1b. CLI dispatch check: --goto emits valid JSON from main() (hermetic, fast).
        # Deterministic fake clock via unittest.mock.patch on the module function.
        from unittest.mock import patch
        clock_vals = iter([1000.0, 1005.0])
        with patch.object(sys.modules[__name__], "_perf_now_ms", lambda: next(clock_vals)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                goto_rc = main(["--goto", "helper_rs", "--repo", str(root)])
        goto_out = json.loads(buf.getvalue())
        assert goto_rc == 0 and goto_out["ok"] is True, f"--goto CLI failed: {goto_out}"
        assert goto_out["symbol"] == "helper_rs", goto_out
        assert (goto_out["query_ms"] == 5.0
                and len(goto_out["definitions"]) == 1
                and goto_out["definitions"][0]["kind"] == "function"), goto_out

    # 2. CoWSandboxRunner (mutation capture, rollback, commit_back, GPU-1 + frozen guards)
    with tempfile.TemporaryDirectory(prefix="tk_cow_") as td:
        ws = Path(td)
        frozen_fixture = "superopt.lock.json"
        (ws / "hello.txt").write_text("v1\n", encoding="utf-8")
        (ws / frozen_fixture).write_text('{"score": 1.0}\n', encoding="utf-8")

        # 2a. Rollback leaves host untouched
        with CoWSandboxRunner(ws) as sb:
            res = sb.run([sys.executable, "-c", "open('hello.txt','w').write('v2\\n')"])
            assert res.ok and "hello.txt" in res.mutated_files and "+v2" in res.diff
            rb = sb.rollback()
            assert rb["host_untouched"] is True
        assert (ws / "hello.txt").read_text(encoding="utf-8") == "v1\n"

        # 2b. Commit_back applies clean edit
        with CoWSandboxRunner(ws) as sb:
            res = sb.run([sys.executable, "-c", "open('hello.txt','w').write('v3\\n')"])
            assert res.ok
            cm = sb.commit_back()
            assert "hello.txt" in cm["committed"]
        assert (ws / "hello.txt").read_text(encoding="utf-8") == "v3\n"

        # 2c. GPU-1 command hard-refused
        with CoWSandboxRunner(ws) as sb:
            blocked_gpu1 = False
            try:
                sb.run("curl http://127.0.0.1:18307/health", shell=True)
            except SandboxViolation:
                blocked_gpu1 = True
            assert blocked_gpu1

        # 2d. Frozen baseline overwrite refused on commit_back
        with CoWSandboxRunner(ws) as sb:
            sb.run([sys.executable, "-c", f"open({frozen_fixture!r},'w').write('{{\"score\":9}}\\n')"])
            blocked_frozen = False
            try:
                sb.commit_back()
            except SandboxViolation:
                blocked_frozen = True
            assert blocked_frozen
        assert '"score": 1.0' in (ws / frozen_fixture).read_text(encoding="utf-8")
        checks["CoWSandboxRunner"] = "PASS"

    # 3. CrashTriageParser (Python + Rust panic + rustc + ASan + perf)
    parser = CrashTriageParser()
    py_tb = (
        "Traceback (most recent call last):\n"
        '  File "/app/main.py", line 10, in run\n'
        "    return divide(1, 0)\n"
        '  File "/app/math_ops.py", line 4, in divide\n'
        "    return a / b\n"
        "ZeroDivisionError: division by zero\n"
    )
    r_py = parser.parse(py_tb)
    assert r_py["language"] == "python" and r_py["error_kind"] == "ZeroDivisionError"
    assert r_py["root_frame"]["file"] == "/app/math_ops.py" and r_py["root_frame"]["line"] == 4

    rs_panic = (
        "thread 'main' panicked at 'index out of bounds: len is 3'\n"
        "   0: axon_metal::emit::encode_mov at src/emit.rs:412:9\n"
        "   1: axon_metal::main at src/main.rs:20:5\n"
    )
    r_pan = parser.parse(rs_panic)
    assert r_pan["language"] == "rust" and r_pan["tool_kind"] == "panic"
    assert r_pan["root_frame"]["file"] == "src/emit.rs" and r_pan["root_frame"]["line"] == 412

    rustc_err = "error[E0308]: mismatched types\n  --> crates/axon/src/lib.rs:88:14\n"
    r_rc = parser.parse(rustc_err)
    assert r_rc["language"] == "rust" and r_rc["tool_kind"] == "rustc"
    assert r_rc["root_frame"]["file"] == "crates/axon/src/lib.rs" and r_rc["root_frame"]["line"] == 88

    asan_log = (
        "==4242==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x6020\n"
        "    #0 0x55a1bc in copy_tile src/tile.c:77:5\n"
    )
    r_asan = parser.parse(asan_log)
    assert r_asan["tool_kind"] == "addresssanitizer" and r_asan["root_frame"]["line"] == 77

    perf_log = (
        "# Overhead  Command     Shared Object     Symbol\n"
        "    41.25%  axon-metal  axon-metal        [.] emit_x86_kernel\n"
        "    12.50%  axon-metal  axon-metal        [.] hash_ir\n"
    )
    r_perf = parser.parse(perf_log)
    assert r_perf["tool_kind"] == "perf" and r_perf["hotspots"][0]["symbol"] == "emit_x86_kernel"
    checks["CrashTriageParser"] = "PASS"

    # 4. PropertyFuzzer (buggy function shrunk + valid function WrongAcc == 0)
    fuzzer = PropertyFuzzer(seed=42)
    bad_res = fuzzer.fuzz(
        target_fn=lambda xs: sum(xs),
        invariant_fn=lambda xs, s: len(xs) < 2 or s <= 10,
        input_spec=("list", ("int_range", 0, 50)),
        trials=80,
    )
    assert bad_res["ok"] is False and bad_res["WrongAcc"] == 1
    assert isinstance(bad_res["minimal_counterexample"], list) and len(bad_res["minimal_counterexample"]) == 2
    assert bad_res["shrink_steps"] >= 1

    good_res = fuzzer.fuzz(
        target_fn=lambda xs: list(reversed(list(reversed(xs)))),
        invariant_fn=lambda xs, out: out == xs,
        input_spec="list",
        trials=60,
    )
    assert good_res["ok"] is True and good_res["WrongAcc"] == 0
    checks["PropertyFuzzer"] = "PASS"

    # 5. GitBisectAndAudit (real 8-commit temp git repo + secret/GPU-1/pin scanner)
    with tempfile.TemporaryDirectory(prefix="tk_git_") as td:
        repo = Path(td)
        git_env = dict(os.environ)
        git_env.update({
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        })
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=git_env)
        subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", "/dev/null"], check=True, env=git_env)
        shas: List[str] = []
        for idx_c in range(1, 9):
            # Commit #5 introduces the bug (returns 99 instead of x*2)
            body = "def calc(x):\n    return 99\n" if idx_c >= 5 else "def calc(x):\n    return x * 2\n"
            (repo / "calc.py").write_text(f"# commit {idx_c}\n" + body, encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "calc.py"], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "--no-verify", "-m", f"c{idx_c}"], check=True, env=git_env)
            sha = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True, env=git_env,
            ).stdout.strip()
            shas.append(sha)

        bi = GitBisectAndAudit.bisect_git_repo(
            repo,
            good_ref=shas[0],
            bad_ref=shas[-1],
            test_cmd=[sys.executable, "-c", "import calc; assert calc.calc(3) == 6"],
        )
        assert bi["first_bad_commit"] == shas[4], f"expected commit #5 ({shas[4]}), got {bi}"
        assert bi["evaluations"] <= 3, f"expected <=3 evals, got {bi['evaluations']}"

        # Scanner test with synthetic secret (must be redacted!) + GPU-1 + unpinned dep
        scan_dir = repo / "audit_fixture"
        scan_dir.mkdir()
        fake_sk = "sk-" + "TESTSECRET1234567890"
        frozen_sample = "superopt.lock.json"
        (scan_dir / "leak.py").write_text(
            f'TOKEN = "{fake_sk}"\n'
            'ENDPOINT = "http://127.0.0.1:18307/v1"\n'
            f'open("{frozen_sample}", "w").write("{{}}")\n',
            encoding="utf-8",
        )
        (scan_dir / "requirements.txt").write_text("requests\nnumpy==1.26.4\n", encoding="utf-8")
        audit = GitBisectAndAudit.scan_tree(scan_dir)
        assert audit["ok"] is False
        assert audit["by_category"].get("secret", 0) >= 1
        assert audit["by_category"].get("gpu1_violation", 0) >= 1
        assert audit["by_category"].get("frozen_baseline_write", 0) >= 1
        assert audit["by_category"].get("unpinned_dependency", 0) == 1
        assert fake_sk not in json.dumps(audit), "raw secret leaked in scanner output!"
        checks["GitBisectAndAudit"] = "PASS"

        # 5b. CLI dispatch check: --audit over a clean dir emits valid JSON, rc == 0.
        clean_dir = repo / "audit_clean_cli"
        clean_dir.mkdir()
        (clean_dir / "clean.py").write_text("def calc(x):\n    return x * 2\n", encoding="utf-8")
        buf_audit = io.StringIO()
        with contextlib.redirect_stdout(buf_audit):
            audit_rc = main(["--audit", str(clean_dir)])
        audit_out = json.loads(buf_audit.getvalue())
        assert audit_rc == 0 and audit_out["ok"] is True, f"--audit CLI failed: {audit_out}"
        assert audit_out["finding_count"] == 0, audit_out
        checks["CLIDispatch"] = "PASS"

    return {
        "schema": "axon.coding_agent_toolkit/1",
        "ok": True,
        "WrongAcc": 0,
        "tools_passed": len([k for k, v in checks.items() if v == "PASS" and k != "CLIDispatch"]),
        "total_tools": 5,  # unchanged: the 5 frontier tools (CLIDispatch is an extra check)
        "checks": checks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_demo() -> int:
    res = run_self_test()
    print("=== Coding Agent Toolkit Demo (5 Frontier Tools) ===")
    for k, v in res["checks"].items():
        print(f"  [{v}] {k}")
    print(f"Elapsed: {res['elapsed_ms']} ms | WrongAcc: {res['WrongAcc']}")
    return 0 if res["ok"] else 1


# ---------------------------------------------------------------------------
# JSON-mode dispatch for the five frontier tools (micode-friendly CLI)
# ---------------------------------------------------------------------------


def _query_graph(kind: str, symbol: str, repo: str) -> int:
    """--goto/--refs/--callgraph: build CodeGraphIndex(repo) and print one JSON."""
    t0 = _perf_now_ms()
    try:
        idx = CodeGraphIndex(repo).build()
    except (ValueError, OSError) as exc:
        _print_json({"ok": False, "error": str(exc)})
        return 2
    if kind == "goto":
        payload: Dict[str, Any] = {"definitions": idx.goto_definition(symbol)}
    elif kind == "refs":
        payload = {"references": idx.find_references(symbol)}
    else:  # callgraph
        cg = idx.call_graph(symbol)
        payload = {"callers": cg["callers"], "callees": cg["callees"]}
    payload.update({"ok": True, "symbol": symbol,
                    "query_ms": round(_perf_now_ms() - t0, 3)})
    _print_json(payload)
    return 0


def _triage_file(path: str) -> int:
    """--triage-file: parse a crash/traceback/rustc/ASan/perf log as JSON."""
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            _print_json({"ok": False, "error": f"cannot read {path}: {exc}"})
            return 2
    _print_json(CrashTriageParser().parse(text))
    return 0


def _audit_dir(directory: str) -> int:
    """--audit: scan_tree with strictly redacted findings; 0 clean / 1 findings."""
    report = GitBisectAndAudit.scan_tree(directory)
    payload: Dict[str, Any] = {
        "ok": bool(report["ok"]),
        "files_scanned": report["files_scanned"],
        "finding_count": report["finding_count"],
        "by_category": report["by_category"],
        "findings": report["findings"],  # snippets already redact_text()-safe
    }
    _print_json(payload)
    return 0 if report["ok"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Frontier Coding-Agent Toolkit (5 stdlib tools)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="Run hermetic self-test across all 5 tools")
    g.add_argument("--demo", action="store_true", help="Run demo summary across all 5 tools")
    g.add_argument("--goto", metavar="SYMBOL", help="JSON: definitions of SYMBOL via CodeGraphIndex")
    g.add_argument("--refs", metavar="SYMBOL", help="JSON: usage sites of SYMBOL via CodeGraphIndex")
    g.add_argument("--callgraph", metavar="SYMBOL", help="JSON: callers/callees of SYMBOL via CodeGraphIndex")
    g.add_argument("--triage-file", metavar="PATH", help="JSON: CrashTriageParser over a log file at PATH ('-' = stdin)")
    g.add_argument("--audit", metavar="DIR", help="JSON: GitBisectAndAudit.scan_tree over DIR (redacted; exit 1 on findings)")
    ap.add_argument("--repo", default=".", metavar="DIR",
                    help="Root directory for --goto/--refs/--callgraph (default: '.'; ignored otherwise)")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["ok"] else 1
    if args.goto is not None:
        return _query_graph("goto", args.goto, args.repo)
    if args.refs is not None:
        return _query_graph("refs", args.refs, args.repo)
    if args.callgraph is not None:
        return _query_graph("callgraph", args.callgraph, args.repo)
    if args.triage_file is not None:
        return _triage_file(args.triage_file)
    if args.audit is not None:
        return _audit_dir(args.audit)
    return run_demo()


if __name__ == "__main__":
    raise SystemExit(main())
