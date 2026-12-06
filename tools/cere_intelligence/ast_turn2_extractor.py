"""AST / structural Turn-2 diagnostics extractor and precision tool router.

This module is pure Python standard library. Every timestamp it emits is
Eastern Time (``America/New_York``), formatted as ``%Y-%m-%d %H:%M:%S %Z``.

Public surface:
    extract_python_ast_diagnostics(code)       -> dict of Python AST findings
    extract_rust_structural_diagnostics(code)  -> dict of Rust heuristic findings
    select_top_precision_tools(track, code, traceback, available_tools, max_tools=2)
"""

from __future__ import annotations

import ast
import datetime as _dt
import re
from typing import Any
from zoneinfo import ZoneInfo

__all__ = [
    "extract_python_ast_diagnostics",
    "extract_rust_structural_diagnostics",
    "select_top_precision_tools",
]

ET_ZONE = ZoneInfo("America/New_York")
_ET_FMT = "%Y-%m-%d %H:%M:%S %Z"


def now_et() -> _dt.datetime:
    """Return the current timezone-aware Eastern Time datetime."""
    return _dt.datetime.now(tz=ET_ZONE)


def format_et(ts: _dt.datetime | None = None) -> str:
    """Format a datetime as an Eastern Time wall-clock string."""
    cur = ts.astimezone(ET_ZONE) if (ts is not None and ts.tzinfo is not None) else (ts or now_et())
    return cur.strftime(_ET_FMT)


# ---------------------------------------------------------------------------
# Python AST diagnostics
# ---------------------------------------------------------------------------

_LOCK_METHODS = frozenset({"acquire", "release", "acquire_read", "acquire_write", "wait", "notify", "notify_all"})
_LOCK_TYPES = frozenset({"Lock", "RLock", "Semaphore", "BoundedSemaphore", "Condition", "Mutex", "Semaphore"})
_LOCK_FACTORY_METHODS = frozenset({"threading", "multiprocessing", "concurrent"})
_SINK_NAMES = frozenset(
    {
        "execute",
        "executemany",
        "executescript",
        "system",
        "popen",
        "Popen",
        "run",
        "check_output",
        "check_call",
        "eval",
        "exec",
        "open",
        "join",
    }
)
_GRAPH_KEYWORDS = (
    "adj",
    "graph",
    "visited",
    "dfs",
    "bfs",
    "tarjan",
    "scc",
    "bellman",
    "queue",
    "deque",
    "heapq",
    "cycle",
)
_BINOP_WORDS = {
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}
_SHIFT_DIV_BINOPS = {ast.LShift, ast.RShift, ast.Div, ast.FloorDiv, ast.Mod}
_SHIFT_DIV_AUGOPS = {
    ast.LShift: "<<=",
    ast.RShift: ">>=",
    ast.Div: "/=",
    ast.FloorDiv: "//=",
    ast.Mod: "%=",
}


def _node_line(node: ast.AST) -> int:
    return int(getattr(node, "lineno", 0) or 0)


def _call_name(node: ast.AST) -> str:
    """Return a dotted best-effort name for a call target."""
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _last_attr(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _is_lock_expr(node: ast.AST) -> tuple[bool, str]:
    """True when the expression names a lock type / lock method / lock factory."""
    if isinstance(node, ast.Attribute):
        attr = node.attr
        base = _call_name(node.value)
        if attr in _LOCK_METHODS:
            return True, attr
        if attr in _LOCK_TYPES:
            return True, attr
        if base.split(".")[0] in _LOCK_FACTORY_METHODS and attr in ("Lock", "RLock", "Semaphore", "Condition"):
            return True, attr
        return False, attr
    if isinstance(node, ast.Name):
        if node.id in _LOCK_TYPES:
            return True, node.id
    return False, _last_attr(node)


def _joinedstr_contains(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.JoinedStr):
            return True
    return False


def _percent_format(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.BinOp)
            and isinstance(sub.op, ast.Mod)
            and isinstance(sub.left, ast.Constant)
            and isinstance(sub.left.value, str)
        ):
            return True
    return False


def _dot_format(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call) and _last_attr(n.func) == "format" for n in ast.walk(node)
    )


def _str_concat(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
            sides = (sub.left, sub.right)
            if any(
                (isinstance(s, ast.Constant) and isinstance(s.value, str)) or isinstance(s, ast.JoinedStr)
                for s in sides
            ):
                return True
    return False


def _is_dynamic_sink_arg(node: ast.AST) -> bool:
    """A sink argument is "dynamic" when it is built by string machinery, not a literal."""
    if isinstance(node, ast.Constant):
        return False
    return _joinedstr_contains(node) or _percent_format(node) or _dot_format(node) or _str_concat(node)


def _subscript_flags(node: ast.Subscript) -> tuple[bool, bool]:
    """Return (has_negative_index, has_len_boundary) for a subscript slice."""
    negative = False
    len_bound = False
    sl = node.slice
    parts: list[ast.expr] = []
    if isinstance(sl, ast.Slice):
        parts = [p for p in (sl.lower, sl.upper, sl.step) if p is not None]
    elif isinstance(sl, ast.Tuple):
        for elt in sl.elts:
            if isinstance(elt, ast.Slice):
                parts.extend(p for p in (elt.lower, elt.upper, elt.step) if p is not None)
            else:
                parts.append(elt)
    else:
        parts = [sl]
    def _literal_negative(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value < 0

    for p in parts:
        for sub in ast.walk(p):
            if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub):
                negative = True
            if isinstance(sub, ast.Constant) and _literal_negative(sub.value):
                negative = True
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub):
                right = sub.right
                if isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                    negative = True  # `items[i - 1]` reaches the final elements
            if isinstance(sub, ast.Call) and _last_attr(sub.func) == "len":
                len_bound = True
    return negative, len_bound


class _PythonWalker:
    """Statement-level walker carrying a lock-nesting depth and name registry."""

    def __init__(self) -> None:
        self.lock_calls: list[dict[str, Any]] = []
        self.signals: set[str] = set()
        self._seen: set[tuple[int, str, str]] = set()
        self._lock_names: set[str] = set()

    # -- helpers ---------------------------------------------------------
    def _record(self, entry: tuple[int, str, str], finding: dict[str, Any], signal: str) -> None:
        if entry in self._seen:
            return
        self._seen.add(entry)
        self.lock_calls.append(finding)
        self.signals.add(signal)

    def _is_lock_target(self, target: ast.expr) -> tuple[bool, str, str]:
        """Return (is_lock, dotted_name, attribute) for a lock call/context target."""
        name = _call_name(target)
        low = name.lower()
        if any(k in low for k in ("lock", "mutex", "semaphore", "condition", "rlock")):
            return True, name, _last_attr(target)
        if name in self._lock_names:
            return True, name, _last_attr(target)
        base = name.split(".")[0]
        if base in ("threading", "multiprocessing", "asyncio", "concurrent"):
            return True, name, _last_attr(target)
        is_lock, attr = _is_lock_expr(target)
        return is_lock, name, attr

    def _record_lock_exprs(self, expr: ast.expr | None, depth: int, owner: ast.stmt) -> None:
        if expr is None:
            return
        for sub in ast.walk(expr):
            if not isinstance(sub, ast.Call):
                continue
            ok, name, attr = self._is_lock_target(sub.func)
            if not ok:
                continue
            if attr in _LOCK_TYPES:
                kind = "constructor"
            elif attr in ("acquire",):
                kind = "acquire"
            elif attr in ("release",):
                kind = "release"
            else:
                kind = "call"
            lineno = _node_line(sub) or _node_line(owner)
            nested = kind == "acquire" and depth >= 1
            self._record(
                (lineno, kind, name or attr),
                {
                    "kind": kind,
                    "target": name or attr or "lock",
                    "lineno": lineno,
                    "nested_lock": nested,
                },
                "lock_call",
            )
            self.signals.add("lock_call")
            if kind == "acquire":
                self.signals.add("lock_acquire")
            if nested:
                self.signals.add("nested_lock_acquisition")

    def _register_lock_names(self, stmts: list[ast.stmt]) -> None:
        for st in stmts:
            for node in ast.walk(st):
                if isinstance(node, ast.Call):
                    ok, name, attr = self._is_lock_target(node.func)
                    if ok and attr in _LOCK_TYPES and isinstance(node.func, (ast.Name, ast.Attribute)):
                        if name:
                            self._lock_names.add(name)

    # -- traversal -------------------------------------------------------
    def run(self, tree: ast.AST) -> None:
        body = list(getattr(tree, "body", []) or [])
        self._register_lock_names(body)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._register_lock_names(list(getattr(node, "body", []) or []))
        self._scan(body, 0)

    def _scan(self, stmts: list[ast.stmt], depth: int) -> None:
        for st in stmts:
            self._stmt(st, depth)

    def _stmt(self, st: ast.stmt, depth: int) -> None:
        if isinstance(st, (ast.With, ast.AsyncWith)):
            nested = depth
            for item in st.items:
                ctx = item.context_expr
                ok, name, attr = self._is_lock_target(ctx)
                if not ok:
                    continue
                lineno = _node_line(item.context_expr) or _node_line(st)
                self._record(
                    (lineno, "context_manager", name or attr or "with"),
                    {
                        "kind": "context_manager",
                        "target": name or attr or "with",
                        "lineno": lineno,
                        "nested_lock": nested >= 1,
                        "snippet": f"with {name or attr or '<expr>'}",
                    },
                    "with_lock_context_manager",
                )
                self.signals.add("with_lock_context_manager")
                nested += 1
                if nested > 1:
                    self.signals.add("nested_lock_acquisition")
            self._scan(list(st.body), nested)
            return
        if isinstance(st, ast.Assign):
            ok, name, attr = self._is_lock_target(st.value)
            if ok and attr in _LOCK_TYPES:
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        self._lock_names.add(tgt.id)
            self._record_lock_exprs(st.value, depth, st)
            return
        if isinstance(st, (ast.For, ast.AsyncFor)):
            self._record_lock_exprs(st.iter, depth, st)
            self._scan(list(st.body) + list(st.orelse), depth)
            return
        if isinstance(st, ast.While):
            self._record_lock_exprs(st.test, depth, st)
            self._scan(list(st.body) + list(st.orelse), depth)
            return
        if isinstance(st, (ast.If, ast.Try)):
            self._scan(list(getattr(st, "body", []) or []), depth)
            self._scan(list(getattr(st, "orelse", []) or []), depth)
            self._scan(list(getattr(st, "finalbody", []) or []), depth)
            for handler in getattr(st, "handlers", []) or []:
                self._scan(list(handler.body), depth)
            return
        if isinstance(st, (ast.Expr, ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign)):
            value = getattr(st, "value", None)
            self._record_lock_exprs(value, depth, st)
            return
        for attr in ("body", "orelse", "finalbody"):
            blk = getattr(st, attr, None)
            if isinstance(blk, list) and blk and all(isinstance(x, ast.stmt) for x in blk):
                self._scan(list(blk), depth)


def _collect_python(tree: ast.AST) -> dict[str, Any]:
    lock_calls: list[dict[str, Any]] = []
    loop_ranges_and_indices: list[dict[str, Any]] = []
    integer_shifts_and_divisions: list[dict[str, Any]] = []
    bare_excepts: list[dict[str, Any]] = []
    string_formatting_sinks: list[dict[str, Any]] = []
    recursion_and_graph_patterns: list[dict[str, Any]] = []
    signals: set[str] = set()

    walker = _PythonWalker()
    walker.run(tree)
    lock_calls.extend(walker.lock_calls)
    signals |= walker.signals

    # --- loops, ranges and subscript indices ------------------------------
    seen_loop: set[tuple[int, str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            rng = _range_args(node.iter)
            kind = "for_in_range" if rng else "for_loop"
            key = (_node_line(node), kind, _describe(node.iter))
            if key not in seen_loop:
                seen_loop.add(key)
                info: dict[str, Any] = {
                    "kind": kind,
                    "lineno": _node_line(node),
                    "iter": _call_name(node.iter) or _describe(node.iter),
                }
                if rng:
                    info["range_args"] = rng
                loop_ranges_and_indices.append(info)
                signals.add("for_in_range" if rng else "for_loop")
        elif isinstance(node, ast.While):
            key = (_node_line(node), "while_loop", _describe(node.test))
            if key not in seen_loop:
                seen_loop.add(key)
                loop_ranges_and_indices.append(
                    {"kind": "while_loop", "lineno": _node_line(node), "test": _describe(node.test)}
                )
                signals.add("while_loop")
        elif isinstance(node, ast.Subscript):
            negative, len_bound = _subscript_flags(node)
            loop_ranges_and_indices.append(
                {
                    "kind": "subscript",
                    "lineno": _node_line(node),
                    "target": _call_name(node.value) or _describe(node.value),
                    "index": _describe(node.slice),
                    "negative_index": negative,
                    "len_boundary": len_bound,
                }
            )
            signals.add("subscript_indexing")
            if negative:
                signals.add("negative_index")
            if len_bound:
                signals.add("len_boundary_index")

    # --- shifts and divisions --------------------------------------------
    seen_op: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        op_word = None
        kind = None
        extra: dict[str, Any] = {}
        if isinstance(node, ast.BinOp) and type(node.op) in _SHIFT_DIV_BINOPS:
            op_word = _BINOP_WORDS[type(node.op)]
            kind = "binop"
            extra = {"left": _describe(node.left), "right": _describe(node.right)}
        elif isinstance(node, ast.AugAssign) and type(node.op) in _SHIFT_DIV_AUGOPS:
            op_word = _SHIFT_DIV_AUGOPS[type(node.op)]
            kind = "augassign"
            extra = {"target": _describe(node.target), "value": _describe(node.value)}
        if op_word is None:
            continue
        key = (_node_line(node), op_word)
        if key in seen_op:
            continue
        seen_op.add(key)
        integer_shifts_and_divisions.append(
            {"kind": kind, "lineno": _node_line(node), "op": op_word, **extra}
        )
        signals.add("integer_shift_or_division")

    # --- bare / broad excepts --------------------------------------------
    seen_exc: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            kind, detail = "bare_except", "except:"
            tag = "bare_except"
        else:
            name = _call_name(node.type)
            last = _last_attr(node.type)
            if last in ("Exception", "BaseException") or name in ("Exception", "BaseException"):
                kind, detail = "broad_except", f"except {name or last}:"
                tag = "broad_except"
            else:
                continue
        key = (_node_line(node), kind)
        if key in seen_exc:
            continue
        seen_exc.add(key)
        bare_excepts.append({"kind": kind, "lineno": _node_line(node), "detail": detail})
        signals.add(tag)

    # --- string formatting flowing into sinks ----------------------------
    seen_sink: set[tuple[int, str, int]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _call_name(node.func)
        attr = _last_attr(node.func)
        if attr not in _SINK_NAMES:
            continue
        if attr == "join" and not ("path.join" in dotted or dotted.startswith("os.path")):
            continue
        for idx, arg in enumerate(list(node.args) + [kw.value for kw in node.keywords]):
            if not _is_dynamic_sink_arg(arg):
                continue
            key = (_node_line(node), dotted or attr, idx)
            if key in seen_sink:
                continue
            seen_sink.add(key)
            string_formatting_sinks.append(
                {
                    "kind": "formatted_sink_argument",
                    "lineno": _node_line(node),
                    "sink": dotted or attr,
                    "arg_position": idx,
                    "mechanism": _formatting_mechanism(arg),
                    "detail": _describe(arg)[:200],
                }
            )
            signals.add("string_formatting_sink")

    # --- recursion and graph patterns ------------------------------------
    seen_rec: set[tuple[int, str, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        self_name = node.name
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                callee = _call_name(sub.func)
                if callee and callee.split(".")[-1] == self_name:
                    key = (_node_line(sub), "self_recursion", self_name)
                    if key in seen_rec:
                        continue
                    seen_rec.add(key)
                    recursion_and_graph_patterns.append(
                        {
                            "kind": "self_recursion",
                            "lineno": _node_line(sub),
                            "function": self_name,
                            "detail": f"{self_name}() calls itself",
                        }
                    )
                    signals.add("direct_self_recursion")
        body_text = _describe(node)
        hits = sorted({kw for kw in _GRAPH_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", body_text)})
        if hits:
            key = (_node_line(node), "graph_pattern", self_name)
            if key in seen_rec:
                continue
            seen_rec.add(key)
            recursion_and_graph_patterns.append(
                {
                    "kind": "graph_pattern",
                    "lineno": _node_line(node),
                    "function": self_name,
                    "keywords": hits,
                    "detail": ",".join(hits),
                }
            )
            for kw in hits:
                signals.add(f"graph_pattern:{kw}")

    findings = {
        "lock_calls": lock_calls,
        "loop_ranges_and_indices": loop_ranges_and_indices,
        "integer_shifts_and_divisions": integer_shifts_and_divisions,
        "bare_excepts": bare_excepts,
        "string_formatting_sinks": string_formatting_sinks,
        "recursion_and_graph_patterns": recursion_and_graph_patterns,
    }
    counts = {key: len(items) for key, items in findings.items()}
    signal_counts: dict[str, int] = {}
    for tag in signals:
        signal_counts[tag] = _signal_occurrences(tag, findings)

    return {
        "language": "python",
        "parse_ok": True,
        **findings,
        "signals": sorted(signals),
        "signal_counts": signal_counts,
        "counts": counts,
        "extracted_at_et": format_et(),
    }


def _signal_occurrences(tag: str, findings: dict[str, list[dict[str, Any]]]) -> int:
    base, _, suffix = tag.partition(":")
    bucket = {
        "lock_call": "lock_calls",
        "lock_acquire": "lock_calls",
        "nested_lock_acquisition": "lock_calls",
        "with_lock_context_manager": "lock_calls",
        "for_in_range": "loop_ranges_and_indices",
        "for_loop": "loop_ranges_and_indices",
        "while_loop": "loop_ranges_and_indices",
        "subscript_indexing": "loop_ranges_and_indices",
        "negative_index": "loop_ranges_and_indices",
        "len_boundary_index": "loop_ranges_and_indices",
        "integer_shift_or_division": "integer_shifts_and_divisions",
        "bare_except": "bare_excepts",
        "broad_except": "bare_excepts",
        "string_formatting_sink": "string_formatting_sinks",
        "direct_self_recursion": "recursion_and_graph_patterns",
        "graph_pattern": "recursion_and_graph_patterns",
    }.get(base)
    if bucket is None:
        return 0
    items = findings.get(bucket, [])
    if base == "lock_call":
        return len(items)
    if base == "lock_acquire":
        return sum(1 for it in items if it.get("kind") == "acquire")
    if base == "nested_lock_acquisition":
        return sum(1 for it in items if it.get("nested_lock") is True)
    if base == "with_lock_context_manager":
        return sum(1 for it in items if it.get("kind") == "context_manager")
    if base == "for_in_range":
        return sum(1 for it in items if it.get("kind") == "for_in_range")
    if base == "for_loop":
        return sum(1 for it in items if str(it.get("kind", "")).startswith("for"))
    if base == "while_loop":
        return sum(1 for it in items if it.get("kind") == "while_loop")
    if base == "subscript_indexing":
        return sum(1 for it in items if it.get("kind") == "subscript")
    if base == "negative_index":
        return sum(1 for it in items if it.get("negative_index"))
    if base == "len_boundary_index":
        return sum(1 for it in items if it.get("len_boundary"))
    if base == "bare_except":
        return sum(1 for it in items if it.get("kind") == "bare_except")
    if base == "broad_except":
        return sum(1 for it in items if it.get("kind") == "broad_except")
    if base == "string_formatting_sink":
        return len(items)
    if base == "direct_self_recursion":
        return sum(1 for it in items if it.get("kind") == "self_recursion")
    if base == "graph_pattern":
        return sum(1 for it in items if it.get("kind") == "graph_pattern" and suffix in (it.get("keywords") or []))
    return len(items)


def _is_range_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and _last_attr(node.func) == "range"


def _range_args(node: ast.expr) -> list[Any]:
    if not _is_range_call(node):
        return []
    out: list[Any] = []
    for arg in node.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
            out.append(arg.value)
        else:
            out.append(_describe(arg))
    return out


def _describe(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - defensive
        return type(node).__name__


def _formatting_mechanism(arg: ast.expr) -> str:
    if _joinedstr_contains(arg):
        return "f-string"
    if _percent_format(arg):
        return "percent_format"
    if _dot_format(arg):
        return "str.format"
    if _str_concat(arg):
        return "string_concat"
    return "dynamic_expression"


def extract_python_ast_diagnostics(code: str) -> dict[str, Any]:
    """Parse Python source and return structured AST diagnostics (never raises)."""
    text = code if isinstance(code, str) else str(code or "")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {
            "language": "python",
            "parse_ok": False,
            "syntax_error": {"lineno": exc.lineno, "msg": exc.msg},
            "lock_calls": [],
            "loop_ranges_and_indices": [],
            "integer_shifts_and_divisions": [],
            "bare_excepts": [],
            "string_formatting_sinks": [],
            "recursion_and_graph_patterns": [],
            "signals": [],
            "signal_counts": {},
            "counts": {
                "lock_calls": 0,
                "loop_ranges_and_indices": 0,
                "integer_shifts_and_divisions": 0,
                "bare_excepts": 0,
                "string_formatting_sinks": 0,
                "recursion_and_graph_patterns": 0,
            },
            "extracted_at_et": format_et(),
        }
    return _collect_python(tree)


# ---------------------------------------------------------------------------
# Rust structural diagnostics (heuristic; standard library only)
# ---------------------------------------------------------------------------

_RE_UNSAFE_BLOCK = re.compile(r"\bunsafe\s*\{")
_RE_UNSAFE_FN = re.compile(r"\bunsafe\s+fn\b")
_RE_RAW_POINTER = re.compile(r"\*(?:const|mut)\b")
_RE_UNWRAP = re.compile(r"\.unwrap\s*\(\s*\)|\.expect\s*\(|\.unwrap_unchecked\s*\(\s*\)")
_IDENT_TAIL = frozenset(")]}")


_VALUE_START = frozenset('([{*&!"')
NEWLINE = chr(10)
_OPERATOR_BEFORE = "=([{,;+-*/%<>~&|!?:^"
_KEYWORDS = frozenset(
    {
        "as", "in", "is", "if", "else", "return", "match", "let", "mut", "ref", "pub",
        "fn", "struct", "enum", "impl", "trait", "type", "use", "where", "for", "while",
        "loop", "break", "continue", "move", "static", "const", "crate", "self", "super",
        "unsafe", "async", "await", "dyn", "box", "mod", "Some", "None", "Ok", "Err",
        "true", "false",
    }
)


def _last_token(text: str) -> str:
    """Final identifier or single closing-bracket character of a code prefix."""
    text = text.rstrip()
    if not text:
        return ""
    if text[-1] in ")]}>":
        return text[-1]
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", text)
    return m.group(1) if m else text[-1]


def _looks_like_type_list(body: str) -> bool:
    """Heuristic: does a `<...>` body hold type arguments rather than an expression?"""
    body = body.strip()
    if not body:
        return False
    if re.search(r"[+*/%]|<<|>>|&&|\|\|", body):
        return False
    for part in body.split(","):
        part = part.strip()
        if not part:
            continue
        head = part.split()[0]
        head = head.split("'")[0].split("&")[-1]
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", head) or head in _KEYWORDS:
            return False
    return True


def _opens_generic(probe: str, pos: int, width: int) -> bool:
    """True when a `<` / `<<` at pos opens a generic type-argument list.

    A generic opener follows a path segment and is followed by type-ish text that
    closes on the same line. A shift operator follows a value operand and is
    followed by another value expression (digit, unary sign, parenthesised value).
    """
    head = probe[:pos].rstrip()
    tail = probe[pos + width :].lstrip()
    if not head or not tail:
        return False
    last = head[-1]
    first = tail[0]
    if last in _OPERATOR_BEFORE:
        return False  # operator context: a shift, not a generic opener
    token = _last_token(head)
    if token in _KEYWORDS:
        return False
    if not (last.isalnum() or last in "_)>]"):
        return False
    if width == 2 and (first.isdigit() or first in _VALUE_START or first in "-!"):
        return False  # shift right-hand operand
    if width == 1 and not (first.isalpha() or first in '_("&*'):
        return False
    close = probe.find(">", pos + width)
    if close < 0 or NEWLINE in probe[pos + width : close]:
        return False
    head_char = probe[pos - 1 : pos]
    if head_char == ":" or probe[pos - 2 : pos] == "::":
        return True  # turbofish, e.g. foo::<T>()
    return _looks_like_type_list(probe[pos + width : close])


_ARITH_OPS_2 = ("<<", ">>", "+=", "-=", "*=", "/=", "%=")
_ARITH_OPS_1 = ("+", "-", "*", "/", "%")
_RE_LOCK = re.compile(
    r"\b(?:RefCell|Mutex|RwLock|Cell)\b|\.borrow_mut\s*\(|\.lock\s*\(\s*\)|\bArc\s*<\s*Mutex"
)
_RE_BRACKET_INDEX = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\]\[\]]*)\]")
_RE_BYTE_SLICE = re.compile(r"&\s*[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[^\]]*\.\.[^\]]*\]")
_ARITH_SAFE_HINT = re.compile(r"checked_|saturating_|overflowing_|wrapping_")
_CONTROL_PREFIX = re.compile(r"^\s*(?:if|while|match|for|assert|debug_assert|return|let)\b")
# A Rust char literal: exactly one character (or one escape) between single quotes.
_RUST_CHAR_LITERAL_RE = re.compile(
    r"'([^'\\\n]|\\(?:[nrt0'\"\\]|x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}))'"
)


def _strip_rust_noise(code: str) -> str:
    """Blank out Rust line comments, block comments and string literals.

    Replaced characters become spaces so column and line positions are preserved
    for accurate line numbers while comments/strings cannot trigger findings.
    """
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 0
            while i < n:
                if code[i] == "/" and i + 1 < n and code[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                    continue
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                    if depth == 0:
                        break
                    continue
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue
        if ch == 'r' and _raw_string_start(code, i) is not None:
            end = _raw_string_end(code, i)
            while i < end:
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue
        if ch == '"':
            quote = '"'
            out.append(" ")
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if code[i] == quote:
                    out.append(" ")
                    i += 1
                    break
                if code[i] == "\n":
                    # unterminated literal on this line; stop blanking here
                    break
                out.append(" ")
                i += 1
            continue
        if ch == "'":
            # A Rust char literal is blanked out. A lifetime ('a, 'static, '_) or a loop
            # label ('outer:) is *not* a string opener: it stays verbatim, otherwise the
            # quote scan would swallow the rest of the line and hide real findings.
            m = _RUST_CHAR_LITERAL_RE.match(code, i)
            if m:
                out.append(" " * (m.end() - i))
                i = m.end()
                continue
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _raw_string_start(code: str, i: int) -> int | None:
    """Return the number of '#' in a raw string opener at i, or None."""
    if code[i] != "r":
        return None
    j = i + 1
    hashes = 0
    while j < len(code) and code[j] == "#":
        hashes += 1
        j += 1
    if j < len(code) and code[j] == '"':
        return hashes
    return None


def _raw_string_end(code: str, i: int) -> int:
    hashes = _raw_string_start(code, i) or 0
    opener = "r" + "#" * hashes + '"'
    closer = '"' + "#" * hashes
    start = i + len(opener)
    pos = code.find(closer, start)
    return len(code) if pos < 0 else pos + len(closer)


def _line_of(offset: int, line_starts: list[int]) -> int:
    lo, hi = 0, len(line_starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if line_starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def _scan_unchecked_arithmetic(probe: str) -> list[tuple[int, str]]:
    """Return (offset, operator) for binary arithmetic/shift operators on one line.

    Generic type-argument lists (`Vec<u8>`, `HashMap<K, V>`, turbofish) are skipped by
    tracking `<` / `>` nesting; unary signs, dereferences, comparisons and reference
    operators are rejected by their neighbouring tokens.
    """
    found: list[tuple[int, str]] = []
    angle: list[int] = []  # offsets of currently open generic `<` groups
    i = 0
    n = len(probe)
    while i < n:
        two = probe[i : i + 2]
        one = probe[i]
        if angle:
            if two == ">>":
                angle.pop()
                i += 2
                continue
            if one == ">":
                prev2 = probe[max(0, i - 2) : i]
                if prev2[-1:] not in ("=", "!", "<", "-") and "->" not in prev2:
                    angle.pop()
                i += 1
                continue
            if one == "<":
                angle.append(i)
                i += 1
                continue
            i += 1
            continue
        if two == "<<" and _opens_generic(probe, i, 2):
            angle.append(i)
            i += 2
            continue
        if one == "<" and two != "<<" and _opens_generic(probe, i, 1):
            angle.append(i)
            i += 1
            continue
        if one in _ARITH_OPS_1 or two in _ARITH_OPS_2:
            op = two if two in _ARITH_OPS_2 else one
            prev = probe[:i].rstrip()
            nxt = probe[i + len(op) :].lstrip()
            prev_ch = prev[-1] if prev else ""
            ok = True
            if not prev or not nxt:
                ok = False
            elif prev.endswith(("=>", "->")):
                ok = False
            elif prev_ch in _OPERATOR_BEFORE:
                ok = False  # unary sign / dereference / start of expression
            elif op in ("*", "&") and prev.split()[-1:] == ["as"]:
                ok = False  # `as *const T` / `as *mut T` cast target
            elif nxt[0] in "=!<>":
                ok = False  # comparison or assignment-like context
            elif op in ("+", "-", "*", "/", "%") and nxt[0] in "+-*/%&|^":
                ok = False
            if ok:
                found.append((i, op))
            i += len(op)
            continue
        i += 1
    return found


def extract_rust_structural_diagnostics(code: str) -> dict[str, Any]:
    """Heuristic Rust structural diagnostics: unsafe, panics, arithmetic, locks, indexing."""
    raw = code if isinstance(code, str) else str(code or "")
    clean = _strip_rust_noise(raw)
    lines = clean.splitlines()
    unsafe_blocks: list[dict[str, Any]] = []
    unwrap_calls: list[dict[str, Any]] = []
    unchecked_arithmetic: list[dict[str, Any]] = []
    lock_and_interior_mutability: list[dict[str, Any]] = []
    slice_indexing: list[dict[str, Any]] = []
    signals: set[str] = set()

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        lineno = idx

        for m in _RE_UNSAFE_BLOCK.finditer(line):
            unsafe_blocks.append({"kind": "unsafe_block", "lineno": lineno, "snippet": _snippet(line)})
            signals.add("unsafe_block")
            break
        if _RE_UNSAFE_FN.search(line):
            unsafe_blocks.append({"kind": "unsafe_fn", "lineno": lineno, "snippet": _snippet(line)})
            signals.add("unsafe_fn")
        if _RE_RAW_POINTER.search(line):
            unsafe_blocks.append({"kind": "raw_pointer", "lineno": lineno, "snippet": _snippet(line)})
            signals.add("raw_pointer")

        for m in _RE_UNWRAP.finditer(line):
            unwrap_calls.append({"kind": m.group(0), "lineno": lineno, "snippet": _snippet(line)})
            signals.add("unwrap_call")
            break

        if _RE_LOCK.search(line):
            lock_and_interior_mutability.append({"kind": "lock_or_interior_mutability", "lineno": lineno, "snippet": _snippet(line)})
            signals.add("lock_or_interior_mutability")

        if _RE_BYTE_SLICE.search(line):
            slice_indexing.append({"kind": "byte_slice", "lineno": lineno, "snippet": _snippet(line)})
            signals.add("byte_slicing")

        for m in _RE_BRACKET_INDEX.finditer(line):
            before = line[: m.start()]
            if before.rstrip().endswith("#"):
                continue  # attribute #[...]
            inner = m.group(2).strip()
            if ";" in inner:
                continue  # array type [T; N]
            ident = m.group(1)
            if ident in ("pub", "let", "fn", "impl", "match", "if", "while", "for", "loop", "mut", "const", "static"):
                continue
            slice_indexing.append(
                {"kind": "index", "lineno": lineno, "target": ident, "index": inner, "snippet": _snippet(line)}
            )
            signals.add("slice_indexing")
            break

        if _ARITH_SAFE_HINT.search(line):
            continue  # explicitly checked / saturating / wrapping arithmetic
        candidates = _scan_unchecked_arithmetic(line)
        if candidates:
            pos, op = candidates[0]
            unchecked_arithmetic.append(
                {"kind": "arithmetic", "op": op, "lineno": lineno, "snippet": _snippet(line)}
            )
            signals.add("unchecked_arithmetic")

    findings = {
        "unsafe_blocks": unsafe_blocks,
        "unwrap_calls": unwrap_calls,
        "unchecked_arithmetic": unchecked_arithmetic,
        "lock_and_interior_mutability": lock_and_interior_mutability,
        "slice_indexing": slice_indexing,
    }
    counts = {k: len(v) for k, v in findings.items()}
    signal_counts = {
        "unsafe_block": sum(1 for it in unsafe_blocks if it["kind"] == "unsafe_block"),
        "unsafe_fn": sum(1 for it in unsafe_blocks if it["kind"] == "unsafe_fn"),
        "raw_pointer": sum(1 for it in unsafe_blocks if it["kind"] == "raw_pointer"),
        "unwrap_call": counts["unwrap_calls"],
        "unchecked_arithmetic": counts["unchecked_arithmetic"],
        "lock_or_interior_mutability": counts["lock_and_interior_mutability"],
        "slice_indexing": sum(1 for it in slice_indexing if it["kind"] == "index"),
        "byte_slicing": sum(1 for it in slice_indexing if it["kind"] == "byte_slice"),
    }
    signal_counts = {k: v for k, v in signal_counts.items() if v > 0}

    return {
        "language": "rust",
        "parse_ok": True,
        **findings,
        "signals": sorted(signals),
        "signal_counts": signal_counts,
        "counts": counts,
        "extracted_at_et": format_et(),
    }


def _snippet(line: str, limit: int = 160) -> str:
    text = line.strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Precision tool router (32-tool foundry)
# ---------------------------------------------------------------------------

_PY_SIGNALS = (
    "lock_call",
    "lock_acquire",
    "nested_lock_acquisition",
    "with_lock_context_manager",
    "for_in_range",
    "for_loop",
    "while_loop",
    "subscript_indexing",
    "negative_index",
    "len_boundary_index",
    "integer_shift_or_division",
    "bare_except",
    "broad_except",
    "string_formatting_sink",
    "direct_self_recursion",
)
_RS_SIGNALS = (
    "unsafe_block",
    "unsafe_fn",
    "raw_pointer",
    "unwrap_call",
    "unchecked_arithmetic",
    "lock_or_interior_mutability",
    "slice_indexing",
    "byte_slicing",
)

# The 24 Keystone foundry clusters.
_LEGACY_CLUSTERS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "concurrency_wait_for_deadlock": (
        "concurrency_and_systems_protocols",
        ("lock_call", "lock_acquire", "nested_lock_acquisition", "with_lock_context_manager", "lock_or_interior_mutability"),
        ("deadlock", "wait_for", "wait-for", "hold_and_wait", "hang", "circular", "reverse order"),
    ),
    "monotonic_lock_order_checker": (
        "concurrency_and_systems_protocols",
        ("lock_acquire", "nested_lock_acquisition", "with_lock_context_manager", "lock_call", "lock_or_interior_mutability"),
        ("lock_order", "lock_rank", "ab-ba", "acquire", "release", "ordering", "reverse order"),
    ),
    "formal_interval_and_smt_invariants": (
        "formal_invariants_and_smt_logic",
        ("integer_shift_or_division", "unchecked_arithmetic", "for_in_range", "len_boundary_index"),
        ("interval", "smt", "invariant", "fixpoint", "z3", "bound"),
    ),
    "overflow_checked_arithmetic_bounds": (
        "rust_ownership_and_overflow_safety",
        ("unchecked_arithmetic", "integer_shift_or_division", "for_in_range"),
        ("overflow", "underflow", "checked_add", "wrapping", "saturating", "carry", "i32", "u64"),
    ),
    "sql_regex_taint_flow": (
        "security_and_parser_hardening",
        ("string_formatting_sink",),
        ("sql", "sqli", "execute", "query", "taint", "injection", "sqlite", "untrusted"),
    ),
    "sql_xss_ssrf_taint_checker": (
        "security_and_parser_hardening",
        ("string_formatting_sink", "broad_except"),
        ("xss", "ssrf", "url", "html", "template", "taint", "injection", "untrusted"),
    ),
    "raft_quorum_invariants": (
        "concurrency_and_systems_protocols",
        ("lock_or_interior_mutability", "lock_call", "with_lock_context_manager"),
        ("raft", "quorum", "leader", "term", "append_entries", "majority"),
    ),
    "float_nan_ulp_safety": (
        "formal_invariants_and_smt_logic",
        ("integer_shift_or_division", "unchecked_arithmetic"),
        ("nan", "ulp", "infinity", "float", "epsilon", "f64", "f32"),
    ),
    "rust_unsafe_aliasing_audit": (
        "rust_ownership_and_overflow_safety",
        ("unsafe_block", "unsafe_fn", "raw_pointer", "lock_or_interior_mutability"),
        ("alias", "aliasing", "transmute", "lifetime", "maybe_uninit", "align", "misalign"),
    ),
    "regex_redos_complexity_guard": (
        "security_and_parser_hardening",
        ("while_loop", "string_formatting_sink"),
        ("redos", "catastrophic", "backtrack", "regex", "pattern", "quadratic"),
    ),
    "crypto_constant_time_verifier": (
        "security_and_parser_hardening",
        ("integer_shift_or_division", "unchecked_arithmetic"),
        ("constant_time", "hmac", "timing", "crypto", "mac_equal", "early_exit"),
    ),
    "distributed_paxos_liveness": (
        "concurrency_and_systems_protocols",
        ("lock_or_interior_mutability", "lock_call"),
        ("paxos", "propose", "accept", "liveness", "consensus", "quorum"),
    ),
    "ieee754_rounding_interval_bound": (
        "formal_invariants_and_smt_logic",
        ("integer_shift_or_division", "unchecked_arithmetic"),
        ("ieee754", "rounding", "denormal", "precision", "ulp"),
    ),
    "deadlock_livelock_priority_inversion": (
        "concurrency_and_systems_protocols",
        ("nested_lock_acquisition", "with_lock_context_manager", "lock_acquire", "lock_or_interior_mutability", "lock_call"),
        ("livelock", "priority_inversion", "priority", "inherit", "starve", "deadlock"),
    ),
    "memory_leak_drop_order_checker": (
        "rust_ownership_and_overflow_safety",
        ("unwrap_call", "raw_pointer", "unsafe_block", "lock_or_interior_mutability"),
        ("memory_leak", "leaked", "drop_order", "double_free", "use_after_free", "forget"),
    ),
    "utf8_boundary_slice_guard": (
        "rust_ownership_and_overflow_safety",
        ("byte_slicing", "slice_indexing", "negative_index", "len_boundary_index"),
        ("utf8", "char_boundary", "char_indices", "codepoint", "slice", "byte"),
    ),
    "jwt_oauth_state_invariant": (
        "security_and_parser_hardening",
        ("string_formatting_sink", "broad_except"),
        ("jwt", "oauth", "alg=none", "pkce", "redirect_uri", "token", "audience"),
    ),
    "rate_limiter_burst_clock_skew": (
        "concurrency_and_systems_protocols",
        ("integer_shift_or_division", "unchecked_arithmetic", "for_in_range"),
        ("rate_limit", "token_bucket", "clock_skew", "burst", "refill"),
    ),
    "merkle_hash_chain_verifier": (
        "formal_invariants_and_smt_logic",
        ("for_in_range", "subscript_indexing", "integer_shift_or_division"),
        ("merkle", "hash_chain", "inclusion_proof", "preimage", "digest", "tamper"),
    ),
    "rust_borrow_lifetime_graph": (
        "rust_ownership_and_overflow_safety",
        ("unsafe_block", "raw_pointer", "lock_or_interior_mutability", "unwrap_call"),
        ("borrow", "lifetime", "use_after_move", "mut_borrow", "aliasing", "dangling"),
    ),
    "async_cancellation_safety": (
        "concurrency_and_systems_protocols",
        ("lock_call", "with_lock_context_manager", "bare_except", "broad_except"),
        ("cancel", "cancellation", "await", "async", "drop_guard", "select"),
    ),
    "bitvector_endianness_bounds": (
        "rust_ownership_and_overflow_safety",
        ("integer_shift_or_division", "unchecked_arithmetic", "slice_indexing"),
        ("endian", "bitvector", "tlv", "framing", "bitfield", "shift", "mask"),
    ),
    "memory_ordering_happens_before": (
        "concurrency_and_systems_protocols",
        ("lock_or_interior_mutability", "unsafe_block", "raw_pointer", "lock_call"),
        ("memory_order", "happens_before", "acquire", "release", "data_race", "seq_cst", "atomic"),
    ),
    "fsm_safety_reachability": (
        "formal_invariants_and_smt_logic",
        ("while_loop", "direct_self_recursion", "for_in_range"),
        ("fsm", "reachability", "automaton", "trap_state", "state_machine", "transition"),
    ),
}

# The 8 Wave-23 clusters.
_WAVE23_CLUSTERS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "lock_free_aba_hazard_pointer": (
        "concurrency_and_systems_protocols",
        ("raw_pointer", "unsafe_block", "lock_or_interior_mutability", "nested_lock_acquisition"),
        ("aba", "hazard", "cas", "compare_and_swap", "lock_free", "epoch", "atomic"),
    ),
    "distributed_vector_clock_causality": (
        "concurrency_and_systems_protocols",
        ("for_in_range", "for_loop", "subscript_indexing", "lock_or_interior_mutability", "while_loop", "lock_call"),
        ("vector_clock", "lamport", "happens_before", "causality", "version_vector"),
    ),
    "two_phase_commit_recovery_invariant": (
        "concurrency_and_systems_protocols",
        ("with_lock_context_manager", "lock_call", "bare_except", "broad_except"),
        ("two_phase_commit", "2pc", "prepare", "recover", "xa", "rollback", "coordinator"),
    ),
    "smt_difference_logic_bellman_ford": (
        "formal_invariants_and_smt_logic",
        ("while_loop", "subscript_indexing", "negative_index", "integer_shift_or_division"),
        ("bellman", "difference_logic", "neg_cycle", "shortest_path", "constraint", "weight"),
    ),
    "two_sat_tarjan_scc_solver": (
        "formal_invariants_and_smt_logic",
        ("direct_self_recursion", "for_in_range", "subscript_indexing"),
        ("two_sat", "tarjan", "scc", "implication", "satisfiability", "clause"),
    ),
    "path_traversal_symlink_sandbox": (
        "security_and_parser_hardening",
        ("string_formatting_sink", "subscript_indexing"),
        ("path_traversal", "symlink", "sandbox", "dot_dot", "realpath", "os.path.join"),
    ),
    "tls_x509_chain_expiry_validator": (
        "security_and_parser_hardening",
        ("broad_except", "string_formatting_sink", "for_in_range"),
        ("x509", "certificate", "tls", "expiry", "not_after", "chain", "crl"),
    ),
    "ring_buffer_wraparound_invariants": (
        "rust_ownership_and_overflow_safety",
        ("integer_shift_or_division", "subscript_indexing", "negative_index", "len_boundary_index"),
        ("ring_buffer", "wraparound", "head", "tail", "capacity", "modulo", "mask"),
    ),
}

_ALL_CLUSTERS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    **_LEGACY_CLUSTERS,
    **_WAVE23_CLUSTERS,
}
_LEGACY_24 = frozenset(_LEGACY_CLUSTERS)
_WAVE_23 = frozenset(_WAVE23_CLUSTERS)
assert len(_ALL_CLUSTERS) == 32, f"foundry must expose exactly 32 clusters, got {len(_ALL_CLUSTERS)}"

# Structural signals are ranked by how much they identify a failure family; a generic
# loop/index signal carries little weight on its own.
# Structural signals ranked by how much they identify a failure family. The weights are
# deliberately small compared with tag evidence (see _TAG_CREDIT_*): the shape of the
# code qualifies a tool, while the failure text decides which family is being reported.
_SIGNAL_WEIGHTS: dict[str, float] = {
    "nested_lock_acquisition": 0.9,
    "lock_acquire": 0.8,
    "with_lock_context_manager": 0.8,
    "lock_call": 0.6,
    "lock_or_interior_mutability": 0.7,
    "negative_index": 0.8,
    "len_boundary_index": 0.8,
    "byte_slicing": 0.8,
    "slice_indexing": 0.6,
    "raw_pointer": 0.9,
    "unsafe_block": 0.6,
    "unsafe_fn": 0.6,
    "string_formatting_sink": 1.0,
    "direct_self_recursion": 0.8,
    "unchecked_arithmetic": 0.5,
    "integer_shift_or_division": 0.5,
    "unwrap_call": 0.5,
    "bare_except": 0.6,
    "broad_except": 0.5,
}
_NOISE_SIGNALS = frozenset({"for_in_range", "for_loop", "while_loop", "subscript_indexing"})

# Failure vocabulary bridged to the structural signals its family implies. Advisory
# only: it qualifies a cluster for scoring, it never fabricates observed evidence.
# Failure vocabulary bridged to the structural signals its family implies. Only words
# actually carried by the traceback / code text bridge, so the foundry can never light
# itself up, and the derived signal is used as presence-only evidence.
_KEYWORD_TO_SIGNAL: dict[str, frozenset[str]] = {
    "unwrap": frozenset({"unwrap_call"}),
    "expect": frozenset({"unwrap_call"}),
    "panic": frozenset({"unwrap_call"}),
    "on_panic": frozenset({"unwrap_call"}),
    "lock": frozenset({"lock_call", "lock_or_interior_mutability", "with_lock_context_manager"}),
    "lock_order": frozenset({"nested_lock_acquisition", "lock_acquire"}),
    "reverse order": frozenset({"nested_lock_acquisition", "lock_acquire"}),
    "mutex": frozenset({"lock_call", "lock_or_interior_mutability"}),
    "rwlock": frozenset({"lock_call", "lock_or_interior_mutability"}),
    "semaphore": frozenset({"lock_call", "lock_or_interior_mutability"}),
    "borrow": frozenset({"lock_or_interior_mutability"}),
    "borrow_mut": frozenset({"lock_or_interior_mutability"}),
    "refcell": frozenset({"lock_or_interior_mutability"}),
    "interior": frozenset({"lock_or_interior_mutability"}),
    "deadlock": frozenset({"lock_call", "nested_lock_acquisition"}),
    "livelock": frozenset({"lock_call"}),
    "hang": frozenset({"lock_call", "while_loop"}),
    "hung": frozenset({"lock_call", "while_loop"}),
    "starve": frozenset({"lock_call"}),
    "unsafe": frozenset({"unsafe_block"}),
    "pointer": frozenset({"raw_pointer"}),
    "deref": frozenset({"raw_pointer"}),
    "null": frozenset({"raw_pointer"}),
    "transmute": frozenset({"raw_pointer", "unsafe_block"}),
    "misalign": frozenset({"raw_pointer", "unsafe_block"}),
    "alias": frozenset({"unsafe_block"}),
    "aliasing": frozenset({"unsafe_block"}),
    "dangling": frozenset({"raw_pointer", "unsafe_block"}),
    "unaligned": frozenset({"raw_pointer", "unsafe_block"}),
    "dereference": frozenset({"raw_pointer"}),
    "overflow": frozenset({"unchecked_arithmetic", "integer_shift_or_division"}),
    "underflow": frozenset({"unchecked_arithmetic", "integer_shift_or_division"}),
    "carry": frozenset({"integer_shift_or_division"}),
    "shift": frozenset({"integer_shift_or_division"}),
    "modulo": frozenset({"integer_shift_or_division"}),
    "division": frozenset({"integer_shift_or_division"}),
    "nan": frozenset({"integer_shift_or_division"}),
    "ulp": frozenset({"integer_shift_or_division"}),
    "rounding": frozenset({"integer_shift_or_division"}),
    "precision": frozenset({"integer_shift_or_division"}),
    "index": frozenset({"subscript_indexing"}),
    "indexerror": frozenset({"subscript_indexing", "negative_index", "len_boundary_index"}),
    "loop": frozenset({"while_loop", "for_in_range"}),
    "slice": frozenset({"slice_indexing", "byte_slicing"}),
    "utf8": frozenset({"byte_slicing"}),
    "codepoint": frozenset({"byte_slicing"}),
    "boundary": frozenset({"negative_index", "len_boundary_index"}),
    "bounds": frozenset({"negative_index", "len_boundary_index"}),
    "off_by_one": frozenset({"negative_index", "len_boundary_index"}),
    "element": frozenset({"len_boundary_index", "subscript_indexing"}),
    "range": frozenset({"for_in_range", "subscript_indexing", "len_boundary_index", "negative_index"}),
    "last": frozenset({"len_boundary_index", "negative_index"}),
    "first": frozenset({"len_boundary_index", "negative_index"}),
    "out_of_range": frozenset({"negative_index", "len_boundary_index", "slice_indexing"}),
    "wraparound": frozenset({"integer_shift_or_division", "negative_index"}),
    "sql": frozenset({"string_formatting_sink"}),
    "sqli": frozenset({"string_formatting_sink"}),
    "sqlite": frozenset({"string_formatting_sink"}),
    "query": frozenset({"string_formatting_sink"}),
    "injection": frozenset({"string_formatting_sink"}),
    "taint": frozenset({"string_formatting_sink"}),
    "untrusted": frozenset({"string_formatting_sink"}),
    "xss": frozenset({"string_formatting_sink"}),
    "ssrf": frozenset({"string_formatting_sink"}),
    "url": frozenset({"string_formatting_sink"}),
    "regex": frozenset({"string_formatting_sink"}),
    "redos": frozenset({"while_loop"}),
    "backtrack": frozenset({"while_loop", "direct_self_recursion"}),
    "shell": frozenset({"string_formatting_sink"}),
    "symlink": frozenset({"string_formatting_sink"}),
    "path_traversal": frozenset({"string_formatting_sink"}),
    "sandbox": frozenset({"string_formatting_sink"}),
    "template": frozenset({"string_formatting_sink"}),
    "format_string": frozenset({"string_formatting_sink"}),
    "f_string": frozenset({"string_formatting_sink"}),
    "certificate": frozenset({"broad_except"}),
    "expiry": frozenset({"broad_except"}),
    "crypto": frozenset({"integer_shift_or_division"}),
    "constant_time": frozenset({"integer_shift_or_division"}),
    "timing": frozenset({"integer_shift_or_division"}),
    "recursion": frozenset({"direct_self_recursion"}),
    "recursionerror": frozenset({"direct_self_recursion"}),
    "stack_overflow": frozenset({"direct_self_recursion"}),
    "dfs": frozenset({"direct_self_recursion"}),
    "bfs": frozenset({"direct_self_recursion"}),
    "visited": frozenset({"direct_self_recursion"}),
    "graph": frozenset({"direct_self_recursion", "for_in_range"}),
    "tarjan": frozenset({"direct_self_recursion"}),
    "scc": frozenset({"direct_self_recursion"}),
    "satisfiability": frozenset({"direct_self_recursion"}),
    "implication": frozenset({"direct_self_recursion"}),
    "bellman": frozenset({"while_loop", "negative_index"}),
    "neg_cycle": frozenset({"while_loop", "negative_index"}),
    "shortest_path": frozenset({"while_loop", "subscript_indexing"}),
    "constraint": frozenset({"while_loop"}),
    "invariant": frozenset({"for_in_range", "len_boundary_index"}),
    "fixpoint": frozenset({"while_loop"}),
    "interval": frozenset({"len_boundary_index"}),
    "except": frozenset({"bare_except", "broad_except"}),
    "swallow": frozenset({"bare_except", "broad_except"}),
    "silent": frozenset({"bare_except"}),
    "error_handling": frozenset({"broad_except"}),
    "memory_leak": frozenset({"unwrap_call", "unsafe_block"}),
    "leaked": frozenset({"unwrap_call", "unsafe_block"}),
    "double_free": frozenset({"raw_pointer", "unsafe_block"}),
    "use_after_free": frozenset({"raw_pointer", "unsafe_block"}),
    "aba": frozenset({"raw_pointer"}),
    "hazard": frozenset({"raw_pointer"}),
    "atomic": frozenset({"lock_or_interior_mutability"}),
    "cas": frozenset({"raw_pointer"}),
    "vector_clock": frozenset({"for_in_range", "subscript_indexing"}),
    "lamport": frozenset({"for_in_range", "subscript_indexing"}),
    "causality": frozenset({"for_in_range", "subscript_indexing"}),
    "happens_before": frozenset({"for_in_range", "subscript_indexing"}),
    "two_phase_commit": frozenset({"with_lock_context_manager", "bare_except"}),
    "rollback": frozenset({"bare_except", "broad_except"}),
    "coordinator": frozenset({"with_lock_context_manager"}),
    "quorum": frozenset({"lock_or_interior_mutability"}),
    "consensus": frozenset({"lock_or_interior_mutability"}),
    "majority": frozenset({"lock_or_interior_mutability"}),
    "raft": frozenset({"lock_or_interior_mutability"}),
    "paxos": frozenset({"lock_or_interior_mutability"}),
    "bitfield": frozenset({"integer_shift_or_division"}),
    "mask": frozenset({"integer_shift_or_division"}),
    "endian": frozenset({"integer_shift_or_division"}),
    "rate_limit": frozenset({"for_in_range", "integer_shift_or_division"}),
    "token_bucket": frozenset({"integer_shift_or_division"}),
    "clock_skew": frozenset({"unchecked_arithmetic"}),
    "merkle": frozenset({"for_in_range", "integer_shift_or_division"}),
    "preimage": frozenset({"integer_shift_or_division"}),
    "ring_buffer": frozenset({"integer_shift_or_division", "subscript_indexing"}),
    "capacity": frozenset({"len_boundary_index", "subscript_indexing"}),
    "heapq": frozenset({"direct_self_recursion", "for_in_range"}),
    "dijkstra": frozenset({"while_loop", "direct_self_recursion"}),
    "topological": frozenset({"direct_self_recursion"}),
    "division_by_zero": frozenset({"integer_shift_or_division"}),
    "lifetime": frozenset({"unsafe_block", "raw_pointer"}),
    "use_after_move": frozenset({"raw_pointer", "unsafe_block"}),
    "cancel": frozenset({"bare_except", "with_lock_context_manager"}),
    "await": frozenset({"with_lock_context_manager", "while_loop"}),
    "async": frozenset({"with_lock_context_manager", "lock_call"}),
    "bitvector": frozenset({"integer_shift_or_division", "unchecked_arithmetic"}),
    "tlv": frozenset({"slice_indexing", "integer_shift_or_division"}),
    "memory_order": frozenset({"lock_or_interior_mutability", "raw_pointer"}),
    "data_race": frozenset({"lock_or_interior_mutability", "unsafe_block"}),
    "fsm": frozenset({"while_loop", "direct_self_recursion"}),
    "reachability": frozenset({"direct_self_recursion", "while_loop"}),
    "automaton": frozenset({"while_loop", "direct_self_recursion"}),
}


# Track / domain affinity: a small bonus for the domain the track is about.
_TRACK_DOMAIN_BONUS_POINTS = 0.5
_TRACK_DOMAIN_BONUS: dict[str, str] = {
    "rust": "rust_ownership_and_overflow_safety",
    "ownership": "rust_ownership_and_overflow_safety",
    "overflow": "rust_ownership_and_overflow_safety",
    "memory": "rust_ownership_and_overflow_safety",
    "concurrency": "concurrency_and_systems_protocols",
    "systems": "concurrency_and_systems_protocols",
    "protocol": "concurrency_and_systems_protocols",
    "security": "security_and_parser_hardening",
    "sec": "security_and_parser_hardening",
    "parser": "security_and_parser_hardening",
    "formal": "formal_invariants_and_smt_logic",
    "smt": "formal_invariants_and_smt_logic",
    "numeric": "formal_invariants_and_smt_logic",
    "float": "formal_invariants_and_smt_logic",
    "math": "formal_invariants_and_smt_logic",
}


def _tool_fields(tool: Any) -> dict[str, str]:
    """Normalize MCP / OpenAI function-calling / plain tool dicts to searchable fields.

    Accepted shapes:
      * MCP manifest: {"name", "description", "x_cere_metadata": {"cluster_id", "domain"}}
      * OpenAI tool:  {"type": "function", "function": {"name", "description"}}
      * Plain dict:   {"name", "cluster_id", "description", "domain", "keywords"}
    """
    if not isinstance(tool, dict):
        return {}
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else None
    src = fn if fn is not None else tool
    meta: dict[str, Any] = {}
    for holder in (src, tool):
        if isinstance(holder.get("x_cere_metadata"), dict):
            meta = holder["x_cere_metadata"]
            break
    parts: list[str] = []
    for holder in (src, tool, meta):
        for key in ("name", "description", "cluster_id", "domain"):
            val = holder.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
        kw = holder.get("keywords")
        if isinstance(kw, str):
            parts.append(kw)
        elif isinstance(kw, (list, tuple, set)):
            parts.extend(str(k) for k in kw if isinstance(k, (str, int, float)))

    name = str(src.get("name") or tool.get("name") or meta.get("name") or "")
    description = str(src.get("description") or tool.get("description") or meta.get("description") or "")
    cluster_id = str(
        src.get("cluster_id") or tool.get("cluster_id") or meta.get("cluster_id") or ""
    )
    if not cluster_id:
        lowered = name.lower()
        for prefix in ("cere_synth_", "cere_", "oai_", "kw_", "plain_", "tool_"):
            if lowered.startswith(prefix):
                cluster_id = name[len(prefix) :]
                break
    domain = str(src.get("domain") or tool.get("domain") or meta.get("domain") or "")
    if not domain:
        entry = _ALL_CLUSTERS.get(cluster_id)
        domain = entry[0] if entry else ""
    return {
        "name": name,
        "description": description,
        "cluster_id": cluster_id,
        "domain": domain,
        "keywords": " ".join(parts),
    }


def _is_rust(track: str, code: str) -> bool:
    t = (track or "").lower()
    if "rust" in t or t.startswith("rs_") or "_rs_" in t or t.endswith("_rs"):
        return True
    probe = _strip_rust_noise(code or "")
    if re.search(r"\bfn\s+[A-Za-z_]\w*\s*\(", probe) or re.search(r"\blet\s+mut\b", probe):
        return True
    if re.search(r"^\s*(?:pub\s+)?(?:unsafe\s+)?fn\b", probe, re.M) or re.search(r"\bpub\s+fn\b", probe):
        return True
    if re.search(r"^\s*impl(?:\s*<[^>]*>)?\s", probe, re.M):
        return True
    return False


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^A-Za-z0-9_]+", (text or "").lower()) if len(tok) >= 3}


def _normalize_tag(tag: str) -> str:
    return tag.lower().replace("_", " ").strip()


def _normalized(text: str) -> str:
    """Lowercase, fold underscores to spaces, and collapse runs of whitespace."""
    return " ".join((text or "").lower().replace("_", " ").split())


def _tag_in_text(tag: str, tokens: set[str], text_lower: str) -> bool:
    """Match a cluster tag against evidence text on whole-word boundaries only.

    Whole-word matching is what stops a catalogued tag such as ``commit`` or ``loop``
    from firing on unrelated code that happens to contain a method of that name.
    """
    low = tag.lower()
    if len(low) < 3:
        return False
    spaced = _normalize_tag(tag)
    for probe in (spaced, low):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(probe)}(?![A-Za-z0-9])", text_lower):
            return True
    return False


def _matched_tags(
    tags: tuple[str, ...], tokens: set[str], text_lower: str
) -> frozenset[str]:
    """Tags from a cluster's failure family that the given text actually contains."""
    return frozenset(t.lower() for t in tags if _tag_in_text(t, tokens, text_lower))


def _bridge_signals(vocabulary: set[str]) -> set[str]:
    """Signals implied by failure vocabulary actually present in the evidence text.

    Only words carried by the traceback / code (or a tool manifest) bridge to signals,
    so a cluster catalogued in the foundry can never light itself up.
    """
    bridged: set[str] = set()
    for word in vocabulary:
        entry = _KEYWORD_TO_SIGNAL.get(word)
        if entry is None:
            spaced = word.replace("_", " ")
            for key, sigs in _KEYWORD_TO_SIGNAL.items():
                if (" " in key and key in spaced) or key == word:
                    bridged |= sigs
            continue
        bridged |= entry
    return bridged


# How much a family tag in the failure text counts when the code already shows the
# structure the cluster inspects, versus when the structure is unknown.
_TAG_CREDIT_WITH_STRUCTURE = 0.75
_TAG_CREDIT_WITHOUT_STRUCTURE = 2.0
_ADVISORY_CREDIT = 0.2
_ADVISORY_CREDIT_NOISE = 0.05
_SIGNAL_FAMILY_CREDIT = 0.8
_SIGNAL_FAMILY_CREDIT_NOISE = 0.3


def _cluster_affinity(
    cluster_id: str,
    observed: dict[str, int],
    advisory: frozenset[str],
    evidence: frozenset[str],
) -> float:
    """(a) AST/structural signal-to-cluster affinity for one foundry cluster.

    Observed diagnostic signals carry the structural weight (signal weight plus an
    evidence-count bonus). A cluster with no observed signal qualifies only when the
    failure text names its family. Family tags earned *without* structure are weighted
    heavily enough to route an unparseable failure, but tags earned on top of structure
    stay modest so they cannot flip a structurally-matched cluster out of the top two.
    """
    entry = _ALL_CLUSTERS.get(cluster_id)
    if not entry:
        return 0.0
    # advisory / observed sets are normalized to match tag normalization either way
    observed_seen = frozenset(
        norm
        for sig, c in observed.items()
        if c > 0
        for norm in (_normalize_tag(sig), sig.lower())
    )
    advisory_seen = frozenset(
        norm for sig in advisory for norm in (_normalize_tag(sig), sig.lower())
    )
    cluster_tags = frozenset(_normalize_tag(t) for t in entry[2])
    observed_hits = [sig for sig in entry[1] if int(observed.get(sig, 0) or 0) > 0]
    advisory_hits = [sig for sig in entry[1] if sig in advisory]
    # Vocabulary that names one of this cluster's signals is family evidence in its own
    # right, so a failure the AST cannot show still reaches its cluster.
    def _names_signal(sig: str) -> bool:
        return _normalize_tag(sig) in advisory_seen or sig.lower() in advisory_seen

    implied = {
        tag.lower()
        for tag in entry[2]
        if _normalize_tag(tag) in advisory_seen
        or _normalize_tag(tag) in observed_seen
        or any(
            _normalize_tag(tag) == _normalize_tag(sig) and _names_signal(sig)
            for sig in entry[1]
        )
    }
    signal_family = {sig for sig in entry[1] if _names_signal(sig)}
    evidence = frozenset(evidence) | frozenset(implied)
    if not observed_hits and not evidence and not signal_family:
        return 0.0
    score = 0.0
    for sig in observed_hits:
        weight = 0.3 if sig in _NOISE_SIGNALS else _SIGNAL_WEIGHTS.get(sig, 0.5)
        score += weight + min(float(observed[sig]), 6.0) * 0.15
        named = _normalize_tag(sig)
        if len(named) >= 4 and named in cluster_tags:
            score += 0.5  # the signal tag itself names this failure family
    for sig in advisory_hits:
        score += _ADVISORY_CREDIT_NOISE if sig in _NOISE_SIGNALS else _ADVISORY_CREDIT
    for sig in signal_family:
        # the failure text itself named this signal for this cluster
        score += _SIGNAL_FAMILY_CREDIT_NOISE if sig in _NOISE_SIGNALS else _SIGNAL_FAMILY_CREDIT
    if evidence:
        credit = (
            _TAG_CREDIT_WITH_STRUCTURE if observed_hits else _TAG_CREDIT_WITHOUT_STRUCTURE
        )
        score += credit * len(evidence)
    return round(score, 4)


def _keyword_affinity(
    cluster_id: str,
    tokens: set[str],
    text_lower: str,
    manifest_tokens: set[str],
    manifest_lower: str,
) -> float:
    """(b) traceback + code + manifest keyword/token matches across the cluster's tags.

    Only evidence from the failure text (traceback / code / track) counts; a tool that
    merely advertises its own family in its description is not extra evidence.
    """
    entry = _ALL_CLUSTERS.get(cluster_id)
    if not entry:
        return 0.0
    score = 0.0
    for tag in entry[2]:
        if _tag_in_text(tag, tokens, text_lower):
            score += 1.5
    return round(score, 4)


def select_top_precision_tools(
    track: str,
    code: str,
    traceback: str,
    available_tools: list[dict[str, Any]],
    max_tools: int = 2,
) -> list[dict[str, Any]]:
    """Pick at most ``max_tools`` highest-relevance precision tools for Turn-2.

    Relevance is the sum of three independent components:

    (a) AST / structural signal-to-cluster affinity (:func:`_cluster_affinity`);
    (b) traceback + code keyword and token matches across all 32 foundry clusters
        (:func:`_keyword_affinity` plus :func:`_matched_tags`). Tag evidence plays two
        roles: it is scored directly, and it lets a failure the code cannot show (e.g.
        an unparseable Rust panic naming ``unwrap``) still reach its cluster;
    (c) a track/domain affinity bonus for the domain the track is about.

    The caller's tool dicts are returned untouched (never mutated), ties break
    deterministically by tool name, and nothing is returned when no tool scores > 0.
    """
    if max_tools is None:
        return []
    try:
        limit = int(max_tools)
    except (TypeError, ValueError):
        return []
    if limit <= 0 or not available_tools:
        return []

    code_text = code if isinstance(code, str) else str(code or "")
    tb_text = traceback if isinstance(traceback, str) else str(traceback or "")
    track_text = track if isinstance(track, str) else str(track or "")

    # Auto-detect the language, then run the matching diagnostics extractor.
    if _is_rust(track_text, code_text):
        diag = extract_rust_structural_diagnostics(code_text)
        signal_names = _RS_SIGNALS
    else:
        diag = extract_python_ast_diagnostics(code_text)
        signal_names = _PY_SIGNALS

    raw_counts = diag.get("signal_counts") or {}
    observed: dict[str, int] = {name: int(raw_counts.get(name, 0) or 0) for name in signal_names}
    for tag, cnt in raw_counts.items():
        if isinstance(tag, str) and tag not in observed:
            try:
                observed[tag] = int(cnt or 0)
            except (TypeError, ValueError):
                continue

    haystack = f"{tb_text}\n{code_text}\n{track_text}"
    haystack_lower = _normalized(haystack)
    tokens = _tokenize(haystack)

    # Failure vocabulary carried by the evidence implies structural signals the AST may
    # not have surfaced (e.g. a traceback naming "unwrap" for unparseable code). Only
    # words actually present in the traceback / code bridge, never catalogued tags.
    bridged = _bridge_signals(
        set(tokens) | {w for w in re.split(r"[^a-z0-9]+", haystack_lower) if w}
    )
    advisory = frozenset(sig for sig in bridged if observed.get(sig, 0) == 0)

    track_lower = track_text.lower()
    bonus_domain = ""
    for key, dom in _TRACK_DOMAIN_BONUS.items():
        if key in track_lower:
            bonus_domain = dom
            break

    scored: list[tuple[float, str, int, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for idx, tool in enumerate(available_tools):
        fields = _tool_fields(tool)
        cluster_id = fields["cluster_id"]
        name = fields["name"] or f"__unnamed_{idx}"

        entry = _ALL_CLUSTERS.get(cluster_id)
        tags = entry[2] if entry else ()
        # (b) evidence is the failure text only: a tool advertising its own family in its
        # description is not evidence that this failure belongs to it
        evidence = _matched_tags(tags, tokens, haystack_lower)

        score = 0.0
        score += _cluster_affinity(cluster_id, observed, advisory, evidence)  # (a)
        score += _keyword_affinity(
            cluster_id, tokens, haystack_lower, frozenset(), ""
        )  # (b)
        domain = fields["domain"] or (entry[0] if entry else "")
        if bonus_domain and domain and domain.lower() == bonus_domain:
            score += _TRACK_DOMAIN_BONUS_POINTS  # (c)

        if score <= 0.0:
            continue
        if name in seen_names:
            continue
        seen_names.add(name)
        scored.append((score, name, idx, tool))

    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [item[3] for item in scored[:limit]]
