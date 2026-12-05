#!/usr/bin/env python3
"""Axon Looped-Qwen3.8-Coder-v5 Compiler Oracle & Deterministic Repo Symbol Memory Indexer.

Provides two ultra-fast CPU host primitives matching CERE `LoopAdapter` v5:

  1. Pillar 2 — Fast `<5 ms` Structured Compiler Diagnostic Classifier (`classify_diagnostic`):
     Maps Python/Rust/Axon code snippets and/or compiler/runtime diagnostic strings to
     exact 64 structured `diag_code` classes (`0..63`), matching CERE `diag_steer.code_embed`:
       0=ok, 1=syntax_err, 2=type_mismatch, 3=undefined_sym, 4=borrow_err,
       5=arity_err, 6=index_oob, 7=assertion_fail, 8=key_error, 9=attr_error,
       10=zero_division, 11=value_error, 12=import_error, 13=recursion_error, ...

  2. Pillar 3 — Deterministic Repo Symbol Memory Indexer (`build_repo_symbol_memory`):
     Scans target Python/Rust/Axon repositories, extracts function/class/struct/trait/enum
     signatures & docstrings, and constructs deterministic `[M, 256]` FP32 `keys` and `vals`
     tensors (`M <= 512`) ready to embed directly into `ckpt_coder_v5.safetensors`
     (`repo_mem.keys`, `repo_mem.vals`).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - host Python without torch uses pure-NumPy safetensors path
    torch = None  # type: ignore

NUM_DIAG_CODES = 64
DEFAULT_REPO_MEM_MAX_SYMBOLS = 512
DEFAULT_REPO_MEM_DIM = 256

# Exact 64-class structured diagnostic taxonomy matching CERE `diag_steer.code_embed` ([64, dim]).
DIAG_CLASSES: tuple[str, ...] = (
    "ok",                        # 0
    "syntax_err",                # 1
    "type_mismatch",             # 2
    "undefined_sym",             # 3
    "borrow_err",                # 4
    "arity_err",                 # 5
    "index_oob",                 # 6
    "assertion_fail",            # 7
    "key_error",                 # 8
    "attr_error",                # 9
    "zero_division",             # 10
    "value_error",               # 11
    "import_error",              # 12
    "recursion_error",           # 13
    "timeout_or_infinite_loop",  # 14
    "null_or_none_deref",        # 15
    "overflow_or_numeric",       # 16
    "memory_or_oom",             # 17
    "mutable_default_arg",       # 18
    "unreachable_code",          # 19
    "duplicate_def",             # 20
    "missing_return",            # 21
    "unused_or_shadowed_var",    # 22
    "trait_or_interface_err",    # 23
    "visibility_or_privacy_err", # 24
    "pattern_non_exhaustive",    # 25
    "mutability_err",            # 26
    "async_or_await_err",        # 27
    "io_or_os_err",              # 28
    "encoding_or_parse_err",     # 29
    "concurrency_or_deadlock",   # 30
    "cuda_or_kernel_err",        # 31
    "tensor_shape_err",          # 32
    "dtype_or_device_err",       # 33
    "axon_ir_or_verify_err",     # 34
    "axon_contract_err",         # 35
    "axon_lowering_err",         # 36
    "security_or_unsafe_err",    # 37
    "git_or_merge_conflict",     # 38
    "tool_call_malformed",       # 39
    "truncation_incomplete",     # 40
    "logic_off_by_one",          # 41
    "logic_wrong_order",         # 42
    "logic_edge_empty",          # 43
    "logic_edge_negative",       # 44
    "logic_cycle_handling",      # 45
    "logic_tie_break",           # 46
    "logic_state_leak",          # 47
    "logic_precision_err",       # 48
    "ffi_abi_err",               # 49
    "linker_err",                # 50
    "macro_expand_err",          # 51
    "generic_param_err",         # 52
    "const_eval_err",            # 53
    "ownership_drop_err",        # 54
    "slice_alignment_err",       # 55
    "kv_cache_err",              # 56
    "router_collapse_err",       # 57
    "serialization_err",         # 58
    "config_schema_err",         # 59
    "env_missing_err",           # 60
    "dep_version_conflict",      # 61
    "lint_style_err",            # 62
    "unknown_err",               # 63
)
assert len(DIAG_CLASSES) == NUM_DIAG_CODES

DIAG_NAME_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(DIAG_CLASSES)}

_PY_BUILTINS: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__annotations__",
        "__builtins__",
        "__debug__",
        "Any",
        "Callable",
        "Dict",
        "Iterable",
        "Iterator",
        "List",
        "Mapping",
        "Optional",
        "Sequence",
        "Set",
        "Tuple",
        "Union",
        "Self",
        "Protocol",
        "TypeVar",
        "Final",
        "Literal",
        "ClassVar",
        "Annotated",
        "NamedTuple",
        "TypedDict",
        "dataclass",
    }
)


@dataclass(frozen=True)
class DiagnosticResult:
    diag_code: int
    diag_name: str
    detail: str
    language: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ===========================================================================
# Fast Precompiled Diagnostic Matchers (Stderr / Compiler Output / Rust / Axon)
# ===========================================================================

_STDERR_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    # Borrow checker / lifetimes (Rust / Axon)
    (
        4,
        re.compile(
            r"\b(?:E0382|E0499|E0502|E0505|E0506|E0507|E0597|E0515|E0106)\b|"
            r"use of moved value|cannot borrow .* as (?:mutable|immutable)|"
            r"does not live long enough|borrowed value does not live long enough|"
            r"borrow checker|lifetime .* required",
            re.I,
        ),
    ),
    # Arity mismatch (must precede generic TypeError!)
    (
        5,
        re.compile(
            r"\bE0061\b|takes \d+(?: to \d+)? positional arguments? but \d+ (?:was|were) given|"
            r"missing \d+ required (?:positional|keyword-only) arguments?|"
            r"got an unexpected keyword argument|this function takes \d+ arguments? but \d+",
            re.I,
        ),
    ),
    # NoneType / null deref (must precede generic AttributeError/TypeError!)
    (
        15,
        re.compile(
            r"'NoneType' object (?:has no attribute|is not subscriptable|is not iterable|is not callable)|"
            r"called `Option::unwrap\(\)` on a `None` value|null pointer dereference|segfault|SIGSEGV",
            re.I,
        ),
    ),
    # Tensor shape / CUDA / dtype errors
    (
        31,
        re.compile(
            r"CUDA error|cudaError|illegal memory access|warp sync|device-side assert|"
            r"CUBLAS_STATUS|CUDNN_STATUS|kernel launch failed",
            re.I,
        ),
    ),
    (
        32,
        re.compile(
            r"shape mismatch|size of tensor .* must match|mat1 and mat2 shapes cannot be multiplied|"
            r"cannot broadcast|dimension out of range|expected shape",
            re.I,
        ),
    ),
    (
        33,
        re.compile(
            r"Expected all tensors to be on the same device|expected scalar type|dtype mismatch|"
            r"expected .* got (?:Half|BFloat16|Float|Double|Int|Long)",
            re.I,
        ),
    ),
    # Axon compiler / IR / contract / lowering diagnostics
    (
        35,
        re.compile(
            r"axon.*(?:contract|precondition|postcondition|invariant) (?:violated|failed)|"
            r"contract_err|smt.*counterexample",
            re.I,
        ),
    ),
    (
        34,
        re.compile(
            r"axon.*(?:ir|ssa|effect|capability).*(?:verify|error|invalid)|"
            r"E_AXON_IR|ir verification failed",
            re.I,
        ),
    ),
    (
        36,
        re.compile(
            r"axon.*(?:lowering|codegen|superopt).*(?:error|failed)|lowering_err",
            re.I,
        ),
    ),
    # Syntax / indentation / parse
    (
        1,
        re.compile(
            r"\b(?:SyntaxError|IndentationError|TabError)\b|"
            r"unexpected token|expected `;`|unclosed delimiter|parse error",
            re.I,
        ),
    ),
    # Undefined symbol / unresolved name
    (
        3,
        re.compile(
            r"\b(?:NameError|UnboundLocalError|E0425|E0412|E0433|E0432)\b|"
            r"cannot find (?:value|type|function|struct|module) `[^`]+` in this scope|"
            r"unresolved import|undefined (?:symbol|reference|variable)",
            re.I,
        ),
    ),
    # Type mismatch
    (
        2,
        re.compile(
            r"\b(?:TypeError|E0308)\b|mismatched types|incompatible types|expected `[^`]+`, found `[^`]+`",
            re.I,
        ),
    ),
    # Index OOB
    (
        6,
        re.compile(
            r"\bIndexError\b|index out of (?:range|bounds)|slice index starts at .* greater than",
            re.I,
        ),
    ),
    # Assertion / test fail
    (
        7,
        re.compile(r"\bAssertionError\b|assertion `?left == right`? failed|assertion failed", re.I),
    ),
    # KeyError
    (8, re.compile(r"\bKeyError\b", re.I)),
    # AttributeError / missing method/field
    (9, re.compile(r"\b(?:AttributeError|E0599|E0609)\b|no method named|no field `[^`]+` on type", re.I)),
    # ZeroDivisionError
    (10, re.compile(r"\bZeroDivisionError\b|attempt to divide by zero|division by zero", re.I)),
    # ValueError
    (11, re.compile(r"\bValueError\b", re.I)),
    # ImportError
    (12, re.compile(r"\b(?:ImportError|ModuleNotFoundError)\b", re.I)),
    # RecursionError
    (13, re.compile(r"\bRecursionError\b|maximum recursion depth exceeded", re.I)),
    # Timeout / infinite loop
    (14, re.compile(r"\bTIMEOUT\b|TimeoutExpired|timed out|infinite loop", re.I)),
    # Overflow / numeric
    (16, re.compile(r"\bOverflowError\b|attempt to (?:add|subtract|multiply) with overflow", re.I)),
    # Memory / OOM
    (17, re.compile(r"\bMemoryError\b|OutOfMemoryError|out of memory|stack overflow", re.I)),
    # Trait / interface bound
    (23, re.compile(r"\b(?:E0277|E0046)\b|the trait bound .* is not satisfied|not all trait items implemented", re.I)),
    # Visibility / privacy
    (24, re.compile(r"\b(?:E0603|E0616|E0624)\b|is private", re.I)),
    # Non-exhaustive pattern
    (25, re.compile(r"\bE0004\b|non-exhaustive patterns", re.I)),
    # Mutability
    (26, re.compile(r"\bE0384\b|cannot assign twice to immutable|does not support item assignment", re.I)),
    # Async / await
    (27, re.compile(r"'await' outside async function|coroutine .* was never awaited|cannot be sent between threads", re.I)),
    # IO / OS
    (28, re.compile(r"\b(?:FileNotFoundError|PermissionError|IsADirectoryError|OSError|IOError)\b", re.I)),
    # Encoding / JSON / parse
    (29, re.compile(r"\b(?:UnicodeDecodeError|UnicodeEncodeError|JSONDecodeError)\b", re.I)),
    # Concurrency / deadlock
    (30, re.compile(r"\b(?:deadlock|PoisonError|BrokenBarrierError)\b", re.I)),
    # Merge conflict
    (38, re.compile(r"<<<<<<<|>>>>>>>|merge conflict", re.I)),
    # Truncation / incomplete
    (40, re.compile(r"\bEMPTY_CODE\b|\bEMPTY_CONTENT\b|finish_reason=length|truncated", re.I)),
)

_RUST_HINT_RE = re.compile(
    r"\b(?:fn\s+\w+\s*\(|pub\s+(?:fn|struct|enum|trait|mod)|impl\b|let\s+mut\b|match\s+\w+\s*\{|use\s+\w+::)"
)
_AXON_HINT_RE = re.compile(
    r"\b(?:contract\s+\w+|effect\s+\w+|requires\s*\(|ensures\s*\(|axon_ir|capability\s+\w+)"
)
_TOOL_CALL_RE = re.compile(r"\[tool_use:[a-zA-Z0-9_]+")
_CONFLICT_MARKER_RE = re.compile(r"^(?:<<<<<<<|=======|>>>>>>>)", re.M)


def _literal_type_tag(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return "none"
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, (int, float, complex)):
            return "num"
        if isinstance(v, str):
            return "str"
        if isinstance(v, bytes):
            return "bytes"
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Tuple,)):
        return "tuple"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    return None


def _is_zero_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_pattern_names(pattern: ast.AST, out: set[str]) -> None:
    if hasattr(ast, "MatchAs") and isinstance(pattern, ast.MatchAs):
        if pattern.name:
            out.add(pattern.name)
        if pattern.pattern is not None:
            _collect_pattern_names(pattern.pattern, out)
    elif hasattr(ast, "MatchStar") and isinstance(pattern, ast.MatchStar):
        if pattern.name:
            out.add(pattern.name)
    elif hasattr(ast, "MatchSequence") and isinstance(pattern, ast.MatchSequence):
        for p in pattern.patterns:
            _collect_pattern_names(p, out)
    elif hasattr(ast, "MatchMapping") and isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            out.add(pattern.rest)
        for p in pattern.patterns:
            _collect_pattern_names(p, out)
    elif hasattr(ast, "MatchClass") and isinstance(pattern, ast.MatchClass):
        for p in pattern.patterns:
            _collect_pattern_names(p, out)
        for p in pattern.kwd_patterns:
            _collect_pattern_names(p, out)
    elif hasattr(ast, "MatchOr") and isinstance(pattern, ast.MatchOr):
        for p in pattern.patterns:
            _collect_pattern_names(p, out)


@dataclass
class _FnSig:
    min_pos: int
    max_pos: int | None  # None when *args present
    kw_names: frozenset[str]
    has_vararg: bool
    has_kwarg: bool
    is_method: bool = False


class _FastPythonStaticAnalyzer(ast.NodeVisitor):
    """Single-pass, <1 ms Python AST static analyzer for structured v5 diagnostics."""

    def __init__(self) -> None:
        self.findings: list[tuple[int, int, str]] = []  # (priority, diag_code, detail)
        self.scopes: list[set[str]] = [set(_PY_BUILTINS)]
        self.fn_sigs: dict[str, _FnSig] = {}
        self.var_types: list[dict[str, str]] = [{}]
        self.in_class: bool = False
        self.in_async: bool = False

    def _add(self, priority: int, code: int, detail: str) -> None:
        self.findings.append((priority, code, detail))

    def _define(self, name: str, ttag: str | None = None) -> None:
        self.scopes[-1].add(name)
        if ttag is not None:
            self.var_types[-1][name] = ttag

    def _is_defined(self, name: str) -> bool:
        for sc in reversed(self.scopes):
            if name in sc:
                return True
        return False

    def _lookup_type(self, node: ast.AST) -> str | None:
        t = _literal_type_tag(node)
        if t is not None:
            return t
        if isinstance(node, ast.Name):
            for vt in reversed(self.var_types):
                if node.id in vt:
                    return vt[node.id]
        return None

    def _precollect_block(self, stmts: Sequence[ast.stmt], target_scope: set[str], is_class_body: bool = False) -> None:
        seen_defs: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if st.name in seen_defs and not st.decorator_list:
                    self._add(55, 20, f"duplicate function definition '{st.name}'")
                seen_defs.add(st.name)
                target_scope.add(st.name)
                if not is_class_body:
                    args = st.args
                    n_pos = len(args.posonlyargs) + len(args.args)
                    n_def = len(args.defaults)
                    kw_names = frozenset(
                        [a.arg for a in args.args] + [a.arg for a in args.kwonlyargs]
                    )
                    self.fn_sigs[st.name] = _FnSig(
                        min_pos=max(0, n_pos - n_def),
                        max_pos=None if args.vararg is not None else n_pos,
                        kw_names=kw_names,
                        has_vararg=args.vararg is not None,
                        has_kwarg=args.kwarg is not None,
                    )
            elif isinstance(st, ast.ClassDef):
                if st.name in seen_defs:
                    self._add(55, 20, f"duplicate class definition '{st.name}'")
                seen_defs.add(st.name)
                target_scope.add(st.name)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    target_scope.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name != "*":
                        target_scope.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for tgt in st.targets:
                    _collect_target_names(tgt, target_scope)
            elif isinstance(st, ast.AnnAssign):
                _collect_target_names(st.target, target_scope)
            elif isinstance(st, ast.AugAssign):
                _collect_target_names(st.target, target_scope)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _collect_target_names(st.target, target_scope)
                self._precollect_block(st.body, target_scope)
                self._precollect_block(st.orelse, target_scope)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, target_scope)
                self._precollect_block(st.body, target_scope)
            elif isinstance(st, ast.If):
                self._precollect_block(st.body, target_scope)
                self._precollect_block(st.orelse, target_scope)
            elif isinstance(st, ast.While):
                self._precollect_block(st.body, target_scope)
                self._precollect_block(st.orelse, target_scope)
            elif isinstance(st, ast.Try):
                self._precollect_block(st.body, target_scope)
                for h in st.handlers:
                    if h.name:
                        target_scope.add(h.name)
                    self._precollect_block(h.body, target_scope)
                self._precollect_block(st.orelse, target_scope)
                self._precollect_block(st.finalbody, target_scope)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                for c in st.cases:
                    _collect_pattern_names(c.pattern, target_scope)
                    self._precollect_block(c.body, target_scope)

    def _check_block_unreachable(self, stmts: Sequence[ast.stmt]) -> None:
        for i, st in enumerate(stmts[:-1]):
            if isinstance(st, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                self._add(65, 19, f"unreachable statement after {type(st).__name__.lower()}")
                break

    def visit_Module(self, node: ast.Module) -> None:
        self._precollect_block(node.body, self.scopes[-1])
        self._check_block_unreachable(node.body)
        for st in node.body:
            self.visit(st)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        # Check mutable default args
        for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
            if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                self._add(60, 18, f"mutable default argument in '{node.name}'")
            self.visit(d)
        for dec in node.decorator_list:
            self.visit(dec)

        fn_scope: set[str] = set()
        fn_types: dict[str, str] = {}
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            fn_scope.add(a.arg)
            if isinstance(a.annotation, ast.Name):
                ann = a.annotation.id
                if ann in ("int", "float"):
                    fn_types[a.arg] = "num"
                elif ann == "str":
                    fn_types[a.arg] = "str"
                elif ann == "bool":
                    fn_types[a.arg] = "bool"
                elif ann == "list":
                    fn_types[a.arg] = "list"
                elif ann == "dict":
                    fn_types[a.arg] = "dict"
                elif ann == "tuple":
                    fn_types[a.arg] = "tuple"
        if node.args.vararg:
            fn_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            fn_scope.add(node.args.kwarg.arg)

        # Missing return check when annotated with concrete non-None return type
        if (
            node.returns is not None
            and not (isinstance(node.returns, ast.Constant) and node.returns.value is None)
            and not (isinstance(node.returns, ast.Name) and node.returns.id in ("None", "NoReturn"))
        ):
            has_ret_or_yield = any(
                isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom, ast.Raise))
                for n in ast.walk(node)
            )
            if not has_ret_or_yield:
                # Ignore stub bodies (`...` or `pass`) unless explicitly flagged as incomplete
                is_stub = (
                    len(node.body) == 1
                    and (
                        isinstance(node.body[0], ast.Pass)
                        or (
                            isinstance(node.body[0], ast.Expr)
                            and isinstance(node.body[0].value, ast.Constant)
                            and node.body[0].value.value is Ellipsis
                        )
                    )
                )
                if is_stub:
                    self._add(50, 40, f"incomplete stub function '{node.name}'")
                else:
                    self._add(52, 21, f"function '{node.name}' annotated non-None but has no return")

        self.scopes.append(fn_scope)
        self.var_types.append(fn_types)
        prev_async = self.in_async
        prev_cls = self.in_class
        self.in_async = is_async
        self.in_class = False
        self._precollect_block(node.body, fn_scope)
        self._check_block_unreachable(node.body)
        for st in node.body:
            self.visit(st)
        self.in_async = prev_async
        self.in_class = prev_cls
        self.scopes.pop()
        self.var_types.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node, is_async=True)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for b in node.bases:
            self.visit(b)
        for dec in node.decorator_list:
            self.visit(dec)
        cls_scope: set[str] = set()
        self.scopes.append(cls_scope)
        self.var_types.append({})
        prev_cls = self.in_class
        self.in_class = True
        self._precollect_block(node.body, cls_scope, is_class_body=True)
        for st in node.body:
            self.visit(st)
        self.in_class = prev_cls
        self.scopes.pop()
        self.var_types.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        lam_scope: set[str] = set()
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            lam_scope.add(a.arg)
        if node.args.vararg:
            lam_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            lam_scope.add(node.args.kwarg.arg)
        for d in node.args.defaults:
            self.visit(d)
        self.scopes.append(lam_scope)
        self.var_types.append({})
        self.visit(node.body)
        self.scopes.pop()
        self.var_types.pop()

    def _visit_comprehension(self, generators: list[ast.comprehension], elts: Sequence[ast.AST]) -> None:
        comp_scope: set[str] = set()
        self.scopes.append(comp_scope)
        self.var_types.append({})
        for gen in generators:
            self.visit(gen.iter)
            _collect_target_names(gen.target, comp_scope)
            for cond in gen.ifs:
                self.visit(cond)
        for e in elts:
            self.visit(e)
        self.scopes.pop()
        self.var_types.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, [node.key, node.value])

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self._define(node.target.id, self._lookup_type(node.value))

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        val_t = self._lookup_type(node.value)
        for tgt in node.targets:
            if isinstance(tgt, ast.Subscript):
                base_t = self._lookup_type(tgt.value)
                if base_t in ("tuple", "str", "bytes"):
                    self._add(18, 26, f"immutable {base_t} does not support item assignment")
                self.visit(tgt.value)
                self.visit(tgt.slice)
            elif isinstance(tgt, ast.Name):
                self._define(tgt.id, val_t)
            else:
                names: set[str] = set()
                _collect_target_names(tgt, names)
                for nm in names:
                    self._define(nm)
                self.visit(tgt)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            val_t = self._lookup_type(node.value)
            if isinstance(node.annotation, ast.Name) and val_t is not None:
                ann = node.annotation.id
                if (ann == "int" and val_t == "str") or (ann == "str" and val_t == "num"):
                    self._add(16, 2, f"annotation type mismatch: annotated {ann}, assigned {val_t}")
            if isinstance(node.target, ast.Name):
                self._define(node.target.id, val_t)

    def visit_Await(self, node: ast.Await) -> None:
        if not self.in_async:
            self._add(12, 27, "'await' used outside async function")
        self.visit(node.value)

    def visit_Assert(self, node: ast.Assert) -> None:
        if isinstance(node.test, ast.Constant) and node.test.value is False:
            self._add(15, 7, "constant assertion failure `assert False`")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        if isinstance(node.test, ast.Constant) and node.test.value is True:
            has_exit = any(
                isinstance(n, (ast.Break, ast.Return, ast.Raise, ast.Yield, ast.YieldFrom))
                for n in ast.walk(node)
            )
            if not has_exit:
                self._add(22, 14, "unbounded `while True` loop with no break/return/raise")
        self._check_block_unreachable(node.body)
        for st in node.body:
            self.visit(st)
        for st in node.orelse:
            self.visit(st)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.visit(node.left)
        self.visit(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and _is_zero_const(node.right):
            self._add(14, 10, "constant division or modulo by zero")
        lt = self._lookup_type(node.left)
        rt = self._lookup_type(node.right)
        if lt is not None and rt is not None:
            if isinstance(node.op, ast.Add):
                if (lt == "str" and rt in ("num", "bool", "list", "dict", "none")) or (
                    rt == "str" and lt in ("num", "bool", "list", "dict", "none")
                ):
                    self._add(16, 2, f"type mismatch in '+': {lt} + {rt}")
                elif (lt == "none" or rt == "none"):
                    self._add(16, 2, f"type mismatch in '+': {lt} + {rt}")
            elif isinstance(node.op, ast.Sub):
                if lt in ("str", "list", "tuple", "dict", "none") or rt in ("str", "list", "tuple", "dict", "none"):
                    self._add(16, 2, f"type mismatch in '-': {lt} - {rt}")
            elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if lt in ("str", "list", "tuple", "dict", "none") or rt in ("str", "list", "tuple", "dict", "none"):
                    self._add(16, 2, f"type mismatch in '/': {lt} / {rt}")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)
        self.visit(node.slice)
        # Constant sequence index OOB check
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int) and not isinstance(node.slice.value, bool):
            idx = node.slice.value
            seq_len: int | None = None
            if isinstance(node.value, (ast.List, ast.Tuple)):
                seq_len = len(node.value.elts)
            elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, (str, bytes)):
                seq_len = len(node.value.value)
            if seq_len is not None and (idx >= seq_len or idx < -seq_len):
                self._add(15, 6, f"constant index {idx} out of bounds for length {seq_len}")
        elif isinstance(node.value, ast.Constant) and node.value.value is None:
            self._add(15, 15, "subscripting None literal")

    def visit_Call(self, node: ast.Call) -> None:
        self.visit(node.func)
        for a in node.args:
            self.visit(a)
        for kw in node.keywords:
            self.visit(kw.value)

        if isinstance(node.func, ast.Name):
            fname = node.func.id
            # Built-in obvious type errors
            if fname == "len" and len(node.args) == 1:
                t0 = self._lookup_type(node.args[0])
                if t0 in ("num", "bool", "none"):
                    self._add(16, 2, f"object of type '{t0}' has no len()")
            # Arity check against locally defined functions
            sig = self.fn_sigs.get(fname)
            if sig is not None:
                has_star = any(isinstance(a, ast.Starred) for a in node.args)
                has_dstar = any(kw.arg is None for kw in node.keywords)
                if not has_star and not has_dstar:
                    n_pos = len(node.args)
                    n_kw = len(node.keywords)
                    if sig.max_pos is not None and n_pos > sig.max_pos:
                        self._add(14, 5, f"call to '{fname}' has {n_pos} positional args, max {sig.max_pos}")
                    elif n_pos + n_kw < sig.min_pos:
                        self._add(14, 5, f"call to '{fname}' has {n_pos + n_kw} args, min {sig.min_pos}")
                    elif not sig.has_kwarg:
                        for kw in node.keywords:
                            if kw.arg is not None and kw.arg not in sig.kw_names:
                                self._add(14, 5, f"unexpected keyword arg '{kw.arg}' for '{fname}'")

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            if not self._is_defined(node.id):
                self._add(13, 3, f"undefined symbol '{node.id}'")


def _check_balanced_delimiters(text: str) -> str | None:
    """Fast O(N) delimiter balance check for Rust/Axon snippets (ignores line comments & quotes)."""
    stack: list[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")", "]", "}"}
    in_str: str | None = None
    in_line_comment = False
    esc = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = ch
            i += 1
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return f"unexpected closing delimiter '{ch}'"
            stack.pop()
        i += 1
    if in_str is not None:
        return "unterminated string literal"
    if stack:
        return f"unclosed delimiter expecting '{stack[-1]}'"
    return None


def _detect_language(code: str, language: str) -> str:
    if language and language != "auto":
        return language.lower()
    if _AXON_HINT_RE.search(code):
        return "axon"
    if _RUST_HINT_RE.search(code):
        return "rust"
    return "python"


def classify_diagnostic(
    code: str = "",
    *,
    stderr: str = "",
    language: str = "auto",
) -> DiagnosticResult:
    """Classify a code snippet and/or compiler/runtime stderr into exact `diag_code in [0, 63]`.

    Designed to run in `< 5 ms` (typically `< 0.5 ms`) on pure CPU.
    """
    t0 = time.perf_counter()
    lang = _detect_language(code, language)

    # 1. Explicit compiler / runtime stderr takes highest precision priority
    if stderr and stderr.strip():
        err_txt = stderr.strip()
        for diag_code, pat in _STDERR_RULES:
            m = pat.search(err_txt)
            if m is not None:
                return DiagnosticResult(
                    diag_code=diag_code,
                    diag_name=DIAG_CLASSES[diag_code],
                    detail=m.group(0)[:120],
                    language=lang,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )
        # Non-empty stderr with no known pattern -> unknown_err (63)
        return DiagnosticResult(
            diag_code=63,
            diag_name=DIAG_CLASSES[63],
            detail=err_txt.splitlines()[-1][:120],
            language=lang,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    src = (code or "").strip()
    if not src:
        return DiagnosticResult(
            diag_code=40,
            diag_name=DIAG_CLASSES[40],
            detail="empty code snippet",
            language=lang,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # 2. Merge conflict markers
    if _CONFLICT_MARKER_RE.search(src):
        return DiagnosticResult(
            diag_code=38,
            diag_name=DIAG_CLASSES[38],
            detail="unresolved git merge conflict markers",
            language=lang,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # 3. Malformed tool-call traces (common in real LoopGate agent bug pairs!)
    if _TOOL_CALL_RE.search(src):
        if src.count("{") > src.count("}") or src.count("[") > src.count("]") or src.endswith("]\""):
            return DiagnosticResult(
                diag_code=39,
                diag_name=DIAG_CLASSES[39],
                detail="malformed or truncated tool_use call",
                language="tool",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
        # Check if tool call text itself embeds a known error pattern
        for diag_code, pat in _STDERR_RULES:
            m = pat.search(src)
            if m is not None:
                return DiagnosticResult(
                    diag_code=diag_code,
                    diag_name=DIAG_CLASSES[diag_code],
                    detail=m.group(0)[:120],
                    language="tool",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )
        return DiagnosticResult(
            diag_code=0,
            diag_name=DIAG_CLASSES[0],
            detail="ok (tool trace)",
            language="tool",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # 4. Rust / Axon static diagnostic pass
    if lang in ("rust", "axon"):
        # Check embedded compiler diagnostics first
        for diag_code, pat in _STDERR_RULES:
            m = pat.search(src)
            if m is not None:
                return DiagnosticResult(
                    diag_code=diag_code,
                    diag_name=DIAG_CLASSES[diag_code],
                    detail=m.group(0)[:120],
                    language=lang,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                )
        delim_err = _check_balanced_delimiters(src)
        if delim_err is not None:
            return DiagnosticResult(
                diag_code=1,
                diag_name=DIAG_CLASSES[1],
                detail=delim_err,
                language=lang,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
        if re.search(r"\btodo!\s*\(\)|\bunimplemented!\s*\(\)", src):
            return DiagnosticResult(
                diag_code=40,
                diag_name=DIAG_CLASSES[40],
                detail="incomplete todo!/unimplemented! stub",
                language=lang,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
        return DiagnosticResult(
            diag_code=0,
            diag_name=DIAG_CLASSES[0],
            detail="ok",
            language=lang,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # 5. Python AST parse + fast static analyzer
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return DiagnosticResult(
            diag_code=1,
            diag_name=DIAG_CLASSES[1],
            detail=f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})",
            language="python",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    analyzer = _FastPythonStaticAnalyzer()
    analyzer.visit(tree)
    if analyzer.findings:
        analyzer.findings.sort(key=lambda item: item[0])
        _, code_id, detail = analyzer.findings[0]
        return DiagnosticResult(
            diag_code=code_id,
            diag_name=DIAG_CLASSES[code_id],
            detail=detail,
            language="python",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    return DiagnosticResult(
        diag_code=0,
        diag_name=DIAG_CLASSES[0],
        detail="ok",
        language="python",
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


def classify_coding_pair(
    prompt: str,
    chosen: str,
    rejected: str,
    *,
    stderr: str = "",
) -> dict[str, Any]:
    """Label a `(chosen, rejected)` coding pair with structured `diag_code` for Pillar 2 training.

    Extracts fenced code if present; falls back to prompt/rejected text cues when rejected
    is a non-code/tool failure so every error-recovery pair receives a meaningful non-zero
    `rejected_diag_code` when rejected differs from clean `chosen`.
    """
    def _extract_snippet(txt: str) -> str:
        blocks = re.findall(r"```(?:python|py|rust|rs|axon)?\s*\n(.*?)```", txt or "", flags=re.S | re.I)
        return blocks[-1].strip() if blocks else (txt or "").strip()

    chosen_snip = _extract_snippet(chosen)
    rej_snip = _extract_snippet(rejected)

    res_chosen = classify_diagnostic(chosen_snip)
    res_rej = classify_diagnostic(rej_snip, stderr=stderr)

    # If rejected is syntactically valid (code 0) yet rejected vs chosen, classify semantic diff cue
    rej_code = res_rej.diag_code
    rej_name = res_rej.diag_name
    rej_detail = res_rej.detail
    if rej_code == 0 and chosen_snip != rej_snip:
        combined = f"{prompt}\n{rejected}"
        # Check for stderr/compiler error keywords mentioned in prompt or rejected text
        matched_err = False
        for diag_code, pat in _STDERR_RULES:
            m = pat.search(combined)
            if m is not None:
                rej_code = diag_code
                rej_name = DIAG_CLASSES[diag_code]
                rej_detail = f"contextual:{m.group(0)[:80]}"
                matched_err = True
                break
        if not matched_err:
            # Map subtle logic/repair categories deterministically based on diff keywords
            low_p = (prompt + " " + chosen).lower()
            if any(k in low_p for k in ("cycle", "dag", "scc", "tarjan", "topo")):
                rej_code = DIAG_NAME_TO_CODE["logic_cycle_handling"]
            elif any(k in low_p for k in ("tie", "lexicograph", "sort", "order", "clockwise")):
                rej_code = DIAG_NAME_TO_CODE["logic_wrong_order"]
            elif any(k in low_p for k in ("empty", "none", "null", "zero")):
                rej_code = DIAG_NAME_TO_CODE["logic_edge_empty"]
            elif any(k in low_p for k in ("off-by-one", "boundary", "inclusive", "exclusive", "range")):
                rej_code = DIAG_NAME_TO_CODE["logic_off_by_one"]
            elif any(k in low_p for k in ("snapshot", "mvcc", "cache", "evict", "coalesc", "state")):
                rej_code = DIAG_NAME_TO_CODE["logic_state_leak"]
            elif any(k in low_p for k in ("assert", "test", "fail")):
                rej_code = DIAG_NAME_TO_CODE["assertion_fail"]
            else:
                rej_code = DIAG_NAME_TO_CODE["logic_off_by_one"]
            rej_name = DIAG_CLASSES[rej_code]
            rej_detail = "semantic_logic_mismatch"

    return {
        "chosen_diag_code": int(res_chosen.diag_code),
        "chosen_diag_name": res_chosen.diag_name,
        "rejected_diag_code": int(rej_code),
        "rejected_diag_name": rej_name,
        "rejected_detail": rej_detail,
        "oracle_ms": round(res_chosen.elapsed_ms + res_rej.elapsed_ms, 4),
    }


def build_multiturn_repair_rows(
    dapo_jsonl: str | Path | Sequence[dict[str, Any]],
    max_rows: int = 180,
) -> list[dict[str, Any]]:
    """Convert DAPO `(prompt, rejected, chosen)` pairs into real 2-turn compiler-repair examples.

    For each DAPO pair:
      - Classifies `rejected` with `classify_diagnostic` (via `classify_coding_pair` with semantic fallback)
      - Formats a realistic 2-turn repair conversation:
          Turn 1 user:      original coding prompt
          Turn 1 assistant: buggy `rejected` attempt
          Turn 2 user:      "Compiler/test oracle diagnostic [code:name]: ... Fix the bug..."
          Turn 2 assistant: verified `chosen` repair (and `rejected` repeat baseline for DPO)
      - Preserves `diag_code` (`1..63`) and `diag_name` on every returned record.
    """
    if isinstance(dapo_jsonl, (str, Path)):
        src_path = Path(dapo_jsonl)
        if not src_path.is_file():
            raise FileNotFoundError(f"DAPO jsonl not found: {src_path}")
        with src_path.open(encoding="utf-8") as fh:
            raw_rows = [json.loads(line) for line in fh if line.strip()]
    else:
        raw_rows = list(dapo_jsonl)

    repair_rows: list[dict[str, Any]] = []
    limit = max(0, int(max_rows))
    for idx, row in enumerate(raw_rows):
        if len(repair_rows) >= limit:
            break
        prompt = str(row.get("prompt") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        stderr = str(row.get("stderr") or "").strip()
        if not prompt or not rejected or not chosen or rejected == chosen:
            continue

        pair_id = str(row.get("id") or row.get("pair_id") or f"repair_{idx:04d}")
        cls_info = classify_coding_pair(prompt=prompt, chosen=chosen, rejected=rejected, stderr=stderr)
        diag_code = int(cls_info["rejected_diag_code"])
        if diag_code <= 0 or diag_code >= NUM_DIAG_CODES:
            diag_code = DIAG_NAME_TO_CODE["assertion_fail"]
        diag_name = DIAG_CLASSES[diag_code]
        diag_detail = str(cls_info.get("rejected_detail") or diag_name).strip()[:240]

        repair_prompt = (
            f"Compiler/test oracle diagnostic [{diag_code}:{diag_name}]: {diag_detail}\n"
            f"Fix the bug in your previous response and output ONLY the complete corrected implementation."
        )
        messages_chosen = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rejected},
            {"role": "user", "content": repair_prompt},
            {"role": "assistant", "content": chosen},
        ]
        messages_rejected = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rejected},
            {"role": "user", "content": repair_prompt},
            {"role": "assistant", "content": rejected},
        ]
        repair_rows.append(
            {
                "id": pair_id,
                "pair_id": pair_id,
                "diag_code": diag_code,
                "diag_name": diag_name,
                "diag_detail": diag_detail,
                "prompt": prompt,
                "rejected": rejected,
                "repair_prompt": repair_prompt,
                "chosen": chosen,
                "messages": messages_chosen,
                "messages_chosen": messages_chosen,
                "messages_rejected": messages_rejected,
            }
        )
    return repair_rows


# ===========================================================================
# Pillar 3 — Deterministic Repo Symbol Memory Indexer (`build_repo_symbol_memory`)
# ===========================================================================

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "target",
        "build",
        "dist",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        "third_party",
        "vendor",
        ".cargo",
        ".tox",
    }
)

_SUPPORTED_EXTS: dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".ax": "axon",
    ".axon": "axon",
}

_RUST_AXON_ITEM_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<vis>pub(?:\([^)]*\))?\s+)?"
    r"(?:(?:async|unsafe|const|extern)\s+)*"
    r"(?P<kind>fn|struct|enum|trait|type|contract|effect)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P<rest>[^\n{;]*)",
)

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


@dataclass(frozen=True)
class RepoSymbol:
    name: str
    qualified_name: str
    kind: str       # fn | class | struct | enum | trait | type | contract | effect
    lang: str       # python | rust | axon
    file: str       # relative path
    line: int
    signature: str
    doc: str
    is_public: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_python_symbols(path: Path, rel_path: str) -> list[RepoSymbol]:
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    out: list[RepoSymbol] = []
    mod = rel_path.replace("/", ".").removesuffix(".py")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # Fast regex fallback for Python files with syntax quirks
        for lineno, line in enumerate(src.splitlines(), start=1):
            m = re.match(r"^(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?", line)
            if m:
                kind = "class" if m.group(1) == "class" else "fn"
                name = m.group(2)
                sig = line.strip().rstrip(":")[:200]
                out.append(
                    RepoSymbol(
                        name=name,
                        qualified_name=f"{mod}.{name}",
                        kind=kind,
                        lang="python",
                        file=rel_path,
                        line=lineno,
                        signature=sig,
                        doc="",
                        is_public=not name.startswith("_"),
                    )
                )
        return out

    def _fmt_args(fn_args: ast.arguments) -> str:
        parts: list[str] = []
        for a in list(fn_args.posonlyargs) + list(fn_args.args):
            if a.annotation is not None:
                try:
                    parts.append(f"{a.arg}: {ast.unparse(a.annotation)}")
                except Exception:
                    parts.append(a.arg)
            else:
                parts.append(a.arg)
        if fn_args.vararg:
            parts.append(f"*{fn_args.vararg.arg}")
        for a in fn_args.kwonlyargs:
            parts.append(a.arg)
        if fn_args.kwarg:
            parts.append(f"**{fn_args.kwarg.arg}")
        return ", ".join(parts)[:180]

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ret = ""
            if node.returns is not None:
                try:
                    ret = f" -> {ast.unparse(node.returns)}"
                except Exception:
                    ret = ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            sig = f"{prefix} {node.name}({_fmt_args(node.args)}){ret}"[:220]
            doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:200] if ast.get_docstring(node) else ""
            out.append(
                RepoSymbol(
                    name=node.name,
                    qualified_name=f"{mod}.{node.name}",
                    kind="fn",
                    lang="python",
                    file=rel_path,
                    line=int(node.lineno),
                    signature=sig,
                    doc=doc,
                    is_public=not node.name.startswith("_"),
                )
            )
        elif isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases[:3]:
                try:
                    bases.append(ast.unparse(b))
                except Exception:
                    pass
            base_s = f"({', '.join(bases)})" if bases else ""
            sig = f"class {node.name}{base_s}"[:220]
            doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:200] if ast.get_docstring(node) else ""
            out.append(
                RepoSymbol(
                    name=node.name,
                    qualified_name=f"{mod}.{node.name}",
                    kind="class",
                    lang="python",
                    file=rel_path,
                    line=int(node.lineno),
                    signature=sig,
                    doc=doc,
                    is_public=not node.name.startswith("_"),
                )
            )
            # Also include key public methods of classes
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                    ret = ""
                    if item.returns is not None:
                        try:
                            ret = f" -> {ast.unparse(item.returns)}"
                        except Exception:
                            ret = ""
                    msig = f"def {node.name}.{item.name}({_fmt_args(item.args)}){ret}"[:220]
                    mdoc = (ast.get_docstring(item) or "").strip().splitlines()[0][:200] if ast.get_docstring(item) else ""
                    out.append(
                        RepoSymbol(
                            name=f"{node.name}.{item.name}",
                            qualified_name=f"{mod}.{node.name}.{item.name}",
                            kind="fn",
                            lang="python",
                            file=rel_path,
                            line=int(item.lineno),
                            signature=msig,
                            doc=mdoc,
                            is_public=not node.name.startswith("_"),
                        )
                    )
    return out


def _extract_rust_axon_symbols(path: Path, rel_path: str, lang: str) -> list[RepoSymbol]:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    out: list[RepoSymbol] = []
    mod = rel_path.replace("/", "::")
    for idx, line in enumerate(lines):
        m = _RUST_AXON_ITEM_RE.match(line)
        if not m:
            continue
        vis = (m.group("vis") or "").strip()
        kind = m.group("kind")
        name = m.group("name")
        rest = " ".join(m.group("rest").strip().split())
        sig = f"{vis + ' ' if vis else ''}{kind} {name}{(' ' + rest) if rest and not rest.startswith(('(', '<', ':')) else rest}"[:220]
        # Gather immediately preceding `///` doc comments (up to 3 lines)
        doc_lines: list[str] = []
        j = idx - 1
        while j >= 0 and len(doc_lines) < 3:
            prev = lines[j].strip()
            if prev.startswith("///"):
                doc_lines.append(prev[3:].strip())
                j -= 1
            elif prev.startswith("#["):
                j -= 1
            else:
                break
        doc = " ".join(reversed(doc_lines))[:200]
        out.append(
            RepoSymbol(
                name=name,
                qualified_name=f"{mod}::{name}",
                kind=kind,
                lang=lang,
                file=rel_path,
                line=idx + 1,
                signature=sig,
                doc=doc,
                is_public=bool(vis) or not name.startswith("_"),
            )
        )
    return out


def _tokenize_symbol_features(text: str, include_char_ngrams: bool = True) -> list[str]:
    feats: list[str] = []
    for raw_tok in _TOKEN_SPLIT_RE.findall(text):
        low = raw_tok.lower()
        feats.append(f"w:{low}")
        for part in raw_tok.split("_"):
            if not part:
                continue
            for sub in _CAMEL_SPLIT_RE.findall(part):
                sl = sub.lower()
                if len(sl) >= 2:
                    feats.append(f"s:{sl}")
        if include_char_ngrams and len(low) >= 3:
            trimmed = low[:24]
            for i in range(len(trimmed) - 2):
                feats.append(f"g3:{trimmed[i : i + 3]}")
    return feats


def _hash_embed_features(features: Sequence[str], dim: int, salt: str) -> np.ndarray:
    """Deterministic signed feature-hashing embedding into unit-norm FP32 `[dim]`."""
    vec = np.zeros(dim, dtype=np.float64)
    if not features:
        vec[0] = 1.0
        return vec.astype(np.float32)

    # Deduplicate while preserving bounded TF weight (1 + log(tf))
    counts: dict[str, int] = {}
    for f in features:
        counts[f] = counts.get(f, 0) + 1

    for feat, cnt in counts.items():
        w = 1.0 + math.log(float(cnt))
        digest = hashlib.sha256(f"{salt}|{feat}".encode("utf-8")).digest()
        # Use 4 independent projections per feature for smooth dense geometry
        for k in range(4):
            raw_u32 = int.from_bytes(digest[k * 4 : (k + 1) * 4], "little")
            idx = (raw_u32 >> 1) % dim
            sign = 1.0 if (raw_u32 & 1) == 0 else -1.0
            vec[idx] += sign * w

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.astype(np.float32)


def embed_repo_symbol(sym: RepoSymbol, dim: int = DEFAULT_REPO_MEM_DIM) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic `(key_vec, val_vec)` FP32 unit vectors of shape `[dim]` for one symbol."""
    key_feats = (
        [f"lang:{sym.lang}", f"kind:{sym.kind}", f"pub:{int(sym.is_public)}"]
        + _tokenize_symbol_features(sym.name, include_char_ngrams=True) * 2
        + _tokenize_symbol_features(sym.qualified_name, include_char_ngrams=False)
        + _tokenize_symbol_features(sym.file, include_char_ngrams=False)
    )
    val_feats = (
        [f"lang:{sym.lang}", f"kind:{sym.kind}"]
        + _tokenize_symbol_features(sym.signature, include_char_ngrams=True)
        + _tokenize_symbol_features(sym.doc, include_char_ngrams=False) * 2
        + _tokenize_symbol_features(sym.file, include_char_ngrams=False)
    )
    k = _hash_embed_features(key_feats, dim=dim, salt="axon_v5_repo_key")
    v = _hash_embed_features(val_feats, dim=dim, salt="axon_v5_repo_val")
    return k, v


def build_repo_symbol_memory(
    repo_roots: Sequence[str | Path],
    *,
    max_symbols: int = DEFAULT_REPO_MEM_MAX_SYMBOLS,
    dim: int = DEFAULT_REPO_MEM_DIM,
    max_files_per_root: int = 800,
    max_file_bytes: int = 256_000,
) -> dict[str, Any]:
    """Scan Python/Rust/Axon files under `repo_roots` and build deterministic `[M, dim]` FP32 memory.

    Returns a dictionary containing:
      - `keys`: `torch.Tensor` `[M, dim]` `torch.float32` (`M <= max_symbols`, contiguous)
      - `vals`: `torch.Tensor` `[M, dim]` `torch.float32` (`M <= max_symbols`, contiguous)
      - `symbols`: list of `RepoSymbol.to_dict()` metadata records
      - `num_symbols`: `M`
      - `dim`: `dim`
      - `fingerprint`: deterministic SHA-256 hex digest of `(symbols, keys, vals)`
    """
    if max_symbols < 1 or max_symbols > DEFAULT_REPO_MEM_MAX_SYMBOLS:
        raise ValueError(f"max_symbols must be in [1, {DEFAULT_REPO_MEM_MAX_SYMBOLS}], got {max_symbols}")
    if dim < 16:
        raise ValueError(f"dim must be >= 16, got {dim}")

    all_symbols: list[RepoSymbol] = []
    scanned_files = 0

    for root_raw in repo_roots:
        root = Path(root_raw).resolve()
        if not root.exists():
            continue
        if root.is_file():
            ext = root.suffix.lower()
            lang = _SUPPORTED_EXTS.get(ext)
            if lang == "python":
                all_symbols.extend(_extract_python_symbols(root, root.name))
                scanned_files += 1
            elif lang in ("rust", "axon"):
                all_symbols.extend(_extract_rust_axon_symbols(root, root.name, lang))
                scanned_files += 1
            continue

        root_files = 0
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune skipped dirs and sort for 100% OS-independent deterministic walk order
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(filenames):
                if root_files >= max_files_per_root:
                    break
                ext = Path(fname).suffix.lower()
                lang = _SUPPORTED_EXTS.get(ext)
                if lang is None:
                    continue
                fpath = Path(dirpath) / fname
                try:
                    if fpath.stat().st_size > max_file_bytes:
                        continue
                except OSError:
                    continue
                rel = f"{root.name}/{fpath.relative_to(root).as_posix()}"
                if lang == "python":
                    all_symbols.extend(_extract_python_symbols(fpath, rel))
                else:
                    all_symbols.extend(_extract_rust_axon_symbols(fpath, rel, lang))
                root_files += 1
                scanned_files += 1
            if root_files >= max_files_per_root:
                break

    # Deterministic priority ranking:
    # 1. Public APIs with docstrings
    # 2. High-signal kinds (contract/effect/trait/struct/class/fn)
    # 3. Non-test source files before test files
    # 4. Lexicographic tie-break by (file, line, name)
    kind_rank = {
        "contract": 0,
        "effect": 1,
        "trait": 2,
        "struct": 3,
        "class": 4,
        "fn": 5,
        "enum": 6,
        "type": 7,
    }

    def _sort_key(s: RepoSymbol) -> tuple[int, int, int, int, str, int, str]:
        is_test = 1 if ("/test" in s.file.lower() or "test_" in Path(s.file).name.lower()) else 0
        return (
            is_test,
            0 if s.is_public else 1,
            0 if s.doc else 1,
            kind_rank.get(s.kind, 9),
            s.file,
            s.line,
            s.name,
        )

    # Deduplicate by qualified_name deterministically
    seen_q: set[str] = set()
    deduped: list[RepoSymbol] = []
    for sym in sorted(all_symbols, key=_sort_key):
        if sym.qualified_name not in seen_q:
            seen_q.add(sym.qualified_name)
            deduped.append(sym)
        if len(deduped) >= max_symbols:
            break

    # Fallback deterministic sentinel symbol if repo_roots had zero matching files
    if not deduped:
        deduped = [
            RepoSymbol(
                name="axon_noop_sentinel",
                qualified_name="axon.sentinel.axon_noop_sentinel",
                kind="fn",
                lang="python",
                file="sentinel.py",
                line=1,
                signature="def axon_noop_sentinel() -> None",
                doc="Fallback sentinel symbol when no repo files were scanned.",
                is_public=True,
            )
        ]

    m = len(deduped)
    keys_np = np.zeros((m, dim), dtype=np.float32)
    vals_np = np.zeros((m, dim), dtype=np.float32)
    for idx, sym in enumerate(deduped):
        k, v = embed_repo_symbol(sym, dim=dim)
        keys_np[idx] = k
        vals_np[idx] = v

    keys_t = (
        torch.from_numpy(keys_np).contiguous().to(torch.float32)
        if torch is not None
        else keys_np
    )
    vals_t = (
        torch.from_numpy(vals_np).contiguous().to(torch.float32)
        if torch is not None
        else vals_np
    )

    h = hashlib.sha256()
    h.update(keys_np.tobytes())
    h.update(vals_np.tobytes())
    for sym in deduped:
        h.update(sym.qualified_name.encode("utf-8"))
        h.update(b"\x00")
    fingerprint = h.hexdigest()

    return {
        "keys": keys_t,
        "vals": vals_t,
        "keys_np": keys_np,
        "vals_np": vals_np,
        "symbols": [s.to_dict() for s in deduped],
        "num_symbols": m,
        "dim": int(dim),
        "scanned_files": scanned_files,
        "fingerprint": fingerprint,
    }


def query_repo_symbol_memory(
    query_text: str,
    keys: Any,
    symbols: Sequence[dict[str, Any]],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Pure-CPU helper to retrieve top-k matching repo symbols for inspection/testing."""
    dim = int(keys.shape[1])
    q_np = _hash_embed_features(_tokenize_symbol_features(query_text, include_char_ngrams=True), dim=dim, salt="axon_v5_repo_key")
    if torch is not None and isinstance(keys, torch.Tensor):
        q_t = torch.from_numpy(q_np)
        scores = torch.matmul(keys.float(), q_t)
        k = min(int(top_k), int(keys.shape[0]))
        vals, idxs = torch.topk(scores, k=k)
        return [
            {
                "rank": r + 1,
                "score": round(float(vals[r].item()), 5),
                **symbols[int(idxs[r].item())],
            }
            for r in range(k)
        ]
    keys_np = np.asarray(keys, dtype=np.float32)
    scores_np = keys_np @ q_np.astype(np.float32)
    k = min(int(top_k), int(keys_np.shape[0]))
    order = np.argsort(-scores_np)[:k]
    return [
        {
            "rank": r + 1,
            "score": round(float(scores_np[int(idx)]), 5),
            **symbols[int(idx)],
        }
        for r, idx in enumerate(order)
    ]


def _save_safetensors_numpy(tensors: dict[str, np.ndarray], out_path: Path) -> None:
    """Write a spec-compliant v1 `.safetensors` file using pure stdlib + NumPy (zero torch needed)."""
    header: dict[str, Any] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for part in payload_parts:
            fh.write(part)


def export_repo_mem_bank(
    repo_roots: Sequence[str | Path],
    out_path: str | Path,
    *,
    max_symbols: int = DEFAULT_REPO_MEM_MAX_SYMBOLS,
    dim: int = DEFAULT_REPO_MEM_DIM,
    max_files_per_root: int = 800,
    max_file_bytes: int = 256_000,
) -> dict[str, Any]:
    """Export a standalone `.safetensors` + sibling `.json` repo symbol memory bank.

    Compatible with CERE's `CERE_LOOP_REPO_MEM_BANK` sidecar override, containing exact FP32 tensors:
      - `repo_mem.keys`: `[M, dim]` (`M <= max_symbols`, contiguous FP32)
      - `repo_mem.vals`: `[M, dim]` (`M <= max_symbols`, contiguous FP32)
    Works both with `torch`/`safetensors` AND natively on host Python without `torch`.
    """
    mem = build_repo_symbol_memory(
        repo_roots,
        max_symbols=max_symbols,
        dim=dim,
        max_files_per_root=max_files_per_root,
        max_file_bytes=max_file_bytes,
    )
    out_st = Path(out_path)
    if out_st.suffix != ".safetensors":
        out_st = out_st.with_suffix(".safetensors")
    out_st.parent.mkdir(parents=True, exist_ok=True)

    tmp_st = out_st.parent / f".{out_st.name}.tmp"
    used_pure_numpy = False
    if torch is not None:
        try:
            from safetensors.torch import save_file

            tensors = {
                "repo_mem.keys": mem["keys"].detach().cpu().contiguous().to(torch.float32),
                "repo_mem.vals": mem["vals"].detach().cpu().contiguous().to(torch.float32),
            }
            save_file(tensors, str(tmp_st))
        except ImportError:
            used_pure_numpy = True
    else:
        used_pure_numpy = True

    if used_pure_numpy:
        _save_safetensors_numpy(
            {
                "repo_mem.keys": mem["keys_np"],
                "repo_mem.vals": mem["vals_np"],
            },
            tmp_st,
        )
    tmp_st.replace(out_st)

    out_json = out_st.with_suffix(".json")
    bank_bytes = int(out_st.stat().st_size)
    meta = {
        "schema": "cere_repo_mem_bank_v1",
        "num_symbols": int(mem["num_symbols"]),
        "dim": int(mem["dim"]),
        "scanned_files": int(mem["scanned_files"]),
        "fingerprint": str(mem["fingerprint"]),
        "roots": [str(Path(r).resolve()) for r in repo_roots],
        "bank_safetensors": str(out_st),
        "bank_bytes": bank_bytes,
        "symbols": mem["symbols"],
    }
    tmp_json = out_st.parent / f".{out_json.name}.tmp"
    tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(out_json)

    return {
        "bank_safetensors": str(out_st),
        "bank_json": str(out_json),
        "bank_bytes": bank_bytes,
        "num_symbols": int(mem["num_symbols"]),
        "dim": int(mem["dim"]),
        "scanned_files": int(mem["scanned_files"]),
        "fingerprint": str(mem["fingerprint"]),
        "roots": meta["roots"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon v5 Compiler Oracle & Repo Symbol Memory Indexer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cls = sub.add_parser("classify", help="Classify a code file/snippet or stderr string")
    p_cls.add_argument("--file", type=Path, default=None)
    p_cls.add_argument("--code", type=str, default="")
    p_cls.add_argument("--stderr", type=str, default="")
    p_cls.add_argument("--language", default="auto")

    p_idx = sub.add_parser("index", help="Build deterministic repo symbol memory tensors")
    p_idx.add_argument("--roots", nargs="+", required=True)
    p_idx.add_argument("--max-symbols", type=int, default=DEFAULT_REPO_MEM_MAX_SYMBOLS)
    p_idx.add_argument("--dim", type=int, default=DEFAULT_REPO_MEM_DIM)
    p_idx.add_argument("--out-pt", type=Path, default=None)
    p_idx.add_argument("--out-bank", type=Path, default=None, help="Export standalone CERE_LOOP_REPO_MEM_BANK .safetensors + .json")
    p_idx.add_argument("--query", type=str, default=None)

    p_rep = sub.add_parser("build-repair", help="Build multi-turn compiler-repair rows from DAPO jsonl")
    p_rep.add_argument("--dapo-jsonl", type=Path, required=True)
    p_rep.add_argument("--max-rows", type=int, default=180)
    p_rep.add_argument("--out-jsonl", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "classify":
        code = args.file.read_text(encoding="utf-8") if args.file is not None else args.code
        res = classify_diagnostic(code, stderr=args.stderr, language=args.language)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.cmd == "build-repair":
        rows = build_multiturn_repair_rows(args.dapo_jsonl, max_rows=args.max_rows)
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(json.dumps({"n_rows": len(rows), "out_jsonl": str(args.out_jsonl)}, indent=2))
        return 0

    if args.out_bank is not None:
        bank_info = export_repo_mem_bank(args.roots, args.out_bank, max_symbols=args.max_symbols, dim=args.dim)
        print(json.dumps(bank_info, indent=2))
        return 0

    mem = build_repo_symbol_memory(args.roots, max_symbols=args.max_symbols, dim=args.dim)
    if args.out_pt is not None:
        args.out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mem, args.out_pt)
    summary: dict[str, Any] = {
        "num_symbols": mem["num_symbols"],
        "dim": mem["dim"],
        "scanned_files": mem["scanned_files"],
        "keys_shape": list(mem["keys"].shape),
        "vals_shape": list(mem["vals"].shape),
        "fingerprint": mem["fingerprint"],
        "sample_symbols": mem["symbols"][:5],
    }
    if args.query:
        summary["query_hits"] = query_repo_symbol_memory(args.query, mem["keys"], mem["symbols"], top_k=5)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
