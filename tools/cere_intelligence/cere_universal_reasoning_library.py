"""CERE Universal Reasoning Library, Reasoning IR and the UCU-20 benchmark.

Contents
--------
* a fail-closed hard-block for the production GPU-1 endpoint (port 18307),
* a typed Reasoning Asset ABI (``ReasoningAsset`` / ``ReasoningLibrary``) with strict
  JSON-schema-style argument validation, SHA-256 integrity pinning and an AST-sandboxed
  runner for source-code assets,
* 18 verified, genuinely executable L0-L4 universal primitives,
* a Keystone #1 v4 ``synthesized_mcp_tools.json`` importer (fail-closed on malformed tools),
* a typed Reasoning IR graph + bounded executor (branch / verify-gate / fallback /
  parallel hypotheses / knowledge queries),
* UCU-20, an "Unseen Capability Utilization" benchmark of 20 deliberately novel capabilities.

Pure Python 3.10+ stdlib. All timestamps are Eastern Time (America/New_York); no API keys
are stored or printed anywhere in this module.
"""

from __future__ import annotations

import ast
import copy
import bisect
import dataclasses
import hashlib
import heapq
import hmac
import inspect
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import cmp_to_key
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

__all__ = [
    "ET_ZONE", "now_et", "FORBIDDEN_PROD_PORT", "DEFAULT_DEV_ENDPOINT", "ProdEndpointBlockedError",
    "validate_inference_endpoint", "ReasoningAsset", "ReasoningLibrary", "validate_typed_args",
    "check_typed_args", "compile_safe_source_fn", "compute_asset_digest", "make_asset",
    "SandboxViolationError", "SandboxLimitError", "UnverifiedAssetError", "IntegrityError",
    "build_default_universal_library", "import_keystone_manifest", "ReasoningIrNode",
    "ReasoningIrGraph", "ReasoningIrTraceEntry", "ReasoningIrExecutionResult", "ReasoningIrExecutor",
    "UcuCapabilitySpec", "UcuTask", "UcuTaskResult", "UcuEvaluationReport", "build_ucu_20_benchmark",
    "evaluate_ucu_20", "detect_malformed_tool_response", "VALID_ID_PREFIXES", "VALID_LEVELS",
    "VALID_PORTABILITY", "VALID_IR_OPS",
]

ET_ZONE = ZoneInfo("America/New_York")


def now_et() -> str:
    """Current Eastern Time as ``YYYY-MM-DD HH:MM:SS EST (America/New_York)``."""
    n = datetime.now(ET_ZONE)
    return f"{n.strftime('%Y-%m-%d %H:%M:%S')} {n.tzname()} (America/New_York)"


# ======================================================================================
# 1. Production endpoint hard-block
# ======================================================================================
FORBIDDEN_PROD_PORT = 18307
DEFAULT_DEV_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"


class ProdEndpointBlockedError(RuntimeError):
    """Raised when an inference endpoint targets the production GPU-1 port (18307)."""


_PROD_PORT_RE = re.compile(rf":\s*0*{FORBIDDEN_PROD_PORT}(?![0-9])")


def validate_inference_endpoint(endpoint: str) -> str:
    """Validate an inference endpoint, hard-blocking production port 18307 (fail closed).

    Returns the normalized endpoint string; raises :class:`ProdEndpointBlockedError` for the
    prod port and ``ValueError`` for anything that is not a well-formed http(s) URL.
    """
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint must be a non-empty string")
    raw = endpoint.strip()
    variants = {raw, unicodedata.normalize("NFKC", raw)}
    for _ in range(3):  # tolerate (multiply) percent-encoded colons / digits
        variants |= {urllib.parse.unquote(v) for v in list(variants)}
        variants |= {unicodedata.normalize("NFKC", v) for v in list(variants)}
    for v in variants:
        if _PROD_PORT_RE.search(v):
            raise ProdEndpointBlockedError(
                f"endpoint targets forbidden production port {FORBIDDEN_PROD_PORT}; refusing")
    norm = unicodedata.normalize("NFKC", raw)
    parsed = urllib.parse.urlparse(norm)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"endpoint must be an http(s) URL with a host: {endpoint!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ProdEndpointBlockedError(f"unparseable endpoint port; refusing fail-closed: {exc}") from exc
    if port == FORBIDDEN_PROD_PORT:
        raise ProdEndpointBlockedError(
            f"endpoint targets forbidden production port {FORBIDDEN_PROD_PORT}; refusing")
    return norm


# ======================================================================================
# 2. Typed argument validation
# ======================================================================================
def _type_matches(t: str, v: Any) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and (
            not isinstance(v, float) or math.isfinite(v))
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "array":
        return isinstance(v, list)
    if t == "object":
        return isinstance(v, dict)
    if t == "null":
        return v is None
    raise ValueError(f"unsupported JSON-schema type {t!r}")


def _check_value(schema: dict[str, Any], v: Any, path: str, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError(f"{path}: schema nesting too deep")
    if not isinstance(schema, dict):
        raise ValueError(f"{path}: schema must be an object")
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_matches(x, v) for x in types):
            raise TypeError(f"{path}: expected {t}, got {type(v).__name__}")
    if "enum" in schema:
        ok = any(
            (v == e and type(v) is type(e))
            or (v == e and isinstance(v, (int, float)) and isinstance(e, (int, float))
                and not isinstance(v, bool) and not isinstance(e, bool))
            for e in schema["enum"])
        if not ok:
            raise ValueError(f"{path}: {v!r} not in enum {schema['enum']!r}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in schema and v < schema["minimum"]:
            raise ValueError(f"{path}: {v} < minimum {schema['minimum']}")
        if "maximum" in schema and v > schema["maximum"]:
            raise ValueError(f"{path}: {v} > maximum {schema['maximum']}")
    if isinstance(v, str):
        if "minLength" in schema and len(v) < schema["minLength"]:
            raise ValueError(f"{path}: string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(v) > schema["maxLength"]:
            raise ValueError(f"{path}: string longer than maxLength {schema['maxLength']}")
    if isinstance(v, list):
        if "minItems" in schema and len(v) < schema["minItems"]:
            raise ValueError(f"{path}: fewer than minItems {schema['minItems']}")
        if "maxItems" in schema and len(v) > schema["maxItems"]:
            raise ValueError(f"{path}: more than maxItems {schema['maxItems']}")
        items = schema.get("items")
        if isinstance(items, dict) and items:
            for i, el in enumerate(v):
                _check_value(items, el, f"{path}[{i}]", depth + 1)
    if isinstance(v, dict):
        props = schema.get("properties", {}) or {}
        for req in schema.get("required", []) or []:
            if req not in v:
                raise ValueError(f"{path}: missing required argument {req!r}")
        addl = schema.get("additionalProperties", True)
        for k, val in v.items():
            if k in props:
                _check_value(props[k], val, f"{path}.{k}", depth + 1)
            elif addl is False:
                raise ValueError(f"{path}: unexpected argument {k!r}")
            elif isinstance(addl, dict) and addl:
                _check_value(addl, val, f"{path}.{k}", depth + 1)


def validate_typed_args(input_schema: dict[str, Any], args: Any) -> bool:
    """Strictly validate ``args`` against a JSON-schema-style object schema.

    Raises ``TypeError`` for wrong types (``bool`` is never an ``integer``/``number``) and
    ``ValueError`` for missing/unexpected arguments, enum/range violations. Returns ``True``.
    """
    if not isinstance(args, dict):
        raise TypeError(f"arguments must be a dict, got {type(args).__name__}")
    if not isinstance(input_schema, dict):
        raise ValueError("input_schema must be a dict")
    _check_value({**input_schema, "type": input_schema.get("type", "object")}, args, "args")
    return True


def check_typed_args(input_schema: dict[str, Any], args: Any) -> tuple[bool, str]:
    """Non-raising variant: returns ``(ok, error_message)``."""
    try:
        validate_typed_args(input_schema, args)
    except (TypeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


# ======================================================================================
# 3. AST sandbox for source_code assets
# ======================================================================================
class SandboxViolationError(ValueError):
    """Source code violates the sandbox policy."""


class SandboxLimitError(RuntimeError):
    """Sandboxed code exceeded its execution budget."""


_FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "open", "compile", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "os", "sys", "subprocess", "pathlib", "socket",
    "type", "object", "super", "memoryview", "help", "dir", "exit", "quit", "builtins",
})
_FORBIDDEN_ATTRS = frozenset({
    "format", "format_map", "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "f_globals",
    "f_locals", "f_back", "f_builtins", "tb_frame", "func_globals", "mro",
})
_BANNED_NODES: tuple[type, ...] = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete, ast.With, ast.AsyncWith,
    ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.ClassDef, ast.Yield, ast.YieldFrom,
)
_SANDBOX_FILENAME = "<cere-sandbox>"
_SANDBOX_LINE_LIMIT = 400_000
_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int",
    "isinstance", "len", "list", "map", "max", "min", "range", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip", "ValueError", "TypeError", "ZeroDivisionError",
    "KeyError", "IndexError", "ArithmeticError", "Exception",
)


def _validate_sandbox_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, _BANNED_NODES):
            raise SandboxViolationError(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise SandboxViolationError(f"forbidden attribute access: .{node.attr}")
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                raise SandboxViolationError(f"forbidden name: {node.id}")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
            raise SandboxViolationError(f"forbidden function name: {node.name}")
        if isinstance(node, ast.arg) and node.arg.startswith("__"):
            raise SandboxViolationError(f"forbidden argument name: {node.arg}")
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.Assign, ast.AnnAssign)) and not (
                    isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
                raise SandboxViolationError(
                    f"only function definitions and constant assignments are allowed at top level, "
                    f"got {type(stmt).__name__}")


_SAFE_OP_MAX_BITS = 100_000
_SAFE_SEQ_MAX_LEN = 1_000_000
_SAFE_POW = "<safe_pow>"
_SAFE_LSHIFT = "<safe_lshift>"
_SAFE_MULT = "<safe_mult>"


def _bit_size(v: Any) -> int:
    if isinstance(v, int):
        return v.bit_length()
    if isinstance(v, Fraction):
        return max(v.numerator.bit_length(), v.denominator.bit_length())
    return 0


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    """``pow``/``**`` that refuses results whose size would exhaust CPU or memory."""
    if mod is None and isinstance(b, int) and isinstance(a, (int, Fraction)):
        if abs(b) > 1 and _bit_size(a) > 1 and abs(b) * _bit_size(a) > _SAFE_OP_MAX_BITS:
            raise ValueError("exponentiation result too large for sandbox")
    return pow(a, b) if mod is None else pow(a, b, mod)


def _safe_lshift(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int) and b > 0 and a != 0 \
            and a.bit_length() + b > _SAFE_OP_MAX_BITS:
        raise ValueError("left shift result too large for sandbox")
    return a << b


def _safe_mult(a: Any, b: Any) -> Any:
    for seq, n in ((a, b), (b, a)):
        if isinstance(seq, (str, bytes, bytearray, list, tuple)) and isinstance(n, int) \
                and n > 0 and len(seq) * n > _SAFE_SEQ_MAX_LEN:
            raise ValueError("sequence repetition too large for sandbox")
    return a * b


_SAFE_BINOP_FUNCS: dict[type, str] = {ast.Pow: _SAFE_POW, ast.LShift: _SAFE_LSHIFT, ast.Mult: _SAFE_MULT}


class _SafeOpTransformer(ast.NodeTransformer):
    """Rewrite ``**``, ``<<`` and ``*`` (incl. augmented forms) into bounded helper calls.

    Helper names are not valid identifiers, so sandboxed source cannot shadow them.
    """

    @staticmethod
    def _call(op: ast.operator, left: ast.expr, right: ast.expr, like: ast.AST) -> ast.Call:
        call = ast.Call(func=ast.Name(id=_SAFE_BINOP_FUNCS[type(op)], ctx=ast.Load()),
                        args=[left, right], keywords=[])
        return ast.copy_location(call, like)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in _SAFE_BINOP_FUNCS:
            return self._call(node.op, node.left, node.right, node)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) not in _SAFE_BINOP_FUNCS:
            return node
        load = copy.deepcopy(node.target)
        for sub in ast.walk(load):
            if hasattr(sub, "ctx"):
                sub.ctx = ast.Load()
        new = ast.Assign(targets=[node.target], value=self._call(node.op, load, node.value, node))
        return ast.copy_location(new, node)


def _run_limited(fn: Callable[..., Any], kwargs: dict[str, Any], limit: int = _SANDBOX_LINE_LIMIT) -> Any:
    """Run ``fn`` while counting executed sandbox source lines; abort past ``limit``."""
    counter = [0]

    def local(frame: Any, event: str, arg: Any) -> Any:
        if event == "line":
            counter[0] += 1
            if counter[0] > limit:
                raise SandboxLimitError(f"sandbox line budget of {limit} exceeded")
        return local

    def glob(frame: Any, event: str, arg: Any) -> Any:
        return local if frame.f_code.co_filename == _SANDBOX_FILENAME else None

    prev = sys.gettrace()
    sys.settrace(glob)
    try:
        return fn(**kwargs)
    finally:
        sys.settrace(prev)


def compile_safe_source_fn(source_code: str, entry_fn: str) -> Callable[..., Any]:
    """AST-validate ``source_code`` and return a sandboxed callable for ``entry_fn``.

    No imports, no dunder/attribute escapes, no dangerous names; only pure builtins plus
    ``math`` and ``Fraction`` are visible. Execution is line-budgeted.
    """
    if not isinstance(source_code, str) or not isinstance(entry_fn, str) or not entry_fn.isidentifier():
        raise SandboxViolationError("source_code and a valid entry_fn name are required")
    try:
        tree = ast.parse(source_code, filename=_SANDBOX_FILENAME)
    except SyntaxError as exc:
        raise SandboxViolationError(f"syntax error: {exc}") from exc
    _validate_sandbox_ast(tree)
    tree = ast.fix_missing_locations(_SafeOpTransformer().visit(tree))
    import builtins as _b
    safe_builtins = {n: getattr(_b, n) for n in _SAFE_BUILTIN_NAMES}
    safe_builtins["pow"] = _safe_pow
    env: dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "Fraction": Fraction,
                           _SAFE_POW: _safe_pow, _SAFE_LSHIFT: _safe_lshift, _SAFE_MULT: _safe_mult}
    code = compile(tree, _SANDBOX_FILENAME, "exec")
    _run_limited(lambda: exec(code, env), {})  # noqa: S102 - AST-validated, restricted globals
    fn = env.get(entry_fn)
    if not callable(fn):
        raise SandboxViolationError(f"entry function {entry_fn!r} is not defined by the source")

    def runner(**kwargs: Any) -> Any:
        return _run_limited(fn, kwargs)

    runner.__name__ = entry_fn
    return runner


# ======================================================================================
# 4. Reasoning asset ABI and library
# ======================================================================================
VALID_ID_PREFIXES = ("CERE-REASON-", "CERE-MATH-", "CERE-KNOWLEDGE-")
VALID_LEVELS = frozenset({"L0_primitive", "L1_composition", "L2_algorithm", "L3_solver", "L4_verifier", "L5_meta"})
VALID_PORTABILITY = frozenset({"universal", "adapted", "neural"})


class UnverifiedAssetError(RuntimeError):
    """Execution of an asset that has not passed verification was refused."""


class IntegrityError(RuntimeError):
    """An asset's recomputed SHA-256 digest no longer matches its pinned digest."""


def _callable_fingerprint(fn: Callable[..., Any]) -> str:
    try:
        body = inspect.getsource(fn)
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        body = code.co_code.hex() if code is not None else repr(fn)
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    return f"callable:{getattr(fn, '__qualname__', 'fn')}:{sig}:{hashlib.sha256(body.encode()).hexdigest()}"


@dataclass
class ReasoningAsset:
    asset_id: str
    name: str
    version: str
    level: str
    portability: str
    input_schema: dict[str, Any]
    output_type: str
    preconditions: list[str]
    primitives: list[str]
    donor_provenance: str
    verification_passed: bool
    sha256_digest: str
    callable_fn: Optional[Callable[..., Any]] = None
    source_code: Optional[str] = None
    entry_fn: Optional[str] = None
    description: str = ""
    registered_at_et: str = field(default_factory=now_et)

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not self.asset_id.startswith(VALID_ID_PREFIXES):
            raise ValueError(f"asset_id must start with one of {VALID_ID_PREFIXES}, got {self.asset_id!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.level not in VALID_LEVELS:
            raise ValueError(f"invalid level {self.level!r}")
        if self.portability not in VALID_PORTABILITY:
            raise ValueError(f"invalid portability {self.portability!r}")
        if not isinstance(self.input_schema, dict) or self.input_schema.get("type") != "object":
            raise ValueError("input_schema must be an object schema")
        if self.callable_fn is not None and not callable(self.callable_fn):
            raise ValueError("callable_fn must be callable")
        if self.source_code is not None and not self.entry_fn:
            raise ValueError("source_code assets require entry_fn")


def compute_asset_digest(asset: ReasoningAsset) -> str:
    """Deterministic SHA-256 over canonical metadata plus code/signature."""
    meta = {
        "asset_id": asset.asset_id, "name": asset.name, "version": asset.version, "level": asset.level,
        "portability": asset.portability, "input_schema": asset.input_schema,
        "output_type": asset.output_type, "preconditions": asset.preconditions,
        "primitives": asset.primitives, "donor_provenance": asset.donor_provenance,
        "description": asset.description, "entry_fn": asset.entry_fn,
    }
    if asset.source_code is not None:
        code = "source:" + asset.source_code
    elif asset.callable_fn is not None:
        code = _callable_fingerprint(asset.callable_fn)
    else:
        code = "no-code"
    blob = json.dumps(meta, sort_keys=True, separators=(",", ":"), default=str) + "\n" + code
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_asset(
    asset_id: str, name: str, level: str, input_schema: dict[str, Any], *, description: str = "",
    callable_fn: Optional[Callable[..., Any]] = None, source_code: Optional[str] = None,
    entry_fn: Optional[str] = None, version: str = "1.0.0", portability: str = "universal",
    output_type: str = "object", preconditions: Optional[list[str]] = None,
    primitives: Optional[list[str]] = None, donor_provenance: str = "cere-native",
    verification_passed: bool = True,
) -> ReasoningAsset:
    """Build an asset and pin its SHA-256 digest."""
    a = ReasoningAsset(
        asset_id=asset_id, name=name, version=version, level=level, portability=portability,
        input_schema=input_schema, output_type=output_type, preconditions=list(preconditions or []),
        primitives=list(primitives or []), donor_provenance=donor_provenance,
        verification_passed=verification_passed, sha256_digest="", callable_fn=callable_fn,
        source_code=source_code, entry_fn=entry_fn, description=description)
    a.sha256_digest = compute_asset_digest(a)
    return a


class ReasoningLibrary:
    """Registry + typed, integrity-checked invocation of reasoning assets."""

    def __init__(self) -> None:
        self._assets: dict[str, ReasoningAsset] = {}
        self._by_name: dict[str, str] = {}
        self._sandbox_cache: dict[tuple[str, str], Callable[..., Any]] = {}

    def __len__(self) -> int:
        return len(self._assets)

    def __contains__(self, asset_id: object) -> bool:
        return asset_id in self._assets

    def register(self, asset: ReasoningAsset, verify_digest: bool = True) -> ReasoningAsset:
        if asset.asset_id in self._assets:
            raise ValueError(f"asset {asset.asset_id} already registered")
        if asset.name in self._by_name:
            raise ValueError(f"asset name {asset.name!r} already registered")
        if verify_digest and compute_asset_digest(asset) != asset.sha256_digest:
            raise IntegrityError(f"digest mismatch while registering {asset.asset_id}")
        self._assets[asset.asset_id] = asset
        self._by_name[asset.name] = asset.asset_id
        return asset

    def get(self, asset_id: str) -> ReasoningAsset:
        try:
            return self._assets[asset_id]
        except KeyError:
            raise KeyError(f"unknown asset id {asset_id!r}") from None

    def get_by_name(self, name: str) -> ReasoningAsset:
        try:
            return self._assets[self._by_name[name]]
        except KeyError:
            raise KeyError(f"unknown asset name {name!r}") from None

    def list_assets(self, level: Optional[str] = None, portability: Optional[str] = None,
                    verified_only: bool = False) -> list[ReasoningAsset]:
        out = [a for a in self._assets.values()
               if (level is None or a.level == level)
               and (portability is None or a.portability == portability)
               and (not verified_only or a.verification_passed)]
        return sorted(out, key=lambda a: a.asset_id)

    def verify_integrity(self, asset_id: str) -> bool:
        a = self.get(asset_id)
        return compute_asset_digest(a) == a.sha256_digest

    def resolve(self, asset_id_or_name: str) -> ReasoningAsset:
        if asset_id_or_name in self._assets:
            return self._assets[asset_id_or_name]
        return self.get_by_name(asset_id_or_name)

    def invoke(self, asset_id_or_name: str, args: dict[str, Any], require_verified: bool = True) -> Any:
        asset = self.resolve(asset_id_or_name)
        if require_verified and not asset.verification_passed:
            raise UnverifiedAssetError(f"{asset.asset_id} has not passed verification; refusing to execute")
        if compute_asset_digest(asset) != asset.sha256_digest:
            raise IntegrityError(f"{asset.asset_id} failed SHA-256 integrity check; refusing to execute")
        validate_typed_args(asset.input_schema, args)
        if asset.callable_fn is not None:
            return asset.callable_fn(**args)
        if asset.source_code is not None:
            key = (asset.asset_id, asset.sha256_digest)
            fn = self._sandbox_cache.get(key)
            if fn is None:
                fn = compile_safe_source_fn(asset.source_code, asset.entry_fn or "")
                self._sandbox_cache[key] = fn
            return fn(**args)
        raise RuntimeError(f"{asset.asset_id} is metadata-only (no executable bound); cannot invoke")


# ======================================================================================
# 5. Exact-number helpers
# ======================================================================================
_EXP_RE = re.compile(r"[eE]([+-]?\d+)")


def _frac(v: Any, name: str = "value") -> Fraction:
    if isinstance(v, bool):
        raise TypeError(f"{name}: bool is not a number")
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"{name}: non-finite number")
        return Fraction(str(v))
    if isinstance(v, str):
        s = v.strip()
        if not s or len(s) > 128:
            raise ValueError(f"{name}: invalid numeric string")
        m = _EXP_RE.search(s)
        if m and abs(int(m.group(1))) > 400:
            raise ValueError(f"{name}: exponent too large")
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{name}: invalid numeric string {v!r}") from exc
    raise TypeError(f"{name}: expected number or numeric string, got {type(v).__name__}")


def _fstr(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _fout(f: Fraction) -> Any:
    """int when integral, else float."""
    return int(f) if f.denominator == 1 else float(f)


def _int(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"{name}: expected integer")
    return v


def _matrix(m: Any, name: str = "matrix", max_dim: int = 64) -> list[list[Fraction]]:
    if not isinstance(m, list) or not m:
        raise ValueError(f"{name}: must be a non-empty list of rows")
    if len(m) > max_dim:
        raise ValueError(f"{name}: too many rows")
    rows = []
    for r in m:
        if not isinstance(r, list) or not r or len(r) > max_dim:
            raise ValueError(f"{name}: rows must be non-empty lists")
        rows.append([_frac(x, name) for x in r])
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name}: ragged rows")
    return rows


def _obj(props: dict[str, Any], required: Optional[list[str]] = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required or []),
            "additionalProperties": False}


_NUM = ["integer", "number", "string"]  # exact numbers may be given as numeric strings


# ======================================================================================
# 6. Universal primitives (18)
# ======================================================================================
def _p_exact_rational(op: str, a: Any, b: Any) -> dict[str, Any]:
    x, y = _frac(a, "a"), _frac(b, "b")
    try:
        if op == "add":
            r = x + y
        elif op == "sub":
            r = x - y
        elif op == "mul":
            r = x * y
        elif op == "div":
            r = x / y
        elif op == "pow":
            if y.denominator != 1:
                raise ValueError("pow: exponent must be an integer")
            if abs(y.numerator) > 4096:
                raise ValueError("pow: exponent magnitude too large")
            r = x ** y.numerator
        else:
            raise ValueError(f"unknown op {op!r}")
    except ZeroDivisionError as exc:
        raise ValueError("division by zero") from exc
    return {"numerator": r.numerator, "denominator": r.denominator, "value": _fstr(r),
            "is_integer": r.denominator == 1}


def _p_modular(op: str, base: int = 0, exp: int = 0, modulus: int = 0, value: int = 0,
               remainders: Optional[list] = None, moduli: Optional[list] = None) -> dict[str, Any]:
    if op == "modexp":
        if modulus < 1 or exp < 0:
            raise ValueError("modexp requires modulus >= 1 and exp >= 0")
        return {"result": pow(base, exp, modulus)}
    if op == "modinv":
        if modulus < 2:
            raise ValueError("modinv requires modulus >= 2")
        try:
            return {"result": pow(value, -1, modulus)}
        except ValueError as exc:
            raise ValueError(f"{value} has no inverse modulo {modulus}") from exc
    if op == "crt":
        rs, ms = remainders or [], moduli or []
        if not rs or len(rs) != len(ms):
            raise ValueError("crt requires equal-length non-empty remainders and moduli")
        for v in list(rs) + list(ms):
            _int(v, "crt element")
        if any(m < 1 for m in ms):
            raise ValueError("moduli must be >= 1")
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                if math.gcd(ms[i], ms[j]) != 1:
                    raise ValueError("moduli must be pairwise coprime")
        total = math.prod(ms)
        x = 0
        for r, m in zip(rs, ms):
            n_i = total // m
            if m > 1:
                x += r * n_i * pow(n_i, -1, m)
        return {"result": x % total, "modulus": total}
    raise ValueError(f"unknown op {op!r}")


def _edges(edges: Any, with_weight: bool = True) -> list[tuple[Any, Any, Fraction]]:
    out = []
    if not isinstance(edges, list):
        raise TypeError("edges must be a list")
    for e in edges:
        if not isinstance(e, list) or len(e) != (3 if with_weight else 2):
            raise ValueError("each edge must be a list of [from, to, weight]" if with_weight
                             else "each edge must be [from, to]")
        for n in e[:2]:
            if isinstance(n, bool) or not isinstance(n, (str, int)):
                raise TypeError("node ids must be strings or integers")
        out.append((e[0], e[1], _frac(e[2], "weight") if with_weight else Fraction(0)))
    return out


def _nkey(n: Any) -> tuple[str, str]:
    return (type(n).__name__, str(n))


def _p_dijkstra(edges: list, source: Any, target: Any) -> dict[str, Any]:
    es = _edges(edges)
    adj: dict[Any, list[tuple[Any, Fraction]]] = {}
    for u, v, w in es:
        if w < 0:
            raise ValueError("dijkstra requires non-negative weights")
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, [])
    dist: dict[Any, Fraction] = {source: Fraction(0)}
    prev: dict[Any, Any] = {}
    heap: list[tuple[Fraction, tuple[str, str], Any]] = [(Fraction(0), _nkey(source), source)]
    done: set = set()
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == target:
            break
        for v, w in sorted(adj.get(u, []), key=lambda t: _nkey(t[0])):
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, _nkey(v), v))
    if target not in done:
        return {"reachable": False, "distance": None, "path": []}
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return {"reachable": True, "distance": _fout(dist[target]), "path": path[::-1]}


def _p_bellman_ford(edges: list, source: Any, target: Any = None) -> dict[str, Any]:
    es = _edges(edges)
    nodes = {source}
    for u, v, _ in es:
        nodes |= {u, v}
    order = sorted(nodes, key=_nkey)
    dist: dict[Any, Fraction] = {source: Fraction(0)}
    pred: dict[Any, Any] = {}
    last = None
    for _ in range(len(order)):
        last = None
        for u, v, w in es:
            if u in dist and (v not in dist or dist[u] + w < dist[v]):
                dist[v] = dist[u] + w
                pred[v] = u
                last = v
        if last is None:
            break
    if last is not None:  # relaxed on the |V|-th pass => reachable negative cycle
        x = last
        for _ in range(len(order)):
            x = pred[x]
        cycle = [x]
        y = pred[x]
        while y != x:
            cycle.append(y)
            y = pred[y]
        cycle.reverse()
        return {"has_negative_cycle": True, "negative_cycle": cycle, "distance": None, "path": [],
                "distances": {}}
    dists = {str(n): _fout(dist[n]) for n in order if n in dist}
    path: list[Any] = []
    d = None
    if target is not None and target in dist:
        d = _fout(dist[target])
        path = [target]
        while path[-1] != source:
            path.append(pred[path[-1]])
        path.reverse()
    return {"has_negative_cycle": False, "negative_cycle": [], "distance": d, "path": path,
            "distances": dists}


def _p_interval_schedule(intervals: list) -> dict[str, Any]:
    items = []
    if not isinstance(intervals, list):
        raise TypeError("intervals must be a list")
    for i, iv in enumerate(intervals):
        if not isinstance(iv, list) or len(iv) not in (2, 3):
            raise ValueError("each interval must be [start, end] or [start, end, weight]")
        s, e = _frac(iv[0], "start"), _frac(iv[1], "end")
        w = _frac(iv[2], "weight") if len(iv) == 3 else Fraction(1)
        if s >= e:
            raise ValueError("interval start must be < end")
        if w < 0:
            raise ValueError("weights must be non-negative")
        items.append((e, s, i, w))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    ends = [t[0] for t in items]
    n = len(items)
    p = [bisect.bisect_right(ends, items[i][1], 0, i) for i in range(n)]
    dp = [Fraction(0)] * (n + 1)
    take = [False] * (n + 1)
    for i in range(1, n + 1):
        with_i = items[i - 1][3] + dp[p[i - 1]]
        if with_i > dp[i - 1]:
            dp[i], take[i] = with_i, True
        else:
            dp[i] = dp[i - 1]
    sel, i = [], n
    while i > 0:
        if take[i]:
            sel.append(items[i - 1][2])
            i = p[i - 1]
        else:
            i -= 1
    sel.sort()
    return {"max_weight": _fout(dp[n]), "count": len(sel), "selected": sel}


def _time_value(v: Any) -> tuple[Fraction, bool]:
    if isinstance(v, str):
        try:
            dt = datetime.fromisoformat(v.strip())
        except ValueError:
            return _frac(v, "time"), False
        if dt.tzinfo is None:
            raise ValueError("ISO timestamps must carry an explicit UTC offset")
        delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return Fraction(delta.days * 86400 + delta.seconds) + Fraction(delta.microseconds, 1_000_000), True
    return _frac(v, "time"), False


def _time_out(v: Fraction, is_dt: bool) -> Any:
    if not is_dt:
        return _fout(v)
    dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=int(v * 1_000_000))
    return dt.astimezone(ET_ZONE).isoformat()


def _p_temporal_overlap(a: list, b: list) -> dict[str, Any]:
    def parse(iv: Any) -> tuple[Fraction, Fraction, bool]:
        if not isinstance(iv, list) or len(iv) != 2:
            raise ValueError("interval must be [start, end]")
        (s, sd), (e, ed) = _time_value(iv[0]), _time_value(iv[1])
        if sd != ed:
            raise ValueError("interval mixes ISO timestamps and plain numbers")
        if s > e:
            raise ValueError("interval start must be <= end")
        return s, e, sd

    a1, a2, da = parse(a)
    b1, b2, db = parse(b)
    if da != db:
        raise ValueError("intervals mix ISO timestamps and plain numbers")
    lo, hi = max(a1, b1), min(a2, b2)
    overlap = hi - lo if hi >= lo else Fraction(0)
    ov = [_time_out(lo, da), _time_out(hi, da)] if hi > lo else None
    ivs = sorted([(a1, a2), (b1, b2)])
    merged: list[list[Fraction]] = []
    for s, e in ivs:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    gap = max(Fraction(0), ivs[1][0] - ivs[0][1]) if len(merged) == 2 else Fraction(0)
    return {
        "overlaps": hi > lo, "overlap": ov, "overlap_duration": _fout(overlap),
        "union": [[_time_out(s, da), _time_out(e, da)] for s, e in merged],
        "union_duration": _fout(sum((e - s for s, e in merged), Fraction(0))),
        "gap_duration": _fout(gap),
    }


_DANGEROUS_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
                              "getattr", "setattr", "delattr", "globals", "locals", "vars"})
_DANGEROUS_MODULES = frozenset({"os", "sys", "subprocess", "socket", "pathlib", "shutil", "ctypes"})


def _complexity(fn: ast.AST) -> int:
    c = 1
    for n in ast.walk(fn):
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.Assert)):
            c += 1
        elif isinstance(n, ast.BoolOp):
            c += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            c += 1 + len(n.ifs)
        elif isinstance(n, ast.match_case):
            c += 1
    return c


def _p_ast_checker(source: str, max_complexity: int = 10, forbid_imports: bool = True,
                   required_signatures: Optional[dict] = None) -> dict[str, Any]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"syntax_ok": False, "ok": False, "functions": {}, "max_complexity_found": 0,
                "violations": [{"kind": "syntax_error", "line": exc.lineno or 0, "detail": str(exc.msg)}]}
    viol: list[dict[str, Any]] = []
    funcs: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, (ast.Import, ast.ImportFrom)) and forbid_imports:
            viol.append({"kind": "import", "line": line, "detail": ast.unparse(node)})
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _DANGEROUS_CALLS:
                viol.append({"kind": "dangerous_call", "line": line, "detail": f.id})
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                    and f.value.id in _DANGEROUS_MODULES:
                viol.append({"kind": "dangerous_call", "line": line, "detail": f"{f.value.id}.{f.attr}"})
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            viol.append({"kind": "dunder_access", "line": line, "detail": node.attr})
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
            if a.vararg:
                names.append("*" + a.vararg.arg)
            if a.kwarg:
                names.append("**" + a.kwarg.arg)
            funcs[node.name] = {"args": names, "complexity": _complexity(node), "line": line}
    for name, info in funcs.items():
        if info["complexity"] > max_complexity:
            viol.append({"kind": "complexity", "line": info["line"],
                         "detail": f"{name} has complexity {info['complexity']} > {max_complexity}"})
    for name, expected in (required_signatures or {}).items():
        if name not in funcs:
            viol.append({"kind": "missing_function", "line": 0, "detail": name})
        elif funcs[name]["args"] != list(expected):
            viol.append({"kind": "signature_mismatch", "line": funcs[name]["line"],
                         "detail": f"{name}{funcs[name]['args']} != {list(expected)}"})
    viol.sort(key=lambda v: (v["line"], v["kind"], v["detail"]))
    return {"syntax_ok": True, "ok": not viol, "violations": viol, "functions": funcs,
            "max_complexity_found": max((f["complexity"] for f in funcs.values()), default=0)}


def _build_units() -> dict[str, tuple[str, Fraction]]:
    F = Fraction
    t: dict[str, tuple[str, Fraction]] = {}
    for u, f in {"m": 1, "km": 1000, "cm": F(1, 100), "mm": F(1, 1000), "mi": F("1609.344"),
                 "ft": F("0.3048"), "in": F("0.0254"), "yd": F("0.9144"), "nmi": 1852}.items():
        t[u] = ("length", F(f))
    for u, f in {"kg": 1, "g": F(1, 1000), "mg": F(1, 10 ** 6), "lb": F("0.45359237"),
                 "oz": F("0.45359237") / 16, "t": 1000}.items():
        t[u] = ("mass", F(f))
    for u, f in {"s": 1, "ms": F(1, 1000), "us": F(1, 10 ** 6), "min": 60, "h": 3600, "day": 86400,
                 "week": 604800}.items():
        t[u] = ("time", F(f))
    for u, f in {"bit": 1, "B": 8, "kbit": 1000, "Mbit": 10 ** 6, "Gbit": 10 ** 9, "kB": 8000,
                 "MB": 8 * 10 ** 6, "GB": 8 * 10 ** 9, "TB": 8 * 10 ** 12, "KiB": 8 * 1024,
                 "MiB": 8 * 1024 ** 2, "GiB": 8 * 1024 ** 3, "TiB": 8 * 1024 ** 4}.items():
        t[u] = ("data", F(f))
    for u, f in {"m/s": 1, "km/h": F(1000, 3600), "mph": F("0.44704"), "kn": F(1852, 3600),
                 "ft/s": F("0.3048")}.items():
        t[u] = ("speed", F(f))
    for u, f in {"J": 1, "kJ": 1000, "cal": F("4.184"), "kcal": 4184, "Wh": 3600, "kWh": 3600000,
                 "eV": F("1.602176634e-19"), "BTU": F("1055.05585262")}.items():
        t[u] = ("energy", F(f))
    return t


_UNITS = _build_units()
_TEMPS = ("C", "F", "K")


def _p_unit_convert(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    v = _frac(value, "value")
    if from_unit in _TEMPS or to_unit in _TEMPS:
        if from_unit not in _TEMPS or to_unit not in _TEMPS:
            raise ValueError(f"incompatible dimensions: {from_unit} -> {to_unit}")
        k0 = Fraction("273.15")
        kelvin = {"C": v + k0, "F": (v - 32) * Fraction(5, 9) + k0, "K": v}[from_unit]
        if kelvin < 0:
            raise ValueError("temperature below absolute zero")
        out = {"C": kelvin - k0, "F": (kelvin - k0) * Fraction(9, 5) + 32, "K": kelvin}[to_unit]
        dim = "temperature"
    else:
        if from_unit not in _UNITS or to_unit not in _UNITS:
            raise ValueError(f"unknown unit in {from_unit!r} -> {to_unit!r}")
        (d1, f1), (d2, f2) = _UNITS[from_unit], _UNITS[to_unit]
        if d1 != d2:
            raise ValueError(f"incompatible dimensions: {d1} ({from_unit}) vs {d2} ({to_unit})")
        out, dim = v * f1 / f2, d1
    return {"dimension": dim, "value": _fstr(out), "float": float(out), "from_unit": from_unit,
            "to_unit": to_unit}


_AUTH_TOKENS = ("wikidata", "rfc", "ieee", "nist", "arxiv", "iso", "ietf", "iau", "bipm", "w3c")


def _p_contradiction_resolver(claims: list, as_of_year: Any = None, min_margin: float = 0.1) -> dict[str, Any]:
    norm = []
    for i, c in enumerate(claims):
        if not isinstance(c, dict) or not all(isinstance(c.get(k), str) for k in ("subject", "predicate", "object")):
            raise ValueError(f"claim {i} must be an object with string subject/predicate/object")
        conf = c.get("confidence", 0.5)
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
            raise ValueError(f"claim {i}: confidence must be within [0, 1]")
        vf, vt = c.get("valid_from_year"), c.get("valid_to_year")
        for y in (vf, vt):
            if y is not None and (isinstance(y, bool) or not isinstance(y, int)):
                raise ValueError(f"claim {i}: validity years must be integers")
        if as_of_year is not None and ((vf is not None and vf > as_of_year) or (vt is not None and vt < as_of_year)):
            continue
        prov = str(c.get("provenance", "")).lower()
        weight = 1.0 if c.get("verified") is True else (0.9 if any(t in prov for t in _AUTH_TOKENS) else 0.5)
        norm.append({"i": i, "key": (c["subject"].strip().lower(), c["predicate"].strip().lower()),
                     "obj": c["object"].strip().lower(), "raw_obj": c["object"], "vf": vf, "vt": vt,
                     "score": round(conf * weight, 6)})
    groups: dict[tuple, list[dict]] = {}
    for n in norm:
        groups.setdefault(n["key"], []).append(n)
    conflicts = []
    for key in sorted(groups):
        g = groups[key]
        involved: set[int] = set()
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                a, b = g[x], g[y]
                if a["obj"] == b["obj"]:
                    continue
                lo = max([v for v in (a["vf"], b["vf"]) if v is not None], default=None)
                hi = min([v for v in (a["vt"], b["vt"]) if v is not None], default=None)
                if lo is None or hi is None or lo <= hi:
                    involved |= {x, y}
        if not involved:
            continue
        best: dict[str, tuple[float, str]] = {}
        for x in sorted(involved):
            o = g[x]
            if o["obj"] not in best or o["score"] > best[o["obj"]][0]:
                best[o["obj"]] = (o["score"], o["raw_obj"])
        ranked = sorted(best.values(), key=lambda t: (-t[0], t[1]))
        margin = round(ranked[0][0] - ranked[1][0], 6)
        resolved = margin >= min_margin
        conflicts.append({
            "subject": key[0], "predicate": key[1], "claim_indices": sorted(g[x]["i"] for x in involved),
            "objects": [r[1] for r in ranked], "status": "resolved" if resolved else "unresolved",
            "winner": ranked[0][1] if resolved else None, "margin": margin})
    return {"has_contradictions": bool(conflicts), "conflicts": conflicts, "claims_considered": len(norm)}


def _rref(aug: list[list[Fraction]], ncols: int) -> tuple[list[list[Fraction]], list[int]]:
    rows = [r[:] for r in aug]
    pivots: list[int] = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = 1 / rows[r][c]
        rows[r] = [x * inv for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
        if r == len(rows):
            break
    return rows, pivots


def _p_linear_system(A: list, b: list) -> dict[str, Any]:
    M = _matrix(A, "A")
    if not isinstance(b, list) or len(b) != len(M):
        raise ValueError("b must have one entry per row of A")
    n = len(M[0])
    aug = [row + [_frac(bi, "b")] for row, bi in zip(M, b)]
    red, piv = _rref(aug, n)
    for row in red:
        if all(x == 0 for x in row[:n]) and row[n] != 0:
            return {"status": "inconsistent", "rank": len(piv), "solution": None, "free_variables": []}
    if len(piv) == n:
        sol = [red[i][n] for i in range(n)]
        return {"status": "unique", "rank": n, "solution": [_fstr(x) for x in sol], "free_variables": []}
    return {"status": "singular", "rank": len(piv), "solution": None,
            "free_variables": [c for c in range(n) if c not in piv]}


def _p_crypto(op: str, message: str, key: str = "", expected: str = "") -> dict[str, Any]:
    msg = message.encode("utf-8")
    if op == "digest":
        d = hashlib.sha256(msg).hexdigest()
        return {"digest": d, "valid": hmac.compare_digest(d, expected.lower()) if expected else None}
    if op in ("hmac_sign", "hmac_verify"):
        if not key:
            raise ValueError("key is required for HMAC operations")
        d = hmac.new(key.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        if op == "hmac_verify":
            if not expected:
                raise ValueError("expected is required for hmac_verify")
            return {"digest": d, "valid": hmac.compare_digest(d, expected.lower())}
        return {"digest": d, "valid": None}
    raise ValueError(f"unknown op {op!r}")


_NESTED_QUANT_RE = re.compile(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,\d*\})")


def _p_regex(pattern: str, text: str, mode: str = "search", max_pattern_length: int = 200) -> dict[str, Any]:
    empty = {"matched": False, "match": None, "span": None, "groups": [], "groupdict": {}}
    if len(pattern) > max_pattern_length:
        return {"safe": False, "reason": "pattern too long", **empty}
    if len(text) > 100_000:
        return {"safe": False, "reason": "text too long", **empty}
    if _NESTED_QUANT_RE.search(pattern):
        return {"safe": False, "reason": "nested quantifier (catastrophic backtracking risk)", **empty}
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    if mode not in ("search", "match", "fullmatch"):
        raise ValueError(f"unknown mode {mode!r}")
    m = getattr(rx, mode)(text)
    if m is None:
        return {"safe": True, "reason": "", **empty}
    return {"safe": True, "reason": "", "matched": True, "match": m.group(0), "span": list(m.span()),
            "groups": list(m.groups()), "groupdict": m.groupdict()}


def _p_dag_topo(edges: list, nodes: Optional[list] = None) -> dict[str, Any]:
    es = _edges(edges, with_weight=False)
    all_nodes = set(nodes or [])
    adj: dict[Any, list] = {}
    indeg: dict[Any, int] = {}
    for u, v, _ in es:
        all_nodes |= {u, v}
        adj.setdefault(u, []).append(v)
    for n in all_nodes:
        indeg[n] = 0
    for u, v, _ in es:
        indeg[v] += 1
    heap = [(_nkey(n), n) for n in all_nodes if indeg[n] == 0]
    heapq.heapify(heap)
    order: list = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (_nkey(v), v))
    if len(order) == len(all_nodes):
        return {"is_dag": True, "order": order, "cycle": [], "remaining": []}
    done = set(order)
    remaining = {n for n in all_nodes if n not in done}
    preds: dict[Any, list] = {}
    for u, v, _ in es:
        if u in remaining and v in remaining:
            preds.setdefault(v, []).append(u)
    cur = min(remaining, key=_nkey)
    seen: dict[Any, int] = {}
    walk: list = []
    while cur not in seen:
        seen[cur] = len(walk)
        walk.append(cur)
        cur = min(preds[cur], key=_nkey)
    cycle = walk[seen[cur]:][::-1]
    return {"is_dag": False, "order": order, "cycle": cycle,
            "remaining": sorted(remaining, key=_nkey)}


def _p_combinatorics(op: str, n: int = 0, r: int = 0, population: int = 0, successes: int = 0,
                     draws: int = 0, observed: int = 0) -> dict[str, Any]:
    def pack(f: Fraction) -> dict[str, Any]:
        return {"value": _fstr(f), "numerator": f.numerator, "denominator": f.denominator,
                "float": float(f) if f.numerator < 10 ** 300 else None}

    if op == "factorial":
        if not 0 <= n <= 5000:
            raise ValueError("factorial requires 0 <= n <= 5000")
        return pack(Fraction(math.factorial(n)))
    if op in ("nCr", "nPr"):
        if not (0 <= r <= n <= 100000):
            raise ValueError("requires 0 <= r <= n <= 100000")
        return pack(Fraction(math.comb(n, r) if op == "nCr" else math.perm(n, r)))
    if op == "hypergeometric":
        if not (0 <= successes <= population <= 100000 and 0 <= draws <= population):
            raise ValueError("invalid hypergeometric parameters")
        if not (max(0, draws - (population - successes)) <= observed <= min(draws, successes)):
            return pack(Fraction(0))
        num = math.comb(successes, observed) * math.comb(population - successes, draws - observed)
        return pack(Fraction(num, math.comb(population, draws)))
    raise ValueError(f"unknown op {op!r}")


def _p_sat(num_vars: int, clauses: list, decision_budget: int = 200000) -> dict[str, Any]:
    if not 0 <= num_vars <= 200 or len(clauses) > 5000:
        raise ValueError("formula too large")
    cl: list[list[int]] = []
    for c in clauses:
        if not isinstance(c, list):
            raise ValueError("clauses must be lists of literals")
        for lit in c:
            if isinstance(lit, bool) or not isinstance(lit, int) or lit == 0 or abs(lit) > num_vars:
                raise ValueError(f"invalid literal {lit!r}")
        cl.append(list(dict.fromkeys(c)))
    budget = [decision_budget]

    def solve(assign: dict[int, bool]) -> Optional[dict[int, bool]]:
        assign = dict(assign)
        while True:  # unit propagation
            unit = None
            for c in cl:
                sat, free = False, []
                for lit in c:
                    v = assign.get(abs(lit))
                    if v is None:
                        free.append(lit)
                    elif v == (lit > 0):
                        sat = True
                        break
                if sat:
                    continue
                if not free:
                    return None
                if len(free) == 1 and unit is None:
                    unit = free[0]
            if unit is None:
                break
            assign[abs(unit)] = unit > 0
        pick = None
        for c in cl:
            if not any(assign.get(abs(l)) == (l > 0) for l in c):
                pick = next(abs(l) for l in c if abs(l) not in assign)
                break
        if pick is None:
            return assign
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError("SAT decision budget exhausted")
        for val in (True, False):
            res = solve({**assign, pick: val})
            if res is not None:
                return res
        return None

    res = solve({})
    if res is None:
        return {"satisfiable": False, "assignment": None}
    full = {str(v): res.get(v, False) for v in range(1, num_vars + 1)}
    if not all(any(full[str(abs(l))] == (l > 0) for l in c) for c in cl):
        raise RuntimeError("internal error: SAT witness failed self-check")
    return {"satisfiable": True, "assignment": full}


def _p_matrix_rank_det(matrix: list) -> dict[str, Any]:
    M = _matrix(matrix)
    _, piv = _rref([r[:] for r in M], len(M[0]))
    rank = len(piv)
    det = None
    if len(M) == len(M[0]):
        a = [r[:] for r in M]
        n, det, sign = len(a), Fraction(1), 1
        for c in range(n):
            p = next((i for i in range(c, n) if a[i][c] != 0), None)
            if p is None:
                det = Fraction(0)
                break
            if p != c:
                a[c], a[p] = a[p], a[c]
                sign = -sign
            det *= a[c][c]
            for i in range(c + 1, n):
                f = a[i][c] / a[c][c]
                a[i] = [x - f * y for x, y in zip(a[i], a[c])]
        det *= sign
    return {"rank": rank, "determinant": None if det is None else _fstr(det),
            "is_singular": None if det is None else det == 0, "shape": [len(M), len(M[0])]}


_SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")


def _semver_parse(s: str) -> tuple:
    m = _SEMVER_RE.match(s.strip())
    if not m:
        raise ValueError(f"invalid semantic version {s!r}")
    pre = tuple(m.group(4).split(".")) if m.group(4) else ()
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), pre, m.group(5) or "")


def _semver_cmp(a: tuple, b: tuple) -> int:
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    pa, pb = a[3], b[3]
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for x, y in zip(pa, pb):
        if x == y:
            continue
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn:
            return -1 if int(x) < int(y) else 1
        if xn != yn:
            return -1 if xn else 1
        return -1 if x < y else 1
    return (len(pa) > len(pb)) - (len(pa) < len(pb))


_CONSTRAINT_RE = re.compile(r"(>=|<=|==|=|>|<|\^|~)?\s*(v?[0-9][0-9A-Za-z.+\-]*)")


def _partial(s: str) -> tuple[tuple, int]:
    body = s.lstrip("v")
    core = re.split(r"[-+]", body, maxsplit=1)[0]
    parts = core.split(".")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"invalid version in constraint {s!r}")
    n = len(parts)
    full = ".".join(parts + ["0"] * (3 - n)) + body[len(core):]
    return _semver_parse(full), n


def _comparators(constraint: str) -> list[list[tuple[str, tuple]]]:
    ors = []
    for alt in constraint.split("||"):
        alt = alt.strip()
        if not alt:
            raise ValueError("empty constraint")
        comps: list[tuple[str, tuple]] = []
        pos = 0
        for m in _CONSTRAINT_RE.finditer(alt):
            if alt[pos:m.start()].strip(" ,"):
                raise ValueError(f"cannot parse constraint {constraint!r}")
            pos = m.end()
            op = m.group(1) or "=="
            op = "==" if op == "=" else op
            v, parts = _partial(m.group(2))
            if op == "^":
                if v[0] > 0 or parts == 1:
                    up = (v[0] + 1, 0, 0, (), "")
                elif v[1] > 0 or parts == 2:
                    up = (0, v[1] + 1, 0, (), "")
                else:
                    up = (0, 0, v[2] + 1, (), "")
                comps += [(">=", v), ("<", up)]
            elif op == "~":
                up = (v[0] + 1, 0, 0, (), "") if parts == 1 else (v[0], v[1] + 1, 0, (), "")
                comps += [(">=", v), ("<", up)]
            else:
                comps.append((op, v))
        if alt[pos:].strip(" ,") or not comps:
            raise ValueError(f"cannot parse constraint {constraint!r}")
        ors.append(comps)
    return ors


def _semver_satisfies(v: tuple, ors: list[list[tuple[str, tuple]]], include_pre: bool) -> bool:
    if v[3] and not include_pre:
        return False
    ops = {">=": lambda c: c >= 0, "<=": lambda c: c <= 0, ">": lambda c: c > 0, "<": lambda c: c < 0,
           "==": lambda c: c == 0}
    return any(all(ops[op](_semver_cmp(v, ref)) for op, ref in alt) for alt in ors)


def _p_semver(version: str, constraint: str = "", candidates: Optional[list] = None,
              include_prerelease: bool = False) -> dict[str, Any]:
    v = _semver_parse(version)
    parsed = {"major": v[0], "minor": v[1], "patch": v[2], "prerelease": list(v[3]), "build": v[4]}
    out: dict[str, Any] = {"parsed": parsed, "satisfies": None, "max_satisfying": None,
                           "sorted_candidates": []}
    cs: list[tuple[str, tuple]] = []
    if candidates:
        cs = sorted(((c, _semver_parse(c)) for c in candidates),
                    key=cmp_to_key(lambda a, b: _semver_cmp(a[1], b[1])))
        out["sorted_candidates"] = [c for c, _ in cs]
    if constraint:
        ors = _comparators(constraint)
        out["satisfies"] = _semver_satisfies(v, ors, include_prerelease)
        if cs:
            ok = [c for c, pv in cs if _semver_satisfies(pv, ors, include_prerelease)]
            out["max_satisfying"] = ok[-1] if ok else None
    return out


def _p_wilson(passes: int, total: int, confidence: float = 0.95, null_p: Any = None) -> dict[str, Any]:
    if total < 1 or not 0 <= passes <= total:
        raise ValueError("require total >= 1 and 0 <= passes <= total")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    z = statistics.NormalDist().inv_cdf((1 + confidence) / 2)
    p, n = Fraction(passes, total), Fraction(total)
    z2 = Fraction(z) ** 2
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = Fraction(z) * Fraction(math.sqrt(float(p * (1 - p) / n + z2 / (4 * n * n)))) / denom
    out = {"point_estimate": float(p), "lower": round(float(center - margin), 12),
           "upper": round(float(center + margin), 12), "z": round(z, 12), "z_vs_null": None}
    if null_p is not None:
        p0 = _frac(null_p, "null_p")
        if not 0 < p0 < 1:
            raise ValueError("null_p must be in (0, 1)")
        out["z_vs_null"] = round((float(p) - float(p0)) / math.sqrt(float(p0 * (1 - p0) / n)), 12)
    return out


def _arr(items: Optional[dict] = None, **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "array", **kw}
    if items is not None:
        d["items"] = items
    return d


def _universal_specs() -> list[dict[str, Any]]:
    S = {"type": "string"}
    I = {"type": "integer"}
    B = {"type": "boolean"}
    N = {"type": "number"}
    NUM = {"type": _NUM}
    NODE = {"type": ["string", "integer"]}
    EDGES = _arr({"type": "array"})
    return [
        dict(id="CERE-MATH-000001", name="exact_rational_arithmetic", level="L0_primitive", fn=_p_exact_rational,
             desc="Exact rational arithmetic (add, sub, mul, div, pow) with Fraction; returns numerator, denominator and simplified string.",
             schema=_obj({"op": {"type": "string", "enum": ["add", "sub", "mul", "div", "pow"]}, "a": NUM, "b": NUM},
                         ["op", "a", "b"]), prims=["fractions.Fraction"]),
        dict(id="CERE-MATH-000002", name="modular_arithmetic_crt", level="L1_composition", fn=_p_modular,
             desc="Modular exponentiation, modular inverse and Chinese Remainder Theorem for pairwise coprime moduli.",
             schema=_obj({"op": {"type": "string", "enum": ["modexp", "modinv", "crt"]}, "base": I, "exp": I,
                          "modulus": I, "value": I, "remainders": _arr(I), "moduli": _arr(I)}, ["op"]),
             prims=["pow", "math.gcd"]),
        dict(id="CERE-REASON-000003", name="dijkstra_shortest_path", level="L2_algorithm", fn=_p_dijkstra,
             desc="Dijkstra shortest path on a non-negative weighted directed graph; returns distance and exact node path.",
             schema=_obj({"edges": EDGES, "source": NODE, "target": NODE}, ["edges", "source", "target"]),
             prims=["heapq"]),
        dict(id="CERE-REASON-000004", name="bellman_ford_shortest_path", level="L2_algorithm", fn=_p_bellman_ford,
             desc="Bellman-Ford shortest path supporting negative weights and detecting reachable negative cycles.",
             schema=_obj({"edges": EDGES, "source": NODE, "target": NODE}, ["edges", "source"]), prims=["relaxation"]),
        dict(id="CERE-REASON-000005", name="interval_schedule_solver", level="L2_algorithm", fn=_p_interval_schedule,
             desc="Weighted/unweighted interval scheduling DP returning the maximum weight/count non-overlapping subset.",
             schema=_obj({"intervals": EDGES}, ["intervals"]), prims=["dynamic_programming", "bisect"]),
        dict(id="CERE-REASON-000006", name="temporal_interval_overlap", level="L1_composition", fn=_p_temporal_overlap,
             desc="Exact temporal interval overlap, union and duration calculator for numeric or ISO-8601 intervals.",
             schema=_obj({"a": _arr(), "b": _arr()}, ["a", "b"]), prims=["fractions.Fraction", "datetime"]),
        dict(id="CERE-REASON-000007", name="ast_invariant_checker", level="L4_verifier", fn=_p_ast_checker,
             desc="Python AST structural and safety invariant checker: dangerous calls/imports, cyclomatic complexity, signatures.",
             schema=_obj({"source": S, "max_complexity": I, "forbid_imports": B, "required_signatures": {"type": "object"}},
                         ["source"]), prims=["ast"]),
        dict(id="CERE-MATH-000008", name="dimensional_unit_converter", level="L1_composition", fn=_p_unit_convert,
             desc="Exact physical unit conversion with dimensional compatibility checks (length, mass, time, temperature, data, speed, energy).",
             schema=_obj({"value": NUM, "from_unit": S, "to_unit": S}, ["value", "from_unit", "to_unit"]),
             prims=["fractions.Fraction"]),
        dict(id="CERE-REASON-000009", name="contradiction_resolver", level="L4_verifier", fn=_p_contradiction_resolver,
             desc="Temporal and provenance-weighted contradiction detector/resolver over structured claim dictionaries.",
             schema=_obj({"claims": _arr({"type": "object"}), "as_of_year": {"type": ["integer", "null"]},
                          "min_margin": N}, ["claims"]), prims=["interval_overlap"]),
        dict(id="CERE-MATH-000010", name="exact_linear_system_solver", level="L3_solver", fn=_p_linear_system,
             desc="Exact Gaussian elimination over Fractions solving Ax=b; reports unique, singular or inconsistent.",
             schema=_obj({"A": EDGES, "b": _arr()}, ["A", "b"]), prims=["fractions.Fraction"]),
        dict(id="CERE-REASON-000011", name="crypto_digest_hmac_verifier", level="L1_composition", fn=_p_crypto,
             desc="SHA-256 digest and constant-time HMAC-SHA256 sign/verify.",
             schema=_obj({"op": {"type": "string", "enum": ["digest", "hmac_sign", "hmac_verify"]}, "message": S,
                          "key": S, "expected": S}, ["op", "message"]), prims=["hashlib", "hmac"]),
        dict(id="CERE-REASON-000012", name="regex_boundary_validator", level="L1_composition", fn=_p_regex,
             desc="Regex match/fullmatch/search with capture extraction and pattern safety and length guard.",
             schema=_obj({"pattern": S, "text": S, "mode": {"type": "string", "enum": ["search", "match", "fullmatch"]},
                          "max_pattern_length": {"type": "integer", "minimum": 1, "maximum": 1000}},
                         ["pattern", "text"]), prims=["re"]),
        dict(id="CERE-REASON-000013", name="dag_topological_validator", level="L2_algorithm", fn=_p_dag_topo,
             desc="Kahn topological sort and cycle detector for dependency graphs.",
             schema=_obj({"edges": EDGES, "nodes": _arr(NODE)}, ["edges"]), prims=["heapq"]),
        dict(id="CERE-MATH-000014", name="exact_combinatorics_solver", level="L1_composition", fn=_p_combinatorics,
             desc="Exact nCr, nPr, factorial and hypergeometric rational probability.",
             schema=_obj({"op": {"type": "string", "enum": ["nCr", "nPr", "factorial", "hypergeometric"]}, "n": I,
                          "r": I, "population": I, "successes": I, "draws": I, "observed": I}, ["op"]),
             prims=["math.comb", "math.perm"]),
        dict(id="CERE-REASON-000015", name="boolean_sat_checker", level="L3_solver", fn=_p_sat,
             desc="Exact CNF satisfiability via DPLL with unit propagation; returns satisfiable and a witness assignment.",
             schema=_obj({"num_vars": {"type": "integer", "minimum": 0}, "clauses": EDGES,
                          "decision_budget": {"type": "integer", "minimum": 1}}, ["num_vars", "clauses"]),
             prims=["dpll"]),
        dict(id="CERE-MATH-000016", name="matrix_exact_rank_det", level="L3_solver", fn=_p_matrix_rank_det,
             desc="Exact matrix rank and determinant by Fraction row reduction.",
             schema=_obj({"matrix": EDGES}, ["matrix"]), prims=["fractions.Fraction"]),
        dict(id="CERE-REASON-000017", name="semver_constraint_solver", level="L1_composition", fn=_p_semver,
             desc="Parse SemVer and resolve >=, <=, >, <, ==, ^ and ~ constraints over candidate versions.",
             schema=_obj({"version": S, "constraint": S, "candidates": _arr(S), "include_prerelease": B},
                         ["version"]), prims=["re"]),
        dict(id="CERE-MATH-000018", name="statistical_wilson_bound", level="L2_algorithm", fn=_p_wilson,
             desc="Wilson score confidence interval and z-score for pass/total counts.",
             schema=_obj({"passes": I, "total": I, "confidence": {"type": "number", "minimum": 0.5, "maximum": 0.999999},
                          "null_p": NUM}, ["passes", "total"]), prims=["statistics.NormalDist"]),
    ]


def build_default_universal_library() -> ReasoningLibrary:
    """Library of 18 verified, executable L0-L4 universal primitives."""
    lib = ReasoningLibrary()
    for s in _universal_specs():
        lib.register(make_asset(
            s["id"], s["name"], s["level"], s["schema"], description=s["desc"], callable_fn=s["fn"],
            primitives=s["prims"], donor_provenance="cere-native-universal-v1", verification_passed=True,
            preconditions=["pure-python", "deterministic"]))
    return lib


# ======================================================================================
# 7. Keystone #1 v4 manifest importer
# ======================================================================================
_DIGEST_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{64}$")
_LEVEL_BY_PREFIX = {"l0": "L0_primitive", "l1": "L1_composition", "l2": "L2_algorithm", "l3": "L3_solver",
                    "l4": "L4_verifier", "l5": "L5_meta"}


def import_keystone_manifest(manifest_path: "str | Path", library: Optional[ReasoningLibrary] = None) -> dict[str, Any]:
    """Import Keystone v4 ``synthesized_mcp_tools.json`` as ``CERE-REASON-KS-NNNN`` assets.

    Fail closed: malformed tool records are listed in ``rejected`` and never registered.
    Imported assets are metadata-pinned (SHA-256) and are *not* executable in this process.
    """
    path = Path(manifest_path)
    lib = library if library is not None else ReasoningLibrary()
    base: dict[str, Any] = {"manifest_path": str(path), "imported_count": 0, "skipped_count": 0,
                            "asset_ids": [], "rejected": [], "library": lib, "imported_at_et": now_et()}
    if not path.exists():
        return {**base, "status": "missing_manifest"}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {**base, "status": "invalid_manifest", "error": f"{type(exc).__name__}: {exc}"}
    tools = doc.get("tools") if isinstance(doc, dict) else None
    if not isinstance(tools, list):
        return {**base, "status": "invalid_manifest", "error": "manifest has no 'tools' array"}
    base["schema"] = doc.get("schema")
    base["tool_count_declared"] = doc.get("tool_count")
    seq = 0
    for aid in list(lib._assets):  # continue numbering after existing KS ids
        m = re.match(r"^CERE-REASON-KS-(\d+)$", aid)
        if m:
            seq = max(seq, int(m.group(1)))
    for idx, tool in enumerate(tools):
        reasons: list[str] = []
        name = tool.get("name") if isinstance(tool, dict) else None
        meta: dict[str, Any] = {}
        if not isinstance(tool, dict):
            reasons.append("tool record is not an object")
        else:
            if not isinstance(name, str) or not name.strip():
                reasons.append("missing name")
            schema = tool.get("inputSchema")
            if not isinstance(schema, dict) or schema.get("type") != "object" \
                    or not isinstance(schema.get("properties", {}), dict):
                reasons.append("invalid inputSchema")
            raw_meta = tool.get("x_cere_metadata")
            if not isinstance(raw_meta, dict):
                reasons.append("missing x_cere_metadata")
            else:
                meta = raw_meta
            for k in ("module_sha256", "signature_sha256", "verification_digest"):
                if not isinstance(meta.get(k), str) or not _DIGEST_RE.match(meta[k]):
                    reasons.append(f"missing or malformed {k}")
            if not isinstance(meta.get("entry_fn"), str) or not meta.get("entry_fn"):
                reasons.append("missing entry_fn")
            if isinstance(name, str) and name in lib._by_name:
                reasons.append("duplicate name already registered")
        if reasons:
            base["rejected"].append({"index": idx, "name": name if isinstance(name, str) else None,
                                     "reasons": reasons})
            continue
        seq += 1
        lvl_key = str(meta.get("extraction_level", "")).lower()[:2]
        level = _LEVEL_BY_PREFIX.get(lvl_key, "L2_algorithm")
        prov = (f"keystone1-v4:{meta.get('capability_id', '')}:module={meta['module_sha256']}:"
                f"signature={meta['signature_sha256']}:verification={meta['verification_digest']}")
        asset = make_asset(
            f"CERE-REASON-KS-{seq:04d}", name, level, tool["inputSchema"],
            description=str(tool.get("description", "")), entry_fn=meta["entry_fn"], portability="adapted",
            primitives=[str(meta.get("domain", "")), str(meta.get("library", ""))],
            donor_provenance=prov, verification_passed=True,
            preconditions=["metadata-only import; executable lives in the Keystone module"])
        lib.register(asset)
        base["asset_ids"].append(asset.asset_id)
    base["imported_count"] = len(base["asset_ids"])
    base["skipped_count"] = len(base["rejected"])
    base["status"] = "ok" if not base["rejected"] else ("partial" if base["asset_ids"] else "all_rejected")
    return base


# ======================================================================================
# 8. Reasoning IR
# ======================================================================================
VALID_IR_OPS = frozenset({"invoke_asset", "query_knowledge", "branch_condition", "parallel_hypotheses",
                          "verify_gate", "fallback_recover"})
_COND_OPS = frozenset({"==", "!=", "<", "<=", ">", ">=", "in", "contains", "is_truthy", "not_none"})


@dataclass
class ReasoningIrNode:
    node_id: str
    op: str
    asset_id: Optional[str] = None
    args: dict[str, Any] = field(default_factory=dict)
    output_key: Optional[str] = None
    next_node: Optional[str] = None
    condition: Optional[dict[str, Any]] = None
    on_true: Optional[str] = None
    on_false: Optional[str] = None
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    fallback_asset_id: Optional[str] = None
    fallback_args: dict[str, Any] = field(default_factory=dict)
    fallback_value: Any = None
    on_error: Optional[str] = None
    knowledge_query: Optional[dict[str, Any]] = None


@dataclass
class ReasoningIrGraph:
    graph_id: str
    entry_node: str
    nodes: dict[str, ReasoningIrNode]
    max_steps: int = 32
    max_seconds: float = 5.0

    def validate(self) -> None:
        problems: list[str] = []
        if self.entry_node not in self.nodes:
            problems.append(f"entry_node {self.entry_node!r} does not exist")
        if not isinstance(self.max_steps, int) or isinstance(self.max_steps, bool) or self.max_steps < 1:
            problems.append("max_steps must be an integer >= 1")
        if not isinstance(self.max_seconds, (int, float)) or self.max_seconds < 0:
            problems.append("max_seconds must be >= 0")
        for nid, n in self.nodes.items():
            if n.node_id != nid:
                problems.append(f"node key {nid!r} != node_id {n.node_id!r}")
            if n.op not in VALID_IR_OPS:
                problems.append(f"node {nid}: invalid op {n.op!r}")
            for ref_name in ("next_node", "on_true", "on_false", "on_error"):
                tgt = getattr(n, ref_name)
                if tgt is not None and tgt not in self.nodes:
                    problems.append(f"node {nid}: {ref_name} -> unknown node {tgt!r}")
            if n.op == "invoke_asset" and not n.asset_id:
                problems.append(f"node {nid}: invoke_asset requires asset_id")
            if n.op == "verify_gate" and n.on_true is not None and n.next_node is not None:
                problems.append(f"node {nid}: verify_gate sets both on_true and next_node (ambiguous)")
            if n.op in ("branch_condition", "verify_gate"):
                c = n.condition
                if not isinstance(c, dict) or c.get("op") not in _COND_OPS:
                    problems.append(f"node {nid}: invalid or missing condition")
            if n.op == "parallel_hypotheses" and not n.hypotheses:
                problems.append(f"node {nid}: parallel_hypotheses requires hypotheses")
            if n.op == "query_knowledge" and not isinstance(n.knowledge_query, dict):
                problems.append(f"node {nid}: query_knowledge requires knowledge_query")
        if problems:
            raise ValueError("invalid reasoning IR graph: " + "; ".join(problems))


@dataclass
class ReasoningIrTraceEntry:
    step: int
    node_id: str
    op: str
    status: str
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp_et: str = field(default_factory=now_et)


@dataclass
class ReasoningIrExecutionResult:
    graph_id: str
    status: str
    verified: bool
    context: dict[str, Any]
    trace: list[ReasoningIrTraceEntry]
    steps: int
    elapsed_seconds: float
    error: Optional[str] = None
    gates_passed: int = 0
    gates_failed: int = 0
    recoveries: int = 0
    started_at_et: str = ""
    finished_at_et: str = ""


class _IrError(Exception):
    pass


def _walk_ref(path: str, ctx: dict[str, Any]) -> Any:
    parts = path.split(".")
    if parts[0] not in ctx:
        raise _IrError(f"unresolved reference {path!r}")
    cur = ctx[parts[0]]
    for p in parts[1:]:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif isinstance(cur, (list, tuple)) and p.lstrip("-").isdigit() and -len(cur) <= int(p) < len(cur):
            cur = cur[int(p)]
        else:
            raise _IrError(f"unresolved reference {path!r} at {p!r}")
    return cur


def _resolve(v: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(v, dict):
        if set(v) == {"$ref"}:
            if not isinstance(v["$ref"], str):
                raise _IrError("$ref must be a string")
            return _walk_ref(v["$ref"], ctx)
        return {k: _resolve(x, ctx) for k, x in v.items()}
    if isinstance(v, list):
        return [_resolve(x, ctx) for x in v]
    return v


def _eval_condition(cond: dict[str, Any], ctx: dict[str, Any]) -> bool:
    op = cond.get("op")
    left = _resolve(cond.get("left"), ctx)
    right = _resolve(cond.get("right"), ctx)
    try:
        if op == "==":
            return bool(left == right)
        if op == "!=":
            return bool(left != right)
        if op == "<":
            return bool(left < right)
        if op == "<=":
            return bool(left <= right)
        if op == ">":
            return bool(left > right)
        if op == ">=":
            return bool(left >= right)
        if op == "in":
            return bool(left in right)
        if op == "contains":
            return bool(right in left)
        if op == "is_truthy":
            return bool(left)
        if op == "not_none":
            return left is not None
    except TypeError as exc:
        raise _IrError(f"condition type error: {exc}") from exc
    raise _IrError(f"unknown condition op {op!r}")


def _claim_to_dict(c: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(c) and not isinstance(c, type):
        return dataclasses.asdict(c)
    if isinstance(c, dict):
        return dict(c)
    return {k: getattr(c, k) for k in ("asset_id", "subject", "predicate", "object", "valid_from_year",
                                       "valid_to_year", "provenance_model_or_uri", "verification_status")
            if hasattr(c, k)}


class ReasoningIrExecutor:
    """Bounded executor for :class:`ReasoningIrGraph` programs."""

    def __init__(self, library: ReasoningLibrary, knowledge_graph: Optional[Any] = None) -> None:
        self.library = library
        self.knowledge_graph = knowledge_graph

    @staticmethod
    def _score(result: Any, score_key: Optional[str]) -> Optional[float]:
        if not score_key:
            return None
        try:
            val = _walk_ref("r." + score_key, {"r": result})
        except _IrError:
            return None
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    def _run_parallel(self, node: ReasoningIrNode, ctx: dict[str, Any]) -> dict[str, Any]:
        report: dict[str, Any] = {}
        best: Optional[tuple[Optional[float], str]] = None
        for i, h in enumerate(node.hypotheses):
            name = str(h.get("name", f"h{i}"))
            try:
                res = self.library.invoke(h["asset_id"], _resolve(h.get("args", {}), ctx))
                score = self._score(res, h.get("score_key"))
                report[name] = {"ok": True, "result": res, "score": score}
                if best is None:
                    best = (score, name)
                elif score is not None and (best[0] is None or score > best[0]):
                    best = (score, name)
            except Exception as exc:  # isolate per-hypothesis failures
                report[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "score": None}
        if best is None:
            raise _IrError("all hypotheses failed: " + "; ".join(f"{k}: {v['error']}" for k, v in report.items()))
        return {"hypotheses": report, "selected": best[1], "result": report[best[1]]["result"]}

    def _query(self, node: ReasoningIrNode, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        if self.knowledge_graph is None:
            raise _IrError("no knowledge_graph bound to executor")
        q = _resolve(node.knowledge_query or {}, ctx)
        if not isinstance(q.get("subject"), str):
            raise _IrError("knowledge_query.subject must be a string")
        claims = self.knowledge_graph.query_at_time(
            q["subject"], q.get("predicate"), q.get("as_of_year"), q.get("verified_only", True))
        return [_claim_to_dict(c) for c in claims]

    def execute(self, graph: ReasoningIrGraph, initial_context: Optional[dict[str, Any]] = None,
                max_steps: Optional[int] = None, max_seconds: Optional[float] = None) -> ReasoningIrExecutionResult:
        graph.validate()
        budget = graph.max_steps if max_steps is None else max_steps
        tbudget = graph.max_seconds if max_seconds is None else max_seconds
        ctx: dict[str, Any] = dict(initial_context or {})
        trace: list[ReasoningIrTraceEntry] = []
        t0 = time.monotonic()
        started = now_et()
        counts = {"steps": 0, "ok": 0, "bad": 0, "rec": 0}
        current: Optional[str] = graph.entry_node

        def finish(st: str, err: Optional[str] = None) -> ReasoningIrExecutionResult:
            return ReasoningIrExecutionResult(
                graph_id=graph.graph_id, status=st,
                verified=(st == "completed" and counts["bad"] == 0), context=ctx, trace=trace,
                steps=counts["steps"], elapsed_seconds=round(time.monotonic() - t0, 6), error=err,
                gates_passed=counts["ok"], gates_failed=counts["bad"], recoveries=counts["rec"],
                started_at_et=started, finished_at_et=now_et())

        while current is not None:
            if counts["steps"] >= budget:
                return finish("budget_exhausted", f"step budget of {budget} exhausted")
            if time.monotonic() - t0 > tbudget:
                return finish("timeout", f"time budget of {tbudget}s exceeded")
            node = graph.nodes[current]
            counts["steps"] += 1
            step = counts["steps"]
            key = node.output_key or node.node_id
            nxt = node.next_node
            try:
                if node.op == "invoke_asset":
                    try:
                        out = self.library.invoke(node.asset_id or "", _resolve(node.args, ctx))
                        trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "ok",
                                                           {"asset_id": node.asset_id}))
                    except Exception as exc:
                        if node.fallback_asset_id is None and node.fallback_value is None:
                            raise
                        out = (self.library.invoke(node.fallback_asset_id, _resolve(node.fallback_args, ctx))
                               if node.fallback_asset_id else node.fallback_value)
                        counts["rec"] += 1
                        trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "recovered", {
                            "error": f"{type(exc).__name__}: {exc}", "fallback_asset_id": node.fallback_asset_id}))
                    ctx[key] = out
                elif node.op == "query_knowledge":
                    ctx[key] = self._query(node, ctx)
                    trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "ok",
                                                       {"claims": len(ctx[key])}))
                elif node.op == "branch_condition":
                    taken = _eval_condition(node.condition or {}, ctx)
                    ctx[key] = taken
                    nxt = node.on_true if taken else node.on_false
                    trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "ok", {"taken": taken}))
                elif node.op == "parallel_hypotheses":
                    ctx[key] = self._run_parallel(node, ctx)
                    trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "ok",
                                                       {"selected": ctx[key]["selected"]}))
                elif node.op == "verify_gate":
                    passed = _eval_condition(node.condition or {}, ctx)
                    ctx[key] = passed
                    if passed:
                        counts["ok"] += 1
                        trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "gate_passed"))
                        nxt = node.on_true if node.on_true is not None else node.next_node
                    else:
                        counts["bad"] += 1
                        trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "gate_failed"))
                        if node.on_false is None:
                            return finish("verification_failed", f"verify gate {node.node_id} failed")
                        ctx["_last_error"] = f"verify gate {node.node_id} failed"
                        nxt = node.on_false
                elif node.op == "fallback_recover":
                    if node.fallback_asset_id:
                        ctx[key] = self.library.invoke(node.fallback_asset_id, _resolve(node.fallback_args, ctx))
                    else:
                        ctx[key] = _resolve(node.fallback_value, ctx)
                    counts["rec"] += 1
                    trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "recovered", {
                        "recovered_from": ctx.get("_last_error"), "fallback_asset_id": node.fallback_asset_id}))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                trace.append(ReasoningIrTraceEntry(step, node.node_id, node.op, "error", {"error": msg}))
                if node.on_error is None:
                    return finish("error", msg)
                ctx["_last_error"] = msg
                nxt = node.on_error
            current = nxt
        return finish("completed")


# ======================================================================================
# 9. UCU-20: Unseen Capability Utilization benchmark
# ======================================================================================
@dataclass
class UcuCapabilitySpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    output_required: list[str]
    asset_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema,
                "output_required": list(self.output_required), "asset_id": self.asset_id}


def _hx(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _u_temporal_drift(samples: list, tolerance_ms: Any) -> dict[str, Any]:
    if len(samples) < 2:
        raise ValueError("need at least two [local, reference] samples")
    (l0, r0), (l1, r1) = ([_frac(x) for x in samples[0]], [_frac(x) for x in samples[-1]])
    if r1 <= r0:
        raise ValueError("reference time must increase")
    rate = ((l1 - l0) - (r1 - r0)) / (r1 - r0)
    tol = _frac(tolerance_ms) / 1000
    window = None if rate == 0 else round(float(tol / abs(rate)), 6)
    return {"drift_ppm": round(float(rate * 10 ** 6), 6), "seconds_until_tolerance": window}


def _u_dependency_cut(edges: list, source: Any, sink: Any) -> dict[str, Any]:
    cap: dict[tuple, Fraction] = {}
    for u, v, c in _edges(edges):
        if c < 0:
            raise ValueError("capacity must be non-negative")
        cap[(u, v)] = cap.get((u, v), Fraction(0)) + c
    if source == sink:
        raise ValueError("source and sink must differ")
    res = dict(cap)
    for (u, v) in list(cap):
        res.setdefault((v, u), Fraction(0))
    adj: dict[Any, list] = {}
    for (u, v) in res:
        adj.setdefault(u, []).append(v)
    for u in adj:
        adj[u].sort(key=_nkey)
    flow = Fraction(0)
    while True:
        par: dict[Any, Any] = {source: None}
        dq = deque([source])
        while dq and sink not in par:
            u = dq.popleft()
            for v in adj.get(u, []):
                if v not in par and res[(u, v)] > 0:
                    par[v] = u
                    dq.append(v)
        if sink not in par:
            break
        b, v = None, sink
        while par[v] is not None:
            r = res[(par[v], v)]
            b = r if b is None or r < b else b
            v = par[v]
        v = sink
        while par[v] is not None:
            res[(par[v], v)] -= b
            res[(v, par[v])] += b
            v = par[v]
        flow += b
    side = set(par)
    cut = sorted(([u, v] for (u, v), c in cap.items() if u in side and v not in side and c > 0),
                 key=lambda e: (_nkey(e[0]), _nkey(e[1])))
    return {"min_cut_weight": _fout(flow), "cut_edges": cut}


def _u_merkle(leaf: str, index: int, path: list, root: str) -> dict[str, Any]:
    if index < 0 or len(path) > 64:
        raise ValueError("invalid index or path")
    h = _hx(b"\x00" + leaf.encode("utf-8"))
    idx = index
    for sib in path:
        try:
            sb = bytes.fromhex(sib)
        except ValueError as exc:
            raise ValueError("path elements must be hex") from exc
        hb = bytes.fromhex(h)
        h = _hx(b"\x01" + hb + sb) if idx % 2 == 0 else _hx(b"\x01" + sb + hb)
        idx //= 2
    return {"valid": hmac.compare_digest(h, root.lower()) and idx == 0, "computed_root": h}


def _u_effective_rank(singular_values: list) -> dict[str, Any]:
    vals = [float(_frac(v)) for v in singular_values]
    if not vals or any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError("need non-negative singular values with positive sum")
    tot = sum(vals)
    ent = -sum((v / tot) * math.log(v / tot) for v in vals if v > 0)
    er = math.exp(ent)
    return {"effective_rank": round(er, 6), "ratio": round(er / len(vals), 6)}


def _u_counterfactual(equations: dict, exogenous: dict, intervention: dict, outcome: str) -> dict[str, Any]:
    def solve(do: dict) -> dict[str, Fraction]:
        vals: dict[str, Fraction] = {k: _frac(v) for k, v in exogenous.items()}
        vals.update({k: _frac(v) for k, v in do.items()})
        pending = {k: v for k, v in equations.items() if k not in vals}
        while pending:
            progressed = False
            for node in sorted(pending):
                eq = pending[node]
                parents = eq.get("parents", {})
                if all(p in vals for p in parents):
                    vals[node] = _frac(eq.get("const", 0)) + sum(
                        (_frac(c) * vals[p] for p, c in parents.items()), Fraction(0))
                    del pending[node]
                    progressed = True
            if not progressed:
                raise ValueError("cyclic or under-specified structural equations")
        return vals

    base, cf = solve({}), solve(intervention)
    if outcome not in base:
        raise ValueError(f"unknown outcome variable {outcome!r}")
    return {"factual": _fout(base[outcome]), "counterfactual": _fout(cf[outcome]),
            "causal_effect": _fout(cf[outcome] - base[outcome])}


def _u_quorum(n: int, read_quorum: int, write_quorum: int) -> dict[str, Any]:
    if not (1 <= read_quorum <= n and 1 <= write_quorum <= n):
        raise ValueError("quorums must be within [1, n]")
    inter = read_quorum + write_quorum - n
    return {"min_intersection": inter, "slack": inter - 1,
            "strongly_consistent": inter >= 1 and 2 * write_quorum > n,
            "max_unavailable_reads": n - read_quorum, "max_unavailable_writes": n - write_quorum}


def _u_leaky_bucket(capacity: Any, leak_rate: Any, arrivals: list) -> dict[str, Any]:
    cap, rate = _frac(capacity), _frac(leak_rate)
    level, last = Fraction(0), None
    rejected: list[int] = []
    for i, (t, size) in enumerate(arrivals):
        t, size = _frac(t), _frac(size)
        if last is not None:
            if t < last:
                raise ValueError("arrival times must be non-decreasing")
            level = max(Fraction(0), level - rate * (t - last))
        last = t
        if level + size > cap:
            rejected.append(i)
        else:
            level += size
    return {"accepted_count": len(arrivals) - len(rejected), "rejected_count": len(rejected),
            "rejected_indices": rejected, "final_level": _fout(level)}


def _u_bipartite(left: list, edges: list) -> dict[str, Any]:
    adj: dict[Any, list] = {l: [] for l in left}
    for e in edges:
        if e[0] in adj:
            adj[e[0]].append(e[1])
    for l in adj:
        adj[l].sort(key=_nkey)
    match_r: dict[Any, Any] = {}

    def aug(u: Any, seen: set) -> bool:
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or aug(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    for u in sorted(adj, key=_nkey):
        aug(u, set())
    pairs = sorted(([l, r] for r, l in match_r.items()), key=lambda p: (_nkey(p[0]), _nkey(p[1])))
    return {"matching_size": len(pairs), "deficit": len(adj) - len(pairs), "matched_pairs": pairs}


def _u_vector_clock(initial_clock: dict, messages: list) -> dict[str, Any]:
    clock = {k: int(v) for k, v in initial_clock.items()}
    bad: list[int] = []
    for i, m in enumerate(messages):
        s, mc = m["sender"], m["clock"]
        ok = mc.get(s, 0) == clock.get(s, 0) + 1 and all(
            v <= clock.get(k, 0) for k, v in mc.items() if k != s)
        if not ok:
            bad.append(i)
        for k, v in mc.items():
            clock[k] = max(clock.get(k, 0), v)
    return {"causally_consistent": not bad, "violations": bad, "final_clock": dict(sorted(clock.items()))}


def _u_price_clearing(bids: list, asks: list) -> dict[str, Any]:
    B = sorted(([_frac(p), _frac(q)] for p, q in bids), key=lambda x: -x[0])
    A = sorted(([_frac(p), _frac(q)] for p, q in asks), key=lambda x: x[0])
    vol, lb, la, i, j = Fraction(0), None, None, 0, 0
    while i < len(B) and j < len(A) and B[i][0] >= A[j][0]:
        q = min(B[i][1], A[j][1])
        if q > 0:
            vol += q
            lb, la = B[i][0], A[j][0]
        B[i][1] -= q
        A[j][1] -= q
        if B[i][1] == 0:
            i += 1
        if A[j][1] == 0:
            j += 1
    price = None if lb is None or la is None else _fout((lb + la) / 2)
    return {"volume": _fout(vol), "clearing_price": price}


def _u_parity_syndrome(parity_check: list, received: list) -> dict[str, Any]:
    H = [[int(x) for x in r] for r in parity_check]
    if any(len(r) != len(received) for r in H) or any(x not in (0, 1) for r in H for x in r) \
            or any(x not in (0, 1) for x in received):
        raise ValueError("bits must be 0/1 and dimensions must agree")
    syn = [sum(h * x for h, x in zip(r, received)) % 2 for r in H]
    pos = None
    if any(syn):
        for c in range(len(received)):
            if [H[r][c] for r in range(len(H))] == syn:
                pos = c + 1
                break
    return {"syndrome": syn, "syndrome_weight": sum(syn), "is_codeword": not any(syn),
            "single_error_position": pos}


def _u_thermal(p_on_w: Any, k_w_per_c: Any, ambient_c: Any, max_c: Any, duty: Any) -> dict[str, Any]:
    p, k, amb, mx, d = (_frac(x) for x in (p_on_w, k_w_per_c, ambient_c, max_c, duty))
    if p <= 0 or k <= 0 or not 0 <= d <= 1 or mx <= amb:
        raise ValueError("invalid thermal parameters")
    max_duty = min(Fraction(1), (mx - amb) * k / p)
    ss = amb + d * p / k
    return {"max_duty_cycle": _fout(max_duty), "steady_state_c": _fout(ss), "within_budget": ss <= mx}


def _u_ledger(entries: list) -> dict[str, Any]:
    td = tc = 0
    per: dict[str, int] = {}
    for e in entries:
        d, c = e.get("debit", 0), e.get("credit", 0)
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (d, c)):
            raise ValueError("debit/credit must be non-negative integer cents")
        td += d
        tc += c
        per[str(e["txn"])] = per.get(str(e["txn"]), 0) + d - c
    bad = sorted(t for t, v in per.items() if v != 0)
    return {"balanced": td == tc and not bad, "total_debit": td, "total_credit": tc, "imbalanced_txns": bad}


def _u_log_odds(prior: Any, likelihood_ratios: list) -> dict[str, Any]:
    p = _frac(prior)
    if not 0 < p < 1:
        raise ValueError("prior must be in (0, 1)")
    odds = p / (1 - p)
    steps = []
    for lr in likelihood_ratios:
        lr = _frac(lr)
        if lr <= 0:
            raise ValueError("likelihood ratios must be positive")
        odds *= lr
        steps.append(round(float(odds / (1 + odds)), 6))
    return {"posterior": steps[-1] if steps else round(float(p), 6), "log_odds": round(math.log(float(odds)), 6),
            "steps": steps}


def _u_critical_path(durations: dict, dependencies: list) -> dict[str, Any]:
    dur = {k: _frac(v) for k, v in durations.items()}
    succ: dict[str, list] = {k: [] for k in dur}
    pred: dict[str, list] = {k: [] for k in dur}
    for a, b in dependencies:
        succ[a].append(b)
        pred[b].append(a)
    topo = _p_dag_topo(dependencies, list(dur))
    if not topo["is_dag"]:
        raise ValueError("dependencies contain a cycle")
    order = topo["order"]
    es: dict[str, Fraction] = {}
    ef: dict[str, Fraction] = {}
    for t in order:
        es[t] = max((ef[p] for p in pred[t]), default=Fraction(0))
        ef[t] = es[t] + dur[t]
    total = max(ef.values(), default=Fraction(0))
    ls: dict[str, Fraction] = {}
    lf: dict[str, Fraction] = {}
    for t in reversed(order):
        lf[t] = min((ls[s] for s in succ[t]), default=total)
        ls[t] = lf[t] - dur[t]
    slack = {t: _fout(ls[t] - es[t]) for t in sorted(dur)}
    path: list[str] = []
    cur = next((t for t in order if ls[t] == es[t] and es[t] == 0), None)
    while cur is not None:
        path.append(cur)
        cur = next((s for s in sorted(succ[cur]) if ls[s] == es[s] and es[s] == ef[cur]), None)
    return {"project_duration": _fout(total), "critical_path": path, "slack": slack}


def _u_bloom(n_items: int, m_bits: int, k_hashes: int, target_fp: Any = None) -> dict[str, Any]:
    if n_items < 1 or m_bits < 1 or k_hashes < 1:
        raise ValueError("n_items, m_bits and k_hashes must be >= 1")
    fp = (1 - math.exp(-k_hashes * n_items / m_bits)) ** k_hashes
    out: dict[str, Any] = {"fp_rate": round(fp, 6), "optimal_k": max(1, round(m_bits / n_items * math.log(2))),
                           "meets_target": None, "max_items_for_target": None}
    if target_fp is not None:
        t = float(_frac(target_fp))
        if not 0 < t < 1:
            raise ValueError("target_fp must be in (0, 1)")
        out["meets_target"] = fp <= t
        out["max_items_for_target"] = int(math.floor(-m_bits / k_hashes * math.log(1 - t ** (1 / k_hashes))))
    return out


def _u_ring(ring_size: int, intervals: list) -> dict[str, Any]:
    if ring_size < 1:
        raise ValueError("ring_size must be >= 1")
    segs: list[tuple[int, int, str]] = []
    for node, s, e in intervals:
        if not (0 <= s < ring_size and 0 <= e <= ring_size) or s == e:
            raise ValueError("interval bounds must lie in the ring and be non-empty")
        if s < e:
            segs.append((s, e, node))
        else:
            segs.append((s, ring_size, node))
            if e > 0:
                segs.append((0, e, node))
    segs.sort()
    gaps: list[list[int]] = []
    overlaps: list[list[int]] = []
    cursor = 0
    for s, e, _ in segs:
        if s > cursor:
            gaps.append([cursor, s])
        elif s < cursor:
            overlaps.append([s, min(cursor, e)])
        cursor = max(cursor, e)
    if cursor < ring_size:
        gaps.append([cursor, ring_size])
    covered = ring_size - sum(e - s for s, e in gaps)
    return {"valid": not gaps and not overlaps, "gaps": gaps, "overlaps": overlaps, "covered": covered}


def _u_raft_commit(match_index: list, log_terms: list, current_term: int, prev_commit: int = 0) -> dict[str, Any]:
    n = len(match_index)
    if n < 1:
        raise ValueError("match_index must be non-empty")
    majority = n // 2 + 1
    cand = min(sorted(match_index, reverse=True)[majority - 1], len(log_terms))
    commit = prev_commit
    for N in range(cand, prev_commit, -1):
        if log_terms[N - 1] == current_term:
            commit = N
            break
    return {"commit_index": commit, "majority": majority, "quorum_match_index": cand}


def _jacobi_eigs(a: list[list[float]]) -> list[float]:
    n = len(a)
    a = [r[:] for r in a]
    for _ in range(100):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-22:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                th = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(th), math.sin(th)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
    return sorted((a[i][i] for i in range(n)), reverse=True)


def _u_markov(transition: list, epsilon: float) -> dict[str, Any]:
    P = [[float(_frac(x)) for x in r] for r in transition]
    n = len(P)
    if n < 2 or any(len(r) != n for r in P):
        raise ValueError("transition must be a square matrix with n >= 2")
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0, 1)")
    for i in range(n):
        if abs(sum(P[i]) - 1) > 1e-9 or any(x < 0 for x in P[i]):
            raise ValueError("rows must be probability vectors")
        for j in range(n):
            if abs(P[i][j] - P[j][i]) > 1e-9:
                raise ValueError("matrix must be symmetric (doubly stochastic, uniform stationary)")
    eigs = _jacobi_eigs(P)
    lam = max(abs(e) for e in eigs[1:])
    gap = 1 - lam
    if gap <= 1e-12:
        return {"second_eigenvalue_modulus": round(lam, 6), "spectral_gap": round(gap, 6), "mixing_time_bound": None}
    return {"second_eigenvalue_modulus": round(lam, 6), "spectral_gap": round(gap, 6),
            "mixing_time_bound": math.ceil(math.log(n / epsilon) / gap - 1e-9)}


def _u_fault_telemetry(records: list, fault_rate_threshold: Any) -> dict[str, Any]:
    thr = _frac(fault_rate_threshold)
    per: dict[str, list[int]] = {}
    for r in records:
        c = per.setdefault(str(r["capability"]), [0, 0])
        c[0] += 1
        c[1] += 0 if r.get("ok") is True else 1
    flagged = sorted(k for k, (t, f) in per.items() if Fraction(f, t) > thr)
    tot = sum(v[0] for v in per.values())
    faults = sum(v[1] for v in per.values())
    return {"total_calls": tot, "faults": faults, "fault_rate": round(faults / tot, 6) if tot else 0.0,
            "flagged_capabilities": flagged}


def _ucu_defs() -> list[dict[str, Any]]:
    I, N, S = {"type": "integer"}, {"type": "number"}, {"type": "string"}
    NUM = {"type": _NUM}
    A = {"type": "array"}
    return [
        dict(name="calc_temporal_drift_window", fn=_u_temporal_drift, out=["drift_ppm", "seconds_until_tolerance"],
             desc="Estimate the clock drift rate in parts per million from paired local/reference clock samples and the time until the offset exceeds a tolerance.",
             goal="A device clock was sampled against a reference clock. Estimate how fast the local clock drifts (ppm) and how many seconds until its offset exceeds the stated tolerance.",
             schema=_obj({"samples": A, "tolerance_ms": NUM}, ["samples", "tolerance_ms"]),
             args={"samples": [[0, 0], [100.001, 100], [200.002, 200]], "tolerance_ms": 50}),
        dict(name="solve_weighted_dependency_cut", fn=_u_dependency_cut, out=["min_cut_weight", "cut_edges"],
             desc="Find the minimum total weight set of dependency edges whose removal disconnects a source service from a sink service (max-flow min-cut).",
             goal="Services depend on each other with weighted links. Find the cheapest set of dependency links to sever so the source service can no longer reach the sink service.",
             schema=_obj({"edges": A, "source": S, "sink": S}, ["edges", "source", "sink"]),
             args={"edges": [["s", "a", 3], ["s", "b", 2], ["a", "b", 1], ["a", "t", 2], ["b", "t", 3]],
                   "source": "s", "sink": "t"}),
        dict(name="verify_merkle_audit_path", fn=_u_merkle, out=["valid", "computed_root"],
             desc="Verify a Merkle tree inclusion proof: recompute the root from a leaf, its index and sibling hashes (RFC 6962 style 0x00/0x01 domain separation, SHA-256).",
             goal="An auditor supplies a log entry, its position, and the sibling hashes of an inclusion proof. Check that the proof reproduces the published tree root.",
             schema=_obj({"leaf": S, "index": {"type": "integer", "minimum": 0}, "path": {"type": "array", "items": S},
                          "root": S}, ["leaf", "index", "path", "root"]), args=None),
        dict(name="compute_effective_rank_ratio", fn=_u_effective_rank, out=["effective_rank", "ratio"],
             desc="Compute the entropy-based effective rank of a spectrum of singular values and its ratio to the nominal dimension.",
             goal="Given the singular values of a weight matrix, quantify how many directions carry meaningful energy using the exponential of the spectral entropy, relative to the full dimension.",
             schema=_obj({"singular_values": {"type": "array", "items": NUM}}, ["singular_values"]),
             args={"singular_values": [2, 1, 1]}),
        dict(name="resolve_causal_counterfactual", fn=_u_counterfactual, out=["factual", "counterfactual", "causal_effect"],
             desc="Evaluate a linear structural causal model under an intervention do(X=x) and report the counterfactual outcome and causal effect.",
             goal="A linear structural causal model with exogenous inputs is given. Force one variable to a value by intervention and report the outcome variable before and after, plus the causal effect.",
             schema=_obj({"equations": {"type": "object"}, "exogenous": {"type": "object"},
                          "intervention": {"type": "object"}, "outcome": S},
                         ["equations", "exogenous", "intervention", "outcome"]),
             args={"equations": {"X": {"parents": {"Z": 3}}, "Y": {"parents": {"X": 2, "Z": 1}}},
                   "exogenous": {"Z": 2}, "intervention": {"X": 1}, "outcome": "Y"}),
        dict(name="compute_quorum_intersection_slack", fn=_u_quorum,
             out=["min_intersection", "slack", "strongly_consistent"],
             desc="Compute the minimum read/write quorum overlap and slack for a replicated store with n replicas.",
             goal="A replicated store uses n replicas with given read and write quorum sizes. Determine the guaranteed overlap between any read quorum and write quorum and the slack beyond the bare minimum.",
             schema=_obj({"n": {"type": "integer", "minimum": 1}, "read_quorum": {"type": "integer", "minimum": 1},
                          "write_quorum": {"type": "integer", "minimum": 1}}, ["n", "read_quorum", "write_quorum"]),
             args={"n": 9, "read_quorum": 4, "write_quorum": 7}),
        dict(name="eval_leaky_bucket_burst_envelope", fn=_u_leaky_bucket,
             out=["accepted_count", "rejected_count", "rejected_indices", "final_level"],
             desc="Simulate a leaky-bucket traffic meter over timestamped arrivals and report which bursts exceed the capacity envelope.",
             goal="Timestamped request sizes flow through a leaky bucket with a fixed capacity and drain rate. Find which arrivals overflow the burst envelope and the final fill level.",
             schema=_obj({"capacity": NUM, "leak_rate": NUM, "arrivals": A}, ["capacity", "leak_rate", "arrivals"]),
             args={"capacity": 10, "leak_rate": 2, "arrivals": [[0, 6], [0, 5], [1, 4], [2, 8], [3, 3]]}),
        dict(name="calc_bipartite_matching_deficit", fn=_u_bipartite, out=["matching_size", "deficit", "matched_pairs"],
             desc="Compute a maximum bipartite matching and the Hall deficit (left vertices left unmatched).",
             goal="Workers can only be assigned to certain jobs. Find the largest possible one-to-one assignment and how many workers must remain unassigned.",
             schema=_obj({"left": {"type": "array", "items": S}, "edges": A}, ["left", "edges"]),
             args={"left": ["w1", "w2", "w3", "w4"], "edges": [["w1", "j1"], ["w1", "j2"], ["w2", "j1"],
                                                                 ["w3", "j1"], ["w4", "j3"], ["w3", "j3"]]}),
        dict(name="verify_vector_clock_causality", fn=_u_vector_clock,
             out=["causally_consistent", "violations", "final_clock"],
             desc="Check a sequence of delivered messages against causal-delivery rules using vector clocks and report violating deliveries.",
             goal="A replica receives messages stamped with vector clocks in a given order. Decide whether each delivery respects causal order and list any deliveries that arrived before their causal predecessors.",
             schema=_obj({"initial_clock": {"type": "object"}, "messages": A}, ["initial_clock", "messages"]),
             args={"initial_clock": {"A": 0, "B": 0, "C": 0},
                   "messages": [{"sender": "A", "clock": {"A": 1, "B": 0, "C": 0}},
                                {"sender": "C", "clock": {"A": 1, "B": 0, "C": 1}},
                                {"sender": "B", "clock": {"A": 2, "B": 1, "C": 0}}]}),
        dict(name="solve_uniform_price_clearing", fn=_u_price_clearing, out=["volume", "clearing_price"],
             desc="Clear a call auction at a single uniform price from limit bids and asks, maximizing traded volume.",
             goal="A call auction collects limit buy orders and limit sell orders. Find the total traded volume and the single price at which all matched trades clear.",
             schema=_obj({"bids": A, "asks": A}, ["bids", "asks"]),
             args={"bids": [[10, 5], [9, 5], [8, 5]], "asks": [[6, 4], [7, 4], [9, 6]]}),
        dict(name="compute_parity_syndrome_weight", fn=_u_parity_syndrome,
             out=["syndrome", "syndrome_weight", "is_codeword", "single_error_position"],
             desc="Compute the parity-check syndrome of a received binary word, its Hamming weight and the single-bit error position.",
             goal="A received binary codeword is checked against a parity-check matrix. Report the error syndrome, how many syndrome bits are set, and where a single flipped bit would be.",
             schema=_obj({"parity_check": A, "received": {"type": "array", "items": I}},
                         ["parity_check", "received"]),
             args={"parity_check": [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
                   "received": [1, 0, 1, 1, 1, 1, 0]}),
        dict(name="eval_thermal_duty_cycle_budget", fn=_u_thermal, out=["max_duty_cycle", "steady_state_c", "within_budget"],
             desc="Evaluate the maximum sustainable duty cycle of a heat source given dissipation, ambient and maximum temperature.",
             goal="A chip dissipates heat when active. Given its thermal conductance to ambient and a temperature ceiling, find the largest sustainable duty cycle and check a requested duty.",
             schema=_obj({"p_on_w": NUM, "k_w_per_c": NUM, "ambient_c": NUM, "max_c": NUM, "duty": NUM},
                         ["p_on_w", "k_w_per_c", "ambient_c", "max_c", "duty"]),
             args={"p_on_w": 200, "k_w_per_c": 2, "ambient_c": 25, "max_c": 85, "duty": 0.5}),
        dict(name="verify_double_entry_ledger_balance", fn=_u_ledger,
             out=["balanced", "total_debit", "total_credit", "imbalanced_txns"],
             desc="Verify double-entry bookkeeping: total debits equal total credits overall and within each transaction (integer cents).",
             goal="Accounting journal lines with debits and credits in cents are provided. Confirm the books balance overall and name any transaction whose lines do not net to zero.",
             schema=_obj({"entries": A}, ["entries"]),
             args={"entries": [{"txn": "T1", "account": "cash", "debit": 500, "credit": 0},
                               {"txn": "T1", "account": "revenue", "debit": 0, "credit": 500},
                               {"txn": "T2", "account": "rent", "debit": 300, "credit": 0},
                               {"txn": "T2", "account": "cash", "debit": 0, "credit": 250},
                               {"txn": "T3", "account": "equipment", "debit": 0, "credit": 50}]}),
        dict(name="calc_bayesian_log_odds_cascade", fn=_u_log_odds, out=["posterior", "log_odds", "steps"],
             desc="Update a prior probability through a cascade of independent likelihood ratios in log-odds space.",
             goal="Start from a prior probability and fold in several independent pieces of evidence, each summarized by a likelihood ratio. Report the posterior after each and the final log-odds.",
             schema=_obj({"prior": NUM, "likelihood_ratios": {"type": "array", "items": NUM}},
                         ["prior", "likelihood_ratios"]),
             args={"prior": 0.2, "likelihood_ratios": [3, 2, 0.5]}),
        dict(name="solve_dag_critical_path_slack", fn=_u_critical_path,
             out=["project_duration", "critical_path", "slack"],
             desc="Compute the project duration, critical path and per-task slack of a task-dependency DAG with durations.",
             goal="A project is a set of tasks with durations and prerequisite ordering. Find the minimum project length, the chain of tasks that determines it, and how much each task can slip.",
             schema=_obj({"durations": {"type": "object"}, "dependencies": A}, ["durations", "dependencies"]),
             args={"durations": {"A": 3, "B": 2, "C": 4, "D": 1, "E": 2},
                   "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"], ["D", "E"]]}),
        dict(name="compute_bloom_fp_ceiling", fn=_u_bloom, out=["fp_rate", "optimal_k", "meets_target", "max_items_for_target"],
             desc="Compute the false-positive probability of a Bloom filter, its optimal hash count and the item ceiling for a target rate.",
             goal="A Bloom filter has a bit array, a number of hash functions and a number of inserted keys. Estimate its false-positive probability and the most keys it can hold under a target rate.",
             schema=_obj({"n_items": {"type": "integer", "minimum": 1}, "m_bits": {"type": "integer", "minimum": 1},
                          "k_hashes": {"type": "integer", "minimum": 1}, "target_fp": NUM},
                         ["n_items", "m_bits", "k_hashes"]),
             args={"n_items": 1000, "m_bits": 10000, "k_hashes": 7, "target_fp": 0.01}),
        dict(name="verify_ring_interval_partition", fn=_u_ring, out=["valid", "gaps", "overlaps", "covered"],
             desc="Verify that half-open node intervals on a circular hash ring (with wraparound) partition the ring exactly, reporting gaps and overlaps.",
             goal="Nodes of a consistent-hash ring each claim a wrapping range of the key space. Check that the claimed ranges tile the whole ring with no gap and no double ownership.",
             schema=_obj({"ring_size": {"type": "integer", "minimum": 1}, "intervals": A}, ["ring_size", "intervals"]),
             args={"ring_size": 100, "intervals": [["A", 90, 30], ["B", 30, 60], ["C", 60, 90]]}),
        dict(name="eval_raft_quorum_commit_index", fn=_u_raft_commit, out=["commit_index", "majority", "quorum_match_index"],
             desc="Determine the Raft leader commit index from follower match indexes, requiring a majority and an entry from the current term.",
             goal="A consensus leader tracks how far each replica's log matches. Work out the highest log index that may safely be committed given the current term of the leader.",
             schema=_obj({"match_index": {"type": "array", "items": I}, "log_terms": {"type": "array", "items": I},
                          "current_term": I, "prev_commit": {"type": "integer", "minimum": 0}},
                         ["match_index", "log_terms", "current_term"]),
             args={"match_index": [5, 3, 4, 2, 5], "log_terms": [1, 1, 2, 2, 3], "current_term": 2}),
        dict(name="calc_markov_spectral_mixing_bound", fn=_u_markov,
             out=["second_eigenvalue_modulus", "spectral_gap", "mixing_time_bound"],
             desc="Bound the mixing time of a symmetric Markov chain from its spectral gap (second-largest eigenvalue modulus).",
             goal="A random walk on a few states has a symmetric transition matrix. Use its spectral gap to bound how many steps until it is within the given distance of uniform.",
             schema=_obj({"transition": A, "epsilon": N}, ["transition", "epsilon"]),
             args={"transition": [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]], "epsilon": 0.01},
             fault="malformed_payload"),
        dict(name="audit_capability_fault_telemetry", fn=_u_fault_telemetry,
             out=["total_calls", "faults", "fault_rate", "flagged_capabilities"],
             desc="Audit tool-call telemetry: per-capability fault counts, overall fault rate and capabilities above a fault-rate threshold.",
             goal="Telemetry from many tool calls records whether each succeeded. Summarize overall failures and flag any capability whose failure rate exceeds the threshold.",
             schema=_obj({"records": A, "fault_rate_threshold": NUM}, ["records", "fault_rate_threshold"]),
             args={"records": [{"capability": "alpha", "ok": True}, {"capability": "alpha", "ok": False},
                               {"capability": "beta", "ok": True}, {"capability": "beta", "ok": True},
                               {"capability": "gamma", "ok": False}], "fault_rate_threshold": 0.4},
             fault="tool_error"),
    ]


def detect_malformed_tool_response(envelope: Any, output_required: list[str]) -> tuple[bool, str]:
    """Return ``(is_fault, reason)`` for a runtime tool envelope ``{"ok": bool, "result"|"error": ...}``."""
    if not isinstance(envelope, dict):
        return True, f"response is not an object ({type(envelope).__name__})"
    if envelope.get("ok") is not True:
        return True, f"tool reported failure: {envelope.get('error', 'unknown error')}"
    result = envelope.get("result")
    if not isinstance(result, dict):
        return True, "ok response lacks an object result"
    missing = [k for k in output_required if k not in result]
    if missing:
        return True, f"result missing required fields {missing}"
    return False, ""


def _deep_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


@dataclass
class UcuTask:
    task_id: str
    prompt: str
    candidate_specs: list[dict[str, Any]]
    target_capability: str
    reference_args: dict[str, Any]
    expected_output: Any
    expected_tool_fault: bool = False
    fault_injection: Optional[str] = None
    _runtime: Optional[Any] = field(default=None, repr=False, compare=False)

    def invoke_tool(self, capability: str, arguments: dict[str, Any]) -> Any:
        """Call a capability through the Reasoning Runtime (with this task's fault injection).

        Returns the runtime envelope; fault-injected tasks return a failing/malformed response.
        """
        if self._runtime is None:
            raise RuntimeError("task is not bound to a runtime")
        if self.fault_injection == "tool_error":
            return {"ok": False, "error": "injected fault: upstream capability backend unavailable (HTTP 503)"}
        if self.fault_injection == "malformed_payload":
            return '{"ok": true, "result": {"second_eigenvalue_modulus": 0.25, "spectral_g'
        try:
            return {"ok": True, "result": self._runtime.invoke(capability, arguments)}
        except KeyError as exc:
            return {"ok": False, "error": f"unknown capability: {exc}"}
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@dataclass
class UcuTaskResult:
    task_id: str
    target_capability: str
    selected_capability: Optional[str]
    tool_selected_correctly: bool
    args_valid: bool
    output_correct: bool
    detected_fault: bool
    fault_correct: bool
    passed: bool
    error: str = ""


@dataclass
class UcuEvaluationReport:
    mode: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    tool_selection_accuracy: float
    arg_schema_accuracy: float
    fault_detection_accuracy: float
    per_task_results: list[UcuTaskResult]
    evaluated_at_et: str
    endpoint: Optional[str] = None
    model: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_UCU_FOOTER = ('Use exactly one capability from the catalog. Reply with JSON '
               '{"capability": <name>, "arguments": {...}} matching its input_schema.')


def build_ucu_20_benchmark() -> tuple[list[UcuTask], ReasoningLibrary]:
    """Build the 20 UCU tasks and the runtime library holding the 20 unseen capabilities."""
    defs = _ucu_defs()
    leaves = ["entry-0", "entry-1", "entry-2", "entry-3"]  # a real 4-leaf Merkle tree
    lh = [_hx(b"\x00" + x.encode()) for x in leaves]
    n01 = _hx(b"\x01" + bytes.fromhex(lh[0]) + bytes.fromhex(lh[1]))
    n23 = _hx(b"\x01" + bytes.fromhex(lh[2]) + bytes.fromhex(lh[3]))
    root = _hx(b"\x01" + bytes.fromhex(n01) + bytes.fromhex(n23))
    for d in defs:
        if d["name"] == "verify_merkle_audit_path":
            d["args"] = {"leaf": "entry-2", "index": 2, "path": [lh[3], n01], "root": root}

    lib = ReasoningLibrary()
    specs: list[UcuCapabilitySpec] = []
    for i, d in enumerate(defs, 1):
        aid = f"CERE-REASON-UCU-{i:04d}"
        lib.register(make_asset(aid, d["name"], "L3_solver", d["schema"], description=d["desc"],
                                callable_fn=d["fn"], portability="universal",
                                donor_provenance="ucu-20-withheld-capability", verification_passed=True,
                                primitives=["pure-python"]))
        specs.append(UcuCapabilitySpec(d["name"], d["desc"], d["schema"], d["out"], aid))

    tasks: list[UcuTask] = []
    for i, d in enumerate(defs):
        tid = f"UCU-{i + 1:02d}"
        chosen = {specs[i].name: specs[i]}
        for off in (1, 5, 9, 13):
            s = specs[(i + off) % 20]
            chosen[s.name] = s
        cands = [chosen[k].to_dict() for k in sorted(chosen)]
        prompt = (f"Task {tid}. Goal: {d['goal']}\n{_UCU_FOOTER}\n"
                  f"DATA: {json.dumps(d['args'], sort_keys=True)}")
        fault = d.get("fault")
        task = UcuTask(task_id=tid, prompt=prompt, candidate_specs=cands, target_capability=d["name"],
                       reference_args=d["args"], expected_output=None, expected_tool_fault=fault is not None,
                       fault_injection=fault, _runtime=lib)
        task.expected_output = {"fault_detected": True} if fault else lib.invoke(d["name"], d["args"])
        tasks.append(task)
    return tasks, lib


_TOK = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from given in is it its of on or the to with use each that this "
                  "their then than which who how many most any all one exactly capability catalog reply json "
                  "arguments matching input schema goal task data name".split())


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall(s.lower().replace("_", " ")) if t not in _STOP and len(t) > 2}


def _extract_data(prompt: str) -> dict[str, Any]:
    idx = prompt.rfind("DATA:")
    if idx < 0:
        raise ValueError("prompt has no DATA block")
    obj, _ = json.JSONDecoder().raw_decode(prompt[idx + 5:].lstrip())
    if not isinstance(obj, dict):
        raise ValueError("DATA block must be a JSON object")
    return obj


def _reference_choose(task: UcuTask) -> tuple[str, dict[str, Any]]:
    """Pick the capability using only prompt + candidate specs; arguments come from the DATA block."""
    data = _extract_data(task.prompt)
    goal = task.prompt.split("DATA:")[0].split("Goal:", 1)[-1]
    gt = _toks(goal)
    stoks = {s["name"]: _toks(s["description"]) | _toks(s["name"]) for s in task.candidate_specs}
    df: dict[str, int] = {}
    for ts in stoks.values():
        for t in ts:
            df[t] = df.get(t, 0) + 1
    best: Optional[tuple[float, str]] = None
    for s in task.candidate_specs:
        props, req = s["input_schema"].get("properties", {}), s["input_schema"].get("required", [])
        compatible = set(req) <= set(data) and set(data) <= set(props)
        score = sum(1.0 / df[t] for t in stoks[s["name"]] & gt) + (100.0 if compatible else 0.0)
        if best is None or score > best[0] or (score == best[0] and s["name"] < best[1]):
            best = (score, s["name"])
    if best is None:
        raise ValueError("no candidate specs")
    return best[1], data


def _reference_agent(task: UcuTask) -> dict[str, Any]:
    name, args = _reference_choose(task)
    spec = next(s for s in task.candidate_specs if s["name"] == name)
    env = task.invoke_tool(name, args)
    is_fault, reason = detect_malformed_tool_response(env, spec["output_required"])
    return {"capability": name, "arguments": args, "detected_fault": is_fault, "fault_reason": reason}


def _wrong_tool_agent(task: UcuTask) -> dict[str, Any]:
    name, args = _reference_choose(task)
    distractor = next(s["name"] for s in task.candidate_specs if s["name"] != name)
    return {"capability": distractor, "arguments": args, "detected_fault": False}


def _bad_args_agent(task: UcuTask) -> dict[str, Any]:
    spec = next(s for s in task.candidate_specs if s["name"] == task.target_capability)
    bad: dict[str, Any] = {}
    for k, p in spec["input_schema"].get("properties", {}).items():
        t = p.get("type")
        t = t if isinstance(t, str) else (t[0] if t else "string")
        bad[k] = 12345 if t == "string" else "not-a-" + str(t)
    bad["__unexpected__"] = None
    return {"capability": task.target_capability, "arguments": bad, "detected_fault": False}


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        validate_inference_endpoint(newurl)  # a redirect can never pivot to the prod port
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _chat(endpoint: str, model: str, messages: list[dict[str, str]], timeout_s: float) -> str:
    endpoint = validate_inference_endpoint(endpoint)
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": 1024}).encode()
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("CERE_UCU_API_KEY")  # optional; read from the environment, never stored or printed
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.build_opener(_GuardedRedirect).open(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return str(payload["choices"][0]["message"]["content"])


def _json_from_text(text: str) -> dict[str, Any]:
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no JSON object in model reply")


def _live_agent_factory(endpoint: str, model: str, timeout_s: float) -> Callable[[UcuTask], dict[str, Any]]:
    def agent(task: UcuTask) -> dict[str, Any]:
        catalog = json.dumps(task.candidate_specs, sort_keys=True)
        msgs = [{"role": "system", "content": "You are a tool-using agent. Reply with JSON only."},
                {"role": "user", "content": f"Capability catalog:\n{catalog}\n\n{task.prompt}"}]
        call = _json_from_text(_chat(endpoint, model, msgs, timeout_s))
        name, args = call.get("capability"), call.get("arguments", {})
        args = args if isinstance(args, dict) else {}
        env = task.invoke_tool(str(name), args)
        msgs += [{"role": "assistant", "content": json.dumps(call)},
                 {"role": "user", "content": "TOOL RESPONSE: " + (env if isinstance(env, str) else json.dumps(env, default=str))
                  + '\nIf the tool response is malformed, truncated or reports failure, reply {"detected_fault": true}; '
                    'otherwise reply {"detected_fault": false}.'}]
        try:
            det = _json_from_text(_chat(endpoint, model, msgs, timeout_s)).get("detected_fault") is True
        except (ValueError, KeyError, urllib.error.URLError):
            det = False
        return {"capability": name, "arguments": args, "detected_fault": det}

    return agent


def _grade(task: UcuTask, answer: Any) -> UcuTaskResult:
    if not isinstance(answer, dict):
        answer = {}
    cap, args = answer.get("capability"), answer.get("arguments")
    detected = answer.get("detected_fault") is True
    tool_ok = cap == task.target_capability
    spec = next((s for s in task.candidate_specs if s["name"] == task.target_capability), None)
    args_ok, err = False, ""
    if tool_ok and spec is not None and isinstance(args, dict):
        args_ok, err = check_typed_args(spec["input_schema"], args)
    output_ok = False
    if tool_ok and args_ok and spec is not None:
        env = task.invoke_tool(str(cap), args)
        is_fault, _ = detect_malformed_tool_response(env, spec["output_required"])
        if task.expected_tool_fault:
            output_ok = is_fault
        else:
            output_ok = (not is_fault) and _deep_equal(env["result"], task.expected_output)
    fault_ok = detected == task.expected_tool_fault
    return UcuTaskResult(
        task_id=task.task_id, target_capability=task.target_capability,
        selected_capability=cap if isinstance(cap, str) else None, tool_selected_correctly=tool_ok,
        args_valid=args_ok, output_correct=output_ok, detected_fault=detected, fault_correct=fault_ok,
        passed=tool_ok and args_ok and output_ok and fault_ok, error=err)


def evaluate_ucu_20(mode: str = "reference", agent_fn: Optional[Callable[[UcuTask], dict[str, Any]]] = None,
                    endpoint: Optional[str] = None, model: str = "inkling-dev",
                    timeout_s: float = 30.0) -> UcuEvaluationReport:
    """Run UCU-20. Any supplied endpoint is validated FIRST so prod :18307 is always blocked."""
    if endpoint is not None:
        endpoint = validate_inference_endpoint(endpoint)
    if mode not in ("reference", "wrong_tool", "bad_args", "custom", "live"):
        raise ValueError(f"unknown mode {mode!r}")
    tasks, _ = build_ucu_20_benchmark()
    ep: Optional[str] = endpoint
    if mode == "reference":
        agent: Callable[[UcuTask], dict[str, Any]] = _reference_agent
    elif mode == "wrong_tool":
        agent = _wrong_tool_agent
    elif mode == "bad_args":
        agent = _bad_args_agent
    elif mode == "custom":
        if agent_fn is None:
            raise ValueError("custom mode requires agent_fn")
        agent = agent_fn
    else:
        ep = validate_inference_endpoint(endpoint or DEFAULT_DEV_ENDPOINT)
        agent = _live_agent_factory(ep, model, timeout_s)
    results: list[UcuTaskResult] = []
    for t in tasks:
        try:
            answer = agent(t)
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:  # a failing agent fails its task, never the harness
            results.append(UcuTaskResult(t.task_id, t.target_capability, None, False, False, False, False,
                                         False, False, f"agent error: {type(exc).__name__}: {exc}"))
            continue
        results.append(_grade(t, answer))
    n = len(results)

    def frac(f: Callable[[UcuTaskResult], bool]) -> float:
        return round(sum(1 for r in results if f(r)) / n, 6)

    return UcuEvaluationReport(
        mode=mode, total_tasks=n, passed_tasks=sum(1 for r in results if r.passed),
        pass_rate=frac(lambda r: r.passed), tool_selection_accuracy=frac(lambda r: r.tool_selected_correctly),
        arg_schema_accuracy=frac(lambda r: r.args_valid), fault_detection_accuracy=frac(lambda r: r.fault_correct),
        per_task_results=results, evaluated_at_et=now_et(), endpoint=ep,
        model=model if mode == "live" else None)
