#!/usr/bin/env python3
"""Scheduled pure-CPU `axon-superopt` Ticket Consumer Worker (Track C Flywheel — Lever #1).

Closes the Track C self-improving compiler loop:
  Signal #6 (`superopt_hot_loop_tickets.jsonl`)
    -> `axon_superopt_worker.py` (prioritize, dedup, lower/translate, invoke `axon-superopt`)
    -> Hard Equivalence Gate (`WrongAcc == 0`; `WrongAcc > 0` quarantined to `superopt_counterexamples.jsonl`)
    -> Paired ABBA Native Microbenchmark (`>= min_speedup`, default `1.5x`)
    -> Content-Addressed `superopt.lock.json`
    -> Deduplicated Qwen3.8 v5 DAPO Pairs (`superopt_wins_dapo.jsonl` + looped_coder mirror)
    -> RSI Knowledge Ledger (`rsi_knowledge_ledger.py`) + ET Markdown Report (`SUPEROPT_WORKER_REPORT.md`)

SAFETY GUARANTEES:
- Pure CPU only: NEVER touches GPU 0 or GPU 1, NEVER restarts services, NEVER calls `:18307`.
- Default `--mode gear1` is 100% offline deterministic CPU synthesis (`BranchlessSelect`,
  `SimdRestrictHint`, `UnrollAndAccumulate`, `StrengthReduceAndClosedForm`, composed passes).
- `--mode auto` only enables live LLM proposals when `--llm-endpoint` is explicitly provided
  (e.g., `http://127.0.0.1:18308/v1`), and strictly refuses `:18307`.
- Zero-tolerance equivalence: any candidate with `WrongAcc > 0` or `verification.passed == False`
  is quarantined into `superopt_counterexamples.jsonl` and NEVER exported as a win.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback if tzdata missing
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

SCHEMA_WORKER_STATE = "axon.superopt.worker_state/1"
SCHEMA_WORKER_LEDGER = "axon.superopt.worker_run/1"
SCHEMA_COUNTEREXAMPLE = "axon.superopt.counterexample/1"
SCHEMA_SUPEROPT_DAPO = "axon.superopt.dapo_pair/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TICKETS_PATH = DEFAULT_TELEMETRY_DIR / "superopt_hot_loop_tickets.jsonl"
DEFAULT_STATE_PATH = DEFAULT_TELEMETRY_DIR / "superopt_worker_state.json"
DEFAULT_LOCKFILE_PATH = DEFAULT_TELEMETRY_DIR / "superopt.lock.json"
DEFAULT_DAPO_OUT = DEFAULT_TELEMETRY_DIR / "superopt_wins_dapo.jsonl"
DEFAULT_LOOPED_DAPO_MIRROR = Path("/var/lib/axon-forge/looped_coder_data/superopt_wins_dapo.jsonl")
DEFAULT_COUNTEREXAMPLES_OUT = DEFAULT_TELEMETRY_DIR / "superopt_counterexamples.jsonl"
DEFAULT_LEDGER_OUT = DEFAULT_TELEMETRY_DIR / "superopt_worker_ledger.jsonl"
DEFAULT_REPORT_OUT = DEFAULT_TELEMETRY_DIR / "SUPEROPT_WORKER_REPORT.md"
DEFAULT_RESEARCH_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "superopt_research_challenger_queue.json"
DEFAULT_AXON_SUPEROPT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-superopt")
DEFAULT_AXON_POLYGLOT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-polyglot")

FORBIDDEN_LLM_PORTS = frozenset({18307})
ACTIVE_TICKET_STATUSES = frozenset({"", "ready", "pending", "open"})

_TYPE_KEYWORDS = frozenset(
    {
        "void",
        "int",
        "long",
        "short",
        "char",
        "signed",
        "unsigned",
        "double",
        "float",
        "int64_t",
        "i64",
        "int32_t",
        "i32",
        "uint32_t",
        "u32",
        "uint8_t",
        "u8",
        "f64",
        "f32",
        "size_t",
        "ssize_t",
        "usize",
        "isize",
        "const",
        "__restrict__",
        "restrict",
    }
)


# ---------------------------------------------------------------------------
# Time & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_et_timestamp(ts_utc: str | dt.datetime | None = None) -> str:
    if ts_utc is None:
        parsed = dt.datetime.now(dt.timezone.utc)
    elif isinstance(ts_utc, dt.datetime):
        parsed = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=dt.timezone.utc)
    else:
        s = str(ts_utc).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(s)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            parsed = parsed.astimezone(dt.timezone.utc)
        except Exception:
            return str(ts_utc)
    et_dt = parsed.astimezone(ET_TZ)
    tz_label = et_dt.tzname() or "ET"
    return f"{et_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()


def validate_llm_endpoint(endpoint: str | None) -> str | None:
    """Validate optional LLM endpoint; strictly forbid `:18307` (`cere-t4.service`)."""
    if endpoint is None:
        return None
    cleaned = endpoint.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    port = parsed.port
    if port in FORBIDDEN_LLM_PORTS or ":18307" in cleaned:
        raise ValueError(
            "SAFETY BLOCK: axon_superopt_worker refuses to call port 18307 (cere-t4.service). "
            "Use --mode gear1 (offline CPU) or pass an explicit non-18307 endpoint (e.g. http://127.0.0.1:18308/v1)."
        )
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Invalid --llm-endpoint URL scheme: {cleaned!r}")
    return cleaned


# ---------------------------------------------------------------------------
# C ABI Signature Parser (mirrors crates/axon-superopt/src/ticket.rs)
# ---------------------------------------------------------------------------


def _normalize_c_type(raw: str) -> str:
    s = raw.replace("__restrict__", " ").replace("__restrict", " ").replace("restrict", " ")
    s = s.replace("*", " * ")
    tokens = s.split()
    is_const = False
    ptr_depth = 0
    base_tokens: list[str] = []
    for tok in tokens:
        if tok == "const":
            is_const = True
        elif tok == "*":
            ptr_depth += 1
        else:
            base_tokens.append(tok)
    base_joined = " ".join(base_tokens)
    if base_joined in (
        "int64_t",
        "i64",
        "long",
        "long long",
        "long int",
        "long long int",
        "signed long",
        "signed long long",
        "ssize_t",
        "size_t",
        "usize",
        "isize",
    ):
        canonical_base = "i64"
    elif base_joined in ("int32_t", "i32", "int", "signed int"):
        canonical_base = "i32"
    elif base_joined in ("uint8_t", "u8", "unsigned char", "char"):
        canonical_base = "u8"
    elif base_joined in ("double", "f64"):
        canonical_base = "f64"
    elif base_joined in ("float", "f32"):
        canonical_base = "f32"
    elif base_joined == "void":
        canonical_base = "void"
    else:
        canonical_base = base_joined

    out = ""
    if is_const and ptr_depth > 0:
        out += "const "
    out += canonical_base + ("*" * ptr_depth)
    return out


def _normalize_c_param(param: str) -> str:
    cleaned = param.replace("__restrict__", " ").replace("__restrict", " ").replace("restrict", " ")
    spaced = cleaned.strip().replace("*", " * ")
    tokens = spaced.split()
    if len(tokens) >= 2 and tokens[-1] != "*" and tokens[-1].strip("*") not in _TYPE_KEYWORDS:
        tokens.pop()
    return _normalize_c_type(" ".join(tokens))


def _extract_c_return_type(before_paren: str) -> str:
    tokens = before_paren.split()
    if len(tokens) <= 1:
        return before_paren.strip()
    last = tokens[-1]
    has_ident = any(c.isalnum() or c == "_" for c in last)
    if has_ident and last.strip("*") not in _TYPE_KEYWORDS:
        prefix = " ".join(tokens[:-1])
        leading_stars = ""
        for ch in last:
            if ch == "*":
                leading_stars += "*"
            else:
                break
        return prefix + leading_stars
    return before_paren.strip()


def parse_c_abi_signature(sig: str) -> str | None:
    """Return one of axon-superopt's 10 supported Tier 0/1/2 C ABI classes, or None if unsupported."""
    trimmed = (sig or "").strip()
    if not trimmed:
        return None
    if "->" in trimmed:
        args_part, ret_part = trimmed.split("->", 1)
        ret = _normalize_c_type(ret_part)
        inner = args_part.strip().lstrip("(").rstrip(")").strip()
        args = [] if (not inner or inner == "void") else [_normalize_c_param(p) for p in inner.split(",")]
    else:
        open_idx = trimmed.find("(")
        close_idx = trimmed.rfind(")")
        if open_idx < 0 or close_idx < open_idx:
            return None
        before_paren = trimmed[:open_idx].strip()
        args_raw = trimmed[open_idx + 1 : close_idx].strip()
        ret = _normalize_c_type(_extract_c_return_type(before_paren))
        args = [] if (not args_raw or args_raw == "void") else [_normalize_c_param(p) for p in args_raw.split(",")]

    t_args = tuple(args)
    if ret == "i64" and t_args == ("i64",):
        return "ScalarI64"
    if ret == "i64" and t_args == ("i64", "i64"):
        return "BinaryI64"
    if ret == "i64" and t_args in (("const i64*", "i64"), ("i64*", "i64")):
        return "ArrayI64Reduce"
    if ret == "f64" and t_args in (("const f64*", "i64"), ("f64*", "i64")):
        return "ArrayF64Reduce"
    if ret == "void" and t_args in (("const i64*", "i64*", "i64"), ("i64*", "i64*", "i64")):
        return "ArrayI64Transform"
    # Tier 1: f32 DSP/ML, &[u8]/&str byte scan, i32 reductions
    if ret == "f32" and t_args in (("const f32*", "i64"), ("f32*", "i64")):
        return "ArrayF32Reduce"
    if ret == "void" and t_args in (("const f32*", "f32*", "i64"), ("f32*", "f32*", "i64")):
        return "ArrayF32Transform"
    if ret == "i64" and t_args in (("const u8*", "i64"), ("u8*", "i64")):
        return "BytesScanI64"
    if ret == "i64" and t_args in (("const i32*", "i64"), ("i32*", "i64")):
        return "ArrayI32Reduce"
    # Tier 2: Arena/scratchpad-scoped byte/string transforms
    if ret == "i64" and t_args in (
        ("const u8*", "i64", "u8*", "i64"),
        ("u8*", "i64", "u8*", "i64"),
    ):
        return "ArenaBytesTransform"
    return None


# ---------------------------------------------------------------------------
# Deterministic Pure-Numeric Rust -> C ABI Lowering & Ticket Classification
# ---------------------------------------------------------------------------

_RUST_FN_HEADER_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^{]+))?\s*\{",
    re.MULTILINE,
)

_RUST_DISALLOWED_BODY_TOKENS = (
    "self",
    "Self",
    "Vec",
    "String",
    "HashMap",
    "BTreeMap",
    "HashSet",
    "Option",
    "Result",
    "Box<",
    "Arc<",
    "Rc<",
    "println!",
    "eprintln!",
    "format!",
    "vec!",
    "assert",
    "panic!",
    "match ",
    "::",
    ".iter(",
    ".into_iter(",
    ".map(",
    ".filter(",
    ".collect(",
    ".push(",
    ".swap(",
    ".chunks",
    "unsafe ",
)


def _parse_rust_param(raw: str) -> tuple[str, str] | None:
    s = raw.strip()
    if not s or ":" not in s:
        return None
    name_part, ty_part = s.split(":", 1)
    name = name_part.strip().removeprefix("mut ").strip()
    ty = re.sub(r"\s+", " ", ty_part.strip())
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        return None
    return name, ty


def _translate_rust_numeric_body_to_c(
    body: str,
    *,
    ret_c_type: str,
    len_ident_map: dict[str, str],
) -> str | None:
    """Conservatively lower a pure numeric Rust function body into C99.

    Returns None whenever any construct cannot be lowered with exact semantics.
    """
    for bad in _RUST_DISALLOWED_BODY_TOKENS:
        if bad in body:
            return None

    lines_out: list[str] = []
    raw_lines = body.splitlines()

    # Track trailing implicit return expression (last non-empty non-comment line before `}`)
    non_empty_indices = [
        idx
        for idx, ln in enumerate(raw_lines)
        if ln.strip() and not ln.strip().startswith("//")
    ]
    last_code_idx = non_empty_indices[-1] if non_empty_indices else -1

    for idx, raw_ln in enumerate(raw_lines):
        stripped = raw_ln.strip()
        if not stripped:
            lines_out.append("")
            continue
        if stripped.startswith("//"):
            lines_out.append("    " + stripped)
            continue

        ln = stripped
        # Replace `<arr>.len() as i64` or `<arr>.len()` with `n`
        for arr_name, n_var in len_ident_map.items():
            ln = re.sub(rf"\b{re.escape(arr_name)}\.len\(\)\s*(?:as\s+(?:i64|usize))?", n_var, ln)

        # Reject remaining dot-method calls (e.g. `.sin_cos()`, `.wrapping_add()`)
        if re.search(r"\.[A-Za-z_][A-Za-z0-9_]*\s*\(", ln):
            return None

        # Strip simple numeric type suffixes (`0i64`, `1_i64`, `0.0f64`)
        ln = re.sub(r"\b(\d+(?:\.\d+)?)_?(?:i64|f64|usize)\b", r"\1", ln)
        ln = re.sub(r"\s+as\s+i64\b", "", ln)
        ln = re.sub(r"\s+as\s+f64\b", "", ln)
        ln = re.sub(r"\s+as\s+usize\b", "", ln)

        # `for i in 0..n {`
        m_for = re.match(r"^for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+0\.\.([A-Za-z0-9_]+)\s*\{$", ln)
        if m_for:
            var, bound = m_for.group(1), m_for.group(2)
            lines_out.append(f"    for (int64_t {var} = 0; {var} < {bound}; {var}++) {{")
            continue

        # `while cond {`
        m_while = re.match(r"^while\s+(.+)\s*\{$", ln)
        if m_while:
            lines_out.append(f"    while ({m_while.group(1).strip()}) {{")
            continue

        # `if cond {` / `} else if cond {` / `} else {`
        m_elif = re.match(r"^\}\s*else\s+if\s+(.+)\s*\{$", ln)
        if m_elif:
            lines_out.append(f"    }} else if ({m_elif.group(1).strip()}) {{")
            continue
        m_if = re.match(r"^if\s+(.+)\s*\{$", ln)
        if m_if:
            lines_out.append(f"    if ({m_if.group(1).strip()}) {{")
            continue
        if re.match(r"^\}\s*else\s*\{$", ln):
            lines_out.append("    } else {")
            continue

        # `let [mut] x [: ty] = expr;`
        m_let = re.match(
            r"^let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([A-Za-z0-9_]+))?\s*=\s*(.+);$",
            ln,
        )
        if m_let:
            var, ty_hint, expr = m_let.group(1), (m_let.group(2) or "").strip(), m_let.group(3).strip()
            if ty_hint in ("f64",):
                c_ty = "double"
            elif ty_hint in ("i64", "usize", "isize"):
                c_ty = "int64_t"
            elif "." in expr and ret_c_type == "double":
                c_ty = "double"
            else:
                c_ty = "double" if (ret_c_type == "double" and re.search(r"\d+\.\d+", expr)) else "int64_t"
            lines_out.append(f"    {c_ty} {var} = {expr};")
            continue

        # Trailing implicit return expression in non-void Rust function
        if (
            idx == last_code_idx
            and ret_c_type != "void"
            and not ln.startswith("return ")
            and not ln.endswith(";")
            and ln not in ("{", "}")
        ):
            lines_out.append(f"    return {ln};")
            continue

        if ln in ("{", "}") or ln.endswith(";"):
            lines_out.append("    " + ln)
            continue

        return None

    return "\n".join(lines_out)


def _split_balanced_paren_py(s: str) -> tuple[str, str] | None:
    depth = 1
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return s[:i], s[i + 1 :]
    return None


def _try_lower_rust_tier3b_iterator_body(
    body: str,
    *,
    param_name: str,
    abi_class: str,
    ret_c_type: str,
) -> str | None:
    """Tier-3B fusion lowerer for idiomatic Rust `.iter().copied().filter().map().sum()/count()`."""
    elem_ty_map = {
        "ArrayI64Reduce": ("int64_t", "0"),
        "ArrayF64Reduce": ("double", "0.0"),
        "ArrayF32Reduce": ("float", "0.0f"),
        "ArrayI32Reduce": ("int32_t", "0"),
        "BytesScanI64": ("uint8_t", "0"),
    }
    if abi_class not in elem_ty_map:
        return None
    c_elem_ty, zero_lit = elem_ty_map[abi_class]
    b = re.sub(r"\s+", " ", body.strip()).rstrip(";").strip()
    prefix = f"{param_name}.iter()"
    if not b.startswith(prefix):
        return None
    rest = b[len(prefix) :].strip()
    cur_expr = f"({c_elem_ty}){param_name}[i]"
    filters: list[str] = []
    terminal: str | None = None

    while rest:
        rest = rest.lstrip()
        if rest.startswith(".copied()"):
            rest = rest[len(".copied()") :]
        elif rest.startswith(".cloned()"):
            rest = rest[len(".cloned()") :]
        elif rest.startswith(".filter("):
            sp = _split_balanced_paren_py(rest[len(".filter(") :])
            if sp is None:
                return None
            inner, rest = sp
            m_cl = re.match(r"^\|\s*&*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*(.+)$", inner.strip())
            if not m_cl:
                return None
            v, expr = m_cl.group(1), m_cl.group(2).strip()
            filters.append(re.sub(rf"\b{re.escape(v)}\b", cur_expr, expr))
        elif rest.startswith(".map("):
            sp = _split_balanced_paren_py(rest[len(".map(") :])
            if sp is None:
                return None
            inner, rest = sp
            m_cl = re.match(r"^\|\s*&*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*(.+)$", inner.strip())
            if not m_cl:
                return None
            v, expr = m_cl.group(1), m_cl.group(2).strip()
            cur_expr = "(" + re.sub(rf"\b{re.escape(v)}\b", cur_expr, expr) + ")"
        elif re.match(r"^\.sum(?:::<[^>]+>)?\(\)", rest):
            terminal = "sum"
            break
        elif rest.startswith(".count()"):
            terminal = "count"
            break
        else:
            return None

    if terminal is None:
        return None
    inner_stmt = f"acc += ({ret_c_type})({cur_expr});" if terminal == "sum" else "acc += 1;"
    if filters:
        inner_stmt = f"if ({' && '.join(filters)}) {{ {inner_stmt} }}"
    return (
        f"    {ret_c_type} acc = {zero_lit};\n"
        f"    for (int64_t i = 0; i < n; i++) {{\n"
        f"        {inner_stmt}\n"
        f"    }}\n"
        f"    return acc;"
    )


def try_lower_rust_to_c_ticket(ticket: dict[str, Any]) -> dict[str, Any] | None:
    """Attempt deterministic, semantics-preserving lowering of a pure numeric Rust function to C ABI."""
    src = str(ticket.get("source_code") or "").strip()
    if not src:
        return None
    m = _RUST_FN_HEADER_RE.search(src)
    if not m:
        return None
    fn_name = m.group(1).strip()
    params_raw = m.group(2).strip()
    ret_raw = re.sub(r"\s+", " ", (m.group(3) or "").strip())

    # Extract function body inside outer braces
    open_brace = m.end() - 1
    close_brace = src.rfind("}")
    if close_brace <= open_brace:
        return None
    body = src[open_brace + 1 : close_brace]

    raw_param_list = [p for p in params_raw.split(",") if p.strip()] if params_raw else []
    parsed_params: list[tuple[str, str]] = []
    for p in raw_param_list:
        pp = _parse_rust_param(p)
        if pp is None:
            return None
        parsed_params.append(pp)

    # Map strictly onto axon-superopt's 5 native C ABI classes
    c_sig: str | None = None
    abi_class: str | None = None
    ret_c_type = "void"
    len_ident_map: dict[str, str] = {}

    if len(parsed_params) == 1 and parsed_params[0][1] == "i64" and ret_raw == "i64":
        p0 = parsed_params[0][0]
        c_sig = f"int64_t {fn_name}(int64_t {p0})"
        abi_class = "ScalarI64"
        ret_c_type = "int64_t"
    elif (
        len(parsed_params) == 2
        and parsed_params[0][1] == "i64"
        and parsed_params[1][1] == "i64"
        and ret_raw == "i64"
    ):
        p0, p1 = parsed_params[0][0], parsed_params[1][0]
        c_sig = f"int64_t {fn_name}(int64_t {p0}, int64_t {p1})"
        abi_class = "BinaryI64"
        ret_c_type = "int64_t"
    elif len(parsed_params) == 1 and parsed_params[0][1] == "&[i64]" and ret_raw == "i64":
        p0 = parsed_params[0][0]
        c_sig = f"int64_t {fn_name}(const int64_t *{p0}, int64_t n)"
        abi_class = "ArrayI64Reduce"
        ret_c_type = "int64_t"
        len_ident_map[p0] = "n"
    elif len(parsed_params) == 1 and parsed_params[0][1] == "&[f64]" and ret_raw == "f64":
        p0 = parsed_params[0][0]
        c_sig = f"double {fn_name}(const double *{p0}, int64_t n)"
        abi_class = "ArrayF64Reduce"
        ret_c_type = "double"
        len_ident_map[p0] = "n"
    elif (
        len(parsed_params) == 2
        and parsed_params[0][1] == "&[i64]"
        and parsed_params[1][1] == "&mut [i64]"
        and ret_raw in ("", "()")
    ):
        p0, p1 = parsed_params[0][0], parsed_params[1][0]
        c_sig = f"void {fn_name}(const int64_t *{p0}, int64_t *{p1}, int64_t n)"
        abi_class = "ArrayI64Transform"
        ret_c_type = "void"
        len_ident_map[p0] = "n"
        len_ident_map[p1] = "n"
    elif len(parsed_params) == 1 and parsed_params[0][1] == "&[f32]" and ret_raw == "f32":
        p0 = parsed_params[0][0]
        c_sig = f"float {fn_name}(const float *{p0}, int64_t n)"
        abi_class = "ArrayF32Reduce"
        ret_c_type = "float"
        len_ident_map[p0] = "n"
    elif (
        len(parsed_params) == 2
        and parsed_params[0][1] == "&[f32]"
        and parsed_params[1][1] == "&mut [f32]"
        and ret_raw in ("", "()")
    ):
        p0, p1 = parsed_params[0][0], parsed_params[1][0]
        c_sig = f"void {fn_name}(const float *{p0}, float *{p1}, int64_t n)"
        abi_class = "ArrayF32Transform"
        ret_c_type = "void"
        len_ident_map[p0] = "n"
        len_ident_map[p1] = "n"
    elif len(parsed_params) == 1 and parsed_params[0][1] in ("&[u8]", "&str") and ret_raw in ("i64", "usize", "isize"):
        p0 = parsed_params[0][0]
        c_sig = f"int64_t {fn_name}(const uint8_t *{p0}, int64_t n)"
        abi_class = "BytesScanI64"
        ret_c_type = "int64_t"
        len_ident_map[p0] = "n"
    elif len(parsed_params) == 1 and parsed_params[0][1] == "&[i32]" and ret_raw in ("i64", "isize"):
        p0 = parsed_params[0][0]
        c_sig = f"int64_t {fn_name}(const int32_t *{p0}, int64_t n)"
        abi_class = "ArrayI32Reduce"
        ret_c_type = "int64_t"
        len_ident_map[p0] = "n"
    else:
        return None

    c_body: str | None = None
    if len(parsed_params) == 1 and abi_class is not None:
        c_body = _try_lower_rust_tier3b_iterator_body(
            body,
            param_name=parsed_params[0][0],
            abi_class=abi_class,
            ret_c_type=ret_c_type,
        )
    if c_body is None:
        c_body = _translate_rust_numeric_body_to_c(body, ret_c_type=ret_c_type, len_ident_map=len_ident_map)
    if c_body is None:
        return None

    c_source = f"#include <stdint.h>\n\n{c_sig} {{\n{c_body}\n}}\n"
    return {
        "kind": "request_optimization_experiment",
        "ticket_id": str(ticket.get("ticket_id") or f"rust-lowered-{fn_name}"),
        "fn_name": fn_name,
        "source_lang": "c",
        "ir_sha256": sha256_text(c_source),
        "source_code": c_source,
        "c_signature": c_sig,
        "abi_class": abi_class,
        "goal": str(ticket.get("goal") or "minimize_latency"),
        "min_speedup": float(ticket.get("min_speedup") or 1.5),
        "max_fuzz_cases": max(1024, int(ticket.get("max_fuzz_cases") or 1024)),
        "max_ulp": 64 if abi_class in ("ArrayF64Reduce", "ArrayF32Reduce") else ticket.get("max_ulp"),
        "lowered_from": "rust",
    }


def _recommend_gear1_strategies(ticket: dict[str, Any]) -> list[str]:
    goal = str(ticket.get("goal") or "").lower()
    src = str(ticket.get("source_code") or "")
    loop_depth = int(ticket.get("loop_depth") or 1)
    numeric_ops = int(ticket.get("numeric_ops") or 0)
    recs: list[str] = []
    if "if " in src or "if(" in src or goal == "branchless":
        recs.append("BranchlessSelect")
    if numeric_ops >= 12 or goal == "simd" or loop_depth >= 2:
        recs.append("SimdRestrictHint")
        recs.append("UnrollAndAccumulate")
    if not recs:
        recs.append("StrengthReduceAndClosedForm")
    return recs


def classify_tier3c1_rust_family(ticket: dict[str, Any]) -> str | None:
    """Classify non-C-ABI Rust tickets into concrete Tier-3C-1 RAII crate-harness families."""
    sig = str(ticket.get("c_signature") or "").strip()
    fn = str(ticket.get("fn_name") or "").strip()
    if not sig or sig.endswith("()") or fn.startswith(("test_", "bench_", "r20_")):
        return None
    if "&self" not in sig and "&mut self" not in sig:
        if "&[f32]" in sig and "-> Vec<f32>" in sig:
            return "tier3c1_standalone_f32_vec"
        if "&[u8]" in sig and "-> Vec<u8>" in sig:
            return "tier3c1_standalone_bytes_vec"
        if "&mut [f32]" in sig and "->" not in sig:
            return "tier3c1_standalone_mut_f32"
    if "&self" in sig or "&mut self" in sig:
        if "f32" in sig and ("[f32]" in sig or "Vec<f32>" in sig):
            return "tier3c1_method_self_f32_slice"
        return "tier3c1_method_self_raii"
    if "&mut [" in sig or "&mut Vec<" in sig:
        return "tier3c1_multi_slice_mut"
    if "&str" in sig:
        if "Option<" in sig:
            return "tier3c1_str_to_option"
        if any(t in sig for t in ("Vec<", "Result<", "String")):
            return "tier3c1_str_to_vec_or_result"
    if "&[u8]" in sig and any(t in sig for t in ("Result<", "Vec<", "String")):
        return "tier3c1_bytes_to_owned_result"
    return None


def is_live_tier3c1_vec_f32_ticket(ticket: dict[str, Any]) -> bool:
    """True when a Rust ticket is a standalone Tier-3C-1 kernel (`&[f32]->Vec<f32>`, `&[u8]->Vec<u8>`, or `&mut [f32]`)."""
    fam = classify_tier3c1_rust_family(ticket)
    if fam not in (
        "tier3c1_standalone_f32_vec",
        "tier3c1_standalone_bytes_vec",
        "tier3c1_standalone_mut_f32",
    ):
        return False
    fn_name = str(ticket.get("fn_name") or "").strip()
    src = str(ticket.get("source_code") or "").strip()
    if not fn_name or not src:
        return False
    if "self" in str(ticket.get("c_signature") or ""):
        return False
    return f"fn {fn_name}" in src


def is_live_crate_superopt_ticket(ticket: dict[str, Any]) -> bool:
    """True when a Rust crate-internal method ticket (`&self`, `&str`, crate types) has an on-disk
    `source_file` containing `source_code` verbatim, eligible for isolated Whole-Crate In-Place Superopt."""
    fam = classify_tier3c1_rust_family(ticket)
    if fam is None:
        return False
    crate_name = str(ticket.get("crate_or_suite") or "").strip()
    fn_name = str(ticket.get("fn_name") or "").strip()
    src = str(ticket.get("source_code") or "")
    sf = str(ticket.get("source_file") or "").strip()
    if not crate_name or not fn_name or not src.strip() or not sf:
        return False
    p = Path(sf)
    if not p.is_file():
        return False
    try:
        return src in p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False


def _classify_non_c_rust_reason(ticket: dict[str, Any]) -> str:
    t3c1 = classify_tier3c1_rust_family(ticket)
    if t3c1 is not None:
        return t3c1
    sig = str(ticket.get("c_signature") or "")
    fn = str(ticket.get("fn_name") or "")
    if sig.endswith("()") or fn.startswith(("test_", "bench_", "r20_")):
        return "rust_test_or_zero_arg_not_c_abi"
    return "rust_non_c_abi_needs_llvm_ir_lowering"


def _ensure_c_headers(source_code: str) -> str:
    if ("int64_t" in source_code or "uint64_t" in source_code or "int32_t" in source_code) and "#include <stdint.h>" not in source_code:
        return "#include <stdint.h>\n" + source_code
    return source_code


def compute_source_sha256(ticket: dict[str, Any]) -> str:
    src = str(ticket.get("source_code") or "")
    if src:
        return sha256_text(src)
    ir_sha = str(ticket.get("ir_sha256") or "").strip().lower()
    if ir_sha:
        return ir_sha
    return sha256_text(json.dumps(ticket, sort_keys=True))


def classify_ticket(ticket: dict[str, Any], *, min_speedup: float = 1.5) -> dict[str, Any]:
    """Classify a ticket into an execution tier and prepare an `axon-superopt` ticket if executable.

    Tiers (lower = higher execution priority):
      0: Native C / LLVM-IR ticket with valid `axon-superopt` C ABI signature
      1: Pure-numeric Rust ticket deterministically lowered to valid C ABI
      2: Non-C-ABI ticket (e.g., complex Rust AST/slice/f32 method) — triaged honestly, never faked
    """
    lang_raw = str(ticket.get("source_lang") or "c").strip().lower()
    sig = str(ticket.get("c_signature") or "").strip()
    fn_name = str(ticket.get("fn_name") or "").strip()
    src = str(ticket.get("source_code") or "")
    recs = _recommend_gear1_strategies(ticket)

    if lang_raw in ("c", "c99", "c11", "llvm_ir", "ll", "llvm", "llvm-ir"):
        norm_lang = "llvm_ir" if lang_raw in ("llvm_ir", "ll", "llvm", "llvm-ir") else "c"
        abi_class = parse_c_abi_signature(sig)
        if abi_class and fn_name and src.strip():
            prepared_src = _ensure_c_headers(src) if norm_lang == "c" else src
            eff_min_speedup = max(float(min_speedup), float(ticket.get("min_speedup") or 0.0))
            st: dict[str, Any] = {
                "kind": str(ticket.get("kind") or "request_optimization_experiment"),
                "ticket_id": str(ticket.get("ticket_id") or f"c-{fn_name}-{sha256_text(prepared_src)[:8]}"),
                "fn_name": fn_name,
                "source_lang": norm_lang,
                "ir_sha256": sha256_text(prepared_src),
                "source_code": prepared_src,
                "c_signature": sig,
                "goal": str(ticket.get("goal") or "minimize_latency"),
                "min_speedup": eff_min_speedup,
                "max_fuzz_cases": max(1024, int(ticket.get("max_fuzz_cases") or 1024)),
            }
            if ticket.get("max_ulp") is not None:
                st["max_ulp"] = int(ticket["max_ulp"])
            elif abi_class in ("ArrayF64Reduce", "ArrayF32Reduce"):
                st["max_ulp"] = 64
            return {
                "executable": True,
                "tier": 0,
                "abi_class": abi_class,
                "reason": f"native_{norm_lang}_{abi_class}",
                "superopt_ticket": st,
                "recommended_strategies": recs,
            }
        return {
            "executable": False,
            "tier": 2,
            "abi_class": None,
            "reason": "unsupported_c_signature_or_empty_source",
            "superopt_ticket": None,
            "recommended_strategies": recs,
        }

    if lang_raw == "rust":
        lowered = try_lower_rust_to_c_ticket(ticket)
        if lowered is not None:
            lowered["min_speedup"] = max(float(min_speedup), float(lowered.get("min_speedup") or 0.0))
            return {
                "executable": True,
                "tier": 1,
                "abi_class": lowered.get("abi_class"),
                "reason": f"rust_lowered_to_c_{lowered.get('abi_class')}",
                "superopt_ticket": {k: v for k, v in lowered.items() if k not in ("abi_class", "lowered_from")},
                "recommended_strategies": recs,
            }
        if is_live_tier3c1_vec_f32_ticket(ticket):
            eff_min_speedup = max(float(min_speedup), float(ticket.get("min_speedup") or 0.0))
            fam_reason = classify_tier3c1_rust_family(ticket) or "tier3c1_standalone_f32_vec"
            abi_tag = {
                "tier3c1_standalone_f32_vec": "Tier3C1VecF32",
                "tier3c1_standalone_bytes_vec": "Tier3C1BytesVec",
                "tier3c1_standalone_mut_f32": "Tier3C1MutF32",
            }.get(fam_reason, "Tier3C1Raii")
            st_t3c1: dict[str, Any] = {
                "kind": str(ticket.get("kind") or "request_optimization_experiment"),
                "ticket_id": str(ticket.get("ticket_id") or f"rust-t3c1-{fn_name}-{sha256_text(src)[:8]}"),
                "fn_name": fn_name,
                "source_lang": "rust",
                "executor": "tier3c1_raii",
                "ir_sha256": sha256_text(src),
                "source_code": src,
                "c_signature": sig,
                "goal": str(ticket.get("goal") or "minimize_latency"),
                "min_speedup": eff_min_speedup,
                "max_fuzz_cases": max(256, int(ticket.get("max_fuzz_cases") or 256)),
            }
            return {
                "executable": True,
                "tier": 1,
                "abi_class": abi_tag,
                "reason": fam_reason,
                "superopt_ticket": st_t3c1,
                "recommended_strategies": [
                    "PreAllocVecCapacity",
                    "PreSizedVecSliceWrite",
                    "PreSizedBytesSliceWrite",
                    "IterMutBoundsFree",
                ],
            }
        if is_live_crate_superopt_ticket(ticket):
            eff_min_speedup = max(float(min_speedup), float(ticket.get("min_speedup") or 0.0))
            fam_reason = classify_tier3c1_rust_family(ticket) or "tier3c1_method_self_raii"
            st_crate: dict[str, Any] = {
                "kind": str(ticket.get("kind") or "request_optimization_experiment"),
                "ticket_id": str(ticket.get("ticket_id") or f"crate-{fn_name}-{sha256_text(src)[:8]}"),
                "crate_or_suite": str(ticket.get("crate_or_suite") or ""),
                "source_file": str(ticket.get("source_file") or ""),
                "fn_name": fn_name,
                "source_lang": "rust",
                "executor": "crate_superopt",
                "ir_sha256": sha256_text(src),
                "source_code": src,
                "c_signature": sig,
                "goal": str(ticket.get("goal") or "minimize_latency"),
                "min_speedup": eff_min_speedup,
            }
            return {
                "executable": True,
                "tier": 1,
                "abi_class": "CrateInPlaceRust",
                "reason": f"crate_inplace_{fam_reason}",
                "superopt_ticket": st_crate,
                "recommended_strategies": [
                    "CratePreAllocVecCapacity",
                    "CratePreAllocStringCapacity",
                    "CratePreSizedVecSliceWrite",
                    "CrateInlineAlways",
                ],
            }
        return {
            "executable": False,
            "tier": 2,
            "abi_class": None,
            "reason": _classify_non_c_rust_reason(ticket),
            "superopt_ticket": None,
            "recommended_strategies": recs,
        }

    return {
        "executable": False,
        "tier": 2,
        "abi_class": None,
        "reason": f"unsupported_source_lang_{lang_raw}",
        "superopt_ticket": None,
        "recommended_strategies": recs,
    }


# ---------------------------------------------------------------------------
# State & Ticket Selection / Prioritization
# ---------------------------------------------------------------------------


def load_worker_state(state_path: Path) -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "schema": SCHEMA_WORKER_STATE,
        "updated_utc": "",
        "updated_et": "",
        "total_runs": 0,
        "total_tickets_processed": 0,
        "total_verified_wins": 0,
        "total_dapo_exported": 0,
        "total_counterexamples_quarantined": 0,
        "total_deferred_non_c_abi": 0,
        "processed": {},
        "error_cooldowns": {},
        "input_sha_to_ticket_id": {},
        "dapo_exported_keys": [],
        "counterexample_keys": [],
    }
    if not state_path.is_file():
        return default_state
    try:
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for k, v in default_state.items():
                loaded.setdefault(k, v)
            if not isinstance(loaded.get("processed"), dict):
                loaded["processed"] = {}
            if not isinstance(loaded.get("input_sha_to_ticket_id"), dict):
                loaded["input_sha_to_ticket_id"] = {}
            return loaded
    except Exception:
        pass
    return default_state


def load_unique_tickets(tickets_path: Path) -> list[dict[str, Any]]:
    raw = read_jsonl(tickets_path)
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for idx, row in enumerate(raw):
        tid = str(row.get("ticket_id") or row.get("dedup_key") or "").strip()
        if not tid:
            fn = str(row.get("fn_name") or f"anon_{idx}").strip()
            tid = f"ticket-{fn}-{compute_source_sha256(row)[:8]}"
        row = dict(row)
        row["ticket_id"] = tid
        row["_source_sha256"] = compute_source_sha256(row)
        if tid not in by_id:
            order.append(tid)
        by_id[tid] = row
    return [by_id[tid] for tid in order]


def select_pending_tickets(
    tickets: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    max_tickets: int,
    min_speedup: float = 1.5,
    force: bool = False,
    ticket_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Deduplicate against cursor state, prioritize executable & high-score tickets, and cap batch."""
    processed_map: dict[str, Any] = state.get("processed") or {}
    cooldowns_map: dict[str, Any] = state.get("error_cooldowns") or {}
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    filter_set = set(ticket_ids) if ticket_ids else None

    skipped_already_processed = 0
    skipped_inactive_status = 0
    pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_fn_keys: set[tuple[str, str, str]] = set()

    for ticket in tickets:
        tid = str(ticket["ticket_id"])
        if filter_set is not None and tid not in filter_set:
            continue
        status_val = str(ticket.get("status") or "").strip().lower()
        if not force and status_val not in ACTIVE_TICKET_STATUSES:
            skipped_inactive_status += 1
            continue

        src_sha = str(ticket.get("_source_sha256") or compute_source_sha256(ticket))
        prev = processed_map.get(tid)
        if not force and isinstance(prev, dict) and prev.get("source_sha256") == src_sha:
            skipped_already_processed += 1
            continue

        # Skip tickets currently in error cooldown so persistent timeouts/failures
        # never head-of-line block the remaining backlog.
        cd = cooldowns_map.get(tid)
        if (
            not force
            and filter_set is None
            and isinstance(cd, dict)
            and cd.get("source_sha256") == src_sha
            and str(cd.get("cooldown_until_utc") or "") > now_iso
        ):
            skipped_already_processed += 1
            continue

        cls = classify_ticket(ticket, min_speedup=min_speedup)
        # Deduplicate identical (crate, source_file, fn_name) within a single batch so
        # duplicate tickets (e.g. 3x emit_call) cannot monopolize all batch slots.
        fn_key = (
            str(ticket.get("crate_or_suite") or ""),
            str(ticket.get("source_file") or ""),
            str(ticket.get("fn_name") or ""),
        )
        if filter_set is None and fn_key != ("", "", "") and fn_key in seen_fn_keys:
            continue
        seen_fn_keys.add(fn_key)
        pending.append((ticket, cls))

    # Prioritize: Tier 0 (native C/LLVM-IR) -> Tier 1 (lowered Rust numeric) -> Tier 2 (Rust triage),
    # breaking ties by descending priority_score then deterministic ticket_id.
    pending.sort(
        key=lambda item: (
            int(item[1]["tier"]),
            -float(item[0].get("priority_score") or 0.0),
            str(item[0]["ticket_id"]),
        )
    )

    cap = max(0, int(max_tickets))
    selected = pending[:cap]
    remaining = pending[cap:]
    return {
        "selected": selected,
        "remaining": remaining,
        "skipped_already_processed": skipped_already_processed,
        "skipped_inactive_status": skipped_inactive_status,
        "total_pending_before_cap": len(pending),
    }


# ---------------------------------------------------------------------------
# Subprocess Execution (`axon-superopt run` & `axon-superopt export-dapo`)
# ---------------------------------------------------------------------------


def _extract_counterexamples_from_outcome(
    ticket: dict[str, Any],
    superopt_ticket: dict[str, Any],
    outcome: dict[str, Any],
    *,
    ts_utc: str,
    ts_et: str,
) -> list[dict[str, Any]]:
    """Extract every `WrongAcc > 0` / failed-equivalence candidate for quarantine."""
    quarantined: list[dict[str, Any]] = []
    tid = str(ticket["ticket_id"])
    fn_name = str(outcome.get("fn_name") or superopt_ticket.get("fn_name") or "")
    c_sig = str(superopt_ticket.get("c_signature") or ticket.get("c_signature") or "")
    in_sha = str(outcome.get("input_sha256") or superopt_ticket.get("ir_sha256") or "")

    winner = outcome.get("winner") if isinstance(outcome.get("winner"), dict) else None
    baseline_src = str(
        superopt_ticket.get("source_code") or superopt_ticket.get("baseline_source") or ""
    ).strip()
    winner_wa = winner.get("wrong_acc") if winner else None
    verified_src = (
        (str(winner.get("candidate_source") or "").strip() or baseline_src)
        if (winner and winner_wa is not None and int(winner_wa) == 0)
        else baseline_src
    )

    for ev in outcome.get("candidates_evaluated") or []:
        if not isinstance(ev, dict):
            continue
        ver = ev.get("verification") if isinstance(ev.get("verification"), dict) else None
        if ver is None:
            continue
        wa = int(ver.get("wrong_acc") or 0)
        passed = bool(ver.get("passed", True))
        cx = ver.get("counterexample") if isinstance(ver.get("counterexample"), dict) else None
        if wa <= 0 and passed and cx is None:
            continue
        wa = max(1, wa)
        cx_case = str((cx or {}).get("case_name") or "mismatch")
        cx_idx = int((cx or {}).get("case_index") or 0)
        cand_sha = str(ev.get("candidate_sha256") or "")
        dedup_key = f"{tid}:{cand_sha}:{cx_case}:{cx_idx}"
        quarantined.append(
            {
                "schema": SCHEMA_COUNTEREXAMPLE,
                "dedup_key": dedup_key,
                "ticket_id": tid,
                "crate_or_suite": str(ticket.get("crate_or_suite") or ""),
                "fn_name": fn_name,
                "c_signature": c_sig,
                "input_sha256": in_sha,
                "candidate_sha256": cand_sha,
                "strategy": str(ev.get("strategy") or "unknown"),
                "wrong_acc": wa,
                "counterexample": cx,
                "candidate_source": str(
                    ev.get("candidate_source") or ev.get("failed_code") or ev.get("rejected_source") or ""
                ),
                "baseline_source": baseline_src,
                "verified_source": verified_src,
                "rejection_reason": str(ev.get("rejection_reason") or f"WrongAcc={wa}"),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
            }
        )

    # Extra defense-in-depth: if a supposed winner ever carried wrong_acc > 0, quarantine it too!
    if winner and int(winner.get("wrong_acc") or 0) > 0:
        wa = int(winner.get("wrong_acc") or 1)
        cand_sha = str(winner.get("candidate_sha256") or "")
        quarantined.append(
            {
                "schema": SCHEMA_COUNTEREXAMPLE,
                "dedup_key": f"{tid}:{cand_sha}:winner_hard_gate_violation:0",
                "ticket_id": tid,
                "crate_or_suite": str(ticket.get("crate_or_suite") or ""),
                "fn_name": fn_name,
                "c_signature": c_sig,
                "input_sha256": in_sha,
                "candidate_sha256": cand_sha,
                "strategy": str(winner.get("strategy") or "unknown"),
                "wrong_acc": wa,
                "counterexample": None,
                "candidate_source": str(winner.get("candidate_source") or ""),
                "baseline_source": baseline_src,
                "verified_source": baseline_src,
                "rejection_reason": f"HARD GATE VIOLATION: winner had wrong_acc={wa}",
                "ts_utc": ts_utc,
                "ts_et": ts_et,
            }
        )

    return quarantined


def invoke_axon_superopt_run(
    superopt_ticket: dict[str, Any],
    *,
    axon_superopt_bin: Path,
    lockfile_path: Path,
    mode: str = "gear1",
    llm_endpoint: str | None = None,
    force: bool = False,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run `/home/cklaus/projects/axon/target/release/axon-superopt run --json` on one ticket."""
    if not axon_superopt_bin.is_file():
        raise FileNotFoundError(f"axon-superopt binary not found: {axon_superopt_bin}")

    validated_endpoint = validate_llm_endpoint(llm_endpoint)
    lockfile_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="axon-superopt-worker-") as td:
        tpath = Path(td) / "ticket.jsonl"
        tpath.write_text(json.dumps(superopt_ticket, ensure_ascii=False) + "\n", encoding="utf-8")

        cmd = [
            str(axon_superopt_bin),
            "run",
            "--tickets",
            str(tpath),
            "--lockfile",
            str(lockfile_path),
            "--json",
        ]
        if force:
            cmd.append("--force")
        if mode == "auto" and validated_endpoint:
            cmd.extend(["--live-llm", "--llm-url", validated_endpoint])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"axon-superopt run failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        parsed = json.loads(proc.stdout)
        if not isinstance(parsed, list) or not parsed:
            raise RuntimeError("axon-superopt run returned empty JSON outcomes list")
        return parsed[0]


def invoke_tier3c1_superopt_run(
    superopt_ticket: dict[str, Any],
    *,
    axon_polyglot_bin: Path,
    lockfile_path: Path,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run `axon-polyglot tier3c1-superopt` on a standalone Rust `(&[f32]) -> Vec<f32>` ticket.

    Enforces `WrongAcc == 0` fail-closed and writes promoted wins into `superopt.lock.json` so
    `export_verified_dapo_wins` and `axon-polyglot build --superopt` consume them seamlessly.
    """
    if not axon_polyglot_bin.is_file():
        raise FileNotFoundError(f"axon-polyglot binary not found: {axon_polyglot_bin}")

    fn_name = str(superopt_ticket.get("fn_name") or "").strip()
    baseline_src = str(superopt_ticket.get("source_code") or "")
    c_sig = str(superopt_ticket.get("c_signature") or "")
    min_speedup = float(superopt_ticket.get("min_speedup") or 1.15)
    in_sha = sha256_text(baseline_src)
    lockfile_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="axon-tier3c1-worker-") as td:
        rs_path = Path(td) / f"{fn_name}.rs"
        rs_path.write_text(baseline_src, encoding="utf-8")
        cmd = [
            str(axon_polyglot_bin),
            "tier3c1-superopt",
            str(rs_path),
            "--fn-name",
            fn_name,
            "--min-speedup",
            f"{min_speedup:.6f}",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"axon-polyglot tier3c1-superopt failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        raw = json.loads(proc.stdout)

    promoted = bool(raw.get("promoted", False))
    wrong_acc = int(raw.get("wrong_acc", 1))
    speedup = float(raw.get("best_speedup") or raw.get("speedup_ratio") or 0.0)
    cand_src = str(raw.get("best_candidate_source") or "")
    cand_sha = sha256_text(cand_src) if cand_src else ""
    strategy = str(raw.get("best_strategy") or "Tier3C1Raii")
    base_ns = float(raw.get("baseline_median_ns") or 0.0)
    cand_ns = float(raw.get("candidate_median_ns") or 0.0)
    fuzz_passed = int(raw.get("fuzz_cases_passed") or 0)
    for rep_item in raw.get("reports") or []:
        if isinstance(rep_item, list) and len(rep_item) == 2 and isinstance(rep_item[1], dict):
            rep_strat, rep = str(rep_item[0]), rep_item[1]
            if rep_strat == strategy:
                base_ns = float(rep.get("baseline_median_ns") or base_ns)
                cand_ns = float(rep.get("candidate_median_ns") or cand_ns)
                fuzz_passed = int(rep.get("cases_verified") or fuzz_passed)
                break

    candidates_eval: list[dict[str, Any]] = []
    if wrong_acc > 0:
        candidates_eval.append(
            {
                "strategy": strategy,
                "candidate_sha256": cand_sha,
                "candidate_source": cand_src,
                "verification": {
                    "passed": False,
                    "wrong_acc": wrong_acc,
                    "counterexample": {"case_name": "tier3c1_raii_mismatch", "case_index": 0},
                },
                "rejection_reason": f"Tier-3C-1 RAII differential check failed (WrongAcc={wrong_acc})",
            }
        )

    winner: dict[str, Any] | None = None
    if promoted and wrong_acc == 0 and cand_src and speedup >= min_speedup:
        winner = {
            "fn_name": fn_name,
            "c_signature": c_sig,
            "source_lang": "rust",
            "strategy": strategy,
            "input_sha256": in_sha,
            "candidate_sha256": cand_sha,
            "baseline_source": baseline_src,
            "candidate_source": cand_src,
            "speedup_ratio": speedup,
            "baseline_median_ns": base_ns,
            "candidate_median_ns": cand_ns,
            "fuzz_cases_passed": fuzz_passed,
            "wrong_acc": 0,
            "timestamp": utc_now_iso(),
        }
        # Persist verified WrongAcc == 0 win into lockfile atomically
        lf_obj: dict[str, Any] = {"schema": "axon.superopt.lockfile/1", "entries": {}}
        if lockfile_path.is_file():
            try:
                loaded = json.loads(lockfile_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                    lf_obj = loaded
            except Exception:
                pass
        lf_obj["entries"][in_sha] = winner
        atomic_write_json(lockfile_path, lf_obj)

    return {
        "fn_name": fn_name,
        "input_sha256": in_sha,
        "promoted": winner is not None,
        "from_lockfile": False,
        "wrong_acc": wrong_acc,
        "winner": winner,
        "candidates_evaluated": candidates_eval,
    }


def _extract_rust_code_block(text: str) -> str:
    m = re.search(r"```(?:rust|rs)?\s*\n(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def rank_candidates_with_smallmodel(context: str, candidates: list[str], *, device: str = "cpu") -> list[str]:
    """Pre-rank superopt candidates using served `axon-small-superopt` (graceful no-op if unavailable)."""
    if len(candidates) <= 1:
        return list(candidates)
    try:
        import axon_smallmodel_infer as _sm_infer

        res = _sm_infer.rank_superopt_candidates(context, candidates, device=device)
        if res.get("available") and res.get("ranked"):
            return [str(r["candidate"]) for r in res["ranked"]]
    except Exception:
        pass
    return list(candidates)


def propose_llm_crate_rust_candidates(
    *,
    fn_name: str,
    c_signature: str,
    baseline_src: str,
    llm_endpoint: str,
    timeout_sec: int = 45,
) -> list[dict[str, str]]:
    """Request a semantics-preserving Rust optimization rewrite from a validated non-18307 LLM endpoint."""
    import urllib.request

    validated = validate_llm_endpoint(llm_endpoint)
    if not validated:
        return []
    url = validated.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = (url + "/chat/completions") if url.endswith("/v1") else (url + "/v1/chat/completions")

    prompt = (
        f"Optimize Rust function `{fn_name}` (`{c_signature}`) for CPU speed (WrongAcc == 0). "
        f"Keep exact signature & indentation. Reply concisely with ONLY one ```rust``` block.\n\n"
        f"```rust\n{baseline_src}\n```"
    )
    llm_model = os.environ.get("AXON_SUPEROPT_LLM_MODEL", "fusen-local").strip() or "fusen-local"
    payload = json.dumps(
        {
            "model": llm_model,
            "temperature": 0.2,
            "max_tokens": 1536,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Rust performance engineer. Emit only one valid ```rust``` code block.",
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer axon-superopt-local",
            "User-Agent": "axon-crate-superopt/1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read(262144).decode("utf-8", "replace"))
        choices = body.get("choices") or []
        if not choices:
            return []
        content = str(((choices[0] or {}).get("message") or {}).get("content") or "")
        code = _extract_rust_code_block(content)
        if code and f"fn {fn_name}" in code and code.strip() != baseline_src.strip():
            return [{"strategy": "LlmCrateRewrite", "source": code}]
    except Exception:
        return []
    return []


def invoke_crate_superopt_run(
    superopt_ticket: dict[str, Any],
    *,
    axon_polyglot_bin: Path,
    lockfile_path: Path,
    mode: str = "gear1",
    llm_endpoint: str | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Run `axon-polyglot crate-superopt` on a crate-internal Rust method in an isolated overlay.

    Enforces `WrongAcc == 0` (100% crate test suite pass) and writes verified wins into
    `superopt.lock.json` so `export_verified_dapo_wins` exports them to DAPO seamlessly.
    """
    if not axon_polyglot_bin.is_file():
        raise FileNotFoundError(f"axon-polyglot binary not found: {axon_polyglot_bin}")

    crate_name = str(superopt_ticket.get("crate_or_suite") or "").strip()
    source_file = str(superopt_ticket.get("source_file") or "").strip()
    fn_name = str(superopt_ticket.get("fn_name") or "").strip()
    baseline_src = str(superopt_ticket.get("source_code") or "")
    c_sig = str(superopt_ticket.get("c_signature") or "")
    min_speedup = float(superopt_ticket.get("min_speedup") or 1.15)
    in_sha = sha256_text(baseline_src)
    lockfile_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="axon-crate-superopt-") as td:
        base_path = Path(td) / f"{fn_name}.rs"
        base_path.write_text(baseline_src, encoding="utf-8")
        cmd = [
            str(axon_polyglot_bin),
            "crate-superopt",
            "--crate",
            crate_name,
            "--file",
            source_file,
            "--fn-name",
            fn_name,
            "--baseline-file",
            str(base_path),
            "--min-speedup",
            f"{min_speedup:.6f}",
        ]
        if mode == "auto" and llm_endpoint:
            llm_cands = propose_llm_crate_rust_candidates(
                fn_name=fn_name,
                c_signature=c_sig,
                baseline_src=baseline_src,
                llm_endpoint=llm_endpoint,
            )
            if llm_cands:
                extra_path = Path(td) / "extra_candidates.json"
                extra_path.write_text(json.dumps(llm_cands), encoding="utf-8")
                cmd.extend(["--extra-candidates", str(extra_path)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"axon-polyglot crate-superopt failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        raw = json.loads(proc.stdout)

    promoted = bool(raw.get("promoted", False))
    wrong_acc = int(raw.get("wrong_acc", 1))
    speedup = float(raw.get("best_speedup") or 0.0)
    cand_src = str(raw.get("best_candidate_source") or "")
    cand_sha = sha256_text(cand_src) if cand_src else ""
    strategy = str(raw.get("best_strategy") or "CrateInPlace")
    base_ns = 0.0
    cand_ns = 0.0
    tests_passed = int(raw.get("baseline_tests_passed") or 0)
    candidates_eval: list[dict[str, Any]] = []

    for rep in raw.get("reports") or []:
        if not isinstance(rep, dict):
            continue
        r_strat = str(rep.get("strategy") or "")
        if r_strat == strategy:
            base_ns = float(rep.get("baseline_median_ns") or base_ns)
            cand_ns = float(rep.get("candidate_median_ns") or cand_ns)
            tests_passed = int(rep.get("candidate_tests_passed") or tests_passed)
        r_wa = int(rep.get("wrong_acc") or 0)
        r_passed = bool(rep.get("passed", False)) and r_wa == 0
        candidates_eval.append(
            {
                "strategy": r_strat,
                "candidate_sha256": "",
                "candidate_source": "",
                "speedup_ratio": float(rep.get("speedup_ratio") or 0.0),
                "verification": {
                    "passed": r_passed,
                    "wrong_acc": r_wa,
                    "counterexample": (
                        {"case_name": "crate_test_regression", "case_index": 0}
                        if (r_wa > 0 and bool(rep.get("compiled", False)))
                        else None
                    ),
                },
                "rejection_reason": str(rep.get("rejection_reason") or ("crate test failed" if r_wa > 0 else "")),
            }
        )

    winner: dict[str, Any] | None = None
    if promoted and wrong_acc == 0 and cand_src and speedup >= min_speedup:
        winner = {
            "fn_name": fn_name,
            "c_signature": c_sig,
            "source_lang": "rust",
            "strategy": strategy,
            "input_sha256": in_sha,
            "candidate_sha256": cand_sha,
            "baseline_source": baseline_src,
            "candidate_source": cand_src,
            "speedup_ratio": speedup,
            "baseline_median_ns": base_ns,
            "candidate_median_ns": cand_ns,
            "fuzz_cases_passed": tests_passed,
            "wrong_acc": 0,
            "timestamp": utc_now_iso(),
        }
        lf_obj: dict[str, Any] = {"schema": "axon.superopt.lockfile/1", "entries": {}}
        if lockfile_path.is_file():
            try:
                loaded = json.loads(lockfile_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                    lf_obj = loaded
            except Exception:
                pass
        lf_obj["entries"][in_sha] = winner
        atomic_write_json(lockfile_path, lf_obj)

    return {
        "fn_name": fn_name,
        "input_sha256": in_sha,
        "promoted": winner is not None,
        "from_lockfile": False,
        "wrong_acc": wrong_acc,
        "winner": winner,
        "candidates_evaluated": candidates_eval,
    }


def quarantine_counterexamples(
    counterexamples_out: Path,
    new_rows: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> tuple[int, int, list[str]]:
    """Deduplicate and append `WrongAcc > 0` counterexamples to `superopt_counterexamples.jsonl`."""
    existing = read_jsonl(counterexamples_out)
    seen: set[str] = set()
    for r in existing:
        k = str(r.get("dedup_key") or "")
        if not k:
            cx = r.get("counterexample") if isinstance(r.get("counterexample"), dict) else {}
            k = f"{r.get('ticket_id', '')}:{r.get('candidate_sha256', '')}:{cx.get('case_name', '')}:{cx.get('case_index', 0)}"
        seen.add(k)

    to_add: list[dict[str, Any]] = []
    for row in new_rows:
        k = str(row.get("dedup_key") or "")
        if not k or k in seen:
            continue
        seen.add(k)
        to_add.append(row)

    if to_add and not dry_run:
        append_jsonl(counterexamples_out, to_add)
    return len(to_add), len(existing) + len(to_add), sorted(seen)


def _export_dapo_from_lockfile_python(lockfile_path: Path, min_speedup: float) -> list[dict[str, Any]]:
    """Fallback Python lockfile -> DAPO pair converter matching `axon-superopt export-dapo` exactly."""
    if not lockfile_path.is_file():
        return []
    lf = json.loads(lockfile_path.read_text(encoding="utf-8"))
    entries = lf.get("entries") if isinstance(lf, dict) else {}
    if not isinstance(entries, dict):
        return []
    pairs: list[dict[str, Any]] = []
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        if int(entry.get("wrong_acc", 1)) != 0:
            continue
        speedup = float(entry.get("speedup_ratio") or 0.0)
        if speedup < min_speedup:
            continue
        cand_src = str(entry.get("candidate_source") or "").strip()
        if not cand_src:
            continue
        if sha256_text(str(entry.get("candidate_source") or "")) != str(entry.get("candidate_sha256") or ""):
            continue
        lang = str(entry.get("source_lang") or "c")
        if lang == "llvm_ir":
            ext, lang_label = "ll", "LLVM IR"
        elif lang == "rust":
            ext, lang_label = "rs", "Rust"
        else:
            ext, lang_label = "c", "C"
        base_src = str(entry.get("baseline_source") or "").strip()
        if not base_src:
            base_src = f"/* baseline kernel input_sha256={entry.get('input_sha256', '')} */\n{entry.get('c_signature', '')};"
        if base_src == cand_src:
            continue
        fn_name = str(entry.get("fn_name") or "kernel")
        c_sig = str(entry.get("c_signature") or "")
        prompt = (
            f"Superoptimize the following {lang_label} function `{fn_name}` (`{c_sig}`) "
            f"for maximum speed over clang -O3 with zero-tolerance equivalence (WrongAcc == 0):\n\n"
            f"```{ext}\n{base_src}\n```"
        )
        pairs.append(
            {
                "schema": SCHEMA_SUPEROPT_DAPO,
                "source": "superopt_wins",
                "bucket": "superopt_verified_speedup",
                "fn_name": fn_name,
                "c_signature": c_sig,
                "source_lang": lang,
                "strategy": str(entry.get("strategy") or ""),
                "input_sha256": str(entry.get("input_sha256") or ""),
                "candidate_sha256": str(entry.get("candidate_sha256") or ""),
                "speedup_ratio": speedup,
                "baseline_median_ns": float(entry.get("baseline_median_ns") or 0.0),
                "candidate_median_ns": float(entry.get("candidate_median_ns") or 0.0),
                "fuzz_cases_passed": int(entry.get("fuzz_cases_passed") or 0),
                "wrong_acc": 0,
                "wrong_accepted": False,
                "verified": True,
                "timestamp": str(entry.get("timestamp") or utc_now_iso()),
                "prompt": prompt,
                "baseline_code": base_src,
                "optimized_code": cand_src,
                "rejected": f"```{ext}\n{base_src}\n```",
                "chosen": f"```{ext}\n{cand_src}\n```",
            }
        )
    return pairs


def export_verified_dapo_wins(
    *,
    lockfile_path: Path,
    dapo_out: Path,
    min_speedup: float,
    axon_superopt_bin: Path,
    input_sha_to_ticket_id: dict[str, str],
    looped_mirror_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export verified (`WrongAcc == 0`, `>= min_speedup`) lockfile wins into deduplicated DAPO JSONL."""
    exported_candidates: list[dict[str, Any]] = []
    used_cli_export = False

    if lockfile_path.is_file():
        if axon_superopt_bin.is_file():
            with tempfile.TemporaryDirectory(prefix="axon-superopt-dapo-") as td:
                tmp_export = Path(td) / "exported.jsonl"
                proc = subprocess.run(
                    [
                        str(axon_superopt_bin),
                        "export-dapo",
                        "--lockfile",
                        str(lockfile_path),
                        "--out",
                        str(tmp_export),
                        "--min-speedup",
                        f"{float(min_speedup):.6f}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and tmp_export.is_file():
                    exported_candidates = read_jsonl(tmp_export)
                    used_cli_export = True
                else:
                    exported_candidates = _export_dapo_from_lockfile_python(lockfile_path, min_speedup)
        else:
            exported_candidates = _export_dapo_from_lockfile_python(lockfile_path, min_speedup)

    # Load existing verified DAPO rows and deduplicate by (ticket_id, candidate_sha256)
    existing_rows = read_jsonl(dapo_out)
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    existing_keys: set[tuple[str, str]] = set()

    def _is_valid_verified_dapo_row(row: dict[str, Any], *, check_min_speedup: bool) -> bool:
        # HARD GATE: WrongAcc == 0 and wrong_accepted == False!
        if int(row.get("wrong_acc", 1) or 0) != 0:
            return False
        if bool(row.get("wrong_accepted", False)):
            return False
        if row.get("verified") is False:
            return False
        speedup = float(row.get("speedup_ratio") or 0.0)
        if check_min_speedup and speedup < float(min_speedup):
            return False
        base = str(row.get("rejected") or row.get("baseline_code") or "").strip()
        opt = str(row.get("chosen") or row.get("optimized_code") or "").strip()
        if not base or not opt or base == opt:
            return False
        return True

    def _row_dedup_key(row: dict[str, Any]) -> tuple[str, str]:
        in_sha = str(row.get("input_sha256") or "").strip().lower()
        cand_sha = str(row.get("candidate_sha256") or "").strip().lower()
        fn_name = str(row.get("fn_name") or "kernel").strip()
        tid = str(row.get("ticket_id") or input_sha_to_ticket_id.get(in_sha) or f"superopt-{fn_name}-{in_sha[:12]}")
        return tid, cand_sha

    for row in existing_rows:
        if not _is_valid_verified_dapo_row(row, check_min_speedup=False):
            continue
        tid, cand_sha = _row_dedup_key(row)
        row = dict(row)
        row["ticket_id"] = tid
        row["wrong_acc"] = 0
        row["wrong_accepted"] = False
        row["verified"] = True
        merged[(tid, cand_sha)] = row
        existing_keys.add((tid, cand_sha))

    new_exported = 0
    for row in exported_candidates:
        if not _is_valid_verified_dapo_row(row, check_min_speedup=True):
            continue
        tid, cand_sha = _row_dedup_key(row)
        row = dict(row)
        row["ticket_id"] = tid
        row["wrong_acc"] = 0
        row["wrong_accepted"] = False
        row["verified"] = True
        key = (tid, cand_sha)
        if key not in merged:
            merged[key] = row
            new_exported += 1
        elif float(row.get("speedup_ratio") or 0.0) > float(merged[key].get("speedup_ratio") or 0.0):
            merged[key] = row

    ordered_rows = sorted(
        merged.values(),
        key=lambda r: (-float(r.get("speedup_ratio") or 0.0), str(r.get("ticket_id") or ""), str(r.get("candidate_sha256") or "")),
    )

    if not dry_run and (new_exported > 0 or (ordered_rows and not dapo_out.is_file())):
        payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ordered_rows)
        atomic_write_text(dapo_out, payload)
        if looped_mirror_path is not None and looped_mirror_path != dapo_out:
            try:
                atomic_write_text(looped_mirror_path, payload)
            except Exception:
                pass

    return {
        "new_exported": new_exported,
        "total_dapo_rows": len(ordered_rows),
        "used_cli_export": used_cli_export,
        "dapo_keys": [f"{tid}:{csha}" for tid, csha in sorted(merged.keys())],
        "rows": ordered_rows,
    }




def reopen_research_challenger_tickets(
    tickets: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    research_queue_path: Path,
    counterexamples_path: Path,
    max_reopen: int = 5,
) -> dict[str, Any]:
    """Reopen counterexample/non-promoted tickets with rotating frontier research strategies.

    Fail-soft: returns empty result if research_queue_path doesn't exist or has no papers.
    """
    cur_round = int(state.get("research_challenger_round", 0))
    result = {
        "reopened_ids": [],
        "paper_hints": [],
        "round": cur_round,
    }

    if not research_queue_path.is_file():
        return result

    # Load papers from research queue
    try:
        raw = json.loads(research_queue_path.read_text(encoding="utf-8"))
    except Exception:
        return result

    papers = []
    if isinstance(raw, dict):
        papers = raw.get("papers") or raw.get("items") or []
    elif isinstance(raw, list):
        papers = raw
    if not papers:
        return result

    # Pick up to 3 rotating paper titles
    n_papers = len(papers)
    start_idx = (cur_round * 3) % n_papers
    paper_hints = []
    for i in range(min(3, n_papers)):
        idx = (start_idx + i) % n_papers
        p = papers[idx]
        if isinstance(p, dict):
            title = str(p.get("title") or p.get("name") or f"paper-{idx}")
        else:
            title = str(p)
        paper_hints.append(title)

    if not paper_hints:
        return result

    # Build ticket lookup by id
    ticket_by_id: dict[str, dict[str, Any]] = {}
    for t in tickets:
        tid = str(t.get("ticket_id") or "")
        if tid:
            ticket_by_id[tid] = t

    processed_map: dict[str, Any] = state.setdefault("processed", {})
    cooldowns_map: dict[str, Any] = state.setdefault("error_cooldowns", {})
    reopened_by_round: dict[str, list[str]] = state.setdefault("research_reopened_by_round", {})
    already_reopened_this_round = set(reopened_by_round.get(str(cur_round), []))

    # Collect candidate ticket_ids to reopen:
    # Priority 1: counterexample tickets from counterexamples_path (skip already-promoted!)
    eligible_statuses = frozenset({"no_promotion", "error", "wrong_acc_quarantined"})
    cx_ticket_ids: list[str] = []
    if counterexamples_path.is_file():
        cx_rows = read_jsonl(counterexamples_path)
        seen_cx: set[str] = set()
        for cx in cx_rows:
            tid = str(cx.get("ticket_id") or "")
            if not tid or tid not in ticket_by_id or tid in seen_cx:
                continue
            prev_rec = processed_map.get(tid)
            if isinstance(prev_rec, dict) and str(prev_rec.get("status") or "") not in eligible_statuses:
                continue
            seen_cx.add(tid)
            cx_ticket_ids.append(tid)

    # Priority 2: non-promoted processed tickets with eligible statuses
    other_ticket_ids: list[str] = []
    for tid, rec in processed_map.items():
        if not isinstance(rec, dict):
            continue
        status = str(rec.get("status") or "")
        if status in eligible_statuses and tid in ticket_by_id and tid not in already_reopened_this_round:
            other_ticket_ids.append(tid)

    # Merge candidates: counterexamples first, then others, dedup, skip already-reopened
    candidate_ids: list[str] = []
    seen: set[str] = set()
    for tid in cx_ticket_ids + other_ticket_ids:
        if tid not in seen and tid not in already_reopened_this_round:
            seen.add(tid)
            candidate_ids.append(tid)

    selected_ids = candidate_ids[:max_reopen]
    if not selected_ids:
        result["paper_hints"] = paper_hints
        return result

    # Remove from processed and error_cooldowns, attach hints
    for tid in selected_ids:
        processed_map.pop(tid, None)
        cooldowns_map.pop(tid, None)
        if tid in ticket_by_id:
            ticket_by_id[tid]["_research_hints"] = paper_hints[:]

    # Track reopening for this round
    reopened_by_round.setdefault(str(cur_round), []).extend(selected_ids)
    result["reopened_ids"] = selected_ids
    result["paper_hints"] = paper_hints

    # Increment round if any tickets were reopened
    state["research_challenger_round"] = cur_round + 1
    result["round"] = state["research_challenger_round"]

    return result


# ---------------------------------------------------------------------------
# RSI Knowledge Ledger Integration (fail-soft)
# ---------------------------------------------------------------------------


def log_to_rsi_knowledge_ledger(
    summary: dict[str, Any],
    *,
    telemetry_dir: Path | None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if dry_run or telemetry_dir is None:
        return {"ok": False, "skipped": True}
    try:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import rsi_knowledge_ledger  # type: ignore

        wins = int(summary.get("verified_wins") or 0)
        cx_new = int(summary.get("counterexamples_new") or 0)
        errors = int(summary.get("errors") or 0)
        deferred = int(summary.get("deferred_non_c_abi") or 0)
        new_proc = int(summary.get("new_processed") or 0)
        dapo_new = int(summary.get("dapo_exported_new") or 0)
        dapo_total = int(summary.get("dapo_exported_total") or 0)
        max_sp = float(summary.get("max_speedup") or 0.0)

        if wins > 0:
            outcome = "WIN"
        elif errors > 0 and new_proc == 0:
            outcome = "FAIL"
        elif new_proc == 0:
            outcome = "DEFERRED"
        else:
            outcome = "NEUTRAL"

        what_changed = (
            f"Consumed {new_proc} Signal #6 superopt ticket(s) (mode={summary.get('mode', 'gear1')}): "
            f"{wins} verified win(s) (WrongAcc==0, max={max_sp:.2f}x), "
            f"{dapo_new} new DAPO pair(s) (total={dapo_total}), "
            f"{cx_new} quarantined counterexample(s), {deferred} non-C-ABI Rust ticket(s) triaged."
        )

        failure_why = None
        if errors > 0:
            failure_why = f"axon-superopt-worker hit {errors} execution error(s)"
        elif cx_new > 0 and wins == 0:
            failure_why = f"axon-superopt-worker quarantined {cx_new} WrongAcc>0 candidate(s) with 0 promoted wins"

        lesson_rule = ""
        if wins > 0:
            lesson_rule = (
                "Gear-1 deterministic superopt passes (BranchlessSelect/SimdRestrictHint/UnrollAndAccumulate) "
                "produce verified WrongAcc==0 >=1.5x DAPO wins for C ABI kernels with zero GPU usage."
            )
        elif deferred > 0:
            lesson_rule = (
                "Signal #6 Rust crate hot loops require either C ABI lowering or rustc --emit=llvm-ir "
                "before axon-superopt's clang/LLVM-IR verifier can ABBA-benchmark them."
            )

        opps: list[dict[str, Any]] = []
        if deferred > 0:
            opps.append(
                {
                    "title": "Add rustc --emit=llvm-ir lowering adapter for Signal #6 Rust hot loops (axon-audio-mel / axon-core)",
                    "priority": "P2",
                    "impact": "Unlocks direct ABBA + WrongAcc==0 superoptimization on all 80 Signal #6 Rust hot-loop tickets",
                    "component": "axon-superopt-worker",
                    "detail": f"{deferred} Rust hot-loop ticket(s) triaged this run had non-C-ABI signatures (e.g., &self, &[f32], &str).",
                    "status": "open",
                }
            )

        return rsi_knowledge_ledger.record_rsi_cycle_lesson(
            loop="axon-superopt-worker",
            cycle_id=str(summary.get("run_id") or utc_now_iso()),
            outcome=outcome,
            what_changed=what_changed,
            metrics={
                "new_processed": new_proc,
                "verified_wins": wins,
                "max_speedup": round(max_sp, 3),
                "dapo_exported_new": dapo_new,
                "dapo_exported_total": dapo_total,
                "counterexamples_new": cx_new,
                "deferred_non_c_abi": deferred,
                "remaining_pending": int(summary.get("remaining_pending") or 0),
            },
            failure_root_cause=failure_why,
            lesson_rule=lesson_rule,
            opportunities=opps,
            promoted=wins > 0,
            telemetry_dir=telemetry_dir,
            fail_soft=True,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Eastern Time Markdown Report Renderer
# ---------------------------------------------------------------------------


def _md_cell(val: Any, max_len: int = 80) -> str:
    s = re.sub(r"\s+", " ", str(val if val is not None else "—")).strip()
    if not s:
        return "—"
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s.replace("|", "\\|")


def render_worker_report_markdown(
    *,
    summary: dict[str, Any],
    run_outcomes: list[dict[str, Any]],
    dapo_rows: list[dict[str, Any]],
    counterexamples: list[dict[str, Any]],
    remaining_tickets: list[tuple[dict[str, Any], dict[str, Any]]],
    lockfile_entries_count: int,
) -> str:
    ts_et = str(summary.get("ts_et") or format_et_timestamp())
    ts_utc = str(summary.get("ts_utc") or utc_now_iso())

    lines: list[str] = [
        "# Axon Superopt Scheduled Worker Report",
        "",
        f"- **Last Run (ET):** `{ts_et}` (`{ts_utc}`)",
        f"- **Run ID:** `{summary.get('run_id', '—')}`",
        f"- **Mode:** `{summary.get('mode', 'gear1')}` (Pure CPU, `WrongAcc == 0` hard gate, `min_speedup >= {summary.get('min_speedup', 1.5):.2f}x`)",
        f"- **Dry Run:** `{bool(summary.get('dry_run', False))}`",
        "",
        "## Run Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Tickets in Queue | {summary.get('total_tickets_in_queue', 0)} |",
        f"| Newly Processed This Run | {summary.get('new_processed', 0)} |",
        f"| Skipped (Already Processed Dedup) | {summary.get('skipped_already_processed', 0)} |",
        f"| Remaining Unprocessed | {summary.get('remaining_pending', 0)} |",
        f"| Verified Wins (`WrongAcc == 0`) This Run | {summary.get('verified_wins', 0)} |",
        f"| Max Verified ABBA Speedup This Run | {float(summary.get('max_speedup') or 0.0):.2f}x |",
        f"| Deferred Non-C-ABI (Triaged) | {summary.get('deferred_non_c_abi', 0)} |",
        f"| Quarantined Counterexamples (`WrongAcc > 0`) New / Total | {summary.get('counterexamples_new', 0)} / {summary.get('counterexamples_total', 0)} |",
        f"| DAPO Wins Exported New / Total | {summary.get('dapo_exported_new', 0)} / {summary.get('dapo_exported_total', 0)} |",
        f"| Lockfile Verified Entries (`superopt.lock.json`) | {lockfile_entries_count} |",
        "",
        "## This Run Ticket Outcomes",
        "",
    ]

    if run_outcomes:
        lines.extend(
            [
                "| Ticket ID | Function | Lang | Tier | Status | Strategy | ABBA Speedup | WrongAcc | Notes |",
                "| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- |",
            ]
        )
        for o in run_outcomes:
            sp = f"{float(o['speedup_ratio']):.2f}x" if o.get("speedup_ratio") else "—"
            lines.append(
                f"| `{_md_cell(o.get('ticket_id'), 48)}` "
                f"| `{_md_cell(o.get('fn_name'), 32)}` "
                f"| {_md_cell(o.get('source_lang'), 10)} "
                f"| {o.get('tier', 2)} "
                f"| `{_md_cell(o.get('status'), 24)}` "
                f"| {_md_cell(o.get('strategy') or '—', 34)} "
                f"| {sp} "
                f"| {int(o.get('wrong_acc') or 0)} "
                f"| {_md_cell(o.get('reason') or '—', 64)} |"
            )
    else:
        lines.append("_No new tickets processed in this run (cursor up to date or empty queue)._")

    lines.extend(["", "## Verified Wins Exported to DAPO (`WrongAcc == 0`)", ""])
    if dapo_rows:
        lines.extend(
            [
                "| Ticket ID | Function | Strategy | ABBA Speedup | Baseline ns | Candidate ns | Fuzz Passed | WrongAcc | Candidate SHA |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in dapo_rows[:25]:
            lines.append(
                f"| `{_md_cell(r.get('ticket_id'), 44)}` "
                f"| `{_md_cell(r.get('fn_name'), 28)}` "
                f"| {_md_cell(r.get('strategy'), 34)} "
                f"| **{float(r.get('speedup_ratio') or 0.0):.2f}x** "
                f"| {float(r.get('baseline_median_ns') or 0.0):.1f} "
                f"| {float(r.get('candidate_median_ns') or 0.0):.1f} "
                f"| {int(r.get('fuzz_cases_passed') or 0)} "
                f"| {int(r.get('wrong_acc') or 0)} "
                f"| `{str(r.get('candidate_sha256') or '')[:12]}` |"
            )
    else:
        lines.append("_No verified `>= min_speedup` DAPO wins exported yet._")

    lines.extend(["", "## Quarantined Counterexamples (`WrongAcc > 0` — Never Exported)", ""])
    if counterexamples:
        lines.extend(
            [
                "| Time (ET) | Ticket ID | Function | Strategy | WrongAcc | Rejection / Counterexample |",
                "| --- | --- | --- | --- | ---: | --- |",
            ]
        )
        for cx in counterexamples[-20:][::-1]:
            lines.append(
                f"| `{_md_cell(cx.get('ts_et') or format_et_timestamp(cx.get('ts_utc')), 26)}` "
                f"| `{_md_cell(cx.get('ticket_id'), 40)}` "
                f"| `{_md_cell(cx.get('fn_name'), 28)}` "
                f"| {_md_cell(cx.get('strategy'), 30)} "
                f"| {int(cx.get('wrong_acc') or 1)} "
                f"| {_md_cell(cx.get('rejection_reason'), 80)} |"
            )
    else:
        lines.append("_Zero `WrongAcc > 0` counterexamples quarantined._")

    lines.extend(["", "## Top Remaining Unprocessed Tickets", ""])
    if remaining_tickets:
        lines.extend(
            [
                "| Priority | Tier | Ticket ID | Crate/Suite | Function | Lang | Goal | Classification |",
                "| ---: | ---: | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for t, cls in remaining_tickets[:10]:
            lines.append(
                f"| {float(t.get('priority_score') or 0.0):.2f} "
                f"| {cls.get('tier', 2)} "
                f"| `{_md_cell(t.get('ticket_id'), 44)}` "
                f"| {_md_cell(t.get('crate_or_suite') or '—', 20)} "
                f"| `{_md_cell(t.get('fn_name'), 28)}` "
                f"| {_md_cell(t.get('source_lang'), 10)} "
                f"| {_md_cell(t.get('goal'), 18)} "
                f"| {_md_cell(cls.get('reason'), 48)} |"
            )
    else:
        lines.append("_All tickets in queue have been processed._")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Worker Cycle
# ---------------------------------------------------------------------------


def run_worker_cycle(
    *,
    tickets_path: Path = DEFAULT_TICKETS_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    lockfile_path: Path = DEFAULT_LOCKFILE_PATH,
    dapo_out: Path = DEFAULT_DAPO_OUT,
    counterexamples_out: Path | None = None,
    counterexample_rlvr_out: Path | None = None,
    ledger_out: Path = DEFAULT_LEDGER_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    axon_superopt_bin: Path = DEFAULT_AXON_SUPEROPT_BIN,
    axon_polyglot_bin: Path = DEFAULT_AXON_POLYGLOT_BIN,
    max_tickets: int = 5,
    min_speedup: float = 1.5,
    mode: str = "gear1",
    llm_endpoint: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    ticket_ids: list[str] | None = None,
    knowledge_ledger_dir: Path | None = None,
    looped_mirror_path: Path | None = None,
    runner_fn: Any = None,
    research_queue_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one bounded, idempotent, pure-CPU `axon-superopt` worker cycle."""
    t0 = time.monotonic()
    validated_endpoint = validate_llm_endpoint(llm_endpoint)
    if mode not in ("gear1", "auto"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'gear1' or 'auto')")

    cx_path = counterexamples_out if counterexamples_out is not None else (dapo_out.parent / "superopt_counterexamples.jsonl")
    ts_utc = utc_now_iso()
    ts_et = format_et_timestamp(ts_utc)
    run_id = f"superopt-worker-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    # Auto-configure looped_coder mirror ONLY when targeting production default dapo_out
    if looped_mirror_path is None and dapo_out.resolve() == DEFAULT_DAPO_OUT.resolve():
        looped_mirror_path = DEFAULT_LOOPED_DAPO_MIRROR

    # Auto-configure RSI Knowledge Ledger ONLY for production default telemetry dir unless explicitly provided
    if knowledge_ledger_dir is None and state_path.resolve().parent == DEFAULT_TELEMETRY_DIR.resolve():
        knowledge_ledger_dir = DEFAULT_TELEMETRY_DIR

    if research_queue_path is None and state_path.resolve().parent == DEFAULT_TELEMETRY_DIR.resolve():
        research_queue_path = DEFAULT_RESEARCH_QUEUE_PATH

    state = load_worker_state(state_path)
    # Auto-clear stale error cooldowns whenever the installed axon-polyglot binary changes
    try:
        bin_p = Path(axon_polyglot_bin)
        if bin_p.is_file():
            cur_bin_sha = hashlib.sha256(bin_p.read_bytes()).hexdigest()[:16]
            prev_bin_sha = str(state.get("last_polyglot_sha256") or "")
            if prev_bin_sha and prev_bin_sha != cur_bin_sha and state.get("error_cooldowns"):
                state["error_cooldowns"] = {k: v for k, v in state["error_cooldowns"].items() if isinstance(v, dict) and int(v.get("attempts") or 0) >= 3}
                state["last_cooldown_auto_reset_ts"] = ts_utc
            state["last_polyglot_sha256"] = cur_bin_sha
    except OSError:
        pass
    tickets = load_unique_tickets(tickets_path)
    sel_info = select_pending_tickets(
        tickets,
        state,
        max_tickets=max_tickets,
        min_speedup=min_speedup,
        force=force,
        ticket_ids=ticket_ids,
    )
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = sel_info["selected"]
    remaining: list[tuple[dict[str, Any], dict[str, Any]]] = sel_info["remaining"]

    # Research challenger: reopen counterexample/non-promoted tickets when queue is idle
    research_challenger_reopened = 0
    research_challenger_round = int(state.get("research_challenger_round", 0))
    if (
        not sel_info["selected"]
        and not force
        and ticket_ids is None
        and research_queue_path is not None
        and research_queue_path.is_file()
    ):
        cx_path_for_reopen = counterexamples_out if counterexamples_out is not None else (dapo_out.parent / "superopt_counterexamples.jsonl")
        reopen_info = reopen_research_challenger_tickets(
            tickets,
            state,
            research_queue_path=research_queue_path,
            counterexamples_path=cx_path_for_reopen,
        )
        research_challenger_reopened = len(reopen_info["reopened_ids"])
        research_challenger_round = int(reopen_info["round"])
        if research_challenger_reopened > 0:
            sel_info = select_pending_tickets(
                tickets,
                state,
                max_tickets=max_tickets,
                min_speedup=min_speedup,
                force=force,
                ticket_ids=ticket_ids,
            )
            selected = sel_info["selected"]
            remaining = sel_info["remaining"]

    execute_fn = runner_fn or invoke_axon_superopt_run

    run_outcomes: list[dict[str, Any]] = []
    quarantined_batch: list[dict[str, Any]] = []
    verified_wins = 0
    no_promotions = 0
    deferred_non_c_abi = 0
    errors = 0
    max_speedup = 0.0

    input_sha_map: dict[str, str] = dict(state.get("input_sha_to_ticket_id") or {})

    for ticket, cls in selected:
        tid = str(ticket["ticket_id"])
        src_sha = str(ticket.get("_source_sha256") or compute_source_sha256(ticket))
        fn_name = str(ticket.get("fn_name") or "")
        crate = str(ticket.get("crate_or_suite") or "")
        src_lang = str(ticket.get("source_lang") or "")
        tier = int(cls["tier"])

        if not cls["executable"]:
            deferred_non_c_abi += 1
            rec = {
                "ticket_id": tid,
                "crate_or_suite": crate,
                "fn_name": fn_name,
                "source_lang": src_lang,
                "source_sha256": src_sha,
                "tier": tier,
                "status": "deferred_non_c_abi",
                "promoted": False,
                "wrong_acc": 0,
                "speedup_ratio": 0.0,
                "strategy": "",
                "candidate_sha256": "",
                "recommended_strategies": cls.get("recommended_strategies") or [],
                "reason": str(cls["reason"]),
                "processed_utc": ts_utc,
                "processed_et": ts_et,
            }
            run_outcomes.append(rec)
            if not dry_run:
                state["processed"][tid] = rec
            continue

        superopt_ticket = dict(cls["superopt_ticket"])
        input_sha_map[str(superopt_ticket.get("ir_sha256") or "").lower()] = tid

        if dry_run:
            rec = {
                "ticket_id": tid,
                "crate_or_suite": crate,
                "fn_name": fn_name,
                "source_lang": superopt_ticket.get("source_lang", src_lang),
                "source_sha256": src_sha,
                "tier": tier,
                "status": "dry_run_ready",
                "promoted": False,
                "wrong_acc": 0,
                "speedup_ratio": 0.0,
                "strategy": ",".join(cls.get("recommended_strategies") or []),
                "candidate_sha256": "",
                "reason": f"would execute axon-superopt ({cls['reason']})",
                "processed_utc": ts_utc,
                "processed_et": ts_et,
            }
            run_outcomes.append(rec)
            continue

        try:
            if superopt_ticket.get("executor") == "tier3c1_raii" and runner_fn is None:
                outcome = invoke_tier3c1_superopt_run(
                    superopt_ticket,
                    axon_polyglot_bin=axon_polyglot_bin,
                    lockfile_path=lockfile_path,
                )
            elif superopt_ticket.get("executor") == "crate_superopt" and runner_fn is None:
                outcome = invoke_crate_superopt_run(
                    superopt_ticket,
                    axon_polyglot_bin=axon_polyglot_bin,
                    lockfile_path=lockfile_path,
                    mode=mode,
                    llm_endpoint=validated_endpoint,
                )
            else:
                outcome = execute_fn(
                    superopt_ticket,
                    axon_superopt_bin=axon_superopt_bin,
                    lockfile_path=lockfile_path,
                    mode=mode,
                    llm_endpoint=validated_endpoint,
                    force=force,
                )
            in_sha = str(outcome.get("input_sha256") or superopt_ticket.get("ir_sha256") or "").lower()
            if in_sha:
                input_sha_map[in_sha] = tid

            cx_list = _extract_counterexamples_from_outcome(
                ticket,
                superopt_ticket,
                outcome,
                ts_utc=ts_utc,
                ts_et=ts_et,
            )
            quarantined_batch.extend(cx_list)

            winner = outcome.get("winner") if isinstance(outcome.get("winner"), dict) else None
            outcome_wa = int(outcome.get("wrong_acc") or 0)
            winner_wa = int(winner.get("wrong_acc") or 0) if winner else 0
            winner_speedup = float(winner.get("speedup_ratio") or 0.0) if winner else 0.0

            # HARD EQUIVALENCE GATE: NEVER promote or count any WrongAcc > 0 winner!
            if (
                bool(outcome.get("promoted"))
                and winner is not None
                and outcome_wa == 0
                and winner_wa == 0
                and winner_speedup >= float(min_speedup)
            ):
                verified_wins += 1
                max_speedup = max(max_speedup, winner_speedup)
                rec = {
                    "ticket_id": tid,
                    "crate_or_suite": crate,
                    "fn_name": fn_name,
                    "source_lang": superopt_ticket.get("source_lang", src_lang),
                    "source_sha256": src_sha,
                    "input_sha256": in_sha,
                    "tier": tier,
                    "status": "promoted",
                    "promoted": True,
                    "from_lockfile": bool(outcome.get("from_lockfile", False)),
                    "wrong_acc": 0,
                    "speedup_ratio": round(winner_speedup, 4),
                    "baseline_median_ns": float(winner.get("baseline_median_ns") or 0.0),
                    "candidate_median_ns": float(winner.get("candidate_median_ns") or 0.0),
                    "fuzz_cases_passed": int(winner.get("fuzz_cases_passed") or 0),
                    "strategy": str(winner.get("strategy") or ""),
                    "candidate_sha256": str(winner.get("candidate_sha256") or ""),
                    "counterexamples_found": len(cx_list),
                    "reason": f"verified WrongAcc==0 ABBA {winner_speedup:.2f}x",
                    "processed_utc": ts_utc,
                    "processed_et": ts_et,
                }
            elif winner_wa > 0 or (cx_list and not bool(outcome.get("promoted"))):
                no_promotions += 1
                rec = {
                    "ticket_id": tid,
                    "crate_or_suite": crate,
                    "fn_name": fn_name,
                    "source_lang": superopt_ticket.get("source_lang", src_lang),
                    "source_sha256": src_sha,
                    "input_sha256": in_sha,
                    "tier": tier,
                    "status": "quarantined_wrong_acc",
                    "promoted": False,
                    "wrong_acc": max(1, outcome_wa, winner_wa),
                    "speedup_ratio": 0.0,
                    "strategy": str((winner or {}).get("strategy") or ""),
                    "candidate_sha256": str((winner or {}).get("candidate_sha256") or ""),
                    "counterexamples_found": len(cx_list),
                    "reason": f"quarantined {len(cx_list)} WrongAcc>0 counterexample(s); zero wins exported",
                    "processed_utc": ts_utc,
                    "processed_et": ts_et,
                }
            else:
                no_promotions += 1
                rec = {
                    "ticket_id": tid,
                    "crate_or_suite": crate,
                    "fn_name": fn_name,
                    "source_lang": superopt_ticket.get("source_lang", src_lang),
                    "source_sha256": src_sha,
                    "input_sha256": in_sha,
                    "tier": tier,
                    "status": "no_promotion",
                    "promoted": False,
                    "wrong_acc": 0,
                    "speedup_ratio": round(winner_speedup, 4),
                    "strategy": str((winner or {}).get("strategy") or ""),
                    "candidate_sha256": str((winner or {}).get("candidate_sha256") or ""),
                    "counterexamples_found": len(cx_list),
                    "reason": (
                        f"below min_speedup {min_speedup:.2f}x (best={winner_speedup:.2f}x)"
                        if winner_speedup > 0
                        else f"no candidate beat min_speedup {min_speedup:.2f}x ({len(outcome.get('candidates_evaluated') or [])} evaluated)"
                    ),
                    "processed_utc": ts_utc,
                    "processed_et": ts_et,
                }
            run_outcomes.append(rec)
            state["processed"][tid] = rec
            if isinstance(state.get("error_cooldowns"), dict):
                state["error_cooldowns"].pop(tid, None)
        except Exception as exc:
            errors += 1
            rec = {
                "ticket_id": tid,
                "crate_or_suite": crate,
                "fn_name": fn_name,
                "source_lang": src_lang,
                "source_sha256": src_sha,
                "tier": tier,
                "status": "error",
                "promoted": False,
                "wrong_acc": 0,
                "speedup_ratio": 0.0,
                "strategy": "",
                "candidate_sha256": "",
                "reason": f"{type(exc).__name__}: {exc}",
                "processed_utc": ts_utc,
                "processed_et": ts_et,
            }
            run_outcomes.append(rec)
            # Track consecutive errors with a 12h cooldown after 2 failures/timeouts so
            # a stuck/unbuildable ticket cannot head-of-line block the remaining backlog.
            cd_map = state.setdefault("error_cooldowns", {})
            prev_cd = cd_map.get(tid) if isinstance(cd_map.get(tid), dict) else {}
            prev_att = int(prev_cd.get("attempts") or 0) if prev_cd.get("source_sha256") == src_sha else 0
            attempts = prev_att + 1
            cooldown_h = 24 if attempts >= 2 else 12
            until = (
                dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=cooldown_h)
            ).strftime("%Y-%m-%dT%H:%M:%SZ") if cooldown_h > 0 else ""
            cd_map[tid] = {
                "attempts": attempts,
                "source_sha256": src_sha,
                "last_error": str(exc)[:240],
                "cooldown_until_utc": until,
                "updated_utc": ts_utc,
            }
            if attempts >= 3:
                state.setdefault("processed", {})[tid] = {
                    "ticket_id": tid,
                    "status": "poison_pill_quarantined",
                    "source_sha256": src_sha,
                    "attempts": attempts,
                    "last_error": str(exc)[:240],
                    "processed_utc": ts_utc,
                }

    # Quarantine any WrongAcc > 0 counterexamples (deduplicated)
    cx_new, cx_total, cx_keys = quarantine_counterexamples(cx_path, quarantined_batch, dry_run=dry_run)

    # Format and export RLVR pairs for counterexamples when requested (honors dry_run + SHA-256 dedup).
    # Strictly use cx["baseline_source"] (the exact C/IR source passed to axon-superopt, never raw Rust).
    counterexample_rlvr_new = 0
    if counterexample_rlvr_out is not None and quarantined_batch:
        tickets_by_id = {str(t.get("ticket_id") or ""): t for t in tickets if isinstance(t, dict)}
        rlvr_rows: list[tuple[str, dict[str, Any]]] = []
        seen_batch: set[str] = set()
        for cx in quarantined_batch:
            wrong_acc = int(cx.get("wrong_acc") or 0)
            if wrong_acc <= 0:
                continue
            cx_tid = str(cx.get("ticket_id") or "")
            cx_ticket = tickets_by_id.get(cx_tid, {"ticket_id": cx_tid})
            base_src = str(cx.get("baseline_source") or "").strip()
            cand_src = str(cx.get("candidate_source") or cx.get("rejected_source") or "").strip()
            if not base_src or not cand_src:
                continue
            try:
                rlvr_pair = format_counterexample_rlvr_pair(
                    {**cx_ticket, "baseline_source": base_src},
                    cx,
                )
                sha_key = hashlib.sha256(
                    json.dumps(rlvr_pair, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                if sha_key not in seen_batch:
                    seen_batch.add(sha_key)
                    rlvr_rows.append((sha_key, rlvr_pair))
            except ValueError:
                continue
        if rlvr_rows and not dry_run:
            existing_keys: set[str] = set()
            if counterexample_rlvr_out.is_file():
                for ln in counterexample_rlvr_out.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                        existing_keys.add(
                            hashlib.sha256(
                                json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
                            ).hexdigest()
                        )
                    except Exception:
                        continue
            to_add = [pair for sha_key, pair in rlvr_rows if sha_key not in existing_keys]
            if to_add:
                counterexample_rlvr_out.parent.mkdir(parents=True, exist_ok=True)
                with counterexample_rlvr_out.open("a", encoding="utf-8") as fh:
                    for pair in to_add:
                        fh.write(json.dumps(pair, sort_keys=True, ensure_ascii=False) + "\n")
                counterexample_rlvr_new = len(to_add)

    # Export verified WrongAcc == 0 >= min_speedup wins to DAPO JSONL (deduplicated)
    dapo_res = export_verified_dapo_wins(
        lockfile_path=lockfile_path,
        dapo_out=dapo_out,
        min_speedup=min_speedup,
        axon_superopt_bin=axon_superopt_bin,
        input_sha_to_ticket_id=input_sha_map,
        looped_mirror_path=looped_mirror_path,
        dry_run=dry_run,
    )

    # Count lockfile entries
    lockfile_entries_count = 0
    if lockfile_path.is_file():
        try:
            lf_obj = json.loads(lockfile_path.read_text(encoding="utf-8"))
            if isinstance(lf_obj, dict) and isinstance(lf_obj.get("entries"), dict):
                lockfile_entries_count = len(lf_obj["entries"])
        except Exception:
            pass

    new_processed = len([o for o in run_outcomes if o.get("status") not in ("error", "dry_run_ready")])
    duration_sec = round(time.monotonic() - t0, 3)

    summary: dict[str, Any] = {
        "schema": SCHEMA_WORKER_LEDGER,
        "run_id": run_id,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "mode": mode,
        "dry_run": bool(dry_run),
        "force": bool(force),
        "max_tickets": int(max_tickets),
        "min_speedup": float(min_speedup),
        "total_tickets_in_queue": len(tickets),
        "selected_count": len(selected),
        "new_processed": new_processed,
        "skipped_already_processed": int(sel_info["skipped_already_processed"]),
        "skipped_inactive_status": int(sel_info["skipped_inactive_status"]),
        "remaining_pending": len(remaining) + (len(selected) if dry_run else 0),
        "verified_wins": verified_wins,
        "no_promotions": no_promotions,
        "deferred_non_c_abi": deferred_non_c_abi,
        "errors": errors,
        "max_speedup": round(max_speedup, 4),
        "wrong_acc_violations_exported": 0,
        "counterexamples_new": cx_new,
        "counterexamples_total": cx_total,
        "counterexample_rlvr_new": counterexample_rlvr_new,
        "dapo_exported_new": int(dapo_res["new_exported"]),
        "dapo_exported_total": int(dapo_res["total_dapo_rows"]),
        "used_cli_export": bool(dapo_res["used_cli_export"]),
        "lockfile_entries": lockfile_entries_count,
        "research_challenger_reopened": research_challenger_reopened,
        "research_challenger_round": research_challenger_round,
        "processed_ticket_ids": [o["ticket_id"] for o in run_outcomes],
        "outcomes": run_outcomes,
        "duration_sec": duration_sec,
        "paths": {
            "tickets": str(tickets_path),
            "state": str(state_path),
            "lockfile": str(lockfile_path),
            "dapo_out": str(dapo_out),
            "counterexamples_out": str(cx_path),
            "counterexample_rlvr_out": str(counterexample_rlvr_out) if counterexample_rlvr_out is not None else None,
            "ledger_out": str(ledger_out),
            "report_out": str(report_out),
        },
    }

    if not dry_run:
        state["schema"] = SCHEMA_WORKER_STATE
        state["updated_utc"] = ts_utc
        state["updated_et"] = ts_et
        state["total_runs"] = int(state.get("total_runs") or 0) + 1
        state["total_tickets_processed"] = len(state["processed"])
        state["total_verified_wins"] = sum(
            1 for v in state["processed"].values() if isinstance(v, dict) and v.get("status") == "promoted"
        )
        state["total_deferred_non_c_abi"] = sum(
            1 for v in state["processed"].values() if isinstance(v, dict) and v.get("status") == "deferred_non_c_abi"
        )
        state["total_dapo_exported"] = int(dapo_res["total_dapo_rows"])
        state["total_counterexamples_quarantined"] = cx_total
        state["input_sha_to_ticket_id"] = input_sha_map
        state["dapo_exported_keys"] = dapo_res["dapo_keys"]
        state["counterexample_keys"] = cx_keys
        atomic_write_json(state_path, state)

        ledger_entry = {k: v for k, v in summary.items() if k != "outcomes"}
        append_jsonl(ledger_out, [ledger_entry])

        # Log into unified RSI Knowledge Ledger (fail-soft)
        if new_processed > 0 or dapo_res["new_exported"] > 0 or cx_new > 0:
            kl_res = log_to_rsi_knowledge_ledger(summary, telemetry_dir=knowledge_ledger_dir, dry_run=False)
            summary["knowledge_ledger"] = {"ok": bool(kl_res.get("ok", False))}
        else:
            summary["knowledge_ledger"] = {"ok": True, "skipped": "no_new_activity"}

        # Render ET Markdown Report atomically
        all_cx = read_jsonl(cx_path)
        md_text = render_worker_report_markdown(
            summary=summary,
            run_outcomes=run_outcomes,
            dapo_rows=dapo_res["rows"],
            counterexamples=all_cx,
            remaining_tickets=remaining,
            lockfile_entries_count=lockfile_entries_count,
        )
        atomic_write_text(report_out, md_text)
    else:
        summary["knowledge_ledger"] = {"ok": True, "skipped": "dry_run"}

    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def format_counterexample_rlvr_pair(ticket: dict, counterexample: dict) -> dict:
    """Format a verified wrong_acc > 0 counterexample into a negative-contrast RLVR dict."""
    wrong_acc = int(counterexample.get("wrong_acc") or 0)
    if wrong_acc <= 0:
        raise ValueError(f"format_counterexample_rlvr_pair requires wrong_acc > 0, got {wrong_acc}")
    tid = str(ticket.get("ticket_id") or counterexample.get("ticket_id") or "")
    fn_name = str(counterexample.get("fn_name") or counterexample.get("fn") or ticket.get("fn_name") or "")
    c_sig = str(counterexample.get("c_signature") or ticket.get("c_signature") or "")
    base_src = str(
        counterexample.get("baseline_source")
        or ticket.get("baseline_source")
        or ticket.get("source")
        or ""
    ).strip()
    cand_src = str(counterexample.get("candidate_source") or counterexample.get("rejected_source") or "").strip()
    if not base_src:
        raise ValueError("format_counterexample_rlvr_pair requires non-empty baseline_source")
    if not cand_src:
        raise ValueError("format_counterexample_rlvr_pair requires non-empty candidate_source")
    prompt = (
        f"Superoptimize the following C function `{fn_name}` (`{c_sig}`) "
        "for maximum speed over clang -O3 with zero-tolerance equivalence (WrongAcc == 0):\n\n"
        f"```c\n{base_src}\n```"
    )
    error_summary = str(
        counterexample.get("error_summary")
        or counterexample.get("rejection_reason")
        or f"WrongAcc={wrong_acc}"
    )
    return {
        "schema": "axon.superopt.counterexample_rlvr/1",
        "ticket_id": tid,
        "prompt": prompt,
        "chosen": base_src,
        "rejected": cand_src,
        "wrong_acc": wrong_acc,
        "error_summary": error_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Scheduled pure-CPU axon-superopt Ticket Consumer Worker: "
            "consumes Signal #6 tickets -> WrongAcc==0 + ABBA -> superopt.lock.json -> superopt_wins_dapo.jsonl"
        )
    )
    ap.add_argument("--tickets-path", type=Path, default=DEFAULT_TICKETS_PATH)
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--lockfile", type=Path, default=DEFAULT_LOCKFILE_PATH)
    ap.add_argument("--dapo-out", type=Path, default=DEFAULT_DAPO_OUT)
    ap.add_argument("--counterexamples-out", type=Path, default=None)
    ap.add_argument("--counterexample-rlvr-out", type=Path, default=None)
    ap.add_argument("--ledger-out", type=Path, default=DEFAULT_LEDGER_OUT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    ap.add_argument("--axon-superopt-bin", type=Path, default=DEFAULT_AXON_SUPEROPT_BIN)
    ap.add_argument("--axon-polyglot-bin", type=Path, default=DEFAULT_AXON_POLYGLOT_BIN)
    ap.add_argument("--max-tickets", type=int, default=5, help="Max new tickets to process per run (default: 5)")
    ap.add_argument("--min-speedup", type=float, default=1.5, help="Minimum verified ABBA speedup (default: 1.5)")
    ap.add_argument(
        "--mode",
        choices=("gear1", "auto"),
        default="gear1",
        help="gear1=offline deterministic CPU passes only; auto=escalate to --llm-endpoint if explicitly set",
    )
    ap.add_argument(
        "--llm-endpoint",
        type=str,
        default=None,
        help="Optional explicit OpenAI-compatible URL for --mode auto (e.g. http://127.0.0.1:18308/v1; :18307 forbidden)",
    )
    ap.add_argument(
        "--ticket-id",
        action="append",
        dest="ticket_ids",
        default=None,
        help="Optional filter to process only specific ticket_id(s) (repeatable)",
    )
    ap.add_argument("--force", action="store_true", help="Re-process tickets even if already in state cursor")
    ap.add_argument("--dry-run", action="store_true", help="Plan and inspect without mutating disk or running clang")
    ap.add_argument("--json", action="store_true", help="Emit full JSON summary to stdout")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    summary = run_worker_cycle(
        tickets_path=args.tickets_path,
        state_path=args.state_path,
        lockfile_path=args.lockfile,
        dapo_out=args.dapo_out,
        counterexamples_out=args.counterexamples_out,
        counterexample_rlvr_out=args.counterexample_rlvr_out,
        ledger_out=args.ledger_out,
        report_out=args.report_out,
        axon_superopt_bin=args.axon_superopt_bin,
        axon_polyglot_bin=args.axon_polyglot_bin,
        max_tickets=args.max_tickets,
        min_speedup=args.min_speedup,
        mode=args.mode,
        llm_endpoint=args.llm_endpoint,
        force=args.force,
        dry_run=args.dry_run,
        ticket_ids=args.ticket_ids,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(
            f"[axon-superopt-worker] {summary['ts_et']} | mode={summary['mode']} | "
            f"processed={summary['new_processed']} skipped={summary['skipped_already_processed']} "
            f"remaining={summary['remaining_pending']} | wins={summary['verified_wins']} "
            f"(max={summary['max_speedup']:.2f}x) | dapo={summary['dapo_exported_new']}/{summary['dapo_exported_total']} | "
            f"quarantined_cx={summary['counterexamples_new']}/{summary['counterexamples_total']} | "
            f"deferred_non_c={summary['deferred_non_c_abi']}"
        )
    return 0


def self_test() -> dict[str, Any]:
    """Verify research challenger ticket reopening logic."""
    with tempfile.TemporaryDirectory(prefix="axon_superopt_selftest_") as td:
        tmp = Path(td)

        # Create a minimal tickets list
        tickets = [
            {"ticket_id": "cx-ticket-1", "fn_name": "f1", "source_lang": "c", "status": "ready"},
            {"ticket_id": "np-ticket-2", "fn_name": "f2", "source_lang": "c", "status": "ready"},
            {"ticket_id": "fresh-ticket-3", "fn_name": "f3", "source_lang": "c", "status": "ready"},
        ]

        # Create research queue with papers
        rq_path = tmp / "superopt_research_challenger_queue.json"
        rq_path.write_text(json.dumps({
            "papers": [
                {"title": "Vectorization Strategies for SIMD Kernels"},
                {"title": "Loop Unrolling and Register Allocation"},
                {"title": "Branchless Code Generation Techniques"},
                {"title": "Cache-Oblivious Algorithm Design"},
            ]
        }), encoding="utf-8")

        # Create counterexamples file (including a previously-failed but now promoted ticket!)
        cx_path = tmp / "superopt_counterexamples.jsonl"
        cx_path.write_text(
            json.dumps({"ticket_id": "cx-ticket-1", "wrong_acc": 3}) + "\n"
            + json.dumps({"ticket_id": "fresh-ticket-3", "wrong_acc": 1}) + "\n",
            encoding="utf-8",
        )

        # Build state with all tickets processed
        state: dict[str, Any] = {
            "processed": {
                "cx-ticket-1": {"status": "wrong_acc_quarantined", "source_sha256": "abc123"},
                "np-ticket-2": {"status": "no_promotion", "source_sha256": "def456"},
                "fresh-ticket-3": {"status": "promoted", "source_sha256": "ghi789"},
            },
            "error_cooldowns": {},
            "research_challenger_round": 0,
        }

        # Call reopen
        result = reopen_research_challenger_tickets(
            tickets,
            state,
            research_queue_path=rq_path,
            counterexamples_path=cx_path,
            max_reopen=5,
        )

        # Verify counterexample ticket was reopened
        assert "cx-ticket-1" in result["reopened_ids"], f"Expected cx-ticket-1 in reopened_ids, got {result['reopened_ids']}"
        assert result["round"] == 1, f"Expected round=1, got {result['round']}"
        assert len(result["paper_hints"]) == 3, f"Expected 3 paper hints, got {len(result['paper_hints'])}"

        # Verify ticket was removed from processed
        assert "cx-ticket-1" not in state["processed"], "cx-ticket-1 should be removed from processed"
        # Verify np-ticket-2 was also reopened (it had eligible status)
        assert "np-ticket-2" in result["reopened_ids"], f"Expected np-ticket-2 in reopened_ids"
        assert "fresh-ticket-3" not in result["reopened_ids"], "fresh-ticket-3 (promoted) should NOT be reopened"

        # Verify research hints were attached
        t1 = next(t for t in tickets if t["ticket_id"] == "cx-ticket-1")
        assert "_research_hints" in t1, "Expected _research_hints on reopened ticket"
        assert len(t1["_research_hints"]) == 3

        # Test fail-soft: missing research queue
        state2: dict[str, Any] = {"processed": {}, "error_cooldowns": {}, "research_challenger_round": 0}
        result2 = reopen_research_challenger_tickets(
            tickets,
            state2,
            research_queue_path=tmp / "nonexistent.json",
            counterexamples_path=cx_path,
        )
        assert result2["reopened_ids"] == [], "Should return empty when queue missing"
        assert result2["round"] == 0

    return {"ok": True, "message": "self_test passed"}


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        result = self_test()
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result.get("ok") else 1)
    raise SystemExit(main())
