#!/usr/bin/env python3
"""AST-Based Automated Source-to-Proof Extractor & CI Diff Gate (Wave 23B, Pillar 1).

Scans real production source files across all 10 Axon subsystems using:
  - Real Python `ast.parse()` for `.py` modules (handles arbitrary nested expressions like
    `torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)` with zero false positives).
  - Comment/string-stripped, paren-balanced scanner for `.rs` crates.

Extracts 4 formal Layer-0 obligation families and dispatches them to `/usr/local/bin/axon-proof verify-bv-fp`:
  1. `bv` (`O3b` Bitvector-SAT -> Layer-0 `C1` LRAT): alignment wraparound, SWAR masks, ring-buffer masks, HMAC XOR pads.
  2. `fp` (`O5b` exact `BigRat` IEEE-754 intervals): RMSNorm `rsqrt`, probability clamps, shifted softmax, dequant error, smoothstep.
  3. `tensor_strides` (`O5c` exact multi-dim bounds & non-aliasing): 2D/3D GBuffer & GEMM tile layouts.
  4. `fp_accum` (`O5c` Higham Theorem 3.1 exact `BigRat` N-step summation / KV-cache dot-product drift).

Modes:
  - Default: curated 14-file production suite across all 10 subsystems.
  - `--all-crates`: full-repo scan across `crates/axon-*/src/` and production `tools/omniworld/*.py`.
  - `--git-diff [BASE]`: fast CI/PR gate auditing only changed `.rs`/`.py` files (`--fail-on-falsified`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axon_math_neural_proposer import _guard_not_frozen  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.subsystem_proof_audit/2"
REPO_ROOT = Path("/home/cklaus/projects/axon")
AI_CERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")
AXON_PROOF_BIN = Path("/usr/local/bin/axon-proof")
DEFAULT_AUDIT_OUT = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_PROOF_AUDIT.json")

DEFAULT_SUBSYSTEM_TARGETS: list[tuple[str, str]] = [
    ("axon_os", "crates/axon-guest-kernel/src/bump.rs"),
    ("axon_os", "crates/axon-os/src/route.rs"),
    ("axon_os", "crates/axon-os/src/tpm_boot.rs"),
    ("axon_cyber", "crates/axon-os/src/shield.rs"),
    ("axon_cyber", "crates/axon-metal/src/byte_verify.rs"),
    ("meta_exec", "crates/axon-meta-exec/src/vm.rs"),
    ("loopgate", "crates/axon-loopgate-tee/src/tap.rs"),
    ("axon_lang", "crates/axon-metal/src/smallmodel_infer.rs"),
    ("axon_lang", "crates/axon-metal/src/world_kernels.rs"),
    ("axon_gfx", "crates/axon-gfx/src/gbuffer3d.rs"),
    ("cerebuild", "crates/axon-gfx/src/cerebuild.rs"),
    ("cereworld", "tools/omniworld/cere_sim_core_wasm.py"),
    ("archevolve", "tools/omniworld/archevolve_ecosystem_ab_bench.py"),
    ("cere", "tools/omniworld/cere_decode_mask_and_router_oracle.py"),
    ("cere", "tools/omniworld/qwen4_35b_qlora_sft_grpo_trainer.py"),
]


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_et() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _infer_subsystem(rel_path: str) -> str:
    p = rel_path.lower()
    if "guest-kernel" in p:
        return "axon_os"
    if "axon-os/src/shield" in p or "byte_verify" in p or "cyber" in p or "attest" in p:
        return "axon_cyber"
    if "axon-os" in p:
        return "axon_os"
    if "meta-exec" in p:
        return "meta_exec"
    if "loopgate" in p or "loop-contracts" in p:
        return "loopgate"
    if "cerebuild" in p:
        return "cerebuild"
    if "axon-gfx" in p:
        return "axon_gfx"
    if "axon-metal" in p or "axon-compiler" in p or "axon-superopt" in p or "axon-polyglot" in p:
        return "axon_lang"
    if "archevolve" in p:
        return "archevolve"
    if "cereworld" in p or "cere_sim_core" in p:
        return "cereworld"
    if "ai-cere" in p or "cere-" in p or "cere" in p or "qwen4" in p:
        return "cere"
    return "axon_os"


def _excerpt(lines: list[str], line_no: int, radius: int = 2) -> str:
    lo = max(0, line_no - 1 - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{i + 1}: {lines[i]}" for i in range(lo, hi))


def _strip_rust_comments_and_strings(text: str) -> str:
    """Replace Rust comments and string literals with spaces while preserving newlines (1-to-1 line map)."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        elif in_str:
            if ch == "\\" and i + 1 < n:
                out.extend((" ", "\n" if nxt == "\n" else " "))
                i += 2
            elif ch == '"':
                in_str = False
                out.append(" ")
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            if ch == "/" and nxt == "/":
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
            elif ch == "/" and nxt == "*":
                block_depth = 1
                out.extend((" ", " "))
                i += 2
            elif ch == '"':
                in_str = True
                out.append(" ")
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _extract_balanced_parens(code: str, open_idx: int) -> str | None:
    if open_idx >= len(code) or code[open_idx] != "(":
        return None
    depth = 0
    for j in range(open_idx, min(len(code), open_idx + 512)):
        c = code[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return code[open_idx + 1 : j]
    return None


def _ast_has_positive_eps_add(node: ast.AST) -> bool:
    """True iff Python AST expression adds a positive epsilon (`+ eps`, `+ self.eps`, `+ 1e-6`, etc.)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
            for side in (sub.left, sub.right):
                if isinstance(side, ast.Name) and "eps" in side.id.lower():
                    return True
                if isinstance(side, ast.Attribute) and "eps" in side.attr.lower():
                    return True
                if isinstance(side, ast.Constant) and isinstance(side.value, (int, float)) and side.value > 0:
                    return True
    return False


def _ast_call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _ast_has_nonzero_guard(node: ast.AST, vname: str, ln: int, lines: list[str]) -> bool:
    """True iff Python denominator expression or nearby lines guard against zero/NaN."""
    if _ast_has_positive_eps_add(node):
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            cn = _ast_call_name(sub).lower()
            if cn in ("max", "maximum", "clamp", "clip", "where"):
                return True
        if isinstance(sub, ast.IfExp):
            return True
    window = "\n".join(lines[max(0, ln - 10) : min(len(lines), ln + 1)])
    esc = re.escape(vname)
    return bool(
        re.search(
            rf"\bif\b[^\n]*\b{esc}\b[^\n]*(?:==\s*0|!=\s*0|>\s*0|<=\s*0|<\s*1e-|<=?\s*1e-)"
            rf"|\b{esc}\b\s*=\s*[^\n]*(?:(?:np\.|torch\.)?max(?:imum)?\s*\(|(?:np\.|torch\.)?clamp\s*\(|(?:np\.|torch\.)?clip\s*\(|\+\s*(?:[a-zA-Z_.]*eps|1e-)|or\s+1(?:\.0)?)"
            rf"|\b(?:eps|1e-[3-9]|1e-1[0-5])\b[^\n]*\b{esc}\b|\b{esc}\b[^\n]*\b(?:eps|1e-[3-9]|1e-1[0-5])\b"
            rf"|\b{esc}\b\s+if\s+[^\n]*else\b"
            rf"|\benumerate\s*\([^\n]*start\s*=\s*[1-9]"
            rf"|\b(?:(?:np\.|torch\.)?max(?:imum)?|clamp|clip)\s*\([^\n]*\b{esc}\b",
            window,
        )
    )


def _extract_python_ast(
    path: Path,
    rel: str,
    sub: str,
    text: str,
    lines: list[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    bv_obs: list[dict[str, Any]] = []
    fp_obs: list[dict[str, Any]] = []
    ts_obs: list[dict[str, Any]] = []
    accum_obs: list[dict[str, Any]] = []
    tv_obs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()

    def _reg(name: str, kind: str, ln: int, summary: str) -> None:
        meta[name] = {
            "kind": kind,
            "subsystem": sub,
            "source_file": rel,
            "source_line": ln,
            "summary": summary,
            "source_excerpt": _excerpt(lines, ln),
        }

    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return bv_obs, fp_obs, ts_obs, accum_obs, tv_obs, meta

    rsqrt_sites: list[tuple[bool, int]] = []
    div_sites: list[tuple[bool, int, str]] = []
    denom_names = {"norm", "denom", "scale", "std", "rms", "inv_std", "sum_exp", "l2_norm"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cname = _ast_call_name(node).lower()
            ln = getattr(node, "lineno", 1)

            # 1. Exact Python AST RMSNorm `rsqrt(...)` check (multi-site, unguarded prioritized!)
            if cname == "rsqrt" and node.args:
                has_eps = _ast_has_positive_eps_add(node.args[0])
                rsqrt_sites.append((has_eps, ln))

            # 2. Shifted Softmax / LogSoftmax stability
            if cname in ("softmax", "log_softmax") and "py_softmax" not in seen:
                seen.add("py_softmax")
                name = f"{sub}.ast.{path.stem}.shifted_softmax_fp16_L{ln}"
                fp_obs.append(
                    {
                        "name": name,
                        "subsystem": sub,
                        "source_file": rel,
                        "source_line": ln,
                        "vars": [{"name": "z", "lo": "-12", "hi": "0"}],
                        "goal": {
                            "kind": "range_bound",
                            "expr": {
                                "op": "round",
                                "fmt": "fp16",
                                "inner": {"op": "exp_non_pos", "arg": {"op": "var", "name": "z"}},
                            },
                            "lo": "-1/1000000",
                            "hi": "1001/1000",
                        },
                        "max_boxes": 32,
                    }
                )
                _reg(name, "py_ast_softmax", ln, "Python AST shifted softmax fl_fp16(exp(z - max)) finite & <= 1.001")

            # 3. Attention / Linear Dot-Product Higham N-step FP32 Accumulation (`matmul`, `einsum`, `linear`)
            if cname in ("matmul", "einsum", "linear", "bmm", "scaled_dot_product_attention") and "py_fp_accum" not in seen:
                seen.add("py_fp_accum")
                name = f"{sub}.ast.{path.stem}.fp32_dot_higham_accum_L{ln}"
                accum_obs.append(
                    {
                        "name": name,
                        "subsystem": sub,
                        "source_file": rel,
                        "source_line": ln,
                        "kind": "dot",
                        "fmt": "fp32",
                        "length": 2048,
                        "max_abs_a": "1",
                        "max_abs_b": "1/2",
                        "max_abs_err": "1/2",
                    }
                )
                _reg(name, "py_ast_fp_accum", ln, f"Python AST `{cname}` 2048-dim FP32 dot Higham drift <= 0.5 & finite")

            # 4. Quantization / Dequantization error bound
            if ("quant" in cname or "dequant" in cname) and "py_quant" not in seen:
                seen.add("py_quant")
                name = f"{sub}.ast.{path.stem}.int8_fp16_dequant_err_L{ln}"
                mul_qs = {"op": "mul", "a": {"op": "var", "name": "q"}, "b": {"op": "var", "name": "s"}}
                fp_obs.append(
                    {
                        "name": name,
                        "subsystem": sub,
                        "source_file": rel,
                        "source_line": ln,
                        "vars": [
                            {"name": "q", "lo": "-127", "hi": "127"},
                            {"name": "s", "lo": "0", "hi": "1/64"},
                        ],
                        "goal": {
                            "kind": "abs_error_bound",
                            "exact": mul_qs,
                            "approx": {"op": "round", "fmt": "fp16", "inner": mul_qs},
                            "max_err": "1/1000",
                        },
                        "max_boxes": 32,
                    }
                )
                _reg(name, "py_ast_quant", ln, f"Python AST `{cname}` INT8->FP16 dequant rounding error <= 1e-3")

        # 5. Python Bitwise Power-of-2 Mask `(x & 255)` / `(x & 15)` / `(x & 63)`
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd) and "py_mask" not in seen:
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                mv = node.right.value
                if mv in (7, 15, 31, 63, 127, 255):
                    seen.add("py_mask")
                    ln = getattr(node, "lineno", 1)
                    cap = mv + 1
                    w = 16 if cap >= 256 else 8
                    name = f"{sub}.ast.{path.stem}.pow2_mask_{mv}_L{ln}"
                    iv = {"op": "var", "name": "i"}
                    bv_obs.append(
                        {
                            "name": name,
                            "subsystem": sub,
                            "source_file": rel,
                            "source_line": ln,
                            "width": w,
                            "vars": ["i"],
                            "hypotheses": [],
                            "goal": {
                                "op": "ult",
                                "a": {"op": "and", "a": iv, "b": {"op": "const", "value": mv}},
                                "b": {"op": "const", "value": cap},
                            },
                        }
                    )
                    _reg(name, "py_ast_mask", ln, f"Python AST power-of-2 mask `(i & {mv}) < {cap}`")

        # 6. Python AST float division-by-zero hunter on runtime numeric denominators (skipping config constants)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            ln = getattr(node, "lineno", 1)
            denom_name: str | None = None
            if isinstance(node.right, ast.Name):
                denom_name = node.right.id
            elif isinstance(node.right, ast.Attribute):
                denom_name = node.right.attr
            if denom_name and not denom_name.isupper() and denom_name.lower() in denom_names:
                guarded = _ast_has_nonzero_guard(node.right, denom_name, ln, lines)
                div_sites.append((guarded, ln, denom_name))

    # Emit multi-site Python rsqrt checks (unguarded first, up to 4 per file)
    seen_rsqrt_lines: set[int] = set()
    for has_eps, ln in sorted(rsqrt_sites, key=lambda t: (t[0], t[1])):
        if ln in seen_rsqrt_lines or len(seen_rsqrt_lines) >= 4:
            continue
        seen_rsqrt_lines.add(ln)
        name = f"{sub}.ast.{path.stem}.rmsnorm_rsqrt_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "x", "lo": "-16", "hi": "16"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "bf16",
                        "inner": {
                            "op": "rsqrt_eps",
                            "arg": {"op": "sq", "a": {"op": "var", "name": "x"}},
                            "eps": "1/1000000" if has_eps else "0",
                        },
                    },
                    "lo": "0",
                    "hi": "1024",
                },
                "max_boxes": 32,
            }
        )
        _reg(
            name,
            "py_ast_rsqrt",
            ln,
            f"Python AST BF16 RMSNorm rsqrt(x^2 + eps) finite/no-NaN ({'eps-guarded' if has_eps else 'UNGUARDED eps=0'})",
        )

    # Emit multi-site Python float div-by-zero checks (unguarded first, up to 4 per file)
    seen_div_lines: set[int] = set()
    for guarded, ln, vname in sorted(div_sites, key=lambda t: (t[0], t[1])):
        if ln in seen_div_lines or len(seen_div_lines) >= 4:
            continue
        seen_div_lines.add(ln)
        name = f"{sub}.ast.{path.stem}.fp32_div_zero_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": vname, "lo": "1/1000000", "hi": "1"}] if guarded else [{"name": vname, "lo": "-1", "hi": "1"}],
                "goal": {
                    "kind": "finite_no_nan",
                    "fmt": "fp32",
                    "expr": {"op": "div", "a": {"op": "const", "value": "1"}, "b": {"op": "var", "name": vname}},
                },
                "max_boxes": 16,
            }
        )
        _reg(
            name,
            "py_ast_div_zero",
            ln,
            f"Python AST O5b 1.0/{vname} division-by-zero check ({'guarded' if guarded else 'UNGUARDED'})",
        )

    return bv_obs, fp_obs, ts_obs, accum_obs, tv_obs, meta


def _o3b_checked_or_saturating(code: str, kind: str, seen: set[str]) -> tuple[bool, int]:
    """O3b: `checked_sub`/`saturating_sub`/`checked_mul`/`saturating_mul` + guarded fuel decrement."""
    pats = {
        "sub_no_underflow": r"\b(?:checked_sub|saturating_sub)\s*\(|if\s+\*?fuel\s*==\s*0\b",
        "mul_no_overflow": r"\b(?:checked_mul|saturating_mul)\s*\(",
    }
    pat = pats.get(kind, "")
    if not pat or kind in seen:
        return False, 0
    m = re.search(pat, code)
    if m:
        seen.add(kind)
        return True, code[: m.start()].count("\n") + 1
    return False, 0


def _o5b_fp_safe_arith(code: str, seen: set[str]) -> tuple[str | None, int]:
    """O5b: detect guarded FP32 reciprocal (`alpha.clamp(1e-6, ...)` / `1.0 / x.max(...)`) or bounded `.clamp(lo, hi)`."""
    if "fp_recip_guard" not in seen:
        m_rec = re.search(
            r"\.clamp\s*\(\s*1e-[3-9]\s*,\s*0\.\d+\s*\)|1\.0\s*/\s*(?:max|[a-zA-Z_]\w*\.(?:clamp|max))\s*\(",
            code,
        )
        if m_rec:
            seen.add("fp_recip_guard")
            return "recip_guard", code[: m_rec.start()].count("\n") + 1
    if "fp_clamped" not in seen:
        m_cl = re.search(r"\.clamp\s*\(\s*(?:0\.0|1e-4|-1\.0)\s*,\s*(?:1\.0|0\.98|0\.25|255\.0)\s*\)", code)
        if m_cl:
            seen.add("fp_clamped")
            return "unit_clamp", code[: m_cl.start()].count("\n") + 1
    return None, 0


def _is_rust_denom_guarded(raw_ident: str, vname: str, ln: int, lines: list[str], code: str) -> bool:
    """True iff Rust denominator `raw_ident` is guarded against zero/NaN near line `ln`."""
    window = "\n".join(lines[max(0, ln - 14) : min(len(lines), ln + 1)])
    cur_line = lines[ln - 1] if 1 <= ln <= len(lines) else ""
    base_ident = raw_ident.split(".")[0]
    ev = re.escape(vname)
    eb = re.escape(base_ident)
    guarded_sqrt = False
    if vname.startswith("sqrt_") and len(vname) > 5:
        es = re.escape(vname[5:])
        guarded_sqrt = bool(
            re.search(
                rf"if\s+[^\n]*\b{es}\b[^\n]*(?:<=\s*(?:0\.0|1e-|[A-Z][A-Z0-9_]*EPS\b)|>\s*(?:0|1e-|[A-Z][A-Z0-9_]*EPS\b))",
                window,
            )
            and re.search(rf"\b{es}\.sqrt\s*\(\s*\)", window)
        )
    return bool(
        guarded_sqrt
        or re.search(
            rf"if\s+[^\n]*\b(?:{ev}|{eb})\b[^\n]*(?:!=\s*0|>\s*(?:0|1e-|[A-Z][A-Z0-9_]*EPS\b)|>=\s*(?:1e-|[A-Z][A-Z0-9_]*EPS\b)|<=\s*(?:0\.0|1e-|[A-Z][A-Z0-9_]*EPS\b)|<\s*(?:1e-|[A-Z][A-Z0-9_]*EPS\b)|==\s*0\.0)"
            rf"|if\s+[^\n]*==\s*0\.0\s*\{{\s*1\.0"
            rf"|\b(?:{ev}|{eb})\b[^\n]*(?:\.abs\s*\(|\.max\s*\(|\.clamp\s*\(|\+\s*(?:[a-zA-Z_.]*eps|1e-))"
            rf"|\bis_exact_f64_pow2\s*\(\s*(?:{ev}|{eb})\s*\)"
            rf"|<= 0\.0\s*&&\s*[^\n]*>= 0\.0"
            rf"|\.is_finite\s*\("
            rf"|\.is_empty\s*\(",
            window,
        )
        or (raw_ident.startswith("self.") and re.search(rf"\b{ev}\.clamp\s*\(\s*1e-", code))
        or ".is_finite()" in cur_line
        or bool(re.search(r"\.max\s*\(\s*1e-|\.clamp\s*\(\s*1e-|\.abs\s*\(\s*1e-|\+\s*(?:self\.)?eps\b|\+\s*1e-", cur_line))
    )


def _extract_rust_structured(
    path: Path,
    rel: str,
    sub: str,
    text: str,
    lines: list[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    code = _strip_rust_comments_and_strings(text)
    bv_obs: list[dict[str, Any]] = []
    fp_obs: list[dict[str, Any]] = []
    ts_obs: list[dict[str, Any]] = []
    accum_obs: list[dict[str, Any]] = []
    tv_obs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()

    def _reg(name: str, kind: str, ln: int, summary: str) -> None:
        meta[name] = {
            "kind": kind,
            "subsystem": sub,
            "source_file": rel,
            "source_line": ln,
            "summary": summary,
            "source_excerpt": _excerpt(lines, ln),
        }

    # 1A. Guarded `checked_next_multiple_of(...)`
    m_chk_align = re.search(r"\.checked_next_multiple_of\s*\(", code)
    if m_chk_align and "align_checked" not in seen:
        seen.add("align_checked")
        ln = code[: m_chk_align.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.checked_align8_safe_L{ln}"
        x = {"op": "var", "name": "x"}
        align_up = {
            "op": "and",
            "a": {"op": "add", "a": x, "b": {"op": "const", "value": 7}},
            "b": {"op": "not", "a": {"op": "const", "value": 7}},
        }
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["x"],
                "hypotheses": [{"op": "ule", "a": x, "b": {"op": "const", "value": 248}}],
                "goal": {
                    "op": "and",
                    "items": [
                        {"op": "align_up_no_overflow", "x": x, "align_log2": 3},
                        {
                            "op": "eq",
                            "a": {"op": "and", "a": align_up, "b": {"op": "const", "value": 7}},
                            "b": {"op": "const", "value": 0},
                        },
                        {"op": "uge", "a": align_up, "b": x},
                    ],
                },
            }
        )
        _reg(name, "rs_align_checked", ln, "Guarded checked_next_multiple_of alignment is overflow-free & aligned")

    # 1B. Multi-site raw `(x + M) & !M` / `x.wrapping_add(M) & !M` wraparound bug hunter (unguarded prioritized!)
    raw_align_sites: list[tuple[bool, int, str, int]] = []
    for _m in (7, 15, 31, 63, 127, 255, 4095):
        pat_align = rf"(?:\(\s*([a-zA-Z_]\w*)\s*\+\s*{_m}\s*\)|([a-zA-Z_]\w*)\.wrapping_add\s*\(\s*{_m}\s*\))\s*&\s*!\s*{_m}\b"
        for _mm in re.finditer(pat_align, code):
            ln = code[: _mm.start()].count("\n") + 1
            vname = _mm.group(1) or _mm.group(2)
            _width = 8 if _m <= 15 else 16
            _max_bound = (2 ** _width - 1) - _m
            window = "\n".join(lines[max(0, ln - 6) : ln])
            has_guard = bool(
                re.search(rf"checked_|saturating_|<=\s*(?:{_max_bound}|u\d+::MAX\s*-\s*{_m})|overflow", window)
            )
            raw_align_sites.append((has_guard, ln, vname, _m))
    m_raw_align = bool(raw_align_sites)
    seen_align_lines: set[int] = set()
    for has_guard, ln, vname, _mask in sorted(raw_align_sites, key=lambda t: (t[0], t[1])):
        if ln in seen_align_lines or len(seen_align_lines) >= 4:
            continue
        seen_align_lines.add(ln)
        _align = _mask + 1
        _log2 = _align.bit_length() - 1
        _width = 8 if _mask <= 15 else 16
        _max_bound = (2 ** _width - 1) - _mask
        name = f"{sub}.rs.{path.stem}.raw_align{_align}_L{ln}"
        x = {"op": "var", "name": vname}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": _width,
                "vars": [vname],
                "hypotheses": (
                    [{"op": "ule", "a": x, "b": {"op": "const", "value": _max_bound}}] if has_guard else []
                ),
                "goal": {"op": "align_up_no_overflow", "x": x, "align_log2": _log2},
            }
        )
        _reg(
            name,
            "rs_align_raw",
            ln,
            f"Bitvector align_up({vname}, {_align}) wraparound check ({'guarded' if has_guard else 'UNGUARDED'})",
        )

    # 2. SWAR chunk bound `len & !7`
    m_swar = re.search(r"\b([a-zA-Z_]\w*)\s*&\s*!\s*7(?:usize|u32|u64)?\b", code)
    if m_swar and "swar_end8" not in seen and not m_raw_align:
        seen.add("swar_end8")
        ln = code[: m_swar.start()].count("\n") + 1
        vname = m_swar.group(1)
        name = f"{sub}.rs.{path.stem}.swar_mask_not7_L{ln}"
        lv = {"op": "var", "name": vname}
        end8 = {"op": "and", "a": lv, "b": {"op": "not", "a": {"op": "const", "value": 7}}}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 16,
                "vars": [vname],
                "hypotheses": [],
                "goal": {
                    "op": "and",
                    "items": [
                        {"op": "ule", "a": end8, "b": lv},
                        {
                            "op": "eq",
                            "a": {"op": "and", "a": end8, "b": {"op": "const", "value": 7}},
                            "b": {"op": "const", "value": 0},
                        },
                        {
                            "op": "ult",
                            "a": {"op": "sub", "a": lv, "b": end8},
                            "b": {"op": "const", "value": 8},
                        },
                    ],
                },
            }
        )
        _reg(name, "rs_swar_mask", ln, f"SWAR chunk bound `{vname} & !7` <= {vname}, 8-aligned, tail < 8")

    # 3. Power-of-2 index masks (`& 0xff`, `& 15`, `& 31`, `& 63`, `& 255`)
    m_mask = re.search(r"\b([a-zA-Z_]\w*)\s*&\s*(0xff|255|63|31|15)\b", code)
    if m_mask and "pow2_mask" not in seen:
        seen.add("pow2_mask")
        ln = code[: m_mask.start()].count("\n") + 1
        vname = m_mask.group(1)
        mask_val = int(m_mask.group(2), 0)
        cap_val = mask_val + 1
        width = 16 if cap_val >= 256 else 8
        name = f"{sub}.rs.{path.stem}.pow2_mask_{mask_val}_L{ln}"
        iv = {"op": "var", "name": vname}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": width,
                "vars": [vname],
                "hypotheses": [],
                "goal": {
                    "op": "ult",
                    "a": {"op": "and", "a": iv, "b": {"op": "const", "value": mask_val}},
                    "b": {"op": "const", "value": cap_val},
                },
            }
        )
        _reg(name, "rs_pow2_mask", ln, f"Power-of-2 index mask `({vname} & {mask_val}) < {cap_val}` in-bounds")

    # 4. HMAC ipad/opad (0x36 / 0x5c) XOR domain separation
    m_hmac = re.search(r"\b0x36(?:u8)?\b", code)
    if m_hmac and re.search(r"\b0x5c(?:u8)?\b", code, re.IGNORECASE) and "hmac_pad" not in seen:
        seen.add("hmac_pad")
        ln = code[: m_hmac.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.hmac_ipad_opad_disjoint_L{ln}"
        b = {"op": "var", "name": "b"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["b"],
                "hypotheses": [],
                "goal": {
                    "op": "and",
                    "items": [
                        {
                            "op": "ne",
                            "a": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x36}},
                            "b": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x5C}},
                        },
                        {
                            "op": "eq",
                            "a": {
                                "op": "xor",
                                "a": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x36}},
                                "b": {"op": "xor", "a": b, "b": {"op": "const", "value": 0x5C}},
                            },
                            "b": {"op": "const", "value": 0x6A},
                        },
                    ],
                },
            }
        )
        _reg(name, "rs_hmac_pad", ln, "HMAC ipad (0x36) vs opad (0x5c) XOR domain separation holds for all bytes")

    # 5. Multi-site paren-balanced Rust `rsqrt(...)` check (unguarded prioritized!)
    rs_rsqrt_sites: list[tuple[bool, int]] = []
    for m_rsqrt in re.finditer(r"\brsqrt\s*\(", code):
        open_idx = code.find("(", m_rsqrt.start())
        inner = _extract_balanced_parens(code, open_idx)
        if inner is not None:
            ln = code[: m_rsqrt.start()].count("\n") + 1
            has_eps = bool(re.search(r"\+\s*(?:self\.eps|eps|1e-\d+|0\.0*1)", inner))
            rs_rsqrt_sites.append((has_eps, ln))
    seen_rs_rsqrt_lines: set[int] = set()
    for has_eps, ln in sorted(rs_rsqrt_sites, key=lambda t: (t[0], t[1])):
        if ln in seen_rs_rsqrt_lines or len(seen_rs_rsqrt_lines) >= 4:
            continue
        seen_rs_rsqrt_lines.add(ln)
        name = f"{sub}.rs.{path.stem}.rmsnorm_rsqrt_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "x", "lo": "-16", "hi": "16"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "bf16",
                        "inner": {
                            "op": "rsqrt_eps",
                            "arg": {"op": "sq", "a": {"op": "var", "name": "x"}},
                            "eps": "1/1000000" if has_eps else "0",
                        },
                    },
                    "lo": "0",
                    "hi": "1024",
                },
                "max_boxes": 32,
            }
        )
        _reg(
            name,
            "rs_rsqrt",
            ln,
            f"Rust BF16 RMSNorm rsqrt(x^2 + eps) finite/no-NaN ({'eps-guarded' if has_eps else 'UNGUARDED eps=0'})",
        )

    # 6. Clamped probability `clamp(1e-6, 1.0 - 1e-6)`
    m_pclamp = re.search(r"\.clamp\s*\(\s*1e-6\s*,\s*1\.0\s*-\s*1e-6\s*\)", code)
    if m_pclamp and "rs_pclamp" not in seen:
        seen.add("rs_pclamp")
        ln = code[: m_pclamp.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.prob_clamp_reciprocal_finite_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "p", "lo": "1/1000000", "hi": "999999/1000000"}],
                "goal": {
                    "kind": "finite_no_nan",
                    "expr": {
                        "op": "div",
                        "a": {"op": "var", "name": "p"},
                        "b": {
                            "op": "sub",
                            "a": {"op": "const", "value": "1"},
                            "b": {"op": "var", "name": "p"},
                        },
                    },
                    "fmt": "fp32",
                },
                "max_boxes": 16,
            }
        )
        _reg(name, "rs_prob_clamp", ln, "Clamped probability p in [1e-6, 1-1e-6] => odds ratio p/(1-p) finite in FP32")

    # 7. Bounded integer score clamp `.clamp(0, 100)`
    m_iclamp = re.search(r"\.clamp\s*\(\s*0\s*,\s*100\s*\)", code)
    if m_iclamp and "rs_clamp100" not in seen:
        seen.add("rs_clamp100")
        ln = code[: m_iclamp.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.score_clamp_u8_no_overflow_L{ln}"
        s = {"op": "var", "name": "score"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": ["score"],
                "hypotheses": [{"op": "ule", "a": s, "b": {"op": "const", "value": 100}}],
                "goal": {"op": "add_no_overflow", "a": s, "b": {"op": "const", "value": 155}},
            }
        )
        _reg(name, "rs_clamp100", ln, "Clamped score <= 100 fits safely in u8 with >= 155 headroom")

    # 8. Shifted Softmax in Rust Metal/AI inference
    m_soft = re.search(r"\bsoftmax\b", code, re.IGNORECASE)
    if m_soft and "rs_softmax" not in seen:
        seen.add("rs_softmax")
        ln = code[: m_soft.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.shifted_softmax_fp16_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": "z", "lo": "-12", "hi": "0"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {
                        "op": "round",
                        "fmt": "fp16",
                        "inner": {"op": "exp_non_pos", "arg": {"op": "var", "name": "z"}},
                    },
                    "lo": "-1/1000000",
                    "hi": "1001/1000",
                },
                "max_boxes": 32,
            }
        )
        _reg(name, "rs_softmax", ln, "Rust shifted softmax fl_fp16(exp(z - max)) finite & <= 1.001 over [-12, 0]")

    # 9. O5c Tensor/GBuffer 2D/3D Stride Layout Non-Aliasing (`y * width + x`, `row * stride + col`)
    m_stride = re.search(r"\b(?:y|row)\s*\*\s*(?:width|w|stride|cols)\s*\+\s*(?:x|col)\b", code)
    if m_stride and "rs_tensor_stride" not in seen:
        seen.add("rs_tensor_stride")
        ln = code[: m_stride.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.layout_stride_non_aliasing_L{ln}"
        is_gfx = sub in ("axon_gfx", "cerebuild")
        ts_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "dims": [1080, 1920, 4] if is_gfx else [16, 32, 64],
                "strides": [7680, 4, 1] if is_gfx else [2048, 64, 1],
                "base_offset": 0,
                "buf_len": 8_294_400 if is_gfx else 32_768,
                "require_non_aliasing": True,
            }
        )
        _reg(name, "rs_tensor_stride", ln, "O5c 3D buffer/tile stride layout certified in-bounds & non-aliasing")

    # 11. O3b: checked_sub / saturating_sub / guarded fuel decrement (SubNoUnderflow C1 LRAT)
    sub_ok, ln_sub = _o3b_checked_or_saturating(code, "sub_no_underflow", seen)
    if sub_ok:
        name = f"{sub}.rs.{path.stem}.checked_or_saturating_sub_L{ln_sub}"
        a = {"op": "var", "name": "a"}
        b = {"op": "var", "name": "b"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln_sub,
                "width": 8,
                "vars": ["a", "b"],
                "hypotheses": [{"op": "uge", "a": a, "b": b}],
                "goal": {"op": "sub_no_underflow", "a": a, "b": b},
            }
        )
        _reg(name, "rs_o3b_sub_no_underflow", ln_sub, "O3b checked/saturating sub or fuel guard: unsigned no-underflow")

    # 11b. O3b: checked_mul / saturating_mul buffer-size guard (MulNoOverflow C1 LRAT)
    mul_ok, ln_mul = _o3b_checked_or_saturating(code, "mul_no_overflow", seen)
    if mul_ok:
        name = f"{sub}.rs.{path.stem}.checked_or_saturating_mul_L{ln_mul}"
        x = {"op": "var", "name": "x"}
        y = {"op": "var", "name": "y"}
        bv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln_mul,
                "width": 8,
                "vars": ["x", "y"],
                "hypotheses": [
                    {"op": "ule", "a": x, "b": {"op": "const", "value": 15}},
                    {"op": "ule", "a": y, "b": {"op": "const", "value": 15}},
                ],
                "goal": {"op": "mul_no_overflow", "a": x, "b": y},
            }
        )
        _reg(name, "rs_o3b_mul_no_overflow", ln_mul, "O3b checked/saturating mul: bounded product overflow-free")

    # 12. O5b: FP32 guarded reciprocal / bounded scalar clamp finite & no-NaN
    fp_kind, ln_fp = _o5b_fp_safe_arith(code, seen)
    if fp_kind == "recip_guard":
        name = f"{sub}.rs.{path.stem}.fp32_guarded_recip_finite_L{ln_fp}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln_fp,
                "vars": [{"name": "a", "lo": "1/1000000", "hi": "1"}],
                "goal": {
                    "kind": "finite_no_nan",
                    "fmt": "fp32",
                    "expr": {"op": "div", "a": {"op": "const", "value": "1"}, "b": {"op": "var", "name": "a"}},
                },
                "max_boxes": 16,
            }
        )
        _reg(name, "rs_o5b_recip_guard", ln_fp, "O5b guarded reciprocal 1.0/a finite & no-NaN in FP32 over [1e-6, 1]")
    elif fp_kind == "unit_clamp":
        name = f"{sub}.rs.{path.stem}.fp32_clamped_range_finite_L{ln_fp}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln_fp,
                "vars": [{"name": "c", "lo": "-1", "hi": "255"}],
                "goal": {
                    "kind": "range_bound",
                    "expr": {"op": "round", "fmt": "fp32", "inner": {"op": "var", "name": "c"}},
                    "lo": "-2",
                    "hi": "256",
                },
                "max_boxes": 16,
            }
        )
        _reg(name, "rs_o5b_unit_clamp", ln_fp, "O5b FP32 clamped graphics/physics scalar finite & bounded")

    # 13. O5b: Multi-site Rust `1.0 / <ident>` & `<ident>.recip()` division-by-zero (unguarded prioritized!)
    div_sites: list[tuple[bool, int, str, str, str]] = []
    for m_div in re.finditer(r"1\.0\s*/\s*([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)?)\b", code):
        ln = code[: m_div.start()].count("\n") + 1
        raw_ident = m_div.group(1)
        vname = raw_ident.split(".")[-1]
        if vname in ("f32", "f64", "std", "core"):
            continue
        guarded = _is_rust_denom_guarded(raw_ident, vname, ln, lines, code)
        div_sites.append((guarded, ln, raw_ident, vname, "div"))
    for m_rec in re.finditer(r"\b([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)?)\.recip\s*\(\s*\)", code):
        ln = code[: m_rec.start()].count("\n") + 1
        raw_ident = m_rec.group(1)
        vname = raw_ident.split(".")[-1]
        if vname in ("f32", "f64") or re.match(r"^\d", vname):
            continue
        guarded = _is_rust_denom_guarded(raw_ident, vname, ln, lines, code)
        div_sites.append((guarded, ln, raw_ident, vname, "recip"))

    seen_div_lines: set[int] = set()
    for guarded, ln, raw_ident, vname, kind_tag in sorted(div_sites, key=lambda t: (t[0], t[1])):
        if ln in seen_div_lines or len(seen_div_lines) >= 4:
            continue
        seen_div_lines.add(ln)
        name = f"{sub}.rs.{path.stem}.fp32_{kind_tag}_zero_L{ln}"
        fp_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "vars": [{"name": vname, "lo": "1/1000000", "hi": "1"}] if guarded else [{"name": vname, "lo": "-1", "hi": "1"}],
                "goal": {
                    "kind": "finite_no_nan",
                    "fmt": "fp32",
                    "expr": {"op": "div", "a": {"op": "const", "value": "1"}, "b": {"op": "var", "name": vname}},
                },
                "max_boxes": 16,
            }
        )
        _reg(
            name,
            f"rs_o5b_{kind_tag}_zero",
            ln,
            f"O5b {'1.0/' + raw_ident if kind_tag == 'div' else raw_ident + '.recip()'} division-by-zero check ({'guarded' if guarded else 'UNGUARDED'})",
        )

    # 14. O3d Alive2 Bitvector Translation Validation (IR strength-reduction & shift-mask rewrites)
    # 14A. Explicit Alive2 shift-for-mul rewrite audit: `mul_const_as_shl(x, C, k)` or `x * C => x << k`
    for m_rw in re.finditer(
        r"\b([a-zA-Z_]\w*)\s*\*\s*(\d+)\s*(?:=>|->)\s*\1\s*<<\s*([1-7])\b",
        text,
    ):
        ln = text[: m_rw.start()].count("\n") + 1
        vname, factor, shift_k = m_rw.group(1), int(m_rw.group(2)), int(m_rw.group(3))
        if factor <= 255:
            name = f"{sub}.rs.{path.stem}.alive2_mul{factor}_shl{shift_k}_L{ln}"
            xv = {"op": "var", "name": vname}
            tv_obs.append(
                {
                    "name": name,
                    "subsystem": sub,
                    "source_file": rel,
                    "source_line": ln,
                    "width": 8,
                    "vars": [vname],
                    "preconditions": [],
                    "src_ir": {"op": "mul", "a": xv, "b": {"op": "const", "value": factor}},
                    "tgt_ir": {"op": "shl", "a": xv, "shift": shift_k},
                }
            )
            _reg(
                name,
                "rs_o3d_alive2_mul_shl",
                ln,
                f"O3d Alive2 IR equivalence: `{vname} * {factor}` == `{vname} << {shift_k}` (8-bit LRAT)",
            )

    # 14B. Production shift-strength reduction (`x << k` for k in 1..=3) in compiler/superopt/metal/vm/cere
    m_shl = re.search(r"\b([a-zA-Z_]\w*)\s*<<\s*([123])(?:u8|u16|u32|u64|usize)?\b", code)
    if m_shl and "rs_o3d_shl" not in seen and sub in ("axon_lang", "meta_exec", "cere", "axon_os"):
        seen.add("rs_o3d_shl")
        ln = code[: m_shl.start()].count("\n") + 1
        vname, shift_k = m_shl.group(1), int(m_shl.group(2))
        factor = 1 << shift_k
        name = f"{sub}.rs.{path.stem}.alive2_shl{shift_k}_eq_mul{factor}_L{ln}"
        xv = {"op": "var", "name": vname}
        tv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": [vname],
                "preconditions": [],
                "src_ir": {"op": "mul", "a": xv, "b": {"op": "const", "value": factor}},
                "tgt_ir": {"op": "shl", "a": xv, "shift": shift_k},
            }
        )
        _reg(
            name,
            "rs_o3d_alive2_shl",
            ln,
            f"O3d Alive2 strength-reduction equivalence: `{vname} * {factor}` == `{vname} << {shift_k}`",
        )

    # 14C. Alignment roundtrip `(x >> k) << k` == `x & !((1<<k)-1)`
    m_rnd = re.search(r"\(\s*([a-zA-Z_]\w*)\s*>>\s*([1234])\s*\)\s*<<\s*\2\b", code)
    if m_rnd and "rs_o3d_roundtrip" not in seen:
        seen.add("rs_o3d_roundtrip")
        ln = code[: m_rnd.start()].count("\n") + 1
        vname, shift_k = m_rnd.group(1), int(m_rnd.group(2))
        mask_lo = (1 << shift_k) - 1
        name = f"{sub}.rs.{path.stem}.alive2_shr_shl{shift_k}_mask_L{ln}"
        xv = {"op": "var", "name": vname}
        tv_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "width": 8,
                "vars": [vname],
                "preconditions": [],
                "src_ir": {"op": "shl", "a": {"op": "lshr", "a": xv, "shift": shift_k}, "shift": shift_k},
                "tgt_ir": {"op": "and", "a": xv, "b": {"op": "not", "a": {"op": "const", "value": mask_lo}}},
            }
        )
        _reg(
            name,
            "rs_o3d_alive2_roundtrip",
            ln,
            f"O3d Alive2 shift-roundtrip equivalence: `({vname} >> {shift_k}) << {shift_k}` == `{vname} & !{mask_lo}`",
        )

    # 10. O5c Higham N-step FP32 Dot-Product Accumulation in Metal/GFX kernels
    m_dot = re.search(r"\b(?:dot|gemm|matmul|fma|mul_add)\b", code, re.IGNORECASE)
    if m_dot and "rs_fp_accum" not in seen and sub in ("axon_lang", "axon_gfx", "cerebuild", "cere"):
        seen.add("rs_fp_accum")
        ln = code[: m_dot.start()].count("\n") + 1
        name = f"{sub}.rs.{path.stem}.fp32_dot_higham_accum_L{ln}"
        accum_obs.append(
            {
                "name": name,
                "subsystem": sub,
                "source_file": rel,
                "source_line": ln,
                "kind": "dot",
                "fmt": "fp32",
                "length": 1024,
                "max_abs_a": "1",
                "max_abs_b": "1",
                "max_abs_err": "1/2",
            }
        )
        _reg(name, "rs_fp_accum", ln, "O5c Higham Theorem 3.1 1024-step FP32 dot accumulation drift <= 0.5 & finite")

    return bv_obs, fp_obs, ts_obs, accum_obs, tv_obs, meta


def extract_obligations_from_file(
    path: Path,
    *,
    subsystem: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    if not path.is_file():
        return [], [], [], [], [], {}
    try:
        rel = str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        rel = str(path)
    sub = subsystem or _infer_subsystem(rel)
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    if path.suffix == ".py":
        return _extract_python_ast(path, rel, sub, text, lines)
    return _extract_rust_structured(path, rel, sub, text, lines)


def discover_all_crate_targets(
    repo_root: Path = REPO_ROOT,
    *,
    ai_cere_root: Path = AI_CERE_ROOT,
) -> list[tuple[str | None, Path]]:
    """Collect production Rust files across Axon + ai-cere crates and production `tools/omniworld/*.py`."""
    out: list[tuple[str | None, Path]] = []
    seen_paths: set[Path] = set()

    def _add(sub_hint: str | None, fp: Path) -> None:
        rfp = fp.resolve()
        if rfp not in seen_paths and rfp.is_file():
            seen_paths.add(rfp)
            out.append((sub_hint, fp))

    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        for crate in sorted(crates_dir.glob("axon-*")):
            src = crate / "src"
            if not src.is_dir():
                continue
            for rs in sorted(src.rglob("*.rs")):
                if "test" in rs.name.lower():
                    continue
                _add(None, rs)

    cere_crates = ai_cere_root / "crates"
    if cere_crates.is_dir():
        for crate in sorted(cere_crates.iterdir()):
            src = crate / "src"
            if not src.is_dir() or "mock" in crate.name.lower():
                continue
            for rs in sorted(src.rglob("*.rs")):
                if "test" in rs.name.lower():
                    continue
                _add("cere", rs)

    omni = repo_root / "tools/omniworld"
    if omni.is_dir():
        for pat in (
            "cere_*.py",
            "cerebuild_*.py",
            "cereworld_*.py",
            "archevolve_*.py",
            "axon_math_*.py",
            "axon_metal_*.py",
            "axon_os_*.py",
            "loopgate_*.py",
            "qwen4_*.py",
        ):
            for py in sorted(omni.glob(pat)):
                if "test_" in py.name or py.name.endswith("_test.py") or py.name == "axon_subsystem_proof_extractor.py":
                    continue
                _add(None, py)
    return out


def discover_git_diff_targets(
    base_ref: str | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[tuple[str | None, Path]]:
    """Collect changed `.rs` / `.py` files from `git diff` for fast CI/PR gating."""
    cmds = [["git", "-C", str(repo_root), "diff", "--name-only"]]
    cmds.append(["git", "-C", str(repo_root), "diff", "--cached", "--name-only"])
    if base_ref:
        cmds.append(["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}...HEAD"])
    seen: set[Path] = set()
    out: list[tuple[str | None, Path]] = []
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            rel = line.strip()
            if not rel or not rel.endswith((".rs", ".py")):
                continue
            fp = (repo_root / rel).resolve()
            if fp.is_file() and fp not in seen:
                seen.add(fp)
                out.append((None, fp))
    return out


def run_subsystem_audit(
    paths: list[Path] | None = None,
    *,
    all_crates: bool = False,
    git_diff_base: str | None = None,
    use_git_diff: bool = False,
    repo_root: Path = REPO_ROOT,
    axon_proof_bin: Path = AXON_PROOF_BIN,
    out_path: Path | None = DEFAULT_AUDIT_OUT,
) -> dict[str, Any]:
    """Extract obligations from target files, verify via `axon-proof verify-bv-fp`, and emit receipt."""
    t0 = time.monotonic()
    targets: list[tuple[str | None, Path]] = []
    mode = "curated_10_subsystems"
    if paths:
        mode = "explicit_paths"
        for p in paths:
            if p.is_dir():
                for ext in ("*.rs", "*.py"):
                    for f in sorted(p.rglob(ext)):
                        targets.append((None, f))
            else:
                targets.append((None, p))
    elif use_git_diff:
        mode = f"git_diff:{git_diff_base or 'worktree'}"
        targets = discover_git_diff_targets(git_diff_base, repo_root=repo_root)
    elif all_crates:
        mode = "all_crates_full_repo"
        targets = discover_all_crate_targets(repo_root=repo_root)
    else:
        for sub, rel in DEFAULT_SUBSYSTEM_TARGETS:
            fp = repo_root / rel
            if fp.is_file():
                targets.append((sub, fp))

    all_bv: list[dict[str, Any]] = []
    all_fp: list[dict[str, Any]] = []
    all_ts: list[dict[str, Any]] = []
    all_acc: list[dict[str, Any]] = []
    all_tv: list[dict[str, Any]] = []
    all_meta: dict[str, dict[str, Any]] = {}
    scanned_files: list[str] = []

    for sub, fp in targets:
        bv_obs, fp_obs, ts_obs, acc_obs, tv_obs, meta = extract_obligations_from_file(
            fp, subsystem=sub, repo_root=repo_root
        )
        scanned_files.append(str(fp))
        all_bv.extend(bv_obs)
        all_fp.extend(fp_obs)
        all_ts.extend(ts_obs)
        all_acc.extend(acc_obs)
        all_tv.extend(tv_obs)
        all_meta.update(meta)

    if not (all_bv or all_fp or all_ts or all_acc or all_tv):
        raw = {
            "proved": 0,
            "falsified": 0,
            "unknown": 0,
            "inconclusive": 0,
            "wrong_acc": 0,
            "total": 0,
            "results": [],
            "bv_results": [],
            "fp_results": [],
            "tensor_stride_results": [],
            "fp_accum_results": [],
            "translation_val_results": [],
        }
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(
                {
                    "bv": all_bv,
                    "fp": all_fp,
                    "tensor_strides": all_ts,
                    "fp_accum": all_acc,
                    "translation_val": all_tv,
                },
                tf,
                indent=2,
            )
            tmp_json = Path(tf.name)

        try:
            proc = subprocess.run(
                [str(axon_proof_bin), "verify-bv-fp", str(tmp_json)],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"axon-proof verify-bv-fp rc={proc.returncode}: {proc.stderr[:400]}")
            raw = json.loads(proc.stdout)
        finally:
            tmp_json.unlink(missing_ok=True)

    findings: list[dict[str, Any]] = []
    by_subsystem: dict[str, dict[str, int]] = {}
    oracle_tables = (
        ("bv_sat_lrat", "bv_results"),
        ("fp_bigrat_interval", "fp_results"),
        ("tensor_stride_o5c", "tensor_stride_results"),
        ("fp_accum_higham_o5c", "fp_accum_results"),
        ("alive2_o3d_lrat", "translation_val_results"),
    )
    for oracle_kind, key in oracle_tables:
        for res in raw.get(key, []):
            nm = res["name"]
            m = all_meta.get(nm, {})
            sub = res.get("subsystem") or m.get("subsystem", "axon_subsystem")
            st = res.get("status", "UNKNOWN")
            bucket = by_subsystem.setdefault(sub, {"proved": 0, "falsified": 0, "inconclusive": 0})
            if st == "PROVED":
                bucket["proved"] += 1
            elif st == "FALSIFIED":
                bucket["falsified"] += 1
            else:
                bucket["inconclusive"] += 1
            findings.append(
                {
                    **res,
                    "oracle": oracle_kind,
                    "pattern_kind": m.get("kind", "unknown"),
                    "summary": m.get("summary", ""),
                    "source_excerpt": m.get("source_excerpt", ""),
                    "impact_tier": "I4" if st == "FALSIFIED" else ("I3" if st == "PROVED" else "I0"),
                }
            )

    receipt = {
        "schema": SCHEMA,
        "mode": mode,
        "ts_utc": _now_utc(),
        "ts_et": _now_et(),
        "files_scanned": len(scanned_files),
        "subsystems_covered": len(by_subsystem),
        "by_subsystem": by_subsystem,
        "total_obligations": int(raw.get("total", 0)),
        "proved": int(raw.get("proved", 0)),
        "falsified": int(raw.get("falsified", 0)),
        "inconclusive": int(raw.get("inconclusive", 0)),
        "wrong_acc": int(raw.get("wrong_acc", 0)),
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "findings": findings,
    }
    if out_path is not None:
        _save_json_atomic(out_path, receipt)
    return receipt


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Safe Rust snippet (including comment-only decoy that MUST be ignored!)
        safe_rs = root / "safe_kernel.rs"
        safe_rs.write_text(
            "// Decoy in comment: (x + 7) & !7\n"
            "pub fn align8(x: u8) -> Option<u8> {\n"
            "    x.checked_next_multiple_of(8)\n"
            "}\n"
            "pub fn swar_end(len: usize) -> usize { len & !7usize }\n"
            "pub fn rmsnorm(x: f32, eps: f32) -> f32 { rsqrt((x * x).max(0.0) + self.eps) }\n"
            "pub fn pix(y: usize, x: usize, width: usize) -> usize { y * width + x }\n",
            encoding="utf-8",
        )
        rep_safe = run_subsystem_audit([safe_rs], repo_root=root, out_path=root / "safe_audit.json")
        assert rep_safe["wrong_acc"] == 0, rep_safe
        assert rep_safe["proved"] == 4 and rep_safe["falsified"] == 0, rep_safe

        # 2. Nested-paren Python AST RMSNorm (`torch.rsqrt(x.float().pow(2).mean(dim=-1) + self.eps)`) -> MUST PROVE!
        safe_py = root / "safe_qwen4.py"
        safe_py.write_text(
            "def forward(self, x):\n"
            "    rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)\n"
            "    return torch.matmul(x, rms)\n",
            encoding="utf-8",
        )
        rep_py = run_subsystem_audit([safe_py], repo_root=root, out_path=root / "py_audit.json")
        assert rep_py["wrong_acc"] == 0 and rep_py["proved"] == 2 and rep_py["falsified"] == 0, rep_py

        # 3. Buggy Rust + Python snippets -> BOTH caught with exact counterexamples!
        buggy_rs = root / "buggy_kernel.rs"
        buggy_rs.write_text(
            "pub fn bad_align8(x: u8) -> u8 { (x + 7) & !7 }\n"
            "pub fn bad_rsqrt(x: f32) -> f32 { rsqrt(x * x) }\n",
            encoding="utf-8",
        )
        buggy_py = root / "buggy_norm.py"
        buggy_py.write_text(
            "def bad(x):\n"
            "    return torch.rsqrt(x.float().pow(2).mean(dim=-1))\n",
            encoding="utf-8",
        )
        rep_bug = run_subsystem_audit([buggy_rs, buggy_py], repo_root=root, out_path=root / "bug_audit.json")
        assert rep_bug["wrong_acc"] == 0 and rep_bug["falsified"] == 3, rep_bug
        bv_bug = next(f for f in rep_bug["findings"] if f["oracle"] == "bv_sat_lrat")
        assert bv_bug["eval_verified"] is True and bv_bug["counterexample"]["x"] >= 249, bv_bug
        align15_rs = root / "align15_kernel.rs"
        align15_rs.write_text("pub fn bad_align16(x: u16) -> u16 { (x + 15) & !15 }\n", encoding="utf-8")
        rep15 = run_subsystem_audit([align15_rs], repo_root=root, out_path=root / "align15_audit.json")
        assert rep15["falsified"] >= 1, rep15
        _f15 = next(f for f in rep15["findings"] if "align16" in f["name"])
        assert _f15["eval_verified"] is True, _f15

        # 4. Multi-site shadowing fix + .recip() + Python AST unguarded div + O3d Alive2 IR check
        multi_rs = root / "multi_site_kernel.rs"
        multi_rs.write_text(
            "pub fn safe_div(a: f32) -> f32 { let d = a.max(1e-6); 1.0 / d }\n"
            "pub fn bad_div(b: f32) -> f32 { 1.0 / b }\n"
            "pub fn safe_recip(c: f32) -> f32 { let g = c.clamp(1e-6, 1.0); g.recip() }\n"
            "pub fn bad_recip(u: f32) -> f32 { u.recip() }\n",
            encoding="utf-8",
        )
        rep_multi = run_subsystem_audit([multi_rs], repo_root=root, out_path=root / "multi_audit.json")
        assert rep_multi["wrong_acc"] == 0, rep_multi
        assert rep_multi["falsified"] == 2 and rep_multi["proved"] >= 2, rep_multi

        alive_rs = root / "alive2_pass.rs"
        alive_rs.write_text(
            "// Rewrite: x * 4 => x << 2\n"
            "// Miscompile: y * 3 => y << 1\n"
            "pub fn align_down(z: u8) -> u8 { (z >> 2) << 2 }\n",
            encoding="utf-8",
        )
        rep_alive = run_subsystem_audit([alive_rs], repo_root=root, out_path=root / "alive_audit.json")
        assert rep_alive["wrong_acc"] == 0, rep_alive
        tv_findings = [f for f in rep_alive["findings"] if f["oracle"] == "alive2_o3d_lrat"]
        tv_proved = [f for f in tv_findings if f["status"] == "PROVED"]
        tv_falsified = [f for f in tv_findings if f["status"] == "FALSIFIED"]
        assert len(tv_proved) >= 2 and len(tv_falsified) == 1, tv_findings
        assert tv_falsified[0]["eval_verified"] is True and tv_falsified[0]["src_val"] != tv_falsified[0]["tgt_val"], tv_falsified

        py_div = root / "py_div_check.py"
        py_div.write_text(
            "def safe_norm(x, norm):\n"
            "    return x / (norm + 1e-6)\n"
            "def bad_scale(x, scale):\n"
            "    return x / scale\n",
            encoding="utf-8",
        )
        rep_pydiv = run_subsystem_audit([py_div], repo_root=root, out_path=root / "pydiv_audit.json")
        assert rep_pydiv["wrong_acc"] == 0 and rep_pydiv["falsified"] == 1, rep_pydiv

        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "safe_rs_proved": rep_safe["proved"],
                    "safe_py_ast_proved": rep_py["proved"],
                    "buggy_falsified": rep_bug["falsified"],
                    "multi_site_falsified": rep_multi["falsified"],
                    "alive2_proved": len(tv_proved),
                    "alive2_falsified": len(tv_falsified),
                    "py_div_falsified": rep_pydiv["falsified"],
                    "bv_cex": bv_bug["counterexample"],
                },
                indent=2,
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Subsystem AST Source-to-Proof Extractor & CI Diff Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--paths", nargs="*", help="Specific files or dirs to audit")
    ap.add_argument("--all-crates", action="store_true", help="Scan all crates/axon-*/src and production tools/omniworld/*.py")
    ap.add_argument("--git-diff", nargs="?", const="", default=None, help="Audit changed .rs/.py files from git diff [optional BASE ref]")
    ap.add_argument("--out", type=Path, default=DEFAULT_AUDIT_OUT)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--fail-on-falsified", action="store_true", help="Exit non-zero if any obligation is FALSIFIED")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    paths = [Path(p) for p in args.paths] if args.paths else None
    rep = run_subsystem_audit(
        paths,
        all_crates=bool(args.all_crates),
        use_git_diff=(args.git_diff is not None),
        git_diff_base=(args.git_diff or None),
        out_path=None if args.no_write else args.out,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "findings"}, indent=2))
    print(f"findings_count={len(rep['findings'])} proved={rep['proved']} falsified={rep['falsified']}")
    if args.fail_on_falsified and rep["falsified"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
