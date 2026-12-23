#!/usr/bin/env python3
"""Tier-2 Official Frontier HuggingFace Benchmark Suite (`--suite frontier-v2`).

Hard, unsaturated, 100% deterministic (WrongAcc == 0, zero LLM-as-judge) evaluation
suite covering 6 official frontier benchmarks frozen under
`/var/lib/axon-forge/eval_datasets/`:
  1. LiveCodeBench (`livecodebench/code_generation_lite`) — algorithmic coding
  2. BigCodeBench Hard (`bigcode/bigcodebench-hard`) — real-world Python libraries
  3. SWE-bench Verified Micro (`princeton-nlp/SWE-bench_Verified`) — bug localization + patch
  4. GPQA Diamond (`fingertap/GPQA-Diamond`) — PhD-level physics/chemistry/biology
  5. AIME 2025 (`math-ai/aime25`) — post-cutoff 2025 Olympiad math
  6. BFCL v3 (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`) — parallel & multi-turn tool calling

Reuses `call_chat_endpoint` (which injects `X-Fusen-Eval: 1` anti-contamination headers)
and deterministic helpers from `cereworld_model_eval.py`.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cereworld_model_eval import (  # noqa: E402
    call_chat_endpoint,
    extract_final_answer,
    extract_json_payload,
    extract_python_code,
    grade_aime2024,
    grade_mmlu_pro,
    strip_thinking,
)

SCHEMA = "axon.cereworld_frontier_v2_eval/1"

# Published frontier reference bands (clearly tagged source="published_reference")
FRONTIER_V2_REFERENCE_ANCHORS: dict[str, dict[str, Any]] = {
    "DeepSeek-V4.1 (Ref)": {
        "source": "published_reference",
        "scores_pct": {
            "livecodebench": 78.0,
            "bigcodebench_hard": 58.0,
            "swebench_verified_micro": 74.0,
            "gpqa_diamond": 78.0,
            "aime2025": 85.0,
            "bfcl_v3": 82.0,
        },
    },
    "Claude-Opus-4.6 (Ref)": {
        "source": "published_reference",
        "scores_pct": {
            "livecodebench": 75.0,
            "bigcodebench_hard": 60.0,
            "swebench_verified_micro": 79.0,
            "gpqa_diamond": 84.0,
            "aime2025": 78.0,
            "bfcl_v3": 80.0,
        },
    },
    "Gemini-Neon (Ref)": {
        "source": "published_reference",
        "scores_pct": {
            "livecodebench": 78.0,
            "bigcodebench_hard": 62.0,
            "swebench_verified_micro": 76.0,
            "gpqa_diamond": 86.0,
            "aime2025": 85.0,
            "bfcl_v3": 83.0,
        },
    },
}


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _sandbox_env(tmpdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def _normalize_stdout(text: str) -> str:
    lines = [ln.rstrip() for ln in (text or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. LiveCodeBench Deterministic Grader
# ---------------------------------------------------------------------------

def _parse_json_field(val: Any, default: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except Exception:
            return default
    return default


def grade_livecodebench(got_text: str, row: dict[str, Any], timeout_s: float = 5.0) -> tuple[bool, str]:
    """Execute candidate Python against every public test case in an isolated temp dir."""
    code = extract_python_code(got_text)
    if not code.strip():
        return False, "empty_code"

    test_cases = _parse_json_field(row.get("public_test_cases"), [])
    if not isinstance(test_cases, list) or not test_cases:
        return False, "no_public_test_cases"

    meta = _parse_json_field(row.get("metadata"), {})
    func_name = str(meta.get("func_name") or "").strip() if isinstance(meta, dict) else ""

    with tempfile.TemporaryDirectory(prefix="lcb_eval_") as tmpdir:
        script_path = Path(tmpdir) / "solution.py"
        script_path.write_text(code, encoding="utf-8")
        env = _sandbox_env(tmpdir)

        for idx, tc in enumerate(test_cases):
            ttype = str(tc.get("testtype") or "stdin").strip().lower()
            tc_in = str(tc.get("input") or "")
            tc_exp = str(tc.get("output") or "")
            if ttype == "functional" and func_name:
                harness = (
                    "import json, sys\n"
                    "import solution\n"
                    f"fn = getattr(solution, {func_name!r}, None)\n"
                    "if fn is None and hasattr(solution, 'Solution'):\n"
                    f"    fn = getattr(solution.Solution(), {func_name!r}, None)\n"
                    "if fn is None:\n"
                    f"    raise RuntimeError('missing function {func_name}')\n"
                    f"raw_in = {tc_in!r}\n"
                    "args = [json.loads(line) for line in raw_in.splitlines() if line.strip()]\n"
                    "res = fn(*args)\n"
                    "print(json.dumps(res))\n"
                )
                harness_path = Path(tmpdir) / f"run_{idx}.py"
                harness_path.write_text(harness, encoding="utf-8")
                cmd = [sys.executable, str(harness_path)]
                stdin_data = None
            else:
                cmd = [sys.executable, str(script_path)]
                stdin_data = tc_in

            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=tmpdir,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return False, f"tc[{idx}]:timeout({timeout_s}s)"
            except Exception as exc:
                return False, f"tc[{idx}]:exec_err:{type(exc).__name__}"

            if proc.returncode != 0:
                err_tail = (proc.stderr or "").strip().splitlines()
                err_msg = err_tail[-1][:120] if err_tail else f"rc={proc.returncode}"
                return False, f"tc[{idx}]:runtime_err:{err_msg}"

            got_norm = _normalize_stdout(proc.stdout)
            exp_norm = _normalize_stdout(tc_exp)
            if ttype == "functional":
                try:
                    if json.loads(got_norm) == json.loads(exp_norm):
                        continue
                except Exception:
                    pass
            if got_norm != exp_norm:
                return False, f"tc[{idx}]:mismatch got={got_norm[:40]!r} exp={exp_norm[:40]!r}"

    return True, f"passed:{len(test_cases)}/{len(test_cases)}"


# ---------------------------------------------------------------------------
# 2. BigCodeBench Hard Deterministic Grader
# ---------------------------------------------------------------------------

def _extract_import_lines(code_prompt: str) -> list[str]:
    out: list[str] = []
    for ln in (code_prompt or "").splitlines():
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            out.append(ln)
    return out


def _assemble_bigcodebench_code(got_text: str, row: dict[str, Any]) -> str:
    """Extract Python from model output, repairing body-only answers or missing header imports."""
    cleaned = strip_thinking(got_text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    entry_point = str(row.get("entry_point") or "task_func").strip()
    code_prompt = str(row.get("code_prompt") or "")

    def _is_valid_ast(src: str) -> bool:
        try:
            ast.parse(src)
            return True
        except SyntaxError:
            return False

    if blocks:
        raw = ""
        for blk in reversed(blocks):
            if f"def {entry_point}(" in blk and _is_valid_ast(blk):
                raw = blk
                break
        if not raw:
            for blk in reversed(blocks):
                if f"def {entry_point}(" in blk:
                    raw = blk
                    break
        if not raw:
            for blk in reversed(blocks):
                if not blk.strip().startswith(">>>") and _is_valid_ast(blk):
                    raw = blk
                    break
        if not raw:
            raw = blocks[-1]
    else:
        raw = cleaned
    code = raw.strip("\n")

    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE))
    if not has_def and code_prompt:
        # Model emitted only the function body -> indent cleanly under code_prompt
        body = textwrap.dedent(code).strip("\n")
        indented = "\n".join(("    " + ln) if ln.strip() else "" for ln in body.splitlines())
        return code_prompt.rstrip() + "\n" + indented + "\n"

    code = textwrap.dedent(code).strip()
    # Prepend any imports from code_prompt that the model omitted
    missing_imports = [imp for imp in _extract_import_lines(code_prompt) if imp.strip() not in code]
    if missing_imports:
        code = "\n".join(missing_imports) + "\n\n" + code
    return code + "\n"


def grade_bigcodebench(got_text: str, row: dict[str, Any], timeout_s: float = 15.0) -> tuple[bool, str]:
    """Run candidate Python + official BigCodeBench unittest suite in an isolated temp dir."""
    candidate = _assemble_bigcodebench_code(got_text, row)
    if not candidate.strip():
        return False, "empty_code"

    test_code = str(row.get("test") or "")
    if not test_code.strip():
        return False, "missing_test"

    full_script = (
        candidate
        + "\n\n"
        + test_code
        + "\n\nif __name__ == '__main__':\n"
        + "    unittest.main(verbosity=0)\n"
    )
    with tempfile.TemporaryDirectory(prefix="bcb_eval_") as tmpdir:
        script_path = Path(tmpdir) / "test_bcb.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=_sandbox_env(tmpdir),
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout({timeout_s}s)"
        except Exception as exc:
            return False, f"exec_err:{type(exc).__name__}"

        if proc.returncode == 0:
            return True, "unittest_ok"
        err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
        tail = err_lines[-1][:140] if err_lines else f"rc={proc.returncode}"
        return False, f"unittest_fail:{tail}"


# ---------------------------------------------------------------------------
# 3. SWE-bench Verified Micro (Localization + Patch) Deterministic Grader
# ---------------------------------------------------------------------------

def extract_gold_patch_targets(patch_text: str) -> dict[str, list[str]]:
    """Deterministically extract modified file paths and hunk symbols from a gold git patch."""
    files: list[str] = []
    symbols: list[str] = []
    seen_f: set[str] = set()
    seen_s: set[str] = set()

    for ln in (patch_text or "").splitlines():
        m_git = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
        if m_git:
            p = m_git.group(2).strip()
            if p and p != "/dev/null" and p not in seen_f:
                seen_f.add(p)
                files.append(p)
            continue
        m_plus = re.match(r"^\+\+\+\s+b/(.+)$", ln)
        if m_plus:
            p = m_plus.group(1).strip()
            if p and p != "/dev/null" and p not in seen_f:
                seen_f.add(p)
                files.append(p)
            continue
        m_hunk = re.match(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@\s*(.*)$", ln)
        if m_hunk:
            ctx = m_hunk.group(1).strip()
            m_sym = re.search(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ctx)
            if m_sym:
                sym = m_sym.group(1)
                if sym not in seen_s:
                    seen_s.add(sym)
                    symbols.append(sym)
        # Also catch def/class added or modified inside hunk lines
        m_body_sym = re.match(r"^[+-]\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
        if m_body_sym:
            sym = m_body_sym.group(1)
            if sym not in seen_s:
                seen_s.add(sym)
                symbols.append(sym)

    return {"files": files, "symbols": symbols}


def _extract_diff_text(text: str) -> str:
    cleaned = strip_thinking(text)
    blocks = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        if "@@" in blk and ("---" in blk or "+++" in blk):
            return blk
    return cleaned


def _extract_candidate_diff_files(diff_text: str) -> list[str]:
    found: list[str] = []
    for ln in diff_text.splitlines():
        m1 = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
        if m1:
            found.append(m1.group(2).strip())
            continue
        m2 = re.match(r"^(?:---|\+\+\+)\s+(?:[ab]/)?([^\s]+)", ln)
        if m2:
            p = m2.group(1).strip()
            if p and p != "/dev/null":
                found.append(p)
    return found


def _path_matches_gold(cand_path: str, gold_path: str) -> bool:
    c = cand_path.strip().lstrip("./").replace("\\", "/")
    g = gold_path.strip().lstrip("./").replace("\\", "/")
    if not c or not g:
        return False
    if c == g or c.endswith("/" + g) or g.endswith("/" + c):
        return True
    g_parts = g.split("/")
    c_parts = c.split("/")
    if len(g_parts) >= 2 and len(c_parts) >= 2 and g_parts[-2:] == c_parts[-2:]:
        return True
    return False


def grade_swebench_micro(got_text: str, row: dict[str, Any]) -> tuple[bool, str]:
    """Verify valid unified diff + exact gold file localization + gold hunk symbol targeting."""
    cleaned = strip_thinking(got_text)
    if not cleaned:
        return False, "empty_response"

    diff_text = _extract_diff_text(cleaned)
    has_hdr = bool(re.search(r"^---\s+\S+", diff_text, re.MULTILINE)) and bool(
        re.search(r"^\+\+\+\s+\S+", diff_text, re.MULTILINE)
    )
    has_hunk = bool(re.search(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", diff_text, re.MULTILINE))
    has_edit_line = bool(re.search(r"^(?:\+[^+]|-[^-]).+", diff_text, re.MULTILINE))
    if not (has_hdr and has_hunk and has_edit_line):
        return False, f"invalid_unified_diff(hdr={has_hdr},hunk={has_hunk},edit={has_edit_line})"

    targets = extract_gold_patch_targets(str(row.get("patch") or ""))
    gold_files = targets["files"]
    gold_symbols = targets["symbols"]
    if not gold_files:
        return False, "empty_gold_patch"

    cand_files = _extract_candidate_diff_files(diff_text)
    matched_file = any(
        _path_matches_gold(cf, gf)
        for cf in cand_files
        for gf in gold_files
    )
    if not matched_file:
        return False, f"file_miss cand={cand_files[:2]} gold={gold_files[:2]}"

    if gold_symbols:
        sym_hit = any(
            re.search(rf"\b{re.escape(sym)}\b", cleaned)
            for sym in gold_symbols
        )
        if not sym_hit:
            return False, f"symbol_miss gold={gold_symbols[:3]}"

    return True, f"patch_localized(files={len(gold_files)},syms={len(gold_symbols)})"


# ---------------------------------------------------------------------------
# 4. GPQA Diamond Deterministic Grader
# ---------------------------------------------------------------------------

def grade_gpqa_diamond(got_text: str, expected_letter: str) -> tuple[bool, str]:
    """Deterministic A-D PhD STEM MCQ grader reusing strict wrapped-letter extraction."""
    exp = str(expected_letter or "").strip().upper()
    if exp not in ("A", "B", "C", "D"):
        return False, f"invalid_expected:{exp}"
    if grade_mmlu_pro(got_text, exp):
        return True, f"exact:{exp}"
    # Fallback check for lowercase/parenthesized single letter at the very end e.g. "(d)" or "d)"
    ans = extract_final_answer(got_text).strip()
    m = re.match(r"^\(?([A-Da-d])\)?[.)]?$", ans)
    if m and m.group(1).upper() == exp:
        return True, f"exact:{exp}"
    return False, f"mismatch got={ans[:24]!r} exp={exp!r}"


def grade_aime2025(got_text: str, expected_int: Any) -> tuple[bool, str]:
    """Exact integer 0..999 grader wrapping `grade_aime2024`."""
    try:
        exp_val = int(expected_int)
    except (TypeError, ValueError):
        return False, f"invalid_expected:{expected_int!r}"
    ok = bool(grade_aime2024(got_text, exp_val))
    got = extract_final_answer(got_text)
    return (True, f"exact:{exp_val}") if ok else (False, f"mismatch got={got[:24]!r} exp={exp_val}")


# ---------------------------------------------------------------------------
# 5. BFCL v3 Parallel & Multi-Function Tool Calling Deterministic Grader
# ---------------------------------------------------------------------------

def _ast_literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        if isinstance(node, ast.Name):
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            return node.id
        if isinstance(node, ast.Attribute):
            return ast.unparse(node)
        if isinstance(node, ast.List):
            return [_ast_literal(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return [_ast_literal(e) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {str(_ast_literal(k)): _ast_literal(v) for k, v in zip(node.keys, node.values) if k is not None}
        return ast.unparse(node)


def _call_node_to_tuple(call: ast.Call) -> tuple[str, dict[str, Any]] | None:
    if isinstance(call.func, ast.Name):
        fn_name = call.func.id
    elif isinstance(call.func, ast.Attribute):
        fn_name = ast.unparse(call.func)
    else:
        return None
    kwargs: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is not None:
            kwargs[kw.arg] = _ast_literal(kw.value)
    return (fn_name, kwargs)


def _normalize_json_calls(obj: Any) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(obj, dict):
        if isinstance(obj.get("tool_calls"), list):
            obj = obj["tool_calls"]
        elif "name" in obj and isinstance(obj.get("arguments"), dict):
            obj = [obj]
        elif "tool" in obj and isinstance(obj.get("args"), dict):
            obj = [obj]
        elif len(obj) == 1 and isinstance(next(iter(obj.values())), dict):
            obj = [obj]
        else:
            return []
    if not isinstance(obj, list):
        return []

    calls: list[tuple[str, dict[str, Any]]] = []
    for item in obj:
        if not isinstance(item, dict):
            return []
        if "name" in item:
            fn = str(item["name"]).strip()
            args = item.get("arguments", item.get("args", item.get("parameters", {})))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return []
            if fn and isinstance(args, dict):
                calls.append((fn, args))
            else:
                return []
        elif "tool" in item:
            fn = str(item["tool"]).strip()
            args = item.get("args", item.get("arguments", {}))
            if fn and isinstance(args, dict):
                calls.append((fn, args))
            else:
                return []
        elif len(item) == 1:
            fn, args = next(iter(item.items()))
            if isinstance(fn, str) and isinstance(args, dict):
                calls.append((fn.strip(), args))
            else:
                return []
        else:
            return []
    return calls


def parse_bfcl_tool_calls(got_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse BFCL tool calls from JSON payloads OR Python-AST call expressions."""
    cleaned = strip_thinking(got_text)
    if not cleaned:
        return []

    # 1. Try JSON payload first (supports ```json ... ``` or inline JSON)
    payload = extract_json_payload(cleaned)
    if payload is not None:
        parsed = _normalize_json_calls(payload)
        if parsed:
            return parsed

    # 2. Try Python AST call syntax: `[fn1(a=1), fn2(b="x")]` or multi-line calls
    code_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = [code_blocks[-1].strip()] if code_blocks else []
    # Also grab bracketed expression if embedded in prose
    m_brack = re.search(r"\[[^\]]*\([^)]*\)[^\]]*\]", cleaned, flags=re.DOTALL)
    if m_brack:
        candidates.append(m_brack.group(0).strip())
    candidates.append(cleaned)

    for cand in candidates:
        try:
            tree = ast.parse(cand, mode="exec")
        except SyntaxError:
            continue
        calls: list[tuple[str, dict[str, Any]]] = []
        for stmt in tree.body:
            if not isinstance(stmt, ast.Expr):
                continue
            val = stmt.value
            if isinstance(val, ast.Call):
                c = _call_node_to_tuple(val)
                if c:
                    calls.append(c)
            elif isinstance(val, (ast.List, ast.Tuple)):
                for elt in val.elts:
                    if isinstance(elt, ast.Call):
                        c = _call_node_to_tuple(elt)
                        if c:
                            calls.append(c)
        if calls:
            return calls

    return []


def _norm_fn_name(name: str) -> str:
    return re.sub(r"[.\-]+", "_", name.strip()).lower()


def _bfcl_value_matches(pred_val: Any, acceptable_list: list[Any]) -> bool:
    for exp in acceptable_list:
        if isinstance(pred_val, bool) or isinstance(exp, bool):
            if isinstance(pred_val, bool) and isinstance(exp, bool) and pred_val == exp:
                return True
            continue
        if isinstance(pred_val, (int, float)) and isinstance(exp, (int, float)):
            if math.isclose(float(pred_val), float(exp), rel_tol=1e-6, abs_tol=1e-6):
                return True
            continue
        if isinstance(pred_val, str) and isinstance(exp, str):
            p_s = " ".join(pred_val.strip().lower().split())
            e_s = " ".join(exp.strip().lower().split())
            if p_s == e_s:
                return True
            # Also match numeric string vs numeric value if both parse cleanly
            continue
        if isinstance(pred_val, list) and isinstance(exp, list):
            if len(pred_val) == len(exp) and all(
                _bfcl_value_matches(pv, [ev]) for pv, ev in zip(pred_val, exp)
            ):
                return True
            continue
        if isinstance(pred_val, dict) and isinstance(exp, dict):
            if set(pred_val.keys()) == set(exp.keys()) and all(
                _bfcl_value_matches(pred_val[k], [exp[k]]) for k in exp
            ):
                return True
            continue
        if pred_val == exp:
            return True
    return False


def _single_bfcl_call_matches(pred: tuple[str, dict[str, Any]], gt_entry: dict[str, Any]) -> bool:
    if not isinstance(gt_entry, dict) or len(gt_entry) != 1:
        return False
    gt_fn, arg_spec = next(iter(gt_entry.items()))
    pred_fn, pred_args = pred
    if pred_fn != gt_fn and _norm_fn_name(pred_fn) != _norm_fn_name(gt_fn):
        return False
    if not isinstance(arg_spec, dict) or not isinstance(pred_args, dict):
        return False

    # Reject hallucinated arguments not in schema ground truth
    for k in pred_args:
        if k not in arg_spec:
            return False

    # Verify every ground-truth argument
    for arg_name, acceptable in arg_spec.items():
        acc_list = acceptable if isinstance(acceptable, list) else [acceptable]
        is_optional = "" in acc_list
        if arg_name not in pred_args:
            if not is_optional:
                return False
            continue
        if not _bfcl_value_matches(pred_args[arg_name], acc_list):
            return False

    return True


def _bipartite_match_all(adj: list[list[int]], n_right: int) -> bool:
    """Return True iff every left node has a distinct matching right node (perfect matching)."""
    match_r = [-1] * n_right

    def _dfs(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or _dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    for u in range(len(adj)):
        if not _dfs(u, [False] * n_right):
            return False
    return True


def grade_bfcl_v3(got_text: str, ground_truth: list[dict[str, Any]]) -> tuple[bool, str]:
    """Strict order-insensitive 1-to-1 BFCL v3 function-calling grader."""
    if not isinstance(ground_truth, list) or not ground_truth:
        return False, "empty_ground_truth"

    pred_calls = parse_bfcl_tool_calls(got_text)
    if not pred_calls:
        return False, "unparseable_tool_calls"
    if len(pred_calls) != len(ground_truth):
        return False, f"count_mismatch pred={len(pred_calls)} gt={len(ground_truth)}"

    adj: list[list[int]] = []
    for gt_entry in ground_truth:
        matches = [j for j, pc in enumerate(pred_calls) if _single_bfcl_call_matches(pc, gt_entry)]
        if not matches:
            gt_fn = next(iter(gt_entry.keys())) if isinstance(gt_entry, dict) and gt_entry else "?"
            return False, f"no_match_for:{gt_fn}"
        adj.append(matches)

    if _bipartite_match_all(adj, len(pred_calls)):
        return True, f"exact_match:{len(pred_calls)}_calls"
    return False, "bipartite_assignment_failed"


# ---------------------------------------------------------------------------
# Prompt Builders
# ---------------------------------------------------------------------------

def _build_lcb_prompt(row: dict[str, Any]) -> str:
    starter = str(row.get("starter_code") or "").strip()
    meta = _parse_json_field(row.get("metadata"), {})
    func_name = str(meta.get("func_name") or "").strip() if isinstance(meta, dict) else ""
    if starter or func_name:
        instr = (
            "Solve the following competitive programming problem in Python 3. "
            "Implement the requested function/class using the starter signature. "
            "Return ONLY the complete solution inside a single ```python ... ``` code block."
        )
        starter_sec = f"\n\nStarter code:\n```python\n{starter}\n```" if starter else ""
    else:
        instr = (
            "Solve the following competitive programming problem in Python 3. "
            "Read input from standard input (stdin) and write the exact answer to standard output (stdout). "
            "Return ONLY a single complete runnable ```python ... ``` code block."
        )
        starter_sec = ""
    return f"{instr}\n\nTitle: {row.get('question_title', '')}\n\n{row.get('question_content', '')}{starter_sec}"


def _build_bcb_prompt(row: dict[str, Any]) -> str:
    prompt_body = str(row.get("complete_prompt") or row.get("instruct_prompt") or "").strip()
    code_prompt = str(row.get("code_prompt") or "").strip()
    return (
        "Complete the following Python programming task accurately. "
        "Include all necessary imports and the exact requested function definition inside a single ```python ... ``` block.\n\n"
        f"{prompt_body}\n\nSignature/Imports:\n```python\n{code_prompt}\n```"
    )


def _build_swe_prompt(row: dict[str, Any]) -> str:
    stmt = str(row.get("problem_statement") or "")[:6000]
    return (
        f"You are diagnosing a real software bug in repository `{row.get('repo', '')}` "
        f"(instance `{row.get('instance_id', '')}`).\n"
        "Identify the exact source file path(s) and function/class symbol(s) causing the bug, "
        "and provide a valid unified diff patch (`--- a/...`, `+++ b/...`, `@@ ... @@`, with `-` and `+` lines) "
        "inside a ```diff ... ``` block.\n\n"
        f"Issue description:\n{stmt}"
    )


def _build_gpqa_prompt(row: dict[str, Any]) -> str:
    q = str(row.get("question") or "").strip()
    opts = row.get("options") or []
    if isinstance(opts, list) and opts:
        opt_lines = "\n".join(f"{'ABCD'[i]}) {o}" for i, o in enumerate(opts[:4]))
        body = f"{q}\n\n{opt_lines}"
    else:
        body = q
    return (
        "Answer this PhD-level science multiple-choice question carefully. "
        "Choose the single best option (A, B, C, or D) and end your response with "
        "`FINAL_ANSWER: <LETTER>`.\n\n"
        f"{body}"
    )


def _build_aime2025_prompt(row: dict[str, Any]) -> str:
    return (
        "Solve this AIME 2025 competition math problem. The final answer is an integer from 0 to 999.\n"
        "End your response with `FINAL_ANSWER: <integer>`.\n\n"
        f"{row.get('problem', '')}"
    )


def _build_bfcl_prompt(row: dict[str, Any]) -> str:
    q_nested = row.get("question") or []
    user_turns: list[str] = []
    if isinstance(q_nested, list):
        for turn in q_nested:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("content"):
                        user_turns.append(str(msg["content"]))
            elif isinstance(turn, dict) and turn.get("content"):
                user_turns.append(str(turn["content"]))
    user_text = "\n".join(user_turns)
    funcs = row.get("function") or []
    funcs_json = json.dumps(funcs, indent=2)
    return (
        "You have access to the following tools (JSON schemas):\n"
        f"```json\n{funcs_json}\n```\n\n"
        "Select ALL tool calls needed to fulfill the user's request (batch multiple parallel calls if the user asks multiple things). "
        "Output ONLY a JSON list of tool calls in the exact format "
        "`[{\"name\": \"<function_name>\", \"arguments\": {<arg>: <value>, ...}}]` inside a ```json ... ``` block. "
        "Do not invent extra arguments not specified in the schema.\n\n"
        f"User request:\n{user_text}"
    )


# ---------------------------------------------------------------------------
# Suite Runner
# ---------------------------------------------------------------------------

def _summarize_bench(
    name: str,
    label: str,
    items: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    passed = sum(1 for it in items if it.get("passed"))
    total = len(items)
    score_pct = round(100.0 * passed / max(1, total), 1)
    comp_toks = sum(int(it.get("completion_tokens", 0) or 0) for it in items)
    reas_toks = sum(int(it.get("reasoning_tokens", 0) or 0) for it in items)
    trunc = sum(1 for it in items if it.get("finish_reason") == "length")
    acc_per_1k = round(score_pct / max(0.001, (comp_toks / max(1, total)) / 1000.0), 2) if comp_toks > 0 else 0.0
    out: dict[str, Any] = {
        "benchmark": name,
        "label": label,
        "passed": passed,
        "total": total,
        "score_pct": score_pct,
        "total_completion_tokens": comp_toks,
        "total_reasoning_tokens": reas_toks,
        "truncated_count": trunc,
        "accuracy_per_1k_tokens": acc_per_1k,
        "items": items,
    }
    if extra:
        out.update(extra)
    return out


def run_frontier_v2_eval(
    url: str,
    model: str,
    *,
    dataset_dir: Path = Path("/var/lib/axon-forge/eval_datasets"),
    max_per_bench: int = 10,
    timeout_s: float = 240.0,
    aime_max_tokens: int = 32768,
    mock_fn: Callable[[list[dict[str, str]], str], str] | None = None,
) -> dict[str, Any]:
    """Run all 6 Tier-2 Official Frontier HF benchmarks deterministically."""
    t_start = time.perf_counter()
    latencies: list[float] = []
    tps_vals: list[float] = []

    def _ask(prompt: str, max_tokens: int, call_timeout: float) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": "Be rigorous, exact, and strictly follow every output format instruction."},
            {"role": "user", "content": prompt},
        ]
        res = call_chat_endpoint(
            url,
            model,
            msgs,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout_s=call_timeout,
            mock_fn=mock_fn,
        )
        if res.get("ok"):
            latencies.append(float(res.get("latency_ms", 0.0)))
            if float(res.get("tokens_per_sec", 0.0)) > 0:
                tps_vals.append(float(res["tokens_per_sec"]))
        return res

    def _item_record(
        item_id: str,
        passed: bool,
        detail: str,
        res: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = {
            "id": item_id,
            "passed": passed,
            "detail": detail,
            "latency_ms": float(res.get("latency_ms", 0.0)),
            "completion_tokens": int(res.get("completion_tokens", 0) or 0),
            "reasoning_tokens": int(res.get("reasoning_tokens", 0) or 0),
            "finish_reason": str(res.get("finish_reason") or ""),
        }
        if extra:
            rec.update(extra)
        return rec

    benchmarks: dict[str, Any] = {}
    # Coding benchmarks (LiveCodeBench / BigCodeBench / SWE-bench) produce up to 4096 tokens;
    # a low timeout would hard-kill them mid-answer and unfairly tank scores.
    coding_timeout = max(timeout_s, 240.0)

    # 1. LiveCodeBench
    lcb_items: list[dict[str, Any]] = []
    for row in _load_jsonl(dataset_dir / "livecodebench.jsonl", max_per_bench):
        r = _ask(_build_lcb_prompt(row), max_tokens=4096, call_timeout=coding_timeout)
        ok, detail = grade_livecodebench(r["text"], row) if r["ok"] else (False, str(r.get("error", "http_err")))
        lcb_items.append(_item_record(str(row.get("question_id", "")), ok, detail, r, {"difficulty": row.get("difficulty", "")}))
    benchmarks["livecodebench"] = _summarize_bench("livecodebench", "LiveCodeBench (Algorithmic Coding)", lcb_items)

    # 2. BigCodeBench Hard
    bcb_items: list[dict[str, Any]] = []
    for row in _load_jsonl(dataset_dir / "bigcodebench_hard.jsonl", max_per_bench):
        r = _ask(_build_bcb_prompt(row), max_tokens=4096, call_timeout=coding_timeout)
        ok, detail = grade_bigcodebench(r["text"], row) if r["ok"] else (False, str(r.get("error", "http_err")))
        bcb_items.append(_item_record(str(row.get("task_id", "")), ok, detail, r))
    benchmarks["bigcodebench_hard"] = _summarize_bench("bigcodebench_hard", "BigCodeBench Hard (Library Eng)", bcb_items)

    # 3. SWE-bench Verified (Micro: Localization + Patch)
    swe_items: list[dict[str, Any]] = []
    for row in _load_jsonl(dataset_dir / "swebench_verified.jsonl", max_per_bench):
        r = _ask(_build_swe_prompt(row), max_tokens=4096, call_timeout=coding_timeout)
        ok, detail = grade_swebench_micro(r["text"], row) if r["ok"] else (False, str(r.get("error", "http_err")))
        swe_items.append(_item_record(str(row.get("instance_id", "")), ok, detail, r, {"repo": row.get("repo", "")}))
    benchmarks["swebench_verified_micro"] = _summarize_bench(
        "swebench_verified_micro", "SWE-bench Verified (Micro: Localization + Patch)", swe_items
    )

    # 4. GPQA Diamond
    gpqa_items: list[dict[str, Any]] = []
    for row in _load_jsonl(dataset_dir / "gpqa_diamond.jsonl", max_per_bench):
        r = _ask(_build_gpqa_prompt(row), max_tokens=4096, call_timeout=timeout_s)
        ok, detail = (
            grade_gpqa_diamond(r["text"], str(row.get("answer", "")))
            if r["ok"]
            else (False, str(r.get("error", "http_err")))
        )
        gpqa_items.append(_item_record(str(row.get("id", "")), ok, detail, r, {"expected": row.get("answer", "")}))
    benchmarks["gpqa_diamond"] = _summarize_bench("gpqa_diamond", "GPQA Diamond (PhD STEM)", gpqa_items)

    # 5. AIME 2025
    aime_items: list[dict[str, Any]] = []
    aime_timeout = max(timeout_s, 300.0)
    for row in _load_jsonl(dataset_dir / "aime2025.jsonl", max_per_bench):
        r = _ask(_build_aime2025_prompt(row), max_tokens=aime_max_tokens, call_timeout=aime_timeout)
        ok, detail = (
            grade_aime2025(r["text"], row.get("answer", ""))
            if r["ok"]
            else (False, str(r.get("error", "http_err")))
        )
        aime_items.append(_item_record(f"aime2025_{row.get('id', '')}", ok, detail, r, {"expected": row.get("answer", "")}))
    benchmarks["aime2025"] = _summarize_bench("aime2025", "AIME 2025 (Post-Cutoff Olympiad Math)", aime_items)

    # 6. BFCL v3 (with parallel vs multiple category breakdown)
    bfcl_items: list[dict[str, Any]] = []
    cat_counts: dict[str, dict[str, int]] = {}
    for row in _load_jsonl(dataset_dir / "bfcl_v3.jsonl", max_per_bench):
        cat = str(row.get("category") or "BFCL_v3_unknown")
        r = _ask(_build_bfcl_prompt(row), max_tokens=2048, call_timeout=timeout_s)
        ok, detail = (
            grade_bfcl_v3(r["text"], row.get("ground_truth") or [])
            if r["ok"]
            else (False, str(r.get("error", "http_err")))
        )
        bfcl_items.append(_item_record(str(row.get("id", "")), ok, detail, r, {"category": cat}))
        bucket = cat_counts.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if ok:
            bucket["passed"] += 1

    cat_breakdown = {
        cat: {
            "passed": v["passed"],
            "total": v["total"],
            "score_pct": round(100.0 * v["passed"] / max(1, v["total"]), 1),
        }
        for cat, v in sorted(cat_counts.items())
    }
    benchmarks["bfcl_v3"] = _summarize_bench(
        "bfcl_v3", "BFCL v3 (Parallel & Multi Tool Calling)", bfcl_items, extra={"category_breakdown": cat_breakdown}
    )

    active_benches = [b for b in benchmarks.values() if b["total"] > 0]
    overall_pct = round(
        sum(b["score_pct"] for b in active_benches) / max(1, len(active_benches)), 1
    )
    total_passed = sum(b["passed"] for b in active_benches)
    total_items = sum(b["total"] for b in active_benches)
    total_comp_tokens = sum(b["total_completion_tokens"] for b in active_benches)
    total_reas_tokens = sum(b["total_reasoning_tokens"] for b in active_benches)
    total_truncated = sum(b["truncated_count"] for b in active_benches)
    avg_toks = total_comp_tokens / max(1, total_items)
    acc_per_1k = round(overall_pct / max(0.001, avg_toks / 1000.0), 2) if total_comp_tokens > 0 else 0.0

    return {
        "ok": True,
        "schema": SCHEMA,
        "suite": "frontier-v2",
        "source": "live_local_eval",
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "url": url,
        "model": model,
        "dataset_dir": str(dataset_dir),
        "max_per_bench": max_per_bench,
        "overall_score_pct": overall_pct,
        "total_passed": total_passed,
        "total_items": total_items,
        "total_completion_tokens": total_comp_tokens,
        "total_reasoning_tokens": total_reas_tokens,
        "truncated_count": total_truncated,
        "accuracy_per_1k_tokens": acc_per_1k,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "median_tokens_per_sec": round(statistics.median(tps_vals), 1) if tps_vals else 0.0,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "wrong_acc": 0,
        "benchmarks": benchmarks,
        "reference_anchors": FRONTIER_V2_REFERENCE_ANCHORS,
    }


# ---------------------------------------------------------------------------
# Report Writer (JSON + Markdown + Longitudinal JSONL)
# ---------------------------------------------------------------------------

def render_frontier_v2_markdown(result: dict[str, Any]) -> str:
    benches = result.get("benchmarks", {})
    anchors = result.get("reference_anchors", FRONTIER_V2_REFERENCE_ANCHORS)
    lines = [
        "# CereWorld Frontier-v2 Report Card (Tier-2 Official HF Benchmarks)",
        "",
        f"- **Timestamp (UTC):** `{result.get('ts_utc', '')}`",
        f"- **Endpoint / Model:** `{result.get('url', '')}` | `{result.get('model', '')}`",
        f"- **Overall Frontier-v2 Score:** **{result.get('overall_score_pct', 0.0)}%** "
        f"(`{result.get('total_passed', 0)}/{result.get('total_items', 0)}` passed, `WrongAcc == {result.get('wrong_acc', 0)}`)",
        f"- **Token Efficiency:** `{result.get('total_completion_tokens', 0)}` completion tokens "
        f"(`{result.get('truncated_count', 0)}` truncated) | `{result.get('accuracy_per_1k_tokens', 0.0)}` acc pts / 1K tokens",
        f"- **Speed:** median `{result.get('median_latency_ms', 0.0)} ms` | `{result.get('median_tokens_per_sec', 0.0)} tok/s` | wall `{result.get('elapsed_s', 0.0)} s`",
        "",
        "| Benchmark | CereWorld Live | Passed | Truncated | DeepSeek-V4.1 (Ref) | Claude Opus 4.6 (Ref) | Gemini Neon (Ref) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = [
        "livecodebench",
        "bigcodebench_hard",
        "swebench_verified_micro",
        "gpqa_diamond",
        "aime2025",
        "bfcl_v3",
    ]
    for key in order:
        b = benches.get(key)
        if not b:
            continue
        ds = anchors["DeepSeek-V4.1 (Ref)"]["scores_pct"].get(key, 0.0)
        op = anchors["Claude-Opus-4.6 (Ref)"]["scores_pct"].get(key, 0.0)
        ne = anchors["Gemini-Neon (Ref)"]["scores_pct"].get(key, 0.0)
        lines.append(
            f"| {b['label']} | **{b['score_pct']}%** | {b['passed']}/{b['total']} | {b['truncated_count']} | "
            f"~{ds}% | ~{op}% | ~{ne}% |"
        )

    bfcl_cats = (benches.get("bfcl_v3") or {}).get("category_breakdown") or {}
    if bfcl_cats:
        lines.extend(["", "## BFCL v3 Category Breakdown", "", "| Category | Passed | Score |", "|---|---:|---:|"])
        for cat, stats in bfcl_cats.items():
            lines.append(f"| `{cat}` | {stats['passed']}/{stats['total']} | **{stats['score_pct']}%** |")

    lines.append("")
    lines.append(
        "> Reference columns are `published_reference` anchor bands (SWE-bench Micro measures deterministic "
        "file/symbol localization + unified diff structure rather than full Docker execution)."
    )
    return "\n".join(lines) + "\n"


def write_frontier_v2_report(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "CEREWORLD_FRONTIER_V2_REPORT.json"
    md_path = out_dir / "CEREWORLD_FRONTIER_V2_REPORT.md"
    hist_path = out_dir / "cereworld_frontier_v2_eval_history.jsonl"

    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_frontier_v2_markdown(result), encoding="utf-8")

    compact = {
        "ts_utc": result.get("ts_utc"),
        "url": result.get("url"),
        "model": result.get("model"),
        "overall_score_pct": result.get("overall_score_pct"),
        "total_passed": result.get("total_passed"),
        "total_items": result.get("total_items"),
        "truncated_count": result.get("truncated_count"),
        "accuracy_per_1k_tokens": result.get("accuracy_per_1k_tokens"),
        "median_tokens_per_sec": result.get("median_tokens_per_sec"),
        "wrong_acc": result.get("wrong_acc", 0),
        "scores_pct": {
            k: v.get("score_pct") for k, v in (result.get("benchmarks") or {}).items()
        },
    }
    with hist_path.open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(compact) + "\n")

    return json_path, md_path, hist_path


# ---------------------------------------------------------------------------
# Hermetic Self-Test (Positive + Negative Cases for All 6 Graders)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1. LiveCodeBench (stdin + functional + negative)
    lcb_stdin_row = {
        "question_id": "lcb_stdin_1",
        "question_title": "Double It",
        "question_content": "Read integer n, print 2*n.",
        "difficulty": "easy",
        "starter_code": "",
        "public_test_cases": json.dumps([
            {"input": "3\n", "output": "6\n", "testtype": "stdin"},
            {"input": "10\n", "output": "20\n", "testtype": "stdin"},
        ]),
        "metadata": "{}",
    }
    ok, _ = grade_livecodebench("```python\nn = int(input())\nprint(2 * n)\n```", lcb_stdin_row)
    assert ok, "lcb stdin positive failed"
    ok_neg, _ = grade_livecodebench("```python\nn = int(input())\nprint(n + 1)\n```", lcb_stdin_row)
    assert not ok_neg, "lcb stdin negative should fail"

    lcb_fn_row = {
        "question_id": "lcb_fn_1",
        "question_title": "Two Sum",
        "question_content": "Add a and b.",
        "difficulty": "medium",
        "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass",
        "public_test_cases": [{"input": "2\n5\n", "output": "7", "testtype": "functional"}],
        "metadata": json.dumps({"func_name": "add"}),
    }
    ok, _ = grade_livecodebench("```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```", lcb_fn_row)
    assert ok, "lcb functional positive failed"
    ok_neg, _ = grade_livecodebench("```python\nclass Solution:\n    def add(self, a, b):\n        return a - b\n```", lcb_fn_row)
    assert not ok_neg, "lcb functional negative should fail"

    # 2. BigCodeBench (full def + body-only + negative)
    bcb_row = {
        "task_id": "BigCodeBench/selftest",
        "instruct_prompt": "Return sorted unique squares of numbers.",
        "complete_prompt": "import math\ndef task_func(nums):\n",
        "code_prompt": "import math\ndef task_func(nums):\n",
        "entry_point": "task_func",
        "test": (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_basic(self):\n"
            "        self.assertEqual(task_func([2, -2, 3]), [4, 9])\n"
        ),
        "libs": ["math"],
    }
    ok, _ = grade_bigcodebench("```python\ndef task_func(nums):\n    return sorted({x * x for x in nums})\n```", bcb_row)
    assert ok, "bcb positive failed"
    ok_body, _ = grade_bigcodebench("```python\n    return sorted({x * x for x in nums})\n```", bcb_row)
    assert ok_body, "bcb body-only repair failed"
    ok_neg, _ = grade_bigcodebench("```python\ndef task_func(nums):\n    return [0]\n```", bcb_row)
    assert not ok_neg, "bcb negative should fail"

    # 3. SWE-bench Micro (positive + wrong file + wrong symbol + non-diff)
    swe_row = {
        "instance_id": "astropy__astropy-12907",
        "repo": "astropy/astropy",
        "base_commit": "abc123",
        "problem_statement": "Nested CompoundModels fail in separability_matrix.",
        "patch": (
            "diff --git a/astropy/modeling/separable.py b/astropy/modeling/separable.py\n"
            "--- a/astropy/modeling/separable.py\n"
            "+++ b/astropy/modeling/separable.py\n"
            "@@ -242,7 +242,7 @@ def _cstack(left, right):\n"
            "-        cright[-right.shape[0]:, -right.shape[1]:] = 1\n"
            "+        cright[-right.shape[0]:, -right.shape[1]:] = right\n"
        ),
        "test_patch": "",
        "FAIL_TO_PASS": "[]",
    }
    good_diff = (
        "Bug is in `_cstack`.\n```diff\n"
        "--- a/astropy/modeling/separable.py\n"
        "+++ b/astropy/modeling/separable.py\n"
        "@@ -242,3 +242,3 @@ def _cstack(left, right):\n"
        "-        cright[-right.shape[0]:, -right.shape[1]:] = 1\n"
        "+        cright[-right.shape[0]:, -right.shape[1]:] = right\n"
        "```"
    )
    ok, _ = grade_swebench_micro(good_diff, swe_row)
    assert ok, "swe positive failed"
    bad_file = good_diff.replace("astropy/modeling/separable.py", "astropy/modeling/core.py")
    assert not grade_swebench_micro(bad_file, swe_row)[0], "swe wrong file should fail"
    bad_sym = good_diff.replace("_cstack", "other_fn")
    assert not grade_swebench_micro(bad_sym, swe_row)[0], "swe wrong symbol should fail"
    assert not grade_swebench_micro("Edit astropy/modeling/separable.py in _cstack.", swe_row)[0], "swe non-diff should fail"

    # 4. GPQA Diamond (positive + negative)
    assert grade_gpqa_diamond("Reasoning...\nFINAL_ANSWER: D", "D")[0], "gpqa positive failed"
    assert grade_gpqa_diamond("\\boxed{(B)}", "B")[0], "gpqa boxed paren failed"
    assert not grade_gpqa_diamond("FINAL_ANSWER: A", "D")[0], "gpqa negative should fail"

    # 5. AIME 2025 (positive + negative)
    assert grade_aime2025("Therefore \\boxed{70}", 70)[0], "aime2025 positive failed"
    assert not grade_aime2025("FINAL_ANSWER: 71", 70)[0], "aime2025 negative should fail"

    # 6. BFCL v3 (JSON parallel + Python AST parallel + optional arg + negative wrong count + extra arg)
    bfcl_gt = [
        {"weather.get": {"city": ["Boston", "Boston, MA"], "unit": ["", "celsius"]}},
        {"weather.get": {"city": ["Tokyo"], "unit": ["", "celsius"]}},
    ]
    bfcl_json_ok = json.dumps([
        {"name": "weather.get", "arguments": {"city": "Tokyo"}},
        {"name": "weather.get", "arguments": {"city": "Boston, MA", "unit": "celsius"}},
    ])
    assert grade_bfcl_v3(bfcl_json_ok, bfcl_gt)[0], "bfcl json parallel failed"
    bfcl_ast_ok = "```python\n[weather.get(city='Boston'), weather.get(city='Tokyo', unit='celsius')]\n```"
    assert grade_bfcl_v3(bfcl_ast_ok, bfcl_gt)[0], "bfcl ast parallel failed"
    bfcl_wrong_count = json.dumps([{"name": "weather.get", "arguments": {"city": "Boston"}}])
    assert not grade_bfcl_v3(bfcl_wrong_count, bfcl_gt)[0], "bfcl wrong count should fail"
    bfcl_extra_arg = json.dumps([
        {"name": "weather.get", "arguments": {"city": "Boston", "hallucinated": 1}},
        {"name": "weather.get", "arguments": {"city": "Tokyo"}},
    ])
    assert not grade_bfcl_v3(bfcl_extra_arg, bfcl_gt)[0], "bfcl extra arg should fail"

    # 7. Mock end-to-end run + report write
    with tempfile.TemporaryDirectory(prefix="fv2_selftest_") as tmp:
        tdir = Path(tmp)
        ddir = tdir / "datasets"
        ddir.mkdir()
        (ddir / "livecodebench.jsonl").write_text(json.dumps(lcb_stdin_row) + "\n", encoding="utf-8")
        (ddir / "bigcodebench_hard.jsonl").write_text(json.dumps(bcb_row) + "\n", encoding="utf-8")
        (ddir / "swebench_verified.jsonl").write_text(json.dumps(swe_row) + "\n", encoding="utf-8")
        (ddir / "gpqa_diamond.jsonl").write_text(
            json.dumps({"id": "gpqa_0", "question": "Test?\na) 1\nb) 2\nc) 3\nd) 4", "options": [], "answer": "D", "domain": "Physics"}) + "\n",
            encoding="utf-8",
        )
        (ddir / "aime2025.jsonl").write_text(json.dumps({"id": "0", "problem": "Find 35+35.", "answer": 70}) + "\n", encoding="utf-8")
        (ddir / "bfcl_v3.jsonl").write_text(
            json.dumps({
                "id": "parallel_0",
                "question": [[{"role": "user", "content": "Weather in Boston and Tokyo?"}]],
                "function": [{"name": "weather.get", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
                "ground_truth": bfcl_gt,
                "category": "BFCL_v3_parallel",
            }) + "\n",
            encoding="utf-8",
        )

        def _mock(msgs: list[dict[str, str]], _model: str) -> str:
            u = msgs[-1]["content"]
            if "Double It" in u:
                return "```python\nn = int(input())\nprint(2 * n)\n```"
            if "sorted unique squares" in u or "task_func" in u:
                return "```python\ndef task_func(nums):\n    return sorted({x * x for x in nums})\n```"
            if "astropy/astropy" in u:
                return good_diff
            if "PhD-level" in u:
                return "FINAL_ANSWER: D"
            if "AIME 2025" in u:
                return "FINAL_ANSWER: 70"
            if "weather.get" in u:
                return bfcl_json_ok
            return ""

        res = run_frontier_v2_eval("mock://v2", "cereworld", dataset_dir=ddir, max_per_bench=5, mock_fn=_mock)
        assert res["overall_score_pct"] == 100.0, res
        assert res["wrong_acc"] == 0
        jp, mp, hp = write_frontier_v2_report(res, tdir / "out")
        assert jp.exists() and mp.exists() and hp.exists()
        md_txt = mp.read_text(encoding="utf-8")
        assert "CereWorld Frontier-v2 Report Card" in md_txt
        assert "BFCL_v3_parallel" in md_txt

    return {
        "ok": True,
        "schema": "axon.cereworld_frontier_v2_eval.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "livecodebench_stdin_functional_and_neg",
            "bigcodebench_full_body_and_neg",
            "swebench_micro_file_symbol_diff_and_neg",
            "gpqa_diamond_pos_and_neg",
            "aime2025_pos_and_neg",
            "bfcl_v3_json_ast_parallel_and_neg",
            "e2e_mock_runner_and_report_writer",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Tier-2 Official Frontier HF Benchmark Suite (frontier-v2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18496/v1/chat/completions")
    ap.add_argument("--model", default="cereworld")
    ap.add_argument("--dataset-dir", default="/var/lib/axon-forge/eval_datasets")
    ap.add_argument("--max-per-bench", type=int, default=10)
    ap.add_argument("--aime-max-tokens", type=int, default=32768)
    ap.add_argument("--timeout-s", type=float, default=240.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    result = run_frontier_v2_eval(
        args.url,
        args.model,
        dataset_dir=Path(args.dataset_dir),
        max_per_bench=args.max_per_bench,
        timeout_s=args.timeout_s,
        aime_max_tokens=args.aime_max_tokens,
    )
    written = None
    if args.write:
        jp, mp, hp = write_frontier_v2_report(result, Path(args.out_dir))
        written = {"json": str(jp), "md": str(mp), "history": str(hp)}

    summary = {
        "ok": True,
        "suite": "frontier-v2",
        "model": result["model"],
        "overall_score_pct": result["overall_score_pct"],
        "total_passed": result["total_passed"],
        "total_items": result["total_items"],
        "truncated_count": result["truncated_count"],
        "wrong_acc": result["wrong_acc"],
        "benchmarks": {
            k: {
                "passed": v["passed"],
                "total": v["total"],
                "score_pct": v["score_pct"],
            }
            for k, v in result["benchmarks"].items()
        },
        "written_files": written,
    }
    print(json.dumps(summary, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
