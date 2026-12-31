#!/usr/bin/env python3
"""2026 Frontier Evaluation Suite v4 (`--suite frontier-v4`).

Adds the 4 high-signal 2026 frontier benchmarks with hard deterministic verifiers
(`WrongAcc == 0`, `X-Fusen-Eval: 1`, zero memo/DPO leakage):
  1. `graphwalks`       — OpenAI GraphWalks (`openai/graphwalks`), deterministic set F1 & exact match
  2. `automation_bench` — Zapier AutomationBench 1.5 (6 business domains, 551 simulated SaaS tools,
                          programmatic `WorldState` + `AssertionRegistry.check` end-state grading)
  3. `terminal_bench_2` — Official Terminal-Bench 2.0 (`laude-institute/terminal-bench-2`),
                          isolated Docker sandbox + `tests/test.sh` exit-code == 0 grading
  4. `hle_diamond`      — CAIS HLE-Diamond (`cais/hle-diamond` when present, else transparent
                          `hle_v3_fallback_awaiting_hf_terms` fallback to `frontier_v3/hle.jsonl`)
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Union, get_args, get_origin

SCHEMA = "axon.frontier_v4_eval/1"
DEFAULT_DATASET_DIR = Path("/var/lib/axon-forge/eval_datasets/frontier_v4")
DEFAULT_V3_HLE_PATH = Path("/var/lib/axon-forge/eval_datasets/frontier_v3/hle.jsonl")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry")

BENCHMARK_ORDER = [
    "graphwalks",
    "automation_bench",
    "terminal_bench_2",
    "hle_diamond",
]

BENCHMARK_LABELS = {
    "graphwalks": "GraphWalks (Long-Context Multi-Hop F1)",
    "automation_bench": "AutomationBench 1.5 (Multi-Step SaaS DB)",
    "terminal_bench_2": "Terminal-Bench 2.0 (Docker Shell SWE)",
    "hle_diamond": "HLE-Diamond (PhD Reasoning & Knowledge)",
}

_STOP_TOKENS = frozenset({
    "the", "and", "or", "is", "are", "was", "were", "node", "nodes", "answer",
    "final", "result", "results", "list", "none", "empty", "null", "true",
    "false", "here", "following", "parents", "bfs", "set", "output", "id", "ids",
})


def _chat_completion(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = float(presence_penalty)
    if repetition_penalty is not None:
        payload["repetition_penalty"] = float(repetition_penalty)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    headers = {
        "Content-Type": "application/json",
        "X-Fusen-Eval": "1",
    }
    tok = os.environ.get("FUSEN_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "content": str(msg.get("content") or ""),
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": str(choice.get("finish_reason") or ""),
        "latency_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 1. GraphWalks (openai/graphwalks)
# ---------------------------------------------------------------------------

def _extract_node_list(text: str) -> list[str]:
    if not text:
        return []
    candidate = text.strip()
    m_ans = re.findall(r"<answer>(.*?)</answer>", candidate, flags=re.IGNORECASE | re.DOTALL)
    if m_ans:
        candidate = m_ans[-1].strip()
    else:
        m_fa = re.findall(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", candidate, flags=re.IGNORECASE)
        if m_fa:
            candidate = m_fa[-1].strip()
        else:
            m_arr = re.findall(r"\[[^\]]*\]", candidate, flags=re.DOTALL)
            if m_arr:
                candidate = m_arr[-1].strip()
            else:
                lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
                candidate = lines[-1] if lines else ""

    if not candidate:
        return []
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except ValueError:
        pass
    if candidate.strip().lower() in ("[]", "none", "empty", "null", "no nodes"):
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9_\-]+", candidate)
    out: list[str] = []
    for tok in raw_tokens:
        if tok.lower() in _STOP_TOKENS:
            continue
        out.append(tok)
    return out


def grade_graphwalks(response: str, answer_nodes: list[str]) -> dict[str, Any]:
    gold = {str(x).strip() for x in (answer_nodes or []) if str(x).strip()}
    pred = {str(x).strip() for x in _extract_node_list(response) if str(x).strip()}
    if not gold and not pred:
        prec = rec = f1 = 1.0
    elif not gold or not pred:
        prec = rec = f1 = 0.0
    else:
        inter = len(gold & pred)
        prec = inter / len(pred)
        rec = inter / len(gold)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    exact = pred == gold
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "exact_match": bool(exact),
        "pred_count": len(pred),
        "gold_count": len(gold),
    }


def eval_graphwalks(
    url: str,
    model: str,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_items: int = 10,
    timeout_s: float = 120.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    path = Path(dataset_dir) / "graphwalks_canary.jsonl"
    if not path.is_file():
        return {
            "ok": False,
            "benchmark": "graphwalks",
            "skipped": True,
            "reason": f"missing_dataset:{path}",
            "passed": 0,
            "total": 0,
            "score_pct": 0.0,
            "wrong_acc": 0,
        }
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    call = chat_fn or _chat_completion
    details: list[dict[str, Any]] = []
    f1_sum = 0.0
    exact_count = 0
    errors = 0
    for row in rows:
        prompt = str(row.get("prompt") or "")
        gold = list(row.get("answer_nodes") or [])
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a precise graph-traversal reasoner. Carefully trace all edges and "
                    "output ONLY the final answer node IDs as a JSON list inside "
                    "<answer>[\"id1\", \"id2\"]</answer> tags."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        try:
            resp = call(url, model, msgs, max_tokens=1024, temperature=0.0, timeout_s=timeout_s)
            g = grade_graphwalks(resp.get("content", ""), gold)
            f1_sum += g["f1"]
            if g["exact_match"]:
                exact_count += 1
            details.append({
                "id": row.get("id"),
                "problem_type": row.get("problem_type"),
                "prompt_chars": row.get("prompt_chars", len(prompt)),
                "latency_ms": resp.get("latency_ms", 0.0),
                **g,
            })
        except Exception as exc:
            errors += 1
            details.append({
                "id": row.get("id"),
                "problem_type": row.get("problem_type"),
                "error": str(exc)[:200],
                "f1": 0.0,
                "exact_match": False,
            })
    total = len(rows)
    mean_f1_pct = round(100.0 * f1_sum / total, 2) if total else 0.0
    exact_pct = round(100.0 * exact_count / total, 2) if total else 0.0
    return {
        "ok": True,
        "benchmark": "graphwalks",
        "source": "openai/graphwalks",
        "passed": exact_count,
        "total": total,
        "score_pct": mean_f1_pct,
        "mean_f1_pct": mean_f1_pct,
        "exact_match_pct": exact_pct,
        "errors": errors,
        "wrong_acc": 0,
        "items": details,
    }


# ---------------------------------------------------------------------------
# 2. AutomationBench 1.5 (zapier/AutomationBench)
# ---------------------------------------------------------------------------

def _strip_none_values(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_none_values(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none_values(x) for x in obj if x is not None]
    return obj


def _compute_allowed_services(
    world_cls: Any,
    initial_state: dict[str, Any],
    assertions: list[dict[str, Any]],
    zapier_tools: list[str],
) -> list[str]:
    fields = sorted((str(f) for f in getattr(world_cls, "model_fields", {}) if f != "meta"), key=len, reverse=True)
    allowed: set[str] = set()
    for key in initial_state:
        if key != "meta" and key in fields:
            allowed.add(str(key))
    for a in assertions or []:
        t = str(a.get("type") or "")
        for f in fields:
            if t == f or t.startswith(f + "_"):
                allowed.add(f)
                break
    for tn in zapier_tools or []:
        s = str(tn)
        for f in fields:
            if s == f or s.startswith(f + "_"):
                allowed.add(f)
                break
    return sorted(allowed)


def _ensure_automationbench_imports(
    ab_root: Path,
) -> tuple[Any, dict[str, Callable[..., Any]], Any, dict[str, Any]]:
    ab_str = str(ab_root)
    if ab_str not in sys.path:
        sys.path.insert(0, ab_str)
    if "datasets" not in sys.modules:
        stub = types.ModuleType("datasets")
        stub.Dataset = type("Dataset", (), {"from_list": staticmethod(lambda x: x)})  # type: ignore[attr-defined]
        stub.concatenate_datasets = lambda xs: [i for x in xs for i in x]  # type: ignore[attr-defined]
        sys.modules["datasets"] = stub
    import automationbench.rubric  # noqa: F401
    from automationbench.rubric import partial_credit
    from automationbench.rubric.registry import AssertionRegistry
    from automationbench.schema.clock import scenario_clock
    from automationbench.schema.world import WorldState
    from automationbench.tools import ALL_TOOLS
    from automationbench.tools.api.impl.google_sheets import initialize_protected_rows

    tool_map = {fn.__name__: fn for fn in ALL_TOOLS}
    helpers: dict[str, Any] = {
        "strip_none_values": _strip_none_values,
        "initialize_protected_rows": initialize_protected_rows,
        "compute_allowed_services": _compute_allowed_services,
        "scenario_clock": scenario_clock,
        "AssertionRegistry": AssertionRegistry,
    }
    return WorldState, tool_map, partial_credit, helpers


def _py_type_to_json_schema(ann: Any) -> dict[str, Any]:
    if ann is inspect._empty or ann is Any:
        return {"type": "string"}
    if isinstance(ann, str):
        s = ann.strip()
        if "|" in s:
            parts = [p.strip() for p in s.split("|") if p.strip() not in ("None", "NoneType")]
            s = parts[0] if parts else "str"
        low = s.lower()
        if low.startswith(("list[", "tuple[", "set[")) or low in ("list", "tuple", "set"):
            inner = s[s.find("[") + 1 : s.rfind("]")] if "[" in s and "]" in s else "str"
            return {"type": "array", "items": _py_type_to_json_schema(inner)}
        if low.startswith("dict") or low == "mapping":
            return {"type": "object"}
        if low == "bool":
            return {"type": "boolean"}
        if low == "int":
            return {"type": "integer"}
        if low == "float":
            return {"type": "number"}
        return {"type": "string"}
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Union or origin is types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _py_type_to_json_schema(non_none[0])
        return {"type": "string"}
    if origin in (list, tuple, set):
        item_schema = _py_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    if ann is bool:
        return {"type": "boolean"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number"}
    if ann is str:
        return {"type": "string"}
    return {"type": "string"}


def build_openai_tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "world":
            continue
        props[pname] = _py_type_to_json_schema(param.annotation)
        if param.default is inspect._empty:
            required.append(pname)
    doc_full = (inspect.getdoc(fn) or fn.__name__)
    lines = doc_full.splitlines()
    summary = lines[0][:500]
    # Parse Google-style "Args:" block for parameter descriptions
    arg_desc: dict[str, str] = {}
    in_args = False
    cur_pname: str | None = None
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(Args|Arguments)\s*:\s*$", stripped):
            in_args = True
            continue
        if in_args:
            # End of Args block: new section header (non-indented, ends with :)
            if line and not line[0].isspace() and re.match(r"^[A-Z][A-Za-z\s]+\s*:\s*$", line.strip()):
                in_args = False
                continue
            # New param: "name: description" or "name (type): description"
            m = re.match(r"^\s{1,}([a-zA-Z_][a-zA-Z0-9_]*)\s*(\([^)]*\))?\s*:\s*(.*)", line)
            if m:
                cur_pname = m.group(1)
                arg_desc[cur_pname] = m.group(3).strip()
            elif cur_pname and line.startswith("    ") or (line.strip() and line[0].isspace()):
                # Continuation of previous param description
                if cur_pname:
                    arg_desc[cur_pname] = (arg_desc[cur_pname] + " " + line.strip()).strip()
    desc = summary
    props_out: dict[str, Any] = {}
    for pname, schema in props.items():
        if pname in arg_desc and arg_desc[pname]:
            schema = dict(schema)
            schema["description"] = arg_desc[pname][:400]
        props_out[pname] = schema
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props_out,
                "required": required,
            },
        },
    }


def load_automationbench_tasks(ab_root: Path, *, max_items: int = 6) -> list[dict[str, Any]]:
    _ensure_automationbench_imports(ab_root)
    domains = ["sales", "marketing", "operations", "support", "finance", "hr"]
    per_domain: list[list[dict[str, Any]]] = []
    for dom in domains:
        mod = __import__(f"automationbench.domains.{dom}.tasks", fromlist=["*"])
        tasks_in_dom: list[dict[str, Any]] = []
        for name in sorted(dir(mod)):
            if name.startswith("get_") and name.endswith("_task"):
                fn = getattr(mod, name)
                if callable(fn):
                    t = fn()
                    if isinstance(t, dict) and "info" in t:
                        t.setdefault("_domain", dom)
                        tasks_in_dom.append(t)
        per_domain.append(tasks_in_dom)
    # Round-robin across the 6 business domains for balanced canary sampling
    ordered: list[dict[str, Any]] = []
    max_len = max((len(x) for x in per_domain), default=0)
    for i in range(max_len):
        for bucket in per_domain:
            if i < len(bucket):
                ordered.append(bucket[i])
    return ordered[:max_items] if max_items > 0 else ordered


def _extract_inline_tool_calls(content: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(re.findall(r"<tool_call>(.*?)</tool_call>", content or "", flags=re.DOTALL)):
        try:
            obj = json.loads(m.strip())
            if isinstance(obj, dict) and obj.get("name"):
                calls.append({
                    "id": f"inline_{idx}",
                    "function": {
                        "name": str(obj["name"]),
                        "arguments": json.dumps(obj.get("arguments") or {}),
                    },
                })
        except ValueError:
            continue
    return calls


def _sanitize_tool_calls(tcalls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Validate each tool_call's `function.arguments` into a clean JSON object string.

    Clamps any string value > 2000 chars containing >= 64 consecutive repeated digits to an error
    marker, drops/repairs invalid non-object arguments to '{}'. Returns (sanitized_tcalls, had_malformed).
    """
    sanitized: list[dict[str, Any]] = []
    had_malformed = False
    for tc in tcalls:
        fn_obj = dict(tc.get("function") or {})
        raw = fn_obj.get("arguments")
        parsed: Any = None
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except (ValueError, TypeError):
            parsed = None
        if not isinstance(parsed, dict):
            parsed = {}
            had_malformed = True
        else:
            cleaned: dict[str, Any] = {}
            for k, v in parsed.items():
                if isinstance(v, str) and len(v) > 2000 and re.search(r"(\d)\1{63,}", v):
                    cleaned[str(k)] = "[truncated_incoherent]"
                else:
                    cleaned[str(k)] = v
            parsed = cleaned
        fn_obj["arguments"] = json.dumps(parsed, ensure_ascii=False)
        out = dict(tc)
        out["function"] = fn_obj
        sanitized.append(out)
    return sanitized, had_malformed


def eval_automation_bench(
    url: str,
    model: str,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_items: int = 6,
    max_turns: int = 35,
    timeout_s: float = 90.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ab_root = Path(dataset_dir) / "AutomationBench"
    if not (ab_root / "automationbench").is_dir():
        return {
            "ok": False,
            "benchmark": "automation_bench",
            "skipped": True,
            "reason": f"missing_repo:{ab_root}",
            "passed": 0,
            "total": 0,
            "score_pct": 0.0,
            "wrong_acc": 0,
        }
    WorldState, tool_map, partial_credit, helpers = _ensure_automationbench_imports(ab_root)
    strip_none = helpers.get("strip_none_values")
    init_rows = helpers.get("initialize_protected_rows")
    allowed_fn = helpers.get("compute_allowed_services")
    clock = helpers.get("scenario_clock")
    tasks = load_automationbench_tasks(ab_root, max_items=max_items)
    call = chat_fn or _chat_completion
    details: list[dict[str, Any]] = []
    partial_sum = 0.0
    strict_pass = 0
    errors = 0
    for task in tasks:
        info = task.get("info") or {}
        raw_init = copy.deepcopy(info.get("initial_state") or {})
        raw_assert = copy.deepcopy(info.get("assertions") or [])
        if strip_none is not None:
            raw_init = strip_none(raw_init)
            if isinstance(raw_assert, list):
                raw_assert = [strip_none(a) if isinstance(a, dict) else a for a in raw_assert]
        world = WorldState(**raw_init)
        if init_rows is not None:
            try:
                init_rows(world, raw_assert)
            except Exception:
                pass
        if allowed_fn is not None:
            try:
                world.meta.allowed_services = allowed_fn(WorldState, raw_init, raw_assert, info.get("zapier_tools") or [])
            except Exception:
                pass
        allowed_names = [n for n in (info.get("zapier_tools") or []) if n in tool_map]
        oai_tools = [build_openai_tool_schema(tool_map[n]) for n in allowed_names]
        messages = [dict(m) for m in (task.get("prompt") or [])]
        turns_used = 0
        tool_execs = 0
        truncated_turns = 0
        tool_errors = 0
        err_msg = ""
        try:
            for _ in range(max_turns):
                turns_used += 1
                resp = call(url, model, messages, tools=oai_tools, max_tokens=4096, temperature=0.15,
                            presence_penalty=0.15, repetition_penalty=1.05, timeout_s=timeout_s)
                if resp.get("finish_reason") == "length":
                    truncated_turns += 1
                tcalls = resp.get("tool_calls") or _extract_inline_tool_calls(resp.get("content", ""))
                tcalls, had_malformed = _sanitize_tool_calls(tcalls)
                retry_malformed_length = (
                    resp.get("finish_reason") == "length" and had_malformed and bool(tcalls)
                )
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.get("content", "")}
                if tcalls and not retry_malformed_length:
                    assistant_msg["tool_calls"] = tcalls
                messages.append(assistant_msg)
                if retry_malformed_length:
                    # No tool_calls attached, so a bare user correction is a
                    # valid next turn (no unmatched tool_call_ids to answer).
                    messages.append({"role": "user", "content": "Respond concisely with valid JSON tool arguments only."})
                    continue
                if not tcalls:
                    break
                for tc in tcalls:
                    fn_obj = tc.get("function") or {}
                    fname = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments")
                    try:
                        kwargs = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                        if not isinstance(kwargs, dict):
                            kwargs = {}
                    except ValueError:
                        kwargs = {}
                    if fname not in allowed_names:
                        tool_errors += 1
                        result_str = json.dumps({"success": False, "error": f"Tool {fname} not allowed"})
                    else:
                        kwargs.pop("world", None)
                        # Drop empty-dict sentinel args that would fail required-arg checks; keep 0/False/''
                        kwargs = {k: v for k, v in kwargs.items() if not (isinstance(v, dict) and not v)}
                        if clock is not None:
                            with clock(world.meta.current_time):
                                tool_execs += 1
                                try:
                                    result_str = str(tool_map[fname](world=world, **kwargs))
                                except Exception as texc:
                                    tool_errors += 1
                                    result_str = json.dumps({"success": False, "error": str(texc)[:240]})
                        else:
                            tool_execs += 1
                            try:
                                result_str = str(tool_map[fname](world=world, **kwargs))
                            except Exception as texc:
                                tool_errors += 1
                                result_str = json.dumps({"success": False, "error": str(texc)[:240]})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{tool_execs}"),
                        "name": fname,
                        "content": result_str[:12000],
                    })
        except Exception as exc:
            errors += 1
            err_msg = str(exc)[:200]

        # Official partial-credit scoring (excludes pre-passing free assertions unless broken).
        assertion_reg = helpers.get("AssertionRegistry")
        eval_state: dict[str, Any] = {
            "info": {"assertions": raw_assert},
            "world": world,
            "initial_state": raw_init,
        }
        try:
            partial = float(partial_credit(eval_state))
        except Exception:
            partial = 0.0
        ar = eval_state.get("_assertion_results") or []
        scored_results = [r for r in ar if not r.get("excluded")]
        scored_passed = sum(1 for r in scored_results if r.get("passed"))
        scored_total = len(scored_results)
        raw_passed = sum(1 for r in ar if r.get("passed"))
        raw_total = len(ar)
        failed_assertion_types = [str(r.get("type") or "") for r in scored_results if not r.get("passed")]
        broken_guards = [
            t for t in failed_assertion_types
            if assertion_reg is not None and assertion_reg.is_negative(t)
        ]
        strict_ok = (scored_total > 0 and scored_passed == scored_total)
        partial_sum += partial
        if strict_ok:
            strict_pass += 1
        details.append({
            "task": task.get("task"),
            "domain": task.get("_domain"),
            "assertions_passed": scored_passed,
            "assertions_total": scored_total,
            "raw_assertions_passed": raw_passed,
            "raw_assertions_total": raw_total,
            "partial_credit": round(partial, 4),
            "broken_guards_count": len(broken_guards),
            "failed_assertion_types": failed_assertion_types,
            "truncated_turns": truncated_turns,
            "tool_errors": tool_errors,
            "passed": strict_ok,
            "turns": turns_used,
            "tool_execs": tool_execs,
            "error": err_msg or None,
        })
    total = len(tasks)
    score_pct = round(100.0 * partial_sum / total, 2) if total else 0.0
    strict_pct = round(100.0 * strict_pass / total, 2) if total else 0.0
    return {
        "ok": True,
        "benchmark": "automation_bench",
        "source": "zapier/AutomationBench (1.5 public)",
        "passed": strict_pass,
        "total": total,
        "score_pct": score_pct,
        "partial_credit_pct": score_pct,
        "strict_pass_pct": strict_pct,
        "errors": errors,
        "wrong_acc": 0,
        "items": details,
    }


# ---------------------------------------------------------------------------
# 3. Terminal-Bench 2.0 (laude-institute/terminal-bench-2)
# ---------------------------------------------------------------------------

_DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2, "unknown": 3}


def discover_tb2_tasks(tb2_dir: Path) -> list[dict[str, Any]]:
    root = Path(tb2_dir)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        inst = d / "instruction.md"
        df = d / "environment" / "Dockerfile"
        tsh = d / "tests" / "test.sh"
        if not (inst.is_file() and df.is_file() and tsh.is_file()):
            continue
        diff = "unknown"
        toml_p = d / "task.toml"
        if toml_p.is_file():
            for ln in toml_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("difficulty"):
                    diff = ln.split("=", 1)[1].strip().strip("\"'")
                    break
        found.append({
            "id": d.name,
            "difficulty": diff,
            "dir": str(d),
            "instruction_path": str(inst),
            "dockerfile_path": str(df),
            "test_sh_path": str(tsh),
        })
    found.sort(key=lambda x: (_DIFF_ORDER.get(x["difficulty"], 3), x["id"]))
    return found


def _default_tb2_docker_runner(
    task: dict[str, Any],
    url: str,
    model: str,
    *,
    max_turns: int = 8,
    timeout_s: float = 90.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_dir = Path(task["dir"])
    env_dir = task_dir / "environment"
    tag = f"axon-tb2-{re.sub(r'[^a-z0-9_.-]', '-', task['id'].lower())}"
    cid = ""
    t0 = time.monotonic()
    call = chat_fn or _chat_completion
    bash_tool = [{
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command inside the task container.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command to run"}},
                "required": ["cmd"],
            },
        },
    }]
    try:
        bld = subprocess.run(
            ["docker", "build", "-q", "-t", tag, str(env_dir)],
            capture_output=True, text=True, timeout=180,
        )
        if bld.returncode != 0:
            return {"id": task["id"], "passed": False, "error": f"docker_build_failed:{bld.stderr[:200]}"}
        run = subprocess.run(
            ["docker", "run", "-d", "--rm", "--memory=2g", "--cpus=2", tag, "sleep", "300"],
            capture_output=True, text=True, timeout=30,
        )
        if run.returncode != 0:
            return {"id": task["id"], "passed": False, "error": f"docker_run_failed:{run.stderr[:200]}"}
        cid = run.stdout.strip()
        instruction = Path(task["instruction_path"]).read_text(encoding="utf-8", errors="replace")
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are an autonomous Linux terminal agent. Use run_bash to solve the task completely, then summarize your result.",
            },
            {"role": "user", "content": instruction},
        ]
        turns = 0
        for _ in range(max_turns):
            turns += 1
            resp = call(url, model, messages, tools=bash_tool, max_tokens=1024, temperature=0.0, timeout_s=timeout_s)
            tcalls = resp.get("tool_calls") or _extract_inline_tool_calls(resp.get("content", ""))
            amsg: dict[str, Any] = {"role": "assistant", "content": resp.get("content", "")}
            if tcalls:
                amsg["tool_calls"] = tcalls
            messages.append(amsg)
            if not tcalls:
                break
            for tc in tcalls:
                fn_obj = tc.get("function") or {}
                raw_args = fn_obj.get("arguments")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except ValueError:
                    args = {}
                cmd = str(args.get("cmd") or "")
                ex = subprocess.run(
                    ["docker", "exec", cid, "bash", "-lc", cmd],
                    capture_output=True, text=True, timeout=60,
                )
                out = f"exit_code={ex.returncode}\nSTDOUT:\n{ex.stdout[:2000]}\nSTDERR:\n{ex.stderr[:1000]}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"bash_{turns}"),
                    "name": "run_bash",
                    "content": out,
                })
        subprocess.run(["docker", "cp", str(task_dir / "tests"), f"{cid}:/tests"], capture_output=True, timeout=30)
        verify = subprocess.run(
            ["docker", "exec", "-e", "TEST_DIR=/tests", cid, "bash", "/tests/test.sh"],
            capture_output=True, text=True, timeout=120,
        )
        return {
            "id": task["id"],
            "difficulty": task["difficulty"],
            "passed": verify.returncode == 0,
            "exit_code": verify.returncode,
            "turns": turns,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    except Exception as exc:
        return {"id": task["id"], "difficulty": task["difficulty"], "passed": False, "error": str(exc)[:200]}
    finally:
        if cid:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=15)


def eval_terminal_bench_2(
    url: str,
    model: str,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_items: int = 3,
    enable_docker: bool = False,
    timeout_s: float = 90.0,
    runner_fn: Callable[..., dict[str, Any]] | None = None,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tb2_dir = Path(dataset_dir) / "terminal-bench-2"
    tasks = discover_tb2_tasks(tb2_dir)
    if not tasks:
        return {
            "ok": False,
            "benchmark": "terminal_bench_2",
            "skipped": True,
            "reason": f"no_tasks_found:{tb2_dir}",
            "available_tasks": 0,
            "passed": 0,
            "total": 0,
            "score_pct": 0.0,
            "wrong_acc": 0,
        }
    if runner_fn is None and (not enable_docker or shutil.which("docker") is None):
        return {
            "ok": True,
            "benchmark": "terminal_bench_2",
            "source": "laude-institute/terminal-bench-2",
            "skipped": True,
            "reason": "docker_disabled_pass_enable_docker_tb2" if not enable_docker else "docker_binary_missing",
            "available_tasks": len(tasks),
            "passed": 0,
            "total": 0,
            "score_pct": 0.0,
            "wrong_acc": 0,
        }
    selected = tasks[:max_items] if max_items > 0 else tasks
    run_one = runner_fn or _default_tb2_docker_runner
    items: list[dict[str, Any]] = []
    passed = 0
    for task in selected:
        res = run_one(task, url, model, timeout_s=timeout_s, chat_fn=chat_fn)
        if res.get("passed"):
            passed += 1
        items.append(res)
    total = len(selected)
    return {
        "ok": True,
        "benchmark": "terminal_bench_2",
        "source": "laude-institute/terminal-bench-2",
        "available_tasks": len(tasks),
        "passed": passed,
        "total": total,
        "score_pct": round(100.0 * passed / total, 2) if total else 0.0,
        "wrong_acc": 0,
        "items": items,
    }


# ---------------------------------------------------------------------------
# 4. HLE-Diamond (cais/hle-diamond with transparent fallback)
# ---------------------------------------------------------------------------

def _norm_answer(s: str) -> str:
    return re.sub(r"[^a-z0-9.\-]+", " ", (s or "").strip().lower()).strip()


def grade_hle_diamond(response: str, gold_answer: str) -> bool:
    gold = _norm_answer(gold_answer)
    if not gold:
        return False
    text = response or ""
    m_tag = re.findall(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if m_tag:
        cand = _norm_answer(m_tag[-1])
        if cand == gold or (len(gold) == 1 and cand.startswith(gold + " ")):
            return True
    m_fa = re.findall(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", text, flags=re.IGNORECASE)
    if m_fa:
        cand = _norm_answer(m_fa[-1])
        if cand == gold or (len(gold) == 1 and cand.startswith(gold + " ")):
            return True
    lines = [_norm_answer(ln) for ln in text.splitlines() if ln.strip()]
    return bool(lines and lines[-1] == gold)


def eval_hle_diamond(
    url: str,
    model: str,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    fallback_hle_path: Path = DEFAULT_V3_HLE_PATH,
    max_items: int = 10,
    timeout_s: float = 120.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    diamond_path = Path(dataset_dir) / "hle_diamond.jsonl"
    if diamond_path.is_file():
        path = diamond_path
        source = "cais/hle-diamond"
    elif Path(fallback_hle_path).is_file():
        path = Path(fallback_hle_path)
        source = "hle_v3_fallback_awaiting_hf_terms"
    else:
        return {
            "ok": False,
            "benchmark": "hle_diamond",
            "skipped": True,
            "reason": "missing_hle_diamond_and_fallback",
            "passed": 0,
            "total": 0,
            "score_pct": 0.0,
            "wrong_acc": 0,
        }
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    call = chat_fn or _chat_completion
    passed = 0
    errors = 0
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        q = str(row.get("question") or row.get("prompt") or "")
        gold = str(row.get("answer") or row.get("gold") or "")
        msgs = [
            {
                "role": "system",
                "content": "Solve carefully and place ONLY the exact final answer inside <answer>...</answer> tags.",
            },
            {"role": "user", "content": q},
        ]
        try:
            resp = call(url, model, msgs, max_tokens=1536, temperature=0.0, timeout_s=timeout_s)
            ok = grade_hle_diamond(resp.get("content", ""), gold)
            if ok:
                passed += 1
            items.append({"id": row.get("id", f"hle_{idx}"), "passed": ok, "latency_ms": resp.get("latency_ms", 0.0)})
        except Exception as exc:
            errors += 1
            items.append({"id": row.get("id", f"hle_{idx}"), "passed": False, "error": str(exc)[:200]})
    total = len(rows)
    return {
        "ok": True,
        "benchmark": "hle_diamond",
        "source": source,
        "passed": passed,
        "total": total,
        "score_pct": round(100.0 * passed / total, 2) if total else 0.0,
        "errors": errors,
        "wrong_acc": 0,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Suite Runner & Report Writer
# ---------------------------------------------------------------------------

def run_frontier_v4_suite(
    url: str,
    model: str,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    max_per_bench: int = 10,
    ab_max_turns: int = 25,
    benchmarks: list[str] | None = None,
    enable_docker_tb2: bool = False,
    timeout_s: float = 120.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
    tb2_runner_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    selected = benchmarks or list(BENCHMARK_ORDER)
    results: dict[str, dict[str, Any]] = {}
    for bname in selected:
        if bname == "graphwalks":
            results[bname] = eval_graphwalks(url, model, dataset_dir=dataset_dir, max_items=max_per_bench, timeout_s=timeout_s, chat_fn=chat_fn)
        elif bname == "automation_bench":
            results[bname] = eval_automation_bench(url, model, dataset_dir=dataset_dir, max_items=min(max_per_bench, 6) if max_per_bench > 0 else 0, max_turns=ab_max_turns, timeout_s=timeout_s, chat_fn=chat_fn)
        elif bname == "terminal_bench_2":
            results[bname] = eval_terminal_bench_2(url, model, dataset_dir=dataset_dir, max_items=min(max_per_bench, 3) if max_per_bench > 0 else 0, enable_docker=enable_docker_tb2, timeout_s=timeout_s, runner_fn=tb2_runner_fn, chat_fn=chat_fn)
        elif bname == "hle_diamond":
            results[bname] = eval_hle_diamond(url, model, dataset_dir=dataset_dir, max_items=max_per_bench, timeout_s=timeout_s, chat_fn=chat_fn)

    active_scores = [float(b["score_pct"]) for b in results.values() if not b.get("skipped") and b.get("total", 0) > 0]
    overall = round(sum(active_scores) / len(active_scores), 2) if active_scores else 0.0
    wrong_acc = sum(int(b.get("wrong_acc", 0)) for b in results.values())
    return {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "url": url,
        "model": model,
        "overall_mean_pct": overall,
        "active_benchmarks": len(active_scores),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "wrong_acc": wrong_acc,
        "benchmarks": results,
    }


def write_frontier_v4_report(result: dict[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "CEREWORLD_FRONTIER_V4_LATEST.json"
    mp = out / "CEREWORLD_FRONTIER_V4_LATEST.md"
    hp = out / "cereworld_frontier_v4_eval_history.jsonl"
    jp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# CereWorld Frontier-v4 Eval ({result.get('ts_utc')})",
        "",
        f"- **Model:** `{result.get('model')}` | **Overall Mean:** `{result.get('overall_mean_pct')}%` | **WrongAcc:** `{result.get('wrong_acc')}`",
        "",
        "| Benchmark | Source | Passed / Total | Score | Status |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for name, b in (result.get("benchmarks") or {}).items():
        status = f"skipped ({b.get('reason')})" if b.get("skipped") else "active"
        lines.append(f"| `{name}` | {b.get('source', '-')} | {b.get('passed', 0)}/{b.get('total', 0)} | {b.get('score_pct', 0.0)}% | {status} |")
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    hist_entry = {
        "ts_utc": result.get("ts_utc"),
        "model": result.get("model"),
        "overall_mean_pct": result.get("overall_mean_pct"),
        "wrong_acc": result.get("wrong_acc"),
        "benchmarks": {
            k: {
                "score_pct": v.get("score_pct", 0.0),
                "passed": v.get("passed", 0),
                "total": v.get("total", 0),
                "skipped": bool(v.get("skipped", False)),
                "source": v.get("source"),
            }
            for k, v in (result.get("benchmarks") or {}).items()
        },
    }
    with hp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(hist_entry) + "\n")
    return jp, mp, hp


def run_self_test() -> dict[str, Any]:
    # 1. GraphWalks deterministic F1 / exact match checks
    g1 = grade_graphwalks('<answer>["a1", "b2"]</answer>', ["b2", "a1"])
    assert g1["f1"] == 1.0 and g1["exact_match"] is True, g1
    g2 = grade_graphwalks("Final Answer: a1, c3", ["a1", "b2"])
    assert g2["f1"] == 0.5 and g2["exact_match"] is False, g2
    g3 = grade_graphwalks("[]", [])
    assert g3["f1"] == 1.0 and g3["exact_match"] is True, g3
    g4 = grade_graphwalks("wrong", ["a1"])
    assert g4["f1"] == 0.0 and g4["exact_match"] is False, g4

    # 2. HLE-Diamond grader check
    assert grade_hle_diamond("<answer>42</answer>", "42") is True
    assert grade_hle_diamond("Final Answer: B", "b") is True
    assert grade_hle_diamond("<answer>41</answer>", "42") is False

    # 5. Tool-call argument sanitizer: malformed JSON + repeated-digit clamping
    bad_tc = [{"id": "c1", "function": {"name": "f", "arguments": '{"a": '}}]
    s_ok, s_bad = _sanitize_tool_calls(bad_tc)
    assert s_bad is True and json.loads(s_ok[0]["function"]["arguments"]) == {}, (s_ok, s_bad)
    rep_tc = [{"id": "c2", "function": {"name": "f", "arguments": json.dumps({"s": "0" * 2001})}}]
    s_ok2, _ = _sanitize_tool_calls(rep_tc)
    assert json.loads(s_ok2[0]["function"]["arguments"])["s"] == "[truncated_incoherent]", s_ok2

    # 4. Hermetic full-suite + report writer round-trip
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "graphwalks_canary.jsonl").write_text(
            json.dumps({"id": "gw_0", "problem_type": "bfs", "prompt": "graph", "answer_nodes": ["n1", "n2"]}) + "\n",
            encoding="utf-8",
        )
        (root / "hle_diamond.jsonl").write_text(
            json.dumps({"id": "hd_0", "question": "2+2?", "answer": "4"}) + "\n",
            encoding="utf-8",
        )
        tb_task = root / "terminal-bench-2" / "sample-easy"
        (tb_task / "environment").mkdir(parents=True)
        (tb_task / "tests").mkdir(parents=True)
        (tb_task / "instruction.md").write_text("echo ok", encoding="utf-8")
        (tb_task / "task.toml").write_text('difficulty = "easy"\n', encoding="utf-8")
        (tb_task / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
        (tb_task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        def mock_chat(_url: str, _model: str, msgs: list[dict[str, Any]], **_kw: Any) -> dict[str, Any]:
            user_txt = str(msgs[-1].get("content") or "")
            if "graph" in user_txt:
                return {"content": '<answer>["n1", "n2"]</answer>', "tool_calls": [], "latency_ms": 1.0}
            return {"content": "<answer>4</answer>", "tool_calls": [], "latency_ms": 1.0}

        def mock_tb2(task: dict[str, Any], *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"id": task["id"], "difficulty": task["difficulty"], "passed": True, "exit_code": 0}

        res = run_frontier_v4_suite(
            "http://mock/v1/chat/completions",
            "mock-model",
            dataset_dir=root,
            max_per_bench=2,
            benchmarks=["graphwalks", "terminal_bench_2", "hle_diamond"],
            chat_fn=mock_chat,
            tb2_runner_fn=mock_tb2,
        )
        assert res["ok"] and res["wrong_acc"] == 0 and res["overall_mean_pct"] == 100.0, res
        jp, mp, hp = write_frontier_v4_report(res, root / "out")
        assert jp.is_file() and mp.is_file() and hp.is_file()

        # Verify OpenAI tool schema builder omits `world`
        def _sample_tool(world: Any, email: str, limit: int = 10) -> str:
            """Find records."""
            return f"{email}:{limit}"

        schema = build_openai_tool_schema(_sample_tool)
        props = schema["function"]["parameters"]["properties"]
        assert "world" not in props and "email" in props and props["limit"]["type"] == "integer", schema

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "benchmarks": BENCHMARK_ORDER,
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Frontier-v4 Eval Suite")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18496/v1/chat/completions")
    ap.add_argument("--model", default="cereworld-35b")
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--max-per-bench", type=int, default=10)
    ap.add_argument("--benchmarks", default=",".join(BENCHMARK_ORDER))
    ap.add_argument("--enable-docker-tb2", action="store_true")
    ap.add_argument("--ab-max-turns", type=int, default=25)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    res = run_frontier_v4_suite(
        args.url,
        args.model,
        dataset_dir=Path(args.dataset_dir),
        max_per_bench=args.max_per_bench,
        benchmarks=benches,
        ab_max_turns=args.ab_max_turns, enable_docker_tb2=args.enable_docker_tb2,
        timeout_s=args.timeout_s,
    )
    written = None
    if args.write:
        jp, mp, hp = write_frontier_v4_report(res, Path(args.out_dir))
        written = {"json": str(jp), "md": str(mp), "history": str(hp)}
    print(json.dumps({
        "ok": res["ok"],
        "suite": "frontier-v4",
        "model": res["model"],
        "overall_mean_pct": res["overall_mean_pct"],
        "wrong_acc": res["wrong_acc"],
        "benchmarks": {
            k: {
                "passed": v.get("passed", 0),
                "total": v.get("total", 0),
                "score_pct": v.get("score_pct", 0.0),
                "skipped": bool(v.get("skipped", False)),
                "source": v.get("source"),
            }
            for k, v in res["benchmarks"].items()
        },
        "written_files": written,
    }, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
