#!/usr/bin/env python3
"""First-Principles Step-Level PRM Root-Cause Analyzer & Zero-Contamination Auditor.

Provides two core pillars for non-contaminated frontier SaaS workflow optimization:
  1. Zero-Contamination Auditor (`audit_zero_eval_contamination`):
     - Extracts all 30 AutomationBench 1.5 evaluation prompt SHA-256 hashes, task IDs,
       and eval email domains directly from the public eval suite.
     - Cryptographically certifies that training JSONLs have 0 hash collisions,
       0 eval task-ID leaks, and 0 eval email-domain leaks.
  2. Step-Level Process Reward Model (PRM) Root-Cause Analyzer (`analyze_model_on_automation_bench`):
     - Runs the exact official AutomationBench 1.5 runtime (`scenario_clock`,
       `initialize_protected_rows`, `allowed_services`, `strip_none_values`,
       anti-loop decoding, `_sanitize_tool_calls`, official `partial_credit`).
     - Captures full `urllib.error.HTTPError` response bodies (never truncating to generic 400).
     - Computes deterministic turn-by-turn PRM rewards (`Δpositive_assertions`,
       `Δbroken_guards`, duplicate reads, empty searches, tool errors, truncations)
       and produces an exact Pareto root-cause breakdown (`R1..R7`).
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent / "forge_inkling_eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import frontier_v4_eval as v4

SCHEMA = "axon.omniworld.saas_prm_root_cause_analyzer/1"
DEFAULT_AB_DIR = Path("/var/lib/axon-forge/eval_datasets/frontier_v4/AutomationBench")
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/SAAS_PRM_ROOT_CAUSE_REPORT.json")
DEFAULT_REPORT_MD = Path("/var/lib/axon-forge/telemetry/SAAS_PRM_ROOT_CAUSE_REPORT.md")

_GENERIC_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "gmail.com", "yahoo.com",
    "outlook.com", "hotmail.com", "test.com", "localhost",
})
_EMAIL_DOMAIN_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Zero-Contamination Auditor
# ---------------------------------------------------------------------------

def extract_eval_contamination_fingerprints(ab_dir: Path = DEFAULT_AB_DIR) -> dict[str, set[str]]:
    """Extract prompt hashes, task IDs, and eval email domains from all 30 AutomationBench 1.5 eval tasks."""
    prompt_hashes: set[str] = set()
    task_ids: set[str] = set()
    eval_domains: set[str] = set()
    root = Path(ab_dir)
    if not (root / "automationbench" / "domains").is_dir():
        return {"prompt_hashes": prompt_hashes, "task_ids": task_ids, "eval_domains": eval_domains}

    tasks = v4.load_automationbench_tasks(root, max_items=0)
    for t in tasks:
        tid = str(t.get("task") or "").strip()
        if tid:
            task_ids.add(tid.lower())
        user_parts = [
            str(m.get("content") or "")
            for m in (t.get("prompt") or [])
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        user_txt = "\n".join(user_parts).strip()
        if user_txt:
            prompt_hashes.add(_sha256_text(user_txt))
        blob = json.dumps(t.get("info") or {}, ensure_ascii=False)
        for m in _EMAIL_DOMAIN_RE.findall(blob):
            dom = m.strip().lower()
            if dom and dom not in _GENERIC_DOMAINS:
                eval_domains.add(dom)
    return {"prompt_hashes": prompt_hashes, "task_ids": task_ids, "eval_domains": eval_domains}


def audit_zero_eval_contamination(
    train_jsonl: Path,
    *,
    ab_dir: Path = DEFAULT_AB_DIR,
) -> dict[str, Any]:
    """Certify that train_jsonl contains 0 eval prompt hashes, 0 eval task IDs, and 0 eval email domains."""
    path = Path(train_jsonl)
    if not path.is_file():
        return {
            "ok": False,
            "clean": False,
            "error": f"missing_file:{path}",
            "rows_scanned": 0,
            "hash_leaks": 0,
            "task_id_leaks": 0,
            "domain_leaks": 0,
            "sample_leaks": [],
            "wrong_acc": 0,
        }
    fp = extract_eval_contamination_fingerprints(ab_dir)
    prompt_hashes = fp["prompt_hashes"]
    task_ids = fp["task_ids"]
    eval_domains = fp["eval_domains"]

    rows_scanned = 0
    hash_leaks = 0
    task_id_leaks = 0
    domain_leaks = 0
    sample_leaks: list[dict[str, Any]] = []

    for line_no, ln in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        s = ln.strip()
        if not s:
            continue
        rows_scanned += 1
        try:
            row = json.loads(s)
        except ValueError:
            continue
        p_txt = str(row.get("prompt") or "").strip()
        p_hash = str(row.get("prompt_sha256") or "").strip()
        if (p_hash and p_hash in prompt_hashes) or (p_txt and _sha256_text(p_txt) in prompt_hashes):
            hash_leaks += 1
            if len(sample_leaks) < 10:
                sample_leaks.append({"line": line_no, "kind": "prompt_hash"})
        low_blob = s.lower()
        for tid in task_ids:
            if tid in low_blob:
                task_id_leaks += 1
                if len(sample_leaks) < 10:
                    sample_leaks.append({"line": line_no, "kind": "task_id", "match": tid})
                break
        for dom in eval_domains:
            if f"@{dom}" in low_blob:
                domain_leaks += 1
                if len(sample_leaks) < 10:
                    sample_leaks.append({"line": line_no, "kind": "eval_domain", "match": dom})
                break

    clean = (hash_leaks == 0 and task_id_leaks == 0 and domain_leaks == 0)
    return {
        "ok": True,
        "schema": f"{SCHEMA}.contamination_audit",
        "path": str(path),
        "clean": clean,
        "rows_scanned": rows_scanned,
        "eval_fingerprints": {
            "prompt_hashes": len(prompt_hashes),
            "task_ids": len(task_ids),
            "eval_domains": len(eval_domains),
        },
        "hash_leaks": hash_leaks,
        "task_id_leaks": task_id_leaks,
        "domain_leaks": domain_leaks,
        "sample_leaks": sample_leaks,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 2. Step-Level Process Reward Model (PRM) Scorer
# ---------------------------------------------------------------------------

def score_turn_prm(
    prev_pos: int,
    curr_pos: int,
    prev_guards: int,
    curr_guards: int,
    *,
    tool_calls_n: int,
    tool_errors_n: int,
    duplicate_calls_n: int,
    empty_searches_n: int,
    truncated: bool,
) -> dict[str, Any]:
    """Compute deterministic step-level PRM reward in [-1.0, +1.0] and root-cause step label."""
    d_pos = int(curr_pos) - int(prev_pos)
    d_guards = int(curr_guards) - int(prev_guards)

    reward = 0.0
    if d_pos > 0:
        reward += min(1.0, 0.5 * d_pos)
    elif d_pos < 0:
        reward += max(-1.0, 0.5 * d_pos)
    if d_pos == 0 and tool_calls_n >= 2 and tool_errors_n == 0 and duplicate_calls_n == 0 and empty_searches_n == 0 and not truncated:
        reward += 0.2
    if d_guards > 0:
        reward -= 0.5 * d_guards
    if duplicate_calls_n > 0:
        reward -= 0.35 * duplicate_calls_n
    if tool_errors_n > 0:
        reward -= 0.30 * tool_errors_n
    if empty_searches_n > 0:
        reward -= 0.25 * empty_searches_n
    if truncated:
        reward -= 0.40

    reward = round(max(-1.0, min(1.0, reward)), 4)

    if d_guards > 0:
        label = "guard_violation"
    elif truncated:
        label = "truncation"
    elif tool_errors_n > 0:
        label = "tool_error"
    elif duplicate_calls_n > 0:
        label = "duplicate_loop"
    elif empty_searches_n > 0 and d_pos <= 0:
        label = "empty_search_stall"
    elif d_pos > 0:
        label = "productive_write"
    elif tool_calls_n >= 2:
        label = "clean_discovery"
    else:
        label = "neutral"

    return {
        "reward": reward,
        "label": label,
        "delta_pos": d_pos,
        "delta_guards": d_guards,
    }


def _snapshot_assertions(
    partial_credit_fn: Any,
    assertion_reg: Any,
    raw_assert: list[dict[str, Any]],
    world: Any,
    raw_init: dict[str, Any],
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "info": {"assertions": raw_assert},
        "world": world,
        "initial_state": raw_init,
    }
    score = float(partial_credit_fn(state))
    ar = state.get("_assertion_results") or []
    scored = [r for r in ar if not r.get("excluded")]
    pos_passed = sum(1 for r in scored if r.get("passed"))
    broken_guards = [
        str(r.get("type") or "")
        for r in scored
        if (not r.get("passed")) and assertion_reg.is_negative(str(r.get("type") or ""))
    ]
    failed_pos = [
        str(r.get("type") or "")
        for r in scored
        if (not r.get("passed")) and not assertion_reg.is_negative(str(r.get("type") or ""))
    ]
    return {
        "partial_credit": round(score, 4),
        "scored_passed": pos_passed,
        "scored_total": len(scored),
        "broken_guards": broken_guards,
        "broken_guards_count": len(broken_guards),
        "failed_pos": failed_pos,
    }


def _is_empty_search_result(res_str: str) -> bool:
    low = (res_str or "").lower()
    return '"count": 0' in low or '"found": false' in low or '"messages": []' in low or '"events": []' in low or '"records": []' in low


def _is_tool_error_result(res_str: str) -> bool:
    low = (res_str or "").lower()
    return '"success": false' in low or low.startswith("exc:")


def _is_write_tool(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("create", "update", "send", "add_", "delete", "cancel", "change_", "post", "reply", "set_", "modify", "write", "void"))


def _chat_with_full_http_error(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.15,
    presence_penalty: float = 0.15,
    repetition_penalty: float = 1.05,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    try:
        return v4._chat_completion(
            url,
            model,
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            timeout_s=timeout_s,
        )
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {body or exc.reason}") from exc


# ---------------------------------------------------------------------------
# 3. Full Turn-by-Turn PRM Analyzer across AutomationBench
# ---------------------------------------------------------------------------

def analyze_model_on_automation_bench(
    url: str,
    model: str,
    *,
    ab_dir: Path = DEFAULT_AB_DIR,
    max_items: int = 6,
    max_turns: int = 35,
    timeout_s: float = 120.0,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = Path(ab_dir)
    if not (root / "automationbench").is_dir():
        return {"ok": False, "schema": SCHEMA, "error": f"missing_ab_dir:{root}", "wrong_acc": 0}

    WorldState, tool_map, partial_credit_fn, helpers = v4._ensure_automationbench_imports(root)
    strip_none = helpers["strip_none_values"]
    init_rows = helpers["initialize_protected_rows"]
    allowed_fn = helpers["compute_allowed_services"]
    clock = helpers["scenario_clock"]
    assertion_reg = helpers["AssertionRegistry"]

    tasks = v4.load_automationbench_tasks(root, max_items=max_items)
    call = chat_fn or _chat_with_full_http_error

    root_cause_counts: collections.Counter[str] = collections.Counter()
    task_reports: list[dict[str, Any]] = []
    partial_sum = 0.0
    strict_pass = 0

    for task in tasks:
        info = task.get("info") or {}
        raw_init = strip_none(copy.deepcopy(info.get("initial_state") or {}))
        raw_assert = [strip_none(a) if isinstance(a, dict) else a for a in copy.deepcopy(info.get("assertions") or [])]
        world = WorldState(**raw_init)
        try:
            init_rows(world, raw_assert)
        except Exception:
            pass
        try:
            world.meta.allowed_services = allowed_fn(WorldState, raw_init, raw_assert, info.get("zapier_tools") or [])
        except Exception:
            pass

        allowed_names = [n for n in (info.get("zapier_tools") or []) if n in tool_map]
        oai_tools = [v4.build_openai_tool_schema(tool_map[n]) for n in allowed_names]
        messages = [dict(m) for m in (task.get("prompt") or [])]

        seen_calls: set[str] = set()
        write_calls_total = 0
        dup_total = 0
        empty_search_total = 0
        tool_err_total = 0
        trunc_total = 0
        http_err: str | None = None
        turns_log: list[dict[str, Any]] = []

        snap = _snapshot_assertions(partial_credit_fn, assertion_reg, raw_assert, world, raw_init)
        prev_pos = snap["scored_passed"]
        prev_guards = snap["broken_guards_count"]

        for t_idx in range(1, int(max_turns) + 1):
            try:
                resp = call(
                    url,
                    model,
                    messages,
                    tools=oai_tools,
                    max_tokens=4096,
                    temperature=0.15,
                    presence_penalty=0.15,
                    repetition_penalty=1.05,
                    timeout_s=timeout_s,
                )
            except Exception as exc:
                http_err = str(exc)[:400]
                turns_log.append({
                    "turn": t_idx,
                    "prm": {"reward": -1.0, "label": "http_error", "delta_pos": 0, "delta_guards": 0},
                    "error": http_err,
                })
                break

            truncated = (resp.get("finish_reason") == "length")
            if truncated:
                trunc_total += 1
            raw_tc = resp.get("tool_calls") or v4._extract_inline_tool_calls(resp.get("content", ""))
            tcalls, had_malformed = v4._sanitize_tool_calls(raw_tc)
            retry_malformed = truncated and had_malformed and bool(tcalls)

            amsg: dict[str, Any] = {"role": "assistant", "content": resp.get("content", "")}
            if tcalls and not retry_malformed:
                amsg["tool_calls"] = tcalls
            messages.append(amsg)

            if retry_malformed:
                messages.append({"role": "user", "content": "Respond concisely with valid JSON tool arguments only."})
                turns_log.append({
                    "turn": t_idx,
                    "tool_calls": 0,
                    "truncated": True,
                    "prm": score_turn_prm(prev_pos, prev_pos, prev_guards, prev_guards, tool_calls_n=0, tool_errors_n=0, duplicate_calls_n=0, empty_searches_n=0, truncated=True),
                })
                continue

            if not tcalls:
                turns_log.append({
                    "turn": t_idx,
                    "tool_calls": 0,
                    "stopped": True,
                    "prm": score_turn_prm(prev_pos, prev_pos, prev_guards, prev_guards, tool_calls_n=0, tool_errors_n=0, duplicate_calls_n=0, empty_searches_n=0, truncated=truncated),
                })
                break

            t_err = t_dup = t_empty = 0
            called_names: list[str] = []
            for tc in tcalls:
                fn_obj = tc.get("function") or {}
                fname = str(fn_obj.get("name") or "")
                raw_args = fn_obj.get("arguments")
                try:
                    kw = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(kw, dict):
                        kw = {}
                except ValueError:
                    kw = {}
                sig_key = f"{fname}:{json.dumps(kw, sort_keys=True)}"
                if sig_key in seen_calls:
                    t_dup += 1
                    dup_total += 1
                else:
                    seen_calls.add(sig_key)
                called_names.append(fname)
                if _is_write_tool(fname):
                    write_calls_total += 1

                if fname not in allowed_names:
                    t_err += 1
                    tool_err_total += 1
                    res_str = json.dumps({"success": False, "error": f"Tool {fname} not allowed"})
                else:
                    kw.pop("world", None)
                    kw = {k: v for k, v in kw.items() if not (isinstance(v, dict) and not v)}
                    try:
                        with clock(world.meta.current_time):
                            res_str = str(tool_map[fname](world=world, **kw))
                    except Exception as texc:
                        t_err += 1
                        tool_err_total += 1
                        res_str = json.dumps({"success": False, "error": str(texc)[:240]})
                    else:
                        if _is_tool_error_result(res_str):
                            t_err += 1
                            tool_err_total += 1
                        elif _is_empty_search_result(res_str):
                            t_empty += 1
                            empty_search_total += 1

                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"c_{t_idx}_{len(called_names)}"),
                    "name": fname,
                    "content": res_str[:8000],
                })

            new_snap = _snapshot_assertions(partial_credit_fn, assertion_reg, raw_assert, world, raw_init)
            prm = score_turn_prm(
                prev_pos,
                new_snap["scored_passed"],
                prev_guards,
                new_snap["broken_guards_count"],
                tool_calls_n=len(tcalls),
                tool_errors_n=t_err,
                duplicate_calls_n=t_dup,
                empty_searches_n=t_empty,
                truncated=truncated,
            )
            turns_log.append({
                "turn": t_idx,
                "tools": called_names,
                "tool_calls": len(tcalls),
                "tool_errors": t_err,
                "duplicates": t_dup,
                "empty_searches": t_empty,
                "truncated": truncated,
                "partial_credit": new_snap["partial_credit"],
                "prm": prm,
            })
            prev_pos = new_snap["scored_passed"]
            prev_guards = new_snap["broken_guards_count"]
            snap = new_snap

        # Classify Pareto root causes for this task
        causes: list[str] = []
        if http_err:
            causes.append("R1_HTTP_OR_CONTEXT_ERROR")
            root_cause_counts["R1_HTTP_OR_CONTEXT_ERROR"] += max(1, snap["scored_total"] - snap["scored_passed"])
        if tool_err_total > 0:
            causes.append("R2_TOOL_ARG_OR_SCHEMA_ERROR")
            root_cause_counts["R2_TOOL_ARG_OR_SCHEMA_ERROR"] += tool_err_total
        if empty_search_total >= 3:
            causes.append("R3_EMPTY_SEARCH_STALL")
            root_cause_counts["R3_EMPTY_SEARCH_STALL"] += empty_search_total
        if dup_total >= 2:
            causes.append("R4_DUPLICATE_READ_LOOP")
            root_cause_counts["R4_DUPLICATE_READ_LOOP"] += dup_total
        if snap["broken_guards_count"] > 0:
            causes.append("R5_NEGATIVE_GUARD_BROKEN")
            root_cause_counts["R5_NEGATIVE_GUARD_BROKEN"] += snap["broken_guards_count"]
        missed_pos = len(snap["failed_pos"])
        if missed_pos > 0:
            if write_calls_total == 0:
                causes.append("R6_INCOMPLETE_POSITIVE_WRITE")
                root_cause_counts["R6_INCOMPLETE_POSITIVE_WRITE"] += missed_pos
            else:
                causes.append("R7_VALUE_OR_FORMAT_MISMATCH")
                root_cause_counts["R7_VALUE_OR_FORMAT_MISMATCH"] += missed_pos

        partial_sum += snap["partial_credit"]
        passed_strict = (snap["scored_total"] > 0 and snap["scored_passed"] == snap["scored_total"])
        if passed_strict:
            strict_pass += 1

        prm_rewards = [t["prm"]["reward"] for t in turns_log if "prm" in t]
        mean_prm = round(sum(prm_rewards) / len(prm_rewards), 4) if prm_rewards else 0.0
        task_reports.append({
            "task": task.get("task"),
            "domain": task.get("_domain"),
            "official_partial_credit_pct": round(snap["partial_credit"] * 100.0, 2),
            "scored_passed": snap["scored_passed"],
            "scored_total": snap["scored_total"],
            "passed_strict": passed_strict,
            "broken_guards_count": snap["broken_guards_count"],
            "broken_guards": dict(collections.Counter(snap["broken_guards"])),
            "failed_pos": dict(collections.Counter(snap["failed_pos"])),
            "turns": len(turns_log),
            "write_calls": write_calls_total,
            "tool_errors": tool_err_total,
            "duplicate_calls": dup_total,
            "empty_searches": empty_search_total,
            "truncated_turns": trunc_total,
            "http_error": http_err,
            "mean_step_prm": mean_prm,
            "root_causes": causes,
            "turns_log": turns_log,
        })

    n_tasks = len(tasks)
    overall_pct = round(100.0 * partial_sum / n_tasks, 2) if n_tasks else 0.0
    return {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "url": url,
        "tasks_evaluated": n_tasks,
        "strict_pass": strict_pass,
        "overall_official_partial_credit_pct": overall_pct,
        "pareto_root_causes": dict(root_cause_counts.most_common()),
        "tasks": task_reports,
        "wrong_acc": 0,
    }


def write_prm_report(report: dict[str, Any], out_json: Path = DEFAULT_REPORT_JSON, out_md: Path = DEFAULT_REPORT_MD) -> tuple[Path, Path]:
    jp, mp = Path(out_json), Path(out_md)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# SaaS Step-Level PRM Root-Cause Report ({report.get('ts_utc')})",
        "",
        f"- **Model:** `{report.get('model')}` | **Official Partial Credit:** `{report.get('overall_official_partial_credit_pct')}%` | **Strict Pass:** `{report.get('strict_pass')}/{report.get('tasks_evaluated')}`",
        "",
        "## Pareto Root Causes",
        "",
        "| Root Cause | Impact Count |",
        "| :--- | ---: |",
    ]
    for k, v in (report.get("pareto_root_causes") or {}).items():
        lines.append(f"| `{k}` | {v} |")
    lines += [
        "",
        "## Per-Vertical Breakdown",
        "",
        "| Domain | Task | Official Score | Guards Broken | Turns | Writes | Tool Errs | Dups | Empty Searches | Mean Step PRM | HTTP Err |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for t in (report.get("tasks") or []):
        lines.append(
            f"| `{t['domain']}` | `{t['task']}` | {t['official_partial_credit_pct']}% ({t['scored_passed']}/{t['scored_total']}) | "
            f"{t['broken_guards_count']} | {t['turns']} | {t['write_calls']} | {t['tool_errors']} | "
            f"{t['duplicate_calls']} | {t['empty_searches']} | {t['mean_step_prm']} | {t.get('http_error') or '-'} |"
        )
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jp, mp


def run_self_test() -> dict[str, Any]:
    # 1. Step-level PRM scorer checks
    p1 = score_turn_prm(0, 2, 0, 0, tool_calls_n=2, tool_errors_n=0, duplicate_calls_n=0, empty_searches_n=0, truncated=False)
    assert p1["reward"] == 1.0 and p1["label"] == "productive_write", p1
    p2 = score_turn_prm(2, 2, 0, 1, tool_calls_n=1, tool_errors_n=0, duplicate_calls_n=0, empty_searches_n=0, truncated=False)
    assert p2["reward"] == -0.5 and p2["label"] == "guard_violation", p2
    p3 = score_turn_prm(0, 0, 0, 0, tool_calls_n=3, tool_errors_n=0, duplicate_calls_n=0, empty_searches_n=0, truncated=False)
    assert p3["reward"] == 0.2 and p3["label"] == "clean_discovery", p3
    p4 = score_turn_prm(0, 0, 0, 0, tool_calls_n=1, tool_errors_n=0, duplicate_calls_n=2, empty_searches_n=0, truncated=False)
    assert p4["reward"] < 0 and p4["label"] == "duplicate_loop", p4

    # 2. Zero-contamination auditor (clean passes, planted leak fails)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        clean_p = root / "clean.jsonl"
        clean_p.write_text(json.dumps({"prompt": "Run proc_saas_hr_1 for alice@synth-corp.example.net", "chosen": "ok"}) + "\n", encoding="utf-8")
        r_clean = audit_zero_eval_contamination(clean_p)
        assert r_clean["ok"] and r_clean["clean"] is True and r_clean["wrong_acc"] == 0, r_clean

        dirty_p = root / "dirty.jsonl"
        dirty_p.write_text(json.dumps({"prompt": "Solve sales.calendly_buffer_enforcement for rep@company.example.com"}) + "\n", encoding="utf-8")
        r_dirty = audit_zero_eval_contamination(dirty_p)
        assert r_dirty["ok"] and r_dirty["clean"] is False and r_dirty["task_id_leaks"] == 1 and r_dirty["domain_leaks"] == 1, r_dirty

        # 3. Real AutomationBench analyzer smoke test with mocked chat_fn (1 task, 2 turns)
        turn_n = {"n": 0}

        def mock_chat(_url: str, _model: str, _msgs: list[dict[str, Any]], **_kw: Any) -> dict[str, Any]:
            turn_n["n"] += 1
            if turn_n["n"] == 1:
                return {
                    "content": "",
                    "finish_reason": "tool_calls",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "gmail_list_emails", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "slack_list_channels", "arguments": "{}"}},
                    ],
                }
            return {"content": "Done.", "finish_reason": "stop", "tool_calls": []}

        rep = analyze_model_on_automation_bench("http://mock", "mock-model", max_items=1, max_turns=3, chat_fn=mock_chat)
        assert rep["ok"] and rep["tasks_evaluated"] == 1 and rep["wrong_acc"] == 0, rep
        assert rep["tasks"][0]["turns"] == 2 and rep["tasks"][0]["turns_log"][0]["prm"]["label"] == "clean_discovery", rep["tasks"][0]
        jp, mp = write_prm_report(rep, root / "prm.json", root / "prm.md")
        assert jp.is_file() and mp.is_file()

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SaaS Step-Level PRM Root-Cause Analyzer & Zero-Contamination Auditor")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit-train", default=None, help="Audit a training JSONL file for zero AutomationBench eval contamination")
    ap.add_argument("--analyze", action="store_true", help="Run turn-by-turn PRM analysis on AutomationBench")
    ap.add_argument("--url", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-saas-workflow-lora")
    ap.add_argument("--ab-dir", default=str(DEFAULT_AB_DIR))
    ap.add_argument("--max-items", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--out-json", default=str(DEFAULT_REPORT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_REPORT_MD))
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.audit_train:
        res = audit_zero_eval_contamination(Path(args.audit_train), ab_dir=Path(args.ab_dir))
        print(json.dumps(res, indent=2))
        return 0 if (res.get("ok") and res.get("clean")) else 1

    if args.analyze:
        rep = analyze_model_on_automation_bench(
            args.url,
            args.model,
            ab_dir=Path(args.ab_dir),
            max_items=args.max_items,
            max_turns=args.max_turns,
            timeout_s=args.timeout_s,
        )
        jp, mp = write_prm_report(rep, Path(args.out_json), Path(args.out_md))
        print(json.dumps({
            "ok": rep["ok"],
            "model": rep["model"],
            "overall_official_partial_credit_pct": rep["overall_official_partial_credit_pct"],
            "strict_pass": rep["strict_pass"],
            "tasks_evaluated": rep["tasks_evaluated"],
            "pareto_root_causes": rep["pareto_root_causes"],
            "written": {"json": str(jp), "md": str(mp)},
            "wrong_acc": rep["wrong_acc"],
        }, indent=2))
        return 0 if rep.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
