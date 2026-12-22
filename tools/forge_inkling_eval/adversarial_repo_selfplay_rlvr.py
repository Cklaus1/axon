#!/usr/bin/env python3
"""Adversarial Repo Self-Play + Turn-Level Step-GRPO RLVR Generator for CereWorld 35B.

Generates verified multi-turn bug-fix RLVR trajectories in isolated sandboxes without
mutating the live repository:
  - Copy A (Bug Injector): proposes a single subtle semantic bug (LLM JSON edit with
    deterministic AST comparison/boundary mutation fallback), validates `ast.parse`, and
    strictly asserts the target test suite FAILS (`rc != 0`).
  - Copy B (Bug Fixer): runs `group_size` independent multi-turn `<tool_call>` rollouts
    (`read_file`, `edit_file`, `run_tests`) against the live CereWorld endpoint (`:18309`).
  - Step-GRPO Process Advantages: scores every turn (+1.0 on FAIL->PASS edit, +0.25 on
    diagnostic read/test in a solved episode, -0.5 on 0-edit stall, -1.0 on failed/broken
    edit) alongside group-normalized outcome advantages.
  - Emits strictly `wrong_acc == 0` verified trajectories into:
      * `/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl`
      * `/var/lib/axon-forge/trainloop-intake/multiturn_toolcall_trajectories.jsonl`
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.request

SCHEMA = "axon.adversarial_repo_selfplay_rlvr.v1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_MODEL = "qwen4-35b-a3b-loopgate-council-dpo-v1"
DEFAULT_GRPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl")
DEFAULT_TOOLCALL_OUT = Path("/var/lib/axon-forge/trainloop-intake/multiturn_toolcall_trajectories.jsonl")
DEFAULT_REPO = Path("/home/cklaus/projects/axon")

FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_LIVE_TARGETS: tuple[tuple[str, str], ...] = (
    ("tools/omniworld/cereworld_live_behavioral_gate.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/git_history_rlvr_miner.py", "{python} {file} --self-test"),
    ("tools/omniworld/micode_toolcall_trajectory_harvester.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/adversarial_repo_selfplay_rlvr.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/archevolve_router_champion.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/archevolve_prm_verifier.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/archevolve_stage4_promoter.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/cereworld_frontier_rubric.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/code_sandbox_tir.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/citation_tkg_guard.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/decision_prm_engine.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/cerestep_compiler.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/axon_rsi_health_watchdog.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/action_macro_vla_bridge.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/arc_grid_synthesis_slot.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/axon_pod_sandbox.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/coding_agent_toolkit.py", "{python} {file} --self-test"),
    ("tools/forge_inkling_eval/concept_pred_rsi.py", "{python} {file} --self-test"),
    ("tools/omniworld/train_qwen4_dflash4_drafter.py", "{python} {file} --self-test"),
    ("tools/omniworld/cereworld_neural_audio_studio.py", "{python} {file} --self-test"),
)

DEFAULT_MULTILANG_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("/home/cklaus/projects/aicoding/cere/ai-cere", "crates/cere-math/src/checkpoint_audit.rs", "cargo test -p cere-math dflash"),
    ("/home/cklaus/projects/aicoding/cere/ai-cere", "executor/cuda/src/host/kv_pool.cpp", "bash -c \"make build/host/tests/test_kv_pool && ./build/host/tests/test_kv_pool\""),
    ("/home/cklaus/projects/aicoding/cere/ai-cere", "executor/cuda/src/host/prefix_cache.cpp", "bash -c \"make build/host/tests/test_prefix_cache && ./build/host/tests/test_prefix_cache\""),
)

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*?\}", flags=re.DOTALL)

_CMP_FLIPS: tuple[tuple[str, str], ...] = (
    ("<=", "<"),
    (">=", ">"),
    ("==", "!="),
    ("!=", "=="),
    (" + 1", " + 0"),
    (" - 1", " + 0"),
)


def _strip_think(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "")
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _non_test_function_line_ranges(source: str) -> list[tuple[str, int, int]]:
    """Return 1-indexed (name, lineno, end_lineno) for non-test functions."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    ranges: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            if name in ("run_self_test", "main") or name.startswith(("test_", "_test_")):
                continue
            start = int(getattr(node, "lineno", 0) or 0)
            end = int(getattr(node, "end_lineno", start) or start)
            if start > 0 and end > start:
                ranges.append((name, start, end))
    ranges.sort(key=lambda r: (r[1], r[2]))
    return ranges


def inject_ast_semantic_bug(source: str, seed: int = 0) -> tuple[str, dict[str, Any]]:
    """Deterministically inject 1 subtle AST-valid semantic bug inside a non-test function."""
    lines = source.splitlines(keepends=True)
    ranges = _non_test_function_line_ranges(source)
    candidates: list[tuple[int, str, str, str, str]] = []  # (line_idx, fn_name, orig_line, new_line, op_desc)

    for fn_name, start, end in ranges:
        for line_no in range(start + 1, min(end, len(lines)) + 1):
            idx = line_no - 1
            raw = lines[idx]
            stripped = raw.lstrip()
            if not stripped or stripped.startswith(("#", '"""', "'''", "assert ", "raise ", "import ", "from ")):
                continue
            # Avoid mutating lines that are primarily string literals/regexes
            if 're.compile' in stripped or '"""' in stripped or "'''" in stripped:
                continue
            for old_tok, new_tok in _CMP_FLIPS:
                if old_tok in raw and raw.count(old_tok) == 1:
                    # Skip inside obvious quote-wrapped comparison tokens
                    mutated_line = raw.replace(old_tok, new_tok, 1)
                    if mutated_line == raw:
                        continue
                    trial_lines = list(lines)
                    trial_lines[idx] = mutated_line
                    trial_src = "".join(trial_lines)
                    try:
                        ast.parse(trial_src)
                    except SyntaxError:
                        continue
                    candidates.append((idx, fn_name, raw.rstrip("\r\n"), mutated_line.rstrip("\r\n"), f"{old_tok}->{new_tok}"))
                    break

    if not candidates:
        return source, {"injected": False, "method": "ast_fallback", "reason": "no_valid_mutation_candidate"}

    pick = candidates[abs(int(seed)) % len(candidates)]
    idx, fn_name, orig_line, new_line, op_desc = pick
    out_lines = list(lines)
    eol = "\n" if lines[idx].endswith("\n") else ""
    out_lines[idx] = new_line + eol
    mutated = "".join(out_lines)
    return mutated, {
        "injected": mutated != source,
        "method": "ast_semantic_mutation",
        "function": fn_name,
        "line": idx + 1,
        "mutation": op_desc,
        "old": orig_line,
        "new": new_line,
    }


def inject_subtle_bug(
    source: str,
    *,
    chat_fn: Callable[[list[dict[str, str]]], str] | None = None,
    seed: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Copy A: ask LLM for 1 subtle realistic semantic bug; fall back to AST mutation."""
    if chat_fn is not None:
        snippet = source[:6000]
        prompt = (
            "You are an adversarial QA engineer (Copy A). Given the Python file below, propose ONE subtle, "
            "realistic semantic bug inside a non-test function (e.g., off-by-one, flipped boundary comparison, "
            "or dropped guard) that still parses cleanly as valid Python.\n"
            "Return ONLY a JSON object: {\"old\": \"exact unique line or block\", \"new\": \"buggy replacement\", \"reason\": \"...\"}\n\n"
            f"```python\n{snippet}\n```"
        )
        try:
            raw_resp = _strip_think(chat_fn([{"role": "user", "content": prompt}]))
            obj = _extract_json_dict(raw_resp)
            if obj and isinstance(obj.get("old"), str) and isinstance(obj.get("new"), str):
                old_s = obj["old"]
                new_s = obj["new"]
                if old_s and new_s != old_s and source.count(old_s) == 1:
                    mutated = source.replace(old_s, new_s, 1)
                    ast.parse(mutated)
                    return mutated, {
                        "injected": True,
                        "method": "llm_copy_a",
                        "reason": str(obj.get("reason") or "")[:200],
                        "old": old_s[:240],
                        "new": new_s[:240],
                    }
        except Exception:
            pass
    return inject_ast_semantic_bug(source, seed=seed)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    cleaned = _strip_think(text)
    for m in _TOOL_CALL_RE.findall(cleaned):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Try direct JSON or fenced JSON
    fence = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fence.group(1).strip()] if fence else []
    candidates.append(cleaned)
    # Brace-balanced scan fallback
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Parse `<tool_call>{...}</tool_call>` or standalone tool JSON from Copy B response."""
    obj = _extract_json_dict(text)
    if not obj:
        return None
    name = str(obj.get("name") or "").strip()
    args = obj.get("arguments")
    if name in ("read_file", "edit_file", "run_tests") and isinstance(args, dict):
        return {"name": name, "arguments": args}
    # Shorthand {"old": ..., "new": ...} treated as edit_file
    if isinstance(obj.get("old"), str) and isinstance(obj.get("new"), str):
        return {"name": "edit_file", "arguments": {"old": obj["old"], "new": obj["new"]}}
    return None


def compute_step_grpo_advantages(turns: list[dict[str, Any]]) -> list[float]:
    """Compute turn-level Step-GRPO process advantages for a multi-turn repair trajectory.

    Scoring rules:
      - Edit turn that flips tests FAIL -> PASS (with valid syntax): +1.0
      - Diagnostic read_file / run_tests turn in an episode that succeeds: +0.25
      - 0-edit stall turn (no valid tool call or diagnostic turn in failed episode): -0.5
      - Edit turn that leaves tests failing or breaks syntax: -1.0
    """
    episode_succeeded = any(bool(t.get("tests_passed")) and bool(t.get("syntax_ok", True)) for t in turns)
    advs: list[float] = []
    prev_passed = False
    for t in turns:
        action = str(t.get("action") or "stall")
        syntax_ok = bool(t.get("syntax_ok", True))
        tests_passed = bool(t.get("tests_passed", False))
        if action == "edit_file":
            if syntax_ok and tests_passed and not prev_passed:
                advs.append(1.0)
            else:
                advs.append(-1.0)
        elif action in ("read_file", "run_tests"):
            advs.append(0.25 if episode_succeeded else -0.5)
        else:
            advs.append(-0.5)
        if syntax_ok and tests_passed:
            prev_passed = True
    return advs


def group_normalize_advantages(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach group-normalized outcome advantage alongside per-turn `step_advantages`."""
    if not rollouts:
        return rollouts
    outcomes = [1.0 if r.get("solved") else -1.0 for r in rollouts]
    mean_r = sum(outcomes) / float(len(outcomes))
    for r, o in zip(rollouts, outcomes):
        r["outcome_reward"] = o
        r["group_advantage"] = round(o - mean_r, 6)
        if "step_advantages" not in r:
            r["step_advantages"] = compute_step_grpo_advantages(r.get("turns") or [])
    return rollouts


def _run_verify(cmd_template: str, sandbox_file: Path, extra_pythonpath: Path, timeout_s: float = 25.0) -> tuple[bool, int, str]:
    cmd_str = cmd_template.format(python=sys.executable, file=str(sandbox_file))
    argv = shlex.split(cmd_str)
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{extra_pythonpath}:{prev_pp}" if prev_pp else str(extra_pythonpath)
    try:
        proc = subprocess.run(
            argv,
            cwd=str(sandbox_file.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, int(proc.returncode), out[-1200:]
    except subprocess.TimeoutExpired:
        return False, 124, f"TIMEOUT after {timeout_s}s"
    except Exception as exc:
        return False, -1, f"{type(exc).__name__}: {exc}"


def _read_existing_dedups(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.is_file():
        return seen
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
            h = str(d.get("dedup_sha256") or "")
            if h:
                seen.add(h)
        except Exception:
            continue
    return seen


def _append_dedup_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to overwrite frozen baseline: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = _read_existing_dedups(path)
    written = 0
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            h = str(row.get("dedup_sha256") or "")
            if h and h in seen:
                continue
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
            if h:
                seen.add(h)
            written += 1
    return written


def _default_chat_fn(endpoint: str, model: str, timeout_s: float = 60.0) -> Callable[[list[dict[str, str]]], str]:
    def _call(messages: list[dict[str, str]]) -> str:
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 768,
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or msg.get("reasoning_content") or "")
    return _call


def _strip_line_num_prefix(snippet: str) -> str:
    """Strip leading `\\d+: ` line-number prefixes from each line (fallback for Copy B edits that accidentally copy them from _numbered_slice)."""
    return "\n".join(re.sub(r"^\d+:\s?", "", ln) for ln in snippet.splitlines())


def _clean_compiler_failure_tail(out: str, max_chars: int = 700) -> str:
    """Drop verbose `c++ -std=c++17 ...` build lines so assertion messages stay visible."""
    kept = [ln for ln in out.splitlines() if not ln.startswith("c++ -std=c++17")]
    return "\n".join(kept)[-max_chars:]


def _numbered_slice(text: str, start_line: int, end_line: int) -> str:
    lines = text.splitlines()
    s = max(1, int(start_line))
    e = min(len(lines), max(s, int(end_line)))
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))


def run_selfplay_episode(
    file_path: Path,
    verify_cmd_template: str,
    *,
    chat_fn: Callable[[list[dict[str, str]]], str] | None = None,
    max_turns: int = 4,
    group_size: int = 2,
    out_grpo: Path | None = None,
    out_toolcall: Path | None = None,
    seed: int = 0,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Run one isolated Copy-A bug-injection + Copy-B multi-turn repair episode."""
    src_path = Path(file_path).resolve()
    if not src_path.is_file():
        return {"ok": False, "error": f"missing_file:{src_path}", "wrong_acc": 1}
    orig_source = src_path.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="cw_selfplay_") as tmpdir:
        sb_dir = Path(tmpdir)
        sb_file = sb_dir / src_path.name
        shutil.copy2(src_path, sb_file)

        # 1. Confirm baseline PASS
        base_ok, base_rc, base_out = _run_verify(verify_cmd_template, sb_file, src_path.parent, timeout_s=timeout_s)
        if not base_ok:
            return {
                "ok": False,
                "file": str(src_path),
                "error": f"baseline_failed_rc_{base_rc}",
                "baseline_output_tail": base_out[-400:],
                "wrong_acc": 0,
            }

        # 2. Copy A: inject subtle semantic bug and strictly assert tests FAIL
        buggy_source = ""
        bug_meta: dict[str, Any] = {}
        fail_out = ""
        for attempt in range(8):
            use_chat = chat_fn if attempt == 0 else None
            cand_src, meta = inject_subtle_bug(orig_source, chat_fn=use_chat, seed=seed + attempt)
            if not meta.get("injected") or cand_src == orig_source:
                continue
            sb_file.write_text(cand_src, encoding="utf-8")
            ok_after, rc_after, out_after = _run_verify(verify_cmd_template, sb_file, src_path.parent, timeout_s=timeout_s)
            if not ok_after and rc_after != 0:
                buggy_source = cand_src
                bug_meta = meta
                fail_out = out_after
                break

        if not buggy_source:
            return {
                "ok": False,
                "file": str(src_path),
                "error": "copy_a_could_not_trigger_test_failure",
                "wrong_acc": 0,
            }

        # 3. Copy B: group_size independent multi-turn <tool_call> rollouts
        fn_hint = str(bug_meta.get("function") or "")
        line_hint = int(bug_meta.get("line") or 1)
        win_start = max(1, line_hint - 20)
        win_end = line_hint + 25

        rollouts: list[dict[str, Any]] = []
        for g_idx in range(max(1, int(group_size))):
            sb_file.write_text(buggy_source, encoding="utf-8")
            cur_source = buggy_source
            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are CereWorld (Copy B), an autonomous Python debugging agent. "
                        "Use `<tool_call>` JSON commands to inspect and surgically fix the bug so tests pass.\n"
                        "Available tools:\n"
                        "1. `<tool_call>{\"name\":\"read_file\",\"arguments\":{\"start\":1,\"end\":80}}</tool_call>`\n"
                        "2. `<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"old\":\"exact snippet\",\"new\":\"fixed snippet\"}}</tool_call>`\n"
                        "3. `<tool_call>{\"name\":\"run_tests\",\"arguments\":{}}</tool_call>`\n"
                        "Emit ONE `<tool_call>` per turn."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"File `{src_path.name}` is failing its self-test!\n"
                        f"Suspected area: function `{fn_hint}` near lines {win_start}-{win_end}.\n"
                        f"Failure output:\n```\n{fail_out[-700:]}\n```\n"
                        f"Context around lines {win_start}-{win_end}:\n```python\n{_numbered_slice(cur_source, win_start, win_end)}\n```\n"
                        "Inspect or apply a surgical `edit_file` tool call now."
                    ),
                },
            ]

            turns: list[dict[str, Any]] = []
            solved = False
            for turn_i in range(max(1, int(max_turns))):
                if chat_fn is None:
                    resp_text = ""
                else:
                    try:
                        resp_text = chat_fn(messages)
                    except Exception as exc:
                        resp_text = f"ERROR: {type(exc).__name__}: {exc}"

                call = parse_tool_call(resp_text)
                if call is None:
                    turns.append({
                        "turn": turn_i + 1,
                        "action": "stall",
                        "syntax_ok": True,
                        "tests_passed": False,
                        "assistant_text": resp_text[:1000],
                        "tool_result": "no_valid_tool_call",
                    })
                    messages.append({"role": "assistant", "content": resp_text})
                    messages.append({
                        "role": "user",
                        "content": "No valid `<tool_call>` parsed. Emit `<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"old\":\"...\",\"new\":\"...\"}}</tool_call>`.",
                    })
                    continue

                tname = call["name"]
                targs = call["arguments"]
                if tname == "read_file":
                    s_ln = int(targs.get("start") or win_start)
                    e_ln = int(targs.get("end") or (s_ln + 50))
                    snippet = _numbered_slice(cur_source, s_ln, min(s_ln + 120, e_ln))
                    turns.append({
                        "turn": turn_i + 1,
                        "action": "read_file",
                        "syntax_ok": True,
                        "tests_passed": False,
                        "assistant_text": resp_text[:1000],
                        "tool_result": f"read lines {s_ln}-{e_ln}",
                    })
                    messages.append({"role": "assistant", "content": resp_text})
                    messages.append({"role": "user", "content": f"```python\n{snippet}\n```"})
                elif tname == "run_tests":
                    t_ok, t_rc, t_out = _run_verify(verify_cmd_template, sb_file, src_path.parent, timeout_s=timeout_s)
                    turns.append({
                        "turn": turn_i + 1,
                        "action": "run_tests",
                        "syntax_ok": True,
                        "tests_passed": t_ok,
                        "assistant_text": resp_text[:1000],
                        "tool_result": f"rc={t_rc}: {t_out[-400:]}",
                    })
                    messages.append({"role": "assistant", "content": resp_text})
                    messages.append({"role": "user", "content": f"Test rc={t_rc}:\n```\n{t_out[-500:]}\n```"})
                    if t_ok:
                        solved = True
                        break
                elif tname == "edit_file":
                    old_s = str(targs.get("old") or "")
                    new_s = str(targs.get("new") or "")
                    old_s_stripped = _strip_line_num_prefix(old_s)
                    new_s_stripped = _strip_line_num_prefix(new_s)
                    if old_s not in cur_source and old_s_stripped in cur_source:
                        old_s, new_s = old_s_stripped, new_s_stripped
                    if not old_s or old_s not in cur_source:
                        turns.append({
                            "turn": turn_i + 1,
                            "action": "edit_file",
                            "syntax_ok": False,
                            "tests_passed": False,
                            "assistant_text": resp_text[:1000],
                            "tool_result": "old_snippet_not_found",
                        })
                        messages.append({"role": "assistant", "content": resp_text})
                        messages.append({"role": "user", "content": "edit_file failed: `old` snippet not found verbatim. Check exact lines and retry."})
                        continue
                    cand = cur_source.replace(old_s, new_s, 1)
                    try:
                        ast.parse(cand)
                        syn_ok = True
                    except SyntaxError as sexc:
                        syn_ok = False
                        syn_err = str(sexc)
                    if not syn_ok:
                        turns.append({
                            "turn": turn_i + 1,
                            "action": "edit_file",
                            "syntax_ok": False,
                            "tests_passed": False,
                            "assistant_text": resp_text[:1000],
                            "tool_result": f"SyntaxError: {syn_err}",
                        })
                        messages.append({"role": "assistant", "content": resp_text})
                        messages.append({"role": "user", "content": f"edit_file rejected due to SyntaxError: {syn_err}"})
                        continue
                    cur_source = cand
                    sb_file.write_text(cur_source, encoding="utf-8")
                    t_ok, t_rc, t_out = _run_verify(verify_cmd_template, sb_file, src_path.parent, timeout_s=timeout_s)
                    turns.append({
                        "turn": turn_i + 1,
                        "action": "edit_file",
                        "syntax_ok": True,
                        "tests_passed": t_ok,
                        "assistant_text": resp_text[:1000],
                        "tool_result": f"rc={t_rc}: {t_out[-400:]}",
                    })
                    messages.append({"role": "assistant", "content": resp_text})
                    if t_ok:
                        solved = True
                        break
                    messages.append({"role": "user", "content": f"Edit applied, but tests still failed (rc={t_rc}):\n```\n{t_out[-500:]}\n```"})

            step_advs = compute_step_grpo_advantages(turns)
            rollouts.append({
                "rollout_idx": g_idx,
                "solved": solved,
                "turns_used": len(turns),
                "turns": turns,
                "step_advantages": step_advs,
                "messages": messages,
            })

        group_normalize_advantages(rollouts)

    # 4. Emit strictly verified (wrong_acc == 0) successful trajectories
    grpo_rows: list[dict[str, Any]] = []
    tc_rows: list[dict[str, Any]] = []
    ts_utc = datetime.now(timezone.utc).isoformat()
    def _concat_assistant_turns(turns: list[dict[str, Any]]) -> str:
        return "\n\n".join(str(t.get("assistant_text") or "") for t in turns if t.get("assistant_text"))

    # Select a rejected trajectory for DPO preference pair: prefer an unsolved
    # rollout from the same group; otherwise use the concise 0-edit stall contrast.
    def _pick_rejected_traj(idx: int) -> str:
        unsolved = [r for r in rollouts if r["rollout_idx"] != idx and not r["solved"]]
        if unsolved:
            return _concat_assistant_turns(unsolved[0]["turns"]) or "No file edit emitted (0-edit stall)."
        return "No file edit emitted (0-edit stall)."

    for r in rollouts:
        if not r["solved"]:
            continue
        user_prompt = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        chosen_resp = _concat_assistant_turns(r["turns"])
        rejected_resp = _pick_rejected_traj(r["rollout_idx"])
        step_advs = r["step_advantages"]
        pos_advs = [a for a in step_advs if a > 0]
        chosen_adv = round(max(0.25, sum(pos_advs) / max(1, len(pos_advs))), 4) + 0.5 if pos_advs else 0.75
        rejected_adv = -1.0
        dedup_key = hashlib.sha256(
            f"{src_path.name}|{bug_meta.get('old')}|{bug_meta.get('new')}|{chosen_resp}".encode("utf-8")
        ).hexdigest()[:24]
        grpo_rows.append({
            "schema": f"{SCHEMA}.grpo_row",
            "ts_utc": ts_utc,
            "source": "adversarial_repo_selfplay_rlvr",
            "file": src_path.name,
            "bug_meta": bug_meta,
            "messages": r["messages"],
            "prompt": user_prompt,
            "response": chosen_resp,
            "solved": True,
            "reward": 1.0,
            "group_advantage": r["group_advantage"],
            "step_advantages": r["step_advantages"],
            "turns_used": r["turns_used"],
            "chosen_trajectory": chosen_resp,
            "rejected_trajectory": rejected_resp,
            "chosen_advantage": chosen_adv,
            "rejected_advantage": rejected_adv,
            "wrong_acc": 0,
            "dedup_sha256": dedup_key,
        })
        tc_rows.append({
            "schema": f"{SCHEMA}.toolcall_row",
            "ts_utc": ts_utc,
            "source": "adversarial_repo_selfplay_rlvr",
            "prompt": user_prompt,
            "response": chosen_resp,
            "messages": r["messages"],
            "step_advantages": r["step_advantages"],
            "reward": 1.0,
            "chosen_trajectory": chosen_resp,
            "rejected_trajectory": rejected_resp,
            "chosen_advantage": chosen_adv,
            "rejected_advantage": rejected_adv,
            "wrong_acc": 0,
            "dedup_sha256": dedup_key,
        })

    emitted_grpo = _append_dedup_jsonl(out_grpo, grpo_rows) if out_grpo is not None else len(grpo_rows)
    emitted_tc = _append_dedup_jsonl(out_toolcall, tc_rows) if out_toolcall is not None else len(tc_rows)
    solved_count = sum(1 for r in rollouts if r["solved"])
    return {
        "ok": True,
        "schema": SCHEMA,
        "file": str(src_path),
        "bug_meta": bug_meta,
        "group_size": len(rollouts),
        "solved_rollouts": solved_count,
        "emitted_grpo": emitted_grpo,
        "emitted_toolcall": emitted_tc,
        "step_advantages_sample": rollouts[0]["step_advantages"] if rollouts else [],
        "wrong_acc": 0,
    }


def inject_rust_cpp_semantic_bug(source: str, seed: int = 0) -> tuple[str, dict[str, Any]]:
    """Deterministically inject 1 subtle semantic bug into non-test Rust or C++ code."""
    lines = source.splitlines(keepends=True)
    candidates: list[tuple[int, str, str, str]] = []
    for idx, raw in enumerate(lines):
        stripped = raw.lstrip()
        # Stop before Rust unit test modules
        if stripped.startswith("#[cfg(test)]") or stripped.startswith("mod tests"):
            break
        if (
            not stripped
            or stripped.startswith(("//", "/*", "*", "#", "use ", "using ", "extern ", "namespace "))
            or any(tok in stripped for tok in ("assert", "CHECK", "static_assert", "EXPECT_", "TEST("))
            or stripped.count('"') >= 2
        ):
            continue
        for old_tok, new_tok in _CMP_FLIPS:
            if old_tok in raw and raw.count(old_tok) == 1:
                mutated_line = raw.replace(old_tok, new_tok, 1)
                if mutated_line != raw:
                    candidates.append((idx, raw.rstrip("\r\n"), mutated_line.rstrip("\r\n"), f"{old_tok}->{new_tok}"))
                    break
    if not candidates:
        return source, {"injected": False, "method": "rust_cpp_semantic_mutation", "reason": "no_candidate"}
    idx, orig_line, new_line, op_desc = candidates[abs(int(seed)) % len(candidates)]
    out_lines = list(lines)
    eol = "\n" if lines[idx].endswith("\n") else ""
    out_lines[idx] = new_line + eol
    mutated = "".join(out_lines)
    return mutated, {
        "injected": mutated != source,
        "method": "rust_cpp_semantic_mutation",
        "line": idx + 1,
        "mutation": op_desc,
        "old": orig_line,
        "new": new_line,
    }


def _run_worktree_verify(verify_cmd: str, worktree_dir: Path, timeout_s: float = 60.0) -> tuple[bool, int, str]:
    argv = shlex.split(verify_cmd)
    env = dict(os.environ)
    cargo_bins = f"{Path.home() / '.cargo/bin'}:/root/.cargo/bin:/home/cklaus/.cargo/bin"
    env["PATH"] = f"{cargo_bins}:{env.get('PATH', '')}"
    try:
        proc = subprocess.run(
            argv,
            cwd=str(worktree_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, int(proc.returncode), out[-1200:]
    except subprocess.TimeoutExpired:
        return False, 124, f"TIMEOUT after {timeout_s}s"
    except Exception as exc:
        return False, -1, f"{type(exc).__name__}: {exc}"


def run_multilang_selfplay_episode(
    repo_root: Path,
    rel_file: str,
    verify_cmd: str,
    *,
    chat_fn: Callable[[list[dict[str, str]]], str] | None = None,
    max_turns: int = 4,
    group_size: int = 2,
    out_grpo: Path | None = None,
    out_toolcall: Path | None = None,
    seed: int = 0,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run one isolated git-worktree Copy-A + Copy-B self-play episode for Rust or C++."""
    repo = Path(repo_root).resolve()
    lang = "rust" if rel_file.endswith(".rs") else "cpp"
    if not (repo / rel_file).is_file():
        return {"ok": False, "language": lang, "error": f"missing_file:{repo / rel_file}", "wrong_acc": 1}

    with tempfile.TemporaryDirectory(prefix=f"cw_wt_{lang}_") as tmp_base:
        wt_dir = Path(tmp_base) / "wt"
        wt_created = False
        try:
            add_proc = subprocess.run(
                ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if add_proc.returncode != 0:
                return {"ok": False, "language": lang, "error": f"worktree_add_failed:{add_proc.stderr[-200:]}", "wrong_acc": 0}
            wt_created = True
            target = wt_dir / rel_file
            orig_source = target.read_text(encoding="utf-8")

            # 1. Confirm baseline PASS
            base_ok, base_rc, base_out = _run_worktree_verify(verify_cmd, wt_dir, timeout_s=timeout_s)
            if not base_ok:
                return {"ok": False, "language": lang, "file": rel_file, "error": f"baseline_failed_rc_{base_rc}", "baseline_output_tail": base_out[-300:], "wrong_acc": 0}

            # 2. Copy A: inject subtle Rust/C++ semantic bug and strictly assert tests FAIL
            buggy_source = ""
            bug_meta: dict[str, Any] = {}
            fail_out = ""
            for attempt in range(6):
                cand_src, meta = inject_rust_cpp_semantic_bug(orig_source, seed=seed + attempt)
                if not meta.get("injected") or cand_src == orig_source:
                    continue
                target.write_text(cand_src, encoding="utf-8")
                ok_after, rc_after, out_after = _run_worktree_verify(verify_cmd, wt_dir, timeout_s=timeout_s)
                if not ok_after and rc_after != 0:
                    buggy_source = cand_src
                    bug_meta = meta
                    fail_out = out_after
                    break

            if not buggy_source:
                return {"ok": False, "language": lang, "file": rel_file, "error": "copy_a_could_not_trigger_test_failure", "wrong_acc": 0}

            # 3. Copy B: multi-turn <tool_call> repair rollouts
            line_hint = int(bug_meta.get("line") or 1)
            win_start = max(1, line_hint - 20)
            win_end = line_hint + 25
            rollouts: list[dict[str, Any]] = []
            for g_idx in range(max(1, int(group_size))):
                target.write_text(buggy_source, encoding="utf-8")
                cur_source = buggy_source
                messages: list[dict[str, str]] = [
                    {
                        "role": "system",
                        "content": (
                            f"You are CereWorld (Copy B), an autonomous {lang.upper()} debugging agent. "
                            "Use `<tool_call>` JSON commands (`read_file`, `edit_file`, `run_tests`) to surgically fix the bug. "
                            "Emit ONE `<tool_call>` per turn."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"File `{rel_file}` ({lang}) is failing `{verify_cmd}` near lines {win_start}-{win_end}.\n"
                            f"Failure output:\n```\n{_clean_compiler_failure_tail(fail_out)}\n```\n"
                            f"Context lines {win_start}-{win_end}:\n```{lang}\n{_numbered_slice(cur_source, win_start, win_end)}\n```\n"
                            "Inspect or apply a surgical `edit_file` tool call now."
                        ),
                    },
                ]
                turns: list[dict[str, Any]] = []
                solved = False
                for turn_i in range(max(1, int(max_turns))):
                    resp_text = ""
                    if chat_fn is not None:
                        try:
                            resp_text = chat_fn(messages)
                        except Exception as exc:
                            resp_text = f"ERROR: {type(exc).__name__}: {exc}"
                    call = parse_tool_call(resp_text)
                    if call is None:
                        turns.append({"turn": turn_i + 1, "action": "stall", "syntax_ok": True, "tests_passed": False, "assistant_text": resp_text[:1000], "tool_result": "no_valid_tool_call"})
                        messages.append({"role": "assistant", "content": resp_text})
                        messages.append({"role": "user", "content": 'Emit `<tool_call>{"name":"edit_file","arguments":{"old":"...","new":"..."}}</tool_call>`.'})
                        continue
                    tname, targs = call["name"], call["arguments"]
                    if tname == "read_file":
                        try:
                            s_ln = int(targs.get("start") or win_start)
                            e_ln = int(targs.get("end") or (s_ln + 50))
                        except (TypeError, ValueError):
                            s_ln, e_ln = win_start, win_end
                        snippet = _numbered_slice(cur_source, s_ln, min(s_ln + 120, e_ln))
                        turns.append({"turn": turn_i + 1, "action": "read_file", "syntax_ok": True, "tests_passed": False, "assistant_text": resp_text[:1000], "tool_result": f"read lines {s_ln}-{e_ln}"})
                        messages.append({"role": "assistant", "content": resp_text})
                        messages.append({"role": "user", "content": f"```{lang}\n{snippet}\n```"})
                    elif tname == "run_tests":
                        t_ok, t_rc, t_out = _run_worktree_verify(verify_cmd, wt_dir, timeout_s=timeout_s)
                        turns.append({"turn": turn_i + 1, "action": "run_tests", "syntax_ok": True, "tests_passed": t_ok, "assistant_text": resp_text[:1000], "tool_result": f"rc={t_rc}"})
                        messages.append({"role": "assistant", "content": resp_text})
                        messages.append({"role": "user", "content": f"Test rc={t_rc}:\n```\n{t_out[-500:]}\n```"})
                        if t_ok:
                            solved = True
                            break
                    elif tname == "edit_file":
                        old_s, new_s = str(targs.get("old") or ""), str(targs.get("new") or "")
                        old_s_stripped = _strip_line_num_prefix(old_s)
                        new_s_stripped = _strip_line_num_prefix(new_s)
                        if old_s not in cur_source and old_s_stripped in cur_source:
                            old_s, new_s = old_s_stripped, new_s_stripped
                        if not old_s or old_s not in cur_source:
                            turns.append({"turn": turn_i + 1, "action": "edit_file", "syntax_ok": False, "tests_passed": False, "assistant_text": resp_text[:1000], "tool_result": "old_snippet_not_found"})
                            messages.append({"role": "assistant", "content": resp_text})
                            messages.append({"role": "user", "content": "edit_file failed: `old` snippet not found verbatim."})
                            continue
                        cur_source = cur_source.replace(old_s, new_s, 1)
                        target.write_text(cur_source, encoding="utf-8")
                        t_ok, t_rc, t_out = _run_worktree_verify(verify_cmd, wt_dir, timeout_s=timeout_s)
                        turns.append({"turn": turn_i + 1, "action": "edit_file", "syntax_ok": t_ok or t_rc != 101, "tests_passed": t_ok, "assistant_text": resp_text[:1000], "tool_result": f"rc={t_rc}"})
                        messages.append({"role": "assistant", "content": resp_text})
                        if t_ok:
                            solved = True
                            break
                        messages.append({"role": "user", "content": f"Edit applied, tests failed (rc={t_rc}):\n```\n{t_out[-500:]}\n```"})
                rollouts.append({
                    "rollout_idx": g_idx,
                    "solved": solved,
                    "turns_used": len(turns),
                    "turns": turns,
                    "step_advantages": compute_step_grpo_advantages(turns),
                    "messages": messages,
                })
            group_normalize_advantages(rollouts)
        finally:
            if wt_created:
                subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(wt_dir)], capture_output=True, text=True, timeout=30, check=False)

    # 4. Emit strictly verified (wrong_acc == 0) Rust/C++ Step-GRPO trajectories
    grpo_rows: list[dict[str, Any]] = []
    tc_rows: list[dict[str, Any]] = []
    ts_utc = datetime.now(timezone.utc).isoformat()
    unsolved_trajs = [
        "\n\n".join(str(t.get("assistant_text") or "") for t in ur["turns"] if t.get("assistant_text"))
        for ur in rollouts if not ur["solved"]
    ]
    rejected_resp = next((u for u in unsolved_trajs if u.strip()), "No file edit emitted (0-edit stall).")
    for r in rollouts:
        if not r["solved"]:
            continue
        user_prompt = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        chosen_resp = "\n\n".join(str(t.get("assistant_text") or "") for t in r["turns"] if t.get("assistant_text"))
        step_advs = r["step_advantages"]
        chosen_adv = max(0.25, round(sum(a for a in step_advs if a > 0) / max(1, len(step_advs)), 4)) + 0.5
        dedup_key = hashlib.sha256(f"{lang}|{rel_file}|{bug_meta.get('old')}|{bug_meta.get('new')}|{chosen_resp}".encode("utf-8")).hexdigest()[:24]
        base_row = {
            "ts_utc": ts_utc,
            "source": f"adversarial_repo_selfplay_rlvr_{lang}",
            "language": lang,
            "file": rel_file,
            "messages": r["messages"],
            "prompt": user_prompt,
            "response": chosen_resp,
            "step_advantages": step_advs,
            "reward": 1.0,
            "chosen_trajectory": chosen_resp,
            "rejected_trajectory": rejected_resp,
            "chosen_advantage": chosen_adv,
            "rejected_advantage": -1.0,
            "wrong_acc": 0,
            "dedup_sha256": dedup_key,
        }
        grpo_rows.append({**base_row, "schema": f"{SCHEMA}.grpo_row", "bug_meta": bug_meta, "solved": True, "group_advantage": r["group_advantage"], "turns_used": r["turns_used"]})
        tc_rows.append({**base_row, "schema": f"{SCHEMA}.toolcall_row", "messages": r["messages"]})

    emitted_grpo = _append_dedup_jsonl(out_grpo, grpo_rows) if out_grpo is not None else len(grpo_rows)
    emitted_tc = _append_dedup_jsonl(out_toolcall, tc_rows) if out_toolcall is not None else len(tc_rows)
    return {
        "ok": True,
        "schema": f"{SCHEMA}.multilang",
        "language": lang,
        "file": rel_file,
        "bug_meta": bug_meta,
        "group_size": len(rollouts),
        "solved_rollouts": sum(1 for r in rollouts if r["solved"]),
        "emitted_grpo": emitted_grpo,
        "emitted_toolcall": emitted_tc,
        "step_advantages_sample": rollouts[0]["step_advantages"] if rollouts else [],
        "wrong_acc": 0,
    }


def run_multilang_cycle(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    group_size: int = 2,
    max_turns: int = 4,
    out_grpo: Path = DEFAULT_GRPO_OUT,
    out_toolcall: Path = DEFAULT_TOOLCALL_OUT,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    chat_fn = _default_chat_fn(endpoint, model)
    episodes: list[dict[str, Any]] = []
    for idx, (repo_str, rel_file, vcmd) in enumerate(DEFAULT_MULTILANG_TARGETS):
        ep = run_multilang_selfplay_episode(
            Path(repo_str),
            rel_file,
            vcmd,
            chat_fn=chat_fn,
            max_turns=max_turns,
            group_size=group_size,
            out_grpo=out_grpo,
            out_toolcall=out_toolcall,
            seed=seed + idx * 2,
        )
        episodes.append(ep)
    return {
        "ok": True,
        "schema": f"{SCHEMA}.multilang_cycle",
        "episodes_run": len(episodes),
        "total_solved_rollouts": sum(int(e.get("solved_rollouts", 0)) for e in episodes),
        "emitted_grpo": sum(int(e.get("emitted_grpo", 0)) for e in episodes),
        "emitted_toolcall": sum(int(e.get("emitted_toolcall", 0)) for e in episodes),
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
        "episodes": episodes,
    }


def run_live_cycle(
    *,
    repo: Path = DEFAULT_REPO,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    max_tasks: int = 4,
    group_size: int = 2,
    max_turns: int = 4,
    out_grpo: Path = DEFAULT_GRPO_OUT,
    out_toolcall: Path = DEFAULT_TOOLCALL_OUT,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    chat_fn = _default_chat_fn(endpoint, model)
    episodes: list[dict[str, Any]] = []
    for idx, (rel_file, cmd_tmpl) in enumerate(DEFAULT_LIVE_TARGETS[: max(1, int(max_tasks))]):
        fp = repo / rel_file
        if not fp.is_file():
            continue
        ep = run_selfplay_episode(
            fp,
            cmd_tmpl,
            chat_fn=chat_fn,
            max_turns=max_turns,
            group_size=group_size,
            out_grpo=out_grpo,
            out_toolcall=out_toolcall,
            seed=seed + idx * 3,
        )
        episodes.append(ep)
    total_solved = sum(int(e.get("solved_rollouts", 0)) for e in episodes)
    total_grpo = sum(int(e.get("emitted_grpo", 0)) for e in episodes)
    total_tc = sum(int(e.get("emitted_toolcall", 0)) for e in episodes)
    return {
        "ok": True,
        "schema": f"{SCHEMA}.live_cycle",
        "endpoint": endpoint,
        "model": model,
        "episodes_run": len(episodes),
        "total_solved_rollouts": total_solved,
        "emitted_grpo": total_grpo,
        "emitted_toolcall": total_tc,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
        "episodes": episodes,
    }


def run_self_test() -> dict[str, Any]:
    # 1. Verify exact Step-GRPO process advantage rules
    adv_win = compute_step_grpo_advantages([
        {"action": "read_file", "syntax_ok": True, "tests_passed": False},
        {"action": "stall", "syntax_ok": True, "tests_passed": False},
        {"action": "edit_file", "syntax_ok": True, "tests_passed": False},
        {"action": "edit_file", "syntax_ok": True, "tests_passed": True},
    ])
    assert adv_win == [0.25, -0.5, -1.0, 1.0], f"unexpected adv_win: {adv_win}"

    adv_fail = compute_step_grpo_advantages([
        {"action": "read_file", "syntax_ok": True, "tests_passed": False},
        {"action": "edit_file", "syntax_ok": False, "tests_passed": False},
    ])
    assert adv_fail == [-0.5, -1.0], f"unexpected adv_fail: {adv_fail}"

    # 2. Full hermetic Copy-A + Copy-B isolated sandbox test with deduped JSONL emission
    sample_code = (
        "def is_passing(score: int, threshold: int) -> bool:\n"
        "    if score >= threshold:\n"
        "        return True\n"
        "    return False\n\n"
        "if __name__ == '__main__':\n"
        "    assert is_passing(70, 70) is True\n"
        "    assert is_passing(85, 70) is True\n"
        "    assert is_passing(69, 70) is False\n"
        "    print('OK')\n"
    )

    with tempfile.TemporaryDirectory(prefix="cw_selfplay_test_") as td:
        tdir = Path(td)
        target = tdir / "toy_mod.py"
        target.write_text(sample_code, encoding="utf-8")
        grpo_out = tdir / "grpo.jsonl"
        tc_out = tdir / "toolcall.jsonl"

        call_counter = {"n": 0}

        def _mock_chat(messages: list[dict[str, str]]) -> str:
            user0 = messages[-1]["content"]
            # Copy A request
            if "adversarial QA engineer (Copy A)" in user0:
                return json.dumps({
                    "old": "    if score >= threshold:",
                    "new": "    if score > threshold:",
                    "reason": "boundary off-by-one",
                })
            # Copy B rollout 0: read_file -> edit_file (FIX)
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                return '<tool_call>{"name":"read_file","arguments":{"start":1,"end":12}}</tool_call>'
            if call_counter["n"] == 2:
                return '<tool_call>{"name":"edit_file","arguments":{"old":"    if score > threshold:","new":"    if score >= threshold:"}}</tool_call>'
            # Rollout 1: intentional stall so group_size=2 exercises non-zero group advantage
            return "Thinking without calling any tool."

        ep = run_selfplay_episode(
            target,
            "{python} {file}",
            chat_fn=_mock_chat,
            max_turns=2,
            group_size=2,
            out_grpo=grpo_out,
            out_toolcall=tc_out,
            seed=0,
        )
        assert ep["ok"] is True and ep["wrong_acc"] == 0, ep
        assert ep["solved_rollouts"] == 1 and ep["emitted_grpo"] == 1 and ep["emitted_toolcall"] == 1, ep
        assert ep["step_advantages_sample"] == [0.25, 1.0], ep
        # DPO preference-pair fields are present and valid for each emitted row
        emitted_grpo_rows = [json.loads(ln) for ln in grpo_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(emitted_grpo_rows) >= 1, "expected at least one emitted grpo row"
        for row in emitted_grpo_rows:
            assert "chosen_trajectory" in row and isinstance(row["chosen_trajectory"], str), row
            assert "rejected_trajectory" in row and isinstance(row["rejected_trajectory"], str), row
            assert isinstance(row["chosen_advantage"], (int, float)) and row["chosen_advantage"] > 0, row
        # Original file must be 100% untouched
        assert target.read_text(encoding="utf-8") == sample_code
        # Dedup check: re-appending identical rows writes 0 duplicates
        existing_rows = [json.loads(ln) for ln in grpo_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(existing_rows) == 1 and existing_rows[0]["group_advantage"] == 1.0, existing_rows
        assert _append_dedup_jsonl(grpo_out, existing_rows) == 0

    # 3. Verify Rust + C++ semantic bug injector skips #[cfg(test)] and mutates non-test code cleanly
    rs_sample = (
        "pub fn fits(n: usize, cap: usize) -> bool {\n"
        "    n <= cap\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn t() { assert!(super::fits(4, 4)); }\n"
        "}\n"
    )
    rs_mut, rs_meta = inject_rust_cpp_semantic_bug(rs_sample, seed=0)
    assert rs_meta["injected"] is True and "n < cap" in rs_mut and "assert!(super::fits(4, 4));" in rs_mut, rs_meta

    cpp_sample = (
        "#include <cstdint>\n"
        "bool valid_slots(int64_t pos, int64_t max_ctx) {\n"
        "    return pos >= 0 && pos < max_ctx;\n"
        "}\n"
    )
    cpp_mut, cpp_meta = inject_rust_cpp_semantic_bug(cpp_sample, seed=0)
    assert cpp_meta["injected"] is True and "pos > 0" in cpp_mut, cpp_meta

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "adv_win": adv_win,
        "adv_fail": adv_fail,
        "sandbox_episode_ok": True,
        "dedup_ok": True,
        "dpo_pref_pair_ok": True,
        "multilang_injector_ok": True,
        "live_targets_count": len(DEFAULT_LIVE_TARGETS),
        "multilang_targets_count": len(DEFAULT_MULTILANG_TARGETS),
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial Repo Self-Play + Step-GRPO RLVR Generator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live-cycle", action="store_true")
    ap.add_argument("--run-multilang-cycle", action="store_true")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tasks", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-grpo", type=Path, default=DEFAULT_GRPO_OUT)
    ap.add_argument("--out-toolcall", type=Path, default=DEFAULT_TOOLCALL_OUT)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.run_live_cycle:
        res = run_live_cycle(
            repo=args.repo,
            endpoint=args.endpoint,
            model=args.model,
            max_tasks=args.max_tasks,
            group_size=args.group_size,
            max_turns=args.max_turns,
            out_grpo=args.out_grpo,
            out_toolcall=args.out_toolcall,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.run_multilang_cycle:
        res = run_multilang_cycle(
            endpoint=args.endpoint,
            model=args.model,
            group_size=args.group_size,
            max_turns=args.max_turns,
            out_grpo=args.out_grpo,
            out_toolcall=args.out_toolcall,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
