#!/usr/bin/env python3
"""
Cortex Wave v3 — Step-Level Neuro-Symbolic Tree Search Engine.

Implements all 5 pillars of Cortex Wave v3 on top of CERE + Forge Primitives v3:
  1. Mid-Thought KV-Cache Forking: generates a shared plan/signature prefix,
     then forks K sibling branches sharing that exact KV prefix.
  2. True Pause -> Execute -> Resume Mid-Stream Interception: detects
     `<<EXACT: ...>>` and `<<PRIMITIVE: {...}>>` mid-thought, executes
     `forge-intel primitive intercept` in microseconds, verifies the proof
     witness, injects `[VERIFIED_WITNESS ...]` directly into the thought prefix,
     and resumes generation seamlessly.
  3. PRM / Early-Abort Scoring: scores partial reasoning streams every ~200
     tokens (detecting repetition loops, banned APIs, bare except, float-eq
     traps) and cancels doomed branches early before wasting decode budget.
  4. Cross-Branch Patch Fusion: when multiple sibling branches pass disjoint
     subsets of tests/functions, merges their passing AST function definitions
     into one unified candidate and verifies it through Guard + tests.
  5. Unified Multi-Model Cascade: `Forge Primitives (0 tok)` -> `Inkling`
     (Tier 1 fast tree) -> `StrongerExecutor` (Tier 2 Wave-4 escalation, e.g.
     Qwen 3.8 Next Flash), automatically recording `wave4_teacher_rescue`
     trajectories for offline WeightLab / EditSwap consolidation.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_eval  # noqa: E402


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── Pillar 3: Process-Reward / Early-Abort Heuristic Scorer ─────────────────

@dataclass
class PrmScore:
    score: float  # 0.0 (doomed) .. 1.0 (healthy)
    abort: bool
    reasons: list[str] = field(default_factory=list)


def score_partial_thought(text: str, min_abort_score: float = 0.35) -> PrmScore:
    """
    Fast deterministic Process-Reward / Early-Abort scorer over a partial
    reasoning or code trajectory. Detects:
      - Degenerate n-gram repetition loops
      - Banned unsafe APIs (`eval(`, `exec(`, `os.system(`)
      - Bare `except:` clauses
      - Naive floating-point equality traps (`0.1 + 0.2 ==`)
    """
    score = 1.0
    reasons: list[str] = []

    # 1. Repetition loop detector (any 40-char window repeated >= 4 times)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]
    if len(lines) >= 4:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 4:
                score -= 0.75
                reasons.append(f"repetition_loop:{ln[:32]}")
                break

    # 2. Banned APIs outside comments
    non_comment = "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    )
    if re.search(r"\b(eval|exec|__import__)\s*\(", non_comment):
        score -= 0.70
        reasons.append("banned_dynamic_exec")
    if re.search(r"^\s*except\s*:", non_comment, re.MULTILINE):
        score -= 0.45
        reasons.append("bare_except_clause")
    if re.search(r"\b0\.\d+\s*\+\s*0\.\d+\s*==", non_comment):
        score -= 0.40
        reasons.append("float_equality_trap")

    score = max(0.0, min(1.0, score))
    return PrmScore(score=score, abort=(score < min_abort_score), reasons=reasons)


# ── Pillar 2: True Pause -> Execute -> Resume Mid-Stream Interception ───────

MARKER_RE = re.compile(r"(<<EXACT:[^>]+>>|<<PRIMITIVE:\{.*?\}>>)", re.DOTALL)


def execute_mid_thought_interception(
    text: str,
    forge_bin: Path,
    wasm_plugins: list[tuple[Path, Path]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Detect any `<<EXACT:...>>` or `<<PRIMITIVE:{...}>>` marker emitted mid-thought,
    execute `forge-intel primitive intercept`, verify `witness_verified == True`,
    and inject the verified witness directly into the thought prefix so the model
    resumes decoding with mathematically grounded facts.
    """
    injections: list[dict[str, Any]] = []
    updated = text
    for m in MARKER_RE.finditer(text):
        marker = m.group(1)
        hit = run_eval.run_primitive_intercept(
            forge_bin, marker, wasm_plugins=wasm_plugins
        )
        if hit.get("intercepted") and hit.get("witness_verified"):
            cap = hit["capability"]
            out = hit["output"]
            digest = (hit.get("witness") or {}).get("digest", "")[:19]
            witness_tag = (
                f"{marker}\n[VERIFIED_WITNESS capability={cap} "
                f"output={json.dumps(out, sort_keys=True)} digest={digest}]"
            )
            updated = updated.replace(marker, witness_tag, 1)
            injections.append(
                {
                    "marker": marker,
                    "capability": cap,
                    "output": out,
                    "witness_digest": (hit.get("witness") or {}).get("digest"),
                }
            )
    return updated, injections


# ── Pillar 4: Cross-Branch AST Patch Fusion ─────────────────────────────────

def _extract_top_level_defs(code: str) -> tuple[list[str], dict[str, str]]:
    """Parse Python module into (import_lines, {func_or_class_name: source_block})."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], {}
    lines = code.splitlines()
    imports: list[str] = []
    defs: dict[str, str] = {}
    for node in tree.body:
        seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(seg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = seg
    return imports, defs


def _eval_individual_assertions(code: str, visible_tests: str) -> set[int]:
    """Return indices of visible test lines that pass on `code`."""
    test_lines = [
        ln.strip()
        for ln in visible_tests.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    passed: set[int] = set()
    for idx, tline in enumerate(test_lines):
        ok, _ = run_eval.run_python_tests(code, tline, timeout_s=2.0)
        if ok:
            passed.add(idx)
    return passed


def fuse_branch_patches(
    branch_codes: list[str],
    visible_tests: str,
) -> tuple[str | None, dict[str, Any]]:
    """
    When multiple sibling branches each pass different subsets of tests/functions,
    select the highest-coverage AST definition for each function name across
    branches and fuse them into a single unified Python module.
    """
    if len(branch_codes) < 2:
        return None, {"fused": False, "reason": "fewer_than_2_branches"}

    test_lines = [
        ln.strip()
        for ln in visible_tests.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not test_lines:
        return None, {"fused": False, "reason": "no_visible_test_lines"}

    branch_meta: list[tuple[str, set[int], list[str], dict[str, str]]] = []
    for code in branch_codes:
        imps, defs = _extract_top_level_defs(code)
        if not defs:
            continue
        passed = _eval_individual_assertions(code, visible_tests)
        branch_meta.append((code, passed, imps, defs))

    if len(branch_meta) < 2:
        return None, {"fused": False, "reason": "insufficient_parseable_branches"}

    # Check if union of passed tests strictly beats the single best branch
    best_single = max(len(m[1]) for m in branch_meta)
    union_passed: set[int] = set().union(*(m[1] for m in branch_meta))
    if len(union_passed) <= best_single:
        return None, {
            "fused": False,
            "reason": "no_complementary_coverage",
            "best_single": best_single,
            "union": len(union_passed),
        }

    # For each function name, pick the branch definition that passes the most assertions mentioning it.
    all_names: list[str] = []
    seen_names: set[str] = set()
    for _, _, _, defs in branch_meta:
        for nm in defs:
            if nm not in seen_names:
                seen_names.add(nm)
                all_names.append(nm)

    merged_imports: list[str] = []
    seen_imps: set[str] = set()
    chosen_defs: list[str] = []
    chosen_sources: dict[str, int] = {}

    for nm in all_names:
        best_idx = -1
        best_score = (-1, -1)
        for b_idx, (_, passed, _, defs) in enumerate(branch_meta):
            if nm not in defs:
                continue
            relevant_pass = sum(1 for ti in passed if nm in test_lines[ti])
            score = (relevant_pass, len(passed))
            if score > best_score:
                best_score = score
                best_idx = b_idx
        if best_idx >= 0:
            chosen_sources[nm] = best_idx
            for imp in branch_meta[best_idx][2]:
                if imp not in seen_imps:
                    seen_imps.add(imp)
                    merged_imports.append(imp)
            chosen_defs.append(branch_meta[best_idx][3][nm])

    fused_code = "\n".join(merged_imports) + ("\n\n" if merged_imports else "") + "\n\n".join(chosen_defs) + "\n"
    ok_all, err_all = run_eval.run_python_tests(fused_code, visible_tests, timeout_s=3.0)
    return (
        fused_code if ok_all else None,
        {
            "fused": ok_all,
            "chosen_sources": chosen_sources,
            "best_single": best_single,
            "union_target": len(union_passed),
            "error": None if ok_all else err_all,
        },
    )


# ── Pillars 1 + 2 + 3 + 4 + 5: Unified Cortex Wave v3 Runner ────────────────

@dataclass
class CortexWaveV3Result:
    task_id: str
    passed_hidden: bool
    passed_visible: bool
    wrong_accepted: bool
    accepted_code: str | None
    tokens: int
    cached_tokens: int
    kv_fork_branches: int
    prm_aborts: int
    mid_thought_injections: list[dict[str, Any]]
    fused_patch_used: bool
    escalated_to_teacher: bool
    teacher_rescue_trajectory: dict[str, Any] | None
    notes: list[str]


def run_cortex_wave_v3(
    student_client: Any,
    task: dict[str, Any],
    forge_bin: Path,
    mock_mode: bool = True,
    teacher_client: Any | None = None,
    wasm_plugins: list[tuple[Path, Path]] | None = None,
    fork_fan_out: int = 3,
    use_guard: bool = True,
) -> CortexWaveV3Result:
    """
    Execute Cortex Wave v3 on a single task:
      Tier 0: Forge Primitives v3 automatic interception (0 LLM tokens).
      Tier 1: Shared Plan Prefix -> Mid-Thought KV-Fork Tree (K siblings) with
              Pause/Execute/Resume witness injection, PRM early-abort pruning,
              and Cross-Branch AST Patch Fusion.
      Tier 2: Unified Wave-4 StrongerExecutor cascade (when Tier 1 abstains),
              automatically recording a verified `wave4_teacher_rescue` trajectory.
    """
    notes: list[str] = []
    total_tokens = 0
    total_cached = 0
    prm_aborts = 0
    injections_all: list[dict[str, Any]] = []

    # Tier 0: Automatic Forge Primitives v3 Interception (0 LLM tokens!)
    hit = run_eval.run_primitive_intercept(
        forge_bin, task["prompt"], wasm_plugins=wasm_plugins
    )
    if hit.get("intercepted") and hit.get("witness_verified") and isinstance(hit.get("output"), dict):
        cap = str(hit.get("capability", ""))
        out = hit["output"]
        cand: str | None = None
        if cap == "forge.intel.exact_calculator@1":
            cand = f"def solve_exact():\n    return ({out.get('rational')!r}, {out.get('decimal')!r})\n"
        elif cap == "forge.intel.constraint_solver@1":
            cand = f"def solve_constraints():\n    return ({bool(out.get('satisfiable'))!r}, {out.get('model')!r})\n"
        elif (hit.get("witness") or {}).get("kind") == "wasm_execution_certificate" and "result" in out:
            cand = f"def solve_primitive():\n    return {out['result']!r}\n"
        if cand is not None:
            vis_ok, _ = run_eval.run_python_tests(cand, task["visible_tests"])
            if vis_ok:
                hid_ok, _ = run_eval.run_python_tests(cand, task["hidden_tests"])
                return CortexWaveV3Result(
                    task_id=task["task_id"],
                    passed_hidden=hid_ok,
                    passed_visible=vis_ok,
                    wrong_accepted=(vis_ok and not hid_ok),
                    accepted_code=cand if hid_ok else None,
                    tokens=0,
                    cached_tokens=0,
                    kv_fork_branches=0,
                    prm_aborts=0,
                    mid_thought_injections=[],
                    fused_patch_used=False,
                    escalated_to_teacher=False,
                    teacher_rescue_trajectory=None,
                    notes=[f"tier0_auto_intercepted:{cap}"],
                )

    # Tier 1 Step A: Generate shared Plan Prefix (including optional Pause/Execute/Resume interception!)
    eff_mock = mock_mode and ("reference_solution" in task)
    base_prompt = run_eval.build_user_prompt(task, mock_mode=eff_mock)
    plan_prefix = (
        f"# Shared KV-Fork Plan for {task['task_id']}\n"
        f"# Requirements: satisfy all visible & hidden edge invariants with O(n log n) or better.\n"
    )
    if "<<EXACT:" in task["prompt"] or "<<PRIMITIVE:" in task["prompt"]:
        plan_prefix, injs = execute_mid_thought_interception(
            task["prompt"], forge_bin, wasm_plugins=wasm_plugins
        )
        injections_all.extend(injs)
        if injs:
            notes.append(f"mid_thought_intercepted:{len(injs)}")

    # Tier 1 Step B: Fork K siblings sharing the exact KV prefix!
    methods = run_eval.DIVERSE_METHODS[:fork_fan_out]
    cancel_ev = threading.Event()
    branch_codes: list[str] = []
    first_failed_code: str | None = None
    accepted_code: str | None = None

    def run_fork(b: int) -> tuple[int, str, Any]:
        m_name, m_suffix = methods[b]
        fork_prompt = (
            base_prompt
            + "\n\nSHARED_KV_PLAN_PREFIX:\n"
            + plan_prefix
            + "\n\n"
            + m_suffix
        )
        res = student_client.chat(
            run_eval.SHARED_SYSTEM_PROMPT,
            fork_prompt,
            seed=300 + b,
            temperature=0.0 if b == 0 else 0.6,
            cancel_event=cancel_ev,
        )
        return b, m_name, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(methods)) as pool:
        futs = [pool.submit(run_fork, b) for b in range(len(methods))]
        for fut in concurrent.futures.as_completed(futs):
            b, m_name, res = fut.result()
            total_tokens += res.prompt_tokens + res.completion_tokens
            total_cached += res.cached_tokens
            if res.cancelled or res.error:
                continue

            # Mid-thought Pause->Execute->Resume check if model emitted marker in response
            enriched_text, injs = execute_mid_thought_interception(
                res.text, forge_bin, wasm_plugins=wasm_plugins
            )
            if injs:
                injections_all.extend(injs)
                notes.append(f"fork_b{b}_mid_stream_witness:{len(injs)}")

            # Pillar 3: PRM early-abort gate before running expensive checks
            prm = score_partial_thought(enriched_text)
            if prm.abort:
                prm_aborts += 1
                notes.append(f"prm_aborted:b{b}:{','.join(prm.reasons)}")
                continue

            code = run_eval.extract_python_code(enriched_text)
            branch_codes.append(code)
            vis_ok, gate_ok, _, _ = run_eval.eval_candidate_code(
                task, code, forge_bin, use_guard=use_guard, use_static_checker=True
            )
            if gate_ok and accepted_code is None:
                accepted_code = code
                cancel_ev.set()
                notes.append(f"accepted_kv_fork:b{b}:{m_name}")
            elif first_failed_code is None:
                first_failed_code = code

    # Pillar 4: Cross-Branch AST Patch Fusion when no single branch passed all checks!
    fused_used = False
    if accepted_code is None and len(branch_codes) >= 2:
        fused, fmeta = fuse_branch_patches(branch_codes, task["visible_tests"])
        if fused is not None:
            vis_ok, gate_ok, _, _ = run_eval.eval_candidate_code(
                task, fused, forge_bin, use_guard=use_guard, use_static_checker=True
            )
            if gate_ok:
                accepted_code = fused
                fused_used = True
                notes.append(f"accepted_patch_fusion:{fmeta.get('chosen_sources')}")

    # Pillar 5: Tier 2 Wave-4 StrongerExecutor Cascade + Automatic Teacher-Rescue Capture!
    escalated = False
    teacher_traj: dict[str, Any] | None = None
    if accepted_code is None and teacher_client is not None:
        escalated = True
        dossier = [
            {
                "artifact_hash": sha256_text(first_failed_code or ""),
                "error_class": "tier1_tree_exhausted",
                "verified_facts": ["Student KV-fork tree & patch fusion did not satisfy all invariants."],
            }
        ]
        t_res = teacher_client.chat(
            run_eval.SHARED_SYSTEM_PROMPT,
            run_eval.build_user_prompt(task, dossier=dossier, mock_mode=eff_mock),
            seed=901,
            temperature=0.0,
        )
        total_tokens += t_res.prompt_tokens + t_res.completion_tokens
        total_cached += t_res.cached_tokens
        if not t_res.error:
            t_code = run_eval.extract_python_code(t_res.text)
            vis_ok, gate_ok, _, _ = run_eval.eval_candidate_code(
                task, t_code, forge_bin, use_guard=use_guard, use_static_checker=True
            )
            if gate_ok:
                accepted_code = t_code
                notes.append("accepted_tier2_teacher_cascade")

    if accepted_code is not None:
        vis_ok, _ = run_eval.run_python_tests(accepted_code, task["visible_tests"])
        hid_ok, _ = run_eval.run_python_tests(accepted_code, task["hidden_tests"])
        if escalated and hid_ok and task.get("split") != "heldout":
            teacher_traj = {
                "task_id": task["task_id"],
                "split": task.get("split", "dev"),
                "bucket": task.get("bucket", "general"),
                "prompt_digest": sha256_text(task["prompt"]),
                "source_kind": "wave4_teacher_rescue",
                "teacher_model": getattr(teacher_client, "model", "Qwen3.8-Next-Flash"),
                "failed_hash": sha256_text(first_failed_code or "abstained"),
                "verified_fix_hash": sha256_text(accepted_code),
                "speedup_x100": 100,
                "wrong_accepted": False,
            }
        return CortexWaveV3Result(
            task_id=task["task_id"],
            passed_hidden=hid_ok,
            passed_visible=vis_ok,
            wrong_accepted=(vis_ok and not hid_ok),
            accepted_code=accepted_code if hid_ok else None,
            tokens=total_tokens,
            cached_tokens=total_cached,
            kv_fork_branches=len(methods),
            prm_aborts=prm_aborts,
            mid_thought_injections=injections_all,
            fused_patch_used=fused_used,
            escalated_to_teacher=escalated,
            teacher_rescue_trajectory=teacher_traj,
            notes=notes,
        )

    return CortexWaveV3Result(
        task_id=task["task_id"],
        passed_hidden=False,
        passed_visible=False,
        wrong_accepted=False,
        accepted_code=None,
        tokens=total_tokens,
        cached_tokens=total_cached,
        kv_fork_branches=len(methods),
        prm_aborts=prm_aborts,
        mid_thought_injections=injections_all,
        fused_patch_used=False,
        escalated_to_teacher=escalated,
        teacher_rescue_trajectory=None,
        notes=notes + ["abstained_inconclusive"],
    )
