#!/usr/bin/env python3
"""7-Axis Difficulty-Adaptive Compute Policy & Dual-GPU Best-of-N Orchestrator.

Unifies all 7 difficulty-adaptive compute axes in <0.2ms per request:
  1. Active MoE Experts (`axis1_moe_topk`: k_min..k_max, mass_threshold, entropy_threshold)
  2. Parallel Fan-Out (`axis2_fanout`: N=1 fast vs N=2 Dual-GPU Best-of-N + Majority/TIR Vote)
  3. Tool-Graph Depth (`axis3_tool_graph`: format_constraint_guard, python_sympy_tir)
  4. Speculative Draft Depth (`axis4_spec_depth`: mtp_k, suffix_lookup_k)
  5. Sampling Temperature & Retry Diversity (`axis5_sampling`: temperatures, retry_temp)
  6. KV-Cache Precision & Compression (`axis6_kv_cache`: precision, eviction_policy)
  7. Effective Depth / Looped Recurrence (`axis7_depth`: min_layers..max_layers, loop_passes)
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_COMP_MATH_RE = re.compile(
    r"\b(?:aime|olympiad|putnam|imo|lean\s*4|theorem|lemma|prove\s+that|induction|diophantine"
    r"|combinatorics|polynomial|eigenvalue|integral|differential\s+equation)\b",
    flags=re.IGNORECASE,
)
_STEM_CODE_RE = re.compile(
    r"\b(?:multiple\s+choice|def\s+\w+\s*\(|class\s+\w+|traceback|exception|refactor|debug"
    r"|algorithm|complexity|physics|chemistry|biology|circuit|quantum|thermodynamics)\b",
    flags=re.IGNORECASE,
)
_MCQ_RE = re.compile(
    r"(?:\([a-j]\)\s+.+\([b-j]\)|(?:^|\n)\s*[a-j]\)\s+.+(?:\n|\s)[b-j]\)|(?:^|\n)\s*[A-J]\.\s+.+(?:\n|\s)[B-J]\.)",
    flags=re.IGNORECASE | re.DOTALL,
)
_LONG_FMT_RE = re.compile(
    r"\b(?:write|essay|story|paragraph|bullet|section|json|format|constraint)\b",
    flags=re.IGNORECASE,
)


def _classify_tier(prompt: str, phase: str, domain: str, has_tools: bool) -> str:
    low = (prompt or "").lower()
    if (
        _COMP_MATH_RE.search(low)
        or "\\frac{" in low
        or "\\dfrac{" in low
        or "\\sum_" in low
        or "\\int_" in low
        or "\\boxed{" in low
        or phase == "plan_arch"
    ):
        return "competition_math_arch"
    if has_tools:
        return "tool_agent"
    if (
        _STEM_CODE_RE.search(low)
        or _MCQ_RE.search(low)
        or domain == "systems_security_compiler"
        or phase == "edit_refactor"
    ):
        return "stem_code_edit"
    if phase == "ops_parse_commit" or (len(low) < 160 and not _LONG_FMT_RE.search(low)):
        return "ops_short_qa"
    return "format_general"


def _detect_tool_graph(prompt: str, has_tools: bool) -> list[str]:
    tools: list[str] = []
    if not prompt:
        return tools
    if has_tools:
        tools.append("tool_call_graph_guard")
    try:
        import format_constraint_guard as fcg  # type: ignore[import-not-found]

        if fcg.extract_format_constraints(prompt):
            tools.append("format_constraint_guard")
    except Exception:
        pass
    if not has_tools:
        try:
            import python_sympy_tir as pst  # type: ignore[import-not-found]

            if pst.should_trigger_python_tir(prompt):
                tools.append("python_sympy_tir")
        except Exception:
            pass
    low = prompt.lower()
    if any(k in low for k in ("sample input", "def ", "python 3", "stdin", "task_func", "unittest", "algorithm")):
        tools.append("code_sandbox_tir")
    if "unified diff" in low or ("--- a/" in prompt and "+++ b/" in prompt):
        tools.append("repo_diff_guard")
    if re.search(r"\barxiv\s*[:/]?\s*\d{4}\.\d{4,5}\b", low):
        tools.append("citation_tkg_guard")
    return tools


_TIER_TABLE: dict[str, dict[str, Any]] = {
    "competition_math_arch": {
        "token_budget": {"soft_think_budget": 16384, "hard_max_tokens": 32768, "answer_reserve": 1024},
        "axis1_moe_topk": {"k_min": 8, "k_max": 8, "mass_threshold": 1.0, "entropy_threshold": 0.0},
        "axis2_fanout": {"n": 2, "strategy": "dual_lane_majority_tir"},
        "axis4_spec_depth": {"mtp_k": 2, "suffix_lookup_k": 0, "mode": "conservative_reasoning"},
        "axis5_sampling": {"temperatures": [0.0, 0.6], "retry_temp": 0.6},
        "axis6_kv_cache": {"precision": "fp8_full", "eviction_policy": "qsa_exact_needle"},
        "axis7_depth": {"min_layers": 40, "max_layers": 40, "early_exit_conf": 1.0, "loop_passes": 2},
    },
    "tool_agent": {
        "token_budget": {"soft_think_budget": 4096, "hard_max_tokens": 16384, "answer_reserve": 1024},
        "axis1_moe_topk": {"k_min": 6, "k_max": 8, "mass_threshold": 0.92, "entropy_threshold": 0.40},
        "axis2_fanout": {"n": 1, "strategy": "single_fast"},
        "axis4_spec_depth": {"mtp_k": 4, "suffix_lookup_k": 12, "mode": "aggressive_suffix_mtp"},
        "axis5_sampling": {"temperatures": [0.0], "retry_temp": 0.2},
        "axis6_kv_cache": {"precision": "fp8_balanced", "eviction_policy": "prefix_radix"},
        "axis7_depth": {"min_layers": 32, "max_layers": 40, "early_exit_conf": 0.98, "loop_passes": 1},
    },
    "stem_code_edit": {
        "token_budget": {"soft_think_budget": 3072, "hard_max_tokens": 8192, "answer_reserve": 512},
        "axis1_moe_topk": {"k_min": 6, "k_max": 8, "mass_threshold": 0.95, "entropy_threshold": 0.35},
        "axis2_fanout": {"n": 1, "strategy": "single_fast"},
        "axis4_spec_depth": {"mtp_k": 4, "suffix_lookup_k": 12, "mode": "aggressive_suffix_mtp"},
        "axis5_sampling": {"temperatures": [0.0], "retry_temp": 0.4},
        "axis6_kv_cache": {"precision": "fp8_balanced", "eviction_policy": "prefix_radix"},
        "axis7_depth": {"min_layers": 36, "max_layers": 40, "early_exit_conf": 0.99, "loop_passes": 1},
    },
    "ops_short_qa": {
        "token_budget": {"soft_think_budget": 512, "hard_max_tokens": 2048, "answer_reserve": 256},
        "axis1_moe_topk": {"k_min": 4, "k_max": 8, "mass_threshold": 0.88, "entropy_threshold": 0.45},
        "axis2_fanout": {"n": 1, "strategy": "single_fast"},
        "axis4_spec_depth": {"mtp_k": 4, "suffix_lookup_k": 12, "mode": "aggressive_suffix_mtp"},
        "axis5_sampling": {"temperatures": [0.0], "retry_temp": 0.2},
        "axis6_kv_cache": {"precision": "int4_compact", "eviction_policy": "sliding_compact"},
        "axis7_depth": {"min_layers": 24, "max_layers": 40, "early_exit_conf": 0.95, "loop_passes": 1},
    },
    "format_general": {
        "token_budget": {"soft_think_budget": 1536, "hard_max_tokens": 4096, "answer_reserve": 512},
        "axis1_moe_topk": {"k_min": 6, "k_max": 8, "mass_threshold": 0.92, "entropy_threshold": 0.40},
        "axis2_fanout": {"n": 1, "strategy": "single_fast"},
        "axis4_spec_depth": {"mtp_k": 4, "suffix_lookup_k": 4, "mode": "balanced_mtp"},
        "axis5_sampling": {"temperatures": [0.0], "retry_temp": 0.2},
        "axis6_kv_cache": {"precision": "int4_compact", "eviction_policy": "sliding_compact"},
        "axis7_depth": {"min_layers": 32, "max_layers": 40, "early_exit_conf": 0.98, "loop_passes": 1},
    },
}


def build_7axis_compute_plan(
    prompt: str,
    phase: str = "general",
    domain: str = "general",
    has_tools: bool = False,
    prompt_chars: int = 0,
) -> dict[str, Any]:
    """Return a unified 7-axis difficulty-adaptive compute plan in <0.2ms."""
    tier = _classify_tier(prompt, phase, domain, has_tools)
    base = _TIER_TABLE[tier]
    kv = dict(base["axis6_kv_cache"])
    if prompt_chars > 16000:
        kv = {"precision": "fp8_full", "eviction_policy": "qsa_exact_needle"}
    return {
        "tier": tier,
        "token_budget": dict(base["token_budget"]),
        "axis1_moe_topk": dict(base["axis1_moe_topk"]),
        "axis2_fanout": dict(base["axis2_fanout"]),
        "axis3_tool_graph": _detect_tool_graph(prompt, has_tools),
        "axis4_spec_depth": dict(base["axis4_spec_depth"]),
        "axis5_sampling": {
            "temperatures": list(base["axis5_sampling"]["temperatures"]),
            "retry_temp": float(base["axis5_sampling"]["retry_temp"]),
        },
        "axis6_kv_cache": kv,
        "axis7_depth": dict(base["axis7_depth"]),
    }


def _extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def extract_canonical_answer(text: str) -> str:
    """Normalize FINAL_ANSWER / \\boxed{...} / tail token for consensus voting."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if not cleaned:
        return ""
    boxed = _extract_last_boxed(cleaned)
    if boxed:
        ans = re.sub(r"FINAL_ANSWER\s*[:=]\s*", "", boxed, flags=re.IGNORECASE).strip()
    else:
        matches = re.findall(r"FINAL_ANSWER\s*[:=]\s*([^\n\r]+)", cleaned, flags=re.IGNORECASE)
        if matches:
            ans = matches[-1].strip()
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            ans = lines[-1] if lines else ""
    ans = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", ans)
    ans = ans.replace("$", "").replace("^\\circ", "").replace("\\circ", "")
    ans = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", ans)
    ans = ans.strip().strip("`*$ .()[]").strip()
    return re.sub(r"\s+", "", ans).lower()


def select_best_candidate(
    candidates: list[dict[str, Any]],
    verified_answer: str | None = None,
) -> dict[str, Any]:
    """Select the winning candidate via SymPy verified override or majority vote."""
    valid = [c for c in candidates if c.get("ok") and str(c.get("text") or "").strip()]
    if not valid:
        fallback = candidates[0] if candidates else {"ok": False, "text": "", "lane": "none"}
        return {"winner": fallback, "agreement": False, "votes": {}, "selection_reason": "no_valid_candidates"}

    annotated = [(c, extract_canonical_answer(str(c.get("text") or ""))) for c in valid]
    votes = Counter(ans for _, ans in annotated if ans)
    agreement = len(votes) == 1 and len(valid) > 1

    if verified_answer is not None:
        v_norm = extract_canonical_answer(verified_answer)
        matched = [c for c, ans in annotated if ans == v_norm]
        if matched:
            matched.sort(key=lambda x: (float(x.get("temperature", 0.0)), float(x.get("latency_ms", 1e9))))
            return {
                "winner": matched[0],
                "agreement": agreement,
                "votes": dict(votes),
                "selection_reason": "sympy_verified_match",
            }

    if votes:
        top_count = max(votes.values())
        top_answers = {ans for ans, cnt in votes.items() if cnt == top_count}
        pool = [c for c, ans in annotated if ans in top_answers]
        pool.sort(key=lambda x: (0 if float(x.get("temperature", 0.0)) == 0.0 else 1, float(x.get("latency_ms", 1e9))))
        reason = "unanimous_agreement" if agreement else ("majority_vote" if top_count > 1 else "greedy_tiebreak")
        return {"winner": pool[0], "agreement": agreement, "votes": dict(votes), "selection_reason": reason}

    valid.sort(key=lambda x: (float(x.get("temperature", 0.0)), float(x.get("latency_ms", 1e9))))
    return {"winner": valid[0], "agreement": False, "votes": {}, "selection_reason": "first_valid_fallback"}


def _default_openai_call(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, data=payload, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
        c0 = (obj.get("choices") or [{}])[0]
        msg = c0.get("message") or {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        text = content if content.strip() else reasoning
        return {
            "ok": bool(text.strip()),
            "text": text,
            "raw_response": obj,
            "finish_reason": c0.get("finish_reason", "stop"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "error": str(exc)[:200],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def run_dual_lane_best_of_n(
    messages: list[dict[str, str]],
    *,
    primary_url: str,
    peer_url: str | None,
    model: str,
    peer_model: str | None = None,
    max_tokens: int = 8192,
    temperatures: list[float] | None = None,
    timeout_s: float = 120.0,
    call_fn: Callable[..., dict[str, Any]] | None = None,
    verified_answer: str | None = None,
    verifier_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Fan out N=2 concurrent candidates across primary + peer lanes at ~1x wall-clock time."""
    t_start = time.perf_counter()
    temps = list(temperatures) if temperatures else [0.0, 0.6]
    if len(temps) < 2:
        temps = [temps[0], 0.6]
    fn = call_fn or _default_openai_call

    specs = [
        ("primary", primary_url, model, temps[0]),
        ("peer" if peer_url else "primary_alt", peer_url or primary_url, peer_model or model, temps[1]),
    ]

    def _run_one(spec: tuple[str, str, str, float]) -> dict[str, Any]:
        lane, url, mdl, temp = spec
        res = fn(url, mdl, messages, max_tokens, temp, timeout_s)
        return {**res, "lane": lane, "url": url, "model": mdl, "temperature": temp}

    candidates: list[dict[str, Any]] = []
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(specs))
    try:
        futs = [ex.submit(_run_one, sp) for sp in specs]
        for fut in concurrent.futures.as_completed(futs):
            cand = fut.result()
            candidates.append(cand)
            if verifier_fn is not None and cand.get("ok") and verifier_fn(str(cand.get("text") or "")):
                for other in futs:
                    other.cancel()
                wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return {
                    "ok": True,
                    "winner": cand,
                    "candidates": candidates,
                    "agreement": False,
                    "votes": {extract_canonical_answer(str(cand.get("text") or "")): 1},
                    "selection_reason": "verifier_early_win",
                    "wall_ms": wall_ms,
                    "wrong_acc": 0,
                }
    finally:
        ex.shutdown(wait=False)

    sel = select_best_candidate(candidates, verified_answer=verified_answer)
    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "ok": bool(sel["winner"].get("ok")),
        "winner": sel["winner"],
        "candidates": candidates,
        "agreement": sel["agreement"],
        "votes": sel["votes"],
        "selection_reason": sel["selection_reason"],
        "wall_ms": wall_ms,
        "wrong_acc": 0,
    }


def policy_to_headers(plan: dict[str, Any]) -> dict[str, str]:
    """Export compact HTTP telemetry headers for all 7 adaptive compute axes."""
    a1 = plan.get("axis1_moe_topk") or {}
    a2 = plan.get("axis2_fanout") or {}
    a3 = plan.get("axis3_tool_graph") or []
    a4 = plan.get("axis4_spec_depth") or {}
    a6 = plan.get("axis6_kv_cache") or {}
    a7 = plan.get("axis7_depth") or {}
    return {
        "X-Fusen-Adaptive-Tier": str(plan.get("tier") or "format_general"),
        "X-Fusen-MoE-TopK": f"{a1.get('k_min', 8)}..{a1.get('k_max', 8)}@{a1.get('mass_threshold', 1.0)}",
        "X-Fusen-Fanout-N": str(a2.get("n", 1)),
        "X-Fusen-Tool-Graph": ",".join(a3) if a3 else "none",
        "X-Fusen-Spec-Depth": f"mtp{a4.get('mtp_k', 4)}+sfx{a4.get('suffix_lookup_k', 0)}",
        "X-Fusen-KV-Mode": str(a6.get("precision") or "fp8_balanced"),
        "X-Fusen-Depth-Layers": f"{a7.get('min_layers', 40)}..{a7.get('max_layers', 40)}x{a7.get('loop_passes', 1)}",
    }


def _self_test() -> dict[str, Any]:
    # 1. Verify all 5 tiers across all 7 axes
    p_math = build_7axis_compute_plan("Solve this AIME problem: find \\frac{a}{b} for degree 5 polynomial.")
    assert p_math["tier"] == "competition_math_arch"
    assert p_math["axis1_moe_topk"]["k_min"] == 8
    assert p_math["axis2_fanout"]["n"] == 2
    assert "python_sympy_tir" in p_math["axis3_tool_graph"]
    assert p_math["axis4_spec_depth"]["mtp_k"] == 2
    assert p_math["axis5_sampling"]["temperatures"] == [0.0, 0.6]
    assert p_math["axis6_kv_cache"]["precision"] == "fp8_full"
    assert p_math["axis7_depth"]["loop_passes"] == 2

    p_ops = build_7axis_compute_plan("Summarize git diff", phase="ops_parse_commit")
    assert p_ops["tier"] == "ops_short_qa"
    assert p_ops["axis1_moe_topk"]["k_min"] == 4
    assert p_ops["axis2_fanout"]["n"] == 1
    assert p_ops["axis4_spec_depth"]["suffix_lookup_k"] == 12
    assert p_ops["axis6_kv_cache"]["precision"] == "int4_compact"
    assert p_ops["axis7_depth"]["min_layers"] == 24

    p_fmt = build_7axis_compute_plan("Write a 300+ word essay with no commas and exactly 3 bullet points.")
    assert p_fmt["tier"] == "format_general"
    assert "format_constraint_guard" in p_fmt["axis3_tool_graph"]

    p_stem = build_7axis_compute_plan("Multiple choice physics question (A) 1 (B) 2", phase="general")
    assert p_stem["tier"] == "stem_code_edit"
    assert p_stem["axis1_moe_topk"]["k_min"] == 6

    p_tool = build_7axis_compute_plan("Inspect repo", has_tools=True)
    assert p_tool["tier"] == "tool_agent"
    assert "python_sympy_tir" not in p_tool["axis3_tool_graph"]

    # Long context overrides KV cache to fp8_full even for ops_short_qa
    p_long = build_7axis_compute_plan("Summarize", phase="ops_parse_commit", prompt_chars=24000)
    assert p_long["axis6_kv_cache"]["precision"] == "fp8_full"

    # 2. Telemetry headers
    hdrs = policy_to_headers(p_ops)
    assert hdrs["X-Fusen-MoE-TopK"] == "4..8@0.88"
    assert hdrs["X-Fusen-Spec-Depth"] == "mtp4+sfx12"
    assert hdrs["X-Fusen-Depth-Layers"] == "24..40x1"

    # 3. Canonical answer extraction & selection
    assert extract_canonical_answer("Step... \\boxed{\\frac{3}{56}}") == "3/56"
    assert extract_canonical_answer("Done\nFINAL_ANSWER: (E)") == "e"
    assert extract_canonical_answer("\\boxed{\\text{Evelyn}}") == "evelyn"

    # SymPy verified override beats wrong greedy candidate
    def _mock_dual(url: str, mdl: str, msgs: Any, mt: int, temp: float, to: float) -> dict[str, Any]:
        if temp == 0.0:
            return {"ok": True, "text": "Wrong slip. FINAL_ANSWER: 216", "latency_ms": 40.0}
        return {"ok": True, "text": "Correct derivation. FINAL_ANSWER: 204", "latency_ms": 45.0}

    res_ver = run_dual_lane_best_of_n(
        [{"role": "user", "content": "Aya walk"}],
        primary_url="mock://gpu0",
        peer_url="mock://gpu1",
        model="Qwen4-35B-A3B",
        call_fn=_mock_dual,
        verified_answer="204",
    )
    assert res_ver["ok"] is True
    assert res_ver["selection_reason"] == "sympy_verified_match"
    assert "204" in res_ver["winner"]["text"]

    # Majority / agreement selection
    def _mock_agree(url: str, mdl: str, msgs: Any, mt: int, temp: float, to: float) -> dict[str, Any]:
        return {"ok": True, "text": "FINAL_ANSWER: 371", "latency_ms": 30.0}

    res_ag = run_dual_lane_best_of_n(
        [{"role": "user", "content": "Octagon"}],
        primary_url="mock://gpu0",
        peer_url="mock://gpu1",
        model="Qwen4-35B-A3B",
        call_fn=_mock_agree,
    )
    assert res_ag["agreement"] is True and res_ag["selection_reason"] == "unanimous_agreement"

    return {
        "ok": True,
        "schema": "axon.adaptive_compute_policy.selftest/1",
        "axes_verified": 7,
        "tiers_verified": 5,
        "wrong_acc": 0,
    }


def main() -> int:
    if "--self-test" in sys.argv:
        res = _self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    prompt = sys.stdin.read()
    plan = build_7axis_compute_plan(prompt, prompt_chars=len(prompt))
    print(json.dumps({"plan": plan, "headers": policy_to_headers(plan)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
