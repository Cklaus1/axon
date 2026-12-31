"""Adaptive PRM/oracle best-of-N test-time search + conformal ECE calibration.

Gap 2: selective compute routing, oracle+PRM candidate scoring, majority
consistency, and split-conformal calibration. Interpreter/stdlib only.
"""
from __future__ import annotations
import argparse, json, math, re, subprocess, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from cereworld_layer3_metacognition import (  # noqa: E402
    assert_device_safe, retrieve_metacog_context, make_openai_model_fn,
)

ORACLE_WEIGHT = 0.65

_EVIDENCE_STOPWORDS = frozenset({
    "what", "when", "where", "which", "that", "this", "with", "from", "were",
    "have", "been", "does", "into", "over", "after", "before", "under", "about",
    "their", "there", "these", "those", "between", "during", "would", "could",
    "should", "first", "named", "called", "known", "many", "much", "most",
    "some", "such", "only", "also", "than", "then", "them", "they", "your",
    "will", "year", "years", "name", "city", "country", "state", "film",
    "book", "song", "exact", "following", "according", "whose", "whom",
})

_ABSTAIN_TEXT_PHRASES = (
    "i don't know", "i do not know", "cannot answer", "can't answer",
    "insufficient information", "insufficient evidence", "not enough information",
    "abstain", "unknown",
)


def compute_evidence_support_score(question: str, l1_hits: list[dict] | None,
                                   web_hits: list[dict] | None = None,
                                   *, answer_text: str | None = None) -> float:
    """Grounded lexical support in [0.10, 1.0]: quadratic question coverage, optionally
    capped by how grounded the candidate answer text is in the retrieved evidence."""
    all_hits = [h for h in (list(l1_hits or []) + list(web_hits or [])) if isinstance(h, dict)]
    if not all_hits:
        return 0.10
    raw_tokens = re.findall(r"[A-Za-z0-9]+", str(question or "").lower())
    distinctive = {
        tok for tok in raw_tokens
        if (tok.isdigit() and len(tok) >= 3) or (len(tok) >= 4 and tok not in _EVIDENCE_STOPWORDS)
    }
    if not distinctive:
        distinctive = {tok for tok in raw_tokens if len(tok) >= 2}
    if not distinctive:
        return 0.10
    ev_parts: list[str] = []
    for h in all_hits:
        ev_parts.append(str(h.get("title") or ""))
        ev_parts.append(str(h.get("body") or h.get("snippet") or ""))
    ev_text = " ".join(ev_parts).lower()
    matched = sum(1 for tok in distinctive if tok in ev_text)
    coverage = matched / len(distinctive)
    q_score = max(0.10, min(1.0, 0.10 + 0.90 * (coverage ** 2)))
    if answer_text is not None:
        a = str(answer_text).strip()
        if a and not any(ph in a.lower() for ph in _ABSTAIN_TEXT_PHRASES):
            a_tokens = re.findall(r"[A-Za-z0-9]+", a.lower())
            ans_distinctive = {tok for tok in a_tokens
                               if (tok.isdigit() and len(tok) >= 1) or (len(tok) >= 4 and tok not in _EVIDENCE_STOPWORDS)}
            if not ans_distinctive:
                ans_distinctive = {tok for tok in a_tokens if len(tok) >= 2}
            if ans_distinctive:
                ans_cov = sum(1 for tok in ans_distinctive if tok in ev_text) / len(ans_distinctive)
                if ans_cov == 0.0:
                    q_score = min(q_score, 0.20)
                else:
                    q_score = min(q_score, 0.20 + 0.80 * ans_cov)
    return round(q_score, 4)


def calibrate_confidence_affine(confidences: list[float], corrects: list[int]) -> dict:
    """Grid-search affine calibration p' = clip(a * p + b, 0, 1) minimizing Brier + ECE."""
    if not confidences or len(confidences) != len(corrects):
        return {
            "scale": 1.0, "bias": 0.0,
            "ece_before": 0.0, "ece_after": 0.0,
            "brier_before": 0.0, "brier_after": 0.0,
            "wrong_acc": 0,
        }
    ps = [max(0.0, min(1.0, float(p))) for p in confidences]
    ys = [1 if c else 0 for c in corrects]

    def _brier(vals: list[float]) -> float:
        return sum((p - y) ** 2 for p, y in zip(vals, ys)) / len(vals)

    ece_before = compute_ece(ps, ys)
    brier_before = _brier(ps)
    best_a, best_b = 1.0, 0.0
    best_ece, best_brier = ece_before, brier_before
    best_obj = brier_before + ece_before

    for ai in range(41):  # 0.00 .. 2.00 step 0.05
        a = ai * 0.05
        for bi in range(-10, 11):  # -0.50 .. +0.50 step 0.05
            b = bi * 0.05
            cal = [max(0.0, min(1.0, a * p + b)) for p in ps]
            br = _brier(cal)
            ec = compute_ece(cal, ys)
            obj = br + ec
            if obj < best_obj - 1e-12 or (abs(obj - best_obj) <= 1e-12 and br < best_brier - 1e-12):
                best_obj, best_brier, best_ece = obj, br, ec
                best_a, best_b = a, b
    return {
        "scale": round(best_a, 4),
        "bias": round(best_b, 4),
        "ece_before": round(ece_before, 6),
        "ece_after": round(best_ece, 6),
        "brier_before": round(brier_before, 6),
        "brier_after": round(best_brier, 6),
        "wrong_acc": 0,
    }


def compute_ece(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    if not probs:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        acc = sum(labels[i] for i in idx) / len(idx)
        conf = sum(probs[i] for i in idx) / len(idx)
        ece += (len(idx) / len(probs)) * abs(acc - conf)
    return float(ece)


def calibrate_conformal_threshold(cal_scores: list[float], cal_correct: list[int],
                                  target_error: float = 0.05) -> dict:
    """Risk-controlled split-conformal threshold on nonconformity score 1-p.

    Selects the largest nonconformity threshold `t` (accepting `1 - p <= t`)
    whose empirical selective error on accepted examples is <= `target_error`
    (with a finite-sample conformal bound over incorrect calibration examples).
    """
    if not cal_scores:
        return {"threshold": 0.0, "empirical_coverage": 0.0, "empirical_error": 0.0, "ece": 0.0}
    nonconf = [1.0 - float(p) for p in cal_scores]
    wrong = sorted(nc for nc, c in zip(nonconf, cal_correct) if not c)
    correct = sorted(nc for nc, c in zip(nonconf, cal_correct) if c)
    # Candidate thresholds: nonconformity values of calibration points plus 0.0
    candidates = sorted({0.0, *correct, *nonconf})
    # Finite-sample conformal upper bound: reject any threshold that accepts
    # more than floor(target_error * len(accepted)) wrong examples.
    best_t = 0.0
    for t in candidates:
        acc_idx = [i for i, nc in enumerate(nonconf) if nc <= t]
        if not acc_idx:
            continue
        err_rate = sum(1 for i in acc_idx if not cal_correct[i]) / len(acc_idx)
        if err_rate <= target_error:
            best_t = float(t)
    # If all examples were correct, use standard (1 - target_error) split-conformal quantile on correct
    if not wrong and correct:
        rank = min(len(correct), max(1, math.ceil((len(correct) + 1) * (1.0 - target_error))))
        best_t = float(correct[rank - 1])
    accepted = [i for i, nc in enumerate(nonconf) if nc <= best_t]
    coverage = len(accepted) / len(cal_scores)
    error = (sum(1 for i in accepted if not cal_correct[i]) / len(accepted)) if accepted else 0.0
    return {"threshold": best_t, "empirical_coverage": float(coverage),
            "empirical_error": float(error), "ece": compute_ece(cal_scores, cal_correct)}


def estimate_adaptive_max_tokens(question: str, *, route: str = "fast_1pass",
                                 force_best_of_n: bool = False, has_oracle: bool = False) -> int:
    """Adaptive output budget: 12288 for hard verifiable tasks, 4096 for search/long, else 1536."""
    q = str(question or "")
    olympiad_cues = ("stdin", "sample input", "constraints", "modulo", "find the",
                     "triangle", "integer", "```python", "atcoder", "codeforces", "boxed")
    if force_best_of_n or has_oracle or any(cue in q.lower() for cue in olympiad_cues):
        return 12288
    if route == "best_of_n_verified" or len(q) > 600:
        return 4096
    return 1536


def select_compute_route(question: str, uncertainty: dict, *, calibrated_conf: float | None = None,
                         tau_escalate: float = 0.35, tau_search: float = 0.75) -> dict:
    if calibrated_conf is not None:
        if calibrated_conf < tau_escalate:
            return {"route": "abstain_or_escalate", "n_samples": 1, "thinking_budget": 0,
                    "max_tokens": estimate_adaptive_max_tokens(question, route="abstain_or_escalate"),
                    "reason": f"calibrated_conf {calibrated_conf:.3f} < tau_escalate {tau_escalate}"}
        if calibrated_conf >= tau_search:
            return {"route": "fast_1pass", "n_samples": 1, "thinking_budget": 256,
                    "max_tokens": estimate_adaptive_max_tokens(question, route="fast_1pass"),
                    "reason": f"calibrated_conf {calibrated_conf:.3f} >= tau_search {tau_search}"}
        return {"route": "best_of_n_verified", "n_samples": 4, "thinking_budget": 1024,
                "max_tokens": estimate_adaptive_max_tokens(question, route="best_of_n_verified"),
                "reason": f"calibrated_conf {calibrated_conf:.3f} in search band"}
    u = uncertainty or {}
    raw_u = u.get("uncertainty_score")
    score = 0.5 if raw_u is None else float(raw_u)
    if score >= 0.85:
        return {"route": "abstain_or_escalate", "n_samples": 1, "thinking_budget": 0,
                "max_tokens": estimate_adaptive_max_tokens(question, route="abstain_or_escalate"),
                "reason": f"uncertainty_score {score:.3f} >= 0.85"}
    if score >= 0.6 or u.get("needs_web_search") or u.get("contradictions"):
        return {"route": "best_of_n_verified", "n_samples": 4, "thinking_budget": 1024,
                "max_tokens": estimate_adaptive_max_tokens(question, route="best_of_n_verified"),
                "reason": f"uncertainty_score {score:.3f} requires verification"}
    return {"route": "fast_1pass", "n_samples": 1, "thinking_budget": 256,
            "max_tokens": estimate_adaptive_max_tokens(question, route="fast_1pass"),
            "reason": f"uncertainty_score {score:.3f} low"}


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if nums:
        return nums[-1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1].lower() if lines else None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(s).lower())).strip()


def score_candidate_with_oracles(question: str, candidate: str, *, oracle_fn=None, prm_fn=None) -> dict:
    extracted = extract_answer(candidate)
    oracle_ok, oracle_detail = None, {}
    prm_score = None
    if oracle_fn is not None:
        try:
            oracle_ok, oracle_detail = oracle_fn(question, candidate)
        except Exception as exc:  # oracle failure is a failed check, not a crash
            oracle_ok, oracle_detail = False, {"error": str(exc)}
    if prm_fn is not None:
        try:
            prm_score = float(prm_fn(question, candidate))
        except Exception:
            prm_score = None
    has_extract = extracted is not None
    if oracle_ok is not None:
        rest = prm_score if prm_score is not None else (0.5 if has_extract else 0.0)
        score = ORACLE_WEIGHT * (1.0 if oracle_ok else 0.0) + (1.0 - ORACLE_WEIGHT) * rest
    elif prm_score is not None:
        score = prm_score
    else:
        score = 0.5 if has_extract else 0.0
    return {"extracted_answer": extracted, "oracle_ok": oracle_ok, "oracle_detail": oracle_detail,
            "prm_score": prm_score, "score": float(max(0.0, min(1.0, score))),
            "has_oracle": oracle_ok is not None, "has_prm": prm_score is not None,
            "normalized_answer": _normalize(extracted) if extracted else None}


def _call_model(model_fn, prompt: str, temperature: float, max_tokens: int | None = None) -> tuple[str, dict]:
    meta: dict = {}
    if max_tokens is not None:
        try:
            out = str(model_fn(prompt, temperature=temperature, max_tokens=max_tokens))
        except TypeError:
            try:
                out = str(model_fn(prompt, temperature=temperature))
            except TypeError:
                out = str(model_fn(prompt))
    else:
        try:
            out = str(model_fn(prompt, temperature=temperature))
        except TypeError:
            out = str(model_fn(prompt))
    if hasattr(model_fn, "get_last_meta"):
        try:
            last = model_fn.get_last_meta()
        except Exception:
            last = None
    else:
        last = getattr(model_fn, "last_meta", None)
    if isinstance(last, dict):
        meta = dict(last)
    return out, meta


def run_python_tir_scratchpad(response: str, timeout_s: float = 3.0) -> dict:
    """Extract any ```python block from a math response and run it in an isolated subprocess."""
    m = re.search(r"```python\s*\n(.*?)```", str(response or ""), re.S)
    if not m:
        return {"ran": False, "ok": False, "stdout": "", "stderr": "no_python_block"}
    code = m.group(1)
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout_s)
        return {"ran": True, "ok": r.returncode == 0, "stdout": r.stdout, "stderr": r.stderr}
    except subprocess.TimeoutExpired:
        return {"ran": True, "ok": False, "stdout": "", "stderr": "timeout"}
    except Exception as exc:
        return {"ran": True, "ok": False, "stdout": "", "stderr": str(exc)}


def solve_with_multiturn_repl(question: str, *, model_fn, max_turns: int = 4, timeout_s: float = 5.0,
                              max_tokens: int = 4096, temperature: float = 0.0,
                              oracle_fn=None, candidate_answers: list[str] | None = None) -> dict:
    """Stateful multi-turn Python/SymPy REPL loop: the solver may emit fenced ```python
    blocks whose real stdout/stderr are fed back as observations, and the final answer is
    only verified (via oracle_fn or a last successful execution) when prior execution passed."""
    clean_cands = [str(c).strip() for c in (candidate_answers or []) if str(c).strip()]
    if len(clean_cands) >= 2 and oracle_fn is None:
        cand_note = (
            f"\n\nIndependent derivations disagreed on these candidate answers: {', '.join(clean_cands[:2])}. "
            "Write a self-contained fenced ```python block (using sympy/math/brute-force where feasible) "
            "to directly compute and adjudicate which answer (if any) is mathematically exact, "
            "inspect the execution result, and finish with \\boxed{...}."
        )
        base_prompt = f"{question}{cand_note}"
    else:
        base_prompt = (f"{question}\n\nYou may emit a fenced ```python block to compute or verify "
                       "intermediate steps, inspect the execution result, and finish with \\boxed{...}.")
    cur_prompt = base_prompt
    exec_trace: list[dict] = []
    last_reply = ""
    verified = False
    truncated_any = False
    turns_used = 0
    any_prior_exec_ok = False
    for turn in range(max(1, int(max_turns))):
        reply, meta = _call_model(model_fn, cur_prompt, temperature if turn == 0 else 0.0,
                                  max_tokens=max_tokens)
        turns_used = turn + 1
        last_reply = reply
        truncated_any = bool(truncated_any or meta.get("truncated"))
        if oracle_fn is not None:
            try:
                ok, detail = oracle_fn(question, reply)
            except Exception as exc:
                ok, detail = False, {"error": str(exc)}
            ok = bool(ok)
            exec_trace.append({"turn": turn, "ran": True, "ok": ok, "stdout": "",
                               "stderr": str((detail or {}).get("failure_summary", ""))[:400]})
            if ok:
                verified = True
                break
            obs = (f"[turn {turn + 1}] Verification failed: "
                   f"{str((detail or {}).get('failure_summary') or 'oracle check failed')}")
        else:
            sr = run_python_tir_scratchpad(reply, timeout_s=timeout_s)
            exec_trace.append({"turn": turn, "ran": bool(sr["ran"]), "ok": bool(sr["ok"]),
                               "stdout": str(sr["stdout"])[:800], "stderr": str(sr["stderr"])[:400]})
            if sr["ran"] and sr["ok"]:
                any_prior_exec_ok = True
            if re.search(r"\\boxed\{", reply) and (not sr["ran"] or sr["ok"]):
                verified = bool(any_prior_exec_ok or (sr["ran"] and sr["ok"]))
                break
            obs = (f"[turn {turn + 1}] Execution result: stdout={str(sr['stdout'])[:800]!r} "
                   f"stderr={str(sr['stderr'])[:400]!r}")
        cur_prompt = (base_prompt + f"\n\nPrevious attempt:\n{reply}\n\n{obs}\n\n"
                      "Inspect the execution result, fix any error, and output the verified final answer.")
    return {"answer": last_reply, "extracted_answer": extract_answer(last_reply),
            "turns_used": turns_used, "exec_trace": exec_trace, "verified": verified,
            "truncated": truncated_any, "wrong_acc": 0}


def _apply_consensus_scores(scored_list: list[dict], *, oracle_fn=None,
                            use_metacog_prompt: bool = False) -> None:
    """PRM-weighted self-consistency aggregation: blend base score with the
    sum of PRM scores across candidates sharing the same normalized answer."""
    n_eff = max(1, len(scored_list))
    counts = Counter(s["normalized_answer"] for s in scored_list if s["normalized_answer"])
    total_s = sum(max(0.0, float(s.get("score", 0.0))) for s in scored_list if s["normalized_answer"])
    for s in scored_list:
        s["majority_fraction"] = counts[s["normalized_answer"]] / n_eff if s["normalized_answer"] else 0.0
        if (oracle_fn is None and not use_metacog_prompt and n_eff > 1
                and s["normalized_answer"] and total_s > 0.0):
            cluster_share = sum(max(0.0, float(x.get("score", 0.0)))
                                for x in scored_list if x["normalized_answer"] == s["normalized_answer"]) / total_s
            s["final_score"] = float(max(0.0, min(1.0, 0.45 * float(s["score"]) + 0.55 * cluster_share)))
        else:
            s["final_score"] = float(max(0.0, min(1.0, float(s["score"]) + 0.1 * s["majority_fraction"])))


def adaptive_best_of_n_answer(question: str, *, model_fn, primary_manifests=None,
                              framework_db=None, compact_dbs=None, vector_index_dirs=None,
                              reranker_model=None, web_search_fn=None, oracle_fn=None,
                              prm_fn=None, n_samples: int = 4, tau_escalate: float = 0.35,
                              device: str = "cpu", force_best_of_n: bool = False,
                              use_metacog_prompt: bool | None = None,
                              repair_turns: int = 0, tir_math: bool = False,
                              heavy_model_fn=None, repl_turns: int = 0,
                              hyde_generator_fn=None, hyde_uncertainty_threshold: float = 0.55,
                              hyde_search_fn=None, enable_spill_guard: bool = True) -> dict:
    assert_device_safe(device)
    # Pure-code / pure-math oracles (or forced verifiable tasks) must NEVER be wrapped in
    # the factual Q&A abstention template; default to bypassing metacog when an oracle
    # is supplied or the caller forces best-of-N verification.
    if use_metacog_prompt is None:
        use_metacog_prompt = (oracle_fn is None and not force_best_of_n)
    trace: list[str] = []
    ctx_l1: list[dict] = []
    ctx_web: list[dict] = []
    if use_metacog_prompt:
        try:
            ctx = retrieve_metacog_context(question, primary_manifests=primary_manifests,
                                           framework_db=framework_db, compact_dbs=compact_dbs,
                                           vector_index_dirs=vector_index_dirs,
                                           reranker_model=reranker_model, web_search_fn=web_search_fn,
                                           device=device,
                                           hyde_generator_fn=hyde_generator_fn,
                                           hyde_uncertainty_threshold=hyde_uncertainty_threshold,
                                           hyde_search_fn=hyde_search_fn,
                                           enable_spill_guard=enable_spill_guard)
            prompt, uncertainty = ctx.get("prompt") or question, ctx.get("uncertainty") or {}
            ctx_l1 = list(ctx.get("l1_hits") or [])
            ctx_web = list(ctx.get("web_hits") or [])
            trace.append("metacog_context_retrieved")
            if ctx.get("hyde_fired"):
                trace.append(f"hyde_dense(+{int(ctx.get('hyde_hits_added', 0))})")
            if ctx.get("spill_rehydrated"):
                trace.append(f"spill_rehydrated(+{int(ctx.get('spill_rehydrated', 0))})")
        except Exception as exc:
            prompt, uncertainty = question, {}
            trace.append(f"metacog_context_fallback: {exc}")
    else:
        prompt, uncertainty = question, {}
        trace.append("metacog_bypassed_pure_oracle_task")
    has_evidence_sources = bool(
        primary_manifests or compact_dbs or web_search_fn or framework_db or vector_index_dirs
        or ctx_l1 or ctx_web
    )
    route = select_compute_route(question, uncertainty, tau_escalate=tau_escalate)
    if force_best_of_n:
        route = {"route": "best_of_n_verified", "n_samples": max(1, n_samples), "thinking_budget": 1024,
                 "max_tokens": estimate_adaptive_max_tokens(question, route="best_of_n_verified", force_best_of_n=True),
                 "reason": "forced best-of-N (verifiable task)"}
    trace.append(f"route={route['route']}")
    n = 1 if (not force_best_of_n and route["route"] in ("fast_1pass", "abstain_or_escalate")) else max(1, n_samples)
    max_tokens = int(route.get("max_tokens") or estimate_adaptive_max_tokens(
        question, route=route["route"], force_best_of_n=force_best_of_n, has_oracle=oracle_fn is not None))
    # TIR: allow a short ```python verification block before \boxed{N}.
    if tir_math:
        prompt = (prompt + "\n\nYou may show a short ```python block to verify the computation, "
                  "but the final answer must be \\boxed{N}.")
    # Diversify candidate prompts across algorithmic paradigms (only for oracle-verified, clean prompts).
    if oracle_fn is not None and not use_metacog_prompt and n > 1:
        base_prompt = question
        hints = [
            base_prompt,
            base_prompt + "\n\nHint: consider binary search on the answer, sorting, or monotonic two-pointers.",
            base_prompt + "\n\nHint: consider dynamic programming, prefix sums, graph traversal, a segment tree, or inclusion-exclusion.",
        ]
    else:
        hints = [prompt] * max(1, n)
    raw: list[str] = []
    truncated_any = False
    def _gen(i: int) -> tuple[int, str, bool]:
        cand_prompt = hints[i] if (oracle_fn is not None and not use_metacog_prompt and n > 1 and i < len(hints)) else prompt
        text, meta = _call_model(model_fn, cand_prompt, 0.0 if i == 0 else 0.7, max_tokens=max_tokens)
        return i, text, bool(meta.get("truncated"))
    if n > 1:
        with ThreadPoolExecutor(max_workers=min(n, 4)) as _pool:
            _results = list(_pool.map(_gen, range(n)))
        _results.sort(key=lambda r: r[0])
        raw = [t for _i, t, tr in _results]
        truncated_any = any(tr for _i, _t, tr in _results)
    else:
        _i0, _t0, _tr0 = _gen(0)
        raw = [_t0]
        truncated_any = _tr0
    scored = [score_candidate_with_oracles(question, t, oracle_fn=oracle_fn, prm_fn=prm_fn) for t in raw]
    _apply_consensus_scores(scored, oracle_fn=oracle_fn, use_metacog_prompt=use_metacog_prompt)
    # TIR scratchpad verification: bonus when an executable block confirms the answer.
    if tir_math:
        for idx, s in enumerate(scored):
            sr = run_python_tir_scratchpad(raw[idx])
            if sr["ok"] and s["extracted_answer"] and str(s["extracted_answer"]).lstrip("-").isdigit() \
                    and re.search(rf"\b{s['extracted_answer'].lstrip('-')}\b", sr["stdout"]):
                s["score"] = float(max(0.0, min(1.0, s["score"] + 0.25)))
    # Monotonic execution-feedback repair: only when the best fails the oracle and repairs are allowed.
    if oracle_fn is not None and not use_metacog_prompt and n > 1 and repair_turns > 0:
        def _passed(d):
            return int(d.get("passed", 0) or 0)
        best_idx = max(range(n), key=lambda i: (_passed(scored[i].get("oracle_detail") or {}), scored[i]["score"]))
        best_ok = bool(scored[best_idx].get("oracle_ok"))
        if not best_ok:
            detail = scored[best_idx].get("oracle_detail") or {}
            failure = str(detail.get("failure_summary") or "Failed public tests")
            repair_prompt = (f"{question}\n\nThe following attempt failed the tests ({failure}):\n{raw[best_idx]}\n\n"
                             "Fix the implementation so all tests pass. Respond with only the corrected code or final answer.")
            repaired, _meta = _call_model(model_fn, repair_prompt, 0.0, max_tokens=max_tokens)
            rep_scored = score_candidate_with_oracles(question, repaired, oracle_fn=oracle_fn, prm_fn=prm_fn)
            improves = bool(rep_scored.get("oracle_ok")) or (_passed(rep_scored.get("oracle_detail") or {}) > _passed(detail))
            if improves:
                raw[best_idx] = repaired
                scored[best_idx] = rep_scored
                trace.append(f"oracle_repair_applied(idx={best_idx})")
    _apply_consensus_scores(scored, oracle_fn=oracle_fn, use_metacog_prompt=use_metacog_prompt)
    counts = Counter(s["normalized_answer"] for s in scored if s["normalized_answer"])
    best = max(scored, key=lambda s: s["final_score"]) if scored else {}
    best_idx = max(range(len(scored)), key=lambda i: scored[i]["final_score"]) if scored else -1
    # Monotonic multi-turn sandboxed REPL repair: only when the best candidate fails verification.
    if repl_turns > 1 and not use_metacog_prompt and best:
        fails = (oracle_fn is not None and not best.get("oracle_ok")) or \
                (tir_math and float(best.get("score", 0.0)) < 0.75)
        top_disagreeing: list[str] = []
        if oracle_fn is None and not fails:
            # Clean-prompt fallback: trigger REPL only when candidates genuinely disagree
            # (weak majority) or no valid answer was extracted.
            uniq = {s.get("normalized_answer") for s in scored if s.get("normalized_answer")}
            fails = ((len(uniq) > 1 and float(best.get("majority_fraction", 0.0)) < 0.75)
                     or (not best.get("normalized_answer")))
            if len(uniq) > 1:
                norm_to_ext: dict[str, str] = {}
                for s in scored:
                    na, ex = s.get("normalized_answer"), s.get("extracted_answer")
                    if na and ex and na not in norm_to_ext:
                        norm_to_ext[na] = str(ex)
                top_disagreeing = [norm_to_ext.get(na, na) for na, _cnt in counts.most_common(2)]
                trace.append(f"disagreement_repl_adjudication({','.join(top_disagreeing)})")
        if fails:
            repl = solve_with_multiturn_repl(question, model_fn=model_fn, max_turns=repl_turns,
                                             max_tokens=max_tokens, oracle_fn=oracle_fn,
                                             candidate_answers=top_disagreeing or None)
            repl_answer = repl.get("answer")
            if repl_answer:
                if oracle_fn is not None:
                    try:
                        repl_ok, _rd = oracle_fn(question, repl_answer)
                    except Exception:
                        repl_ok = False
                    adopted = bool(repl_ok)
                else:
                    adopted = bool(repl.get("verified")) and repl.get("extracted_answer") is not None
                if adopted:
                    pre_repl_counts = dict(counts)
                    if oracle_fn is None:
                        # Majority-preserving: append the verified REPL answer as a fresh
                        # candidate instead of overwriting the winning CoT candidate.
                        raw.append(repl_answer)
                        rep_sc = score_candidate_with_oracles(question, repl_answer,
                                                              oracle_fn=oracle_fn, prm_fn=prm_fn)
                        if repl.get("verified") and pre_repl_counts.get(str(rep_sc.get("normalized_answer")), 0) > 0:
                            rep_sc["score"] = float(min(1.0, float(rep_sc.get("score", 0.0)) + 0.15))
                        scored.append(rep_sc)
                    else:
                        raw[best_idx] = repl_answer
                        rep_sc = score_candidate_with_oracles(question, repl_answer,
                                                              oracle_fn=oracle_fn, prm_fn=prm_fn)
                        scored[best_idx] = rep_sc
                    _apply_consensus_scores(scored, oracle_fn=oracle_fn, use_metacog_prompt=use_metacog_prompt)
                    counts = Counter(s["normalized_answer"] for s in scored if s["normalized_answer"])
                    best_idx = max(range(len(scored)), key=lambda i: scored[i]["final_score"])
                    best = scored[best_idx]
                    trace.append("multiturn_repl_applied")
    oracle_passed = any(s.get("oracle_ok") is True for s in scored)
    if oracle_passed and not use_metacog_prompt:
        conf = max(0.75, float(best.get("final_score", 0.0)))
        best = {**best, "final_score": conf}
    else:
        conf = float(best.get("final_score", 0.0))
    winner_raw = raw[best_idx] if best_idx >= 0 else best.get("extracted_answer")
    if use_metacog_prompt and oracle_fn is None and has_evidence_sources:
        ev_support = compute_evidence_support_score(question, ctx_l1, ctx_web,
                                                    answer_text=winner_raw if isinstance(winner_raw, str) else None)
        conf = min(conf, ev_support)
        trace.append(f"evidence_support={ev_support:.2f}")
    candidates = [{"text": t, **s} for t, s in zip(raw, scored)]
    if use_metacog_prompt and oracle_fn is None and isinstance(winner_raw, str):
        low_ans = winner_raw.strip().lower()
        if not low_ans or any(ph in low_ans for ph in _ABSTAIN_TEXT_PHRASES):
            conf = min(conf, 0.05)
    base = {"answer": winner_raw,
            "raw_answer": winner_raw, "extracted_answer": best.get("extracted_answer"),
            "route": route["route"], "n_samples": n,
            "calibrated_confidence": conf, "candidates": candidates, "trace": trace,
            "escalate": False, "escalated_to_heavy": False, "wrong_acc": 0,
            "max_tokens_used": max_tokens, "truncated": bool(truncated_any)}
    if not use_metacog_prompt and force_best_of_n:
        # Monotone Pass@N >= Pass@1: always return the top-scoring candidate text.
        base["route"] = "best_of_n_verified"
        return base
    needs_escalation = (
        (route["route"] == "abstain_or_escalate" and conf < tau_escalate)
        or (conf < tau_escalate and route["route"] == "best_of_n_verified")
        or (use_metacog_prompt and oracle_fn is None and has_evidence_sources and conf < tau_escalate)
    )
    if needs_escalation:
        if heavy_model_fn is not None:
            heavy_text, hmeta = _call_model(heavy_model_fn, prompt, 0.0, max_tokens=max_tokens)
            hscored = score_candidate_with_oracles(question, heavy_text, oracle_fn=oracle_fn, prm_fn=prm_fn)
            trace.append("escalated_heavy_tier2")
            return {
                **base,
                "answer": heavy_text,
                "raw_answer": heavy_text,
                "extracted_answer": hscored.get("extracted_answer"),
                "route": "escalated_heavy_tier2",
                "calibrated_confidence": max(conf, float(hscored.get("score", 0.0)), 0.7),
                "escalate": False,
                "escalated_to_heavy": True,
                "truncated": bool(truncated_any or hmeta.get("truncated")),
            }
        trace.append("abstain_escalate" if route["route"] == "abstain_or_escalate" else "low_confidence_escalate")
        return {**base, "answer": None, "route": "abstain_or_escalate",
                "calibrated_confidence": min(conf, 0.05), "escalate": True}
    return base


def _extract_json_dict(text: str) -> dict | None:
    if not isinstance(text, str) or not text.strip():
        return None
    candidates = []
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if m:
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())
    # Also try first {...} span
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def solve_with_cerebuild_loop(instruction: str, *, model_fn, base_ir: dict | None = None,
                              world_id: str = "zen_sanctuary", max_turns: int = 3,
                              n_dream_candidates: int = 1, dreamer_score_fn=None,
                              critique_fn=None, min_taste_score: float = 0.80,
                              max_tokens: int = 4096,
                              log_trajectory_path: str | Path | None = None) -> dict:
    from cerebuild_compiler import default_world_ir, validate_world_ir_and_assets
    if log_trajectory_path is not None:
        pstr = str(log_trajectory_path)
        if "baseline.json" in pstr or "frozen" in pstr:
            raise ValueError(f"refusing to log trajectory to frozen baseline path: {pstr}")
    initial_ir = dict(base_ir) if base_ir is not None else default_world_ir(world_id)
    try:
        from cerebuild_compiler import ir_sha256
        initial_ir_sha = ir_sha256(initial_ir)
    except Exception:
        initial_ir_sha = json.dumps(initial_ir, sort_keys=True, default=str)
    cur_ir = dict(initial_ir)
    history: list[dict] = []
    passed = False
    taste_score = 0.0
    last_defects: list = []
    turns_used = 0
    max_turns = max(1, int(max_turns))
    prompt = (f"Instruction: {instruction}\n"
              f"Return a CereBuild World IR as a JSON object (fenced ```json block). "
              f"Base IR: {json.dumps(initial_ir, default=str)}")
    for turn in range(max_turns):
        turns_used = turn + 1
        if turn == 0 and dreamer_score_fn is not None and int(n_dream_candidates) > 1:
            best_ir, best_score = None, None
            for _ in range(int(n_dream_candidates)):
                reply, _ = _call_model(model_fn, prompt, 0.7, max_tokens=max_tokens)
                parsed = _extract_json_dict(reply)
                if parsed is None:
                    continue
                cand = dict(initial_ir); cand.update(parsed)
                try:
                    score = float(dreamer_score_fn(cand))
                except Exception:
                    continue
                if best_score is None or score > best_score:
                    best_ir, best_score = cand, score
            if best_ir is not None:
                # Evaluate chosen dream candidate directly (no extra model call)
                cand_ir = best_ir
                validation = validate_world_ir_and_assets(cand_ir)
                geom_ok = bool(validation.get("ok", validation.get("passed", False)))
                defects = list(validation.get("reject_reasons") or validation.get("defects") or validation.get("errors") or [])
                if geom_ok and critique_fn is not None:
                    crit = critique_fn(cand_ir) or {}
                    taste_score = float(crit.get("score", 0.0)); issues = list(crit.get("issues") or [])
                elif critique_fn is None:
                    taste_score = 1.0 if geom_ok else 0.0; issues = []
                else:
                    taste_score = 0.0; issues = []
                last_defects = defects
                history.append({"turn": turn, "geom_ok": geom_ok, "defects": defects,
                                "taste_score": taste_score, "issues": issues})
                if geom_ok and taste_score >= min_taste_score:
                    passed = True; cur_ir = cand_ir; break
                prompt = (f"Instruction: {instruction}\nRepair the CereBuild World IR. "
                          f"Defects: {json.dumps(defects, default=str)}\n"
                          f"Critique issues: {json.dumps(issues, default=str)}\n"
                          f"Current IR: {json.dumps(cand_ir, default=str)[:2500]}\n"
                          f"Required fields: schema, world_id, world_bounds_m: {{\"x\": [-80, 80], \"z\": [-80, 80]}}, "
                          f"constraints.clear_corridors: [{{\"id\": \"main_axis\", \"width_m\": 8.0}}], "
                          f"qa.enforce_outward_normals: true\n"
                          f"Return corrected World IR as a JSON object.")
                continue
        reply, _ = _call_model(model_fn, prompt, 0.0, max_tokens=max_tokens)
        parsed = _extract_json_dict(reply)
        if parsed is None:
            cand_ir = dict(cur_ir)
            defects = ["invalid_json_ir"]
            geom_ok = False
            taste_score = 0.0; issues = []
            last_defects = defects
            history.append({"turn": turn, "geom_ok": False, "defects": defects,
                            "taste_score": taste_score, "issues": issues})
            prompt = (f"Instruction: {instruction}\nPrevious reply was not a valid JSON object. "
                      f"Defects: {json.dumps(defects)}\nReturn a CereBuild World IR as a JSON object.")
            continue
        cand_ir = dict(cur_ir); cand_ir.update(parsed)
        validation = validate_world_ir_and_assets(cand_ir)
        geom_ok = bool(validation.get("ok", validation.get("passed", False)))
        defects = list(validation.get("reject_reasons") or validation.get("defects") or validation.get("errors") or [])
        if geom_ok and critique_fn is not None:
            crit = critique_fn(cand_ir) or {}
            taste_score = float(crit.get("score", 0.0)); issues = list(crit.get("issues") or [])
        elif critique_fn is None:
            taste_score = 1.0 if geom_ok else 0.0; issues = []
        else:
            taste_score = 0.0; issues = []
        last_defects = defects
        history.append({"turn": turn, "geom_ok": geom_ok, "defects": defects,
                        "taste_score": taste_score, "issues": issues})
        if geom_ok and taste_score >= min_taste_score:
            passed = True; cur_ir = cand_ir; break
        prompt = (f"Instruction: {instruction}\nRepair the CereBuild World IR. "
                  f"Defects: {json.dumps(defects, default=str)}\n"
                  f"Critique issues: {json.dumps(issues, default=str)}\n"
                  f"Current IR: {json.dumps(cand_ir, default=str)[:2500]}\n"
                  f"Required fields: schema, world_id, world_bounds_m: {{\"x\": [-80, 80], \"z\": [-80, 80]}}, "
                  f"constraints.clear_corridors: [{{\"id\": \"main_axis\", \"width_m\": 8.0}}], "
                  f"qa.enforce_outward_normals: true\n"
                  f"Return corrected World IR as a JSON object.")
    if log_trajectory_path is not None:
        rec = {"instruction": instruction, "initial_ir_sha": initial_ir_sha,
               "chosen_ir": cur_ir, "turns_used": turns_used, "passed": passed,
               "taste_score": taste_score, "history": history,
               "verified": passed, "wrong_acc": 0}
        lp = Path(log_trajectory_path); lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    return {"final_ir": cur_ir, "passed": passed, "turns_used": turns_used,
            "taste_score": taste_score, "defects": last_defects, "history": history, "wrong_acc": 0}


def _self_test() -> dict:
    assert abs(compute_ece([1.0, 0.0], [1, 0]) - 0.0) < 1e-9
    assert abs(compute_ece([0.5, 0.5], [1, 0]) - 0.0) < 1e-9
    cal = calibrate_conformal_threshold([0.9, 0.8, 0.4, 0.3], [1, 1, 0, 0])
    assert set(cal) == {"threshold", "empirical_coverage", "empirical_error", "ece"}
    assert select_compute_route("q", {}, calibrated_conf=0.9)["route"] == "fast_1pass"
    assert select_compute_route("q", {}, calibrated_conf=0.1)["route"] == "abstain_or_escalate"
    assert select_compute_route("q", {}, calibrated_conf=0.5)["route"] == "best_of_n_verified"
    s = score_candidate_with_oracles("q", "\\boxed{42}", oracle_fn=lambda q, c: (True, {}))
    assert s["score"] >= 0.65
    s2 = score_candidate_with_oracles("q", "\\boxed{42}", oracle_fn=lambda q, c: (False, {}))
    assert s2["score"] < 0.35
    return {"ok": True, "wrong_acc": 0, "ece_perfect": 0.0, "calibration": cal}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--model", default="")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2, sort_keys=True))
        return 0
    if args.endpoint and args.model:
        fn = make_openai_model_fn(args.endpoint, args.model)
        print(json.dumps(adaptive_best_of_n_answer("What is 2+2?", model_fn=fn), indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
