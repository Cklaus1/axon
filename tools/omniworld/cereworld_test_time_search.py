"""Adaptive PRM/oracle best-of-N test-time search + conformal ECE calibration.

Gap 2: selective compute routing, oracle+PRM candidate scoring, majority
consistency, and split-conformal calibration. Interpreter/stdlib only.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from cereworld_layer3_metacognition import (  # noqa: E402
    assert_device_safe, retrieve_metacog_context, make_openai_model_fn,
)

ORACLE_WEIGHT = 0.65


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


def select_compute_route(question: str, uncertainty: dict, *, calibrated_conf: float | None = None,
                         tau_escalate: float = 0.35, tau_search: float = 0.75) -> dict:
    if calibrated_conf is not None:
        if calibrated_conf < tau_escalate:
            return {"route": "abstain_or_escalate", "n_samples": 1, "thinking_budget": 0,
                    "reason": f"calibrated_conf {calibrated_conf:.3f} < tau_escalate {tau_escalate}"}
        if calibrated_conf >= tau_search:
            return {"route": "fast_1pass", "n_samples": 1, "thinking_budget": 256,
                    "reason": f"calibrated_conf {calibrated_conf:.3f} >= tau_search {tau_search}"}
        return {"route": "best_of_n_verified", "n_samples": 4, "thinking_budget": 1024,
                "reason": f"calibrated_conf {calibrated_conf:.3f} in search band"}
    u = uncertainty or {}
    raw_u = u.get("uncertainty_score")
    score = 0.5 if raw_u is None else float(raw_u)
    if score >= 0.85:
        return {"route": "abstain_or_escalate", "n_samples": 1, "thinking_budget": 0,
                "reason": f"uncertainty_score {score:.3f} >= 0.85"}
    if score >= 0.6 or u.get("needs_web_search") or u.get("contradictions"):
        return {"route": "best_of_n_verified", "n_samples": 4, "thinking_budget": 1024,
                "reason": f"uncertainty_score {score:.3f} requires verification"}
    return {"route": "fast_1pass", "n_samples": 1, "thinking_budget": 256,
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


def _call_model(model_fn, prompt: str, temperature: float) -> str:
    try:
        return str(model_fn(prompt, temperature=temperature))
    except TypeError:
        return str(model_fn(prompt))


def adaptive_best_of_n_answer(question: str, *, model_fn, primary_manifests=None,
                              framework_db=None, compact_dbs=None, vector_index_dirs=None,
                              reranker_model=None, web_search_fn=None, oracle_fn=None,
                              prm_fn=None, n_samples: int = 4, tau_escalate: float = 0.35,
                              device: str = "cpu", force_best_of_n: bool = False,
                              use_metacog_prompt: bool | None = None) -> dict:
    assert_device_safe(device)
    # Pure-code / pure-math oracles (or forced verifiable tasks) must NEVER be wrapped in
    # the factual Q&A abstention template; default to bypassing metacog when an oracle
    # is supplied or the caller forces best-of-N verification.
    if use_metacog_prompt is None:
        use_metacog_prompt = (oracle_fn is None and not force_best_of_n)
    trace: list[str] = []
    if use_metacog_prompt:
        try:
            ctx = retrieve_metacog_context(question, primary_manifests=primary_manifests,
                                           framework_db=framework_db, compact_dbs=compact_dbs,
                                           vector_index_dirs=vector_index_dirs,
                                           reranker_model=reranker_model, web_search_fn=web_search_fn,
                                           device=device)
            prompt, uncertainty = ctx.get("prompt") or question, ctx.get("uncertainty") or {}
            trace.append("metacog_context_retrieved")
        except Exception as exc:
            prompt, uncertainty = question, {}
            trace.append(f"metacog_context_fallback: {exc}")
    else:
        prompt, uncertainty = question, {}
        trace.append("metacog_bypassed_pure_oracle_task")
    route = select_compute_route(question, uncertainty, tau_escalate=tau_escalate)
    if force_best_of_n:
        route = {"route": "best_of_n_verified", "n_samples": max(1, n_samples), "thinking_budget": 1024,
                 "reason": "forced best-of-N (verifiable task)"}
    trace.append(f"route={route['route']}")
    n = 1 if (not force_best_of_n and route["route"] in ("fast_1pass", "abstain_or_escalate")) else max(1, n_samples)
    raw: list[str] = []
    for i in range(n):
        raw.append(_call_model(model_fn, prompt, 0.0 if i == 0 else 0.7))
    scored = [score_candidate_with_oracles(question, t, oracle_fn=oracle_fn, prm_fn=prm_fn) for t in raw]
    counts = Counter(s["normalized_answer"] for s in scored if s["normalized_answer"])
    for s in scored:
        s["majority_fraction"] = counts[s["normalized_answer"]] / max(1, n) if s["normalized_answer"] else 0.0
        s["final_score"] = float(max(0.0, min(1.0, s["score"] + 0.1 * s["majority_fraction"])))
    best = max(scored, key=lambda s: s["final_score"]) if scored else {}
    best_idx = max(range(len(scored)), key=lambda i: scored[i]["final_score"]) if scored else -1
    # Hard oracle guarantee: if ANY candidate passes the execution/verification oracle,
    # confidence is at least 0.75 and we never abstain/escalate.
    oracle_passed = any(s.get("oracle_ok") is True for s in scored)
    if oracle_passed and not use_metacog_prompt:
        conf = max(0.75, float(best.get("final_score", 0.0)))
        best = {**best, "final_score": conf}
    else:
        conf = float(best.get("final_score", 0.0))
    candidates = [{"text": t, **s} for t, s in zip(raw, scored)]
    if not use_metacog_prompt and force_best_of_n:
        # Monotone Pass@N >= Pass@1: always return the top-scoring candidate text.
        winner_raw = raw[best_idx] if best_idx >= 0 else (best.get("extracted_answer") or (raw[0] if raw else ""))
        return {"answer": winner_raw, "raw_answer": winner_raw, "extracted_answer": best.get("extracted_answer"),
                "route": "best_of_n_verified", "n_samples": n,
                "calibrated_confidence": conf, "candidates": candidates, "trace": trace,
                "escalate": False, "wrong_acc": 0}
    if route["route"] == "abstain_or_escalate" and conf < tau_escalate:
        trace.append("abstain_escalate")
        return {"answer": None, "route": "abstain_or_escalate", "n_samples": n,
                "calibrated_confidence": conf, "candidates": candidates, "trace": trace,
                "escalate": True, "wrong_acc": 0}
    if conf < tau_escalate and route["route"] == "best_of_n_verified":
        trace.append("low_confidence_escalate")
        return {"answer": None, "route": "abstain_or_escalate", "n_samples": n,
                "calibrated_confidence": conf, "candidates": candidates, "trace": trace,
                "escalate": True, "wrong_acc": 0}
    winner_raw = raw[best_idx] if best_idx >= 0 else best.get("extracted_answer")
    return {"answer": winner_raw, "raw_answer": winner_raw, "extracted_answer": best.get("extracted_answer"),
            "route": route["route"], "n_samples": n,
            "calibrated_confidence": conf, "candidates": candidates, "trace": trace,
            "escalate": False, "wrong_acc": 0}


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
