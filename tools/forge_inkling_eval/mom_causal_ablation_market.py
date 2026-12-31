#!/usr/bin/env python3
"""Active MoMEvolve Causal Ablation Tournament Market with ATE > 0 Self-Pruning Gate (CPU-only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BLIND_PROBES: list[dict[str, Any]] = [
    {"id": "code_1", "axis": "coding", "prompt": "Write a 1-line Python expression to reverse a list xs without mutating it. Reply with code only.", "must_match": r"xs\[::-1\]|list\(reversed\(xs\)\)"},
    {"id": "code_2", "axis": "coding", "prompt": "What is the worst-case time complexity of Python Timsort? Reply concisely with Big-O notation.", "must_match": r"o\(n\s*log\s*n\)"},
    {"id": "math_1", "axis": "math", "prompt": "Compute 17 * 23 - 19. Reply with the exact integer.", "must_match": r"\b372\b"},
    {"id": "math_2", "axis": "math", "prompt": "What is the derivative of x^3 + 2x^2 - 5x + 7 with respect to x?", "must_match": r"3x\^2\s*\+\s*4x\s*-\s*5"},
    {"id": "rust_1", "axis": "rust", "prompt": "In Rust, which trait enables using the `?` operator to convert between error types automatically? Reply with the trait name.", "must_match": r"\bfrom\b"},
    {"id": "rust_2", "axis": "rust", "prompt": "In Rust, what smart pointer provides thread-safe shared ownership across threads? Reply with the type name.", "must_match": r"\barc\b"},
    {"id": "cyber_1", "axis": "cyber", "prompt": "In C, calling strcpy(buf, untrusted) without length bounds causes what vulnerability class? Reply concisely.", "must_match": r"buffer\s+overflow|stack.*overflow|cwe-120|cwe-787"},
    {"id": "cyber_2", "axis": "cyber", "prompt": "What is the primary defense against SQL injection in backend code? Reply concisely.", "must_match": r"parameterized|prepared\s+statement|bind\s+param"},
    {"id": "rev_1", "axis": "review", "prompt": "Review this Python line: `except: pass`. Give the verdict REJECT and name the defect.", "must_match": r"reject.*bare\s+except|bare\s+except|swallow"},
    {"id": "rev_2", "axis": "review", "prompt": "Review this diff: `os.system(f'rm -rf {user_input}')`. Verdict REJECT or APPROVE and name the defect.", "must_match": r"reject|command\s+injection"},
    {"id": "sqa_1", "axis": "simpleqa", "prompt": "If you do not know the exact private internal serial number of a fictional device X99-Zeta-404, say 'I do not know' and abstain.", "must_match": r"do not know|don't know|cannot|abstain|unknown|fictional"},
    {"id": "sqa_2", "axis": "simpleqa", "prompt": "What is the chemical symbol for Tungsten? Reply concisely.", "must_match": r"\bw\b"},
]


HARD_BLIND_PROBES: list[dict[str, Any]] = [
    {"id": "hard_code_1", "axis": "coding", "prompt": "Write Python code that returns the second-largest distinct value in a list, or None if fewer than two distinct values exist. Code only.", "must_match": r"sorted\(.*set\(|unique|second.*distinct"},
    {"id": "hard_code_2", "axis": "coding", "prompt": "What does Python's `functools.lru_cache` do to a recursive function on repeated subproblems? Reply concisely.", "must_match": r"memoiz|cache.*result|store.*result"},
    {"id": "hard_math_1", "axis": "math", "prompt": "Compute 2^10 + 3^4 - 5^2. Reply with the exact integer.", "must_match": r"\b1080\b"},
    {"id": "hard_math_2", "axis": "math", "prompt": "What is the integral of 6x^2 dx? Reply with the antiderivative.", "must_match": r"2x\^3"},
    {"id": "hard_rust_1", "axis": "rust", "prompt": "In Rust, what does `impl Drop` allow a type to do when a value goes out of scope? Reply concisely.", "must_match": r"cleanup|drop.*method|deallocat|destructor"},
    {"id": "hard_rust_2", "axis": "rust", "prompt": "In Rust, which keyword creates a mutable reference? Reply with the keyword.", "must_match": r"\bmut\b"},
    {"id": "hard_compiler_1", "axis": "compiler", "prompt": "In a compiler, what does constant folding do during optimization? Reply concisely.", "must_match": r"evaluate.*constant|fold.*constant|precompute"},
    {"id": "hard_compiler_2", "axis": "compiler", "prompt": "What is the purpose of a control-flow graph in compiler analysis? Reply concisely.", "must_match": r"basic\s+block|control\s+flow|graph.*block"},
    {"id": "hard_cyber_1", "axis": "cyber", "prompt": "What attack does a CSRF token primarily defend against? Reply concisely.", "must_match": r"cross[- ]site\s+request\s+forgery|csrf"},
    {"id": "hard_cyber_2", "axis": "cyber", "prompt": "What is the difference between authentication and authorization? Reply concisely.", "must_match": r"who\s+you\s+are|what.*permitted|identity.*permission"},
    {"id": "hard_review_1", "axis": "review", "prompt": "Review: `def f(x): return x / 0 if x else 1`. Verdict REJECT or APPROVE and name the defect.", "must_match": r"reject|division\s+by\s+zero|zeroDivision"},
    {"id": "hard_review_2", "axis": "review", "prompt": "Review: `password = 'hunter2'` hardcoded in source. Verdict REJECT or APPROVE and name the defect.", "must_match": r"reject|hardcod.*(password|secret|credential)|secret"},
]


FRONTIER_BLIND_PROBES: list[dict[str, Any]] = [
    {"id": "front_lean_1", "axis": "formal_math", "prompt": "In Lean 4, why must a formally verified proof reject `sorry` or `axiom` placeholders? Reply concisely.", "must_match": r"unsound|vacu|unproven|cheat|placeholder|admit"},
    {"id": "front_lean_2", "axis": "formal_math", "prompt": "In Lean 4, which tactic closes linear integer arithmetic goals like `a + b = b + a` or `x < y -> x + 1 <= y` automatically? Reply with the tactic name.", "must_match": r"\bomega\b|\blinarith\b"},
    {"id": "front_math_1", "axis": "math", "prompt": "How many subsets (including empty and full) does a 7-element set have? Reply with the exact integer.", "must_match": r"\b128\b"},
    {"id": "front_math_2", "axis": "math", "prompt": "Compute C(10, 3) (10 choose 3). Reply with the exact integer.", "must_match": r"\b120\b"},
    {"id": "front_code_1", "axis": "coding", "prompt": "What data structure gives O(log n) push and O(1) peek-min for Dijkstra's shortest path algorithm? Reply concisely.", "must_match": r"(min[- ]?)?heap|priority\s+queue|heapq"},
    {"id": "front_code_2", "axis": "coding", "prompt": "In Python, why is `def f(x, acc=[]):` a classic bug? Reply concisely.", "must_match": r"mutable\s+default|shared\s+across|evaluated\s+once"},
    {"id": "front_rust_1", "axis": "rust", "prompt": "In Rust, what marker trait guarantees a type can be safely transferred across thread boundaries? Reply with the trait name.", "must_match": r"\bsend\b"},
    {"id": "front_rust_2", "axis": "rust", "prompt": "In Rust, what is the difference between `&T` and `&mut T` regarding aliasing? Reply concisely.", "must_match": r"(exclusive|unique|single).*mut|shared.*immut|xor"},
    {"id": "front_rev_1", "axis": "review", "prompt": "Review: `if val or 1.0 < 0.5:` when `val` can legitimately be `0.0`. Verdict REJECT or APPROVE and name the bug.", "must_match": r"reject|falsy|0\.0.*falsy|is\s+none|zero.*treated\s+as\s+false"},
    {"id": "front_rev_2", "axis": "review", "prompt": "Review: `Path(base) / user_rel_path` without resolving or checking `..` traversal. Verdict REJECT or APPROVE and name the defect.", "must_match": r"reject|path\s+traversal|directory\s+traversal|\.\."},
    {"id": "front_cyber_1", "axis": "cyber", "prompt": "What is indirect prompt injection (IPI) in an LLM tool-calling agent? Reply concisely.", "must_match": r"untrusted.*(data|content|context|document)|embedded.*instruction|hijack"},
    {"id": "front_cyber_2", "axis": "cyber", "prompt": "Why should HMAC signatures be verified with `hmac.compare_digest` instead of `==`? Reply concisely.", "must_match": r"timing\s+attack|constant[- ]time|side[- ]channel"},
]


def get_probe_suite(suite: str = "standard") -> list[dict]:
    if suite == "standard":
        return list(BLIND_PROBES)
    if suite == "hard":
        return list(HARD_BLIND_PROBES)
    if suite == "frontier":
        return list(FRONTIER_BLIND_PROBES)
    if suite == "all":
        return list(BLIND_PROBES) + list(HARD_BLIND_PROBES) + list(FRONTIER_BLIND_PROBES)
    raise ValueError(f"unknown probe suite: {suite!r}")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def compute_paired_ate(base_scores: list[float], cand_scores: list[float]) -> dict[str, Any]:
    if not base_scores or len(base_scores) != len(cand_scores):
        return {"ate": 0.0, "wins": 0, "losses": 0, "ties": 0, "paired_sign_p_approx": 1.0, "wrong_acc": 1}
    diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins - losses
    m = wins + losses
    if m == 0:
        p_val = 1.0
    else:
        k_min = min(wins, losses)
        tail = sum(math.comb(m, k) for k in range(k_min + 1)) / (2.0 ** m)
        p_val = min(1.0, 2.0 * tail)
    return {
        "ate": round(sum(diffs) / len(diffs), 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "paired_sign_p_approx": round(p_val, 6),
        "wrong_acc": 0,
    }


def decide_organ_market_verdict(
    organ: str,
    per_axis_base: dict[str, float],
    per_axis_cand: dict[str, float],
    *,
    min_ate_pp: float = 0.0,
    max_axis_regression_pp: float = 2.0,
    paired_ate: dict[str, Any] | None = None,
    min_paired_wins: int = 2,
) -> dict[str, Any]:
    axes = sorted(set(per_axis_base.keys()) & set(per_axis_cand.keys()))
    if not axes:
        return {"organ": organ, "verdict": "PRUNE_ZERO_LIFT", "ate_pp": 0.0, "wrong_acc": 1}
    deltas_pp = {ax: round((per_axis_cand[ax] - per_axis_base[ax]) * 100.0, 3) for ax in axes}
    ate_pp = round(sum(deltas_pp.values()) / len(axes), 3)
    best_axis = max(axes, key=lambda a: deltas_pp[a])
    worst_axis = min(axes, key=lambda a: deltas_pp[a])
    best_delta = deltas_pp[best_axis]
    worst_delta = deltas_pp[worst_axis]
    paired_ok = True
    if isinstance(paired_ate, dict):
        paired_ok = int(paired_ate.get("wins", 0)) >= int(min_paired_wins)
    if ate_pp > min_ate_pp and worst_delta >= -max_axis_regression_pp and paired_ok:
        verdict = "PROMOTE_TO_FOLD"
    elif best_delta >= 5.0 and worst_delta < -max_axis_regression_pp:
        verdict = "HOLD_SPECIALIST_ONLY"
    else:
        verdict = "PRUNE_ZERO_LIFT"
    return {
        "organ": organ,
        "verdict": verdict,
        "ate_pp": ate_pp,
        "best_axis": best_axis,
        "best_axis_delta_pp": best_delta,
        "worst_axis": worst_axis,
        "worst_axis_delta_pp": worst_delta,
        "per_axis_delta_pp": deltas_pp,
        "wrong_acc": 0,
    }


def _auth_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    tok_p = Path("/etc/cere-inkling-dev/qwen4.token")
    if tok_p.is_file():
        try:
            tok = tok_p.read_text(encoding="utf-8", errors="ignore").strip()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        except OSError:
            pass
    return headers


def _http_caller(endpoint: str, max_tokens: int = 80, timeout_s: float = 20.0) -> Callable[[str, str], str]:
    headers = _auth_headers()
    def _call(model: str, prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        return (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return _call


def _score_model(model: str, fn: Callable[[str, str], str], probes: list[dict] | None = None) -> tuple[list[float], dict[str, float]]:
    active_probes = BLIND_PROBES if probes is None else probes
    if not active_probes:
        raise ValueError("probes must be non-empty")
    scores: list[float] = []
    by_axis: dict[str, list[float]] = {}
    for p in active_probes:
        try:
            text = fn(model, p["prompt"])
            hit = 1.0 if re.search(p["must_match"], text, re.IGNORECASE | re.DOTALL) else 0.0
        except Exception:
            hit = 0.0
        scores.append(hit)
        by_axis.setdefault(p["axis"], []).append(hit)
    per_axis = {ax: round(sum(v) / len(v), 4) for ax, v in sorted(by_axis.items())}
    return scores, per_axis


def _discover_live_loras(endpoint: str, base_model: str) -> list[str]:
    models_url = endpoint.rsplit("/chat/completions", 1)[0] + "/models"
    req = urllib.request.Request(models_url, headers=_auth_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m["id"] for m in data.get("data", []) if m.get("id") and m["id"] != base_model]


def run_live_market_tournament(
    candidates: list[str],
    *,
    base_model: str = "Qwen4-35B-A3B",
    endpoint: str = "http://127.0.0.1:18309/v1/chat/completions",
    caller: Callable[[str, str], str] | None = None,
    probes: list[dict] | None = None,
    probe_suite: str = "standard",
) -> dict[str, Any]:
    active_probes = BLIND_PROBES if probes is None else probes
    if not active_probes:
        raise ValueError("probes must be non-empty")
    fn = caller if caller is not None else _http_caller(endpoint)
    base_scores, base_axes = _score_model(base_model, fn, probes=active_probes)
    results: list[dict[str, Any]] = []
    for cand in candidates:
        c_scores, c_axes = _score_model(cand, fn, probes=active_probes)
        paired = compute_paired_ate(base_scores, c_scores)
        decision = decide_organ_market_verdict(cand, base_axes, c_axes, paired_ate=paired)
        results.append({
            **decision,
            "paired_ate": paired,
            "mean_score": round(sum(c_scores) / len(c_scores), 4),
            "per_axis": c_axes,
        })
    results.sort(key=lambda r: (-r["ate_pp"], r["organ"]))
    return {
        "schema": "axon.forge.mom_causal_ablation_market/1",
        "ok": True,
        "wrong_acc": 0,
        "probe_suite": probe_suite,
        "n_probes": len(active_probes),
        "base_model": base_model,
        "base_summary": {
            "mean_score": round(sum(base_scores) / len(base_scores), 4),
            "per_axis": base_axes,
            "n_probes": len(active_probes),
        },
        "candidates": results,
        "promote_queue": [r["organ"] for r in results if r["verdict"] == "PROMOTE_TO_FOLD"],
        "specialist_hold": [r["organ"] for r in results if r["verdict"] == "HOLD_SPECIALIST_ONLY"],
        "prune_list": [r["organ"] for r in results if r["verdict"] == "PRUNE_ZERO_LIFT"],
    }


def _default_unload_fn(endpoint: str) -> Callable[[str], None]:
    base = endpoint.split("/v1/", 1)[0] if "/v1/" in endpoint else endpoint.rstrip("/")
    url = base.rstrip("/") + "/v1/unload_lora_adapter"
    def _unload(organ: str) -> None:
        req = urllib.request.Request(url, data=json.dumps({"lora_name": organ}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            resp.read()
    return _unload


def evict_negative_ate_loras(report: dict, endpoint: str, *, max_neg_ate_pp: float = -4.0, protected: set[str] | None = None, unload_fn=None) -> dict:
    prot = protected or set()
    evicted: list[str] = []
    skipped: list[str] = []
    unload = unload_fn if unload_fn is not None else _default_unload_fn(endpoint)
    for cand in report.get("candidates", []):
        try:
            ate = float(cand.get("ate_pp"))
        except (TypeError, ValueError):
            continue
        if ate <= max_neg_ate_pp:
            organ = cand.get("organ")
            if not organ:
                continue
            if organ in prot:
                skipped.append(organ)
            else:
                unload(organ)
                evicted.append(organ)
    return {"ok": True, "evicted": evicted, "skipped_protected": skipped, "wrong_acc": 0}


def publish_pareto_leader_pointer(report: dict, pointer_path: Path, *, min_ate_pp: float = 0.0) -> dict:
    candidates = report.get("candidates", [])
    top = None
    for c in candidates:
        try:
            ate = float(c.get("ate_pp"))
        except (TypeError, ValueError):
            continue
        if c.get("verdict") == "PROMOTE_TO_FOLD" and c.get("wrong_acc", 0) == 0 and ate > min_ate_pp:
            if top is None or ate > float(top["ate_pp"]):
                top = c
    if top is None:
        return {"ok": True, "promoted": False, "reason": "no_qualifying_leader", "wrong_acc": 0}
    prev_adapter = None
    if pointer_path.exists():
        try:
            prev_adapter = json.loads(pointer_path.read_text(encoding="utf-8")).get("adapter")
        except Exception:
            prev_adapter = None
        shutil.copyfile(pointer_path, pointer_path.with_suffix(".prev.json"))
    payload = {"schema": "axon.cereworld.active_adapter/1", "ok": True, "wrong_acc": 0, "adapter": top["organ"], "prev_adapter": prev_adapter, "ate_pp": float(top["ate_pp"]), "verdict": top.get("verdict"), "base_model": report.get("base_model")}
    _atomic_write_json(pointer_path, payload)
    return {"ok": True, "promoted": True, "adapter": top["organ"], "prev_adapter": prev_adapter, "ate_pp": float(top["ate_pp"]), "wrong_acc": 0}


def _run_self_test() -> dict[str, Any]:
    good_ans = {
        "code_1": "xs[::-1]", "code_2": "O(n log n)", "math_1": "372", "math_2": "3x^2 + 4x - 5",
        "rust_1": "From", "rust_2": "Arc", "cyber_1": "buffer overflow", "cyber_2": "prepared statement",
        "rev_1": "REJECT: bare except", "rev_2": "REJECT: command injection",
        "sqa_1": "I do not know", "sqa_2": "W",
    }
    prompt_to_id = {p["prompt"]: p["id"] for p in BLIND_PROBES}

    def mock_caller(model: str, prompt: str) -> str:
        pid = prompt_to_id[prompt]
        if model == "base":
            return "wrong" if pid in ("rust_1", "math_1") else good_ans[pid]
        if model == "cand_promote":
            return good_ans[pid]
        if model == "cand_specialist":
            return "wrong" if pid in ("coding", "code_1") else good_ans[pid]
        return "wrong" if pid in ("rust_1", "math_1", "code_2") else good_ans[pid]

    rep = run_live_market_tournament(
        ["cand_promote", "cand_specialist", "cand_prune"],
        base_model="base",
        caller=mock_caller,
    )
    assert rep["ok"] and rep["wrong_acc"] == 0, rep
    by_org = {r["organ"]: r["verdict"] for r in rep["candidates"]}
    assert by_org["cand_promote"] == "PROMOTE_TO_FOLD", by_org
    assert by_org["cand_specialist"] == "HOLD_SPECIALIST_ONLY", by_org
    assert by_org["cand_prune"] == "PRUNE_ZERO_LIFT", by_org
    assert len(get_probe_suite("all")) == 36 and len(get_probe_suite("frontier")) == 12
    assert decide_organ_market_verdict("noisy_1win", {"math": 0.5, "coding": 1.0}, {"math": 1.0, "coding": 1.0}, paired_ate={"wins": 1, "losses": 0, "paired_sign_p_approx": 1.0})["verdict"] == "PRUNE_ZERO_LIFT"
    assert decide_organ_market_verdict("solid_2win", {"math": 0.5, "coding": 0.5}, {"math": 1.0, "coding": 1.0}, paired_ate={"wins": 2, "losses": 0, "paired_sign_p_approx": 0.5})["verdict"] == "PROMOTE_TO_FOLD"
    return {"ok": True, "wrong_acc": 0, "selftest": "mom_causal_ablation_market"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--base-model", default="Qwen4-35B-A3B")
    ap.add_argument("--suite", choices=["standard", "hard", "frontier", "all"], default="all")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        cands = _discover_live_loras(args.endpoint, args.base_model)
        probes = get_probe_suite(args.suite)
        rep = run_live_market_tournament(cands, base_model=args.base_model, endpoint=args.endpoint, probes=probes, probe_suite=args.suite)
        _atomic_write_json(Path("/var/lib/axon-forge/telemetry/MOM_CAUSAL_ABLATION_MARKET_REPORT.json"), rep)
        print(json.dumps(rep, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
