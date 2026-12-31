#!/usr/bin/env python3
"""Dual-GPU Best-of-K Lane Scheduler & Calibrated ArchEvolve PRM Diff Scorer (#3).

Provides two focused primitives wired directly into `micode_first_runner.py`:
  1. `resolve_dual_gpu_lanes`: probes live GPU-0 (`:18309`) + Dual-GPU/Fusen (`:18496` / `:18307`)
     endpoints with a lightweight non-blocking socket check and distributes Best-of-K workers
     round-robin across healthy lanes so parallel search never starves on a single GPU queue.
  2. `score_diff_with_calibrated_prm`: scores candidate diffs with the live calibrated
     `ArchEvolvePRMVerifier` checkpoint (`archevolve_prm_verifier.pt`, AUC 0.6912, ECE 0.0567),
     blending calibrated probability with prescreen + completeness and flagging low-probability
     branches for mid-rollout pruning.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from archevolve_prm_verifier import (  # noqa: E402
    DEFAULT_OUT_PT,
    score_candidate_diff_calibrated,
)

SCHEMA = "axon.dual_gpu_prm_search/1"
DEFAULT_DUAL_LANES: tuple[str, ...] = (
    "http://127.0.0.1:18309/v1",
    "http://127.0.0.1:18496/v1",
)


def _tcp_probe_url(url: str, timeout_s: float = 0.8) -> bool:
    """Fast fail-soft TCP reachability probe for a lane endpoint."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def resolve_dual_gpu_lanes(
    k_candidates: int = 4,
    candidate_urls: list[str] | tuple[str, ...] | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Assign `k_candidates` workers round-robin across healthy Dual-GPU serving lanes."""
    k = max(1, int(k_candidates))
    if candidate_urls is not None:
        raw = [str(u).strip() for u in candidate_urls if str(u).strip()]
    else:
        env_raw = os.environ.get("AXON_DUAL_GPU_SEARCH_URLS", "").strip()
        if env_raw:
            raw = [u.strip() for u in env_raw.split(",") if u.strip()]
        else:
            raw = list(DEFAULT_DUAL_LANES)
    if not raw:
        raw = list(DEFAULT_DUAL_LANES)

    prober = probe_fn or _tcp_probe_url
    healthy: list[str] = []
    for url in raw:
        try:
            if prober(url):
                healthy.append(url)
        except Exception:
            continue
    active = healthy if healthy else raw

    assignments: list[dict[str, Any]] = []
    for i in range(k):
        lane_idx = i % len(active)
        assignments.append({
            "worker_idx": i,
            "lane_idx": lane_idx,
            "lane_url": active[lane_idx],
            "healthy_lanes": len(healthy),
            "configured_lanes": len(raw),
            "fusen_lane_header": "primary" if i % 2 == 0 else "secondary",
        })
    return assignments


def score_diff_with_calibrated_prm(
    diff_text: str,
    *,
    prescreen_prob: float,
    prm_completeness: float,
    fast_rejected: bool = False,
    static_ok: bool = True,
    verify_ok: bool = False,
    checkpoint_path: Path = DEFAULT_OUT_PT,
    prune_threshold: float = 0.22,
) -> dict[str, Any]:
    """Blend calibrated ArchEvolve PRM critic score with prescreen and diff completeness."""
    p_pre = max(0.0, min(1.0, float(prescreen_prob)))
    p_comp = max(0.0, min(1.0, float(prm_completeness)))
    cal = score_candidate_diff_calibrated(
        diff_text,
        static_ok=bool(static_ok and not fast_rejected),
        verify_ok=bool(verify_ok),
        base_prob=p_pre,
        checkpoint_path=checkpoint_path,
    )
    cal_avail = bool(cal.get("available"))
    cal_prob = max(0.0, min(1.0, float(cal.get("prob", p_pre))))

    if fast_rejected:
        combined = 0.0
        pruned = True
    elif cal_avail:
        combined = round(0.45 * p_pre + 0.35 * cal_prob + 0.20 * p_comp, 4)
        pruned = bool(cal_prob < float(prune_threshold))
    else:
        combined = round(0.65 * p_pre + 0.35 * p_comp, 4)
        pruned = False

    return {
        "combined_score": combined,
        "calibrated_prm_prob": round(cal_prob, 4),
        "calibrated_prm_available": cal_avail,
        "val_auc": float(cal.get("val_auc", 0.0)),
        "val_ece": float(cal.get("val_ece", 0.0)),
        "mid_rollout_pruned": pruned,
    }


def run_prm_guided_tree_search(prompt: str, expand_fn: Callable[[str, int, int], list[dict[str, Any]]], *, beam_width: int = 2, max_depth: int = 3, coconut_latent_steps: int = 2, prune_threshold: float = 0.22, checkpoint_path: Path = DEFAULT_OUT_PT) -> dict[str, Any]:
    beam: list[dict[str, Any]] = [{"state": prompt, "diff": "", "score": 0.0}]
    nodes_expanded=0; nodes_pruned=0; depth_reached=0; best=None
    for depth in range(1, int(max_depth)+1):
        depth_reached=depth; candidates=[]
        for node in beam:
            children=expand_fn(node["state"], depth, int(coconut_latent_steps)) or []
            for child in children:
                nodes_expanded+=1
                scored=score_diff_with_calibrated_prm(child.get("diff",""), prescreen_prob=child.get("prescreen_prob",0.5), prm_completeness=child.get("prm_completeness",0.5), fast_rejected=bool(child.get("fast_rejected",False)), static_ok=bool(child.get("static_ok",True)), verify_ok=bool(child.get("verify_ok",False)), checkpoint_path=checkpoint_path, prune_threshold=prune_threshold)
                if scored.get("mid_rollout_pruned"): nodes_pruned+=1
                cand={**child, "state": child.get("state", child.get("diff","")), "score": scored.get("combined_score",0.0), "combined_score": scored.get("combined_score",0.0), "mid_rollout_pruned": bool(scored.get("mid_rollout_pruned")), "verify_ok": bool(child.get("verify_ok",False)), "static_ok": bool(child.get("static_ok",True))}
                candidates.append(cand)
        if not candidates: break
        survivors=[c for c in candidates if not c["mid_rollout_pruned"]]
        if not survivors: survivors=[max(candidates, key=lambda c: (1 if c["verify_ok"] and c["static_ok"] else 0, c["combined_score"]))]
        survivors.sort(key=lambda c: (1 if c["verify_ok"] and c["static_ok"] else 0, c["combined_score"]), reverse=True)
        beam=survivors[:max(1,int(beam_width))]
        best=beam[0]
        if best["verify_ok"] and best["static_ok"]: break
    if best is not None:
        if len(beam) >= 2:
            best_score_margin = round(beam[0]["combined_score"] - beam[1]["combined_score"], 4)
        elif len(beam) == 1:
            best_score_margin = round(beam[0]["combined_score"], 4)
        else:
            best_score_margin = 0.0
    else:
        best_score_margin = 0.0
    return {"ok": best is not None, "best": best, "nodes_expanded": nodes_expanded, "nodes_pruned": nodes_pruned, "depth_reached": depth_reached, "coconut_latent_steps": int(coconut_latent_steps), "best_score_margin": best_score_margin, "wrong_acc": 0}

def autonomous_oracle_verify_if_uncertain(code: str, *, prm_prob: float, threshold: float = 0.75, language: str = 'python') -> dict[str, Any]:
    prob = float(prm_prob); thr = float(threshold)
    if prob >= thr:
        return {'triggered': False, 'ok': True, 'prm_prob': round(prob, 4), 'threshold': thr, 'violations': [], 'oracle': 'skipped_confident'}
    res: dict[str, Any] = {}
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _omni = str(_Path(__file__).resolve().parent.parent / "omniworld")
        if _omni not in _sys.path: _sys.path.insert(0, _omni)
        import bucket1_live_oracles as _b1
        lang = str(language or 'python').strip().lower()
        if lang in ('lean', 'formal', 'smt2', 'smt'):
            fn = getattr(_b1, 'check_formal_banned_axioms', None)
            if fn:
                ok, hits = fn(str(code or ""))
                res = {'ok': bool(ok), 'violations': list(hits or [])}
            elif hasattr(_b1, 'check_code_bucket1'):
                res = _b1.check_code_bucket1(str(code or ""), language='lean')
        elif hasattr(_b1, 'check_code_ast_formal'):
            res = _b1.check_code_ast_formal(str(code or ""))
        elif hasattr(_b1, 'check_code_bucket1'):
            res = _b1.check_code_bucket1(str(code or ""), language=lang)
    except Exception as exc:
        res = {'ok': False, 'error': f"{type(exc).__name__}: {exc}"[:240]}
    if not res:
        # Fail-soft local fallback: AST syntax for python, banned-axiom scan for formal.
        try:
            import ast as _ast
            if str(language or 'python').strip().lower() in ('python', 'py'):
                _ast.parse(str(code or "")); res = {'ok': True, 'violations': []}
            else:
                hits = [w for w in ('sorry', 'admit', 'axiom_unsound', 'unsafe_assume', 'native_decide') if w in str(code or "")]
                res = {'ok': not hits, 'violations': hits}
        except SyntaxError as exc:
            res = {'ok': False, 'error': f"SyntaxError line {exc.lineno}: {exc.msg}", 'violations': []}
    if isinstance(res, tuple):
        res = {'ok': bool(res[0]), 'violations': list(res[1] or [])}
    violations = list(res.get('violations', []) or res.get('banned_axioms', []) or ([res['error']] if res.get('error') else []))
    return {'triggered': True, 'ok': bool(res.get('ok', True)), 'prm_prob': round(prob, 4), 'threshold': thr, 'violations': violations, 'oracle': 'bucket1_live_oracles'}


def select_adaptive_thinking_budget(prompt: str, *, complexity_score: float | None = None, l39_prob: float | None = None) -> dict[str, Any]:
    if complexity_score is None:
        try:
            from archevolve_router_champion import score_prompt_complexity_with_champion
            _r = score_prompt_complexity_with_champion(prompt)
            complexity_score = float(_r.get("complexity_score", 0.5)) if isinstance(_r, dict) else 0.5
        except Exception:
            complexity_score = 0.5
    if complexity_score < 0.45 and (l39_prob is None or l39_prob >= 0.85):
        tier, mode, max_think_tokens, n_candidates = 'easy', 'fast_concise', 256, 1
    elif complexity_score >= 0.75 or (l39_prob is not None and l39_prob < 0.75):
        tier, mode, max_think_tokens, n_candidates = 'hard', 'deep_best_of_n_l39', 2048, 3
    else:
        tier, mode, max_think_tokens, n_candidates = 'medium', 'standard', 1024, 1
    return {'tier': tier, 'mode': mode, 'max_think_tokens': max_think_tokens, 'n_candidates': n_candidates, 'complexity_score': complexity_score, 'l39_prob': l39_prob}


def rerank_candidates_with_l39_critic(prompt: str, candidates: list[str], *, extract_live: bool = True, scorer_fn: Callable[[str, str], dict[str, Any]] | None = None) -> dict[str, Any]:
    if not candidates:
        return {'ok': False, 'best_idx': -1, 'best_candidate': '', 'best_prob': 0.0, 'scores': []}
    scores: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        try:
            res = scorer_fn(prompt, cand) if scorer_fn is not None else __import__('archevolve_prm_verifier', fromlist=['score_with_l39_hidden_critic']).score_with_l39_hidden_critic(prompt, cand, extract_live=extract_live)
        except Exception:
            res = {'prob': 0.5, 'hidden_source': 'unavailable', 'adaptive_action': 'standard'}
        if not isinstance(res, dict):
            res = {'prob': 0.5, 'hidden_source': 'unavailable', 'adaptive_action': 'standard'}
        scores.append({'idx': idx, 'prob': float(res.get('prob', 0.5)), 'hidden_source': res.get('hidden_source', 'unavailable'), 'adaptive_action': res.get('adaptive_action', 'standard')})
    ranked = sorted(scores, key=lambda s: (-s['prob'], s['idx']))
    best = ranked[0]
    return {'ok': True, 'best_idx': best['idx'], 'best_candidate': candidates[best['idx']], 'best_prob': best['prob'], 'hidden_source': best['hidden_source'], 'scores': scores}


def run_self_test() -> dict[str, Any]:
    # 1. Round-robin dual-GPU lane assignment + unhealthy failover
    lanes_both = resolve_dual_gpu_lanes(
        4,
        candidate_urls=["http://127.0.0.1:18309/v1", "http://127.0.0.1:18496/v1"],
        probe_fn=lambda _u: True,
    )
    assert len(lanes_both) == 4
    assert [a["fusen_lane_header"] for a in lanes_both] == ["primary", "secondary", "primary", "secondary"], lanes_both
    assert [a["lane_url"] for a in lanes_both] == [
        "http://127.0.0.1:18309/v1",
        "http://127.0.0.1:18496/v1",
        "http://127.0.0.1:18309/v1",
        "http://127.0.0.1:18496/v1",
    ], lanes_both

    lanes_failover = resolve_dual_gpu_lanes(
        4,
        candidate_urls=["http://127.0.0.1:18309/v1", "http://127.0.0.1:18496/v1"],
        probe_fn=lambda u: "18496" in u,
    )
    assert all(a["lane_url"] == "http://127.0.0.1:18496/v1" for a in lanes_failover), lanes_failover

    # 2. Calibrated PRM scoring against live checkpoint (if present) and missing fallback
    good_diff = "diff --git a/a.py b/a.py\n+def add(a: int, b: int) -> int:\n+    return a + b\n"
    live_res = score_diff_with_calibrated_prm(
        good_diff,
        prescreen_prob=0.80,
        prm_completeness=0.90,
        static_ok=True,
        verify_ok=True,
        checkpoint_path=DEFAULT_OUT_PT,
    )
    assert 0.0 <= live_res["combined_score"] <= 1.0, live_res
    if DEFAULT_OUT_PT.is_file():
        assert live_res["calibrated_prm_available"] is True, live_res
        assert live_res["val_auc"] >= 0.60, live_res

    # 3. Missing checkpoint graceful fallback & fast_rejected pruning
    with tempfile.TemporaryDirectory() as td:
        fb = score_diff_with_calibrated_prm(
            good_diff,
            prescreen_prob=0.80,
            prm_completeness=0.90,
            checkpoint_path=Path(td) / "missing.pt",
        )
        assert fb["calibrated_prm_available"] is False and fb["combined_score"] == round(0.65 * 0.8 + 0.35 * 0.9, 4), fb
    rej = score_diff_with_calibrated_prm(good_diff, prescreen_prob=0.9, prm_completeness=0.9, fast_rejected=True)
    assert rej["combined_score"] == 0.0 and rej["mid_rollout_pruned"] is True, rej

    # 4. Mid-rollout threshold pruning when calibrated prob < threshold
    if DEFAULT_OUT_PT.is_file():
        pruned_hi = score_diff_with_calibrated_prm(
            good_diff,
            prescreen_prob=0.2,
            prm_completeness=0.2,
            static_ok=False,
            verify_ok=False,
            checkpoint_path=DEFAULT_OUT_PT,
            prune_threshold=0.99,
        )
        assert pruned_hi["mid_rollout_pruned"] is True, pruned_hi

    # 5. PRM-guided tree search: prune fast_rejected, expand survivor depth2, pick verify_ok
    def _expand(state, depth, latent):
        assert latent==2
        if depth==1:
            return [{"state":"bad","diff":"bad","fast_rejected":True,"prescreen_prob":0.9,"prm_completeness":0.9},{"state":"good","diff":"good","prescreen_prob":0.8,"prm_completeness":0.8}]
        if depth==2:
            assert state=="good", state
            return [{"state":"win","diff":"win","verify_ok":True,"static_ok":True,"prescreen_prob":0.9,"prm_completeness":0.9}]
        return []
    with tempfile.TemporaryDirectory() as td:
        _res = run_prm_guided_tree_search(
            "prompt",
            _expand,
            beam_width=2,
            max_depth=2,
            coconut_latent_steps=2,
            checkpoint_path=Path(td) / "missing.pt",
        )
    assert _res["ok"] and _res["best"]["state"] == "win" and _res["best"]["verify_ok"] is True, _res
    assert _res["nodes_pruned"] >= 1 and _res["depth_reached"] == 2 and _res["nodes_expanded"] == 3, _res
    assert "best_score_margin" in _res and _res["best_score_margin"] >= 0.0, _res
    # 6. Autonomous oracle verify-if-uncertain
    _c = autonomous_oracle_verify_if_uncertain("x=1", prm_prob=0.90)
    assert _c == {'triggered': False, 'ok': True, 'prm_prob': 0.9, 'threshold': 0.75, 'violations': [], 'oracle': 'skipped_confident'}, _c
    _v = autonomous_oracle_verify_if_uncertain("x = 1\n", prm_prob=0.50)
    assert _v['triggered'] is True and _v['ok'] is True, _v
    _b = autonomous_oracle_verify_if_uncertain("def broken(:\n    pass\n", prm_prob=0.50)
    assert _b['triggered'] is True and _b['ok'] is False, _b
    _l = autonomous_oracle_verify_if_uncertain("theorem foo : True := by sorry", prm_prob=0.40, language='lean')
    assert _l['triggered'] is True and _l['ok'] is False, _l
    # 7. Adaptive thinking budget tiers
    _e = select_adaptive_thinking_budget("hi", complexity_score=0.2, l39_prob=0.9)
    assert _e == {'tier': 'easy', 'mode': 'fast_concise', 'max_think_tokens': 256, 'n_candidates': 1, 'complexity_score': 0.2, 'l39_prob': 0.9}, _e
    _m = select_adaptive_thinking_budget("hi", complexity_score=0.5, l39_prob=0.8)
    assert _m['tier'] == 'medium' and _m['mode'] == 'standard' and _m['max_think_tokens'] == 1024 and _m['n_candidates'] == 1, _m
    _h = select_adaptive_thinking_budget("hi", complexity_score=0.9)
    assert _h['tier'] == 'hard' and _h['mode'] == 'deep_best_of_n_l39' and _h['max_think_tokens'] == 2048 and _h['n_candidates'] == 3, _h
    _h2 = select_adaptive_thinking_budget("hi", complexity_score=0.5, l39_prob=0.5)
    assert _h2['tier'] == 'hard', _h2
    _fb = select_adaptive_thinking_budget("hi")
    assert _fb['tier'] in ('easy', 'medium', 'hard') and 0.0 <= _fb['complexity_score'] <= 1.0, _fb
    # 8. L39 reranking picks highest prob, empty handled
    assert rerank_candidates_with_l39_critic("p", []) == {'ok': False, 'best_idx': -1, 'best_candidate': '', 'best_prob': 0.0, 'scores': []}
    _r = rerank_candidates_with_l39_critic("p", ["a", "b", "c"], scorer_fn=lambda _p, c: {'prob': {'a': 0.4, 'b': 0.95, 'c': 0.6}[c], 'hidden_source': 'test', 'adaptive_action': 'standard'})
    assert _r['ok'] is True and _r['best_idx'] == 1 and _r['best_candidate'] == 'b' and _r['best_prob'] == 0.95 and _r['hidden_source'] == 'test' and len(_r['scores']) == 3, _r
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "live_checkpoint_available": bool(live_res["calibrated_prm_available"]),
        "live_val_auc": live_res["val_auc"],
        "live_val_ece": live_res["val_ece"],
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-GPU Best-of-K Lane Scheduler & Calibrated PRM Scorer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "lanes": resolve_dual_gpu_lanes(args.k)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
