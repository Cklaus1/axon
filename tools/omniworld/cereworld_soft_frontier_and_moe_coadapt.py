"""Soft-frontier DPO pairs, visual critique loop, LoRA merge/soup, MoE co-adapt recipe."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_layer3_metacognition import assert_device_safe
try:
    import torch
except Exception: torch=None

_DIMS=("clarity","taste","hierarchy","actionability")
def _mean(r): return sum(float(r.get(k,0.0)) for k in _DIMS)/len(_DIMS) if r else 0.0

def build_pairwise_rubric_dpo_pair(prompt, resp_a, resp_b, *, rubric_a, rubric_b, min_margin=0.15):
    sa, sb=_mean(rubric_a), _mean(rubric_b)
    if abs(sa-sb) < min_margin: return None
    chosen, rejected, cs, rs = (resp_a, resp_b, sa, sb) if sa>sb else (resp_b, resp_a, sb, sa)
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected, "margin": round(abs(sa-sb),6),
            "chosen_score": cs, "rejected_score": rs,
            "rubric_delta": {k: round(float(rubric_a.get(k,0.0))-float(rubric_b.get(k,0.0)),6) for k in _DIMS},
            "wrong_acc": 0}

def run_visual_critique_loop(render_fn, critique_fn, revise_fn, initial_artifact, *, min_score=0.85, max_iters=3):
    art=initial_artifact; history=[]
    for i in range(1, max_iters+1):
        rendered=render_fn(art); c=critique_fn(rendered) or {}
        score=float(c.get("score",0.0)); issues=list(c.get("issues") or [])
        history.append({"iteration": i, "artifact": art, "rendered": rendered, "score": score, "issues": issues})
        if score>=min_score: return {"final_artifact": art, "final_score": score, "iterations": i, "passed": True, "history": history, "wrong_acc": 0}
        if i<max_iters: art=revise_fn(art, issues)
    return {"final_artifact": art, "final_score": history[-1]["score"] if history else 0.0,
            "iterations": len(history), "passed": False, "history": history, "wrong_acc": 0}

def _require_torch():
    if torch is None: raise RuntimeError("torch required for LoRA merge/soup")
    return torch

def merge_lora_delta(base_weight, lora_a, lora_b, *, alpha, rank):
    t=_require_torch()
    if rank<=0: raise ValueError("rank must be > 0")
    merged=base_weight + (alpha/rank)*(lora_b @ lora_a)
    if torch.isnan(merged).any() or torch.isinf(merged).any(): raise ValueError("merged weight contains NaN/Inf")
    return merged

def soup_lora_deltas(deltas, weights):
    t=_require_torch()
    if not deltas: raise ValueError("no deltas")
    if len(deltas)!=len(weights): raise ValueError("deltas/weights length mismatch")
    total=sum(float(w) for w in weights)
    if total<=0: raise ValueError("weights must sum > 0")
    out=None
    for d,w in zip(deltas, weights):
        term=(float(w)/total)*d
        out=term if out is None else out+term
    if torch.isnan(out).any() or torch.isinf(out).any(): raise ValueError("soup contains NaN/Inf")
    return out

def plan_lora_merge_moe_coadapt_recipe(base_dir, lora_dirs, *, out_dir, router_lr=5e-6, kl_beta=0.05, soup_weights=None, device="cpu"):
    assert_device_safe(device)
    if "baseline.json" in str(out_dir) or str(out_dir).startswith("/var/lib/axon-forge/telemetry") or "/var/lib/axon-forge/telemetry" in str(out_dir):
        raise ValueError(f"refusing protected out_dir: {out_dir}")
    if soup_weights is not None:
        if len(soup_weights)!=len(lora_dirs): raise ValueError("soup_weights length must match lora_dirs")
        if any(float(w)<0 for w in soup_weights) or abs(sum(float(w) for w in soup_weights)-1.0)>1e-6:
            raise ValueError("soup_weights must be non-negative and sum to 1.0")
    return {"base_dir": base_dir, "lora_dirs": list(lora_dirs), "out_dir": out_dir, "device": device,
            "router_lr": router_lr, "kl_anchor_beta": kl_beta, "kl_beta": kl_beta,
            "soup_weights": list(soup_weights) if soup_weights is not None else None,
            "router_unfrozen": True, "wrong_acc": 0}

def _self_test():
    p=build_pairwise_rubric_dpo_pair("q","a","b",rubric_a={k:1.0 for k in _DIMS},rubric_b={k:0.0 for k in _DIMS})
    assert p and p["chosen"]=="a" and p["margin"]==1.0
    assert build_pairwise_rubric_dpo_pair("q","a","b",rubric_a={k:0.5 for k in _DIMS},rubric_b={k:0.5 for k in _DIMS}) is None
    state={"n":0}
    def crit(r): state["n"]+=1; return {"score": 0.9 if state["n"]>=2 else 0.5, "issues": ["x"]}
    out=run_visual_critique_loop(lambda a:a, crit, lambda a,iss: a+"-v2", "v1")
    assert out["passed"] and out["iterations"]==2
    if torch is not None:
        W=torch.zeros(2,2); A=torch.eye(2); B=torch.eye(2)
        assert torch.allclose(merge_lora_delta(W,A,B,alpha=2,rank=2), torch.eye(2))
        assert torch.allclose(soup_lora_deltas([torch.eye(2), torch.zeros(2,2)],[0.5,0.5]), 0.5*torch.eye(2))
    r=plan_lora_merge_moe_coadapt_recipe("base",["l1"],out_dir="out",soup_weights=[1.0])
    assert r["router_unfrozen"] and r["kl_anchor_beta"]==0.05
    print(json.dumps({"ok": True, "wrong_acc": 0, "checks": 6}))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); a=ap.parse_args()
    if a.self_test: _self_test()
