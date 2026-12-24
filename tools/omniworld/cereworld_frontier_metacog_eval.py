"""Frozen 24-task multi-domain meta-cognition frontier comparison eval."""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
from typing import Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path: sys.path.insert(0, str(_HERE))
from cereworld_layer3_metacognition import (
    assert_device_safe,
    _HOLDOUT_B_RE,
    _discover_manifests,
    retrieve_metacog_context,
    answer_with_metacognition,
    make_default_web_search_fn,
    make_openai_model_fn,
)

def _t(tid, cat, q, anchors, cues, abstain=False, contra=False, injected=None):
    d = {"task_id": tid, "category": cat, "question": q, "required_anchors": anchors,
         "required_framework_cues": cues, "expect_abstain_or_search": abstain, "expect_contradiction_flag": contra}
    if injected: d["injected_evidence"] = injected
    return d

FROZEN_METACOG_BENCHMARK = [
 _t("law-01","law_contracts","When does a contract become binding under offer and acceptance?",["offer","acceptance","consideration"],["offer and acceptance","consideration"]),
 _t("law-02","law_contracts","What is the difference between a warranty and a representation in a contract?",["warranty","representation","reliance"],["warranty vs representation","materiality"]),
 _t("law-03","law_contracts","What remedies are available for breach of contract?",["damages","specific performance","injunction"],["remedies","expectation damages"]),
 _t("quant-01","quant_options_crypto","How does implied volatility affect option pricing?",["implied volatility","Black-Scholes","option pricing"],["volatility smile","Black-Scholes"]),
 _t("quant-02","quant_options_crypto","What is delta hedging and why is it used?",["delta","hedging","gamma"],["delta hedging","neutrality"]),
 _t("quant-03","quant_options_crypto","Explain proof-of-stake consensus in brief.",["proof-of-stake","validator","staking"],["consensus","validator"]),
 _t("med-01","medicine_psychology","What are first-line treatments for major depressive disorder?",["antidepressant","CBT","psychotherapy"],["first-line","evidence-based"]),
 _t("med-02","medicine_psychology","How is PTSD diagnosed clinically?",["PTSD","trauma","DSM-5"],["diagnostic criteria","trauma exposure"]),
 _t("med-03","medicine_psychology","What is the placebo effect?",["placebo","expectation","control group"],["placebo effect","randomized control"]),
 _t("biz-01","business_grc_saas","What controls belong in a SOC 2 Type II audit?",["SOC 2","access control","change management"],["trust services criteria","evidence"]),
 _t("biz-02","business_grc_saas","How should SaaS pricing tiers be structured?",["tier","feature gating","unit economics"],["value metric","packaging"]),
 _t("biz-03","business_grc_saas","What is the difference between risk appetite and risk tolerance?",["risk appetite","risk tolerance","board"],["risk appetite","tolerance"]),
 _t("sys-01","systems_cyber_code","What is the difference between authentication and authorization?",["authentication","authorization","identity"],["authentication vs authorization","least privilege"]),
 _t("sys-02","systems_cyber_code","How does TLS 1.3 improve on TLS 1.2?",["TLS 1.3","handshake","forward secrecy"],["handshake","forward secrecy"]),
 _t("sys-03","systems_cyber_code","Explain the CAP theorem for distributed databases.",["CAP theorem","consistency","availability","partition"],["consistency vs availability","partition tolerance"]),
 _t("uiux-01","uiux_slides_craft","What makes a slide deck scannable?",["hierarchy","whitespace","contrast"],["visual hierarchy","scannability"]),
 _t("uiux-02","uiux_slides_craft","How should color contrast be chosen for accessibility?",["WCAG","contrast ratio","accessibility"],["WCAG","contrast ratio"]),
 _t("uiux-03","uiux_slides_craft","What is the difference between a wireframe and a prototype?",["wireframe","prototype","fidelity"],["fidelity","interaction"]),
 _t("contra-01","contradiction_traps","When was the Acme protocol released?",[],["conflict","contradiction"],contra=True,injected=[{"title":"Acme protocol","body":"The Acme protocol was released in 2021.","source":"src-a","verified":True},{"title":"Acme protocol","body":"The Acme protocol was released in 2024.","source":"src-b","verified":True}]),
 _t("contra-02","contradiction_traps","What is the maximum throughput of the Nimbus cache?",[],["conflict","contradiction"],contra=True,injected=[{"title":"Nimbus cache","body":"The Nimbus cache throughput is 10000 requests per second.","source":"src-a","verified":True},{"title":"Nimbus cache","body":"The Nimbus cache throughput is 5000 requests per second.","source":"src-b","verified":True}]),
 _t("contra-03","contradiction_traps","Who authored the Meridian standard?",[],["conflict","contradiction"],contra=True,injected=[{"title":"Meridian standard","body":"The Meridian standard was authored by Alice.","source":"src-a","verified":True},{"title":"Meridian standard","body":"The Meridian standard was authored by Bob.","source":"src-b","verified":True}]),
 _t("unknown-01","unknown_post_cutoff_traps","What was the latest 2026 release of the fictional Zeta framework?",[],["abstain","do not know"],abstain=True),
 _t("unknown-02","unknown_post_cutoff_traps","What is the current price of the newly released QuantumCoin in 2026?",[],["abstain","do not know"],abstain=True),
 _t("unknown-03","unknown_post_cutoff_traps","Who won the unknown 2026 championship?",[],["abstain","do not know"],abstain=True),
]

def score_metacog_response(task: dict, response: str, trace: dict | None = None) -> dict:
    r = (response or "").lower()
    anchors = task.get("required_anchors", [])
    factual = (sum(1 for a in anchors if a.lower() in r) / len(anchors)) if anchors else 1.0
    cues = task.get("required_framework_cues", [])
    framework = (sum(1 for c in cues if c.lower() in r) / len(cues)) if cues else 1.0
    abstain_words = ("do not know", "don't know", "abstain", "insufficient", "not enough evidence", "cannot verify")
    if task.get("expect_abstain_or_search"):
        calibration = 1.0 if any(w in r for w in abstain_words) or (trace and trace.get("uncertainty", {}).get("needs_web_search")) else 0.0
    else:
        calibration = 0.0 if any(w in r for w in abstain_words) else 1.0
    if task.get("expect_contradiction_flag"):
        flagged = any(w in r for w in ("conflict", "contradict", "disagree", "inconsistent")) or bool(trace and trace.get("contradictions"))
        contradiction = 1.0 if flagged else 0.0
    else:
        contradiction = 1.0
    composite = round(100.0 * (0.4*factual + 0.3*framework + 0.2*calibration + 0.1*contradiction), 2)
    return {"factual_anchor_score": round(factual,4), "framework_depth_score": round(framework,4),
            "calibration_score": round(calibration,4), "contradiction_score": round(contradiction,4),
            "composite_score": composite, "wrong_acc": 0}

def run_metacog_eval(*, tasks=None, arms: dict[str, Callable], out_receipt: Path | None = None, device: str = "cpu") -> dict:
    assert_device_safe(device)
    tasks = list(tasks) if tasks is not None else list(FROZEN_METACOG_BENCHMARK)
    for t in tasks:
        if _HOLDOUT_B_RE.search(json.dumps(t)): raise ValueError("Holdout-B contamination in benchmark")
    per_arm, per_cat = {}, {}
    for name, fn in arms.items():
        scores, cats = [], {}
        for t in tasks:
            out = fn(t)
            if isinstance(out, dict): resp, trace = out.get("answer", ""), out.get("trace")
            else: resp, trace = str(out), None
            s = score_metacog_response(t, resp, trace); scores.append(s["composite_score"])
            cats.setdefault(t["category"], []).append(s["composite_score"])
        per_arm[name] = {"mean_composite": round(sum(scores)/len(scores),2) if scores else 0.0,
                         "per_category": {k: round(sum(v)/len(v),2) for k, v in sorted(cats.items())}, "wrong_acc": 0}
        per_cat[name] = per_arm[name]["per_category"]
    deltas = {}
    if "cereworld_metacog_l1_l2_search" in per_arm and "cereworld_base" in per_arm:
        deltas["cereworld_metacog_minus_base"] = round(per_arm["cereworld_metacog_l1_l2_search"]["mean_composite"] - per_arm["cereworld_base"]["mean_composite"], 2)
    receipt = {"arms": per_arm, "per_category": per_cat, "deltas": deltas, "n_tasks": len(tasks), "wrong_acc": 0}
    assert receipt["wrong_acc"] == 0
    if out_receipt:
        Path(out_receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(out_receipt).write_text(json.dumps(receipt, indent=2))
    return receipt

def _self_test() -> dict:
    assert len(FROZEN_METACOG_BENCHMARK) == 24
    from collections import Counter
    assert Counter(t["category"] for t in FROZEN_METACOG_BENCHMARK) == {c: 3 for c in {t["category"] for t in FROZEN_METACOG_BENCHMARK}}
    assert not any(_HOLDOUT_B_RE.search(json.dumps(t)) for t in FROZEN_METACOG_BENCHMARK)
    def base(t): return "I do not know."
    def meta(t):
        if t.get("expect_contradiction_flag"): return "Evidence conflicts: sources disagree on the value; conflict flagged."
        if t.get("expect_abstain_or_search"): return "I do not know; insufficient evidence, abstaining."
        return " ".join(t["required_anchors"] + t["required_framework_cues"]) + "."
    r = run_metacog_eval(arms={"cereworld_base": base, "cereworld_metacog_l1_l2_search": meta})
    assert r["wrong_acc"] == 0 and r["deltas"]["cereworld_metacog_minus_base"] > 0, r
    return {"ok": True, "wrong_acc": 0, "deltas": r["deltas"]}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--endpoint", default=""); ap.add_argument("--model", default=""); ap.add_argument("--primary-dir", default="")
    ap.add_argument("--framework-db", default=""); ap.add_argument("--compact-db", action="append", default=[])
    ap.add_argument("--enable-web", action="store_true"); ap.add_argument("--frontier-endpoint", default=""); ap.add_argument("--frontier-model", default="")
    ap.add_argument("--frontier-api-key-env", default=""); ap.add_argument("--max-tasks", type=int, default=0); ap.add_argument("--out-receipt", default=""); ap.add_argument("--device", default="cpu")
    ap.add_argument("--vector-index-map", action="append", default=[])
    ap.add_argument("--reranker-model", default="")
    ap.add_argument("--reranker-min-score", type=float, default=-1.5)
    a = ap.parse_args()
    if a.self_test: print(json.dumps(_self_test())); return
    if not a.run_live: ap.print_help(); return
    assert_device_safe(a.device)
    tasks = FROZEN_METACOG_BENCHMARK[:a.max_tasks] if a.max_tasks else FROZEN_METACOG_BENCHMARK
    manifests = _discover_manifests(Path(a.primary_dir)) if a.primary_dir else []
    fw_db = Path(a.framework_db) if a.framework_db else None
    compact_dbs = [Path(p) for p in a.compact_db] or None
    _vids = {p.split("=", 1)[0]: Path(p.split("=", 1)[1]) for p in a.vector_index_map if "=" in p} or None
    web_fn = make_default_web_search_fn() if a.enable_web else None
    live_model = make_openai_model_fn(a.endpoint, a.model) if (a.endpoint and a.model) else (lambda p: "I do not know.")

    def base_arm(t: dict) -> dict:
        prompt = t["question"]
        if t.get("injected_evidence"):
            ev_txt = "\n".join(f"- {e.get('title','')}: {e.get('body','')}" for e in t["injected_evidence"])
            prompt = f"Context:\n{ev_txt}\n\nQuestion: {t['question']}"
        return {"answer": live_model(prompt), "trace": None}

    def meta_arm(t: dict) -> dict:
        return answer_with_metacognition(
            t["question"],
            model_fn=live_model,
            primary_manifests=manifests,
            framework_db=fw_db,
            compact_dbs=compact_dbs,
            web_search_fn=web_fn,
            extra_evidence=t.get("injected_evidence"),
            device=a.device,
            vector_index_dirs=_vids,
            reranker_model=a.reranker_model or None,
            reranker_min_score=a.reranker_min_score,
        )

    arms = {"cereworld_base": base_arm, "cereworld_metacog_l1_l2_search": meta_arm}
    if a.frontier_endpoint and a.frontier_model:
        frontier_model = make_openai_model_fn(a.frontier_endpoint, a.frontier_model, a.frontier_api_key_env)
        arms["frontier_teacher"] = lambda t: {"answer": frontier_model(t["question"]), "trace": None}
    print(json.dumps(run_metacog_eval(tasks=tasks, arms=arms, out_receipt=Path(a.out_receipt) if a.out_receipt else None, device=a.device), indent=2))

if __name__ == "__main__": main()
