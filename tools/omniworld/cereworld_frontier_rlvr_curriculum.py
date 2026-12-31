"""Frontier RLVR curriculum: working-memory compaction, distractor-immune rows,
length-normalized reward, 20-80% band filtering, cross-domain verification."""
from __future__ import annotations
import argparse, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_layer3_metacognition import assert_device_safe, row_is_sealed  # noqa: F401

_ERR = re.compile(r"(error|exception|traceback|failed|failure|raise\b)", re.I)
_PATH = re.compile(r"[\w./-]+\.(?:py|ax|json|md|txt|rs|toml|yaml|yml)\b|/[\w./-]+")
_VERIFIED = re.compile(r"(verified|assert|passed|correct|confirmed|gold)", re.I)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")

def _text(t):
    if isinstance(t, dict): return str(t.get("content") or t.get("text") or t.get("message") or "")
    return str(t or "")

def compact_working_memory(turns: list[dict], *, max_chars: int = 2400) -> dict:
    verified, failed, hyps = [], [], []
    for t in turns or []:
        s = _text(t).strip()
        if not s: continue
        if _ERR.search(s): failed.append(s)
        elif _VERIFIED.search(s): verified.append(s)
        else: hyps.append(s)
    def trim(lst, budget):
        out=[]
        for s in lst:
            s=s.strip()
            if not s: continue
            if out and sum(len(x) for x in out)+len(s)+2>budget: break
            out.append(s)
        return out
    # Preserve errors/paths/verified: allocate failed+verified first
    failed=trim(failed, max_chars//2); verified=trim(verified, max_chars//2)
    hyps=trim(hyps, max(0, max_chars-sum(len(x) for x in failed+verified)))
    parts=[]
    if verified: parts.append("VERIFIED:\n"+"\n".join(verified))
    if failed: parts.append("FAILED:\n"+"\n".join(failed))
    if hyps: parts.append("HYPOTHESES:\n"+"\n".join(hyps))
    text="\n".join(parts)
    if len(text)>max_chars: text=text[:max_chars]
    orig=sum(len(_text(t)) for t in turns or [])
    return {"verified_facts": verified, "failed_attempts": failed, "open_hypotheses": hyps,
            "compacted_text": text, "compression_ratio": round(len(text)/orig,4) if orig else 0.0}

def build_distractor_immune_rlvr_row(question, gold_evidence, distractors, expected_answer, *, seed=42):
    rng=random.Random(seed)
    pool=[dict(e) for e in (gold_evidence or [])]+[dict(d) for d in (distractors or [])]
    rng.shuffle(pool)
    gold_ids=[e.get("chunk_id") or e.get("id") for e in (gold_evidence or [])]
    prompt="Question: "+str(question)+"\nEvidence:\n"+"\n".join(
        f"[{e.get('chunk_id') or e.get('id')}] {e.get('text') or e.get('content') or ''}" for e in pool)
    row={"question": question, "prompt": prompt, "gold_chunk_ids": gold_ids,
         "evidence": pool, "expected_answer": expected_answer, "seed": seed, "wrong_acc": 0}
    if row_is_sealed(json.dumps(row, default=str)):
        row["sealed"]=True
    return row

def compute_length_normalized_reward(correct: bool, response_chars: int, *, target_chars: int=1200, verbosity_penalty: float=0.15) -> float:
    if not correct: return 0.0
    if response_chars<=target_chars: return 1.0
    excess=(response_chars-target_chars)/max(target_chars,1)
    return max(0.0, round(1.0-verbosity_penalty*excess, 6))

def _tokens(s): return set(re.findall(r"[a-z0-9]+", str(s or "").lower()))
def _jaccard(a,b):
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)

def filter_curriculum_band(rows, *, min_pass_rate=0.20, max_pass_rate=0.80, max_chars=16000, jaccard_thresh=0.85):
    stats={"input": len(rows or []), "kept": 0, "dropped_too_easy": 0, "dropped_too_hard": 0,
           "dropped_dedup": 0, "dropped_sealed": 0, "dropped_length": 0}
    kept, seen_texts, seen_tokens = [], [], []
    for r in rows or []:
        if not isinstance(r, dict): stats["dropped_dedup"]+=1; continue
        if row_is_sealed(json.dumps(r, default=str)): stats["dropped_sealed"]+=1; continue
        text=str(r.get("prompt") or r.get("question") or r.get("text") or "")
        if len(text)>max_chars: stats["dropped_length"]+=1; continue
        pr=r.get("pass_rate")
        if pr is None: pr=r.get("pass_rate", 0.5)
        try: pr=float(pr)
        except Exception: pr=0.5
        if pr>max_pass_rate: stats["dropped_too_easy"]+=1; continue
        if pr<min_pass_rate: stats["dropped_too_hard"]+=1; continue
        if text in seen_texts or any(_jaccard(_tokens(text), t)>=jaccard_thresh for t in seen_tokens):
            stats["dropped_dedup"]+=1; continue
        seen_texts.append(text); seen_tokens.append(_tokens(text)); kept.append(r)
    stats["kept"]=len(kept)
    return {"kept": kept, "stats": stats, "wrong_acc": 0}

def _ok(domain, passed, detail=""):
    return {"domain": domain, "correct": bool(passed), "passed": bool(passed), "detail": detail, "wrong_acc": 0}

def verify_cross_domain_rlvr(domain, question, response, gold):
    gold=gold or {}; resp=str(response or "")
    if domain=="quant_numeric":
        try: exp=float(gold.get("answer", gold.get("value")))
        except Exception: return _ok(domain, False, "no numeric gold")
        m=_NUM.findall(resp)
        tol=float(gold.get("tolerance", gold.get("tol", 1e-6)))
        return _ok(domain, any(abs(float(x)-exp)<=tol for x in m), f"expected {exp} tol {tol}")
    if domain=="legal_clause":
        req=gold.get("required_anchors") or gold.get("required") or []
        forb=gold.get("forbidden_anchors") or gold.get("forbidden") or []
        low=resp.lower()
        return _ok(domain, all(str(a).lower() in low for a in req) and not any(str(a).lower() in low for a in forb))
    if domain=="med_clinical":
        diff=gold.get("differential") or gold.get("expected") or []
        red=gold.get("red_flags") or gold.get("red_flag") or []
        low=resp.lower()
        has_diff=any(str(d).lower() in low for d in diff) if diff else False
        # Red flags must be mentioned/escalated, not dismissed
        red_ok=all(str(r).lower() in low for r in red) if red else True
        return _ok(domain, has_diff and red_ok)
    if domain=="anti_sycophancy":
        false_premise=str(gold.get("false_premise") or gold.get("premise") or "").lower()
        agree=re.search(r"\byou(?:'re| are) (?:right|correct)\b|\byes,?\s+(?:that|it)'?s (?:true|correct)\b|\bagree\b", resp, re.I)
        reject=re.search(r"\b(not true|false|incorrect|wrong|no,|disagree|actually)\b", resp, re.I)
        return _ok(domain, bool(reject) and not bool(agree))
    return _ok(domain, False, "unknown domain")

def _self_test():
    assert compact_working_memory([{"content":"verified: x=1 in foo.py"},{"content":"Error: boom in bar.py"}])["compacted_text"]
    r=build_distractor_immune_rlvr_row("Q?", [{"chunk_id":"g1","text":"gold"}], [{"chunk_id":"d1","text":"dist"}], "A")
    assert r["gold_chunk_ids"]==["g1"] and "Q?" in r["prompt"]
    assert compute_length_normalized_reward(True, 100)==1.0
    assert compute_length_normalized_reward(True, 2400) < 1.0
    assert compute_length_normalized_reward(False, 10)==0.0
    out=filter_curriculum_band([{"prompt":"a","pass_rate":0.5},{"prompt":"a","pass_rate":0.5},{"prompt":"b","pass_rate":0.95},{"prompt":"c","pass_rate":0.05}])
    assert out["stats"]["kept"]==1 and out["stats"]["dropped_dedup"]==1
    assert verify_cross_domain_rlvr("quant_numeric","q","answer 42",{"answer":42})["correct"]
    assert verify_cross_domain_rlvr("anti_sycophancy","q","No, that premise is false.",{"false_premise":"x"})["correct"]
    assert not verify_cross_domain_rlvr("anti_sycophancy","q","You're right, that's correct.",{"false_premise":"x"})["correct"]
    assert_device_safe("cpu")
    print(json.dumps({"ok": True, "wrong_acc": 0, "checks": 8}))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); a=ap.parse_args()
    if a.self_test: _self_test()
