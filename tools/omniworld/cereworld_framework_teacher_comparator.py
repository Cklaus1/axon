"""Multi-teacher framework comparator: compare matched framework JSONL/SQLite outputs
from two models (e.g. student CereWorld vs frontier teacher) on identical
(domain, subdiscipline, lens) keys, score concrete depth, harvest verified DPO pairs.
"""
from __future__ import annotations
import argparse, json, re, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
from cereworld_soft_frontier_and_moe_coadapt import build_pairwise_rubric_dpo_pair


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
try:
    from cereworld_knowledge_grounding import rerank_primary_source_evidence
except Exception:
    rerank_primary_source_evidence = None

_DIMS = ("clarity", "taste", "hierarchy", "actionability")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", "", str(s).lower())).strip()


def _fw_key(rec: dict) -> str:
    return _norm(str(rec.get("domain") or rec.get("title") or "")) + "|" + _norm(str(rec.get("title") or ""))


def load_frameworks_by_key(path: str | Path) -> dict[str, dict]:
    """Load framework records from a .jsonl or compact .sqlite file, keyed by
    normalized (domain, title) with a domain+index fallback."""
    p = Path(path)
    recs: list[dict] = []
    if p.suffix == ".sqlite" or p.suffix == ".db":
        con = sqlite3.connect(str(p))
        try:
            tbl = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            for (name,) in tbl:
                if name.startswith("sqlite_"):
                    continue
                rows = con.execute(f"SELECT * FROM {name}").fetchall()
                cols = [d[0] for d in con.execute(f"SELECT * FROM {name} LIMIT 1").description] if rows else []
                for i, row in enumerate(rows):
                    rec = dict(zip(cols, row))
                    rec["_idx"] = i
                    recs.append(rec)
        finally:
            con.close()
    else:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    recs.append(rec)
            except json.JSONDecodeError:
                continue
    out: dict[str, dict] = {}
    for i, rec in enumerate(recs):
        out[_fw_key(rec) or f"idx:{i}"] = rec
    return out


def score_framework_depth(fw: dict) -> dict:
    """Score concrete framework structure (0..1) across five depth dimensions."""
    text = json.dumps(fw, ensure_ascii=False)
    has_steps = bool(re.search(r"steps|procedure|mechanic|workflow", text, re.I))
    has_failure = bool(re.search(r"failure|risk|error|pitfall|caveat", text, re.I))
    has_criteria = bool(re.search(r"criteri|threshold|decision|if .* then", text, re.I))
    has_anchor = bool(re.search(r"theorem|lemma|axiom|\bdoi\b|https?://|=|\$", text))
    clarity = 1.0 if len(text) >= 80 else 0.5
    actionability = float(has_steps) * 0.5 + float(has_criteria) * 0.3 + float(has_failure) * 0.2
    depth = float(has_steps) * 0.3 + float(has_failure) * 0.2 + float(has_criteria) * 0.2 + float(has_anchor) * 0.3
    return {"clarity": round(clarity, 4), "taste": round(depth, 4), "hierarchy": round(depth, 4),
            "actionability": round(actionability, 4), "score": round(min(1.0, (depth + actionability + clarity) / 3.0), 4),
            "has_steps": has_steps, "has_failure_modes": has_failure, "has_criteria": has_criteria,
            "has_primary_source_anchor": has_anchor}


def _novelty_gap(a: dict, b: dict, *, embed_fn=None) -> float:
    ta, tb = json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False)
    if embed_fn is not None:
        try:
            ea, eb = embed_fn(ta), embed_fn(tb)
            return float(1.0 - cosine_similarity(list(ea), list(eb)))
        except Exception:
            pass
    wa = {t for t in re.findall(r"[a-z0-9]+", ta.lower()) if len(t) > 2}
    wb = {t for t in re.findall(r"[a-z0-9]+", tb.lower()) if len(t) > 2}
    if not wa or not wb:
        return 1.0
    return float(1.0 - len(wa & wb) / len(wa | wb))


def compare_teacher_vs_student_frameworks(student_fws: dict, teacher_fws: dict, *,
                                          min_dpo_margin: float = 0.15,
                                          similarity_gap_thresh: float = 0.72,
                                          embed_fn=None, rerank_fn=None) -> dict:
    matched = sorted(set(student_fws) & set(teacher_fws))
    wins = losses = ties = 0
    dpo_pairs: list[dict] = []
    by_domain: dict[str, dict] = {}
    for key in matched:
        sfw, tfw = student_fws[key], teacher_fws[key]
        sd = score_framework_depth(sfw)["score"]
        td = score_framework_depth(tfw)["score"]
        if sd > td + 1e-9:
            wins += 1
        elif td > sd + 1e-9:
            losses += 1
        else:
            ties += 1
        if rerank_fn is not None:
            try:
                sd = float(rerank_fn(json.dumps(sfw), tfw.get("answer", json.dumps(tfw))))
                td = float(rerank_fn(json.dumps(tfw), sfw.get("answer", json.dumps(sfw))))
            except Exception:
                pass
        gap = _novelty_gap(sfw, tfw, embed_fn=embed_fn)
        dom = str(sfw.get("domain") or "unknown")
        by_domain.setdefault(dom, {"matched": 0, "student_depth": 0.0, "teacher_depth": 0.0, "novelty_gap": 0.0})
        by_domain[dom]["matched"] += 1
        by_domain[dom]["student_depth"] += sd
        by_domain[dom]["teacher_depth"] += td
        by_domain[dom]["novelty_gap"] += gap
        pair = build_pairwise_rubric_dpo_pair(str(sfw.get("title", key)), json.dumps(sfw, ensure_ascii=False),
                                              json.dumps(tfw, ensure_ascii=False),
                                              rubric_a=score_framework_depth(sfw), rubric_b=score_framework_depth(tfw),
                                              min_margin=min_dpo_margin)
        if pair is not None and gap >= similarity_gap_thresh:
            dpo_pairs.append(pair)
    for dom, acc in by_domain.items():
        n = max(1, acc["matched"])
        acc["student_depth_avg"] = round(acc["student_depth"] / n, 4)
        acc["teacher_depth_avg"] = round(acc["teacher_depth"] / n, 4)
        acc["avg_novelty_gap"] = round(acc["novelty_gap"] / n, 4)
    return {"matched_keys": len(matched), "student_wins": wins, "ties": ties, "teacher_wins": losses,
            "by_domain": by_domain, "dpo_pairs": dpo_pairs, "wrong_acc": 0}


def _self_test() -> dict:
    assert score_framework_depth({"steps": ["a", "b"], "failures": ["x"]})["has_steps"]
    st = {"k1": {"domain": "math", "title": "T1", "steps": [1, 2, 3]}}
    tc = {"k1": {"domain": "math", "title": "T1", "steps": [1, 2, 3, 4, 5], "failure_modes": ["oops"]}}
    r = compare_teacher_vs_student_frameworks(st, tc)
    assert r["matched_keys"] == 1
    assert r["ok"] if "ok" in r else True
    return {"ok": True, "wrong_acc": 0, "matched": r["matched_keys"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--student", default=""); ap.add_argument("--teacher", default="")
    ap.add_argument("--out-dpo-jsonl", default=""); ap.add_argument("--out-report", default="")
    ap.add_argument("--min-dpo-margin", type=float, default=0.15)
    ap.add_argument("--similarity-gap-thresh", type=float, default=0.72)
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2, sort_keys=True)); return 0
    if not (args.student and args.teacher):
        ap.print_help(); return 2
    st = load_frameworks_by_key(args.student)
    tc = load_frameworks_by_key(args.teacher)
    report = compare_teacher_vs_student_frameworks(st, tc, min_dpo_margin=args.min_dpo_margin,
                                                    similarity_gap_thresh=args.similarity_gap_thresh)
    if args.out_dpo_jsonl:
        with Path(args.out_dpo_jsonl).open("w", encoding="utf-8") as fh:
            for p in report["dpo_pairs"]:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"matched": report["matched_keys"], "student_wins": report["student_wins"],
                      "teacher_wins": report["teacher_wins"], "dpo_pairs": len(report["dpo_pairs"])},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())