#!/usr/bin/env python3
"""True On-Policy Hard-Negative Distillation Harvester across Lane-2 verified frontier teacher rows (CPU-only)."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_WORD_RE = re.compile(r"[a-z0-9_]+")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
_TACTICS = ("simp", "ring", "linarith", "omega", "norm_num", "exact", "apply", "rw", "intro", "cases", "induction", "decide", "aesop", "nlinarith")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _token_f1(pred: str, ref: str) -> float:
    pt = _WORD_RE.findall((pred or "").lower())
    rt = _WORD_RE.findall((ref or "").lower())
    if not pt or not rt:
        return 0.0
    ps, rs = set(pt), set(rt)
    inter = len(ps & rs)
    if inter == 0:
        return 0.0
    prec = inter / len(ps)
    rec = inter / len(rs)
    return (2.0 * prec * rec) / (prec + rec)


def _extract_last_answer_token(text: str) -> str:
    s = (text or "").strip()
    m_box = re.findall(r"\\boxed\{([^}]+)\}", s)
    if m_box:
        return m_box[-1].strip().lower()
    nums = _NUM_RE.findall(s)
    if nums:
        return nums[-1]
    toks = _WORD_RE.findall(s.lower())
    return toks[-1] if toks else ""


def _extract_tactics(text: str) -> set[str]:
    low = (text or "").lower()
    return {t for t in _TACTICS if re.search(rf"\b{t}\b", low)}


def score_student_vs_teacher(student_text: str, teacher_text: str, domain: str) -> dict[str, Any]:
    s = (student_text or "").strip()
    t = (teacher_text or "").strip()
    if not s or not t:
        return {"passed": False, "score": 0.0, "reason": "empty_response"}
    f1 = _token_f1(s, t)
    d = (domain or "").strip().lower()
    if d == "lean4_z3":
        st = _extract_tactics(s)
        tt = _extract_tactics(t)
        tactic_hit = bool(st & tt) if tt else (f1 >= 0.45)
        passed = tactic_hit and f1 >= 0.30
        return {"passed": passed, "score": round(f1, 4), "reason": "tactic_match" if passed else "tactic_or_proof_mismatch"}
    if d == "step_prm_math":
        sa = _extract_last_answer_token(s)
        ta = _extract_last_answer_token(t)
        exact = bool(sa and ta and sa == ta)
        passed = exact or f1 >= 0.55
        return {"passed": passed, "score": round(1.0 if exact else f1, 4), "reason": "answer_match" if passed else "answer_mismatch"}
    len_ratio = len(s) / max(1, len(t))
    len_ok = 0.25 <= len_ratio <= 4.0
    passed = len_ok and f1 >= 0.45
    return {"passed": passed, "score": round(f1, 4), "reason": "f1_pass" if passed else "f1_or_length_mismatch"}


def build_onpolicy_dpo_pair(
    prompt: str,
    teacher_chosen: str,
    student_rejected: str,
    domain: str,
    organ: str,
    idx: int,
) -> dict[str, Any] | None:
    p = (prompt or "").strip()
    c = (teacher_chosen or "").strip()
    r = (student_rejected or "").strip()
    if not p or not c or not r or c == r:
        return None
    return {
        "prompt": p,
        "chosen": c,
        "rejected": r,
        "domain": domain,
        "category": domain,
        "organ": organ,
        "on_policy": True,
        "split": "val" if idx % 8 == 0 else "train",
    }


def _http_chat_caller(endpoint: str, model: str, max_tokens: int, timeout_s: float) -> Callable[[str], str]:
    def _call(prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        return (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return _call


def _round_robin_sample(rows: list[dict[str, Any]], max_probes: int) -> list[dict[str, Any]]:
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        dom = str(row.get("domain") or row.get("category") or "unknown")
        by_dom[dom].append(row)
    selected: list[dict[str, Any]] = []
    domains = sorted(by_dom.keys())
    idx = 0
    while len(selected) < max_probes and domains:
        progressed = False
        for d in domains:
            if idx < len(by_dom[d]) and len(selected) < max_probes:
                selected.append(by_dom[d][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def harvest_onpolicy_hard_negatives(
    in_jsonl: Path,
    out_jsonl: Path,
    *,
    endpoint: str = "http://127.0.0.1:18309/v1/chat/completions",
    model: str = "Qwen4-35B-A3B",
    max_probes: int = 80,
    max_tokens: int = 160,
    timeout_s: float = 20.0,
    caller: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    if not in_jsonl.is_file():
        return {"schema": "axon.forge.lane2_onpolicy_hard_neg/1", "ok": False, "wrong_acc": 1, "reason": "input_missing"}
    raw_rows = [json.loads(line) for line in in_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    probes = _round_robin_sample(raw_rows, max_probes)
    fn = caller if caller is not None else _http_chat_caller(endpoint, model, max_tokens, timeout_s)

    harvested: list[dict[str, Any]] = []
    dom_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"probed": 0, "passed": 0, "failed": 0, "errors": 0})
    for row in probes:
        dom = str(row.get("domain") or row.get("category") or "unknown")
        organ = str(row.get("organ") or "unknown")
        prompt = str(row.get("prompt") or "")
        teacher = str(row.get("chosen") or "")
        dom_stats[dom]["probed"] += 1
        try:
            student = fn(prompt)
        except Exception:
            dom_stats[dom]["errors"] += 1
            continue
        verdict = score_student_vs_teacher(student, teacher, dom)
        if verdict["passed"]:
            dom_stats[dom]["passed"] += 1
        else:
            dom_stats[dom]["failed"] += 1
            pair = build_onpolicy_dpo_pair(prompt, teacher, student, dom, organ, len(harvested))
            if pair is not None:
                harvested.append(pair)

    lines = "".join(json.dumps(r, sort_keys=True) + "\n" for r in harvested)
    _atomic_write_text(out_jsonl, lines)

    pass_rates = {
        d: round(st["passed"] / max(1, st["probed"] - st["errors"]), 4)
        for d, st in sorted(dom_stats.items())
    }
    return {
        "schema": "axon.forge.lane2_onpolicy_hard_neg/1",
        "ok": True,
        "wrong_acc": 0,
        "model": model,
        "endpoint": endpoint if caller is None else "mock_caller",
        "probed": len(probes),
        "hard_negatives_harvested": len(harvested),
        "student_pass_rate_by_domain": pass_rates,
        "domain_stats": {d: dict(st) for d, st in sorted(dom_stats.items())},
        "out_jsonl": str(out_jsonl),
    }


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        in_path = root / "in.jsonl"
        out_path = root / "out.jsonl"
        rows = [
            {"prompt": "p0 lean", "chosen": "by simp; linarith", "domain": "lean4_z3", "organ": "goedel"},
            {"prompt": "p1 lean", "chosen": "by ring", "domain": "lean4_z3", "organ": "goedel"},
            {"prompt": "p2 math", "chosen": "Step 1... \\boxed{42}", "domain": "step_prm_math", "organ": "prm7b"},
            {"prompt": "p3 math", "chosen": "Step 1... \\boxed{99}", "domain": "step_prm_math", "organ": "prm7b"},
            {"prompt": "p4 decomp", "chosen": "int add(int a, int b) { return a + b; }", "domain": "decompile_diff", "organ": "llm4d"},
            {"prompt": "p5 decomp", "chosen": "int mul(int a, int b) { return a * b; }", "domain": "decompile_diff", "organ": "llm4d"},
        ]
        in_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        answers = {
            "p0 lean": "by simp; linarith",
            "p1 lean": "sorry -- unable to prove",
            "p2 math": "Answer is \\boxed{42}",
            "p3 math": "Answer is \\boxed{17}",
            "p4 decomp": "int add(int a, int b) { return a + b; }",
            "p5 decomp": "void nop() {}",
        }
        rep = harvest_onpolicy_hard_negatives(in_path, out_path, max_probes=6, caller=lambda p: answers[p])
        assert rep["ok"] and rep["wrong_acc"] == 0, rep
        assert rep["probed"] == 6 and rep["hard_negatives_harvested"] == 3, rep
        saved = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(saved) == 3 and all(r["on_policy"] is True for r in saved)
        assert saved[0]["split"] == "val" and saved[1]["split"] == "train"
        assert all(r == 0.5 for r in rep["student_pass_rate_by_domain"].values()), rep
    return {"ok": True, "wrong_acc": 0, "selftest": "lane2_onpolicy_hard_neg_harvester"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--in-jsonl", default="/var/lib/axon-forge/trainloop-intake/lane2_teachers_hard_negative_dpo.jsonl")
    ap.add_argument("--out-jsonl", default="/var/lib/axon-forge/trainloop-intake/lane2_onpolicy_hard_negatives_dpo.jsonl")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18309/v1/chat/completions")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-probes", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), sort_keys=True))
        return 0
    if args.run_live:
        rep = harvest_onpolicy_hard_negatives(
            Path(args.in_jsonl),
            Path(args.out_jsonl),
            endpoint=args.endpoint,
            model=args.model,
            max_probes=args.max_probes,
            max_tokens=args.max_tokens,
        )
        _atomic_write_text(
            Path("/var/lib/axon-forge/telemetry/LANE2_ONPOLICY_HARVEST_REPORT.json"),
            json.dumps(rep, indent=2, sort_keys=True) + "\n",
        )
        print(json.dumps(rep, sort_keys=True))
        return 0 if rep.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
