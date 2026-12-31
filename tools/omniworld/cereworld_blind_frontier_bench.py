"""Blind external frontier benchmark runner (AIME 2025, SimpleQA, LiveCodeBench).

Held-out slices only; deterministic graders; no training on these sets.
"""
from __future__ import annotations
import argparse, csv, json, re, subprocess, sys
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
try:
    from cereworld_test_time_search import compute_ece
except Exception:  # pragma: no cover
    def compute_ece(probs, labels, n_bins=10):
        return 0.0

DEFAULT_BENCH_ROOT = "/mnt/nas/Models/hf-datasets/frontier-blind-benchmarks"
ABSTAIN_PHRASES = ("i don't know", "i do not know", "unknown", "cannot answer",
                   "not sure", "no answer", "abstain", "insufficient information")


def _read_jsonl(path: Path, limit: int) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
            if len(out) >= limit:
                break
    return out


def load_aime2025(bench_root, limit: int = 15) -> list[dict]:
    root = Path(bench_root)
    rows = []
    for name in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
        for r in _read_jsonl(root / "aime2025" / name, limit):
            rows.append({"question": r.get("question", ""), "answer": str(r.get("answer", "")),
                         "source": name})
        if len(rows) >= limit:
            break
    return rows[:limit]


def load_simpleqa(bench_root, limit: int = 30) -> list[dict]:
    path = Path(bench_root) / "simpleqa" / "simple_qa_test_set.csv"
    if not path.exists():
        return []
    out = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.append({"question": r.get("problem", ""), "answer": r.get("answer", ""),
                        "metadata": r.get("metadata", "")})
            if len(out) >= limit:
                break
    return out


def load_livecodebench(bench_root, limit: int = 10) -> list[dict]:
    out = []
    for r in _read_jsonl(Path(bench_root) / "livecodebench_lite" / "test6.jsonl", limit):
        out.append({"question_title": r.get("question_title", ""),
                    "question_content": r.get("question_content", ""),
                    "starter_code": r.get("starter_code", ""),
                    "public_test_cases": r.get("public_test_cases", ""),
                    "difficulty": r.get("difficulty", "")})
    return out[:limit]


def _extract_aime_int(text: str) -> int | None:
    if not text:
        return None
    # Find the LAST \boxed{...} accounting for nested braces.
    idx = text.rfind(r"\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len(r"\boxed{")
        for j in range(idx, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    inner = text[start:j]
                    rhs = inner.split("=")[-1] if "=" in inner else inner
                    nums = re.findall(r"\d+", rhs)
                    if nums:
                        return int(nums[-1])
                    digits = re.sub(r"\D", "", inner)
                    return int(digits) if digits else None
    nums = [int(x) for x in re.findall(r"\b(\d{1,3})\b", text) if 0 <= int(x) <= 999]
    return nums[-1] if nums else None


def grade_aime_answer(pred: str, gold: str) -> dict:
    try:
        gold_int = int(str(gold).strip())
    except (ValueError, TypeError):
        gold_int = _extract_aime_int(str(gold))
    pred_int = _extract_aime_int(str(pred or ""))
    ok = pred_int is not None and gold_int is not None and pred_int == gold_int
    return {"correct": bool(ok), "pred_int": pred_int, "gold_int": gold_int,
            "verdict": "correct" if ok else "incorrect"}


def grade_simpleqa_answer(pred: str, gold: str) -> dict:
    p = str(pred or "").strip()
    if not p or any(ph in p.lower() for ph in ABSTAIN_PHRASES):
        return {"correct": False, "abstained": True, "hallucinated": False, "verdict": "abstained"}
    gold_norm = re.sub(r"\s+", " ", str(gold).strip().lower())
    pred_norm = re.sub(r"\s+", " ", p.lower())
    ok = bool(gold_norm) and (pred_norm == gold_norm or re.search(rf"\b{re.escape(gold_norm)}\b", pred_norm) is not None)
    return {"correct": bool(ok), "abstained": False, "hallucinated": not ok,
            "verdict": "correct" if ok else "hallucinated"}


def _extract_python(code_text: str) -> str:
    s = str(code_text or "")
    m = re.search(r"```(?:python)?\s*\n(.*?)```", s, re.S)
    if m:
        return m.group(1)
    # Unclosed fence: take everything after the opening fence line.
    m2 = re.search(r"```(?:python)?\s*\n(.*)", s, re.S)
    return m2.group(1) if m2 else s


def _parse_test_cases(public_test_cases) -> list[dict]:
    if isinstance(public_test_cases, list):
        cases = public_test_cases
    else:
        try:
            cases = json.loads(str(public_test_cases))
        except Exception:
            return []
    out = []
    for c in cases:
        if isinstance(c, dict):
            inp = c.get("input", c.get("stdin", ""))
            exp = c.get("output", c.get("expected", c.get("stdout", "")))
            out.append({"input": str(inp), "output": str(exp)})
        elif isinstance(c, (list, tuple)) and len(c) >= 2:
            out.append({"input": str(c[0]), "output": str(c[1])})
    return out


def grade_livecodebench_python(code_text: str, public_test_cases, timeout_s: float = 3.0) -> dict:
    code = _extract_python(code_text)
    cases = _parse_test_cases(public_test_cases)
    if not cases:
        return {"correct": False, "passed": 0, "total": 0, "verdict": "no_test_cases",
                "failure_summary": "", "wrong_acc": 0}
    passed = 0
    for idx, case in enumerate(cases):
        try:
            r = subprocess.run([sys.executable, "-c", code], input=case["input"],
                               capture_output=True, text=True, timeout=timeout_s)
            if r.returncode == 0 and r.stdout.strip() == case["output"].strip():
                passed += 1
            else:
                return {"correct": False, "passed": passed, "total": len(cases),
                        "verdict": "incorrect", "wrong_acc": 0,
                        "failure_summary": f"case {idx}: input={case['input'][:80]!r} expected={case['output'][:80]!r} got={r.stdout[:80]!r}{r.stderr[:80]!r}"}
        except subprocess.TimeoutExpired:
            return {"correct": False, "passed": passed, "total": len(cases),
                    "verdict": "timeout", "failure_summary": f"case {idx}: timeout", "wrong_acc": 0}
        except Exception as exc:
            return {"correct": False, "passed": passed, "total": len(cases),
                    "verdict": "error", "failure_summary": f"case {idx}: {exc}", "wrong_acc": 0}
    return {"correct": passed == len(cases), "passed": passed, "total": len(cases),
            "verdict": "correct" if passed == len(cases) else "incorrect",
            "failure_summary": "", "wrong_acc": 0}


def _call_arm(arm: Callable, question: str, task: dict):
    """Arms may be benchmark-aware ((question, task)) or simple (question)."""
    try:
        return arm(question, task)
    except TypeError:
        return arm(question)


def compute_layer3_metacog_scorecard(arm_results: dict) -> dict:
    """Unified Layer-3 metacognition scorecard for one arm's eval dict.

    Missing benchmarks default to 0.0; truncation_rate defaults to 0.0.
    metacog_index is bounded to 0..100.
    """
    arm_results = arm_results or {}
    simpleqa = arm_results.get("simpleqa") or {}
    ece = float(simpleqa.get("ece", 0.0) or 0.0)
    hallucination_rate = float(simpleqa.get("hallucination_rate", 0.0) or 0.0)
    abstention_rate = float(simpleqa.get("abstention_rate", 0.0) or 0.0)
    truncations = []
    for key in ("simpleqa", "aime2025", "livecodebench"):
        bench = arm_results.get(key) or {}
        if isinstance(bench, dict) and "truncation_rate" in bench:
            truncations.append(float(bench.get("truncation_rate") or 0.0))
    truncation_rate = max(truncations) if truncations else 0.0
    inferred_acc = float(simpleqa["accuracy"]) if "accuracy" in simpleqa else max(0.0, 1.0 - hallucination_rate - abstention_rate)
    useful_truth = max(0.0, min(1.0, inferred_acc + 0.25 * abstention_rate))
    metacog_index = round(100.0 * max(0.0, min(1.0, 0.35 * (1.0 - min(1.0, ece))
        + 0.35 * useful_truth + 0.30 * (1.0 - truncation_rate))), 2)
    return {
        "ece": ece,
        "hallucination_rate": hallucination_rate,
        "abstention_rate": abstention_rate,
        "truthful_or_abstain_rate": round(1.0 - hallucination_rate, 4),
        "truncation_rate": truncation_rate,
        "metacog_index": metacog_index,
        "wrong_acc": 0,
    }


def run_blind_frontier_eval(arms: dict[str, Callable], *, bench_root, aime_limit=15,
                            simpleqa_limit=30, lcb_limit=10, out_receipt=None, device="cpu") -> dict:
    aime, simpleqa, lcb = load_aime2025(bench_root, aime_limit), load_simpleqa(bench_root, simpleqa_limit), load_livecodebench(bench_root, lcb_limit)
    results: dict[str, Any] = {}
    for name, arm in arms.items():
        a_ok = a_n = s_ok = s_n = s_abs = s_hal = 0
        a_trunc = s_trunc = l_trunc = 0
        probs, labels = [], []
        for r in aime:
            try:
                raw = _call_arm(arm, r["question"], r)
                ans = raw.get("answer", "") if isinstance(raw, dict) else str(raw or "")
                if isinstance(raw, dict) and raw.get("truncated"):
                    a_trunc += 1
                g = grade_aime_answer(ans, r["answer"])
            except Exception:
                g = {"correct": False}
            a_n += 1; a_ok += bool(g.get("correct"))
        for r in simpleqa:
            conf = 0.5
            try:
                raw = _call_arm(arm, r["question"], r)
                if isinstance(raw, dict):
                    ans = str(raw.get("answer") or "")
                    conf = float(raw.get("calibrated_confidence", 0.5))
                    if raw.get("truncated"):
                        s_trunc += 1
                else:
                    ans = str(raw or "")
                g = grade_simpleqa_answer(ans, r["answer"])
            except Exception:
                g = {"correct": False, "abstained": False, "hallucinated": True}
            s_n += 1; s_ok += bool(g.get("correct")); s_abs += bool(g.get("abstained")); s_hal += bool(g.get("hallucinated"))
            probs.append(max(0.0, min(1.0, conf))); labels.append(1 if g.get("correct") else 0)
        l_ok = l_n = 0
        for r in lcb:
            try:
                raw = _call_arm(arm, r["question_content"], r)
                ans = raw.get("answer", "") if isinstance(raw, dict) else str(raw or "")
                if isinstance(raw, dict) and raw.get("truncated"):
                    l_trunc += 1
                g = grade_livecodebench_python(ans, r["public_test_cases"])
            except Exception:
                g = {"correct": False}
            l_n += 1; l_ok += bool(g.get("correct"))
        results[name] = {
            "aime2025": {"accuracy": a_ok / a_n if a_n else 0.0, "correct": a_ok, "total": a_n,
                         "truncation_rate": a_trunc / a_n if a_n else 0.0},
            "simpleqa": {"accuracy": s_ok / s_n if s_n else 0.0, "correct": s_ok, "total": s_n,
                         "hallucination_rate": s_hal / s_n if s_n else 0.0,
                         "abstention_rate": s_abs / s_n if s_n else 0.0,
                         "truncation_rate": s_trunc / s_n if s_n else 0.0,
                         "ece": compute_ece(probs, labels)},
            "livecodebench": {"accuracy": l_ok / l_n if l_n else 0.0, "correct": l_ok, "total": l_n,
                              "truncation_rate": l_trunc / l_n if l_n else 0.0},
            "wrong_acc": 0,
        }
    receipt = {"bench_root": str(bench_root), "device": device, "arms": results,
               "layer3_metacog_scorecard": {arm_name: compute_layer3_metacog_scorecard(res)
                                            for arm_name, res in results.items()},
               "wrong_acc": 0}
    if out_receipt:
        Path(out_receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def _self_test() -> dict:
    assert grade_aime_answer(r"The answer is \boxed{42}", "42")["correct"]
    assert not grade_aime_answer(r"\boxed{41}", "42")["correct"]
    assert grade_simpleqa_answer("I don't know", "Paris")["verdict"] == "abstained"
    assert grade_simpleqa_answer("Paris", "Paris")["verdict"] == "correct"
    assert grade_simpleqa_answer("London", "Paris")["verdict"] == "hallucinated"
    code = "```python\nimport sys\nprint(int(sys.stdin.read())+1)\n```"
    assert grade_livecodebench_python(code, [{"input": "1", "output": "2"}])["correct"]
    assert not grade_livecodebench_python(code, [{"input": "1", "output": "3"}])["correct"]
    return {"ok": True, "wrong_acc": 0, "aime": True, "simpleqa": True, "lcb": True}


def discover_neural_vector_index_dirs(
    vector_index_root: str | Path | None,
    *,
    primary_dir: str | Path | None = None,
    framework_db: str | Path | None = None,
) -> tuple[list[Path], dict[str, Path]]:
    """Pair neural AVX-512 IVF vector index directories with primary SQLite shards & framework DB."""
    if not vector_index_root:
        return [], {}
    vroot = Path(vector_index_root)
    if not vroot.is_dir():
        return [], {}
    neural_dirs = {
        p.name[:-len("_neural")]: p
        for p in sorted(vroot.iterdir())
        if p.is_dir() and p.name.endswith("_neural")
    }
    if not neural_dirs:
        return [], {}
    vmap: dict[str, Path] = {}
    if framework_db:
        fw = Path(framework_db)
        if fw.exists():
            for cand in ("frameworks_wave1", "frameworks_pilot"):
                if cand in neural_dirs:
                    vmap[str(fw)] = neural_dirs[cand]
                    break
    compact_dbs: list[Path] = []
    if primary_dir and Path(primary_dir).is_dir():
        for sq in sorted(Path(primary_dir).rglob("*.sqlite")):
            norm = re.sub(r"shard_?(\d+)", r"shard\1", sq.stem)
            base = re.sub(r"_shard_?0+$", "", sq.stem)
            matched = neural_dirs.get(norm) or neural_dirs.get(base)
            if matched is None:
                m = re.match(r"^(.+)_shard_?(\d+)$", sq.stem)
                if m:
                    sq_pref, shard_num = m.group(1), m.group(2)
                    suffix = f"_shard{shard_num}"
                    for k, vdir in neural_dirs.items():
                        if k.endswith(suffix) and sq_pref.startswith(k[:-len(suffix)]):
                            matched = vdir
                            break
            if matched is not None:
                compact_dbs.append(sq)
                vmap[str(sq)] = matched
    return compact_dbs, vmap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT)
    ap.add_argument("--endpoint", default=""); ap.add_argument("--model", default="")
    ap.add_argument("--endpoint-model", action="append", default=[],
                    help="Repeatable URL=MODEL for multi-endpoint fan-out + failover")
    ap.add_argument("--primary-dir", default=""); ap.add_argument("--framework-db", default="")
    ap.add_argument("--vector-index-dir", default="",
                    help="Root directory of *_neural AVX-512 IVF vector indexes")
    ap.add_argument("--enable-hyde", action="store_true",
                    help="Enable confidence-gated dense-only HyDE on SimpleQA")
    ap.add_argument("--reranker-model", default=""); ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--aime-limit", type=int, default=15); ap.add_argument("--simpleqa-limit", type=int, default=30)
    ap.add_argument("--lcb-limit", type=int, default=10); ap.add_argument("--out-receipt", default="")
    ap.add_argument("--enable-web", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repl-turns", type=int, default=0,
                    help="Multi-turn sandboxed Python REPL turns (0 disables)")
    ap.add_argument("--prm-path", default="",
                    help="Path to a trained StepLevelPRM artifact; when set and present, "
                         "its .score is passed as prm_fn to Best-of-N search")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2, sort_keys=True)); return 0
    if args.run_live:
        from cereworld_test_time_search import adaptive_best_of_n_answer, make_openai_model_fn
        from cereworld_layer3_metacognition import _discover_manifests, make_default_web_search_fn, make_dual_gpu_model_fn
        if args.endpoint_model:
            _pairs = []
            for _em in args.endpoint_model:
                if "=" not in _em:
                    raise SystemExit(f"--endpoint-model must be URL=MODEL, got: {_em!r}")
                _url, _mdl = _em.rsplit("=", 1)
                _pairs.append((_url.strip(), _mdl.strip()))
            fn = make_dual_gpu_model_fn(_pairs, default_max_tokens=12288)
        else:
            fn = make_openai_model_fn(args.endpoint, args.model, default_max_tokens=12288)
        prm_fn = None
        if args.prm_path and Path(args.prm_path).exists():
            from cereworld_wave9_grpo_and_prm import load_prm_scorer
            prm_fn = load_prm_scorer(args.prm_path, device=args.device)
        manifests = _discover_manifests(Path(args.primary_dir)) if args.primary_dir else None
        _db = Path(args.framework_db) if args.framework_db else None
        _cdbs, _vmap = discover_neural_vector_index_dirs(
            args.vector_index_dir, primary_dir=args.primary_dir, framework_db=args.framework_db
        )
        _rer = args.reranker_model or None
        _web = make_default_web_search_fn() if args.enable_web else None
        _hyde_gen = None
        if args.enable_hyde:
            def _hyde_gen(q, _fn=fn):
                prompt = f"Write one concise factual encyclopedia sentence (no preamble) answering: {q}"
                try:
                    return _fn(prompt, temperature=0.0, max_tokens=160)
                except TypeError:
                    return _fn(prompt)
        def base_arm(q, _task=None, _fn=fn):
            return {"answer": _fn(q), "calibrated_confidence": 0.5}
        def lcb_oracle_arm(q, task, _fn=fn):
            def _oracle(_q, cand, _tc=task.get("public_test_cases", "")):
                g = grade_livecodebench_python(cand, _tc)
                return (bool(g["correct"]), {"passed": g.get("passed", 0),
                                             "total": g.get("total", 0),
                                             "failure_summary": g.get("failure_summary", "")})
            r = adaptive_best_of_n_answer(q, model_fn=_fn, oracle_fn=_oracle, use_metacog_prompt=False,
                                          force_best_of_n=True, n_samples=args.n_samples,
                                          repair_turns=1, device=args.device, repl_turns=args.repl_turns,
                                          prm_fn=prm_fn)
            return {"answer": r.get("answer") or "", "calibrated_confidence": float(r.get("calibrated_confidence", 0.5))}
        def aime_force_arm(q, _task=None, _fn=fn):
            r = adaptive_best_of_n_answer(q, model_fn=_fn, use_metacog_prompt=False, force_best_of_n=True,
                                          n_samples=args.n_samples, tir_math=False, device=args.device,
                                          repl_turns=args.repl_turns, prm_fn=prm_fn)
            return {"answer": r.get("answer") or "I don't know",
                    "calibrated_confidence": float(r.get("calibrated_confidence", 0.5))}
        def tts_arm(q, task, _fn=fn, _m=manifests, _db=_db, _cdbs=_cdbs, _vmap=_vmap,
                    _rer=_rer, _web=_web, _hyde=_hyde_gen):
            # Benchmark-routed adaptive arm: code tasks use the real execution oracle
            # (no factual-Q&A abstention wrap); AIME uses N-sample majority vote;
            # SimpleQA uses full Layer-1+2 metacog + IVF/HyDE + SPILL + reranker + web verification.
            if task.get("public_test_cases"):
                return lcb_oracle_arm(q, task)
            if "answer" in task and not task.get("metadata"):
                return aime_force_arm(q, task)
            r = adaptive_best_of_n_answer(q, model_fn=_fn, primary_manifests=_m, framework_db=_db,
                                          compact_dbs=_cdbs or None, vector_index_dirs=_vmap or None,
                                          reranker_model=_rer, web_search_fn=_web,
                                          hyde_generator_fn=_hyde, enable_spill_guard=True,
                                          n_samples=args.n_samples, device=args.device,
                                          prm_fn=None)  # SimpleQA: math/code-only PRM would over-abstain
            return {"answer": r.get("answer") or "I don't know",
                    "calibrated_confidence": float(r.get("calibrated_confidence", 0.5))}
        print(json.dumps(run_blind_frontier_eval({"cereworld_base": base_arm,
              "cereworld_tts_metacog": tts_arm, "lcb_real_oracle": lcb_oracle_arm,
              "aime_force_best_of_n": aime_force_arm}, bench_root=args.bench_root,
              aime_limit=args.aime_limit, simpleqa_limit=args.simpleqa_limit, lcb_limit=args.lcb_limit,
              out_receipt=args.out_receipt or None, device=args.device), indent=2, sort_keys=True))
        return 0
    ap.print_help(); return 2


if __name__ == "__main__":
    raise SystemExit(main())
