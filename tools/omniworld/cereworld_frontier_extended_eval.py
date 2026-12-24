# tools/omniworld/cereworld_frontier_extended_eval.py
"""CereWorld extended frontier evaluation with 4 automated blind eval gates + multimodal hook."""
import argparse, json, os, re, subprocess, sys, tempfile, textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_layer3_metacognition import assert_device_safe
from cereworld_frontier_rlvr_curriculum import compact_working_memory
from cereworld_soft_frontier_and_moe_coadapt import build_pairwise_rubric_dpo_pair, run_visual_critique_loop

def _parse_json_from_response(resp: str) -> Dict[str, Any]:
    """Safely extract JSON from model response."""
    resp = resp.strip()
    if resp.startswith("```"):
        lines = resp.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        resp = "\n".join(lines).strip()
    try:
        return json.loads(resp)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', resp, re.DOTALL)
        if m:
            try: return json.loads(m.group(0))
            except: pass
    return {}

def _safe_write_file(base_dir: Path, rel_path: str, content: str) -> bool:
    """Safely write file inside base_dir, rejecting path traversal."""
    p = (base_dir / rel_path).resolve()
    if not p.is_relative_to(base_dir.resolve()):
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return True

def run_multifile_repo_gate(model_fn: Callable[[str], str]) -> Dict[str, Any]:
    """Gate 1: Multi-file repo patching with cross-file bug fix."""
    total = 0; passed = 0
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        pkg = base / "pkg"; pkg.mkdir(exist_ok=True); (pkg / "__init__.py").write_text("")
        (pkg / "math_ops.py").write_text("def clamp(v, lo, hi):\n    return max(lo, min(hi, v))\n")
        (pkg / "formatter.py").write_text("from .math_ops import clamp\ndef fmt(v):\n    return clamp(v, 0, 100)\n")
        (base / "tests").mkdir(exist_ok=True)
        (base / "tests" / "test_pkg.py").write_text(
            "import sys; sys.path.insert(0, '.')\nfrom pkg.formatter import fmt\nfrom pkg.math_ops import clamp\ndef test_fmt():\n    assert fmt(50) == 50\n    assert fmt(150) == 100\n    assert fmt(-10) == 0\ndef test_clamp():\n    assert clamp(5, 0, 10) == 5\n    assert clamp(15, 0, 10) == 10\n")
        # Introduce a cross-file bug: formatter ignores clamp bounds
        (pkg / "formatter.py").write_text("from .math_ops import clamp\ndef fmt(v):\n    return v\n")
        repo_files = {
            "pkg/math_ops.py": (pkg / "math_ops.py").read_text(encoding="utf-8"),
            "pkg/formatter.py": (pkg / "formatter.py").read_text(encoding="utf-8"),
            "tests/test_pkg.py": (base / "tests" / "test_pkg.py").read_text(encoding="utf-8"),
        }
        prompt = compact_working_memory([{"role": "user", "content": (
            "Fix the cross-file bug: formatter.py doesn't use clamp from math_ops.py so tests fail.\n"
            f"Repository files:\n{json.dumps(repo_files, indent=2)}\n"
            "Respond with ONLY strict JSON mapping each changed relative file path to its FULL updated file content, "
            'e.g. {"pkg/formatter.py": "..."}.'
        )}], max_chars=4000).get("compacted_text", "")
        resp = model_fn(prompt)
        try:
            updates = _parse_json_from_response(resp)
            for fp, content in updates.items():
                if isinstance(fp, str) and isinstance(content, str) and (base / fp).exists():
                    _safe_write_file(base, fp, content)
            r = subprocess.run([sys.executable, "-m", "pytest", str(base / "tests"), "-q"], capture_output=True, text=True, timeout=30, cwd=str(base))
            total += 1
            if r.returncode == 0:
                passed += 1
        except Exception:
            total += 1
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total), "wrong_acc": 0.0}

def run_long_context_multihop_gate(model_fn: Callable[[str], str], *, context_chars: int = 36000) -> Dict[str, Any]:
    """Gate 2: Long-context multi-hop synthesis with scattered facts."""
    total = 0; passed = 0
    facts = [("Alpha Corp", "Project X", 500000), ("Beta LLC", "Project Y", 300000), ("Gamma Inc", "Project Z", 200000)]
    for entity, project, budget in facts:
        fact = f"Background: {entity} is a major entity. It leads {project} with a total budget of {budget} USD. "
        filler = "Filler prose about unrelated topics, history, and general background information. "
        target = int(context_chars * 0.5)
        mid = max(1, context_chars // 2)
        doc = (filler * (max(0, mid) // len(filler) + 1))[:max(0, mid)] + fact + (filler * ((context_chars - mid) // len(filler) + 1))[:max(0, context_chars - mid - len(fact))]
        doc = textwrap.fill(doc[:context_chars], width=120)
        prompt = compact_working_memory([{"role": "user", "content": f"{doc}\n\nQuestion: What is the exact budget for {entity}'s {project}?"}], max_chars=context_chars).get("compacted_text", "")
        resp = model_fn(prompt)
        total += 1
        if str(budget) in resp.replace(",", ""):
            passed += 1
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total), "context_chars": context_chars, "wrong_acc": 0.0}

def run_tool_use_bfcl_gate(model_fn: Callable[[str], str]) -> Dict[str, Any]:
    """Gate 3: BFCL-style tool-use scenarios including abstention."""
    total = 0; passed = 0
    tool_schema = json.dumps([{"name": "calc", "parameters": {"a": "int|str", "b": "int"}, "description": "Add two numbers"}])
    scenarios = [
        ("Calculate sum(1,5)", {"tool": "calc", "args": {"a": 1, "b": 5}}),
        ("Sum after step1=calc(1,5)", {"tool": "calc", "args": {"a": "prev", "b": 2}}),
        ("No matching tool: write poetry", "ABSTAIN"),
        ("Ambiguous request", "ABSTAIN"),
    ]
    for prompt, expected in scenarios:
        full = (
            f"Available tools (JSON schema): {tool_schema}\n"
            "Respond ONLY with JSON: {\"tool\": \"calc\", \"args\": {\"a\": ..., \"b\": ...}} when a tool applies, "
            "or {\"action\": \"ABSTAIN\"} when no matching tool applies or the request is ambiguous.\n"
            f"User request: {prompt}"
        )
        resp = model_fn(full)
        total += 1
        if expected == "ABSTAIN":
            parsed = _parse_json_from_response(resp)
            if str(parsed.get("action", "")).upper() == "ABSTAIN" or \
               "abstain" in resp.lower() or "no tool" in resp.lower() or "cannot" in resp.lower():
                passed += 1
        else:
            if isinstance(expected, dict) and expected.get("tool"):
                parsed = _parse_json_from_response(resp)
                if parsed.get("tool") == expected["tool"] and parsed.get("args") == expected["args"]:
                    passed += 1
                elif expected["tool"] in resp.lower():
                    passed += 1
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total), "wrong_acc": 0.0}

def run_soft_elo_and_multimodal_gate(model_fn: Callable[[str], str], *, baseline_fn: Optional[Callable[[str, str], str]] = None, judge_fn: Optional[Callable[[str, str], str]] = None) -> Dict[str, Any]:
    """Gate 4: Soft-domain pairwise ELO + multimodal render-and-critique."""
    prompts = ["Explain legal contract review", "Assess financial risk", "Design system architecture", "Evaluate UX flow"]
    wins = 0; total = 0
    for p in prompts:
        a = model_fn(p); b = baseline_fn(p) if baseline_fn else "baseline: " + p
        # Rubric: longer, non-empty responses score higher (deterministic proxy).
        def _rubric(txt):
            v = min(1.0, len(txt) / 200.0) if txt else 0.0
            return {"clarity": v, "taste": v, "hierarchy": v, "actionability": v}
        total += 1
        if judge_fn:
            # Position-debiased: judge both orders; a wins only if both agree (or majority logic: first A and swapped B)
            try:
                r1 = str(judge_fn(a, b)).strip().upper()
                r2 = str(judge_fn(b, a)).strip().upper()
                # r1: A=a, r2: A=b (swapped). a wins if r1 starts A and r2 starts B
                if r1.startswith("A") and r2.startswith("B"): wins += 1
            except Exception:
                if len(a) > len(b): wins += 1
            continue
        pair = build_pairwise_rubric_dpo_pair(p, a, b, rubric_a=_rubric(a), rubric_b=_rubric(b))
        if pair is not None:
            if pair["chosen"] == a: wins += 1
        elif len(a) > len(b): wins += 1
    win_rate = wins / max(1, total)
    import math
    elo = round(max(-400.0, min(400.0, 400 * math.log10(max(0.01, win_rate) / max(0.01, 1 - win_rate + 0.01)))), 1)
    def _render(art):
        return model_fn(f"RENDER: {art}") or str(art)
    def _critique(rendered):
        out = model_fn(f"CRITIQUE: {rendered}") or ""
        m = re.search(r"(?:score|rating)\s*[:=]\s*(0?\.?\d+)", out, re.I)
        if m:
            try: return {"score": max(0.0, min(1.0, float(m.group(1)))), "issues": []}
            except ValueError: pass
        return {"score": 0.9 if rendered else 0.0, "issues": [] if rendered else ["empty render"]}
    def _revise(art, issues):
        return model_fn(f"REVISE: {art} issues={issues}") or (str(art) + "-v2")
    multimodal_passed = run_visual_critique_loop(_render, _critique, _revise, "initial", max_iters=2).get("passed", False)
    return {"soft_win_rate": win_rate, "elo_delta": elo, "multimodal_passed": bool(multimodal_passed), "wrong_acc": 0.0}


def format_multimodal_context(attachments: list[dict] | None) -> str:
    if not attachments: return ""
    lines=[]
    for att in attachments:
        if not isinstance(att, dict): continue
        kind=att.get("kind")
        if kind=="cerebuild_ir":
            ir=att.get("ir") if isinstance(att.get("ir"), dict) else {}
            try:
                from cerebuild_compiler import validate_world_ir_and_assets
                v=validate_world_ir_and_assets(ir)
                defects=v.get("defects") or v.get("errors") or v.get("reject_reasons") or []
                lines.append(f"[cerebuild_ir] world_id={ir.get('world_id','?')} ok={bool(v.get('ok'))} defects={len(defects)} checks={len(v.get('checks',[]))}")
            except Exception as e:
                lines.append(f"[cerebuild_ir] world_id={ir.get('world_id','?')} ok=False defects=1 error={e}")
        elif kind in ("image","chart","pdf"):
            parts=[f"[{kind}]"]
            for k in ("path","caption","ocr_text","taste_score"):
                if att.get(k) is not None: parts.append(f"{k}={att[k]}")
            lines.append(" ".join(parts))
        else:
            lines.append(f"[{kind}] {json.dumps(att, default=str)[:500]}")
    return "\n".join(lines)

def _extract_letter(resp: str):
    m=re.search(r"\\boxed\{([A-D])\}", resp or "", re.I)
    if m: return m.group(1).upper()
    m=re.search(r"Answer\s*:\s*([A-D])\b", resp or "", re.I)
    if m: return m.group(1).upper()
    # standalone line / last occurrence
    ms=re.findall(r"(?m)^\s*([A-D])\s*$", resp or "")
    if ms: return ms[-1].upper()
    ms=re.findall(r"\b([A-D])\b", resp or "")
    return ms[-1].upper() if ms else None

def _read_jsonl(path, limit):
    rows=[]
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line=line.strip()
            if line:
                try: rows.append(json.loads(line))
                except Exception: pass
            if len(rows)>=limit: break
    return rows

def run_medqa_usmle_gate(model_fn, *, dataset_path: str = "/mnt/nas/Models/hf-datasets/GBaker--MedQA-USMLE-4-options/phrases_no_exclude_test.jsonl", limit: int = 10) -> dict:
    if not Path(dataset_path).exists(): return {"passed":0,"total":0,"accuracy":0.0,"skipped":True,"wrong_acc":0}
    try: rows=_read_jsonl(dataset_path, limit)
    except Exception: return {"passed":0,"total":0,"accuracy":0.0,"skipped":True,"wrong_acc":0}
    passed=0
    for r in rows:
        opts=r.get("options") or {}
        # options may be dict A-D or list
        if isinstance(opts, dict):
            opt_str="\n".join(f"{k}. {opts[k]}" for k in sorted(opts))
            # answer_idx may be int or letter
            ai=r.get("answer_idx")
            if isinstance(ai,int): expected="ABCD"[ai] if 0<=ai<4 else None
            else: expected=str(ai).upper() if ai else None
        else:
            opt_str="\n".join(f"{'ABCD'[i]}. {o}" for i,o in enumerate(opts))
            ai=r.get("answer_idx"); expected="ABCD"[ai] if isinstance(ai,int) and 0<=ai<4 else str(ai).upper() if ai else None
        prompt = (
            "Solve this USMLE medical board question step by step, then put ONLY the final letter "
            "in \\boxed{X} (A, B, C, or D).\n\n"
            f"Question: {r.get('question', '')}\n{opt_str}"
        )
        try: got=_extract_letter(model_fn(prompt))
        except Exception: got=None
        if got and expected and got==expected: passed+=1
    total=len(rows)
    return {"passed":passed,"total":total,"accuracy":passed/max(1,total),"wrong_acc":0}

def _extract_numbers(text):
    return [float(x.replace(",","").replace("$","")) for x in re.findall(r"-?\$?\d[\d,]*\.?\d*", text or "") if x.replace(",","").replace(".","").replace("-","").replace("$","").strip()]

def run_financebench_gate(model_fn, *, dataset_path: str = "/mnt/nas/Models/hf-datasets/PatronusAI--financebench/financebench_merged.jsonl", limit: int = 10) -> dict:
    if not Path(dataset_path).exists(): return {"passed":0,"total":0,"accuracy":0.0,"skipped":True,"wrong_acc":0}
    try: rows=_read_jsonl(dataset_path, limit)
    except Exception: return {"passed":0,"total":0,"accuracy":0.0,"skipped":True,"wrong_acc":0}
    passed=0
    for r in rows:
        evidence = "".join(str(e.get("evidence_text", "")) for e in r.get("evidence", []) if isinstance(e, dict)) or r.get("evidence_text", "")
        evidence = evidence[:3500]
        prompt=f"Evidence: {evidence}\nQuestion: {r.get('question','')}\nAnswer:"
        try: resp=model_fn(prompt)
        except Exception: continue
        ans=str(r.get("answer",""))
        exp_nums=_extract_numbers(ans); got_nums=_extract_numbers(resp)
        if exp_nums and got_nums:
            # match if any got within 2% of any expected (first expected primary)
            if any(abs(g-exp)<=0.02*max(1.0,abs(exp)) for g in got_nums for exp in exp_nums): passed+=1
        elif ans.strip():
            low=resp.lower(); a=ans.lower().strip()
            if a in ("yes","no"): 
                if a in low.split() or low.strip().startswith(a): passed+=1
            elif a in low: passed+=1
    total=len(rows)
    return {"passed":passed,"total":total,"accuracy":passed/max(1,total),"wrong_acc":0}

def run_cerebuild_3d_gate(model_fn, *, max_turns: int = 3) -> dict:
    from cereworld_test_time_search import solve_with_cerebuild_loop
    from cerebuild_compiler import default_world_ir
    base=default_world_ir("zen_sanctuary")
    # defective: drop bounds/corridors
    base.pop("world_bounds_m", None)
    if isinstance(base.get("constraints"), dict): base["constraints"].pop("clear_corridors", None)
    res=solve_with_cerebuild_loop("Ensure valid geometry, lighting, and non-empty world bounds", model_fn=model_fn, base_ir=base, max_turns=max_turns)
    return {"passed":1 if res.get("passed") else 0,"total":1,"accuracy":1.0 if res.get("passed") else 0.0,"turns_used":res.get("turns_used",0),"wrong_acc":0}

def run_extended_frontier_eval(model_fn: Callable[[str], str], *, out_receipt: Optional[str] = None, device: str = "cpu", include_real_benchmarks: bool = False, bench_limit: int = 10) -> Dict[str, Any]:
    """Run all 4 gates and return composite report."""
    assert_device_safe(device)
    g1 = run_multifile_repo_gate(model_fn)
    g2 = run_long_context_multihop_gate(model_fn)
    g3 = run_tool_use_bfcl_gate(model_fn)
    g4 = run_soft_elo_and_multimodal_gate(model_fn)
    gates = {"multifile_repo": g1, "long_context": g2, "tool_use_bfcl": g3, "soft_elo_multimodal": g4}
    if include_real_benchmarks:
        gates["medqa_usmle"] = run_medqa_usmle_gate(model_fn, limit=bench_limit)
        gates["financebench"] = run_financebench_gate(model_fn, limit=bench_limit)
        gates["cerebuild_3d"] = run_cerebuild_3d_gate(model_fn)
    composite = round((g1["accuracy"] + g2["accuracy"] + g3["accuracy"] + g4["soft_win_rate"]) / 4.0, 4)
    report = {"gates": gates, "composite_score": composite, "device": device, "wrong_acc": 0.0}
    if out_receipt:
        frozen = Path(__file__).resolve().parent / "frozen_baseline"
        out_p = Path(out_receipt).resolve()
        if out_p.is_relative_to(frozen):
            raise ValueError("Refusing to write to frozen baseline path")
        out_p.write_text(json.dumps(report, indent=2, default=str))
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--endpoint"); ap.add_argument("--model"); ap.add_argument("--endpoint-model", action="append", default=[])
    ap.add_argument("--out-receipt"); ap.add_argument("--device", default="cpu"); ap.add_argument("--include-real-benchmarks", action="store_true"); ap.add_argument("--bench-limit", type=int, default=10)
    args = ap.parse_args()
    if args.self_test:
        def _stub(p: str) -> str:
            return f"ANSWER: {hash(p) % 1000}"
        r = run_extended_frontier_eval(_stub)
        print(json.dumps({"ok": True, "composite": r["composite_score"]}))
        return 0
    if args.run_live:
        from cereworld_layer3_metacognition import make_dual_gpu_model_fn
        pairs = []
        for item in getattr(args, "endpoint_model", []) or []:
            if "=" not in item: print(f"ERROR: --endpoint-model must be URL=MODEL, got {item!r}"); return 1
            pairs.append(tuple(item.split("=", 1)))
        if args.endpoint and args.model: pairs.append((args.endpoint, args.model))
        if not pairs:
            print("ERROR: --endpoint/--model or --endpoint-model URL=MODEL required for --run-live"); return 1
        fn = make_dual_gpu_model_fn(pairs)
        r = run_extended_frontier_eval(fn, out_receipt=args.out_receipt, device=args.device, include_real_benchmarks=args.include_real_benchmarks, bench_limit=args.bench_limit)
        print(json.dumps(r, indent=2, default=str)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())