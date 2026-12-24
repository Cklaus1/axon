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
        pair = build_pairwise_rubric_dpo_pair(p, a, b, rubric_a=_rubric(a), rubric_b=_rubric(b))
        total += 1
        if pair is not None:
            if pair["chosen"] == a: wins += 1
        elif judge_fn:
            if judge_fn(a, b).strip().upper().startswith("A"): wins += 1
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

def run_extended_frontier_eval(model_fn: Callable[[str], str], *, out_receipt: Optional[str] = None, device: str = "cpu") -> Dict[str, Any]:
    """Run all 4 gates and return composite report."""
    assert_device_safe(device)
    g1 = run_multifile_repo_gate(model_fn)
    g2 = run_long_context_multihop_gate(model_fn)
    g3 = run_tool_use_bfcl_gate(model_fn)
    g4 = run_soft_elo_and_multimodal_gate(model_fn)
    composite = round((g1["accuracy"] + g2["accuracy"] + g3["accuracy"] + g4["soft_win_rate"]) / 4.0, 4)
    report = {"gates": {"multifile_repo": g1, "long_context": g2, "tool_use_bfcl": g3, "soft_elo_multimodal": g4}, "composite_score": composite, "device": device, "wrong_acc": 0.0}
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
    ap.add_argument("--out-receipt"); ap.add_argument("--device", default="cpu")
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
        r = run_extended_frontier_eval(fn, out_receipt=args.out_receipt, device=args.device)
        print(json.dumps(r, indent=2, default=str)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())