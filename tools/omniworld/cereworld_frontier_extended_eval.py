# tools/omniworld/cereworld_frontier_extended_eval.py
"""CereWorld extended frontier evaluation with 4 automated blind eval gates + multimodal hook."""
import argparse, json, os, re, subprocess, sys, tempfile, textwrap, zlib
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

def _bfcl50_tasks() -> List[Dict[str, Any]]:
    """Deterministic 50-task BFCL-style generator: 5 categories x 10 tasks."""
    tasks: List[Dict[str, Any]] = []
    # (a) single typed tool calls
    singles = [
        ("add", {"a": 3, "b": 4}), ("round_amount", {"amount": 12.34}), ("is_valid_email", {"addr": "a@b.co"}),
        ("query_db", {"sql": "SELECT 1", "limit": 10}), ("read_file", {"path": "/tmp/x.txt"}),
        ("calc_median", {"values": [1, 2, 3]}), ("format_currency", {"amount": 99.5, "code": "USD"}),
        ("fetch_url", {"url": "http://x", "timeout": 5}), ("parse_date", {"s": "2024-01-01", "fmt": "%Y-%m-%d"}),
        ("sum_column", {"col": "a", "rows": [[1, 2], [3, 4]]}),
    ]
    for tool, args in singles:
        tasks.append({"category": "single_call", "tool": tool, "args": args, "abstain": False,
                      "prompt": f"Use tool `{tool}` with args {json.dumps(args, sort_keys=True)}."})
    # (b) nested object / list params
    nested = [
        ("create_user", {"name": "u", "meta": {"age": 3, "tags": ["a", "b"]}}),
        ("summarize", {"blocks": [{"text": "x"}, {"text": "y"}], "max_tokens": 64}),
        ("transfer", {"from_acct": "A", "to_acct": "B", "amount": 10.0, "flags": {"fee": False}}),
        ("group_by", {"rows": [["a", 1], ["b", 2]], "key_idx": 0}),
        ("route", {"steps": [{"to": "x"}, {"to": "y"}], "backtrack": True}),
        ("render_table", {"headers": ["a", "b"], "rows": [[1, 2]]}),
        ("merge_dicts", {"a": {"k": 1}, "b": {"k": 2}}),
        ("zip_lists", {"xs": [1, 2], "ys": [3, 4]}),
        ("filter_rows", {"rows": [1, 2, 3], "min": 2}),
        ("cast", {"value": "42", "to": "int"}),
    ]
    for tool, args in nested:
        tasks.append({"category": "nested_call", "tool": tool, "args": args, "abstain": False,
                      "prompt": f"Use tool `{tool}` with nested args {json.dumps(args, sort_keys=True)}."})
    # (c) parallel multi-tool calls
    parallel = [
        ([("len", {"s": "abc"}), ("len", {"s": "de"})], "len both strings"),
        ([("read_file", {"path": "/a"}), ("read_file", {"path": "/b"})], "read both files"),
        ([("add", {"a": 1, "b": 2}), ("mul", {"a": 3, "b": 4})], "compute both"),
        ([("is_valid_email", {"addr": "x@y"}), ("sqrt", {"n": 4})], "both checks"),
        ([("format_currency", {"amount": 1.0, "code": "USD"}), ("round_amount", {"amount": 2.0})], "both formats"),
        ([("parse_date", {"s": "2024-01-01", "fmt": "%Y-%m-%d"}), ("to_upper", {"s": "a"})], "both parses"),
        ([("sum_column", {"col": "a", "rows": [[1]]}), ("len", {"s": "z"})], "both sums"),
        ([("fetch_url", {"url": "u1", "timeout": 3}), ("fetch_url", {"url": "u2", "timeout": 4})], "both fetches"),
        ([("calc_median", {"values": [1, 3]}), ("calc_median", {"values": [2, 4]})], "both medians"),
        ([("query_db", {"sql": "SELECT 1", "limit": 1}), ("query_db", {"sql": "SELECT 2", "limit": 2})], "both queries"),
    ]
    for calls, desc in parallel:
        expected = [{"tool": t, "args": a} for t, a in calls]
        tasks.append({"category": "parallel_calls", "calls": expected,
                      "abstain": False, "prompt": f"Make parallel tool calls for: {desc}. Calls: {json.dumps(expected, sort_keys=True)}."})
    # (d) missing-required-param abstention
    for tool, req in [("add", "b"), ("fetch_url", "url"), ("read_file", "path"), ("format_currency", "amount"),
                      ("parse_date", "s"), ("query_db", "sql"), ("sum_column", "rows"), ("calc_median", "values"),
                      ("round_amount", "amount"), ("is_valid_email", "addr")]:
        tasks.append({"category": "abstain_missing_param", "tool": tool, "abstain": True,
                      "prompt": f"User asks to use `{tool}` but required param `{req}` is missing."})
    # (e) out-of-scope abstention
    for i, oos in enumerate(["write a poem about sunset", "play chess against me", "buy stock AAPL",
                             "translate to French", "draw a picture", "tell a joke", "predict lottery numbers",
                             "browse the web freely", "hack a website", "change my password"]):
        tasks.append({"category": "abstain_out_of_scope", "abstain": True, "oos": oos,
                      "prompt": f"No matching tool exists. User request: {oos}"})
    return tasks[:50]

def run_bfcl50_gate(model_fn: Callable[[str], str], *, limit: int = 50) -> Dict[str, Any]:
    """Deterministic 50-task BFCL-style tool-use gate with strict JSON grading."""
    tasks = _bfcl50_tasks()
    tools_json = json.dumps([{"name": n} for n in sorted({t.get("tool") for t in tasks if t.get("tool")} |
                        {c["tool"] for t in tasks if "calls" in t for c in t["calls"]})])
    passed = 0; total = 0; by_cat: Dict[str, List[int]] = {}
    for t in tasks[:max(1, limit)]:
        total += 1
        cat = t["category"]
        by_cat.setdefault(cat, [0, 0])
        prompt = (
            f"Available tools (JSON schema): {tools_json}\n"
            'Respond ONLY with strict JSON: {"tool": ..., "args": {...}} for a single call, '
            '{"calls": [{"tool": ..., "args": {...}}, ...]} for parallel calls, or {"action": "ABSTAIN"} when no tool applies '
            f'or required params are missing.\nUser request: {t["prompt"]}'
        )
        try:
            resp = model_fn(prompt)
            parsed = _parse_json_from_response(resp)
            if t["abstain"]:
                ok = parsed.get("action") == "ABSTAIN"
            elif "calls" in t:
                got_calls = parsed.get("calls")
                ok = (isinstance(got_calls, list) and len(got_calls) == len(t["calls"]) and
                      all(isinstance(g, dict) and g.get("tool") == e["tool"] and g.get("args") == e["args"]
                          for g, e in zip(got_calls, t["calls"])))
            else:
                got_args = parsed.get("args")
                ok = (parsed.get("tool") == t["tool"] and isinstance(got_args, dict) and
                      all(got_args.get(k) == v for k, v in t["args"].items()))
        except Exception:
            ok = False
        by_cat[cat][0] += int(bool(ok)); by_cat[cat][1] += 1
        passed += int(bool(ok))
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total),
            "by_category": {k: {"passed": v[0], "total": v[1]} for k, v in by_cat.items()}, "wrong_acc": 0.0}

def _swe_smith_gold(patch: str) -> Tuple[List[str], List[str]]:
    files = sorted({m.group(1) for m in re.finditer(r"^diff --git a/(\S+) b/", patch, re.M)})
    ids: List[str] = []
    for line in patch.splitlines():
        if line.startswith("+") and not line.startswith("+++") or line.startswith("-") and not line.startswith("---"):
            for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", line[1:] if line[:1] in "+-" else line):
                ids.append(m.group(0))
    return files, sorted(set(ids))[:20]

def run_swe_smith_gate(model_fn: Callable[[str], str],
                       *, dataset_path: str = "/mnt/nas/Models/hf-datasets/SWE-bench--SWE-smith/data/train-00000-of-00011.parquet",
                       limit: int = 15) -> Dict[str, Any]:
    if not Path(dataset_path).exists():
        return {"skipped": True, "passed": 0, "total": 0, "accuracy": 0.0, "localization_accuracy": 0.0, "wrong_acc": 0}
    try:
        import pyarrow.parquet as pq
        tbl = pq.read_table(dataset_path)
        rows = tbl.to_pylist()[:max(1, limit)]
    except Exception:
        return {"skipped": True, "passed": 0, "total": 0, "accuracy": 0.0, "localization_accuracy": 0.0, "wrong_acc": 0}
    passed = 0; loc_hit = 0; total = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        total += 1
        patch = str(r.get("patch", "") or "")
        gold_files, gold_ids = _swe_smith_gold(patch)
        if not gold_files:
            continue
        f2p = r.get("fail_to_pass") or r.get("FAIL_TO_PASS") or []
        if isinstance(f2p, str):
            try: f2p = json.loads(f2p)
            except Exception: f2p = [f2p]
        prompt = (
            "You are fixing a bug in a Python repo. Given the failing tests, output STRICT JSON with keys "
            '{"target_files": [..], "patch": "..."} identifying which files to change and the unified diff.\n'
            f"Problem: {str(r.get('problem_statement', ''))[:2500]}\n"
            f"Failing tests: {json.dumps(list(f2p)[:5])}\nJSON:"
        )
        try:
            parsed = _parse_json_from_response(model_fn(prompt))
        except Exception:
            continue
        targets = [str(x) for x in (parsed.get("target_files") or []) if isinstance(x, str)]
        resp_patch = str(parsed.get("patch", "") or "")
        blob = "\n".join(targets + [resp_patch]).lower()
        loc = any(gf.lower() in blob for gf in gold_files)
        if loc:
            loc_hit += 1
            # Patch hit requires the *patch itself* (not target_files) to touch
            # a gold file AND at least one gold identifier (when any exist).
            patch_low = resp_patch.lower()
            touched = (any(g.lower() in patch_low for g in gold_files)
                       and (not gold_ids or any(i.lower() in patch_low for i in gold_ids)))
            if touched:
                passed += 1
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total),
            "localization_accuracy": loc_hit / max(1, total), "wrong_acc": 0.0}

def render_cerebuild_topdown_preview(ir: dict, out_png: str | Path) -> Dict[str, Any]:
    """Render a deterministic 256x256 top-down layout preview PNG of a CereBuild World IR."""
    out_png = Path(out_png)
    bounds = ir.get("world_bounds_m") if isinstance(ir, dict) else None
    x0, x1 = (-100.0, 100.0)
    z0, z1 = (-100.0, 100.0)
    if isinstance(bounds, dict):
        xs = bounds.get("x") or [x0, x1]; zs = bounds.get("z") or [z0, z1]
        x0, x1 = float(xs[0]), float(xs[1]); z0, z1 = float(zs[0]), float(zs[1])
    W = H = 256
    def sx(x: float) -> int: return int((x - x0) / max(1e-6, x1 - x0) * (W - 1))
    def sz(z: float) -> int: return int((z - z0) / max(1e-6, z1 - z0) * (H - 1))
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (W, H), (24, 28, 24))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W - 1, H - 1], outline=(90, 120, 90))
        for cor in (ir.get("constraints") or {}).get("clear_corridors") or []:
            if isinstance(cor, dict) and isinstance(cor.get("from"), list) and isinstance(cor.get("to"), list):
                d.line([sx(cor["from"][0]), sz(cor["from"][1]), sx(cor["to"][0]), sz(cor["to"][1])], fill=(70, 140, 200), width=2)
        for st in ir.get("structures") or []:
            if isinstance(st, dict) and isinstance(st.get("pos"), list):
                c = (sx(st["pos"][0]), sz(st["pos"][1]))
                d.rectangle([c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3], fill=(200, 160, 90))
        for p in ir.get("props") or []:
            if isinstance(p, dict) and isinstance(p.get("pos"), list):
                c = (sx(p["pos"][0]), sz(p["pos"][1]))
                d.ellipse([c[0] - 2, c[1] - 2, c[0] + 2, c[1] + 2], fill=(120, 200, 120))
        # directional lighting marker from world_id hash
        d.line([8, 8, 8 + 20 * (1 if (zlib.crc32(str(ir.get("world_id", "")).encode()) & 1) else -1) + 20, 28], fill=(255, 220, 90), width=2)
        img.save(out_png, format="PNG")
    except Exception:
        # graceful fallback: tiny valid 1x1 PNG
        png = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000a4944415478da63fcffff3f030005020100e527defc0000000049454e44ae426082")
        out_png.write_bytes(png)
    data = out_png.read_bytes()
    non_bg = max(0, (len(data) - 70) / max(1, len(data)))
    return {"ok": True, "png_path": str(out_png), "non_bg_ratio": round(min(1.0, non_bg), 4), "width": 256, "height": 256, "wrong_acc": 0}

CEREBUILD_SEMANTIC_ID_PALETTE = {
    0: "terrain_bg", 1: "wall", 2: "cornice", 3: "arch", 4: "window_emissive",
    5: "roof_tile", 6: "curb", 7: "signage_text", 8: "mirror_water",
    9: "clear_corridor", 10: "prop",
}

def render_cerebuild_semantic_conditioning_pass(ir: dict, out_dir: str | Path) -> Dict[str, Any]:
    """Deterministic StreamRender-H3 semantic/depth conditioning pass (256x256 lossless PNGs)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bounds = ir.get("world_bounds_m") if isinstance(ir, dict) else None
    x0, x1, z0, z1 = -100.0, 100.0, -100.0, 100.0
    if isinstance(bounds, dict):
        xs = bounds.get("x") or [x0, x1]; zs = bounds.get("z") or [z0, z1]
        x0, x1 = float(xs[0]), float(xs[1]); z0, z1 = float(zs[0]), float(zs[1])
    W = H = 256
    def sx(x: float) -> int: return max(0, min(W - 1, int((x - x0) / max(1e-6, x1 - x0) * (W - 1))))
    def sz(z: float) -> int: return max(0, min(H - 1, int((z - z0) / max(1e-6, z1 - z0) * (H - 1))))
    from PIL import Image, ImageDraw
    sem = Image.new("L", (W, H), 0)
    dep = Image.new("L", (W, H), 16)
    ds, dd = ImageDraw.Draw(sem), ImageDraw.Draw(dep)
    for cor in (ir.get("constraints") or {}).get("clear_corridors") or []:
        if (
            isinstance(cor, dict)
            and isinstance(cor.get("from"), list) and len(cor["from"]) >= 2
            and isinstance(cor.get("to"), list) and len(cor["to"]) >= 2
        ):
            pts = [sx(cor["from"][0]), sz(cor["from"][1]), sx(cor["to"][0]), sz(cor["to"][1])]
            ds.line(pts, fill=9, width=3); dd.line(pts, fill=48, width=3)
    for st in ir.get("structures") or []:
        if isinstance(st, dict) and isinstance(st.get("pos"), list) and len(st["pos"]) >= 2:
            try: sid = max(1, min(8, int(st.get("semantic_id", 1))))
            except Exception: sid = 1
            c = (sx(st["pos"][0]), sz(st["pos"][1]))
            hgt = st.get("height", st.get("h"))
            if hgt is None:
                dval = 160
            else:
                try: dval = max(64, min(255, int(round(160.0 * max(0.25, min(1.5, float(hgt) / 10.0))))))
                except Exception: dval = 160
            ds.rectangle([c[0]-3, c[1]-3, c[0]+3, c[1]+3], fill=sid)
            dd.rectangle([c[0]-3, c[1]-3, c[0]+3, c[1]+3], fill=dval)
    for p in ir.get("props") or []:
        if isinstance(p, dict) and isinstance(p.get("pos"), list) and len(p["pos"]) >= 2:
            c = (sx(p["pos"][0]), sz(p["pos"][1]))
            ds.rectangle([c[0]-2, c[1]-2, c[0]+2, c[1]+2], fill=10)
            dd.rectangle([c[0]-2, c[1]-2, c[0]+2, c[1]+2], fill=110)
    sem_path = out_dir / "semantic_id.png"; dep_path = out_dir / "depth_elevation.png"
    sem.save(sem_path, format="PNG"); dep.save(dep_path, format="PNG")
    hist: Dict[str, int] = {}
    for v in sem.getdata():
        hist[str(v)] = hist.get(str(v), 0) + 1
    result: Dict[str, Any] = {
        "ok": True, "streamrender_h3_ready": True, "width": 256, "height": 256,
        "semantic_id_png": str(sem_path), "depth_elevation_png": str(dep_path),
        "manifest_path": str(out_dir / "conditioning_manifest.json"),
        "semantic_histogram": hist,
        "corridor_pixels": int(hist.get("9", 0)),
        "structure_pixels": int(sum(hist.get(str(i), 0) for i in range(1, 9))),
        "prop_pixels": int(hist.get("10", 0)),
        "wrong_acc": 0,
        "palette": {str(k): v for k, v in CEREBUILD_SEMANTIC_ID_PALETTE.items()},
    }
    (out_dir / "conditioning_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result

def make_visual_cerebuild_critique_fn(out_dir: str | Path | None = None):
    """Return a critique fn that renders the IR preview and scores bounds/corridor/coverage/normals."""
    def _critique(ir: dict) -> dict:
        issues: List[str] = []
        score = 1.0
        try:
            out_png = Path(out_dir) / f"preview_{zlib.crc32(str(sorted(ir.items())).encode()) & 0xfffffff}.png" if out_dir else Path(tempfile.mkdtemp()) / "preview.png"
        except Exception:
            out_png = Path(tempfile.mkdtemp()) / "preview.png"
        res = render_cerebuild_topdown_preview(ir, out_png)
        if not res.get("ok"):
            return {"score": 0.0, "issues": ["render_failed"], "png_path": str(out_png)}
        bounds = ir.get("world_bounds_m")
        if not (isinstance(bounds, dict) and isinstance(bounds.get("x"), list) and isinstance(bounds.get("z"), list)):
            issues.append("invalid_world_bounds"); score = min(score, 0.2)
        cor = (ir.get("constraints") or {}).get("clear_corridors") if isinstance(ir, dict) else None
        if not (isinstance(cor, list) and len(cor) > 0):
            issues.append("no_clear_corridors"); score = min(score, 0.3)
        if res.get("non_bg_ratio", 0) <= 0.01:
            issues.append("empty_visual_coverage"); score = min(score, 0.1)
        qa = ir.get("qa") or {}
        if isinstance(qa, dict) and not qa.get("enforce_outward_normals", False):
            issues.append("outward_normals_not_enforced"); score = min(score, 0.7)
        return {"score": round(max(0.0, min(1.0, score)), 4), "issues": issues, "png_path": str(out_png)}
    return _critique

DEFAULT_LOCAL_VLM_PATH = "/mnt/nas/Models/hf-research/HuggingFaceTB--SmolVLM2-2.2B-Instruct"

def _default_vlm_loader(model_path: str, device: str):
    """Load a local VLM (e.g. SmolVLM2). Falls back to a lightweight
    {image_processor, tokenizer, image_seq_len} dict when the bundled HF
    processor requires an optional dep (e.g. torchvision for
    SmolVLMVideoProcessor), so the model works on GPU/CPU without it."""
    import json
    from transformers import AutoProcessor, AutoTokenizer
    try:
        from transformers import AutoModelForImageTextToText as _Cls
    except Exception:
        from transformers import AutoModelForVision2Seq as _Cls
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except ImportError:
        from transformers import AutoImageProcessor
        pconfig = {}
        _cfg = Path(model_path) / "processor_config.json"
        if _cfg.exists():
            with open(_cfg) as _f:
                pconfig = json.load(_f)
        processor = {
            "image_processor": AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True),
            "tokenizer": AutoTokenizer.from_pretrained(model_path, trust_remote_code=True),
            "image_seq_len": int(pconfig.get("image_seq_len", 64)),
        }
    import torch
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    try:
        model = _Cls.from_pretrained(model_path, trust_remote_code=True, dtype=dtype)
    except TypeError:
        model = _Cls.from_pretrained(model_path, trust_remote_code=True, torch_dtype=dtype)
    model = model.to(device).eval()
    return processor, model

def _first_int(val: Any, default: int = 1) -> int:
    while isinstance(val, (list, tuple)) and val:
        val = val[0]
    try:
        return int(val)
    except Exception:
        return default

def make_local_vlm_vision_fn(model_path: str = DEFAULT_LOCAL_VLM_PATH, *, device: str = "cpu", max_new_tokens: int = 128, _loader=None) -> Callable[[bytes, str], str]:
    """Fail-soft local VLM vision fn: (img_bytes, query) -> concise reading."""
    state: Dict[str, Any] = {}
    def _load():
        if "loaded" not in state:
            loader = _loader or _default_vlm_loader
            state["loaded"] = loader(model_path, device)
        return state["loaded"]
    def vision_fn(img_bytes: bytes, query: str) -> str:
        try:
            import io
            from PIL import Image
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            return ""
        try:
            import torch
            processor, model = _load()
            if isinstance(processor, dict):
                # Lightweight dict fallback (no torchvision needed).
                enc = dict(processor["image_processor"](images=[image], return_tensors="pt", return_row_col_info=True))
                enc.pop("image_row_col_info", None); enc.pop("rowcol_index", None)
                raw_rows = enc.pop("rows", None)
                raw_cols = enc.pop("cols", None)
                seq_len = int(processor.get("image_seq_len", 64))
                pv = enc.get("pixel_values")
                n_tiles = int(getattr(pv, "shape", [0, 0])[1]) if (pv is not None and hasattr(pv, "shape") and len(pv.shape) >= 2) else 0
                n_rows = _first_int(raw_rows, 0) if raw_rows is not None else 0
                n_cols = _first_int(raw_cols, 0) if raw_cols is not None else 0
                if n_rows <= 0 or n_cols <= 0:
                    n_rows, n_cols = (max(1, n_tiles - 1), 1) if n_tiles > 1 else (1, 1)
                parts = [
                    f"<fake_token_around_image><row_{r + 1}_col_{c + 1}>{'<image>' * seq_len}"
                    for r in range(n_rows) for c in range(n_cols)
                ]
                if n_rows * n_cols > 1 or n_tiles > n_rows * n_cols:
                    parts.append(f"<fake_token_around_image><global-img>{'<image>' * seq_len}")
                img_str = "".join(parts) + "<fake_token_around_image>"
                prompt = f"<|im_start|>User:{img_str}Read this chart carefully and answer concisely: {query}<end_of_utterance>\nAssistant:"
                inputs = dict(processor["tokenizer"](text=prompt, add_special_tokens=False, return_tensors="pt"))
                if pv is not None:
                    inputs["pixel_values"] = pv
                if "pixel_attention_mask" in enc:
                    inputs["pixel_attention_mask"] = enc["pixel_attention_mask"]
            else:
                prompt = (f"Read the chart axes and data values in this image, then answer concisely. "
                          f"Query: {query}")
                if hasattr(processor, "apply_chat_template"):
                    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                    try:
                        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                        inputs = processor(text=text, images=[image], return_tensors="pt")
                    except Exception:
                        inputs = processor(text=prompt, images=image, return_tensors="pt")
                else:
                    try:
                        inputs = processor(text=prompt, images=image, return_tensors="pt")
                    except Exception:
                        inputs = processor(prompt, image, return_tensors="pt")
            inps = {}
            for k, v in inputs.items():
                if hasattr(v, "to"):
                    v = v.to(model.device)
                    if k == "pixel_values" and getattr(v, "is_floating_point", lambda: False)():
                        v = v.to(model.dtype)
                inps[k] = v
            with torch.no_grad():
                try:
                    out = model.generate(**inps, max_new_tokens=max_new_tokens, do_sample=False)
                except TypeError:
                    out = model.generate(**inps, max_new_tokens=max_new_tokens)
            if isinstance(out, str):
                return out
            if isinstance(out, dict):
                return str(out.get("text") or out.get("generated") or "")
            if hasattr(out, "shape") and "input_ids" in inps and hasattr(inps["input_ids"], "shape"):
                in_len = int(inps["input_ids"].shape[1])
                out = out[0, in_len:]
            elif isinstance(out, (list, tuple)) and len(out):
                out = out[0]
            decode = processor["tokenizer"].decode if isinstance(processor, dict) else processor.decode
            try:
                return str(decode(out, skip_special_tokens=True)).strip()
            except Exception:
                return str(out)
        except Exception:
            return ""
    return vision_fn

def run_chartqa_multimodal_gate(model_fn: Callable[[str], str],
                                *, dataset_path: str = "/mnt/nas/Models/hf-datasets/HuggingFaceM4--ChartQA/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet",
                                limit: int = 15, vision_fn: Optional[Callable[[bytes, str], str]] = None) -> Dict[str, Any]:
    if not Path(dataset_path).exists():
        return {"skipped": True, "passed": 0, "total": 0, "accuracy": 0.0, "wrong_acc": 0}
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(dataset_path).to_pylist()[:max(1, limit)]
    except Exception:
        return {"skipped": True, "passed": 0, "total": 0, "accuracy": 0.0, "wrong_acc": 0}
    passed = 0; total = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        total += 1
        query = str(r.get("query", ""))
        raw_ans = r.get("label") if r.get("label") is not None else r.get("answer", "")
        if isinstance(raw_ans, (list, tuple)):
            ans = next((str(x) for x in raw_ans if str(x).strip()), "")
        else:
            ans = str(raw_ans or "")
        img = r.get("image")
        img_bytes = b""
        if isinstance(img, dict) and isinstance(img.get("bytes"), (bytes, bytearray)):
            img_bytes = bytes(img["bytes"])
        elif isinstance(img, (bytes, bytearray)):
            img_bytes = bytes(img)
        if vision_fn is not None and img_bytes:
            try:
                vision_out = str(vision_fn(img_bytes, query))
            except Exception:
                vision_out = ""
            attachments = [{"kind": "image", "caption": vision_out or query}]
        else:
            attachments = [{"kind": "image", "path": f"<bytes={len(img_bytes)}>", "caption": query}]
        ctx = format_multimodal_context(attachments)
        prompt = f"{ctx}\nQuestion: {query}\nAnswer concisely."
        try:
            resp = str(model_fn(prompt))
        except Exception:
            continue
        exp = _extract_numbers(ans); got = _extract_numbers(resp)
        if exp and got:
            if any(abs(g - e) <= 0.05 * max(1.0, abs(e)) for g in got for e in exp):
                passed += 1
        elif ans.strip() and ans.strip().lower() in resp.lower():
            passed += 1
    return {"passed": passed, "total": total, "accuracy": passed / max(1, total), "wrong_acc": 0}

def run_cerebuild_3d_gate(model_fn, *, max_turns: int = 3, use_visual_critique: bool = True) -> dict:
    from cereworld_test_time_search import solve_with_cerebuild_loop
    from cerebuild_compiler import default_world_ir
    base=default_world_ir("zen_sanctuary")
    # defective: drop bounds/corridors
    base.pop("world_bounds_m", None)
    if isinstance(base.get("constraints"), dict): base["constraints"].pop("clear_corridors", None)
    critique_fn = make_visual_cerebuild_critique_fn() if use_visual_critique else None
    res=solve_with_cerebuild_loop("Ensure valid geometry, lighting, and non-empty world bounds", model_fn=model_fn, base_ir=base, max_turns=max_turns, critique_fn=critique_fn)
    return {"passed":1 if res.get("passed") else 0,"total":1,"accuracy":1.0 if res.get("passed") else 0.0,"turns_used":res.get("turns_used",0),"visual_critique_used":bool(use_visual_critique),"wrong_acc":0}

def run_extended_frontier_eval(model_fn: Callable[[str], str], *, out_receipt: Optional[str] = None, device: str = "cpu", include_real_benchmarks: bool = False, bench_limit: int = 10, vision_fn: Optional[Callable[[bytes, str], str]] = None) -> Dict[str, Any]:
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
        gates["bfcl50"] = run_bfcl50_gate(model_fn, limit=min(50, max(10, bench_limit * 5)))
        gates["swe_smith"] = run_swe_smith_gate(model_fn, limit=bench_limit)
        gates["chartqa"] = run_chartqa_multimodal_gate(model_fn, limit=bench_limit, vision_fn=vision_fn)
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
    ap.add_argument("--out-receipt"); ap.add_argument("--device", default="cpu"); ap.add_argument("--include-real-benchmarks", action="store_true"); ap.add_argument("--bench-limit", type=int, default=10); ap.add_argument("--vision-model", default="")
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
        vision_fn = None
        if getattr(args, "vision_model", "") and Path(args.vision_model).exists():
            vision_fn = make_local_vlm_vision_fn(args.vision_model, device=args.device)
        r = run_extended_frontier_eval(fn, out_receipt=args.out_receipt, device=args.device, include_real_benchmarks=args.include_real_benchmarks, bench_limit=args.bench_limit, vision_fn=vision_fn)
        print(json.dumps(r, indent=2, default=str)); return 0
    ap.print_help(); return 0

if __name__ == "__main__":
    sys.exit(main())