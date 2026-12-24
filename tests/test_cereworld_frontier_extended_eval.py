# tests/test_cereworld_frontier_extended_eval.py
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "omniworld"))
import pytest
from cereworld_layer3_metacognition import assert_device_safe
from cereworld_frontier_extended_eval import (
    run_multifile_repo_gate, run_long_context_multihop_gate,
    run_tool_use_bfcl_gate, run_soft_elo_and_multimodal_gate,
    run_extended_frontier_eval, _parse_json_from_response, _safe_write_file
)

def test_parse_json_fenced():
    assert _parse_json_from_response('```json\n{"a":1}\n```') == {"a": 1}

def test_safe_write_traversal():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        assert not _safe_write_file(Path(td), "../evil.txt", "x")
        assert _safe_write_file(Path(td), "ok.txt", "y")
        assert (Path(td) / "ok.txt").read_text() == "y"

def test_gate1_stub():
    r = run_multifile_repo_gate(lambda p: '{"pkg/formatter.py": "from .math_ops import clamp\\ndef fmt(v):\\n    return clamp(v, 0, 100)\\n"}')
    assert r["total"] == 1 and r["passed"] == 1 and r["wrong_acc"] == 0.0

def test_gate2():
    r = run_long_context_multihop_gate(lambda p: "500000")
    assert r["passed"] >= 1 and r["wrong_acc"] == 0.0

def test_gate3():
    r = run_tool_use_bfcl_gate(lambda p: "ABSTAIN")
    assert r["total"] == 4 and r["wrong_acc"] == 0.0

def test_gate4():
    r = run_soft_elo_and_multimodal_gate(lambda p: "A wins")
    assert r["soft_win_rate"] <= 1.0 and r["wrong_acc"] == 0.0

def test_composite():
    r = run_extended_frontier_eval(lambda p: "ok")
    assert r["wrong_acc"] == 0.0 and 0.0 <= r["composite_score"] <= 1.0

def test_selftest_cli():
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).parent.parent / "tools" / "omniworld" / "cereworld_frontier_extended_eval.py"), "--self-test"], capture_output=True, text=True)
    assert r.returncode == 0
def test_gate1_unpatched_fails():
    r = run_multifile_repo_gate(lambda p: "{}")
    assert r["total"] == 1 and r["passed"] == 0

def test_safe_write_sibling_bypass():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        assert not _safe_write_file(Path(td), "../" + Path(td).name + "_evil/x.txt", "x")

def test_gate2_accepts_comma_budget():
    r = run_long_context_multihop_gate(lambda p: "The budget is $500,000 total.")
    assert r["passed"] >= 1 and r["wrong_acc"] == 0.0

def test_gate3_exact_json_tool_call():
    r = run_tool_use_bfcl_gate(lambda p: '{"tool": "calc", "args": {"a": 1, "b": 5}}')
    assert r["total"] == 4 and r["wrong_acc"] == 0.0

from cereworld_frontier_extended_eval import format_multimodal_context, run_medqa_usmle_gate, run_financebench_gate, run_cerebuild_3d_gate
import tempfile, os
def test_format_multimodal_cerebuild_and_image():
    from cerebuild_compiler import default_world_ir
    ctx=format_multimodal_context([{"kind":"cerebuild_ir","ir":default_world_ir("zen_sanctuary")},{"kind":"image","path":"x.png","caption":"hi","ocr_text":"txt","taste_score":0.9}])
    assert "cerebuild_ir" in ctx and "world_id=zen_sanctuary" in ctx and "ok=" in ctx and "defects=" in ctx
    assert "image" in ctx and "x.png" in ctx and "taste_score=0.9" in ctx
    assert format_multimodal_context(None)=="" and format_multimodal_context([])==""

def test_medqa_gate_tmp():
    with tempfile.TemporaryDirectory() as td:
        p=os.path.join(td,"m.jsonl")
        rows=[{"question":"Q1?","options":{"A":"a","B":"b","C":"c","D":"d"},"answer_idx":1},{"question":"Q2?","options":{"A":"a","B":"b","C":"c","D":"d"},"answer_idx":0}]
        open(p,"w").write("\n".join(json.dumps(r) for r in rows))
        r=run_medqa_usmle_gate(lambda prompt: "\\boxed{B}" if "Q1" in prompt else "Answer: A", dataset_path=p, limit=10)
        assert r["total"]==2 and r["passed"]==2 and r["accuracy"]==1.0
    assert run_medqa_usmle_gate(lambda p:"A", dataset_path="/nonexistent.jsonl")["skipped"] is True

def test_financebench_gate_tmp():
    with tempfile.TemporaryDirectory() as td:
        p=os.path.join(td,"f.jsonl")
        rows=[{"question":"Revenue?","evidence_text":"SEC filing revenue $1577.00","answer":"$1577.00"},{"question":"Profitable?","evidence_text":"yes","answer":"yes"}]
        open(p,"w").write("\n".join(json.dumps(r) for r in rows))
        r=run_financebench_gate(lambda prompt: "$1,577" if "Revenue" in prompt else "Yes", dataset_path=p, limit=10)
        assert r["total"]==2 and r["passed"]==2
    assert run_financebench_gate(lambda p:"1", dataset_path="/nonexistent.jsonl")["skipped"] is True

def test_financebench_gate_nested_evidence():
    with tempfile.TemporaryDirectory() as td:
        p=os.path.join(td,"f.jsonl")
        rows=[{"question":"Revenue?","evidence":[{"evidence_text":"SEC filing revenue $1577.00"},{"evidence_text":" (nested)"}],"answer":"$1577.00"}]
        open(p,"w").write("\n".join(json.dumps(r) for r in rows))
        seen=[]
        def mock(prompt):
            seen.append(prompt)
            return "$1,577" if "Revenue" in prompt else "?"
        r=run_financebench_gate(mock, dataset_path=p, limit=10)
        assert r["total"]==1 and r["passed"]==1
        assert "SEC filing revenue $1577.00" in seen[0] and "(nested)" in seen[0]

def test_cerebuild_3d_gate_mock():
    from cerebuild_compiler import default_world_ir
    def mock(prompt):
        return "```json\n"+json.dumps(default_world_ir("zen_sanctuary"))+"\n```"
    r=run_cerebuild_3d_gate(mock, max_turns=3)
    assert r["total"]==1 and r["passed"]==1 and r["accuracy"]==1.0 and r["turns_used"]>=1

def test_judge_position_debiased():
    calls=[]
    def judge(a,b):
        calls.append((a,b))
        # always prefer first arg (position bias) -> debiased should give 0 wins for model (a is model, b baseline)
        return "A"
    r=run_soft_elo_and_multimodal_gate(lambda p: "model answer "*20, baseline_fn=lambda p: "base", judge_fn=judge)
    assert len(calls)>=8  # 2 per prompt x4
    assert r["soft_win_rate"]==0.0
