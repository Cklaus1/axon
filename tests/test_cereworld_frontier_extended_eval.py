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
