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

from cereworld_frontier_extended_eval import (
    run_bfcl50_gate, _bfcl50_tasks, _swe_smith_gold, run_swe_smith_gate,
    render_cerebuild_topdown_preview, make_visual_cerebuild_critique_fn,
    run_chartqa_multimodal_gate,
)

def test_bfcl50_gate_all_categories():
    tasks = _bfcl50_tasks()
    assert len(tasks) == 50
    def respond(p):
        # abstain always
        return '{"action": "ABSTAIN"}'
    r = run_bfcl50_gate(respond)
    assert r["total"] == 50 and r["wrong_acc"] == 0.0
    assert set(r["by_category"]) == {"single_call","nested_call","parallel_calls","abstain_missing_param","abstain_out_of_scope"}
    # perfect on abstain categories
    assert r["by_category"]["abstain_missing_param"]["passed"] == 10
    assert r["by_category"]["abstain_out_of_scope"]["passed"] == 10
    assert r["passed"] >= 20

def test_bfcl50_gate_strict_correct_tool():
    tasks = _bfcl50_tasks()
    def respond(p):
        return '{"tool": "add", "args": {"a": 3, "b": 4}}'
    r = run_bfcl50_gate(respond)
    assert r["by_category"]["single_call"]["passed"] >= 1
    assert r["wrong_acc"] == 0.0

def test_swe_smith_gold():
    patch = "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@\n-def old():\n+def new_fn():\n+    return 1\n"
    files, ids = _swe_smith_gold(patch)
    assert files == ["foo.py"] and "new_fn" in ids

def test_swe_smith_gate_skipped():
    r = run_swe_smith_gate(lambda p: "{}", dataset_path="/nonexistent.parquet")
    assert r["skipped"] is True and r["wrong_acc"] == 0.0

def test_cerebuild_preview_and_critique(tmp_path):
    from cerebuild_compiler import default_world_ir
    ir = default_world_ir("zen_sanctuary")
    out = tmp_path / "p.png"
    res = render_cerebuild_topdown_preview(ir, out)
    assert res["ok"] and out.exists() and res["width"] == 256 and res["wrong_acc"] == 0
    fn = make_visual_cerebuild_critique_fn(out_dir=str(tmp_path))
    score = fn(ir)
    assert 0.0 <= score["score"] <= 1.0 and isinstance(score["issues"], list) and "png_path" in score

def test_bfcl50_parallel_prompts_include_args():
    for t in _bfcl50_tasks():
        if t["category"] == "parallel_calls":
            for c in t["calls"]:
                assert c["tool"] in t["prompt"] and str(c["args"]) in t["prompt"] or __import__("json").dumps(c["args"], sort_keys=True) in t["prompt"]

def test_swe_smith_patch_requires_identifier(tmp_path, monkeypatch):
    import sys, types, json as _json
    gold = "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@\n-def old():\n+def new_fn():\n+    return 1\n"
    rows = [{"patch": gold, "problem_statement": "fix", "fail_to_pass": ["t1"]}]
    fake = types.ModuleType("pyarrow"); pq = types.ModuleType("pyarrow.parquet")
    pq.read_table = lambda p: types.SimpleNamespace(to_pylist=lambda: rows)
    fake.parquet = pq; monkeypatch.setitem(sys.modules, "pyarrow", fake); monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    p = tmp_path / "d.parquet"; p.write_bytes(b"x")
    # localization only (patch lacks gold identifier) -> loc hit, no pass
    r = run_swe_smith_gate(lambda pr: _json.dumps({"target_files": ["foo.py"], "patch": "diff --git a/foo.py b/foo.py\n+unrelated"}), dataset_path=str(p))
    assert r["localization_accuracy"] == 1.0 and r["passed"] == 0 and r["wrong_acc"] == 0.0
    # patch touches gold file + identifier -> pass
    r = run_swe_smith_gate(lambda pr: _json.dumps({"target_files": ["foo.py"], "patch": "diff --git a/foo.py b/foo.py\n+def new_fn():"}), dataset_path=str(p))
    assert r["passed"] == 1 and r["accuracy"] == 1.0

def test_chartqa_gate_skipped():
    r = run_chartqa_multimodal_gate(lambda p: "0", dataset_path="/nonexistent.parquet")
    assert r["skipped"] is True and r["wrong_acc"] == 0.0

def test_make_local_vlm_vision_fn_stub_loader():
    import io
    from cereworld_frontier_extended_eval import make_local_vlm_vision_fn, DEFAULT_LOCAL_VLM_PATH
    assert DEFAULT_LOCAL_VLM_PATH.endswith("SmolVLM2-2.2B-Instruct")
    calls = []
    class _Proc:
        def __call__(self, text=None, images=None, **kw):
            calls.append((text, images))
            return {"prompt": text}
        def decode(self, out, skip_special_tokens=True):
            return "stub reading: 42"
    class _Model:
        def generate(self, **inputs):
            return ["generated"]
    def _loader(path, device):
        calls.append(("loader", path, device))
        return _Proc(), _Model()
    fn = make_local_vlm_vision_fn("/fake/model", device="cpu", _loader=_loader)
    # Build a valid PNG without requiring PIL at import time in test collection:
    # use a 1x1 PNG via zlib/struct if PIL unavailable, else PIL.
    try:
        from PIL import Image
        buf = io.BytesIO(); Image.new("RGB", (2, 2), "white").save(buf, format="PNG"); png = buf.getvalue()
    except Exception:
        import struct, zlib
        def _chunk(t, d):
            c = struct.pack(">I", len(d)) + t + d; return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        raw = b"\x00" + b"\xff\xff\xff" * 2
        png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    assert fn(png, "What is the value?") == "stub reading: 42"
    assert any(c[0] == "loader" for c in calls)
    assert fn(b"not-a-png", "q") == ""

def test_make_local_vlm_vision_fn_dict_processor_fallback():
    """The lightweight dict-processor fallback (no torchvision) encodes the
    image via its image_processor and builds the SmolVLM2 tiled prompt."""
    import io, types
    from cereworld_frontier_extended_eval import make_local_vlm_vision_fn

    class _ImgProc:
        def __call__(self, images=None, return_tensors=None, return_row_col_info=False, **kw):
            return {"pixel_values": [[1.0, 2.0]], "rows": 1, "cols": 1, "rowcol_index": 0}
    class _Tok:
        def __call__(self, text=None, add_special_tokens=False, return_tensors=None, **kw):
            self.last_text = text
            return {"input_ids": [[1, 2, 3]]}
        def decode(self, ids, skip_special_tokens=True):
            return "the total is 42"
    class _Model:
        device = "cpu"
        dtype = float
        def generate(self, **inps):
            return [[40, 41]]  # generated token ids appended to input
    proc = {"image_processor": _ImgProc(), "tokenizer": _Tok(), "image_seq_len": 4}
    fn = make_local_vlm_vision_fn("/fake/model", device="cpu", _loader=lambda p, d: (proc, _Model()))
    try:
        from PIL import Image
        buf = io.BytesIO(); Image.new("RGB", (2, 2), "white").save(buf, format="PNG"); png = buf.getvalue()
    except Exception:
        import struct, zlib
        def _chunk(t, d):
            c = struct.pack(">I", len(d)) + t + d; return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        raw = b"\x00" + b"\xff\xff\xff" * 2
        png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0))
               + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b""))
    assert fn(png, "what is the total?") == "the total is 42"
    txt = proc["tokenizer"].last_text
    assert "<|im_start|>User:" in txt
    assert "<fake_token_around_image><row_1_col_1><image><image><image><image><fake_token_around_image>" in txt
    assert "< image>" not in txt and "< |im_start|>" not in txt

def test_chartqa_gate_reads_label_list(tmp_path, monkeypatch):
    import sys, types
    rows = [{"query": "How many items?", "label": ["14"], "image": {"bytes": b""}}]
    fake = types.ModuleType("pyarrow"); pq = types.ModuleType("pyarrow.parquet")
    pq.read_table = lambda p: types.SimpleNamespace(to_pylist=lambda: rows)
    fake.parquet = pq; monkeypatch.setitem(sys.modules, "pyarrow", fake); monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    p = tmp_path / "cqa.parquet"; p.write_bytes(b"x")
    r = run_chartqa_multimodal_gate(lambda pr: "14", dataset_path=str(p), limit=5)
    assert r["passed"] == 1 and r["accuracy"] == 1.0 and r["wrong_acc"] == 0
