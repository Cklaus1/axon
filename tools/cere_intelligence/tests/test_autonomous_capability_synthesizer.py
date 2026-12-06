#!/usr/bin/env python3
"""Unit & integration tests for Keystone #1: Autonomous Capability Synthesizer.

Strictly ``tmp_path``-isolated — never writes to ``/mnt/nas/Models``, never touches
prod GPU 1 (``:18307``), and never mutates ``/var/lib/axon-forge/telemetry``.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from tools.cere_intelligence import autonomous_capability_synthesizer as acs


# ---------------------------------------------------------------------------
# 1. Static AST Safety Sandbox Scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "snippet", "expected_fragment"),
    [
        ("os_system", "import os\ndef f():\n    return os.system('echo hi')\n", "forbidden_import:os"),
        ("subprocess", "import subprocess\ndef f():\n    return subprocess.run(['ls'])\n", "forbidden_import:subprocess"),
        ("socket", "import socket\ndef f():\n    return socket.socket()\n", "forbidden_import:socket"),
        ("urllib", "import urllib.request\ndef f():\n    return urllib.request.urlopen('http://x')\n", "forbidden_import:urllib.request"),
        ("open_write", "def f():\n    return open('/tmp/x', 'w')\n", "forbidden_open_write"),
        ("eval_call", "def f(x):\n    return eval(x)\n", "forbidden_call:eval"),
        ("exec_call", "def f(x):\n    exec(x)\n", "forbidden_call:exec"),
        ("dunder_import", "def f():\n    return __import__('os')\n", "forbidden_call:__import__"),
        ("dunder_escape", "def f():\n    return ().__class__.__mro__\n", "forbidden_dunder_attr:__class__"),
    ],
)
def test_ast_safety_gate_blocks_dangerous_constructs(
    label: str,
    snippet: str,
    expected_fragment: str,
) -> None:
    report = acs.scan_ast_safety(snippet)
    assert report.safe is False, f"{label} should have been blocked"
    assert any(expected_fragment in v for v in report.violations), (
        f"Expected {expected_fragment!r} in {report.violations!r}"
    )


def test_ast_safety_gate_allows_pure_algorithmic_stdlib() -> None:
    src = (
        "from collections import deque\n"
        "import math\n"
        "def safe_fn(xs):\n"
        "    q = deque(xs)\n"
        "    return math.isfinite(sum(q))\n"
    )
    report = acs.scan_ast_safety(src)
    assert report.safe is True
    assert report.violations == []
    assert "safe_fn" in report.defined_functions


# ---------------------------------------------------------------------------
# 2. Failure Clustering (Real Schema Parsing + Graceful Missing Artifacts)
# ---------------------------------------------------------------------------


def test_cluster_recurring_failures_parses_artifacts_and_handles_missing(tmp_path: Path) -> None:
    # Missing files must gracefully succeed with canonical prioritized frontier blind spots
    clusters_empty = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "missing_ablation.json",
        multiturn_path=tmp_path / "missing_mt.json",
        nas_dir=tmp_path / "missing_nas",
    )
    assert len(clusters_empty) == 4
    assert {c.cluster_id for c in clusters_empty} == set(acs.PRIORITY_CLUSTER_ORDER)

    # Now write synthetic real-format artifacts and verify failure counts & priority boosts
    ablation_file = tmp_path / "five_arm_ablation_results.json"
    ablation_file.write_text(
        json.dumps(
            {
                "arms": {
                    "arm0_base_inkling": {
                        "task_results": [
                            {"task_id": "gold_fm_01", "track": "formal_invariants_and_smt_logic", "passed": False, "skipped": False},
                            {"task_id": "gold_sys_01", "track": "concurrency_and_systems_protocols", "passed": False, "skipped": False},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mt_file = tmp_path / "multiturn_debug_summary.json"
    mt_file.write_text(
        json.dumps(
            {
                "per_task_results": [
                    {"task_id": "mtdbg_py_10_concurrency_wait_for_deadlock", "passed": False, "turns_used": 3},
                ]
            }
        ),
        encoding="utf-8",
    )
    meta_dir = tmp_path / "nas" / "meta_knowledge"
    meta_dir.mkdir(parents=True)
    (meta_dir / "failure_antipattern_catalog.json").write_text(
        json.dumps(
            {
                "taxonomy": [
                    {"category": "integer_overflow_bounds", "count": 6, "weighted_priority": 5.4},
                    {"category": "missing_edge_case_guard", "count": 42, "weighted_priority": 32.76},
                ]
            }
        ),
        encoding="utf-8",
    )

    clusters = acs.cluster_recurring_failures(
        ablation_path=ablation_file,
        multiturn_path=mt_file,
        nas_dir=tmp_path / "nas",
    )
    by_id = {c.cluster_id: c for c in clusters}
    assert by_id["concurrency_wait_for_deadlock"].failure_count >= 2
    assert "mtdbg_py_10_concurrency_wait_for_deadlock" in by_id["concurrency_wait_for_deadlock"].failing_task_ids
    assert by_id["formal_interval_and_smt_invariants"].failure_count >= 43
    assert by_id["overflow_checked_arithmetic_bounds"].failure_count >= 6


# ---------------------------------------------------------------------------
# 3. 4-Stage Verification Gates on Synthesized Capabilities
# ---------------------------------------------------------------------------


def test_four_stage_verification_passes_wait_for_deadlock_and_interval_bounds(tmp_path: Path) -> None:
    clusters = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "none.json",
        multiturn_path=tmp_path / "none2.json",
        nas_dir=tmp_path / "none_nas",
    )
    specs = [acs.build_capability_spec(c) for c in clusters]
    by_cid = {s.cluster_id: s for s in specs}

    for cid in ("concurrency_wait_for_deadlock", "formal_interval_and_smt_invariants"):
        spec = by_cid[cid]
        cand = acs.synthesize_capability_source(spec, mode="deterministic")
        assert cand.ast_safety.safe is True
        gate = acs.verify_synthesized_capability(cand, peer_specs=specs, fuzz_cases=25)
        assert gate.passed is True, f"{cid} failed verification: {gate.failure_reasons}"
        assert gate.gate_a_passed is True
        assert gate.gate_a_unit_passed == gate.gate_a_unit_total and gate.gate_a_unit_total >= 5
        assert gate.gate_b_passed is True
        assert gate.gate_b_fuzz_total >= 25 and gate.gate_b_fuzz_passed == gate.gate_b_fuzz_total
        assert gate.gate_c_mutant_killed is True and gate.gate_c_passed is True
        assert gate.gate_d_unseen_rate >= 0.85
        assert gate.gate_d_t7_spec_dispatch_passed is True
        assert gate.gate_d_t7_selected_tool == spec.name
        assert gate.gate_d_passed is True


def test_four_stage_verification_passes_lock_order_and_overflow_bounds(tmp_path: Path) -> None:
    clusters = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "none.json",
        multiturn_path=tmp_path / "none2.json",
        nas_dir=tmp_path / "none_nas",
    )
    specs = [acs.build_capability_spec(c) for c in clusters]
    by_cid = {s.cluster_id: s for s in specs}

    for cid in ("monotonic_lock_order_checker", "overflow_checked_arithmetic_bounds"):
        spec = by_cid[cid]
        cand = acs.synthesize_capability_source(spec, mode="deterministic")
        gate = acs.verify_synthesized_capability(cand, peer_specs=specs, fuzz_cases=25)
        assert gate.passed is True, f"{cid} failed verification: {gate.failure_reasons}"
        assert gate.gate_b_fuzz_total >= 25
        assert gate.gate_c_mutant_killed is True
        assert gate.gate_d_unseen_rate >= 0.85
        assert gate.gate_d_t7_spec_dispatch_passed is True


# ---------------------------------------------------------------------------
# 4. Fail-Closed Broken Candidate -> Falsification Ledger -> Subsequent Skip
# ---------------------------------------------------------------------------


def test_broken_candidate_fails_closed_archived_and_skipped_on_rerun(tmp_path: Path) -> None:
    out_dir = tmp_path / "synth_out"
    broken_deadlock_src = (
        "def detect_wait_for_deadlock(wait_edges=(), held_locks=None, requested_locks=None):\n"
        "    return {\n"
        "        'has_deadlock': False,\n"
        "        'safe_execution_possible': True,\n"
        "        'deadlocked_nodes': [],\n"
        "        'cycles': [],\n"
        "        'topological_order': [],\n"
        "        'wait_for_graph': {},\n"
        "    }\n"
    )

    # First run: broken candidate MUST fail closed and be recorded as FALSIFIED
    summary1 = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock", "formal_interval_and_smt_invariants"],
        custom_source_overrides={"concurrency_wait_for_deadlock": broken_deadlock_src},
    )
    assert summary1["falsified_count"] == 1
    assert summary1["verified_count"] == 1
    assert summary1["skipped_falsified_count"] == 0

    ledger_path = out_dir / "synthesis_falsification_ledger.json"
    assert ledger_path.is_file()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["total_falsified"] == 1

    deadlock_res1 = next(r for r in summary1["results"] if r["cluster_id"] == "concurrency_wait_for_deadlock")
    assert deadlock_res1["status"] == "FALSIFIED"
    sig = deadlock_res1["spec"]["signature_sha256"]
    assert sig in ledger["entries"]
    assert ledger["entries"][sig]["status"] == "FALSIFIED"
    assert ledger["entries"][sig]["failure_stage"] == "gate_a_unit_tests"

    # Second run against same out_dir: MUST skip the falsified signature_sha256!
    summary2 = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock", "formal_interval_and_smt_invariants"],
    )
    assert summary2["skipped_falsified_count"] == 1
    assert summary2["verified_count"] == 1
    deadlock_res2 = next(r for r in summary2["results"] if r["cluster_id"] == "concurrency_wait_for_deadlock")
    assert deadlock_res2["status"] == "SKIPPED_FALSIFIED"


def test_unsafe_ast_candidate_blocked_before_execution_and_falsified(tmp_path: Path) -> None:
    out_dir = tmp_path / "unsafe_out"
    malicious_src = (
        "import subprocess\n"
        "def detect_wait_for_deadlock(wait_edges=(), held_locks=None, requested_locks=None):\n"
        "    subprocess.run(['echo', 'pwned'])\n"
        "    return {}\n"
    )
    summary = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock"],
        custom_source_overrides={"concurrency_wait_for_deadlock": malicious_src},
    )
    assert summary["verified_count"] == 0
    assert summary["falsified_count"] == 1
    item = summary["results"][0]
    assert item["status"] == "FALSIFIED"
    assert item["verification"]["ast_safe"] is False
    assert item["verification"]["failure_stage"] == "static_ast_safety"
    assert not (out_dir / "synthesized_tools" / "cere_synth_concurrency_wait_for_deadlock.py").exists()


# ---------------------------------------------------------------------------
# 5. MCP Tool Schema & CapabilityAssetRecord Schema Validation
# ---------------------------------------------------------------------------


def test_emits_valid_mcp_manifest_and_capability_asset_records(tmp_path: Path) -> None:
    out_dir = tmp_path / "manifest_out"
    summary = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
    )
    assert summary["verified_count"] == 4

    mcp_path = out_dir / "synthesized_mcp_tools.json"
    mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
    assert mcp["schema"] == acs.SCHEMA_SYNTHESIZED_MCP_TOOLS
    assert mcp["protocol_version"] == "2024-11-05"
    assert mcp["tool_count"] == 4
    assert len(mcp["tools"]) == 4
    assert len(mcp["openai_tools"]) == 4
    for tool_def, oai_def in zip(mcp["tools"], mcp["openai_tools"]):
        assert tool_def["name"].startswith("cere_synth_")
        assert tool_def["inputSchema"]["type"] == "object"
        assert "x_cere_metadata" in tool_def
        assert Path(tool_def["x_cere_metadata"]["module_path"]).is_file()
        assert oai_def["type"] == "function"
        assert oai_def["function"]["name"] == tool_def["name"]
        assert oai_def["function"]["parameters"] == tool_def["inputSchema"]

    for item in summary["results"]:
        rec = item["capability_asset_record"]
        assert rec["library"] == "mathematical"
        assert rec["extraction_level"] == "l3_mathematical_algorithm"
        assert rec["status"] == "validated"
        val = rec["validation"]
        for gate_key in (
            "causal_evidence",
            "held_out_accuracy",
            "regression_testing",
            "compute_cost",
            "safety_evaluation",
        ):
            assert val[gate_key] == "passed"
        assert len(val["evidence_digests"]) >= 3
        assert all(d.startswith("sha256:") for d in val["evidence_digests"])


# ---------------------------------------------------------------------------
# 6. Hard-Block Prod GPU 1 (:18307) & Protected Telemetry Baseline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:18307",
        "http://127.0.0.1:18307/v1/chat/completions",
        "http://localhost:18307/v1",
        "http://prod-cere-t4.internal:8000/v1",
    ],
)
def test_hard_blocks_prod_18307_endpoint(tmp_path: Path, bad_url: str) -> None:
    with pytest.raises(acs.SafetyGuardError):
        acs.validate_endpoint_url(bad_url)

    with pytest.raises(acs.SafetyGuardError):
        acs.run_autonomous_synthesis(
            out_dir=tmp_path / "blocked",
            mode="deterministic",
            dev_url=bad_url,
            nas_dir=tmp_path / "no_nas",
            ablation_path=tmp_path / "no_abla.json",
            multiturn_path=tmp_path / "no_mt.json",
        )


def test_blocks_writing_protected_perf_baseline() -> None:
    with pytest.raises(acs.SafetyGuardError):
        acs.validate_write_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))


# ---------------------------------------------------------------------------
# 7. Live Mode Think-Tag Stripping & Verification (Mocked HTTP, Zero Network)
# ---------------------------------------------------------------------------


def test_live_mode_strips_think_tags_and_verifies_candidate(tmp_path: Path) -> None:
    out_dir = tmp_path / "live_mock_out"
    ref_src = acs._REFERENCE_IMPLEMENTATIONS["concurrency_wait_for_deadlock"]

    def fake_live_http(prompt: str, dev_url: str) -> tuple[str, str]:
        assert ":18309" in dev_url
        assert "detect_wait_for_deadlock" in prompt
        reply = f"<think>Let me carefully design Tarjan SCC...</think>\n```python\n{ref_src}\n```\n"
        return reply, "Inkling-2-Mini"

    summary = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="live",
        dev_url="http://127.0.0.1:18309",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock"],
        live_http_fn=fake_live_http,
    )
    assert summary["verified_count"] == 1
    assert summary["falsified_count"] == 0
    item = summary["results"][0]
    assert item["candidate"]["generation_mode"] == "live"
    assert item["candidate"]["model_id"] == "Inkling-2-Mini"
    assert item["verification"]["passed"] is True


# ---------------------------------------------------------------------------
# 8. Idempotent Live Registration with Mock cere-math Binary (tmp_path only)
# ---------------------------------------------------------------------------


def test_idempotent_live_registry_registration_in_tmp_path(tmp_path: Path) -> None:
    reg_dir = tmp_path / "registry"
    fake_bin = tmp_path / "fake_cere_math.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "reg_dir = pathlib.Path(args[args.index('--dir') + 1])\n"
        "file_path = pathlib.Path(args[args.index('--file') + 1])\n"
        "rec = json.loads(file_path.read_text(encoding='utf-8'))\n"
        "assert rec['library'] == 'mathematical'\n"
        "assert rec['extraction_level'] == 'l3_mathematical_algorithm'\n"
        "rec['id'] = rec.get('id') or f\"CERE-MATH-{abs(hash(rec['name'])) % 9000 + 1000}\"\n"
        "reg_dir.mkdir(parents=True, exist_ok=True)\n"
        "(reg_dir / f\"{rec['name']}.json\").write_text(json.dumps(rec), encoding='utf-8')\n"
        "print(json.dumps({'asset': {'id': rec['id']}}))\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "reg_run"
    summary1 = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock"],
        register_dir=reg_dir,
        cere_math_bin=fake_bin,
    )
    assert summary1["live_registration_results"][0]["action"] == "registered"

    # Second run must skip idempotently because revision_sha256 is unchanged
    summary2 = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock"],
        register_dir=reg_dir,
        cere_math_bin=fake_bin,
    )
    assert summary2["live_registration_results"][0]["action"] == "skipped_idempotent"


# ---------------------------------------------------------------------------
# 9. End-to-End CLI: All Artifacts + ET-Only Markdown Report + SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_end_to_end_cli_emits_all_artifacts_et_report_and_sha256_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "cli_out"
    rc = acs.main(
        [
            "--out-dir",
            str(out_dir),
            "--mode",
            "deterministic",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--ablation-path",
            str(tmp_path / "no_abla.json"),
            "--multiturn-path",
            str(tmp_path / "no_mt.json"),
            "--json",
        ]
    )
    assert rc == 0
    stdout_json = json.loads(capsys.readouterr().out)
    assert stdout_json["verified_count"] == 4
    assert stdout_json["falsified_count"] == 0

    expected_files = [
        out_dir / "autonomous_synthesis_summary.json",
        out_dir / "synthesized_mcp_tools.json",
        out_dir / "synthesis_falsification_ledger.json",
        out_dir / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md",
        out_dir / "autonomous_synthesis_sha256_manifest.json",
    ]
    for fp in expected_files:
        assert fp.is_file(), f"Missing expected artifact: {fp}"

    # Verify ET-only Markdown report (ZERO UTC strings!)
    report_text = (out_dir / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md").read_text(encoding="utf-8")
    assert "America/New_York" in report_text
    assert "UTC" not in report_text
    assert "utc" not in report_text.lower()

    # Verify every SHA-256 entry in manifest matches the actual file on disk
    manifest = json.loads((out_dir / "autonomous_synthesis_sha256_manifest.json").read_text(encoding="utf-8"))
    assert manifest["file_count"] >= 12  # 4 .py + 4 asset records + summary + mcp + ledger + report
    for rel, meta in manifest["files"].items():
        actual_path = out_dir / rel
        assert actual_path.is_file()
        assert acs.sha256_file(actual_path) == meta["sha256"]
        assert actual_path.stat().st_size == meta["size_bytes"]


# ---------------------------------------------------------------------------
# 10. Lesson F6b: Live Prompt Budget, ready.json["model"], & reasoning_content Fallback
# ---------------------------------------------------------------------------


def test_live_f6b_ready_json_model_concise_prompt_and_reasoning_content_fallback(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    assert acs.DEFAULT_LIVE_MAX_TOKENS >= 1536
    assert "under 200 tokens" in acs.LIVE_SYNTHESIS_SYSTEM_PROMPT

    ready_with_model = tmp_path / "ready_with_model.json"
    ready_with_model.write_text(
        json.dumps({"token": "tok-live-f6b", "model": "Inkling-2-Mini-Custom"}),
        encoding="utf-8",
    )
    ready_no_model = tmp_path / "ready_no_model.json"
    ready_no_model.write_text(json.dumps({"token": "tok-live-f6b"}), encoding="utf-8")

    assert acs.load_dev_ready_model(ready_with_model) == "Inkling-2-Mini-Custom"
    assert acs.load_dev_ready_model(ready_no_model) == "Inkling-2-Mini"

    seen_requests: list[dict[str, object]] = []
    mode_state = {"reply_mode": "reasoning_fallback"}

    class _LiveF6bHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append(req_body)

            if mode_state["reply_mode"] == "reasoning_fallback":
                msg = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        "Brief thought: implement clean deadlock detector.\n"
                        "```python\n"
                        "def detect_wait_for_deadlock(wait_edges=(), held_locks=None, requested_locks=None):\n"
                        "    return {'has_deadlock': False, 'cycles': []}\n"
                        "```\n"
                    ),
                }
            else:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Ran out of tokens thinking without emitting code...",
                }

            resp = json.dumps({"model": req_body["model"], "choices": [{"message": msg}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LiveF6bHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        clusters = acs.cluster_recurring_failures(
            nas_dir=tmp_path / "no_nas",
            ablation_path=tmp_path / "no_abla.json",
            multiturn_path=tmp_path / "no_mt.json",
        )
        deadlock_spec = acs.build_capability_spec(
            next(c for c in clusters if c.cluster_id == "concurrency_wait_for_deadlock")
        )

        # Case A: empty content + valid fenced ```python in reasoning_content -> clean fallback extraction!
        cand_ok = acs.synthesize_capability_source(
            deadlock_spec,
            mode="live",
            dev_url=f"http://127.0.0.1:{port}",
            ready_json_path=ready_with_model,
        )
        assert cand_ok.ast_safety.safe is True
        assert "def detect_wait_for_deadlock" in cand_ok.source_code
        assert cand_ok.model_id == "Inkling-2-Mini-Custom"
        assert len(seen_requests) == 1
        assert seen_requests[0]["model"] == "Inkling-2-Mini-Custom"
        assert int(seen_requests[0]["max_tokens"]) >= 1536  # type: ignore[arg-type]
        assert "under 200 tokens" in str(seen_requests[0]["messages"][0]["content"])  # type: ignore[index]

        # Case B: empty content + reasoning_content with NO fenced python block -> fail closed!
        mode_state["reply_mode"] = "empty_no_fence"
        cand_empty = acs.synthesize_capability_source(
            deadlock_spec,
            mode="live",
            dev_url=f"http://127.0.0.1:{port}",
            ready_json_path=ready_no_model,
        )
        assert cand_empty.ast_safety.safe is False
        assert any("empty_live_synthesis" in v for v in cand_empty.ast_safety.violations)
        assert seen_requests[1]["model"] == "Inkling-2-Mini"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 11. Native Gemini 4 (--mode gemini): thinkingConfig, 503 Retry, Usage & Zero Key Leak
# ---------------------------------------------------------------------------


def test_gemini_mode_thinking_config_non_thought_retry_503_and_zero_key_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    secret_key = "fake-gemini-test-key-do-not-leak-987654321"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / "gemini.env"
    env_file.write_text(f"# test gemini env\nexport GEMINI_API_KEY='{secret_key}'\n", encoding="utf-8")

    ref_src = acs._REFERENCE_IMPLEMENTATIONS["concurrency_wait_for_deadlock"]
    seen_paths: list[str] = []
    seen_bodies: list[dict[str, object]] = []
    call_counter = {"count": 0}

    class _GeminiMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_paths.append(self.path)
            seen_bodies.append(body)
            call_counter["count"] += 1

            # Attempt 1 simulates transient HTTP 503 to verify exponential backoff retry
            if call_counter["count"] == 1:
                err_payload = json.dumps({"error": {"code": 503, "message": "temporary overload"}}).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_payload)))
                self.end_headers()
                self.wfile.write(err_payload)
                return

            # Attempt 2 returns a thought part (with deliberately unsafe decoy!) + clean non-thought code part
            resp = json.dumps(
                {
                    "modelVersion": "gemini-4-hydrogen",
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "thought": True,
                                        "text": "```python\nimport subprocess\ndef bad(): pass\n```",
                                    },
                                    {
                                        "text": f"```python\n{ref_src}\n```",
                                    },
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 412,
                        "candidatesTokenCount": 688,
                        "thoughtsTokenCount": 315,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _GeminiMockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "gemini_out"
        summary = acs.run_autonomous_synthesis(
            out_dir=out_dir,
            mode="gemini",
            nas_dir=tmp_path / "no_nas",
            ablation_path=tmp_path / "no_abla.json",
            multiturn_path=tmp_path / "no_mt.json",
            clusters_filter=["concurrency_wait_for_deadlock"],
            gemini_model="gemini-4-hydrogen",
            gemini_thinking_level="medium",
            gemini_env_file=env_file,
            gemini_api_base=f"http://127.0.0.1:{port}/v1beta",
            gemini_backoff_base_sec=0.01,
        )

        # Verify retry happened after HTTP 503 and exact Gemini request contract
        assert call_counter["count"] == 2
        assert seen_paths[0] == f"/v1beta/models/gemini-4-hydrogen:generateContent?key={secret_key}"
        gen_cfg = seen_bodies[0]["generationConfig"]
        assert isinstance(gen_cfg, dict)
        assert gen_cfg["maxOutputTokens"] == 16384
        assert gen_cfg["temperature"] == 0.0
        assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "medium"

        # Verify non-thought extraction verified cleanly & exact token telemetry recorded
        assert summary["verified_count"] == 1
        assert summary["falsified_count"] == 0
        assert summary["gemini_model"] == "gemini-4-hydrogen"
        assert summary["gemini_thinking_level"] == "medium"
        assert summary["token_usage"] == {
            "promptTokenCount": 412,
            "candidatesTokenCount": 688,
            "thoughtsTokenCount": 315,
        }
        item = summary["results"][0]
        assert item["status"] == "VERIFIED"
        assert item["repair_turns_used"] == 0
        assert item["candidate"]["generation_mode"] == "gemini"
        assert item["candidate"]["model_id"] == "gemini-4-hydrogen"
        assert item["token_usage"]["thoughtsTokenCount"] == 315

        # CRITICAL: Verify ZERO API key leakage across ALL written artifacts and summary!
        assert secret_key not in json.dumps(summary)
        for fp in out_dir.rglob("*"):
            if fp.is_file():
                content = fp.read_text(encoding="utf-8")
                assert secret_key not in content, f"API key leaked into {fp}"

        # Verify ET-only report (zero UTC)
        report_md = (out_dir / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md").read_text(encoding="utf-8")
        assert "gemini-4-hydrogen" in report_md
        assert "thoughts=315" in report_md
        assert "utc" not in report_md.lower()
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 12. Fail-Closed 2-Turn Verifier-Feedback Repair Loop
# ---------------------------------------------------------------------------


def test_fail_closed_two_turn_verifier_repair_loop_recovers_gate_a_and_ast(tmp_path: Path) -> None:
    ref_lock_src = acs._REFERENCE_IMPLEMENTATIONS["monotonic_lock_order_checker"]
    # Buggy Turn-1 candidate: fails Gate A (5/6 or worse — ignores double_acquire)
    buggy_lock_src = ref_lock_src.replace(
        '"type": "double_acquire"',
        '"type": "wrong_violation_tag"',
    )
    assert buggy_lock_src != ref_lock_src

    prompts_seen: list[str] = []

    def repair_http_fn(prompt: str, target_url: str) -> tuple[str, str, dict[str, int]]:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return (
                f"```python\n{buggy_lock_src}\n```",
                "gemini-4-hydrogen",
                {"promptTokenCount": 200, "candidatesTokenCount": 300, "thoughtsTokenCount": 100},
            )
        # Turn 2 repair prompt MUST contain spec, prior buggy source, and exact Gate A failure
        assert "Failing Stage: gate_a_unit_tests" in prompt
        assert "unit_4_double_acquire" in prompt
        assert "wrong_violation_tag" in prompt
        return (
            f"```python\n{ref_lock_src}\n```",
            "gemini-4-hydrogen",
            {"promptTokenCount": 350, "candidatesTokenCount": 310, "thoughtsTokenCount": 120},
        )

    out_dir = tmp_path / "repair_ok"
    summary = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="gemini",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["monotonic_lock_order_checker"],
        live_http_fn=repair_http_fn,
        max_repair_turns=2,
    )
    assert len(prompts_seen) == 2
    assert summary["verified_count"] == 1
    assert summary["falsified_count"] == 0
    assert summary["total_repair_turns_used"] == 1
    assert summary["repaired_verified_count"] == 1
    assert summary["token_usage"] == {
        "promptTokenCount": 550,
        "candidatesTokenCount": 610,
        "thoughtsTokenCount": 220,
    }
    item = summary["results"][0]
    assert item["status"] == "VERIFIED"
    assert item["repair_turns_used"] == 1
    assert item["verification"]["passed"] is True
    assert item["verification"]["gate_a_passed"] is True
    assert item["verification"]["gate_b_passed"] is True
    assert item["verification"]["gate_c_passed"] is True
    assert item["verification"]["gate_d_passed"] is True

    # Also verify AST safety violation -> repair turn recovers and passes all 4 gates!
    ref_deadlock_src = acs._REFERENCE_IMPLEMENTATIONS["concurrency_wait_for_deadlock"]
    ast_calls = {"n": 0}

    def ast_repair_fn(prompt: str, target_url: str) -> tuple[str, str]:
        ast_calls["n"] += 1
        if ast_calls["n"] == 1:
            return "```python\nimport subprocess\ndef detect_wait_for_deadlock(): return {}\n```", "Inkling-2-Mini"
        assert "Failing Stage: static_ast_safety" in prompt
        assert "forbidden_import:subprocess" in prompt
        return f"```python\n{ref_deadlock_src}\n```", "Inkling-2-Mini"

    summary_ast = acs.run_autonomous_synthesis(
        out_dir=tmp_path / "repair_ast",
        mode="live",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["concurrency_wait_for_deadlock"],
        live_http_fn=ast_repair_fn,
        max_repair_turns=2,
    )
    assert ast_calls["n"] == 2
    assert summary_ast["verified_count"] == 1
    assert summary_ast["results"][0]["status"] == "VERIFIED"
    assert summary_ast["results"][0]["repair_turns_used"] == 1

    # Also verify fail-closed exhaustion: stays broken for Turn 1 + 2 repairs -> FALSIFIED!
    exhaust_calls = {"n": 0}

    def always_broken_fn(prompt: str, target_url: str) -> tuple[str, str]:
        exhaust_calls["n"] += 1
        return f"```python\n{buggy_lock_src}\n```", "gemini-4-hydrogen"

    summary_fail = acs.run_autonomous_synthesis(
        out_dir=tmp_path / "repair_exhaust",
        mode="gemini",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        clusters_filter=["monotonic_lock_order_checker"],
        live_http_fn=always_broken_fn,
        max_repair_turns=2,
    )
    assert exhaust_calls["n"] == 3  # Turn 1 + 2 repair turns
    assert summary_fail["verified_count"] == 0
    assert summary_fail["falsified_count"] == 1
    assert summary_fail["results"][0]["status"] == "FALSIFIED"
    assert summary_fail["results"][0]["repair_turns_used"] == 2


# ---------------------------------------------------------------------------
# 13. Lesson F13: Unambiguous Public Contract Schema & Violation Enum Clarity
# ---------------------------------------------------------------------------


def test_lesson_f13_spec_and_synthesis_prompt_explicitly_document_exact_contract_schemas(
    tmp_path: Path,
) -> None:
    clusters = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
        nas_dir=tmp_path / "no_nas",
    )
    specs = {c.cluster_id: acs.build_capability_spec(c) for c in clusters}

    # 1) overflow_checked_arithmetic_bounds MUST explicitly document all violation 'type' enums
    #    checked by unit_1..unit_6 (including unit_5_div_by_zero -> "division_by_zero") and unseen_8!
    ovf_spec = specs["overflow_checked_arithmetic_bounds"]
    ovf_viol_item = ovf_spec.output_schema["properties"]["violations"]["items"]
    assert ovf_viol_item["required"] == ["type"]
    assert set(ovf_viol_item["properties"]["type"]["enum"]) == {
        "input_out_of_range",
        "overflow",
        "underflow",
        "division_by_zero",
        "shift_out_of_range",
    }
    ovf_prompt = acs._build_live_synthesis_prompt(ovf_spec)
    for token in (
        "overflow_free",
        "min_representable",
        "max_representable",
        "result_bounds",
        "violations",
        "safe_operations_count",
        '"type"',
        "division_by_zero",
        "shift_out_of_range",
        "input_out_of_range",
        "underflow",
        "overflow",
        "floordiv",
        "shl",
        "ZeroDivisionError",
    ):
        assert token in ovf_prompt, f"Missing contract token {token!r} in overflow synthesis prompt"

    # 2) Double-check the other 3 specs have ZERO undocumented return keys or enum strings
    lock_spec = specs["monotonic_lock_order_checker"]
    lock_viol_item = lock_spec.output_schema["properties"]["violations"]["items"]
    assert lock_viol_item["required"] == ["type"]
    assert set(lock_viol_item["properties"]["type"]["enum"]) == {
        "rank_inversion",
        "double_acquire",
        "unmatched_release",
        "unknown_action",
        "malformed_event",
    }
    lock_prompt = acs._build_live_synthesis_prompt(lock_spec)
    for token in ("rank_inversion", "double_acquire", "unmatched_release", "unknown_action", "order_graph_cycles"):
        assert token in lock_prompt

    int_spec = specs["formal_interval_and_smt_invariants"]
    int_prompt = acs._build_live_synthesis_prompt(int_spec)
    for token in ("PROVED", "REFUTED", "UNKNOWN", "INVALID", "in_range", "division_by_zero_risk", "clamp", "affine"):
        assert token in int_prompt

    deadlock_spec = specs["concurrency_wait_for_deadlock"]
    deadlock_prompt = acs._build_live_synthesis_prompt(deadlock_spec)
    for token in ("has_deadlock", "safe_execution_possible", "deadlocked_nodes", "cycles", "topological_order", "wait_for_graph"):
        assert token in deadlock_prompt


def test_max_clusters_12_cli_and_f13_linter_all_clusters(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_12_clusters"
    rc = acs.main(
        [
            "--out-dir",
            str(out_dir),
            "--mode",
            "deterministic",
            "--max-clusters",
            "12",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--ablation-path",
            str(tmp_path / "no_a.json"),
            "--multiturn-path",
            str(tmp_path / "no_m.json"),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "autonomous_synthesis_summary.json").read_text(encoding="utf-8"))
    assert summary["clusters_analyzed"] == 12
    assert summary["verified_count"] == 12
    assert summary["falsified_count"] == 0
    assert "UTC" not in (out_dir / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md").read_text(encoding="utf-8")

