#!/usr/bin/env python3
"""Comprehensive test suite for Wave 23 (#1321-#1330):
  - Keystone #1 v4 32-Cluster Polyglot Foundry (--max-clusters 32, backward-compat default 4)
  - Opt-in Gemini 4 Neon Auto-Escalation (--neon-escalation, default False)
  - AST Turn-2 Diagnostics Extractor & Top-2 Precision Router (ast_turn2_extractor.py)
  - Strictly Eastern Time (America/New_York, ET) timestamps — zero UTC strings
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence import ast_turn2_extractor as ast_ext
from tools.cere_intelligence import autonomous_capability_synthesizer as acs


EXPECTED_WAVE23_IDS: tuple[str, ...] = (
    "lock_free_aba_hazard_pointer",
    "distributed_vector_clock_causality",
    "two_phase_commit_recovery_invariant",
    "smt_difference_logic_bellman_ford",
    "two_sat_tarjan_scc_solver",
    "path_traversal_symlink_sandbox",
    "tls_x509_chain_expiry_validator",
    "ring_buffer_wraparound_invariants",
)


def test_wave23_catalog_order_and_backward_compatibility(tmp_path: Path) -> None:
    assert acs.WAVE23_CLUSTER_ORDER == EXPECTED_WAVE23_IDS
    assert len(acs.WAVE23_CLUSTER_ORDER) == 8
    assert len(acs.FULL_24_CLUSTER_ORDER) == 24
    assert len(acs.FULL_32_CLUSTER_ORDER) == 32
    assert len(set(acs.FULL_32_CLUSTER_ORDER)) == 32
    assert acs.FULL_32_CLUSTER_ORDER[:24] == acs.FULL_24_CLUSTER_ORDER
    assert acs.FULL_32_CLUSTER_ORDER[24:] == EXPECTED_WAVE23_IDS

    # CLI defaults must remain 100% backward-compatible
    parsed = acs._build_parser().parse_args(["--out-dir", str(tmp_path / "out")])
    assert parsed.max_clusters == 4
    assert parsed.neon_escalation is False
    assert parsed.neon_model == "gemini-4-neon"

    # Catalog tiers 4 / 12 / 24 / 32 all preserve exact counts & compatibility
    no_a = tmp_path / "no_a.json"
    no_m = tmp_path / "no_m.json"
    no_nas = tmp_path / "no_nas"
    c4 = acs.cluster_recurring_failures(ablation_path=no_a, multiturn_path=no_m, nas_dir=no_nas, max_clusters=4)
    c12 = acs.cluster_recurring_failures(ablation_path=no_a, multiturn_path=no_m, nas_dir=no_nas, max_clusters=12)
    c24 = acs.cluster_recurring_failures(ablation_path=no_a, multiturn_path=no_m, nas_dir=no_nas, max_clusters=24)
    c32 = acs.cluster_recurring_failures(ablation_path=no_a, multiturn_path=no_m, nas_dir=no_nas, max_clusters=32)
    assert len(c4) == 4
    assert len(c12) == 12
    assert len(c24) == 24
    assert len(c32) == 32
    assert {c.cluster_id for c in c24} == set(acs.FULL_24_CLUSTER_ORDER)
    assert {c.cluster_id for c in c32} == set(acs.FULL_32_CLUSTER_ORDER)

    # The router catalog must stay in lockstep with the synthesizer catalog: same 32
    # cluster ids, and each cluster's domain must match its synthesizer metadata.
    assert set(ast_ext._ALL_CLUSTERS.keys()) == set(acs.FULL_32_CLUSTER_ORDER)
    for cid in acs.FULL_32_CLUSTER_ORDER:
        assert ast_ext._ALL_CLUSTERS[cid][0] == acs._CLUSTER_METADATA[cid]["domain"]


def test_wave23_full_32_cluster_cli_synthesis_f13_5mutant_t7_and_et_only(tmp_path: Path) -> None:
    out_32 = tmp_path / "synth_32"
    rc = acs.main(
        [
            "--out-dir",
            str(out_32),
            "--mode",
            "deterministic",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--ablation-path",
            str(tmp_path / "no_a.json"),
            "--multiturn-path",
            str(tmp_path / "no_m.json"),
            "--max-clusters",
            "32",
        ]
    )
    assert rc == 0

    summary_raw = (out_32 / "autonomous_synthesis_summary.json").read_text(encoding="utf-8")
    report_md = (out_32 / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md").read_text(encoding="utf-8")
    manifest_raw = (out_32 / "synthesized_mcp_tools.json").read_text(encoding="utf-8")

    # Strictly Eastern Time (America/New_York) — zero UTC strings anywhere
    assert "utc" not in summary_raw.lower()
    assert "utc" not in report_md.lower()
    assert "utc" not in manifest_raw.lower()

    summary = json.loads(summary_raw)
    manifest = json.loads(manifest_raw)

    assert summary["clusters_analyzed"] == 32
    assert summary["verified_count"] == 32
    assert summary["falsified_count"] == 0
    assert summary["neon_escalation_enabled"] is False
    assert summary["neon_escalated_count"] == 0
    assert summary["neon_recovered_count"] == 0
    assert manifest["tool_count"] == 32
    assert len(manifest["tools"]) == 32
    assert len(manifest["openai_tools"]) == 32

    found_ids = {r["cluster_id"] for r in summary["results"]}
    assert found_ids == set(acs.FULL_32_CLUSTER_ORDER)
    assert set(EXPECTED_WAVE23_IDS).issubset(found_ids)

    # Verify F13 schema linting, 5-mutant kill (>=4/5), deliberate mutant kill, and T7 dispatch on ALL 32
    all_32 = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        nas_dir=tmp_path / "no_nas",
        max_clusters=32,
    )
    for cl in all_32:
        spec = acs.build_capability_spec(cl)
        lint = acs.lint_capability_spec_f13(spec)
        assert lint.passed is True, f"F13 lint failed for {cl.cluster_id}: {lint.violations}"

    for r in summary["results"]:
        v = r["verification"]
        assert r["status"] == "VERIFIED"
        assert r["neon_escalated"] is False
        assert v["gate_c_mutant_killed"] is True
        assert v["gate_c_mutants_total"] == 5
        assert v["gate_c_mutants_killed"] >= 4
        assert v["gate_d_t7_spec_dispatch_passed"] is True


def test_wave23_new_clusters_smt_and_telemetry_routing() -> None:
    clusters = acs.cluster_recurring_failures(
        ablation_path=None,
        multiturn_path=None,
        nas_dir=None,
        max_clusters=32,
        include_all_clusters=True,
    )
    specs = {c.cluster_id: acs.build_capability_spec(c) for c in clusters}

    # SMT property verification passes on reference and fails on mutant for new formal/systems clusters
    for cid in (
        "smt_difference_logic_bellman_ford",
        "two_sat_tarjan_scc_solver",
        "ring_buffer_wraparound_invariants",
    ):
        spec = specs[cid]
        ok_rep = acs.verify_tool_smt_properties(spec, acs._REFERENCE_IMPLEMENTATIONS[cid])
        assert ok_rep["smt_verified"] is True, f"SMT failed on reference for {cid}: {ok_rep}"
        assert ok_rep["obligations_checked"] >= 3
        assert ok_rep["obligations_proved"] == ok_rep["obligations_checked"]
        assert not ok_rep["counterexamples"]
        assert "utc" not in json.dumps(ok_rep).lower()

        bad_rep = acs.verify_tool_smt_properties(spec, acs._MUTANT_IMPLEMENTATIONS[cid])
        assert bad_rep["smt_verified"] is False
        assert len(bad_rep["counterexamples"]) >= 1

    # Structured failure argument extraction routes every Wave-23 cluster accurately
    probe_prompts = {
        "lock_free_aba_hazard_pointer": "lock_free hazard_pointer aba use_after_free reclaim trace",
        "distributed_vector_clock_causality": "vector_clock causality happens_before causal_delivery violation",
        "two_phase_commit_recovery_invariant": "two_phase_commit 2pc coordinator_log blocked_uncertain crash",
        "smt_difference_logic_bellman_ford": "smt_diff difference_logic bellman_ford negative_cycle unsat",
        "two_sat_tarjan_scc_solver": "two_sat 2sat tarjan implication_graph scc conflict",
        "path_traversal_symlink_sandbox": "path_traversal symlink dotdot directory_escape outside root",
        "tls_x509_chain_expiry_validator": "x509 certificate_chain not_after san_wildcard trust_anchor",
        "ring_buffer_wraparound_invariants": "ring_buffer circular_buffer wraparound head_tail overflow",
    }
    for cid, prompt in probe_prompts.items():
        routed = acs.extract_tool_arguments_from_failure(prompt, available_specs=list(specs.values()))
        routed_names = [item["tool_name"] for item in routed]
        assert f"cere_synth_{cid}" in routed_names, f"Expected cere_synth_{cid} in {routed_names}"

    # Telemetry antipattern auto-miner matches Wave-23 records cleanly
    telemetry = [
        {"task_id": "w23_1", "track": "concurrency_and_systems_protocols", "passed": False, "error_summary": "hazard_pointer aba reclaim"},
        {"task_id": "w23_2", "track": "concurrency_and_systems_protocols", "passed": False, "error_summary": "lock_free aba bug"},
        {"task_id": "w23_3", "track": "security_and_parser_hardening", "passed": False, "error_summary": "path_traversal symlink escape"},
        {"task_id": "w23_4", "track": "security_and_parser_hardening", "passed": False, "error_summary": "dotdot symlink sandbox bypass"},
        {"task_id": "w23_5", "track": "formal_invariants_and_smt_logic", "passed": False, "error_summary": "2sat tarjan scc error"},
        {"task_id": "w23_6", "track": "formal_invariants_and_smt_logic", "passed": False, "error_summary": "two_sat implication_graph bug"},
    ]
    mined = acs.mine_telemetry_antipattern_clusters(telemetry, min_cluster_support=2)
    matched_ids = {m["cluster_id"] for m in mined["matched_existing_clusters"]}
    assert "lock_free_aba_hazard_pointer" in matched_ids
    assert "path_traversal_symlink_sandbox" in matched_ids
    assert "two_sat_tarjan_scc_solver" in matched_ids
    assert "utc" not in json.dumps(mined).lower()


def test_wave23_neon_escalation_recovers_after_hydrogen_exhausted(tmp_path: Path) -> None:
    target_cid = "ring_buffer_wraparound_invariants"
    good_src = acs._REFERENCE_IMPLEMENTATIONS[target_cid]
    bad_src = acs._MUTANT_IMPLEMENTATIONS[target_cid]
    called_targets: list[str] = []

    def _fake_gemini(prompt: str, target_url: str) -> tuple[str, str, dict[str, int]]:
        called_targets.append(target_url)
        if "gemini-4-neon" in target_url:
            return (
                f"```python\n{good_src}\n```",
                "gemini-4-neon",
                {"promptTokenCount": 200, "candidatesTokenCount": 80, "thoughtsTokenCount": 40},
            )
        return (
            f"```python\n{bad_src}\n```",
            "gemini-4-hydrogen",
            {"promptTokenCount": 100, "candidatesTokenCount": 50, "thoughtsTokenCount": 20},
        )

    out_dir = tmp_path / "neon_recover"
    summary = acs.run_autonomous_synthesis(
        out_dir=out_dir,
        mode="gemini",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        clusters_filter=[target_cid],
        max_repair_turns=1,
        neon_escalation=True,
        live_http_fn=_fake_gemini,
    )

    # Turn 1 (hydrogen) + 1 repair turn (hydrogen) + 1 final escalation turn (neon)
    assert len(called_targets) == 3
    assert "gemini-4-hydrogen" in called_targets[0]
    assert "gemini-4-hydrogen" in called_targets[1]
    assert "gemini-4-neon" in called_targets[2]

    assert summary["verified_count"] == 1
    assert summary["falsified_count"] == 0
    assert summary["neon_escalation_enabled"] is True
    assert summary["neon_model"] == "gemini-4-neon"
    assert summary["neon_escalated_count"] == 1
    assert summary["neon_recovered_count"] == 1
    assert summary["neon_token_usage"]["promptTokenCount"] == 200
    assert summary["neon_token_usage"]["candidatesTokenCount"] == 80
    assert summary["neon_token_usage"]["thoughtsTokenCount"] == 40
    row = summary["results"][0]

    # Total tokens = 2x hydrogen + 1x neon (per-cluster aggregate and the run-level
    # roll-up, which now includes the escalation turn's repair turn and tokens)
    for usage in (summary["token_usage"], row["token_usage"]):
        assert usage["promptTokenCount"] == 400
        assert usage["candidatesTokenCount"] == 180
        assert usage["thoughtsTokenCount"] == 80
    assert summary["total_repair_turns_used"] == 2
    assert summary["neon_token_usage"]["promptTokenCount"] == 200
    assert summary["neon_token_usage"]["candidatesTokenCount"] == 80
    assert summary["neon_token_usage"]["thoughtsTokenCount"] == 40
    assert row["status"] == "VERIFIED"
    assert row["neon_escalated"] is True
    assert row["neon_model"] == "gemini-4-neon"
    assert row["neon_token_usage"]["promptTokenCount"] == 200
    assert any(h.get("neon_escalation") is True for h in row["repair_history"])

    report_md = (out_dir / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md").read_text(encoding="utf-8")
    assert "gemini-4-neon" in report_md
    assert "utc" not in report_md.lower()
    assert "utc" not in json.dumps(summary).lower()


def test_wave23_neon_escalation_disabled_by_default_and_failure_archival(tmp_path: Path) -> None:
    target_cid = "two_phase_commit_recovery_invariant"
    bad_src = acs._MUTANT_IMPLEMENTATIONS[target_cid]

    # Case A: neon_escalation=False (default) must NEVER call gemini-4-neon
    called_a: list[str] = []

    def _always_bad_a(prompt: str, target_url: str) -> tuple[str, str, dict[str, int]]:
        called_a.append(target_url)
        return (
            f"```python\n{bad_src}\n```",
            "gemini-4-hydrogen",
            {"promptTokenCount": 50, "candidatesTokenCount": 25, "thoughtsTokenCount": 10},
        )

    sum_a = acs.run_autonomous_synthesis(
        out_dir=tmp_path / "neon_off",
        mode="gemini",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        clusters_filter=[target_cid],
        max_repair_turns=1,
        neon_escalation=False,
        live_http_fn=_always_bad_a,
    )
    assert len(called_a) == 2
    assert all("gemini-4-neon" not in u for u in called_a)
    assert sum_a["falsified_count"] == 1
    assert sum_a["neon_escalated_count"] == 0
    assert sum_a["neon_recovered_count"] == 0
    assert sum_a["neon_token_usage"]["promptTokenCount"] == 0
    assert sum_a["results"][0]["neon_escalated"] is False

    # Case B: neon_escalation=True but Neon also fails -> FALSIFIED with neon_escalated=True
    called_b: list[str] = []

    def _always_bad_b(prompt: str, target_url: str) -> tuple[str, str, dict[str, int]]:
        called_b.append(target_url)
        model = "gemini-4-neon" if "gemini-4-neon" in target_url else "gemini-4-hydrogen"
        return (
            f"```python\n{bad_src}\n```",
            model,
            {"promptTokenCount": 75, "candidatesTokenCount": 30, "thoughtsTokenCount": 15},
        )

    sum_b = acs.run_autonomous_synthesis(
        out_dir=tmp_path / "neon_fail",
        mode="gemini",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        clusters_filter=[target_cid],
        max_repair_turns=1,
        neon_escalation=True,
        live_http_fn=_always_bad_b,
    )
    assert len(called_b) == 3
    assert "gemini-4-neon" in called_b[2]
    assert sum_b["falsified_count"] == 1
    assert sum_b["neon_escalated_count"] == 1
    assert sum_b["neon_recovered_count"] == 0
    assert sum_b["neon_token_usage"]["promptTokenCount"] == 75
    assert sum_b["results"][0]["status"] == "FALSIFIED"
    assert sum_b["results"][0]["neon_escalated"] is True
    assert sum_b["ledger_total_falsified"] == 1

    # Safety: prod :18307 remains unconditionally hard-blocked even with neon_escalation=True
    with pytest.raises(acs.SafetyGuardError):
        acs.run_autonomous_synthesis(
            out_dir=tmp_path / "blocked_prod",
            mode="gemini",
            dev_url="http://127.0.0.1:18307/v1",
            neon_escalation=True,
            clusters_filter=[target_cid],
        )

    # Secret scrubbing: Gemini API key is never echoed
    fake_secret = "AIzaSy-TEST-NEON-SECRET-NEVER-LEAK-98765"
    scrubbed = acs._scrub_secret(f"HTTP error key={fake_secret}", fake_secret)
    assert fake_secret not in scrubbed


def test_wave23_python_ast_diagnostics_extractor() -> None:
    sample_py = """
import os
import threading

lock_a = threading.Lock()
lock_b = threading.Lock()

def dfs(adj, visited, u, arr, cursor, uid, user_dir):
    with lock_a:
        with lock_b:
            lock_a.acquire()
            for i in range(len(arr)):
                val = arr[i - 1]
                shifted = (val << 3) // (i + 1)
            try:
                cursor.execute(f"SELECT * FROM users WHERE id = {uid}")
                os.system("ls " + user_dir)
            except:
                pass
            try:
                pass
            except Exception:
                pass
            for nxt in adj.get(u, []):
                if nxt not in visited:
                    visited.add(nxt)
                    dfs(adj, visited, nxt, arr, cursor, uid, user_dir)
            lock_a.release()
"""
    diag = ast_ext.extract_python_ast_diagnostics(sample_py)
    assert diag["language"] == "python"
    assert diag["parse_ok"] is True
    assert len(diag["lock_calls"]) >= 2
    assert any(item.get("nested_lock") is True for item in diag["lock_calls"])
    assert len(diag["loop_ranges_and_indices"]) >= 2
    assert len(diag["integer_shifts_and_divisions"]) >= 2
    assert len(diag["bare_excepts"]) >= 2
    assert any(item.get("kind") == "bare_except" for item in diag["bare_excepts"])
    assert any(item.get("kind") == "broad_except" for item in diag["bare_excepts"])
    assert len(diag["string_formatting_sinks"]) >= 2
    assert len(diag["recursion_and_graph_patterns"]) >= 2
    assert len(diag["signals"]) >= 5
    assert "utc" not in json.dumps(diag).lower()

    # Syntax errors fail gracefully without raising
    bad_diag = ast_ext.extract_python_ast_diagnostics("def broken(:\n    pass\n")
    assert bad_diag["parse_ok"] is False
    assert bad_diag["syntax_error"] is not None
    assert "utc" not in json.dumps(bad_diag).lower()


def test_wave23_rust_structural_diagnostics_extractor() -> None:
    risky_rs = """
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

pub fn risky(buf: &[u8], s: &str, m: Arc<Mutex<Vec<u8>>>, cell: &RefCell<u32>, a: u64, b: u64) -> u64 {
    let mut guard = m.lock().unwrap();
    let mut c = cell.borrow_mut();
    let ptr: *const u8 = buf.as_ptr();
    let _slice = &s[..3];
    let byte = buf[1];
    unsafe {
        let _v = *ptr;
    }
    guard.push(byte);
    *c += 1;
    let sum = a + b;
    let sh = sum << 2;
    sh
}
"""
    diag = ast_ext.extract_rust_structural_diagnostics(risky_rs)
    assert diag["language"] == "rust"
    assert diag["parse_ok"] is True
    assert len(diag["unsafe_blocks"]) >= 2
    assert len(diag["unwrap_calls"]) >= 1
    assert len(diag["unchecked_arithmetic"]) >= 2
    assert len(diag["lock_and_interior_mutability"]) >= 3
    assert len(diag["slice_indexing"]) >= 2
    assert "utc" not in json.dumps(diag).lower()

    # Safe checked Rust + comments/strings + array types must produce ZERO false positives
    safe_rs = """
// unsafe { let x = a.unwrap() + b; }
/* *mut u8 buf[0] RefCell */
#[derive(Clone, Debug)]
pub struct Pair {
    pub data: [u32; 4],
}
pub fn add_safe(a: u64, b: u64) -> Option<u64> {
    let msg = "unsafe { x.unwrap() + 1 }";
    let _ = msg;
    a.checked_add(b)
}
"""
    # Lifetime annotations, an escaped char literal and a raw-pointer parameter must not
    # confuse the scanners (no false negatives on unsafe blocks / unwrap calls).
    lifetime_rs = "pub fn with_lifetimes<'a>(s: &'static str, p: &'a *const u8) -> u8 { let _c = '\''; let _ = s.len(); unsafe { let _v = *p; } let _ = Some(1u8).unwrap(); 0 }\n"
    lt_diag = ast_ext.extract_rust_structural_diagnostics(lifetime_rs)
    assert len(lt_diag["unsafe_blocks"]) >= 2
    assert len(lt_diag["unwrap_calls"]) >= 1
    assert "utc" not in json.dumps(lt_diag).lower()

    clean = ast_ext.extract_rust_structural_diagnostics(safe_rs)
    assert clean["unsafe_blocks"] == []
    assert clean["unwrap_calls"] == []
    assert clean["unchecked_arithmetic"] == []
    assert clean["slice_indexing"] == []
    assert "utc" not in json.dumps(clean).lower()


def test_wave23_precision_router_top2_out_of_32_tool_foundry(tmp_path: Path) -> None:
    foundry_dir = tmp_path / "foundry_32"
    acs.run_autonomous_synthesis(
        out_dir=foundry_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        max_clusters=32,
    )
    manifest = json.loads((foundry_dir / "synthesized_mcp_tools.json").read_text(encoding="utf-8"))
    tools: list[dict[str, Any]] = manifest["tools"]
    openai_tools: list[dict[str, Any]] = manifest["openai_tools"]
    assert len(tools) == 32
    assert len(openai_tools) == 32

    snapshot = copy.deepcopy(tools)

    scenarios = [
        (
            "rust_ownership_and_overflow_safety",
            "pub unsafe fn bad(p: *mut u8) { let _ = *p; }",
            "unsafe aliasing raw pointer dereference UB",
            "cere_synth_rust_unsafe_aliasing_audit",
        ),
        (
            "concurrency_and_systems_protocols",
            "def cas_pop(head):\n    # lock_free hazard_pointer reclaim\n    return head",
            "ABA hazard pointer reclaim use-after-free detected during CAS",
            "cere_synth_lock_free_aba_hazard_pointer",
        ),
        (
            "security_and_parser_hardening",
            "def read_file(root, rel):\n    return open(root + '/' + rel).read()",
            "SecurityError: path_traversal symlink escape via ../../etc/passwd",
            "cere_synth_path_traversal_symlink_sandbox",
        ),
        (
            "security_and_parser_hardening",
            "def check_cert(chain, host):\n    return True",
            "TLSError: x509 certificate_chain expired not_after mismatch san wildcard",
            "cere_synth_tls_x509_chain_expiry_validator",
        ),
        (
            "formal_invariants_and_smt_logic",
            "def solve(clauses):\n    adj = {}\n    visited = set()\n    return adj",
            "AssertionError: 2-SAT tarjan scc implication_graph unsatisfiable conflict",
            "cere_synth_two_sat_tarjan_scc_solver",
        ),
        (
            "rust_ownership_and_overflow_safety",
            "pub fn push(buf: &mut [u8], tail: usize, cap: usize) { buf[tail + 1] = 0; }",
            "ring_buffer circular_buffer wraparound head_tail index out of bounds",
            "cere_synth_ring_buffer_wraparound_invariants",
        ),
        (
            "rust_ownership_and_overflow_safety",
            "pub fn bad<'a>(r: &'a mut i32) -> &'a i32 { r }",
            "Rust borrow lifetime use_after_move mut_borrow conflict",
            "cere_synth_rust_borrow_lifetime_graph",
        ),
    ]

    for track, code, tb, expected_tool in scenarios:
        picked = ast_ext.select_top_precision_tools(track, code, tb, tools, max_tools=2)
        assert 1 <= len(picked) <= 2, f"Expected 1..2 tools for {expected_tool}, got {len(picked)}"
        picked_names = [t["name"] for t in picked]
        assert expected_tool in picked_names, f"Expected {expected_tool} in top-2 {picked_names}"

    # Caller tool list must NEVER be mutated
    assert tools == snapshot

    # OpenAI function-calling manifest shape also routes cleanly to <= 2 tools
    picked_oai = ast_ext.select_top_precision_tools(
        "security_and_parser_hardening",
        "def f(root, p): return open(root + '/' + p)",
        "path_traversal symlink escape ../../etc/passwd",
        openai_tools,
        max_tools=2,
    )
    assert 1 <= len(picked_oai) <= 2
    oai_names = [t["function"]["name"] for t in picked_oai]
    assert "cere_synth_path_traversal_symlink_sandbox" in oai_names

    # Edge bounds: max_tools=0 and empty catalog return []
    assert ast_ext.select_top_precision_tools("security_and_parser_hardening", "x=1", "path_traversal", tools, max_tools=0) == []
    assert ast_ext.select_top_precision_tools("security_and_parser_hardening", "x=1", "path_traversal", [], max_tools=2) == []
