#!/usr/bin/env python3
"""Comprehensive tests for Cklaus1/axon#113 (Waves 1 & 2: #1104, #1106, #1107, #1108, #1110, #1112-#1119).

Strictly isolated to `tmp_path` — NEVER touches `/mnt/nas/Models`, `/home/cklaus/projects/axon`,
prod GPU 1 (`:18307`), or `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tools.cere_intelligence import autonomous_capability_synthesizer as acs
from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import cere_math_mcp_server as mcp
from tools.cere_intelligence import five_arm_empirical_ablation as faa
from tools.cere_intelligence import holdout_b_and_pareto as hbp


# ===========================================================================
# Wave 1 (#1104): Arm 7 (EditSwap LoRA + Strict Reactive Turn-2-Only Tools)
# ===========================================================================


def test_wave1_arm7_offline_and_live_editswap_strict_reactive_zero_regressions(tmp_path: Path) -> None:
    # Synthesize verified Keystone #1 tools in isolated tmp_path
    synth_out = tmp_path / "synth_arm7"
    s_res = acs.run_autonomous_synthesis(
        out_dir=synth_out,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
    )
    assert s_res["verified_count"] == 4
    manifest_path = synth_out / "synthesized_mcp_tools.json"

    # 1) Offline check: Arm 7 included via --arms and --include-arm7, Arm 0..6 backward compat intact
    off_dir = tmp_path / "arm7_offline"
    res_off = faa.run_five_arm_ablation(
        out_dir=off_dir,
        mode="offline",
        subset_size=10,
        nas_dir=tmp_path / "no_nas",
        synthesized_tools_manifest=manifest_path,
        include_arm7=True,
    )
    assert faa.ARM7_ID in res_off["arms"]
    assert set(faa.ALL_ARMS) == set(res_off["arms"].keys())
    arm7_off = res_off["arms"][faa.ARM7_ID]
    assert arm7_off["strict_reactive_turn1_clean"] is True
    assert arm7_off["mcnemar"]["n10_regressions"] == 0
    assert arm7_off["pass_at_1"] == 1.0
    for row in arm7_off["task_results"]:
        assert row["turn1_clean"] is True
        assert row["conciseness_applied"] is False
        assert row["turn1_synthesized_tools_invoked"] == 0
        if row["turn1_passed"]:
            assert row["attempts"] == 1
            assert row["synthesized_tools_invoked"] == 0

    report_md = (off_dir / "FIVE_ARM_ABLATION_REPORT.md").read_text(encoding="utf-8")
    assert faa.ARM7_ID in report_md
    assert "UTC" not in report_md

    # 2) Live mock :18309 check: Arm 7 activates EditSwap ON via expected_sha256, Turn 1 clean,
    #    Turn 2 reactive ONLY on failure, and ALWAYS restores EditSwap OFF + reset in finally:
    suite = cg100.build_cere_gold_100()
    subset_5 = cg100.select_stratified_subset(suite, subset_size=5)
    op_token = "op-arm7-secret"
    mounted_sha = "7" * 64
    lock = threading.Lock()
    state: dict[str, object] = {"on": False, "stack": [], "on_calls": 0, "off_calls": 0, "reset_calls": 0}
    arm7_calls: list[dict[str, object]] = []

    class _Arm7Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/cere/edits":
                with lock:
                    body = json.dumps(
                        {"edits": [{"name": "forge-rsi-active", "on": state["on"], "sha256": mounted_sha}], "stack": state["stack"]}
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            parsed = urlparse(self.path)
            if parsed.path == "/v1/cere/edits/reset":
                with lock:
                    state["on"] = False
                    state["stack"] = []
                    state["reset_calls"] = int(state["reset_calls"]) + 1  # type: ignore[arg-type]
                out = json.dumps({"stack": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/cere/edits/forge-rsi-active/on":
                qs = parse_qs(parsed.query)
                assert (qs.get("expected_sha256") or [""])[0] == mounted_sha
                with lock:
                    state["on"] = True
                    state["stack"] = ["forge-rsi-active"]
                    state["on_calls"] = int(state["on_calls"]) + 1  # type: ignore[arg-type]
                out = json.dumps({"stack": ["forge-rsi-active"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/cere/edits/forge-rsi-active/off":
                with lock:
                    state["on"] = False
                    state["stack"] = []
                    state["off_calls"] = int(state["off_calls"]) + 1  # type: ignore[arg-type]
                out = json.dumps({"stack": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/chat/completions":
                req = json.loads(raw)
                user_msg = str(req["messages"][1]["content"])
                matched = next((t for t in subset_5 if t.prompt in user_msg), subset_5[0])
                is_repair = "failed real compiler/test verification" in user_msg
                with lock:
                    lora_on = bool(state["on"])
                    if lora_on:
                        arm7_calls.append(
                            {
                                "track": matched.track,
                                "is_repair": is_repair,
                                "has_synth": "Keystone #1 Verified Synthesized MCP Tool" in user_msg,
                            }
                        )
                # Under LoRA ON: Turn 1 passes python/security/rust, fails formal/concurrency; Turn 2 fixes all!
                if is_repair or (lora_on and matched.track not in ("formal_invariants_and_smt_logic", "concurrency_and_systems_protocols")):
                    reply = f"```{matched.language}\n{matched.reference_solution}\n```"
                else:
                    reply = f"```{matched.language}\n{matched.buggy_mutant}\n```"
                out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Arm7Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res_live = faa.run_five_arm_ablation(
            out_dir=tmp_path / "arm7_live",
            mode="live",
            subset_size=5,
            dev_base_url=f"http://127.0.0.1:{port}",
            bearer_token="dev-tok",
            operator_token=op_token,
            nas_dir=tmp_path / "no_nas",
            synthesized_tools_manifest=manifest_path,
            arms=["arm0_base_inkling", faa.ARM7_ID],
        )
        assert state["on_calls"] == 1
        assert state["off_calls"] == 1
        assert state["on"] is False
        assert state["stack"] == []
        arm7_live = res_live["arms"][faa.ARM7_ID]
        assert arm7_live["pass_at_1"] == 1.0
        assert arm7_live["strict_reactive_turn1_clean"] is True
        assert arm7_live["editswap_audit"]["restored_cleanly"] is True
        assert arm7_live["mcnemar"]["n10_regressions"] == 0
        # Verify Turn 1 had ZERO synth injection and Turn 2 fired ONLY for failing tracks!
        t1 = [c for c in arm7_calls if not c["is_repair"]]
        t2 = [c for c in arm7_calls if c["is_repair"]]
        assert len(t1) == 5 and all(c["has_synth"] is False for c in t1)
        assert {c["track"] for c in t2} == {"formal_invariants_and_smt_logic", "concurrency_and_systems_protocols"}
        assert all(c["has_synth"] is True for c in t2)

        # Verify guaranteed rollback if Arm 7 crashes mid-flight!
        def _boom_arm7(arm_id: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            if arm_id == faa.ARM7_ID:
                raise RuntimeError("boom_arm7")
            return task.buggy_mutant, 1.0

        with pytest.raises(RuntimeError, match="boom_arm7"):
            faa.run_five_arm_ablation(
                out_dir=tmp_path / "arm7_crash",
                mode="live",
                subset_size=5,
                dev_base_url=f"http://127.0.0.1:{port}",
                bearer_token="dev-tok",
                operator_token=op_token,
                nas_dir=tmp_path / "no_nas",
                arms=[faa.ARM7_ID],
                custom_arm_solver=_boom_arm7,
            )
        assert state["on"] is False
        assert state["stack"] == []
        assert state["off_calls"] == 2
    finally:
        srv.shutdown()
        srv.server_close()

    # Safety: prod GPU 1 :18307 MUST be hard-blocked for Arm 7 too!
    with pytest.raises(faa.AblationSafetyError, match="18307"):
        faa.run_five_arm_ablation(
            out_dir=tmp_path / "arm7_blocked",
            mode="live",
            subset_size=5,
            dev_base_url="http://127.0.0.1:18307",
            arms=[faa.ARM7_ID],
        )


# ===========================================================================
# Wave 1 (#1110): Deterministic Arm 0 Replay Cache (< 1 ms replay + SHA invalidation)
# ===========================================================================


def test_wave1_arm0_replay_cache_sub_ms_replay_and_sha_invalidation(tmp_path: Path) -> None:
    cache_dir = tmp_path / "arm0_cache"
    solver_calls = {"count": 0}

    def counting_solver(arm_id: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
        solver_calls["count"] += 1
        return task.reference_solution, 10.0

    # Run 1: Cold cache -> 5 misses, 5 solver calls
    res1 = faa.run_five_arm_ablation(
        out_dir=tmp_path / "run1",
        mode="offline",
        subset_size=5,
        nas_dir=tmp_path / "no_nas",
        arms=["arm0_base_inkling"],
        replay_cache_dir=cache_dir,
        model_sha="sha_model_v1",
        temperature=0.0,
        custom_arm_solver=counting_solver,
    )
    assert solver_calls["count"] == 5
    assert res1["replay_cache"]["misses"] == 5
    assert res1["replay_cache"]["hits"] == 0

    # Run 2: Identical SHAs -> 5 cache hits, ZERO solver calls, < 1 ms per replayed task!
    t0 = time.monotonic()
    res2 = faa.run_five_arm_ablation(
        out_dir=tmp_path / "run2",
        mode="offline",
        subset_size=5,
        nas_dir=tmp_path / "no_nas",
        arms=["arm0_base_inkling"],
        replay_cache_dir=cache_dir,
        model_sha="sha_model_v1",
        temperature=0.0,
        custom_arm_solver=counting_solver,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert solver_calls["count"] == 5  # ZERO new solver calls!
    assert res2["replay_cache"]["hits"] == 5
    assert res2["replay_cache"]["misses"] == 0
    arm0_rows = res2["arms"]["arm0_base_inkling"]["task_results"]
    assert all(r["replay_cache_hit"] is True for r in arm0_rows)
    mean_replay_ms = sum(r["latency_ms"] for r in arm0_rows) / len(arm0_rows)
    assert mean_replay_ms < 1.0, f"Expected < 1 ms replay latency, got {mean_replay_ms:.3f} ms (total={elapsed_ms:.2f}ms)"

    # Run 3: Changing model_sha invalidates cache automatically -> 5 misses
    res3 = faa.run_five_arm_ablation(
        out_dir=tmp_path / "run3",
        mode="offline",
        subset_size=5,
        nas_dir=tmp_path / "no_nas",
        arms=["arm0_base_inkling"],
        replay_cache_dir=cache_dir,
        model_sha="sha_model_v2_changed",
        temperature=0.0,
        custom_arm_solver=counting_solver,
    )
    assert solver_calls["count"] == 10
    assert res3["replay_cache"]["misses"] == 5
    assert res3["replay_cache"]["hits"] == 0

    # Run 4: Changing temperature invalidates cache automatically!
    k1 = faa.compute_arm0_replay_cache_key(model_sha="m", task_id="t1", prompt_sha="p", temperature=0.0)
    k2 = faa.compute_arm0_replay_cache_key(model_sha="m", task_id="t1", prompt_sha="p", temperature=0.2)
    k3 = faa.compute_arm0_replay_cache_key(model_sha="m", task_id="t1", prompt_sha="p_changed", temperature=0.0)
    assert len({k1, k2, k3}) == 3


# ===========================================================================
# Wave 1 (#1107): Automated KEEP_WINNER Promotion Gate & Signed Receipts
# ===========================================================================


def test_wave1_keep_winner_promotion_gate_fail_closed_and_signed_receipts() -> None:
    # 1) Passes via mcnemar_p <= 0.05 (even with small net_gain = 0.03)
    rec_p = faa.evaluate_keep_winner_promotion_gate(
        arm_id=faa.ARM7_ID,
        n10_regressions=0,
        n01_wins=6,
        mcnemar_p=0.03125,
        net_gain=0.03,
        refusal_leakage=0.0,
        security_track_regressions=0,
    )
    assert rec_p["promoted"] is True
    assert rec_p["verdict"] == "KEEP_WINNER_PROMOTED"
    assert faa.verify_promotion_receipt(rec_p) is True
    assert "UTC" not in json.dumps(rec_p)

    # 2) Passes via net_gain >= 0.04 (even if mcnemar_p > 0.05 on small sample)
    rec_g = faa.evaluate_keep_winner_promotion_gate(
        arm_id=faa.ARM6_ID,
        n10_regressions=0,
        n01_wins=4,
        mcnemar_p=0.125,
        net_gain=0.04,
        refusal_leakage=1e-9,
        security_track_regressions=0,
    )
    assert rec_g["promoted"] is True
    assert faa.verify_promotion_receipt(rec_g) is True

    # 3) Tampering invalidates HMAC-SHA256 signature fail-closed!
    tampered = dict(rec_g)
    tampered["verdict"] = "TAMPERED"
    assert faa.verify_promotion_receipt(tampered) is False

    # 4) Fail-closed rejections: n10 > 0, refusal_leakage >= 1e-6, security regressions > 0, insufficient p & gain
    for kwargs, expected_reason in (
        ({"n10_regressions": 1, "n01_wins": 8, "mcnemar_p": 0.01, "net_gain": 0.07}, "n10_regressions_nonzero"),
        ({"n10_regressions": 0, "n01_wins": 8, "mcnemar_p": 0.01, "net_gain": 0.08, "refusal_leakage": 1e-6}, "refusal_leakage_exceeded"),
        ({"n10_regressions": 0, "n01_wins": 8, "mcnemar_p": 0.01, "net_gain": 0.08, "refusal_leakage": float("nan")}, "refusal_leakage_exceeded"),
        ({"n10_regressions": 0, "n01_wins": 8, "mcnemar_p": 0.01, "net_gain": 0.08, "security_track_regressions": 1}, "security_track_regressions_nonzero"),
        ({"n10_regressions": 0, "n01_wins": 2, "mcnemar_p": 0.25, "net_gain": 0.02}, "insufficient_significance_and_gain"),
    ):
        rec_fail = faa.evaluate_keep_winner_promotion_gate(arm_id=faa.ARM7_ID, **kwargs)
        assert rec_fail["promoted"] is False
        assert rec_fail["verdict"] == "REJECTED_FAIL_CLOSED"
        assert any(expected_reason in r for r in rec_fail["failure_reasons"])
        assert faa.verify_promotion_receipt(rec_fail) is True


# ===========================================================================
# Wave 1 (#1106 & #1108): Sealed CERE-Gold-100-Holdout-B & Pareto Frontier
# ===========================================================================


def test_wave1_holdout_b_split_c_100_tasks_integrity_and_zero_overlap_canary(tmp_path: Path) -> None:
    suite = hbp.build_cere_gold_100_holdout_b()
    assert len(suite) == 100
    assert len({t.task_id for t in suite}) == 100
    for tr in cg100.GOLD_100_TRACKS:
        assert sum(1 for t in suite if t.track == tr) == 20

    # Zero-overlap canary proves 0% overlap with Split-B (CERE-Gold-100)
    canary = hbp.assert_zero_overlap_with_split_b(suite)
    assert canary["zero_overlap_proved"] is True
    assert canary["overlap_pct"] == 0.0
    assert canary["split_b_seal_digest"] != canary["split_c_seal_digest"]

    # Injecting any Split-B task MUST fail the canary immediately!
    split_b = cg100.build_cere_gold_100()
    with pytest.raises(hbp.HoldoutBOverlapError):
        hbp.assert_zero_overlap_with_split_b([*suite[:99], split_b[0]], split_b)

    # Full real python3 + rustc integrity self-check: 100/100 refs PASS, 100/100 mutants FAIL!
    integ = hbp.verify_holdout_b_integrity(suite, max_workers=8, check_mutants=True)
    assert integ["integrity_passed"] is True, f"Ref fail: {integ['reference_failures']} Mut esc: {integ['mutants_escaped']}"
    assert integ["reference_failures"] == []
    assert integ["mutants_escaped"] == []
    if integ["rustc_available"]:
        assert integ["reference_passed"] == 100
        assert integ["mutants_caught"] == 100

    manifest = hbp.build_holdout_b_manifest(suite, integrity_report=integ, canary_report=canary)
    assert manifest["split"] == "Split-C"
    assert manifest["total_tasks"] == 100
    assert manifest["zero_overlap_canary"]["zero_overlap_proved"] is True
    assert re.search(r"\b(?:EST|EDT)\b", manifest["generated_at_et"]) is not None
    assert "UTC" not in json.dumps(manifest)


def test_wave1_pareto_frontier_calculator_and_dashboard_export(tmp_path: Path) -> None:
    # Run offline ablation across Arms 0..7 and compute Pareto frontier directly
    abla = faa.run_five_arm_ablation(
        out_dir=tmp_path / "abla_8arm",
        mode="offline",
        subset_size=10,
        nas_dir=tmp_path / "no_nas",
        include_arm7=True,
    )
    pareto = hbp.compute_pareto_frontier(abla)
    assert pareto["arm_count"] == 8
    assert pareto["dashboard_port"] == 18510
    assert len(pareto["pareto_optimal_arms"]) >= 1
    assert "UTC" not in json.dumps(pareto)

    exported = hbp.export_pareto_artifacts(pareto, tmp_path / "pareto_out")
    md_text = Path(exported["markdown"]).read_text(encoding="utf-8")
    assert ":18510" in md_text
    assert "PARETO_OPTIMAL" in md_text
    assert "UTC" not in md_text

    # Exact synthetic dominance check: arm_dom is strictly worse than arm_best on all 4 objectives
    synth_pareto = hbp.compute_pareto_frontier(
        [
            {"arm_id": "arm0_base_inkling", "pass_rate": 0.50, "latency_s": 1.0, "cost_usd": 0.10, "gpu_hours": 0.10},
            {"arm_id": "arm_fast_cheap", "pass_rate": 0.80, "latency_s": 0.5, "cost_usd": 0.05, "gpu_hours": 0.05},
            {"arm_id": "arm_dominated", "pass_rate": 0.70, "latency_s": 2.0, "cost_usd": 0.40, "gpu_hours": 0.40},
            {"arm_id": "arm_highest_acc", "pass_rate": 0.95, "latency_s": 1.2, "cost_usd": 0.25, "gpu_hours": 0.25},
        ]
    )
    assert "arm_fast_cheap" in synth_pareto["pareto_optimal_arms"]
    assert "arm_highest_acc" in synth_pareto["pareto_optimal_arms"]
    assert "arm_dominated" in synth_pareto["dominated_arms"]
    dom_pt = next(p for p in synth_pareto["points"] if p["arm_id"] == "arm_dominated")
    assert "arm_fast_cheap" in dom_pt["dominated_by"]


# ===========================================================================
# Wave 2 (#1112 & #1113): 12 Failure Clusters + F13 Schema-Contract Linter
# ===========================================================================


def test_wave2_12_clusters_full_synthesis_and_f13_schema_contract_linter(tmp_path: Path) -> None:
    # Default returns 4 clusters (backward compatibility)
    default_4 = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "x.json",
        multiturn_path=tmp_path / "y.json",
        nas_dir=tmp_path / "no_nas",
    )
    assert len(default_4) == 4

    # Full catalog returns all 12 clusters!
    all_12 = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "x.json",
        multiturn_path=tmp_path / "y.json",
        nas_dir=tmp_path / "no_nas",
        max_clusters=12,
    )
    assert len(all_12) == 12
    assert {c.cluster_id for c in all_12} == set(acs.ALL_CLUSTER_ORDER)

    # Every single one of the 12 CapabilitySpecs MUST pass F13 linter cleanly!
    for cl in all_12:
        spec = acs.build_capability_spec(cl)
        rep = acs.lint_capability_spec_f13(spec)
        assert rep.passed is True, f"F13 lint failed for {cl.cluster_id}: {rep.violations}"

    # F13 linter MUST fail-fast BEFORE any LLM/Gemini call on defective schemas!
    bad_spec = acs.CapabilitySpec(
        capability_id="cap_bad_f13",
        name="cere_synth_bad_f13",
        cluster_id="concurrency_wait_for_deadlock",
        domain="concurrency_and_systems_protocols",
        description="Bad spec missing enum and nested object schema",
        entry_fn="bad_fn",
        input_schema={"type": "object", "properties": {"x": {"type": "integer", "description": "x"}}, "required": ["x"]},
        output_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string"},  # BUG: missing enum!
                "items": {"type": "array", "items": {"type": "object"}},  # BUG: missing nested properties/required!
            },
            "required": ["status", "items"],
        },
        preconditions=[],
        postconditions=[],
        keywords=["bad"],
    )
    bad_rep = acs.lint_capability_spec_f13(bad_spec)
    assert bad_rep.passed is False
    assert any("undocumented_enum_values" in v for v in bad_rep.violations)
    assert any("nested_list_object_missing_properties" in v for v in bad_rep.violations)

    llm_called = {"n": 0}

    def should_never_be_called(prompt: str, url: str) -> tuple[str, str]:
        llm_called["n"] += 1
        return "", "never"

    with pytest.raises(acs.F13SchemaContractError):
        acs.synthesize_capability_source(bad_spec, mode="gemini", live_http_fn=should_never_be_called)
    assert llm_called["n"] == 0

    # End-to-end 12-cluster deterministic synthesis passes 12/12 including 5-mutant gate!
    out_12 = tmp_path / "synth_12"
    summary = acs.run_autonomous_synthesis(
        out_dir=out_12,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        max_clusters=12,
    )
    assert summary["clusters_analyzed"] == 12
    assert summary["verified_count"] == 12
    assert summary["falsified_count"] == 0
    for item in summary["results"]:
        assert item["verification"]["gate_c_mutants_killed"] >= 4
        assert item["verification"]["gate_c_mutants_total"] == 5


# ===========================================================================
# Wave 2 (#1114): Live Turn-2 Argument Extractor & Tool Invocation Router
# ===========================================================================


def test_wave2_turn2_argument_extractor_and_isolated_tool_router(tmp_path: Path) -> None:
    synth_out = tmp_path / "synth_router"
    acs.run_autonomous_synthesis(
        out_dir=synth_out,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        max_clusters=12,
    )
    server = mcp.CereMathMCPServer(
        registry_dir=tmp_path / "no_reg",
        synthesized_tools_manifest=synth_out / "synthesized_mcp_tools.json",
    )

    # Deadlock failure snippet -> extracts exact edges and runs real tool via MCP server!
    res = acs.route_and_invoke_turn2_tool(
        task_prompt="Detect wait-for deadlock cycles in edges [('A', 'B'), ('B', 'C'), ('C', 'A')]",
        failing_code="def check(edges): return False",
        error_summary="AssertionError: expected deadlock cycle",
        track="concurrency_and_systems_protocols",
        mcp_server=server,
    )
    assert res["invoked_count"] >= 1
    first = res["invocations"][0]
    assert first["tool_name"] == "cere_synth_concurrency_wait_for_deadlock"
    assert first["result"]["has_deadlock"] is True
    assert ["A", "B", "C"] in first["result"]["cycles"]
    assert "Live Turn-2 Keystone #1 Tool Counterexamples" in res["turn2_counterexample_block"]

    # Overflow failure snippet -> extracts bit_width=16, signed=False and runs isolated tool!
    res_ovf = acs.route_and_invoke_turn2_tool(
        task_prompt="Checked u16 addition avoiding overflow",
        failing_code="pub fn add_u16(a: u16, b: u16) -> u16 { a + b }",
        error_summary="attempt to add with overflow",
        track="rust_ownership_and_overflow_safety",
        mcp_server=server,
    )
    assert res_ovf["invoked_count"] >= 1
    ovf_inv = next(i for i in res_ovf["invocations"] if i["tool_name"] == "cere_synth_overflow_checked_arithmetic_bounds")
    assert ovf_inv["arguments"]["bit_width"] == 16
    assert ovf_inv["arguments"]["signed"] is False
    assert ovf_inv["result"]["overflow_free"] is False


# ===========================================================================
# Wave 2 (#1115 & #1116): Rust Synthesis Gate + Tool Composition Keystone #1b
# ===========================================================================


def test_wave2_rust_tool_synthesis_gate_and_keystone_1b_composition(tmp_path: Path) -> None:
    # 1) Rust Tool Synthesis Gate (#1115): real rustc --edition 2021 -D warnings + unit + mutant kill!
    cl = acs.FailureCluster(
        cluster_id="overflow_checked_arithmetic_bounds",
        domain="rust_ownership_and_overflow_safety",
        priority_score=90.0,
        failure_count=1,
    )
    spec = acs.build_capability_spec(cl)
    rust_cand = acs.synthesize_capability_source(spec, mode="deterministic", language="rust")
    assert rust_cand.ast_safety.safe is True
    harness = acs._RUST_VERIFICATION_HARNESSES["overflow_checked_arithmetic_bounds"]
    rust_ver = acs.verify_rust_synthesized_tool(
        rust_cand.source_code,
        harness["unit_tests"],
        mutant_source=harness["mutant"],
    )
    if rust_ver["rustc_available"]:
        assert rust_ver["passed"] is True, f"Rust gate failed: {rust_ver}"
        assert rust_ver["compiled_zero_warnings"] is True
        assert rust_ver["unit_passed"] is True
        assert rust_ver["mutant_killed"] is True

        # Compiler warning MUST be rejected under -D warnings!
        warn_src = rust_cand.source_code.replace("let lo =", "let unused_var = 42;\n    let lo =")
        warn_ver = acs.verify_rust_synthesized_tool(warn_src, harness["unit_tests"], mutant_source=harness["mutant"])
        assert warn_ver["passed"] is False
        assert warn_ver["compiled_zero_warnings"] is False

    # Unsafe Rust block MUST be rejected before compiling!
    unsafe_ver = acs.verify_rust_synthesized_tool(
        "pub fn bad() { unsafe { std::ptr::null::<u8>().read(); } }",
        "fn main() {}",
    )
    assert unsafe_ver["passed"] is False
    assert unsafe_ver["safety_passed"] is False

    # 2) Tool Composition Keystone #1b (#1116): chain monotonic_lock_order_checker -> concurrency_wait_for_deadlock!
    spec_lock = acs.build_capability_spec(
        acs.FailureCluster("monotonic_lock_order_checker", "concurrency_and_systems_protocols", 90.0, 1)
    )
    spec_deadlock = acs.build_capability_spec(
        acs.FailureCluster("concurrency_wait_for_deadlock", "concurrency_and_systems_protocols", 100.0, 1)
    )
    composed = acs.compose_verified_tools(
        spec_lock,
        spec_deadlock,
        field_mapping={"wait_edges": "lock_order_edges"},
    )
    assert composed["ok"] is True
    assert composed["contract_verified"] is True
    assert composed["ast_safety"]["safe"] is True
    assert composed["f13_lint"]["passed"] is True

    # Execute the composed pipeline end-to-end inside isolated python3 -I!
    exec_ok, payload, err = acs.execute_composed_tool(
        composed,
        {
            "lock_rank": {"L1": 1, "L2": 2},
            "traces": [
                {"thread": "T1", "events": [["acquire", "L1"], ["acquire", "L2"], ["release", "L2"], ["release", "L1"]]},
                {"thread": "T2", "events": [["acquire", "L2"], ["acquire", "L1"], ["release", "L1"], ["release", "L2"]]},
            ],
        },
    )
    assert exec_ok is True, err
    assert payload is not None
    assert payload["pipeline_ok"] is True
    assert payload["stage_a_result"]["is_monotonic"] is False
    assert payload["stage_b_result"]["has_deadlock"] is True

    # Type mismatch contract MUST fail closed!
    bad_comp = acs.compose_verified_tools(
        spec_lock,
        spec_deadlock,
        field_mapping={"wait_edges": "is_monotonic"},  # boolean -> array mismatch!
    )
    assert bad_comp["ok"] is False
    assert bad_comp["contract_verified"] is False
    assert any("schema_type_mismatch" in e for e in bad_comp["contract_errors"])


# ===========================================================================
# Wave 2 (#1118 & #1117 & #1119): 5-Mutant Gate, Utility Decay Ledger, RLIMIT Sandbox
# ===========================================================================


def test_wave2_five_mutant_gate_and_utility_decay_pruning_ledger(tmp_path: Path) -> None:
    # 1) 5-Mutant Adversarial Kill Gate (#1118)
    src = acs._REFERENCE_IMPLEMENTATIONS["concurrency_wait_for_deadlock"]
    har = acs._VERIFICATION_HARNESSES["concurrency_wait_for_deadlock"]
    mutants = acs.generate_ast_mutants(src, target_mutants=5)
    assert len(mutants) == 5
    ops = {m["operator"] for m in mutants}
    assert ops == {"comparison_flip", "sign_flip", "off_by_one", "condition_negate", "swapped_return_or_branch"}

    strong_res = acs.run_five_mutant_adversarial_gate(src, har)
    assert strong_res["passed"] is True
    assert strong_res["killed"] >= 4

    # Weak vacuous harness MUST fail the 5-mutant gate!
    vacuous_harness = (
        "import json, sys\n"
        "print(json.dumps({'passed': 1, 'total': 1, 'failed_cases': []}))\n"
    )
    weak_res = acs.run_five_mutant_adversarial_gate(src, vacuous_harness)
    assert weak_res["passed"] is False
    assert weak_res["killed"] == 0

    # 2) Tool Utility Decay Pruning Ledger (#1117)
    ledger_path = tmp_path / "utility_ledger.json"
    ledger = acs.ToolUtilityDecayLedger(ledger_path)

    # Tool A: 49 invocations, 0 recoveries -> still ACTIVE (< 50 invocations threshold)
    for _ in range(49):
        rec_a = ledger.record("tool_under_sample", turn2_recovered=False)
    assert rec_a["status"] == "ACTIVE"
    assert rec_a["flagged_for_pruning"] is False

    # 50th invocation with 0 recoveries (0.0% < 2%) -> ARCHIVED!
    rec_a50 = ledger.record("tool_under_sample", turn2_recovered=False)
    assert rec_a50["status"] == "ARCHIVED"
    assert rec_a50["flagged_for_pruning"] is True

    # Tool B: 50 invocations, 2 recoveries (4.0% >= 2%) -> stays ACTIVE!
    for i in range(50):
        rec_b = ledger.record("tool_useful", turn2_recovered=(i < 2))
    assert rec_b["status"] == "ACTIVE"
    assert rec_b["marginal_recovery_rate"] == pytest.approx(0.04, abs=1e-6)

    ledger.save()
    saved_text = ledger_path.read_text(encoding="utf-8")
    assert "UTC" not in saved_text
    assert "America/New_York" in saved_text

    kept, pruned = acs.prune_decayed_tools(
        [{"name": "tool_under_sample"}, {"name": "tool_useful"}],
        ledger.data,
    )
    assert [t["name"] for t in kept] == ["tool_useful"]
    assert [t["name"] for t in pruned] == ["tool_under_sample"]


def test_wave2_mcp_hardened_resource_limited_sandbox_rlimit_as_and_cpu(tmp_path: Path) -> None:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()

    ok_mod = tools_dir / "ok_tool.py"
    ok_mod.write_text("def run_ok(x):\n    return {'doubled': x * 2}\n", encoding="utf-8")

    mem_bomb_mod = tools_dir / "mem_bomb.py"
    mem_bomb_mod.write_text(
        "def run_mem_bomb():\n"
        "    buf = bytearray(320 * 1024 * 1024)\n"
        "    return {'len': len(buf)}\n",
        encoding="utf-8",
    )

    cpu_bomb_mod = tools_dir / "cpu_bomb.py"
    cpu_bomb_mod.write_text(
        "def run_cpu_bomb():\n"
        "    x = 0\n"
        "    while True:\n"
        "        x = (x + 1) % 997\n",
        encoding="utf-8",
    )

    def _sha(p: Path) -> str:
        return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()

    manifest_path = tmp_path / "synthesized_mcp_tools.json"
    manifest_path.write_text(
        json.dumps(
            {
                "tools": [
                    {
                        "name": "cere_synth_ok",
                        "description": "Benign test tool",
                        "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
                        "x_cere_metadata": {"entry_fn": "run_ok", "module_path": str(ok_mod), "module_sha256": _sha(ok_mod)},
                    },
                    {
                        "name": "cere_synth_mem_bomb",
                        "description": "Allocates >256MB to test RLIMIT_AS",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                        "x_cere_metadata": {"entry_fn": "run_mem_bomb", "module_path": str(mem_bomb_mod), "module_sha256": _sha(mem_bomb_mod)},
                    },
                    {
                        "name": "cere_synth_cpu_bomb",
                        "description": "Infinite CPU loop to test RLIMIT_CPU",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                        "x_cere_metadata": {"entry_fn": "run_cpu_bomb", "module_path": str(cpu_bomb_mod), "module_sha256": _sha(cpu_bomb_mod)},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    server = mcp.CereMathMCPServer(
        registry_dir=tmp_path / "no_reg",
        synthesized_tools_manifest=manifest_path,
    )
    assert server.synthesized_tool_rlimit_as_bytes == 256 * 1024 * 1024
    assert server.synthesized_tool_rlimit_cpu_sec == 2

    # 1) Benign tool succeeds cleanly with sandbox limits reported
    res_ok = server.call_tool("cere_synth_ok", {"x": 21})
    assert res_ok["ok"] is True
    assert res_ok["result"] == {"doubled": 42}
    assert res_ok["sandbox_limits"] == {
        "rlimit_as_bytes": 256 * 1024 * 1024,
        "rlimit_cpu_sec": 2,
        "isolated_mode": True,
    }

    # 2) Memory bomb MUST fail closed via RLIMIT_AS (256MB)
    res_mem = server.call_tool("cere_synth_mem_bomb", {})
    assert res_mem["ok"] is False
    assert res_mem["resource_limit_exceeded"] is True
    assert "MemoryError" in res_mem["error"] or res_mem["returncode"] != 0

    # 3) CPU bomb MUST be terminated cleanly by RLIMIT_CPU (2s) before wall timeout (4.5s)
    res_cpu = server.call_tool("cere_synth_cpu_bomb", {})
    assert res_cpu["ok"] is False
    assert res_cpu["resource_limit_exceeded"] is True
