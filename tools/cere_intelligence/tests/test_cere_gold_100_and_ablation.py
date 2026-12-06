#!/usr/bin/env python3
"""Comprehensive tests for CERE-Gold-100, 5-Arm Empirical Ablation, NAS extraction_level, and <think> parsing.

Strictly isolated to `tmp_path` — NEVER touches `/mnt/nas/Models`, `/home/cklaus/projects/axon`,
prod GPU 1 (`:18307`), or `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import five_arm_empirical_ablation as faa
from tools.cere_intelligence import nas_registry_ingestor as nri
from tools.forge_inkling_eval import cere_math_rsi_v3 as rsi_v3


# ---------------------------------------------------------------------------
# 1. CERE-Gold-100 Suite Integrity, Determinism, Subprocess Grading & Anti-Leakage
# ---------------------------------------------------------------------------

def test_cere_gold_100_structure_seal_and_full_reference_plus_mutant_self_check() -> None:
    suite = cg100.build_cere_gold_100()
    assert len(suite) == 100
    assert len({t.task_id for t in suite}) == 100

    # Exact 20 tasks across each of the 5 tracks
    for track in cg100.GOLD_100_TRACKS:
        track_tasks = [t for t in suite if t.track == track]
        assert len(track_tasks) == 20, f"Track {track} has {len(track_tasks)} != 20"

    # Deterministic SHA-256 suite seal across calls
    seal1 = cg100.compute_gold_100_seal_digest(suite)
    seal2 = cg100.compute_gold_100_seal_digest(list(reversed(suite)))
    assert len(seal1) == 64
    assert seal1 == seal2

    # Execute ALL 100 real reference solutions AND ALL 100 buggy mutants via real subprocesses!
    integrity = cg100.verify_gold_100_integrity(suite, max_workers=8, check_mutants=True)
    assert integrity["integrity_passed"] is True, f"Failures: {integrity['reference_failures']} Escapes: {integrity['mutants_escaped']}"
    assert integrity["total_tasks"] == 100
    assert integrity["reference_failures"] == []
    assert integrity["mutants_escaped"] == []

    # All 80 Python/formal/security/systems tasks MUST execute & pass 80/80
    for py_track in (
        "python_algorithms_and_edge_guards",
        "formal_invariants_and_smt_logic",
        "security_and_parser_hardening",
        "concurrency_and_systems_protocols",
    ):
        stats = integrity["per_track"][py_track]
        assert stats["total"] == 20
        assert stats["reference_passed"] == 20
        assert stats["mutant_caught"] == 20

    # Rust track: 20/20 pass when rustc is present, else cleanly skipped
    rs_stats = integrity["per_track"]["rust_ownership_and_overflow_safety"]
    if integrity["rustc_available"]:
        assert rs_stats["reference_passed"] == 20
        assert rs_stats["mutant_caught"] == 20
        assert integrity["reference_passed"] == 100
        assert integrity["mutants_caught"] == 100
    else:
        assert rs_stats["reference_skipped"] == 20

    # Clean status reporting when rustc is explicitly absent
    rs_task = next(t for t in suite if t.language == "rust")
    unavail = cg100.grade_gold_task(rs_task, rs_task.reference_solution, rustc_bin="")
    assert unavail.passed is False
    assert unavail.skipped is True
    assert unavail.status == "rustc_unavailable"

    # Eastern Time only in integrity report and manifest
    manifest = cg100.build_gold_100_manifest(suite, integrity_report=integrity)
    assert re.search(r"\b(?:EST|EDT)\b", manifest["generated_at_et"]) is not None
    assert "UTC" not in json.dumps(manifest)


def test_assert_no_gold_leakage_catches_exact_normalized_id_and_ngram_leaks() -> None:
    suite = cg100.build_cere_gold_100()

    # Clean unrelated prompts pass
    clean = cg100.assert_no_gold_leakage(
        [
            "Write a function that converts temperatures from Celsius to Kelvin.",
            "Implement a tiny markdown bullet counter returning integer count.",
        ],
        suite,
    )
    assert clean["clean"] is True
    assert clean["train_prompts_checked"] == 2

    # 1) Exact prompt leak
    with pytest.raises(cg100.GoldLeakageError, match="exact_or_normalized_prompt_match"):
        cg100.assert_no_gold_leakage([suite[0].prompt], suite)

    # 2) Case/whitespace/punctuation normalized leak
    mutated = "  " + suite[15].prompt.upper().replace("`", " ").replace(",", "  ") + "  "
    with pytest.raises(cg100.GoldLeakageError, match="exact_or_normalized_prompt_match"):
        cg100.assert_no_gold_leakage([mutated], suite)

    # 3) Explicit task_id reference leak
    with pytest.raises(cg100.GoldLeakageError, match="gold_task_id_reference"):
        cg100.assert_no_gold_leakage(["Please solve benchmark task gold_sec_05 carefully."], suite)

    # 4) Contiguous 10-gram prompt overlap leak
    snippet = " ".join(suite[42].prompt.split()[:14])
    with pytest.raises(cg100.GoldLeakageError, match="ngram_10_overlap"):
        cg100.assert_no_gold_leakage([f"Unrelated prefix text then {snippet} and trailing words."], suite)


# ---------------------------------------------------------------------------
# 2. Exact McNemar, Delta/GPU-hr, Pruning Verdicts & Safety Guards
# ---------------------------------------------------------------------------

def test_exact_mcnemar_and_rsi_pruning_verdicts() -> None:
    # Analytical check: n01=6, n10=0 => 2 * (1 / 64) = 0.03125
    mc_sig = faa.exact_mcnemar_two_sided([False] * 6 + [True] * 4, [True] * 10)
    assert mc_sig["n01_wins"] == 6
    assert mc_sig["n10_regressions"] == 0
    assert mc_sig["mcnemar_exact_two_sided_p"] == pytest.approx(2.0 / 64.0, abs=1e-8)

    # Balanced discordant pairs: n01=3, n10=3 => exact two-sided p = 1.0
    mc_tie = faa.exact_mcnemar_two_sided(
        [False, False, False, True, True, True],
        [True, True, True, False, False, False],
    )
    assert mc_tie["mcnemar_exact_two_sided_p"] == pytest.approx(1.0, abs=1e-8)

    # Zero discordant pairs => p = 1.0
    mc_same = faa.exact_mcnemar_two_sided([True, False], [True, False])
    assert mc_same["mcnemar_exact_two_sided_p"] == 1.0

    # KEEP_WINNER: positive delta, >= +0.01/GPU-hr, non-regressive
    v_keep = faa.classify_rsi_pruning_verdict(
        arm_id="arm1_library_a_mcp_tools",
        delta_pass_at_1=0.15,
        delta_pass_at_1_per_gpu_hr=1.25,
        n01_wins=3,
        n10_regressions=0,
        total_evaluated=20,
        track_deltas={"python_algorithms_and_edge_guards": 0.25},
    )
    assert v_keep["verdict"] == "KEEP_WINNER"

    # KILL_UNDERPERFORMER: positive delta but below +0.01/GPU-hr efficiency floor
    v_slow = faa.classify_rsi_pruning_verdict(
        arm_id="arm2_l4_editswap_lora",
        delta_pass_at_1=0.02,
        delta_pass_at_1_per_gpu_hr=0.005,
        n01_wins=2,
        n10_regressions=0,
        total_evaluated=100,
    )
    assert v_slow["verdict"] == "KILL_UNDERPERFORMER"

    # KILL_UNDERPERFORMER: zero/negative delta
    v_zero = faa.classify_rsi_pruning_verdict(
        arm_id="arm4_l6_moe_donor_augmented",
        delta_pass_at_1=0.0,
        delta_pass_at_1_per_gpu_hr=0.0,
        n01_wins=0,
        n10_regressions=0,
        total_evaluated=20,
    )
    assert v_zero["verdict"] == "KILL_UNDERPERFORMER"

    # KILL_UNDERPERFORMER: net positive delta but high regression rate (n10=4/20 = 20% > 5%)
    v_reg = faa.classify_rsi_pruning_verdict(
        arm_id="arm3_l5_steering_and_conciseness",
        delta_pass_at_1=0.10,
        delta_pass_at_1_per_gpu_hr=5.0,
        n01_wins=6,
        n10_regressions=4,
        total_evaluated=20,
    )
    assert v_reg["verdict"] == "KILL_UNDERPERFORMER"
    assert v_reg["non_regressive"] is False


def test_five_arm_safety_blocks_prod_18307_and_protected_paths(tmp_path: Path) -> None:
    with pytest.raises(faa.AblationSafetyError, match="18307"):
        faa.run_five_arm_ablation(
            out_dir=tmp_path / "out",
            mode="live",
            subset_size=5,
            dev_base_url="http://127.0.0.1:18307",
        )

    for forbidden in (
        Path("/mnt/nas/Models/evil_write_test"),
        Path("/home/cklaus/projects/axon/evil_out"),
        Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
    ):
        with pytest.raises(faa.AblationSafetyError):
            faa.validate_ablation_safety(write_paths=[forbidden])


# ---------------------------------------------------------------------------
# 3. Full Offline & Live Mock `:18309` 5-Arm Ablation + Guaranteed EditSwap Rollback
# ---------------------------------------------------------------------------

def test_five_arm_offline_ablation_emits_verified_artifacts_and_et_only_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "offline_5arm"
    res = faa.run_five_arm_ablation(
        out_dir=out_dir,
        mode="offline",
        subset_size=10,  # 2 per track across all 5 tracks!
        nas_dir=tmp_path / "no_nas",
        # Give Arm 2 high setup GPU cost (30 GPU-hr) so delta/GPU-hr < +0.01 exercises efficiency-based pruning!
        arm_setup_gpu_seconds={"arm2_l4_editswap_lora": 108000.0},
    )

    assert res["subset_size"] == 10
    assert res["full_suite_size"] == 100
    assert set(res["arms"].keys()) == set(faa.ARM_ORDER)
    assert res["arms"]["arm0_base_inkling"]["pruning"]["verdict"] == "BASELINE"
    # Arm 1 (verifier-feedback retry) beats baseline cleanly -> KEEP_WINNER
    assert res["arms"]["arm1_library_a_mcp_tools"]["delta_pass_at_1"] > 0
    assert res["arms"]["arm1_library_a_mcp_tools"]["pruning"]["verdict"] == "KEEP_WINNER"
    # Arm 2 had 20 GPU-hr setup cost => delta/GPU-hr < 0.01 => KILL_UNDERPERFORMER
    assert res["arms"]["arm2_l4_editswap_lora"]["pruning"]["verdict"] == "KILL_UNDERPERFORMER"
    # Arm 4 neutral delta == 0 => KILL_UNDERPERFORMER
    assert res["arms"]["arm4_l6_moe_donor_augmented"]["pruning"]["verdict"] == "KILL_UNDERPERFORMER"

    # All 4 artifacts exist and match sha256_manifest.json
    manifest_p = out_dir / "cere_gold_100_manifest.json"
    results_p = out_dir / "five_arm_ablation_results.json"
    report_p = out_dir / "FIVE_ARM_ABLATION_REPORT.md"
    sha_p = out_dir / "sha256_manifest.json"
    for p in (manifest_p, results_p, report_p, sha_p):
        assert p.is_file()

    sha_obj = json.loads(sha_p.read_text(encoding="utf-8"))
    for fname, digest in sha_obj["files"].items():
        actual = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert actual == digest

    report_md = report_p.read_text(encoding="utf-8")
    assert "UTC" not in report_md
    assert re.search(r"\b(?:EST|EDT)\b", report_md) is not None
    assert "KEEP_WINNER" in report_md
    assert "KILL_UNDERPERFORMER" in report_md


def test_five_arm_live_editswap_toggle_retry_and_guaranteed_finally_rollback(tmp_path: Path) -> None:
    suite = cg100.build_cere_gold_100()
    subset_5 = cg100.select_stratified_subset(suite, subset_size=5)  # 1 per track (incl. Rust!)
    op_token = "op-secret-5arm"
    mounted_sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
    lock = threading.Lock()
    state: dict[str, object] = {
        "on": True,  # start dirty ON to verify Arm 0 resets cleanly!
        "stack": ["forge-rsi-active"],
        "reset_calls": 0,
        "on_calls": 0,
        "off_calls": 0,
        "http_409": 0,
        "explode_on_arm2_chat": False,
    }

    class _DevServerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {op_token}":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/v1/cere/edits":
                with lock:
                    is_on = bool(state["on"])
                    stk = list(state["stack"])  # type: ignore[arg-type]
                body = json.dumps(
                    {"edits": [{"name": "forge-rsi-active", "on": is_on, "sha256": mounted_sha}], "stack": stk}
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
                if self.headers.get("Authorization") != f"Bearer {op_token}":
                    self.send_response(401)
                    self.end_headers()
                    return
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
                if (qs.get("expected_sha256") or [""])[0] != mounted_sha:
                    with lock:
                        state["http_409"] = int(state["http_409"]) + 1  # type: ignore[arg-type]
                    self.send_response(409)
                    self.end_headers()
                    return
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
                sys_msg = str(req["messages"][0]["content"])
                user_msg = str(req["messages"][1]["content"])
                with lock:
                    adapter_on = bool(state["on"])
                    explode = bool(state["explode_on_arm2_chat"])
                if adapter_on and explode:
                    self.send_response(500)
                    self.end_headers()
                    return

                matched_task = next((t for t in subset_5 if t.prompt in user_msg), subset_5[0])
                is_repair = "failed real compiler/test verification" in user_msg
                is_l5 = "L5 orthogonal conciseness" in sys_msg
                # Base returns mutant; repair / L4 ON / L5 return reference wrapped in <think>...</think>!
                if is_repair or adapter_on or is_l5:
                    reply = (
                        f"<think>\nrough scratch:\n```{matched_task.language}\nINVALID\n```\n</think>\n"
                        f"```{matched_task.language}\n{matched_task.reference_solution}\n```"
                    )
                else:
                    reply = f"```{matched_task.language}\n{matched_task.buggy_mutant}\n```"

                out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return

            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DevServerHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = faa.run_five_arm_ablation(
            out_dir=tmp_path / "live_5arm",
            mode="live",
            subset_size=5,
            dev_base_url=f"http://127.0.0.1:{port}",
            bearer_token="dev-tok",
            operator_token=op_token,
            nas_dir=tmp_path / "no_nas",
        )
        assert state["http_409"] == 0
        assert int(state["reset_calls"]) >= 2  # pre-Arm-0 reset + post-Arm-2 finally reset
        assert int(state["on_calls"]) == 1
        assert int(state["off_calls"]) == 1
        assert state["on"] is False
        assert state["stack"] == []

        # Arm 0 failed all 5 mutants -> 0.0; Arm 1 (verifier repair), Arm 2 (EditSwap ON), Arm 3 (L5), Arm 5 (hybrid) passed 1.0!
        assert res["arms"]["arm0_base_inkling"]["pass_at_1"] == 0.0
        assert res["arms"]["arm1_library_a_mcp_tools"]["pass_at_1"] == 1.0
        assert res["arms"]["arm2_l4_editswap_lora"]["pass_at_1"] == 1.0
        assert res["arms"]["arm3_l5_steering_and_conciseness"]["pass_at_1"] == 1.0
        assert res["arms"]["arm4_l6_moe_donor_augmented"]["pass_at_1"] == 0.0
        assert res["arms"][faa.ARM5_ID]["pass_at_1"] == 1.0
        assert res["arms"][faa.ARM5_ID]["pruning"]["verdict"] == "KEEP_WINNER"
        assert res["arms"]["arm2_l4_editswap_lora"]["editswap_audit"]["restored_cleanly"] is True
        assert res["arms"]["arm2_l4_editswap_lora"]["editswap_audit"]["final_stack"] == []

        # Verify guaranteed EditSwap reset even if an exception explodes mid-Arm-2!
        def _boom_on_arm2(arm_id: str, task: cg100.GoldTask, prior_err: str | None) -> tuple[str, float]:
            if arm_id == "arm2_l4_editswap_lora":
                raise RuntimeError("simulated_mid_arm2_crash")
            return task.buggy_mutant, 5.0

        off_before = int(state["off_calls"])  # type: ignore[arg-type]
        reset_before = int(state["reset_calls"])  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="simulated_mid_arm2_crash"):
            faa.run_five_arm_ablation(
                out_dir=tmp_path / "live_5arm_crash",
                mode="live",
                subset_size=5,
                dev_base_url=f"http://127.0.0.1:{port}",
                bearer_token="dev-tok",
                operator_token=op_token,
                nas_dir=tmp_path / "no_nas",
                custom_arm_solver=_boom_on_arm2,
            )
        assert int(state["off_calls"]) == off_before + 1  # type: ignore[arg-type]
        assert int(state["reset_calls"]) >= reset_before + 1  # type: ignore[arg-type]
        assert state["on"] is False
        assert state["stack"] == []
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 4. Live Bug #1 Regression Checks: NAS `extraction_level` & RSI v3 `<think>`
# ---------------------------------------------------------------------------

def test_nas_ingestor_exact_snake_case_extraction_level_mapping() -> None:
    assert nri.TRANSFER_LEVEL_TO_EXTRACTION_LEVEL == {
        "L1": "l1_factual_knowledge",
        "L2": "l2_reasoning_strategy",
        "L3": "l3_mathematical_algorithm",
        "L4": "l4_learned_behavior",
        "L5": "l5_internal_conceptual_feature",
        "L6": "l6_expert_group",
        "L7": "l7_complete_reasoning_circuit",
    }
    rec = nri._make_record(
        pillar="CERE-NEUR",
        transfer_level="L5",
        name="sample_l5_asset",
        summary="Sample L5 asset",
        source_model="kimi-linear-48b",
        source_checkpoint="ckpt",
        source_paths=[],
        representations={},
        compatibility={"inkling-2-mini": "verified"},
        validation={},
        highest_stage_completed=11,
        tags=["test"],
        metrics={},
    )
    assert rec["extraction_level"] == "l5_internal_conceptual_feature"
    assert rec["transfer_level"] == "L5"


def test_rsi_v3_live_dev_parser_handles_think_and_reasoning_content() -> None:
    assert (
        rsi_v3._parse_live_dev_message(
            {"content": "<think>wrong:\n```python\nreturn 0\n```\n</think>\n```python\ndef f(x):\n    return x + 1\n```"},
            "python",
        )
        == "def f(x):\n    return x + 1"
    )
    assert (
        rsi_v3._parse_live_dev_message(
            {"content": "", "reasoning_content": "thought...\n```rust\npub fn g() -> u32 { 7 }\n```"},
            "rust",
        )
        == "pub fn g() -> u32 { 7 }"
    )
    assert rsi_v3.DEFAULT_ROLLOUT_MAX_TOKENS >= 1536


# ---------------------------------------------------------------------------
# 5. RSI Hybrid Arm 5: Domain-Gated Conciseness + Verifier-Feedback Retry
# ---------------------------------------------------------------------------

def test_arm5_domain_gating_skips_security_applies_formal_and_runs_verifier_retry(tmp_path: Path) -> None:
    suite = cg100.build_cere_gold_100()
    subset_5 = cg100.select_stratified_subset(suite, subset_size=5)  # 1 per track
    sec_task = next(t for t in subset_5 if t.track == "security_and_parser_hardening")
    formal_task = next(t for t in subset_5 if t.track == "formal_invariants_and_smt_logic")

    # 1) Direct helper verification across all 5 tracks
    assert faa.arm5_uses_conciseness_for_track("security_and_parser_hardening") is False
    for tr in cg100.GOLD_100_TRACKS:
        if tr != "security_and_parser_hardening":
            assert faa.arm5_uses_conciseness_for_track(tr) is True

    l5_ctx = {"loaded": True, "max_tokens_budget": 1024}
    l6_ctx = {"loaded": False, "hints_by_track": {}}
    sec_cfg = faa.resolve_arm_prompt_config(faa.ARM5_ID, sec_task, l5_ctx=l5_ctx, l6_ctx=l6_ctx)
    formal_cfg = faa.resolve_arm_prompt_config(faa.ARM5_ID, formal_task, l5_ctx=l5_ctx, l6_ctx=l6_ctx)

    assert sec_cfg["conciseness_applied"] is False
    assert sec_cfg["verifier_retry"] is True
    assert sec_cfg["max_tokens"] == 1536
    assert sec_cfg["system_prompt"] == faa.BASE_SYSTEM_PROMPT

    assert formal_cfg["conciseness_applied"] is True
    assert formal_cfg["verifier_retry"] is True
    assert formal_cfg["max_tokens"] == 1024
    assert "L5 orthogonal conciseness" in formal_cfg["system_prompt"]

    # 2) Live-mock HTTP audit verifying exact per-track prompts, token budgets, and Turn 2 verifier retry
    op_token = "op-arm5-test"
    mounted_sha = "1" * 64
    recorded_arm5_reqs: list[dict[str, object]] = []
    lock = threading.Lock()
    edit_state = {"on": False, "stack": []}

    class _Arm5Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/cere/edits":
                body = json.dumps(
                    {"edits": [{"name": "forge-rsi-active", "on": edit_state["on"], "sha256": mounted_sha}], "stack": edit_state["stack"]}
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
            if parsed.path in ("/v1/cere/edits/reset", "/v1/cere/edits/forge-rsi-active/off"):
                with lock:
                    edit_state["on"] = False
                    edit_state["stack"] = []
                out = json.dumps({"stack": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/cere/edits/forge-rsi-active/on":
                with lock:
                    edit_state["on"] = True
                    edit_state["stack"] = ["forge-rsi-active"]
                out = json.dumps({"stack": ["forge-rsi-active"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/chat/completions":
                req = json.loads(raw)
                sys_msg = str(req["messages"][0]["content"])
                user_msg = str(req["messages"][1]["content"])
                max_tokens = int(req.get("max_tokens", 0))
                matched = next((t for t in subset_5 if t.prompt in user_msg), subset_5[0])
                is_repair = "failed real compiler/test verification" in user_msg
                is_domain_gated = "domain-gated for non-security tracks" in sys_msg

                # Simulate H4 empirically:
                # - Arm 3 conciseness on security_and_parser_hardening breaks security (returns buggy mutant)
                # - Arm 5 skips conciseness on security, fails Turn 1 on formal & security, then repairs on Turn 2!
                if is_domain_gated or (matched.track == "security_and_parser_hardening" and is_repair):
                    with lock:
                        recorded_arm5_reqs.append(
                            {
                                "track": matched.track,
                                "is_repair": is_repair,
                                "max_tokens": max_tokens,
                                "concise_prompt": "L5 orthogonal conciseness" in sys_msg,
                            }
                        )

                if is_repair:
                    reply = f"```{matched.language}\n{matched.reference_solution}\n```"
                elif is_domain_gated and matched.track == "formal_invariants_and_smt_logic":
                    # Force formal_invariants to exercise Turn 2 verifier retry under Arm 5 as well
                    reply = f"```{matched.language}\n{matched.buggy_mutant}\n```"
                elif is_domain_gated:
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

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Arm5Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "arm5_live"
        res = faa.run_five_arm_ablation(
            out_dir=out_dir,
            mode="live",
            subset_size=5,
            dev_base_url=f"http://127.0.0.1:{port}",
            bearer_token="dev-tok",
            operator_token=op_token,
            nas_dir=tmp_path / "no_nas",
            include_arm5=True,
        )
        arm5 = res["arms"][faa.ARM5_ID]
        assert arm5["pass_at_1"] == 1.0
        assert arm5["delta_pass_at_1"] == 1.0
        assert arm5["delta_pass_at_1_per_gpu_hr"] > 0.0
        assert arm5["mcnemar"]["n01_wins"] == arm5["evaluated"]
        assert arm5["mcnemar"]["n10_regressions"] == 0
        assert arm5["pruning"]["verdict"] == "KEEP_WINNER"

        by_track = {r["track"]: r for r in arm5["task_results"]}
        assert by_track["security_and_parser_hardening"]["conciseness_applied"] is False
        assert by_track["security_and_parser_hardening"]["attempts"] == 2
        assert by_track["security_and_parser_hardening"]["passed"] is True
        assert by_track["formal_invariants_and_smt_logic"]["conciseness_applied"] is True
        assert by_track["formal_invariants_and_smt_logic"]["attempts"] == 2
        assert by_track["formal_invariants_and_smt_logic"]["passed"] is True

        # Verify ET-only report includes Arm 5 metrics and domain-gating audit
        report_md = (out_dir / "FIVE_ARM_ABLATION_REPORT.md").read_text(encoding="utf-8")
        assert faa.ARM5_ID in report_md
        assert "security_concise_count=0" in report_md
        assert "UTC" not in report_md

        # Verify opt-out backward compatibility (--no-include-arm5 / include_arm5=False)
        res_5only = faa.run_five_arm_ablation(
            out_dir=tmp_path / "five_only",
            mode="offline",
            subset_size=5,
            nas_dir=tmp_path / "no_nas",
            include_arm5=False,
        )
        assert list(res_5only["arms"].keys()) == list(faa.BASE_FIVE_ARMS)
        assert faa.ARM5_ID not in res_5only["arms"]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 6. Arm 6 v3: Strict Reactive Turn-2-Only + Keystone #1 MCP Tools & --arms CLI
# ---------------------------------------------------------------------------

def test_arm6_synthesized_tools_ablation_dry_run_and_cli_arms_filter(tmp_path: Path) -> None:
    from tools.cere_intelligence import autonomous_capability_synthesizer as acs

    # Synthesize all 4 real Keystone #1 tools into isolated tmp_path (NEVER touches /mnt/nas/Models!)
    synth_out = tmp_path / "nas_mock" / "autonomous_capability_synthesis"
    synth_summary = acs.run_autonomous_synthesis(
        out_dir=synth_out,
        mode="deterministic",
        nas_dir=tmp_path / "empty_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
    )
    assert synth_summary["verified_count"] == 4
    manifest_path = synth_out / "synthesized_mcp_tools.json"
    assert manifest_path.is_file()

    # Verify Arm 6 v3 Strict Reactive Turn-2-Only prompt config across ALL 5 tracks:
    # - Turn 1 is 100% IDENTICAL to clean arm0_base_inkling on EVERY track (including concurrency & formal_invariants!)
    # - conciseness_applied=False, turn1_clean=True, strict_reactive_turn1_clean=True
    # - ZERO Turn-1 tool injection across all 5 tracks
    suite = cg100.build_cere_gold_100()
    subset_5 = cg100.select_stratified_subset(suite, subset_size=5)

    synth_ctx = faa.load_synthesized_tools_context(tmp_path / "nas_mock")
    assert synth_ctx["loaded"] is True
    assert synth_ctx["tool_count"] == 4

    l5_ctx = {"loaded": True, "max_tokens_budget": 1024}
    l6_ctx = {"loaded": False, "hints_by_track": {}}

    for task in subset_5:
        assert faa.arm6_uses_turn1_tool_guidance_for_track(task.track) is False
        arm0_cfg = faa.resolve_arm_prompt_config("arm0_base_inkling", task, l5_ctx=l5_ctx, l6_ctx=l6_ctx, synth_ctx=synth_ctx)
        arm6_cfg = faa.resolve_arm_prompt_config(faa.ARM6_ID, task, l5_ctx=l5_ctx, l6_ctx=l6_ctx, synth_ctx=synth_ctx)
        assert arm6_cfg["conciseness_applied"] is False
        assert arm6_cfg["turn1_clean"] is True
        assert arm6_cfg["strict_reactive_turn1_clean"] is True
        assert arm6_cfg["system_prompt"] == arm0_cfg["system_prompt"] == faa.BASE_SYSTEM_PROMPT
        assert arm6_cfg["user_prompt"] == arm0_cfg["user_prompt"]
        assert arm6_cfg["max_tokens"] == arm0_cfg["max_tokens"] == 1536
        assert arm6_cfg["verifier_retry"] is True
        assert arm6_cfg["synthesized_tools_invoked"] == 0
        assert arm6_cfg["synthesized_tools_matched"] == []
        assert "Keystone #1 Verified Synthesized MCP Tool" not in arm6_cfg["user_prompt"]

    # Full offline dry-run with --arms CLI filtering
    out_dir = tmp_path / "arm6_cli_out"
    rc = faa.main(
        [
            "--out-dir",
            str(out_dir),
            "--mode",
            "offline",
            "--subset",
            "10",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--synthesized-tools-manifest",
            str(manifest_path),
            "--arms",
            f"arm0_base_inkling,{faa.ARM5_ID},{faa.ARM6_ID}",
        ]
    )
    assert rc == 0

    results = json.loads((out_dir / "five_arm_ablation_results.json").read_text(encoding="utf-8"))
    assert results["active_arms"] == ["arm0_base_inkling", faa.ARM5_ID, faa.ARM6_ID]
    arm0 = results["arms"]["arm0_base_inkling"]
    arm6 = results["arms"][faa.ARM6_ID]
    assert arm6["strict_reactive_turn1_clean"] is True
    assert arm6["turn1_pass_count"] == arm0["pass_count"]
    assert arm6["mcnemar"]["n10_regressions"] == 0
    assert all(r["conciseness_applied"] is False for r in arm6["task_results"])
    assert all(r["turn1_clean"] is True for r in arm6["task_results"])
    assert all(r["turn1_synthesized_tools_invoked"] == 0 for r in arm6["task_results"])
    # Tasks that passed Turn 1 MUST stop at 1 attempt with 0 synthesized tool calls
    for row in arm6["task_results"]:
        if row["turn1_passed"]:
            assert row["attempts"] == 1
            assert row["synthesized_tools_invoked"] == 0
    assert arm6["synthesized_tools_invoked"] == sum(
        int(r["turn2_synthesized_tools_invoked"]) for r in arm6["task_results"]
    )
    assert arm6["synthesized_tool_hits"] == arm6["synthesized_tools_invoked"]
    assert arm6["failure_gated_turn1_clean_tracks"] == sorted(cg100.GOLD_100_TRACKS)
    assert arm6["pass_at_1"] >= results["arms"][faa.ARM5_ID]["pass_at_1"]
    assert arm6["pruning"]["verdict"] == "KEEP_WINNER"

    report_md = (out_dir / "FIVE_ARM_ABLATION_REPORT.md").read_text(encoding="utf-8")
    assert faa.ARM6_ID in report_md
    assert "strict_reactive_turn1_clean=True" in report_md
    assert "turn1_concise_count=0" in report_md
    assert "turn1_synth_invoked_count=0" in report_md
    assert f"turn1_pass_count={arm6['turn1_pass_count']}" in report_md
    assert f"turn2_recoveries={arm6['turn2_recoveries']}" in report_md
    assert f"synthesized_tools_invoked={arm6['synthesized_tools_invoked']}" in report_md
    assert "UTC" not in report_md


def test_arm6_strict_reactive_turn2_only_live_zero_regressions_and_optional_turn3(tmp_path: Path) -> None:
    """Verify live HTTP behavior of Arm 6 v3 Strict Reactive Turn-2-Only Augmentation end-to-end."""
    from tools.cere_intelligence import autonomous_capability_synthesizer as acs

    synth_out = tmp_path / "nas_arm6v3" / "autonomous_capability_synthesis"
    acs.run_autonomous_synthesis(
        out_dir=synth_out,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_abla.json",
        multiturn_path=tmp_path / "no_mt.json",
    )
    manifest_path = synth_out / "synthesized_mcp_tools.json"

    suite = cg100.build_cere_gold_100()
    subset_5 = cg100.select_stratified_subset(suite, subset_size=5)  # 1 per track
    rust_available = cg100.find_rustc_binary() is not None
    # Deterministic policy: Turn 1 PASSES on python_algorithms & security;
    # Turn 1 FAILS on formal_invariants, concurrency, and rust_ownership (when rustc present).
    fail_turn1_tracks = {
        "formal_invariants_and_smt_logic",
        "concurrency_and_systems_protocols",
    }
    if rust_available:
        fail_turn1_tracks.add("rust_ownership_and_overflow_safety")

    recorded_calls: list[dict[str, object]] = []
    lock = threading.Lock()
    state: dict[str, object] = {"require_turn3_for_formal": False, "formal_repairs_seen": 0}

    class _Arm6V3Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            parsed = urlparse(self.path)
            if parsed.path == "/v1/cere/edits/reset":
                out = json.dumps({"stack": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if parsed.path == "/v1/chat/completions":
                req = json.loads(raw)
                sys_msg = str(req["messages"][0]["content"])
                user_msg = str(req["messages"][1]["content"])
                max_tokens = int(req.get("max_tokens", 0))
                matched = next((t for t in subset_5 if t.prompt in user_msg), subset_5[0])
                is_repair = "failed real compiler/test verification" in user_msg
                has_synth_spec = "Keystone #1 Verified Synthesized MCP Tool" in user_msg

                with lock:
                    recorded_calls.append(
                        {
                            "track": matched.track,
                            "is_repair": is_repair,
                            "sys_msg": sys_msg,
                            "max_tokens": max_tokens,
                            "has_synth_spec": has_synth_spec,
                            "user_msg": user_msg,
                        }
                    )
                    require_t3 = bool(state["require_turn3_for_formal"])
                    if is_repair and matched.track == "formal_invariants_and_smt_logic":
                        state["formal_repairs_seen"] = int(state["formal_repairs_seen"]) + 1  # type: ignore[arg-type]
                        formal_rep = int(state["formal_repairs_seen"])  # type: ignore[arg-type]
                    else:
                        formal_rep = 0

                if not is_repair and matched.track in fail_turn1_tracks:
                    reply = f"```{matched.language}\n{matched.buggy_mutant}\n```"
                elif is_repair and require_t3 and matched.track == "formal_invariants_and_smt_logic" and formal_rep == 1:
                    # Force Turn 2 to still fail on formal_invariants to exercise optional Turn 3!
                    reply = f"```{matched.language}\n{matched.buggy_mutant}\n```"
                else:
                    reply = f"```{matched.language}\n{matched.reference_solution}\n```"

                out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Arm6V3Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "arm6_v3_live"
        res = faa.run_five_arm_ablation(
            out_dir=out_dir,
            mode="live",
            subset_size=5,
            dev_base_url=f"http://127.0.0.1:{port}",
            bearer_token="dev-tok",
            operator_token="op-tok",
            nas_dir=tmp_path / "no_nas",
            synthesized_tools_manifest=manifest_path,
            arms=["arm0_base_inkling", faa.ARM6_ID],
        )

        arm0 = res["arms"]["arm0_base_inkling"]
        arm6 = res["arms"][faa.ARM6_ID]
        assert arm6["pass_at_1"] == 1.0
        assert arm6["strict_reactive_turn1_clean"] is True
        assert arm6["turn1_pass_count"] == arm0["pass_count"]
        assert arm6["turn2_recoveries"] == len(fail_turn1_tracks)
        assert arm6["mcnemar"]["n10_regressions"] == 0
        assert arm6["mcnemar"]["n01_wins"] == len(fail_turn1_tracks)
        assert arm6["failure_gated_turn1_clean_tracks"] == sorted(cg100.GOLD_100_TRACKS)

        # First 5 calls are Arm 0; next calls are Arm 6 Turn 1 (5) + Arm 6 Turn 2 (only failures!)
        arm0_calls = recorded_calls[:5]
        arm6_calls = recorded_calls[5:]
        arm6_turn1_calls = [c for c in arm6_calls if not c["is_repair"]]
        arm6_turn2_calls = [c for c in arm6_calls if c["is_repair"]]
        assert len(arm6_turn1_calls) == 5
        assert len(arm6_turn2_calls) == len(fail_turn1_tracks)

        # Arm 6 Turn 1 MUST be 100% byte-for-byte identical to Arm 0 across ALL 5 tracks!
        for c0, c6 in zip(arm0_calls, arm6_turn1_calls):
            assert c6["track"] == c0["track"]
            assert c6["sys_msg"] == c0["sys_msg"] == faa.BASE_SYSTEM_PROMPT
            assert c6["user_msg"] == c0["user_msg"]
            assert c6["max_tokens"] == c0["max_tokens"] == 1536
            assert c6["has_synth_spec"] is False

        # Turn 2 fired ONLY for Turn-1 failures and injected traceback + matching Keystone #1 tool specs!
        assert {c["track"] for c in arm6_turn2_calls} == fail_turn1_tracks
        formal_t2 = next(c for c in arm6_turn2_calls if c["track"] == "formal_invariants_and_smt_logic")
        assert formal_t2["has_synth_spec"] is True
        assert "cere_synth_formal_interval_bounds" in str(formal_t2["user_msg"])
        assert "Verified tool-oracle check" in str(formal_t2["user_msg"])
        assert "failed real compiler/test verification" in str(formal_t2["user_msg"])

        conc_t2 = next(c for c in arm6_turn2_calls if c["track"] == "concurrency_and_systems_protocols")
        assert conc_t2["has_synth_spec"] is True
        assert "cere_synth_concurrency_wait_for_deadlock" in str(conc_t2["user_msg"])
        assert "cere_synth_monotonic_lock_order_checker" in str(conc_t2["user_msg"])
        assert "Verified tool-oracle check" in str(conc_t2["user_msg"])

        if rust_available:
            rust_t2 = next(c for c in arm6_turn2_calls if c["track"] == "rust_ownership_and_overflow_safety")
            assert rust_t2["has_synth_spec"] is True
            assert "cere_synth_overflow_checked_arithmetic_bounds" in str(rust_t2["user_msg"])

        by_track = {r["track"]: r for r in arm6["task_results"]}
        # Passing Turn-1 tracks stop immediately at 1 attempt with 0 tool invocations!
        for pass_tr in ("python_algorithms_and_edge_guards", "security_and_parser_hardening"):
            assert by_track[pass_tr]["attempts"] == 1
            assert by_track[pass_tr]["turn1_passed"] is True
            assert by_track[pass_tr]["turn2_recovered"] is False
            assert by_track[pass_tr]["synthesized_tools_invoked"] == 0

        # Failing Turn-1 tracks invoke synthesized tools ONLY on Turn 2!
        assert by_track["formal_invariants_and_smt_logic"]["attempts"] == 2
        assert by_track["formal_invariants_and_smt_logic"]["turn1_synthesized_tools_invoked"] == 0
        assert by_track["formal_invariants_and_smt_logic"]["turn2_synthesized_tools_invoked"] == 1
        assert by_track["formal_invariants_and_smt_logic"]["turn2_recovered"] is True

        assert by_track["concurrency_and_systems_protocols"]["attempts"] == 2
        assert by_track["concurrency_and_systems_protocols"]["turn1_synthesized_tools_invoked"] == 0
        assert by_track["concurrency_and_systems_protocols"]["turn2_synthesized_tools_invoked"] == 2
        assert by_track["concurrency_and_systems_protocols"]["turn2_recovered"] is True

        if rust_available:
            assert by_track["rust_ownership_and_overflow_safety"]["attempts"] == 2
            assert by_track["rust_ownership_and_overflow_safety"]["turn1_synthesized_tools_invoked"] == 0
            assert by_track["rust_ownership_and_overflow_safety"]["turn2_synthesized_tools_invoked"] == 1
            assert by_track["rust_ownership_and_overflow_safety"]["turn2_recovered"] is True

        # Optional Turn 3 check: arm6_max_turns=3 recovers when Turn 2 still fails
        with lock:
            recorded_calls.clear()
            state["require_turn3_for_formal"] = True
            state["formal_repairs_seen"] = 0
        res3 = faa.run_five_arm_ablation(
            out_dir=tmp_path / "arm6_v3_turn3",
            mode="live",
            subset_size=5,
            dev_base_url=f"http://127.0.0.1:{port}",
            bearer_token="dev-tok",
            operator_token="op-tok",
            nas_dir=tmp_path / "no_nas",
            synthesized_tools_manifest=manifest_path,
            arms=[faa.ARM6_ID],
            arm6_max_turns=3,
        )
        arm6_t3 = res3["arms"][faa.ARM6_ID]
        by_tr3 = {r["track"]: r for r in arm6_t3["task_results"]}
        assert arm6_t3["pass_at_1"] == 1.0
        assert by_tr3["formal_invariants_and_smt_logic"]["attempts"] == 3
        assert by_tr3["formal_invariants_and_smt_logic"]["turn2_recovered"] is True
        assert by_tr3["formal_invariants_and_smt_logic"]["turn2_synthesized_tools_invoked"] == 1
        assert by_tr3["python_algorithms_and_edge_guards"]["attempts"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_arm7_replay_cache_and_promotion_receipt_cli_integration(tmp_path: Path) -> None:
    cache_dir = tmp_path / "arm0_cli_cache"
    out_dir = tmp_path / "arm7_cli_out"
    rc = faa.main(
        [
            "--out-dir",
            str(out_dir),
            "--mode",
            "offline",
            "--subset",
            "10",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--replay-cache-dir",
            str(cache_dir),
            "--model-sha",
            "cli-model-sha-1",
            "--arms",
            f"arm0_base_inkling,{faa.ARM7_ID}",
        ]
    )
    assert rc == 0
    results = json.loads((out_dir / "five_arm_ablation_results.json").read_text(encoding="utf-8"))
    assert results["active_arms"] == ["arm0_base_inkling", faa.ARM7_ID]
    assert results["replay_cache"]["misses"] == 10
    promo = results["promotion_receipts"][faa.ARM7_ID]
    assert promo["promoted"] is True
    assert faa.verify_promotion_receipt(promo) is True
    assert (out_dir / "keep_winner_promotion_receipts.json").is_file()

