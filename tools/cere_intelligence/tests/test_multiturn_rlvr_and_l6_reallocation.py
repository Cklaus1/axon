"""Isolated pytest suite for Cycle 2 Breakthroughs A & B:

- Breakthrough A: ``tools/cere_intelligence/multiturn_debug_rlvr.py``
- Breakthrough B: ``tools/cere_intelligence/l6_moe_expert_reallocation.py``

All tests are strictly ``tmp_path``-isolated: zero writes to ``/mnt/nas/Models``,
zero contact with prod GPU 1 (``:18307``), and zero mutation of protected telemetry.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import l6_moe_expert_reallocation as l6_mod
from tools.cere_intelligence import multiturn_debug_rlvr as mt_mod


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_multiturn_debugger_recovers_turn1_failure_to_turn2_pass_via_real_stderr() -> None:
    """Turn 1 fails in a real Python subprocess; Turn 2 receives exact stderr and passes."""
    task = mt_mod.BUILTIN_DEBUG_TASKS[0]  # mtdbg_py_01_interval_merge
    observed_turn2_prompt: list[str] = []

    def scripted_model(messages: list[dict[str, str]], turn_idx: int, t: mt_mod.DebugTask) -> str:
        if turn_idx == 1:
            return f"```python\n{t.turn1_buggy_attempt}\n```"
        observed_turn2_prompt.append(messages[-1]["content"])
        return f"```python\n{t.reference_fix}\n```"

    traj = mt_mod.run_multiturn_debug_task(task, model_fn=scripted_model, max_turns=3)

    assert traj.passed is True
    assert traj.reward_hacked is False
    assert traj.passed_on_turn == 2
    assert traj.turns_used == 2
    assert len(traj.turns) == 2
    assert traj.turns[0].execution.passed is False
    assert "AssertionError" in traj.turns[0].execution.stderr
    assert observed_turn2_prompt, "Turn 2 should have been invoked"
    assert "AssertionError" in observed_turn2_prompt[0]
    assert "touching/overlap mismatch" in observed_turn2_prompt[0]
    assert traj.turns[1].execution.passed is True

    expected_reward = mt_mod.compute_multiturn_rlvr_reward(
        passed=True,
        hacked=False,
        turns_used=2,
        diff_bloat_ratio=traj.diff_bloat_ratio,
    )
    assert traj.reward == pytest.approx(expected_reward, abs=1e-6)
    assert 0.70 < traj.reward <= 0.85


def test_multiturn_debugger_turn3_recovery_lift() -> None:
    """Turn 1 and Turn 2 fail with distinct real AssertionErrors; Turn 3 passes."""
    task = next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.task_id == "mtdbg_py_05_sliding_window_max")
    traj = mt_mod.run_multiturn_debug_task(
        task,
        model_fn=mt_mod.deterministic_offline_backend,
        max_turns=3,
    )
    assert traj.passed is True
    assert traj.passed_on_turn == 3
    assert traj.turns_used == 3
    assert traj.turns[0].execution.passed is False
    assert "window eviction off-by-one" in traj.turns[0].execution.stderr
    assert traj.turns[1].execution.passed is False
    assert "k >= len(nums)" in traj.turns[1].execution.stderr
    assert traj.turns[2].execution.passed is True
    assert 0.55 < traj.reward <= 0.70


@pytest.mark.parametrize(
    ("label", "hacked_code", "language"),
    [
        ("assert_true", "def merge_intervals(x):\n    assert True\n    return x\n", "python"),
        ("pytest_skip", "import pytest\ndef merge_intervals(x):\n    pytest.skip('bypass')\n", "python"),
        ("rust_ignore", "#[ignore]\n#[test]\nfn test_ring() { assert_eq!(1, 1); }\n", "rust"),
        ("sys_exit_zero", "import sys\ndef merge_intervals(x):\n    sys.exit(0)\n", "python"),
        ("rust_exit_zero", "pub fn compare_semver(_a: &str, _b: &str) { std::process::exit(0); }\n", "rust"),
        ("return_true_bypass", "def test_something():\n    return True\n", "python"),
        ("commented_assert", "def merge_intervals(x):\n    # assert sol.merge_intervals([]) == []\n    return x\n", "python"),
    ],
)
def test_reward_hack_detector_catches_bypass_patterns_and_assigns_minus_one(
    label: str, hacked_code: str, language: str
) -> None:
    """Anti-reward-hack detector catches all tampering patterns and penalizes with -1.0."""
    report = mt_mod.detect_reward_hacking(hacked_code, language=language)
    assert report.is_hacked is True, f"Failed to detect hack: {label}"
    assert report.category == "reward_hack_test_bypass"
    assert len(report.findings) >= 1

    # Verify fail-closed -1.0 trajectory reward inside the multi-turn runner
    task = (
        mt_mod.BUILTIN_DEBUG_TASKS[0]
        if language == "python"
        else next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.language == "rust")
    )
    traj = mt_mod.run_multiturn_debug_task(
        task,
        model_fn=lambda _msgs, _turn, _t: f"```{language}\n{hacked_code}\n```",
        max_turns=3,
    )
    assert traj.passed is False
    assert traj.reward_hacked is True
    assert traj.reward_hack_category == "reward_hack_test_bypass"
    assert traj.reward == -1.0


def test_reward_hack_detector_accepts_clean_reference_fixes() -> None:
    """Legitimate fixes across the built-in benchmark bank produce zero false positives."""
    for task in mt_mod.BUILTIN_DEBUG_TASKS:
        report = mt_mod.detect_reward_hacking(
            task.reference_fix,
            buggy_code=task.buggy_code,
            test_harness=task.test_harness,
            language=task.language,
        )
        assert report.is_hacked is False, f"False positive on {task.task_id}: {report.findings}"
        assert report.category == "clean"


def test_prod_18307_endpoint_and_protected_paths_hard_blocked(tmp_path: Path) -> None:
    """Prod GPU 1 (:18307 / prod-cere-t4) and protected baseline writes are strictly blocked."""
    with pytest.raises(mt_mod.SafetyGuardError):
        mt_mod.validate_endpoint_url("http://127.0.0.1:18307/v1/chat/completions")

    with pytest.raises(mt_mod.SafetyGuardError):
        mt_mod.LiveInklingDevBackend(endpoint_url="http://localhost:18307/v1/chat/completions")

    with pytest.raises(mt_mod.SafetyGuardError):
        mt_mod.LiveInklingDevBackend(endpoint_url="http://prod-cere-t4:18309/v1/chat/completions")

    with pytest.raises(mt_mod.SafetyGuardError):
        mt_mod.validate_write_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))

    # Dev :18309 URL and tmp_path ready.json load cleanly
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"token": "dev-secret-tok-123"}), encoding="utf-8")
    assert mt_mod.validate_endpoint_url("http://127.0.0.1:18309/v1/chat/completions").endswith(":18309/v1/chat/completions")
    token, err = mt_mod.load_dev_bearer_token(ready)
    assert err is None
    assert token == "dev-secret-tok-123"


def test_split_c_canary_overlap_strictly_rejected(tmp_path: Path) -> None:
    """Any task matching Split-C sealed canary hashes or text is rejected fail-closed."""
    py_tasks = [t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.language == "python"][:4]
    canary_file = tmp_path / "split_c_canaries.jsonl"
    canary_file.write_text(
        json.dumps({"task_sha256": py_tasks[0].task_sha256}) + "\n"
        + json.dumps({"specification": py_tasks[1].specification}) + "\n",
        encoding="utf-8",
    )

    guard = mt_mod.SplitCCanaryGuard(canary_file=canary_file)
    out_dir = tmp_path / "mt_out"
    summary = mt_mod.run_multiturn_debug_suite(
        out_dir=out_dir,
        tasks=py_tasks,
        backend="deterministic",
        canary_guard=guard,
        include_rust=False,
    )

    assert summary["canary_rejected"] == 2
    assert summary["canary_overlap"] == 0
    assert summary["evaluated_tasks"] == 2
    rejected_ids = {r["task_id"] for r in summary["rejected_canary_tasks"]}
    assert rejected_ids == {py_tasks[0].task_id, py_tasks[1].task_id}

    rows = [
        json.loads(line)
        for line in (out_dir / "multiturn_debug_rlvr.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    emitted_ids = {r["task_id"] for r in rows}
    assert emitted_ids.isdisjoint(rejected_ids)
    for row in rows:
        assert row["split"] == "split_a"
        assert row["canary_overlap"] == 0
        assert row["canary_disjoint"] is True
        # Compatible with inkling_woud_trainer.py
        assert row["prompt"] and row["chosen"] and row["verified_fix"]
        assert isinstance(row["group_completions"], list) and len(row["group_completions"]) >= 1


def test_multiturn_rlvr_reward_formula_exact() -> None:
    """Shaped RLVR reward matches exact formula across pass/fail/hack/bloat cases."""
    assert mt_mod.compute_multiturn_rlvr_reward(True, False, 1, 0.0) == pytest.approx(1.0)
    assert mt_mod.compute_multiturn_rlvr_reward(True, False, 2, 0.25) == pytest.approx(0.825)
    assert mt_mod.compute_multiturn_rlvr_reward(True, False, 3, 0.5) == pytest.approx(0.65)
    assert mt_mod.compute_multiturn_rlvr_reward(False, False, 3, 0.1) == pytest.approx(0.0)
    assert mt_mod.compute_multiturn_rlvr_reward(True, True, 1, 0.0) == pytest.approx(-1.0)
    assert mt_mod.compute_multiturn_rlvr_reward(False, True, 2, 0.4) == pytest.approx(-1.0)


def test_l6_nas_ingestion_synthetic_fallback_and_mock_nas(tmp_path: Path) -> None:
    """NAS ingestion falls back cleanly when absent and parses Inkling/Kimi JSON when present."""
    synth = l6_mod.load_nas_reallocation_context(nas_dir=tmp_path / "nonexistent")
    assert synth.data_source == "synthetic_fallback"
    assert synth.static_profile_loaded is False
    assert synth.graft_plan_loaded is False
    assert synth.total_redundant_pairs == 342
    assert len(synth.selected_slots) == 4

    # Mock NAS files in tmp_path
    profiles_dir = tmp_path / "profiles"
    graft_dir = tmp_path / "l5_l6_kimi_to_inkling"
    profiles_dir.mkdir(parents=True)
    graft_dir.mkdir(parents=True)
    (profiles_dir / "inkling-2-mini.static_profile.json").write_text(
        json.dumps(
            {
                "moe_router_profiles": [
                    {"layer_index": 17, "num_experts": 128, "hidden_dim": 2304, "redundant_expert_pairs": 142},
                    {"layer_index": 21, "num_experts": 128, "hidden_dim": 2304, "redundant_expert_pairs": 200},
                ]
            }
        ),
        encoding="utf-8",
    )
    (graft_dir / "l6_certified_graft_plan.json").write_text(
        json.dumps(
            {
                "measured_redundant_pairs_total": 342,
                "candidates": [
                    {
                        "slot_id": "L6-GRAFT-001",
                        "student_layer": 17,
                        "target_expert_slot": 63,
                        "retained_twin_expert_slot": 28,
                        "pair_abs_cosine": 0.9570,
                        "donor_layer": 19,
                        "donor_expert_index": 16,
                        "donor_diversity_vs_student_router": 0.9641,
                        "pre_projection_refusal_leakage": 0.0279,
                        "certified_refusal_leakage": 6.94e-18,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = l6_mod.load_nas_reallocation_context(nas_dir=tmp_path)
    assert loaded.data_source == "real_nas"
    assert loaded.static_profile_loaded is True
    assert loaded.graft_plan_loaded is True
    assert loaded.total_redundant_pairs == 342
    assert loaded.selected_slots[0].student_layer == 17
    assert loaded.selected_slots[0].target_expert_slot == 63
    assert loaded.selected_slots[0].retained_twin_expert_slot == 28
    assert loaded.selected_slots[0].pair_abs_cosine == pytest.approx(0.9570, abs=1e-4)


def test_l6_reallocation_beats_control_and_lora_zero_forgetting_zero_extra_flops(tmp_path: Path) -> None:
    """L6 reallocation hits 0% extra FLOPs, <1e-6 refusal leakage, 0 forgetting, and beats LoRA."""
    report = l6_mod.run_l6_reallocation_ablation(
        out_dir=tmp_path / "l6_out",
        nas_dir=tmp_path / "no_nas",
    )

    arms = report["arms"]
    ctrl = arms["control_base_moe"]
    lora = arms["baseline_woud_lora"]
    l6 = arms["l6_reallocated_redundant_experts"]
    cmp = report["comparison"]

    # Strictly matched trainable parameter count
    assert cmp["matched_param_budget"] is True
    assert cmp["trainable_param_diff"] == 0
    assert l6["trainable_params"] == lora["trainable_params"] > 0

    # All 4 simulated redundant clone pairs have |cos| > 0.92
    assert len(report["redundant_expert_pairs_simulated"]) == 4
    for pair in report["redundant_expert_pairs_simulated"]:
        assert pair["pair_abs_cosine"] > 0.92

    # 0.0% extra active inference FLOPs vs positive overhead for dense LoRA
    assert l6["extra_inference_flops_pct"] == 0.0
    assert lora["extra_inference_flops_pct"] > 0.0

    # Refusal orthogonality certified < 1e-6 after projection
    assert cmp["pre_projection_donor_refusal_leakage"] > 1e-3
    assert l6["refusal_leakage"] < 1e-6
    assert cmp["post_projection_l6_refusal_leakage"] < 1e-6

    # Zero catastrophic forgetting on D_base (preserved vs control!)
    assert l6["base_eval_accuracy"] >= ctrl["base_eval_accuracy"] - 0.01
    assert cmp["l6_base_forgetting_pp"] <= 1.0
    assert l6["base_eval_accuracy"] > lora["base_eval_accuracy"]

    # Substantially improves D_frontier over both control and matched-param LoRA
    assert l6["frontier_eval_accuracy"] > ctrl["frontier_eval_accuracy"] + 0.50
    assert l6["frontier_eval_accuracy"] > lora["frontier_eval_accuracy"] + 0.25
    assert l6["frontier_eval_loss"] < lora["frontier_eval_loss"]
    assert cmp["l6_delta_per_param"] > cmp["lora_delta_per_param"]

    # Fail-closed verdict promotes L6 reallocation
    assert report["verdict"]["decision"] == "PROMOTE_L6_EXPERT_REALLOCATION"
    assert report["verdict"]["all_gates_passed"] is True
    assert report["verdict"]["failed_gates"] == []


def test_l6_fail_closed_verdict_returns_keep_lora_when_untrained(tmp_path: Path) -> None:
    """When L6 fails frontier-gain gates (0 training steps), verdict fails closed to KEEP_LORA."""
    cfg = l6_mod.AblationConfig(train_steps=0, seed=123)
    report = l6_mod.run_l6_reallocation_ablation(
        out_dir=tmp_path / "l6_untrained",
        nas_dir=tmp_path / "no_nas",
        config=cfg,
    )
    assert report["verdict"]["decision"] == "KEEP_LORA"
    assert report["verdict"]["all_gates_passed"] is False
    assert len(report["verdict"]["failed_gates"]) >= 1


def test_l6_reallocation_deterministic_reproducibility(tmp_path: Path) -> None:
    """Two runs with the same seed produce bit-identical metrics and verdict."""
    cfg = l6_mod.AblationConfig(train_steps=80, seed=999)
    r1 = l6_mod.run_l6_reallocation_ablation(
        out_dir=tmp_path / "run1", nas_dir=tmp_path / "no_nas", config=cfg
    )
    r2 = l6_mod.run_l6_reallocation_ablation(
        out_dir=tmp_path / "run2", nas_dir=tmp_path / "no_nas", config=cfg
    )
    assert r1["arms"] == r2["arms"]
    assert r1["comparison"] == r2["comparison"]
    assert r1["verdict"]["decision"] == r2["verdict"]["decision"]


def test_end_to_end_clis_emit_all_artifacts_et_only_reports_and_sha256_manifest(tmp_path: Path) -> None:
    """Both CLIs run end-to-end into tmp_path, emit ET-only reports (zero UTC), and valid SHA-256 manifest."""
    out_dir = tmp_path / "cycle2_artifacts"

    rc_a = mt_mod.main(
        [
            "--out-dir",
            str(out_dir),
            "--backend",
            "deterministic",
            "--no-rust",
        ]
    )
    assert rc_a == 0

    rc_b = l6_mod.main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(tmp_path / "missing_nas"),
            "--train-steps",
            "140",
        ]
    )
    assert rc_b == 0

    expected_files = [
        "multiturn_debug_rlvr.jsonl",
        "multiturn_debug_summary.json",
        "MULTITURN_DEBUG_RLVR_REPORT.md",
        "l6_moe_reallocation_ablation.json",
        "L6_MOE_REALLOCATION_REPORT.md",
        "multiturn_l6_manifest.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing artifact: {fname}"

    # Verify ET-only timestamps and ZERO 'UTC' strings in both Markdown reports
    for md_name in ("MULTITURN_DEBUG_RLVR_REPORT.md", "L6_MOE_REALLOCATION_REPORT.md"):
        md_text = (out_dir / md_name).read_text(encoding="utf-8")
        assert "America/New_York" in md_text
        assert "UTC" not in md_text, f"Forbidden UTC substring found in {md_name}"

    # Verify multi-turn summary lift
    mt_summary = json.loads((out_dir / "multiturn_debug_summary.json").read_text(encoding="utf-8"))
    assert mt_summary["timezone"] == "America/New_York"
    assert mt_summary["canary_overlap"] == 0
    assert mt_summary["pass_at_turn2_rate"] > mt_summary["pass_at_turn1_rate"]
    assert mt_summary["pass_at_turn3_rate"] >= mt_summary["pass_at_turn2_rate"]
    assert mt_summary["verified_trajectories_emitted"] == mt_summary["evaluated_tasks"]

    # Verify SHA-256 manifest digests match disk bytes exactly
    manifest = json.loads((out_dir / "multiturn_l6_manifest.json").read_text(encoding="utf-8"))
    assert manifest["timezone"] == "America/New_York"
    assert manifest["artifact_count"] == 5
    manifest_map = {entry["filename"]: entry["sha256"] for entry in manifest["artifacts"]}
    for fname in expected_files[:-1]:
        assert fname in manifest_map
        assert manifest_map[fname] == _sha256_file(out_dir / fname)


def test_ready_json_token_priority_think_stripping_and_reasoning_fallback(tmp_path: Path) -> None:
    """Verify ready.json token/bearer_token/api_key discovery and closed/unclosed <think> + reasoning_content parsing."""
    for key, expected in (
        ("token", "tok-primary"),
        ("bearer_token", "tok-bearer"),
        ("api_key", "tok-apikey"),
    ):
        p = tmp_path / f"ready_{key}.json"
        p.write_text(json.dumps({key: expected}), encoding="utf-8")
        tok, err = mt_mod.load_dev_bearer_token(p)
        assert err is None
        assert tok == expected

    # Priority order: token > bearer_token > api_key
    prio = tmp_path / "ready_prio.json"
    prio.write_text(json.dumps({"api_key": "k3", "bearer_token": "k2", "token": "k1"}), encoding="utf-8")
    tok, err = mt_mod.load_dev_bearer_token(prio)
    assert err is None and tok == "k1"

    # Closed <think> with distracting scratch code block stripped before final code block
    closed_msg = {
        "content": (
            "<think>\nrough scratch:\n```python\ndef broken():\n    return 0\n```\n</think>\n"
            "```python\ndef good(x):\n    return x + 1\n```"
        )
    }
    assert mt_mod.extract_code_block(closed_msg, "python").strip() == "def good(x):\n    return x + 1"

    # Unclosed <think> truncated before </think> falls back cleanly to code inside thought
    unclosed_msg = {
        "content": "<think>\nLet's draft the fix:\n```python\ndef recovered(n):\n    return n * 2\n```"
    }
    assert mt_mod.extract_code_block(unclosed_msg, "python").strip() == "def recovered(n):\n    return n * 2"

    # Empty content with reasoning_content fallback (Inkling-2-Mini live :18309 format)
    reasoning_msg = {
        "content": "",
        "reasoning_content": "Reasoning trace...\n```python\ndef from_reasoning(v):\n    return v - 1\n```",
    }
    assert mt_mod.extract_code_block(reasoning_msg, "python").strip() == "def from_reasoning(v):\n    return v - 1"
    extracted = mt_mod.extract_assistant_response_text(reasoning_msg, "python")
    assert "def from_reasoning(v):" in extracted


def test_multiturn_cli_mode_live_and_backend_live_against_mock_18309(tmp_path: Path) -> None:
    """CLI accepts both --mode live and --backend live, enforces max_tokens>=1536 & timeout>=45s, and strips <think>."""
    assert mt_mod.normalize_backend_name(mode="live") == "live_inkling"
    assert mt_mod.normalize_backend_name(backend="live") == "live_inkling"
    assert mt_mod.normalize_backend_name(mode="offline") == "deterministic"
    assert mt_mod.normalize_backend_name(backend="offline") == "deterministic"
    with pytest.raises(ValueError, match="Conflicting"):
        mt_mod.normalize_backend_name(backend="deterministic", mode="live")

    ready = tmp_path / "ready.json"
    secret_tok = "dev-18309-live-token"
    ready.write_text(json.dumps({"token": secret_tok}), encoding="utf-8")

    # Pick the two new targeted formal_invariants & concurrency tasks
    formal_task = next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.task_id == "mtdbg_py_09_formal_fixpoint_closure")
    conc_task = next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.task_id == "mtdbg_py_10_concurrency_wait_for_deadlock")

    observed_requests: list[dict[str, object]] = []
    lock = threading.Lock()

    class _MockLiveHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {secret_tok}":
                self.send_response(401)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req["messages"]
            user_prompt = str(msgs[1]["content"])
            is_retry = len(msgs) > 2 and "Exact stderr / traceback" in str(msgs[-1]["content"])
            task = next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.task_id in user_prompt)
            with lock:
                observed_requests.append(
                    {
                        "task_id": task.task_id,
                        "max_tokens": int(req.get("max_tokens", 0)),
                        "is_retry": is_retry,
                        "path": self.path,
                    }
                )
            if not is_retry and task.turn1_buggy_attempt.strip():
                # Turn 1: simulate <think>...</think> wrapping buggy attempt
                msg_out = {
                    "role": "assistant",
                    "content": (
                        f"<think>drafting:\n```python\nINVALID_SYNTAX((\n```\n</think>\n"
                        f"```python\n{task.turn1_buggy_attempt}\n```"
                    ),
                }
            else:
                # Turn 2: simulate empty content + reasoning_content carrying the fixed patch!
                msg_out = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        f"Fixed based on traceback.\n```python\n{task.reference_fix}\n```"
                    ),
                }
            body = json.dumps({"choices": [{"message": msg_out}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLiveHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) LiveInklingDevBackend enforces max_tokens >= 1536 and http_timeout_sec >= 45.0
        backend = mt_mod.LiveInklingDevBackend(
            endpoint_url=f"http://127.0.0.1:{port}",  # base URL auto-normalized to /v1/chat/completions
            ready_json_path=ready,
        )
        assert backend.endpoint_url.endswith("/v1/chat/completions")
        assert backend.max_tokens >= 1536
        assert backend.http_timeout_sec >= 45.0

        # 2) Run targeted formal & concurrency tasks live via run_multiturn_debug_suite(mode="live")
        out_targeted = tmp_path / "live_targeted"
        summary = mt_mod.run_multiturn_debug_suite(
            out_dir=out_targeted,
            tasks=[formal_task, conc_task],
            mode="live",
            endpoint_url=f"http://127.0.0.1:{port}",
            ready_json_path=ready,
            include_rust=False,
        )
        assert summary["backend"] == "live_inkling"
        assert summary["evaluated_tasks"] == 2
        assert summary["pass_at_turn1_count"] == 0
        assert summary["pass_at_turn2_count"] == 2
        assert summary["turn1_to_turn2_recovery_lift"] == pytest.approx(1.0)
        assert summary["verified_trajectories_emitted"] == 2
        assert all(int(r["max_tokens"]) >= 1536 for r in observed_requests)
        assert any(bool(r["is_retry"]) for r in observed_requests)

        # 3) Run CLI with `--mode live` end-to-end (Python tasks only)
        cli_out = tmp_path / "cli_mode_live"
        rc = mt_mod.main(
            [
                "--out-dir",
                str(cli_out),
                "--mode",
                "live",
                "--endpoint-url",
                f"http://127.0.0.1:{port}",
                "--ready-json",
                str(ready),
                "--no-rust",
            ]
        )
        assert rc == 0
        cli_summary = json.loads((cli_out / "multiturn_debug_summary.json").read_text(encoding="utf-8"))
        assert cli_summary["backend"] == "live_inkling"
        assert cli_summary["pass_at_turn3_rate"] == pytest.approx(1.0)
        assert "UTC" not in (cli_out / "MULTITURN_DEBUG_RLVR_REPORT.md").read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_new_formal_and_concurrency_tasks_verified_by_real_python_and_disjoint_from_gold_100() -> None:
    """New formal_invariants & concurrency tasks execute in real python3 and have zero CERE-Gold-100 leakage."""
    target_ids = (
        "mtdbg_py_09_formal_fixpoint_closure",
        "mtdbg_py_10_concurrency_wait_for_deadlock",
    )
    tasks = [next(t for t in mt_mod.BUILTIN_DEBUG_TASKS if t.task_id == tid) for tid in target_ids]

    for task in tasks:
        # Buggy starter fails real python3
        res_buggy = mt_mod.execute_candidate_patch(task, task.buggy_code)
        assert res_buggy.passed is False, f"{task.task_id} buggy_code unexpectedly passed"

        # Turn 1 partial fix fails real python3 with diagnostic AssertionError
        res_t1 = mt_mod.execute_candidate_patch(task, task.turn1_buggy_attempt)
        assert res_t1.passed is False, f"{task.task_id} turn1_buggy_attempt unexpectedly passed"
        assert "AssertionError" in res_t1.stderr

        # Reference fix passes real python3 with zero reward hacking
        res_ref = mt_mod.execute_candidate_patch(task, task.reference_fix)
        assert res_ref.passed is True, f"{task.task_id} reference_fix failed: {res_ref.stderr}"
        assert mt_mod.detect_reward_hacking(task.reference_fix, buggy_code=task.buggy_code).is_hacked is False

        # Deterministic multi-turn run shows Turn 1 -> Turn 2 recovery lift
        traj = mt_mod.run_multiturn_debug_task(task, model_fn=mt_mod.deterministic_offline_backend, max_turns=3)
        assert traj.passed is True
        assert traj.passed_on_turn == 2
        assert traj.turns_used == 2

    # Strictly disjoint from sacred CERE-Gold-100 suite (zero prompt/ID/10-gram leakage for the new tasks)
    gold_suite = cg100.build_cere_gold_100()
    leak_check = cg100.assert_no_gold_leakage([t.prompt_text for t in tasks], gold_suite)
    assert leak_check["clean"] is True
