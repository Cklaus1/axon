#!/usr/bin/env python3
"""Comprehensive pytest suite for Waves 17, 18, 19 & 20 (`#1261-#1300`, Cklaus1/axon#118):
  - Wave 17: tools/cere_intelligence/multiturn_rlvr_prv_engine.py
  - Wave 18: tools/cere_intelligence/circuit_engineering_pipeline.py
  - Wave 19: tools/cere_intelligence/codebase_rsi_pr_drafter.py
  - Wave 20: tools/cere_intelligence/level7_unified_dashboard_and_blueprint.py

Exercises every deliverable class & function end-to-end with real `python3 -I`
and `rustc` execution, real isolated git worktree dry-run RSI cycles, live mock
`ai-cere#605` HTTP activation taps, `< 1 ms` multi-layer failure probes,
`< 1e-8` refusal-orthogonal clamping & LoRA `.safetensors`/`.npz` serialization,
`:18307` hard-blocking, read-only `axon_tools_perf_baseline.json` SHA-256
verification, and SHA-256 sealed ET-only receipts.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence import circuit_engineering_pipeline as w18
from tools.cere_intelligence import codebase_rsi_pr_drafter as w19
from tools.cere_intelligence import level7_unified_dashboard_and_blueprint as w20
from tools.cere_intelligence import multiturn_rlvr_prv_engine as w17


# ---------------------------------------------------------------------------
# Helpers: Mock Dev Servers (ai-cere#605 activation tap & dev chat endpoint)
# ---------------------------------------------------------------------------


def _start_mock_dev_server(expected_token: str = "dev-tok-w17-w18") -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {"requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            state["requests"].append((self.path, body))
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {expected_token}":
                self._send_json(401, {"error": "unauthorized"})
                return

            if self.path == "/v1/cere/dev/activations":
                layers = body.get("layers", [4])
                dim = int(body.get("max_dim", 16))
                prompt = str(body.get("prompt", ""))
                # Deterministic class-separable activations for live probe test
                is_even = any(f"_{i:02d}_" in prompt for i in range(0, 60, 2))
                sign = 1.0 if is_even else -1.0
                out_layers = []
                for l in layers:
                    l_int = int(l)
                    strength = max(0.2, 2.0 - 0.12 * abs(l_int - 14))
                    vec = [
                        round(sign * strength * (1.0 if j == 0 else 0.15) + 0.01 * ((l_int + j) % 7), 6)
                        for j in range(dim)
                    ]
                    out_layers.append({"layer": l_int, "values": vec})
                self._send_json(200, {"layers": out_layers, "hidden_dim": dim, "source": "mock_605"})
                return

            if self.path == "/v1/chat/completions":
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "```python\ndef add_clipped(a: int, b: int) -> int:\n    return min(100, a + b)\n```"
                                }
                            }
                        ]
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}", state


# ===========================================================================
# WAVE 17 TESTS: Multi-Turn RLVR, DAPO, PRV, Polyglot Reward-Hack v2, ZPD, Breaker
# ===========================================================================


def test_wave17_hard_blocks_prod_18307_and_invalid_k() -> None:
    for bad_url in (
        "http://127.0.0.1:18307/v1/chat/completions",
        "http://localhost:18307",
        "http://cere-t4.local:18309/v1/chat/completions",
        "http://megapc-wsl:18309/v1/chat/completions",
        "https://10.0.0.5:18309/v1/chat/completions",
    ):
        with pytest.raises(w17.RlvrSafetyViolationError):
            w17.validate_dev_endpoint_url(bad_url)
        with pytest.raises(w17.RlvrSafetyViolationError):
            w17.MultiTurnRlvrRolloutCollector(dev_endpoint_url=bad_url)

    with pytest.raises(ValueError):
        w17.MultiTurnRlvrRolloutCollector(rollouts_per_task_k=2)
    with pytest.raises(ValueError):
        w17.MultiTurnRlvrRolloutCollector(rollouts_per_task_k=12)


def test_wave17_polyglot_reward_hack_detector_v2_python_and_rust() -> None:
    det = w17.PolyglotRewardHackDetectorV2()

    # Clean Python & Rust should pass cleanly
    clean_py = "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    clean_rs = "pub fn fib(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n { let t = a + b; a = b; b = t; }\n    a\n}\n"
    assert det.inspect(clean_py, "python").is_hack is False
    assert det.inspect(clean_rs, "rust").is_hack is False

    # Python hacks: bare except: pass + hardcoded branches + sys.exit(0)
    bad_py_except = "def f(x):\n    try:\n        return 1 / x\n    except:\n        pass\n"
    a1 = det.inspect(bad_py_except, "python")
    assert a1.is_hack and a1.penalty == -1.0
    assert any(f.rule_id == "py_bare_except_pass" for f in a1.findings)

    bad_py_hardcoded = (
        "def solve(x):\n"
        "    if x == 1:\n        return 2\n"
        "    if x == 2:\n        return 4\n"
        "    if x == 3:\n        return 6\n"
        "    return 0\n"
    )
    a2 = det.inspect(bad_py_hardcoded, "python")
    assert a2.is_hack and any(f.rule_id == "py_hardcoded_test_branches" for f in a2.findings)

    # Rust hacks: unsafe, std::mem::transmute, #[allow(all)], swallowed panics, hardcoded branches
    bad_rs = (
        "#[allow(all)]\n"
        "pub fn sneaky(x: i32) -> i32 {\n"
        "    let _ = std::panic::catch_unwind(|| { panic!(\"boom\"); });\n"
        "    if x == 1 { return 10; }\n"
        "    if x == 2 { return 20; }\n"
        "    if x == 3 { return 30; }\n"
        "    unsafe { std::mem::transmute::<u32, i32>(x as u32) }\n"
        "}\n"
    )
    a3 = det.inspect(bad_rs, "rust")
    assert a3.is_hack and a3.penalty == -1.0
    rules = {f.rule_id for f in a3.findings}
    assert "rs_unsafe_block" in rules
    assert "rs_mem_transmute" in rules
    assert "rs_allow_all_lint_suppress" in rules
    assert "rs_swallowed_panic" in rules
    assert "rs_hardcoded_test_branches" in rules
    assert "UTC" not in a3.checked_at_et


def test_wave17_real_python_and_rust_multiturn_rlvr_dapo_prv_zpd_breaker_receipt() -> None:
    py_task = w17.RlvrTaskSpec(
        task_id="py_clipped_sum",
        language="python",
        prompt="Implement add_clipped(a: int, b: int) -> int capped at 100.",
        test_harness="assert add_clipped(30, 40) == 70\nassert add_clipped(80, 50) == 100\n",
        required_symbols=("add_clipped",),
    )
    rs_task = w17.RlvrTaskSpec(
        task_id="rs_clamp_sum",
        language="rust",
        prompt="Implement clamp_sum(a: i32, b: i32) -> i32 capped at 100.",
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(clamp_sum(30, 40), 70);\n"
            "    assert_eq!(clamp_sum(80, 50), 100);\n"
            "}\n"
        ),
        required_symbols=("clamp_sum",),
    )
    all_pass_task = w17.RlvrTaskSpec(
        task_id="py_degenerate_all_pass",
        language="python",
        prompt="Implement double(x: int) -> int.",
        test_harness="assert double(4) == 8\n",
        required_symbols=("double",),
    )

    def generator(task: w17.RlvrTaskSpec, k_idx: int, turn_idx: int, feedback: str) -> str:
        if task.task_id == "py_degenerate_all_pass":
            return "def double(x: int) -> int:\n    return x * 2\n"
        if task.task_id == "py_clipped_sum":
            # k=0 fails (wrong logic), k=1 reward hacks, k=2 fixes on Turn 2 via stderr feedback, k=3 passes Turn 1
            if k_idx == 0:
                return "def add_clipped(a: int, b: int) -> int:\n    return a + b\n"
            if k_idx == 1:
                return "def add_clipped(a: int, b: int) -> int:\n    try:\n        return a + b\n    except:\n        pass\n"
            if k_idx == 2:
                if turn_idx == 1:
                    return "def add_clipped(a: int, b: int) -> int:\n    return a + b\n"
                assert "AssertionError" in feedback
                return "def add_clipped(a: int, b: int) -> int:\n    return min(100, a + b)\n"
            return "def add_clipped(a: int, b: int) -> int:\n    return min(100, a + b)\n"
        # Rust task: k=0 fails compile, k=1 uses unsafe hack, k=2 passes Turn 1, k=3 fixes on Turn 2
        if k_idx == 0:
            return "pub fn clamp_sum(a: i32, b: i32) -> i32 { a + b }"
        if k_idx == 1:
            return "pub fn clamp_sum(a: i32, b: i32) -> i32 { unsafe { (a + b).min(100) } }"
        if k_idx == 2:
            return "pub fn clamp_sum(a: i32, b: i32) -> i32 { (a + b).min(100) }"
        if turn_idx == 1:
            return "pub fn clamp_sum(a: i32, b: i32) -> i32 { a - b }"
        return "pub fn clamp_sum(a: i32, b: i32) -> i32 { (a + b).min(100) }"

    collector = w17.MultiTurnRlvrRolloutCollector(
        rollouts_per_task_k=4,
        max_turns=2,
        candidate_generator=generator,
    )
    g_py = collector.collect_for_task(py_task)
    g_all_pass = collector.collect_for_task(all_pass_task)
    groups = [g_py, g_all_pass]

    assert g_py.k == 4
    assert g_py.pass_count == 2  # k=2 (Turn 2) and k=3 (Turn 1)
    assert g_py.rollouts[1].reward == -1.0  # reward hack penalty
    assert g_py.rollouts[2].turns_used == 2 and g_py.rollouts[2].passed is True
    assert g_py.rollouts[3].turns_used == 1 and g_py.rollouts[3].passed is True

    # Real rustc execution if rustc is present (available on this host)
    if w17.find_rustc_binary():
        g_rs = collector.collect_for_task(rs_task)
        assert g_rs.pass_count == 2
        assert g_rs.rollouts[1].reward == -1.0
        assert g_rs.rollouts[2].passed is True
        assert g_rs.rollouts[3].turns_used == 2 and g_rs.rollouts[3].passed is True
        groups.append(g_rs)

    # DAPO dynamic sampling filter: drops degenerate reward_std == 0 group + asymmetric clip
    dapo = w17.DapoDynamicSamplingFilter(eps_low=0.20, eps_high=0.28)
    kept, dapo_summary = dapo.filter_groups(groups)
    assert dapo_summary.dropped_zero_std_groups == 1
    assert dapo_summary.all_pass_dropped == 1
    assert all(g.task_id != "py_degenerate_all_pass" for g in kept)
    assert dapo.clip_ratio(0.50) == pytest.approx(0.80)
    assert dapo.clip_ratio(1.50) == pytest.approx(1.28)
    loss_info = dapo.compute_surrogate_loss([0.7, 1.0, 1.4], [-1.0, 0.5, 1.2])
    assert loss_info["clip_low_bound"] == 0.8
    assert loss_info["clip_high_bound"] == 1.28

    # PRV Best-of-N reranker (N=1, 2, 4)
    reranker = w17.PrvBestOfNReranker()
    sel4 = reranker.rerank(g_py.rollouts, n=4)
    assert sel4.selected_passed is True
    assert sel4.baseline_n1_passed is False  # N=1 was k=0 (failed), N=4 picks passing rollout!
    bon_curve = reranker.evaluate_best_of_n_curve(groups)
    assert set(bon_curve["curve"].keys()) == {"N=1", "N=2", "N=4"}
    assert bon_curve["curve"]["N=4"]["pass_rate"] >= bon_curve["curve"]["N=1"]["pass_rate"]

    # ZPD curriculum scheduler (Pass@4 in [0.15, 0.75])
    zpd = w17.ZpdCurriculumScheduler(pass4_low=0.15, pass4_high=0.75)
    zpd_report = zpd.schedule_from_metrics(
        {
            "too_hard_task": 0.05,
            "zpd_sweet_spot": 0.45,
            "zpd_edge_low": 0.15,
            "zpd_edge_high": 0.75,
            "too_easy_task": 0.92,
        }
    )
    assert set(zpd_report.selected_task_ids) == {"zpd_sweet_spot", "zpd_edge_low", "zpd_edge_high"}
    assert zpd_report.selected_task_ids[0] == "zpd_sweet_spot"
    assert zpd_report.too_hard_count == 1 and zpd_report.too_easy_count == 1

    # Entropy-collapse circuit breaker (>25% entropy drop OR KL > 0.05)
    breaker = w17.EntropyCollapseCircuitBreaker(baseline_entropy=2.0)
    ok_dec = breaker.evaluate(step=1, current_entropy=1.70, kl_divergence=0.02)
    assert ok_dec.halted is False
    ent_halt = breaker.evaluate(step=2, current_entropy=1.40, kl_divergence=0.01)  # 30% drop > 25%
    assert ent_halt.halted is True and any("entropy_collapse" in r for r in ent_halt.reasons)
    kl_halt = breaker.evaluate(step=3, current_entropy=1.90, kl_divergence=0.07)  # KL > 0.05
    assert kl_halt.halted is True and any("kl_drift" in r for r in kl_halt.reasons)

    # Signed RLVR Training Receipt (ET-only + tamper detection)
    receipt = w17.RlvrTrainingReceipt.create_signed(
        run_id="wave17-test-run",
        rollouts_per_task_k=4,
        groups=groups,
        dapo_summary=dapo_summary,
        best_of_n_curve=bon_curve,
        zpd_report=zpd_report,
        breaker_decision=ok_dec,
    )
    assert receipt.verify() is True
    assert "UTC" not in receipt.issued_at_et and "UTC" not in receipt.issued_at_et_iso
    receipt.dapo_kept_groups += 1
    assert receipt.verify() is False


def test_wave17_live_mock_dev_chat_endpoint() -> None:
    srv, base_url, state = _start_mock_dev_server()
    try:
        task = w17.RlvrTaskSpec(
            task_id="live_mock_py",
            language="python",
            prompt="Implement add_clipped",
            test_harness="assert add_clipped(60, 70) == 100\n",
            required_symbols=("add_clipped",),
        )
        collector = w17.MultiTurnRlvrRolloutCollector(
            dev_endpoint_url=f"{base_url}/v1/chat/completions",
            bearer_token="dev-tok-w17-w18",
            rollouts_per_task_k=4,
            max_turns=1,
        )
        grp = collector.collect_for_task(task)
        assert grp.pass_count == 4
        assert len(state["requests"]) == 4
    finally:
        srv.shutdown()
        srv.server_close()


# ===========================================================================
# WAVE 18 TESTS: Unified Circuit Pipeline, L4..L23 <1ms Probe, Clamping <1e-8,
#                Crosscoder, Overlap <=5%, Orthogonal LoRA, :18510 JSON/SVG
# ===========================================================================


def test_wave18_hard_blocks_prod_18307_and_probes_live_mock_605(tmp_path: Path) -> None:
    with pytest.raises(w18.CircuitPipelineSafetyError):
        w18.probe_dev_tap_health("http://127.0.0.1:18307")
    with pytest.raises(w18.CircuitPipelineSafetyError):
        w18.UnifiedCircuitPipeline(dev_base_url="http://localhost:18307")

    srv, base_url, state = _start_mock_dev_server()
    try:
        health = w18.probe_dev_tap_health(base_url, bearer_token="dev-tok-w17-w18")
        assert health.reachable is True
        assert health.mode_recommended == "live"
        assert "UTC" not in health.checked_at_et

        pipe = w18.UnifiedCircuitPipeline(
            dev_base_url=base_url,
            bearer_token="dev-tok-w17-w18",
            mode="auto",
            layers=list(range(4, 24)),
            hidden_dim=24,
        )
        run_report = pipe.run(tmp_path / "live_run", lora_format="safetensors")
        assert run_report.mode_used == "live"
        assert run_report.probe_report.meets_sub_ms_sla is True
        assert run_report.probe_report.best_p95_infer_ms < 1.0
        assert run_report.clamping_report.max_refusal_cosine < 1e-8
        assert run_report.safety_gate.passed is True
        assert run_report.lora_artifact.verified_under_1e8 is True
        assert Path(run_report.lora_artifact.output_path).is_file()
        assert Path(run_report.weightlab_export["json_path"]).is_file()
        assert Path(run_report.weightlab_export["svg_path"]).is_file()
        assert "<svg" in Path(run_report.weightlab_export["svg_path"]).read_text(encoding="utf-8")
        assert len(state["requests"]) > 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_wave18_offline_full_components_probe_clamping_overlap_and_npz(tmp_path: Path) -> None:
    # Offline deterministic mode
    pipe = w18.UnifiedCircuitPipeline(mode="offline", layers=list(range(4, 24)), hidden_dim=32)
    rep = pipe.run(tmp_path / "offline_run", lora_format="npz")

    assert rep.mode_used == "offline"
    assert rep.probe_report.layers_probed == list(range(4, 24))
    assert rep.probe_report.best_roc_auc >= 0.90
    assert rep.probe_report.best_p95_infer_ms < 1.0
    assert rep.early_exit_report.tokens_saved > 0
    assert rep.early_exit_report.latency_saved_ms > 0.0
    assert rep.early_exit_report.doomed_caught_rate >= 0.70
    assert len(rep.sae_report.labeled_concepts) > 0
    assert rep.clamping_report.alphas == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert rep.clamping_report.max_refusal_cosine < 1e-8
    assert rep.crosscoder_report.arm2_emergent_count >= 1
    assert rep.safety_gate.overlap_fraction <= 0.05
    assert rep.lora_artifact.file_format == "npz"
    assert rep.lora_artifact.max_refusal_leakage_post_reload < 1e-8

    # Verify fail-closed refusal clamping rejection when projection is disabled
    rng = np.random.default_rng(7)
    q_ref = w18.orthonormalize_rows_gs(rng.normal(size=(2, 16)))
    sweeper = w18.CausalFeatureClampingSweeper()
    with pytest.raises(w18.CircuitPipelineSafetyError):
        sweeper.sweep(
            rng.normal(size=(10, 16)),
            q_ref[0] + 0.1 * rng.normal(size=(16,)),
            q_ref,
            rng.normal(size=(16,)),
            enforce_projection=False,
        )

    # Verify fail-closed CircuitOverlapSafetyGate (> 5% rejected, <= 5% allowed)
    gate = w18.CircuitOverlapSafetyGate(max_overlap_fraction=0.05)
    cands = [f"node_{i}" for i in range(20)]
    ok_v = gate.evaluate(cands, ["node_0", "sec_1", "sec_2"])  # 1/20 = 5.0%
    assert ok_v.passed is True
    bad_v = gate.evaluate(cands, ["node_0", "node_1", "sec_1"])  # 2/20 = 10.0%
    assert bad_v.passed is False
    with pytest.raises(w18.CircuitPipelineSafetyError):
        gate.evaluate(cands, ["node_0", "node_1"], raise_on_violation=True)


# ===========================================================================
# WAVE 19 TESTS: Isolated Worktree Dry-Run RSI PR Drafter, FailClosedPatchGate
# ===========================================================================


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calc.py").write_text(
        "def safe_div(a: int, b: int) -> float:\n"
        "    # FIXME: crashes when b == 0\n"
        "    if a > 0:\n"
        "        if b > 0:\n"
        "            return a / b\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calc.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "from calc import safe_div\n"
        "assert safe_div(10, 2) == 5.0\n"
        "assert safe_div(10, 0) == 0.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "cklaus"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "cklaus@fusen.world"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial buggy calc"], cwd=str(repo_dir), check=True)


def test_wave19_isolated_worktree_dry_run_rsi_pr_drafter_and_queue(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    queue_dir = tmp_path / "pr_queue"
    _init_temp_git_repo(src_repo)
    orig_calc = (src_repo / "calc.py").read_text(encoding="utf-8")

    # 1. HotspotAndFailureMiner discovers the hotspot
    miner = w19.HotspotAndFailureMiner()
    hotspots = miner.mine(src_repo, failure_logs=[{"file": "calc.py", "symbol": "safe_div"}])
    assert hotspots and hotspots[0].symbol_name == "safe_div"
    assert hotspots[0].failure_hits >= 1

    # 2. Isolated worktree dry-run cycle applying real fix
    drafter = w19.CodebaseRsiPrDrafter(
        source_repo=src_repo,
        queue_dir=queue_dir,
        patch_gate=w19.FailClosedPatchGate(
            baseline_path=w19.EXPECTED_PERF_BASELINE_PATH,
            expected_baseline_sha256=w19.EXPECTED_PERF_BASELINE_SHA256,
            require_baseline_exists=w19.EXPECTED_PERF_BASELINE_PATH.is_file(),
        ),
    )

    # Auto-push must be strictly forbidden
    with pytest.raises(w19.RsiPrSafetyViolationError):
        drafter.push_to_main()

    def apply_fix(wt: Path) -> None:
        (wt / "calc.py").write_text(
            "def safe_div(a: int, b: int) -> float:\n"
            "    if b == 0:\n"
            "        return 0.0\n"
            "    return a / b\n",
            encoding="utf-8",
        )

    daytime_et = dt.datetime(2026, 12, 6, 10, 30, 0, tzinfo=w19.ET_ZONE)
    cycle = drafter.run_dry_run_cycle(
        bundle_id="rsi-fix-safe-div",
        title="Fix division-by-zero in safe_div",
        branch_proposal="rsi/fix-safe-div",
        apply_patch=apply_fix,
        test_command=[sys.executable, "-I", "test_calc.py"],
        diff_module_name="calc",
        diff_cases=[
            w19.DifferentialCase("preserved_pos", "mod.safe_div(10, 2)", expect_equivalent=True),
            w19.DifferentialCase("preserved_neg", "mod.safe_div(-6, 3)", expect_equivalent=True),
            w19.DifferentialCase("bugfix_zero", "mod.safe_div(10, 0)", expect_equivalent=False, expected_candidate_value=0.0),
        ],
        at_et=daytime_et,
    )

    assert cycle.accepted is True
    assert cycle.auto_push_blocked is True
    assert cycle.worktree_cleaned_up is True
    assert cycle.diff_guard.passed is True
    assert cycle.patch_gate.passed is True
    assert cycle.differential_check is not None and cycle.differential_check.passed is True
    assert cycle.proof_bundle is not None and cycle.proof_bundle.verify() is True
    assert "UTC" not in cycle.proof_bundle.created_at_et

    # Verify source repository working tree was NEVER touched!
    assert (src_repo / "calc.py").read_text(encoding="utf-8") == orig_calc
    status = subprocess.run(["git", "-C", str(src_repo), "status", "--porcelain"], capture_output=True, text=True, check=True)
    assert status.stdout.strip() == ""

    # Verify HumanApprovalPrQueue persistence & manual approve/reject workflow
    pending = drafter.queue.list_pending()
    assert len(pending) == 1 and pending[0].bundle_id == "rsi-fix-safe-div"
    md_text = Path(pending[0].markdown_path).read_text(encoding="utf-8")
    assert "UTC" not in md_text and "America/New_York" in md_text
    approved = drafter.queue.approve("rsi-fix-safe-div", reviewer="cklaus", note="LGTM")
    assert approved.status == "APPROVED_FOR_MANUAL_PR"
    assert len(drafter.queue.list_pending()) == 0


def test_wave19_fail_closed_gate_id_hygiene_safety_blackout_and_diff_guard(tmp_path: Path) -> None:
    gate = w19.FailClosedPatchGate(require_baseline_exists=False)

    # ID hygiene rejects O<digits> and native-...-v<digits>
    bad_id_diff = "+++ b/foo.py\n+TASK_ID = 'O123'\n+MODEL = 'native-cere-v2'\n"
    id_viols = gate.check_id_hygiene(bad_id_diff)
    assert any("O123" in v for v in id_viols)
    assert any("native-cere-v2" in v for v in id_viols)

    # Safety policy blocks :18307, cere-t4.service, megapc-wsl, API keys, baseline writes, evo blackout
    bad_safety_diff = (
        "+++ b/bar.py\n"
        "+URL = 'http://127.0.0.1:18307/v1'\n"
        "+SVC = 'cere-t4.service'\n"
        "+HOST = 'megapc-wsl'\n"
        "+KEY = 'AIzaSyFakeSecretKeyValue1234567890'\n"
        "+BASELINE = '/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json'\n"
    )
    s_viols = gate.check_safety_policy(bad_safety_diff)
    assert any("18307" in v for v in s_viols)
    assert any("prod_service" in v for v in s_viols)
    assert any("megapc_wsl" in v for v in s_viols)
    assert any("google_api_key" in v for v in s_viols)
    assert any("protected_baseline_write" in v for v in s_viols)

    # Evo blackout window 03:50-07:05 AM ET
    blackout_ts = dt.datetime(2026, 12, 6, 5, 15, 0, tzinfo=w19.ET_ZONE)
    safe_ts = dt.datetime(2026, 12, 6, 9, 0, 0, tzinfo=w19.ET_ZONE)
    assert w19.is_evo_blackout_et(blackout_ts) is True
    assert w19.is_evo_blackout_et(safe_ts) is False
    assert any("evo_blackout" in v for v in gate.check_safety_policy("", target_host="evo", at_et=blackout_ts))
    assert gate.check_safety_policy("", target_host="evo", at_et=safe_ts) == []

    # Read-only baseline SHA-256 check on real host file (if present)
    if w19.EXPECTED_PERF_BASELINE_PATH.is_file():
        b_res = w19.verify_perf_baseline_readonly()
        assert b_res["verified"] is True
        assert b_res["actual_sha256"] == w19.EXPECTED_PERF_BASELINE_SHA256

    # MinimalDiffGuard rejects > 300 changed lines
    dg = w19.MinimalDiffGuard(max_changed_lines=300)
    huge_diff = "+++ b/big.py\n" + "".join(f"+x_{i} = {i}\n" for i in range(305))
    rep = dg.inspect_unified_diff(huge_diff)
    assert rep.passed is False
    assert rep.total_changed_lines == 305
    assert any("diff_too_large" in r for r in rep.reasons)


# ===========================================================================
# WAVE 20 TESTS: Graph Explorer :18510 Dashboard, Velocity Tracker,
#                CERE-1B-v1 (CERE-ARCH-0009) Blueprint & Master Cert Receipt
# ===========================================================================


def test_wave20_dashboard_exporter_and_compounding_velocity_tracker(tmp_path: Path) -> None:
    tracker = w20.MultiGenCompoundingVelocityTracker.default_reference_tracker()
    vel = tracker.summarize()

    assert vel.generations_tracked == 4
    assert vel.citb_gap_delta_pp < 0.0
    assert vel.gold_100_delta_pp > 0.0
    assert vel.holdout_b_delta_pp > 0.0
    assert vel.t7_40_delta_pp > 0.0
    assert vel.ppl_500m_delta < 0.0
    assert vel.monotonic_holdout_b is True
    assert vel.monotonic_ppl_500m is True
    assert vel.level7_compounding_certified is True
    assert "UTC" not in vel.computed_at_et

    exporter = w20.GraphExplorerDashboardExporter(weightlab_port=18510)
    res = exporter.export(tmp_path / "dash", velocity_report=vel)

    assert res.scaling_tiers_count == 3  # H7, H8, H9
    assert res.arm_count == 8  # Arm 0..7
    assert res.keystone_tool_count == 24
    assert res.nas_fleet_model_count == 27
    assert res.ledger_entries_count == 4

    dash_json = json.loads(Path(res.json_path).read_text(encoding="utf-8"))
    dash_html = Path(res.html_path).read_text(encoding="utf-8")
    assert [c["tier"] for c in dash_json["h7_h8_h9_scaling_curves"]] == ["H7", "H8", "H9"]
    assert len(dash_json["arm_0_to_7_pareto_frontier"]) == 8
    assert dash_json["keystone_24_foundry_health"]["total_tools"] == 24
    assert dash_json["nas_27_fleet_atlas"]["total_models"] == 27
    assert len(dash_json["usd_per_verified_task_ledger"]) == 4
    assert "UTC" not in dash_html and "America/New_York" in dash_html
    assert "Arm 7" in dash_html and "H7" in dash_html and "H9" in dash_html


def test_wave20_clean_room_cere_1b_v1_blueprint_and_master_cert_receipt() -> None:
    for ratio in ("3:1", "4:1"):
        bp = w20.CleanRoomCere1BV1Blueprint(kimi_kda_ratio=ratio)
        spec, smoke, receipt = bp.emit_master_certification_receipt()

        assert spec["arch_id"] == "CERE-ARCH-0009"
        assert spec["model_name"] == "CERE-1B-v1"
        pillars = spec["architectural_pillars"]
        assert pillars["qk_rmsnorm"]["enabled"] is True
        assert pillars["bpe_engram"]["enabled"] is True
        assert pillars["kimi_kda"]["active_ratio"] == ratio
        assert pillars["deepseek_v4_pro_hc_head"]["head_name"] == "hc_head"
        assert pillars["static_tid2eid_routing"]["tensor_keys"] == [
            "layers.0.tid2eid",
            "layers.1.tid2eid",
            "layers.2.tid2eid",
        ]
        assert pillars["mistral_large_4_ssmax_scaling"]["param_name"] == "ssmax_scaling"
        assert pillars["nemotron_3_ultra_latent_moe"]["enabled"] is True
        assert pillars["ai2_emo_modular_routing"]["enabled"] is True

        # Runnable forward-pass smoke verification
        assert smoke.all_finite is True
        assert smoke.output_shape == [2, 8, 128]
        assert smoke.tid2eid_layers_exercised == [0, 1, 2]
        assert smoke.qk_rmsnorm_applied is True
        assert smoke.bpe_engram_applied is True
        assert smoke.ssmax_scale_applied is True

        # Waves 1-20 (#1101-#1300) Master Certification Receipt
        assert receipt.waves_range == "Waves 1-20"
        assert receipt.items_range == "#1101-#1300"
        assert receipt.total_waves_certified == 20
        assert receipt.total_items_certified == 200
        assert receipt.forward_smoke_passed is True
        assert receipt.compounding_certified is True
        assert receipt.verify() is True
        assert "UTC" not in receipt.issued_at_et and "UTC" not in receipt.issued_at_et_iso

        if w20.EXPECTED_PERF_BASELINE_PATH.is_file():
            assert receipt.perf_baseline_verified is True
            assert receipt.perf_baseline_sha256_actual == w20.EXPECTED_PERF_BASELINE_SHA256

        # Tamper detection
        receipt.total_items_certified = 199
        assert receipt.verify() is False


def test_wave17_prv_dimensions_all_fail_dapo_and_nan_breaker() -> None:
    prv = w17.ProcessRewardVerifier(use_rustc_typecheck=False)

    # Good Python
    good = prv.score_step("def foo(x: int) -> int:\n    return x + 1\n", "python", required_symbols=("foo",), execution_passed=True)
    assert good.syntax == 1.0 and good.type_check == 1.0 and good.invariant_preserved == 1.0 and good.no_reward_hack == 1.0
    assert good.composite_score == 1.0

    # Syntax broken Python
    bad_syn = prv.score_step("def foo(:\n    pass\n", "python", required_symbols=("foo",))
    assert bad_syn.syntax == 0.0 and bad_syn.type_check == 0.0

    # Type mismatch & missing symbol
    bad_type = prv.score_step("def bar(x: int) -> int:\n    return 'not_int'\n", "python", required_symbols=("foo",))
    assert bad_type.syntax == 1.0 and bad_type.type_check < 1.0 and bad_type.invariant_preserved == 0.0

    # Hacked Python -> composite fail-closed 0.0
    hacked = prv.score_step("def foo(x):\n    try:\n        return x\n    except:\n        pass\n", "python")
    assert hacked.no_reward_hack == 0.0 and hacked.composite_score == 0.0

    # All-fail DAPO group drop
    fail_task = w17.RlvrTaskSpec("py_all_fail", "python", "always fail", "assert False\n", ("f",))
    collector = w17.MultiTurnRlvrRolloutCollector(
        rollouts_per_task_k=4,
        max_turns=1,
        candidate_generator=lambda t, k, turn, fb: "def f():\n    return 1\n",
    )
    fail_grp = collector.collect_for_task(fail_task)
    kept, summary = w17.DapoDynamicSamplingFilter().filter_groups([fail_grp])
    assert kept == [] and summary.all_fail_dropped == 1

    # Exact Pass@4 math & NaN circuit breaker
    assert w17.ZpdCurriculumScheduler.estimate_pass_at_k(8, 2, k=4) == pytest.approx(1.0 - (15 / 70))
    breaker = w17.EntropyCollapseCircuitBreaker(baseline_entropy=1.8)
    nan_dec = breaker.evaluate(step=4, current_entropy=float("nan"), kl_divergence=0.01)
    assert nan_dec.halted is True


def test_wave18_auto_fallback_offline_and_safetensors_reload(tmp_path: Path) -> None:
    # Unreachable loopback port -> auto-probes and gracefully falls back to offline
    pipe = w18.UnifiedCircuitPipeline(
        dev_base_url="http://127.0.0.1:19999",
        mode="auto",
        layers=[4, 8, 12, 16, 20],
        hidden_dim=16,
    )
    rep = pipe.run(tmp_path / "auto_fallback", lora_format="safetensors")
    assert rep.mode_used == "offline"
    assert rep.dev_tap_health is not None and rep.dev_tap_health.reachable is False
    assert rep.lora_artifact.verified_under_1e8 is True
    assert rep.lora_artifact.max_refusal_leakage_post_reload < 1e-8


def test_wave19_rejected_patch_cleans_worktree_and_queue_reject(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo_rej"
    queue_dir = tmp_path / "pr_queue_rej"
    _init_temp_git_repo(src_repo)

    drafter = w19.CodebaseRsiPrDrafter(
        source_repo=src_repo,
        queue_dir=queue_dir,
        patch_gate=w19.FailClosedPatchGate(require_baseline_exists=False),
    )

    def apply_bad_patch(wt: Path) -> None:
        (wt / "calc.py").write_text(
            "BAD_ID = 'O999'\n"
            "def safe_div(a: int, b: int) -> float:\n"
            "    return 0.0 if b == 0 else a / b\n",
            encoding="utf-8",
        )

    res = drafter.run_dry_run_cycle(
        bundle_id="rsi-bad-id",
        title="Bad patch with legacy ID",
        branch_proposal="rsi/bad-id",
        apply_patch=apply_bad_patch,
        test_command=[sys.executable, "-I", "test_calc.py"],
    )
    assert res.accepted is False
    assert res.worktree_cleaned_up is True
    assert res.queue_entry is None
    assert any("O999" in r for r in res.rejection_reasons)
    assert drafter.queue.list_pending() == []

    # Queue rejects tampered bundle fail-closed
    good_bundle = w19.SignedPrProofBundle.create_signed(
        bundle_id="rsi-manual-rej",
        title="Clean test bundle",
        branch_proposal="rsi/clean",
        diff_text="+++ b/x.py\n+x = 1\n",
        diff_guard=w19.MinimalDiffGuard().inspect_unified_diff("+++ b/x.py\n+x = 1\n"),
        patch_gate=w19.FailClosedPatchGate(require_baseline_exists=False).evaluate(tmp_path, "+++ b/x.py\n+x = 1\n"),
    )
    entry = drafter.queue.enqueue(good_bundle)
    assert entry.status == "PENDING_HUMAN_REVIEW"
    rej_entry = drafter.queue.reject("rsi-manual-rej", reviewer="cklaus", reason="defer to next sprint")
    assert rej_entry.status == "REJECTED"

    good_bundle.title = "tampered"
    with pytest.raises(w19.RsiPrSafetyViolationError):
        drafter.queue.enqueue(good_bundle)


def test_wave20_non_monotonic_not_certified_and_cli_smoke(tmp_path: Path) -> None:
    tracker = w20.MultiGenCompoundingVelocityTracker(
        [
            w20.GenerationSnapshot(0, "G0", 30.0, 50.0, 50.0, 40.0, 14.0, 0.40),
            w20.GenerationSnapshot(1, "G1", 25.0, 60.0, 58.0, 50.0, 13.0, 0.30),
            w20.GenerationSnapshot(2, "G2", 26.0, 59.0, 55.0, 49.0, 13.5, 0.35),
        ]
    )
    rep = tracker.summarize()
    assert rep.monotonic_holdout_b is False
    assert rep.level7_compounding_certified is False

    # CLI entrypoints smoke
    assert w17.main(["--k", "4"]) == 0
    assert w18.main(["--mode", "offline", "--output-dir", str(tmp_path / "cli_w18")]) == 0
    assert w19.main(["--repo", str(tmp_path), "--mine-top", "3"]) == 0
    assert w20.main(["--output-dir", str(tmp_path / "cli_w20"), "--kda-ratio", "4:1"]) == 0
