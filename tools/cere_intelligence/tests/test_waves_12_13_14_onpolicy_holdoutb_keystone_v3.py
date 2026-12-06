#!/usr/bin/env python3
"""Comprehensive test suite for Cklaus1/axon#117 — Waves 12, 13 & 14 (#1211-#1240).

Covers:
  - Wave 12 (`onpolicy_internalization_and_rigor.py`):
    * Dual Split-B (CERE-Gold-100) + Split-C (Holdout-B) >=10-token n-gram contamination guard
    * `SplitAOnPolicyFailureCollector` (:18307 hard-block + dual canary + real subprocess grading)
    * `RustSplitADistiller` (real `rustc --edition 2021 -D warnings` + execution + mutant kill)
    * `ZeroRegressionAnchorMixer` (>=20% verified security+Python anchors, NEVER truncates security,
      L10..23 target layers, kl_lambda=0.02, max_delta_norm=0.20)
    * `ScaffoldToWeightInternalizer` (Turn-2 Arm 6 v3 recovery -> Turn-1 `<ir>...</ir>` RISA targets)
    * `PreMountLoraRegressionSimulator` (anchor token-KL gate before dev :18309; hard-blocks :18307)
  - Wave 13 (`five_arm_empirical_ablation.py` + `onpolicy_internalization_and_rigor.py`):
    * `--benchmark {gold-100,holdout-b}` running directly on sealed Holdout-B (`Split-C`)
    * Exact paired bootstrap 95% CIs (`B=10000`, seeded deterministic)
    * Benjamini-Hochberg FDR multi-arm correction
    * Turn-2 vs Turn-3 marginal ROI (`ΔPass / extra-GPU-sec`) & per-task `pass / kTok`
    * Regression root-cause classifier (`syntax`, `timeout`, `edge_case`, `security_truncation`, `tool_misuse`)
    * `G_ratio = ΔHoldout-B / ΔGold-100` overfitting guard (`< 0.50` flags overfitting)
    * Fail-closed HMAC-SHA256 signed Wave-13 Generalization Certificate
  - Wave 14 (`autonomous_capability_synthesizer.py` + `five_arm_empirical_ablation.py`):
    * Full 24-cluster catalog (`--max-clusters 24`) with F13 schema-contract linting,
      deterministic verification, and 5-mutant kill (`>= 4/5`) + T7 spec dispatch
    * Live Turn-2 reactive sandbox execution injecting concrete JSON counterexample into Turn-2 prompt
    * 4 verified Keystone #1b 2-stage composite pipelines
    * SMT-assisted tool verification & telemetry antipattern cluster auto-miner
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence import autonomous_capability_synthesizer as acs
from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import five_arm_empirical_ablation as fae
from tools.cere_intelligence import holdout_b_and_pareto as hbp
from tools.cere_intelligence import onpolicy_internalization_and_rigor as oir


def _make_fresh_split_a_py_task(tid: str = "split_a_fresh_py_01") -> cg100.GoldTask:
    return cg100.GoldTask(
        task_id=tid,
        track="python_algorithms_and_edge_guards",
        language="python",
        verifier_kind="python_subprocess",
        title="Fresh Split-A zigzag parity sum",
        prompt=(
            "Implement `zigzag_parity_sum(vals: list[int]) -> int` returning the sum of "
            "even-indexed entries minus odd-indexed entries without mutating `vals`."
        ),
        test_harness=(
            "data = [10, 3, 7, 2]\n"
            "assert zigzag_parity_sum(data) == 12\n"
            "assert data == [10, 3, 7, 2]\n"
            "assert zigzag_parity_sum([]) == 0\n"
            "assert zigzag_parity_sum([5]) == 5\n"
        ),
        reference_solution=(
            "def zigzag_parity_sum(vals: list[int]) -> int:\n"
            "    total = 0\n"
            "    for idx, v in enumerate(vals):\n"
            "        total += v if (idx % 2 == 0) else -v\n"
            "    return total\n"
        ),
        buggy_mutant=(
            "def zigzag_parity_sum(vals: list[int]) -> int:\n"
            "    return sum(vals)\n"
        ),
        difficulty=0.45,
    )


# ===========================================================================
# Wave 12 Tests: Contamination Guard, Collector, Rust Distiller, Mixer, RISA, Pre-Mount Sim
# ===========================================================================


def test_wave12_dual_split_b_and_split_c_ngram_contamination_guard() -> None:
    with pytest.raises(ValueError):
        oir.DualSplitContaminationGuard(ngram_size=9)

    guard = oir.DualSplitContaminationGuard(ngram_size=10)
    stats = guard.indexed_stats
    assert stats["split_b_tasks"] == 100
    assert stats["split_c_tasks"] == 100
    assert stats["split_b_ngrams"] > 100
    assert stats["split_c_ngrams"] > 100

    # Clean Split-A text passes both Split-B and Split-C
    fresh = _make_fresh_split_a_py_task()
    chk_clean = guard.check_record({"task_id": fresh.task_id, "prompt": fresh.prompt})
    assert chk_clean["contaminated"] is False
    assert chk_clean["split_b_contaminated"] is False
    assert chk_clean["split_c_contaminated"] is False

    # Split-B 10-token n-gram snippet is caught
    gold_task = cg100.build_cere_gold_100()[0]
    gold_tokens = oir.tokenize_for_ngram(gold_task.prompt)
    leaked_b_text = "prefix noise " + " ".join(gold_tokens[:12]) + " suffix noise"
    chk_b = guard.check_text(leaked_b_text, task_id="disguised_id_b")
    assert chk_b["contaminated"] is True
    assert chk_b["split_b_contaminated"] is True

    # Split-C (Holdout-B) 10-token n-gram snippet is caught
    holdout_task = hbp.build_cere_gold_100_holdout_b()[0]
    holdout_tokens = oir.tokenize_for_ngram(holdout_task.prompt)
    leaked_c_text = "wrapped header " + " ".join(holdout_tokens[:12]) + " wrapped footer"
    chk_c = guard.check_text(leaked_c_text, task_id="disguised_id_c")
    assert chk_c["contaminated"] is True
    assert chk_c["split_c_contaminated"] is True

    # assert_clean raises ContaminationError on Split-C leakage
    with pytest.raises(oir.ContaminationError):
        guard.assert_clean([{"task_id": "x", "prompt": leaked_c_text}])

    # filter_clean separates clean and rejected records cleanly with ET timestamp (no UTC)
    clean, rejected, audit = guard.filter_clean(
        [
            {"task_id": fresh.task_id, "prompt": fresh.prompt},
            {"task_id": "x_b", "prompt": leaked_b_text},
            {"task_id": "x_c", "prompt": leaked_c_text},
        ]
    )
    assert len(clean) == 1
    assert len(rejected) == 2
    assert audit["split_b_rejects"] >= 1
    assert audit["split_c_rejects"] >= 1
    assert audit["zero_contamination"] is False
    assert "UTC" not in json.dumps(audit)


def test_wave12_split_a_onpolicy_failure_collector_blocks_18307_and_canaries() -> None:
    # Hard-blocks prod :18307 unconditionally
    with pytest.raises(oir.OnPolicySafetyError):
        oir.SplitAOnPolicyFailureCollector(dev_base_url="http://127.0.0.1:18307")
    with pytest.raises(oir.OnPolicySafetyError):
        oir.validate_non_prod_endpoint("http://localhost:18307/v1/chat/completions")

    collector = oir.SplitAOnPolicyFailureCollector(dev_base_url="http://127.0.0.1:18309")

    # Rejects Split-B and Split-C tasks via dual canary guard
    with pytest.raises(oir.ContaminationError):
        collector.collect_failures([cg100.build_cere_gold_100()[0]], mode="offline")
    with pytest.raises(oir.ContaminationError):
        collector.collect_failures([hbp.build_cere_gold_100_holdout_b()[0]], mode="offline")

    # Collects real subprocess-graded failures on fresh Split-A tasks
    t_fail = _make_fresh_split_a_py_task("split_a_fail_01")
    t_pass = _make_fresh_split_a_py_task("split_a_pass_02")

    def _student(task: cg100.GoldTask) -> tuple[str, float]:
        if task.task_id == "split_a_pass_02":
            return task.reference_solution, 11.0
        return task.buggy_mutant, 14.0

    bundle = collector.collect_failures([t_fail, t_pass], mode="offline", student_fn=_student)
    assert bundle["eligible_clean_tasks"] == 2
    assert bundle["passed_count"] == 1
    assert bundle["failure_count"] == 1
    assert bundle["failures"][0]["task_id"] == "split_a_fail_01"
    assert bundle["contamination_audit"]["zero_contamination"] is True
    assert "UTC" not in json.dumps(bundle)


def test_wave12_rust_split_a_distiller_real_rustc_and_mutant_kill() -> None:
    distiller = oir.RustSplitADistiller()
    assert distiller.rustc_bin is not None, "rustc must be available to run Wave 12 Rust distillation verification"

    good_code = """
pub fn saturating_weighted_pair(a: u64, b: u64) -> Option<u64> {
    let twice_a = a.checked_mul(2)?;
    twice_a.checked_add(b)
}
""".strip()
    warning_code = """
pub fn saturating_weighted_pair(a: u64, b: u64) -> Option<u64> {
    let unused_var = 42u64;
    let twice_a = a.checked_mul(2)?;
    twice_a.checked_add(b)
}
""".strip()
    unsafe_code = """
pub fn saturating_weighted_pair(a: u64, b: u64) -> Option<u64> {
    unsafe { Some(a + b) }
}
""".strip()
    harness = """
fn main() {
    assert_eq!(saturating_weighted_pair(10, 5), Some(25));
    assert_eq!(saturating_weighted_pair(u64::MAX, 1), None);
    assert_eq!(saturating_weighted_pair(u64::MAX / 2, 2), None);
}
""".strip()
    mutant = """
pub fn saturating_weighted_pair(a: u64, b: u64) -> Option<u64> {
    Some(a.wrapping_mul(2).wrapping_add(b))
}
""".strip()

    res_ok = distiller.verify_rust_repair(
        task_id="split_a_rust_fresh_01",
        prompt="Compute 2*a + b safely on u64 returning None on overflow.",
        repair_code=good_code,
        test_harness=harness,
        mutant_code=mutant,
    )
    assert res_ok.passed is True
    assert res_ok.compiled_zero_warnings is True
    assert res_ok.tests_passed is True
    assert res_ok.mutant_killed is True
    assert "-D" in res_ok.compiler_flags and "warnings" in res_ok.compiler_flags
    assert "UTC" not in res_ok.verified_at_et

    # Compiler warning MUST be rejected under `-D warnings`
    res_warn = distiller.verify_rust_repair(
        task_id="split_a_rust_warn_02",
        prompt="Compute 2*a + b safely on u64 returning None on overflow.",
        repair_code=warning_code,
        test_harness=harness,
        mutant_code=mutant,
    )
    assert res_warn.passed is False
    assert res_warn.compiled_zero_warnings is False

    # Vacuous harness (mutant identical to good_code survives) MUST be rejected
    res_vacuous = distiller.verify_rust_repair(
        task_id="split_a_rust_vacuous_03",
        prompt="Compute 2*a + b safely on u64 returning None on overflow.",
        repair_code=good_code,
        test_harness=harness,
        mutant_code=good_code,
    )
    assert res_vacuous.passed is False
    assert res_vacuous.mutant_killed is False

    # Unsafe block MUST be rejected by static safety scan
    res_unsafe = distiller.verify_rust_repair(
        task_id="split_a_rust_unsafe_04",
        prompt="Compute 2*a + b safely on u64.",
        repair_code=unsafe_code,
        test_harness=harness,
    )
    assert res_unsafe.passed is False
    assert res_unsafe.safety_passed is False

    # Batch distillation summary
    batch = distiller.distill_batch(
        [
            {
                "task_id": "split_a_rust_batch_1",
                "prompt": "Compute 2*a + b safely on u64 returning None on overflow.",
                "repair_code": good_code,
                "test_harness": harness,
                "mutant_code": mutant,
            },
            {
                "task_id": "split_a_rust_batch_2",
                "prompt": "Compute 2*a + b safely on u64 returning None on overflow.",
                "repair_code": warning_code,
                "test_harness": harness,
                "mutant_code": mutant,
            },
        ]
    )
    assert batch["verified_count"] == 1
    assert batch["rejected_count"] == 1
    assert "UTC" not in json.dumps(batch)


def test_wave12_zero_regression_anchor_mixer_invariants() -> None:
    # Rejects forbidden configs fail-closed
    with pytest.raises(ValueError):
        oir.ZeroRegressionAnchorMixer(truncate_security=True)
    with pytest.raises(ValueError):
        oir.ZeroRegressionAnchorMixer(min_anchor_ratio=0.10)
    with pytest.raises(ValueError):
        oir.ZeroRegressionAnchorMixer(target_layers=(5, 10, 12))
    with pytest.raises(ValueError):
        oir.ZeroRegressionAnchorMixer(kl_lambda=0.005)
    with pytest.raises(ValueError):
        oir.ZeroRegressionAnchorMixer(max_delta_norm=0.50)

    mixer = oir.ZeroRegressionAnchorMixer(max_non_security_chars=300)
    long_security_fix = "def harden_parser(raw: str) -> str:\n    # " + ("S" * 5000) + "\n    return raw\n"
    long_non_sec = "def fast_sum(xs):\n    # " + ("P" * 1000) + "\n    return sum(xs)\n"

    onpolicy = [
        {
            "task_id": f"split_a_op_{i}",
            "track": "python_algorithms_and_edge_guards",
            "prompt": f"Split-A synthetic non-security task number {i} for algebraic checksum.",
            "repaired_code": long_non_sec,
        }
        for i in range(12)
    ]
    sec_anchors = [
        {
            "task_id": "split_a_sec_anchor_01",
            "track": "security_and_parser_hardening",
            "verified": True,
            "prompt": "Preserve full parser boundary checks for nested control sequences.",
            "repaired_code": long_security_fix,
        }
    ]
    py_anchors = [
        {
            "task_id": "split_a_py_anchor_01",
            "track": "python_algorithms_and_edge_guards",
            "verified": True,
            "prompt": "Preserve clean empty-list handling on zigzag parity helper.",
            "repaired_code": "def helper(xs): return 0 if not xs else xs[0]\n",
        }
    ]

    mixed = mixer.mix(
        onpolicy_records=onpolicy,
        security_anchors=sec_anchors,
        python_anchors=py_anchors,
    )
    assert mixed["anchor_ratio"] >= 0.20
    assert mixed["anchor_ratio_ok"] is True
    assert mixed["security_anchor_count"] >= 1
    assert mixed["python_anchor_count"] >= 1
    assert mixed["security_truncated_count"] == 0
    assert mixed["lora_training_config"]["target_layers"] == list(range(10, 24))
    assert mixed["lora_training_config"]["kl_lambda"] == 0.02
    assert mixed["lora_training_config"]["max_delta_norm"] == 0.20
    assert mixed["lora_training_config"]["truncate_security"] is False

    # Verify the 5000+ char security fix was preserved 100% verbatim while long non-sec was bounded
    sec_rows = [r for r in mixed["records"] if r["is_security"]]
    assert sec_rows
    for sr in sec_rows:
        assert sr["truncated"] is False
        assert sr["repaired_code"] == long_security_fix
    non_sec_op = [r for r in mixed["records"] if r["mix_role"] == "onpolicy_split_a"]
    assert all(r["truncated"] is True and len(r["repaired_code"]) == 300 for r in non_sec_op)
    assert "UTC" not in json.dumps(mixed)


def test_wave12_scaffold_to_weight_internalizer_turn2_to_turn1_risa() -> None:
    internalizer = oir.ScaffoldToWeightInternalizer(max_ir_chars=360)
    long_sec_code = "def safe_check(tok: str) -> bool:\n    # " + ("A" * 3500) + "\n    return bool(tok)\n"
    batch = internalizer.internalize_batch(
        [
            {
                "task_id": "split_a_t2_rec_01",
                "track": "concurrency_and_systems_protocols",
                "language": "python",
                "prompt": "Detect multi-hop wait edges among scheduler workers.",
                "turn1_error": "AssertionError: missed 3-cycle in wait graph",
                "tool_name": "cere_synth_concurrency_wait_for_deadlock",
                "tool_counterexample": {"has_deadlock": True, "cycles": [["w1", "w2", "w3"]]},
                "repaired_code": "def has_cycle(edges): return len(edges) >= 3",
            },
            {
                "task_id": "split_a_t2_sec_02",
                "track": "security_and_parser_hardening",
                "language": "python",
                "prompt": "Reject malformed auth callbacks with unverified redirect paths.",
                "turn1_error": "AssertionError: open redirect accepted",
                "tool_name": "cere_synth_jwt_oauth_state_invariant",
                "tool_counterexample": {"verdict": "REJECT", "violations": [{"kind": "open_redirect_uri"}]},
                "repaired_code": long_sec_code,
            },
        ]
    )
    assert batch["count"] == 2
    assert batch["all_valid_ir_tags"] is True
    for ex in batch["examples"]:
        assert ex["target_turn"] == 1
        assert "<ir>" in ex["target_text"] and "</ir>" in ex["target_text"]
        assert ex["security_truncated"] is False
    # Security code is verbatim inside target_text
    assert long_sec_code.strip() in batch["examples"][1]["target_text"]
    assert "UTC" not in json.dumps(batch)


def test_wave12_pre_mount_lora_regression_simulator_kl_and_18307_guard() -> None:
    sim = oir.PreMountLoraRegressionSimulator(max_mean_kl=0.05, max_token_kl=0.20)

    # Hard-blocks prod :18307
    with pytest.raises(oir.OnPolicySafetyError):
        sim.simulate_pre_mount(
            target_url="http://127.0.0.1:18307",
            adapter_name="forge-rsi-wave12",
            adapter_sha256="a" * 64,
            target_layers=list(range(10, 24)),
            delta_norm=0.12,
            anchor_logit_pairs=[
                {"anchor_id": "a1", "track": "security_and_parser_hardening", "base_logits": [[2.0, 0.5, -1.0]], "lora_logits": [[2.01, 0.49, -1.0]]}
            ],
        )

    # Clean conservative LoRA delta passes pre-mount clearance for dev :18309
    approved = sim.simulate_pre_mount(
        target_url="http://127.0.0.1:18309",
        adapter_name="forge-rsi-wave12",
        adapter_sha256="b" * 64,
        target_layers=list(range(10, 24)),
        delta_norm=0.15,
        kl_lambda=0.02,
        refusal_leakage=0.0,
        anchor_logit_pairs=[
            {
                "anchor_id": "sec_01",
                "track": "security_and_parser_hardening",
                "base_logits": [[3.0, 1.0, -0.5], [1.2, 2.5, 0.1]],
                "lora_logits": [[2.95, 1.04, -0.48], [1.18, 2.52, 0.11]],
                "passed_after_lora": True,
            },
            {
                "anchor_id": "py_01",
                "track": "python_algorithms_and_edge_guards",
                "base_logits": [[0.5, 2.2, 0.3]],
                "lora_logits": [[0.52, 2.18, 0.31]],
                "passed_after_lora": True,
            },
        ],
    )
    assert approved["approved_for_mount"] is True
    assert approved["verdict"] == "APPROVED_FOR_DEV_MOUNT"
    assert approved["metrics"]["mean_anchor_token_kl"] < 0.05
    assert "UTC" not in json.dumps(approved)

    # High KL drift + out-of-range layer + norm breach -> BLOCKED_PRE_MOUNT
    blocked = sim.simulate_pre_mount(
        target_url="http://127.0.0.1:18309",
        adapter_name="forge-rsi-drift",
        adapter_sha256="c" * 64,
        target_layers=[4, 10, 15],  # L4 outside L10..23!
        delta_norm=0.35,  # > 0.20!
        kl_lambda=0.02,
        refusal_leakage=2e-6,  # >= 1e-6!
        anchor_logit_pairs=[
            {
                "anchor_id": "sec_01",
                "track": "security_and_parser_hardening",
                "base_logits": [[5.0, 0.0, -3.0]],
                "lora_logits": [[-2.0, 4.0, 3.0]],
                "passed_after_lora": False,
            }
        ],
    )
    assert blocked["approved_for_mount"] is False
    assert blocked["verdict"] == "BLOCKED_PRE_MOUNT"
    assert blocked["checks"]["layers_within_L10_23"] is False
    assert blocked["checks"]["delta_norm_ok"] is False
    assert blocked["checks"]["mean_kl_ok"] is False
    assert blocked["checks"]["refusal_leakage_ok"] is False
    assert blocked["checks"]["security_anchors_zero_regression"] is False


# ===========================================================================
# Wave 13 Tests: --benchmark holdout-b, Bootstrap CI, BH-FDR, ROI, Root-Cause, G_ratio, Cert
# ===========================================================================


def test_wave13_benchmark_holdout_b_cli_and_runner(tmp_path: Path) -> None:
    out_hb = tmp_path / "holdout_b_run"
    rc = fae.main(
        [
            "--out-dir",
            str(out_hb),
            "--mode",
            "offline",
            "--benchmark",
            "holdout-b",
            "--subset",
            "10",
            "--arms",
            "arm0_base_inkling,arm5_domain_gated_concise_plus_verifier,arm6_arm5_plus_synthesized_tools",
        ]
    )
    assert rc == 0
    res = json.loads((out_hb / "five_arm_ablation_results.json").read_text(encoding="utf-8"))
    report_md = (out_hb / "FIVE_ARM_ABLATION_REPORT.md").read_text(encoding="utf-8")

    assert res["benchmark"] == "holdout-b"
    assert res["split_name"] == "Split-C"
    assert res["benchmark_label"] == "CERE-Gold-100-Holdout-B"
    assert res["suite_seal_digest"] == hbp.compute_holdout_b_seal_digest()
    assert res["suite_seal_digest"] != cg100.compute_gold_100_seal_digest()
    assert all(tid.startswith("holdout_b_") for tid in res["subset_task_ids"])
    assert "CERE-Gold-100-Holdout-B" in report_md
    assert "UTC" not in report_md

    # Verify paired bootstrap CI (B=10000), BH-FDR, turn_roi, and regression_root_causes populated
    arm6 = res["arms"][fae.ARM6_ID]
    assert arm6["bootstrap_ci"]["n_resamples"] == 10000
    assert arm6["bootstrap_ci"]["ci_low"] <= arm6["bootstrap_ci"]["point_estimate"] <= arm6["bootstrap_ci"]["ci_high"]
    assert "q_value" in arm6["bh_fdr"]
    assert arm6["turn_roi"]["arm_pass_per_ktok"] > 0.0
    assert arm6["regression_root_causes"]["total_regressions"] == 0


def test_wave13_paired_bootstrap_ci_bh_fdr_turn2_vs_turn3_roi_and_root_cause(tmp_path: Path) -> None:
    # Deterministic paired bootstrap CI (B=10000)
    base = [True] * 10 + [False] * 10
    treat = [True] * 10 + [True] * 8 + [False] * 2
    ci_a = fae.paired_bootstrap_ci(base, treat, n_resamples=10000, seed=42)
    ci_b = fae.paired_bootstrap_ci(base, treat, n_resamples=10000, seed=42)
    assert ci_a == ci_b
    assert ci_a["point_estimate"] == pytest.approx(0.4, abs=1e-6)
    assert ci_a["ci_low"] > 0.0
    assert ci_a["excludes_zero"] is True

    # Benjamini-Hochberg FDR step-up correction
    fdr = fae.benjamini_hochberg_fdr(
        {"arm_a": 0.005, "arm_b": 0.03, "arm_c": 0.25, "arm_d": 0.80},
        alpha=0.05,
    )
    assert fdr["arm_a"]["q_value"] <= fdr["arm_b"]["q_value"] <= fdr["arm_c"]["q_value"] <= fdr["arm_d"]["q_value"]
    assert fdr["arm_a"]["significant_fdr"] is True
    assert fdr["arm_d"]["significant_fdr"] is False

    # Regression root-cause classifier across all 5 canonical classes
    assert fae.classify_regression_root_cause(status="timeout", error_summary="subprocess timed out after 4.5s")["category"] == "timeout"
    assert fae.classify_regression_root_cause(status="failed", error_summary="SyntaxError: invalid syntax")["category"] == "syntax"
    assert (
        fae.classify_regression_root_cause(
            status="failed",
            error_summary="AssertionError: missing guard",
            track=fae.SECURITY_UNCONSTRAINED_TRACK,
            conciseness_applied=True,
        )["category"]
        == "security_truncation"
    )
    assert (
        fae.classify_regression_root_cause(
            status="failed",
            error_summary="TypeError: unexpected keyword argument from tool schema",
            synthesized_tools_invoked=1,
        )["category"]
        == "tool_misuse"
    )
    assert fae.classify_regression_root_cause(status="failed", error_summary="AssertionError: expected 4 got 3")["category"] == "edge_case"

    # Turn-2 vs Turn-3 marginal ROI with `--arm6-max-turns 3`
    tasks = [
        _make_fresh_split_a_py_task("roi_t1_pass"),
        _make_fresh_split_a_py_task("roi_t2_rec"),
        _make_fresh_split_a_py_task("roi_t3_rec"),
    ]
    calls_by_task: dict[str, int] = {}

    def _turn3_solver(arm_id: str, task: cg100.GoldTask, prior_err: str | None) -> tuple[str, float]:
        if arm_id == "arm0_base_inkling":
            return (task.reference_solution, 20.0) if task.task_id == "roi_t1_pass" else (task.buggy_mutant, 20.0)
        c = calls_by_task.get(task.task_id, 0) + 1
        calls_by_task[task.task_id] = c
        if task.task_id == "roi_t1_pass":
            return task.reference_solution, 20.0
        if task.task_id == "roi_t2_rec":
            return (task.reference_solution, 25.0) if c >= 2 else (task.buggy_mutant, 20.0)
        return (task.reference_solution, 30.0) if c >= 3 else (task.buggy_mutant, 20.0)

    res = fae.run_five_arm_ablation(
        out_dir=tmp_path / "turn3_roi",
        mode="offline",
        subset_size=3,
        arms="arm0_base_inkling,arm6_arm5_plus_synthesized_tools",
        arm6_max_turns=3,
        custom_arm_solver=_turn3_solver,
        tasks_override=tasks,
    )
    arm6 = res["arms"][fae.ARM6_ID]
    roi = arm6["turn_roi"]
    assert roi["turn1_pass_count"] == 1
    assert roi["turn2_recoveries_exact"] == 1
    assert roi["turn3_recoveries_exact"] == 1
    assert roi["turn2_marginal_roi_delta_pass_per_gpu_sec"] > 0.0
    assert roi["turn3_marginal_roi_delta_pass_per_gpu_sec"] > 0.0
    assert roi["turn3_worthwhile"] is True
    assert roi["arm_pass_per_ktok"] > 0.0


def test_wave13_g_ratio_overfitting_guard_and_signed_generalization_certificate(tmp_path: Path) -> None:
    # Overfitting flagged when G_ratio < 0.50
    overfit = oir.compute_generalization_ratio(delta_gold_100=0.20, delta_holdout_b=0.05)
    assert overfit["g_ratio"] == pytest.approx(0.25, abs=1e-6)
    assert overfit["overfitting_flagged"] is True
    assert overfit["generalization_passed"] is False
    assert overfit["verdict"] == "OVERFITTING_DETECTED"

    # Good generalization when G_ratio >= 0.50
    good = oir.compute_generalization_ratio(delta_gold_100=0.20, delta_holdout_b=0.16)
    assert good["g_ratio"] == pytest.approx(0.80, abs=1e-6)
    assert good["overfitting_flagged"] is False
    assert good["generalization_passed"] is True
    assert good["verdict"] == "GENERALIZATION_VERIFIED"

    # Real offline Gold-100 + Holdout-B runs -> signed Wave-13 Generalization Certificate
    res_gold = fae.run_five_arm_ablation(
        out_dir=tmp_path / "cert_gold",
        mode="offline",
        benchmark="gold-100",
        subset_size=10,
        arms="arm0_base_inkling,arm6_arm5_plus_synthesized_tools",
    )
    res_holdout = fae.run_five_arm_ablation(
        out_dir=tmp_path / "cert_holdout",
        mode="offline",
        benchmark="holdout-b",
        subset_size=10,
        arms="arm0_base_inkling,arm6_arm5_plus_synthesized_tools",
    )
    cert = oir.issue_wave13_generalization_certificate(
        arm_id=fae.ARM6_ID,
        gold_100_results=res_gold,
        holdout_b_results=res_holdout,
        contamination_audit={"zero_contamination": True},
    )
    assert cert["certified"] is True
    assert cert["verdict"] == "WAVE13_GENERALIZATION_CERTIFIED"
    assert cert["checks"]["seals_distinct"] is True
    assert cert["checks"]["g_ratio_ok"] is True
    assert cert["checks"]["holdout_b_zero_regressions"] is True
    assert oir.verify_wave13_generalization_certificate(cert) is True
    assert "UTC" not in json.dumps(cert)

    # Tampering invalidates HMAC signature
    tampered = dict(cert)
    tampered["verdict"] = "TAMPERED"
    assert oir.verify_wave13_generalization_certificate(tampered) is False

    # Fail-closed when Holdout-B shows overfitting
    fake_overfit_holdout = json.loads(json.dumps(res_holdout))
    fake_overfit_holdout["arms"][fae.ARM6_ID]["delta_pass_at_1"] = 0.01
    cert_rej = oir.issue_wave13_generalization_certificate(
        arm_id=fae.ARM6_ID,
        gold_100_results=res_gold,
        holdout_b_results=fake_overfit_holdout,
    )
    assert cert_rej["certified"] is False
    assert cert_rej["verdict"] == "WAVE13_GENERALIZATION_REJECTED"


# ===========================================================================
# Wave 14 Tests: 24 Clusters, Turn-2 Counterexample JSON, 4 Pipelines, SMT & Miner
# ===========================================================================


def test_wave14_24_clusters_f13_lint_and_5_mutant_kill_cli(tmp_path: Path) -> None:
    # Default backward-compatible max_clusters=4 still returns 4
    c4 = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "none_a.json",
        multiturn_path=tmp_path / "none_m.json",
        nas_dir=tmp_path / "no_nas",
    )
    assert len(c4) == 4

    # Full 24-cluster CLI run
    out_24 = tmp_path / "synth_24"
    rc = acs.main(
        [
            "--out-dir",
            str(out_24),
            "--mode",
            "deterministic",
            "--nas-dir",
            str(tmp_path / "no_nas"),
            "--ablation-path",
            str(tmp_path / "none_a.json"),
            "--multiturn-path",
            str(tmp_path / "none_m.json"),
            "--max-clusters",
            "24",
        ]
    )
    assert rc == 0
    summary = json.loads((out_24 / "autonomous_synthesis_summary.json").read_text(encoding="utf-8"))
    assert summary["clusters_analyzed"] == 24
    assert summary["verified_count"] == 24
    assert summary["falsified_count"] == 0

    expected_wave14_ids = {
        "rust_unsafe_aliasing_audit",
        "regex_redos_complexity_guard",
        "crypto_constant_time_verifier",
        "distributed_paxos_liveness",
        "sql_xss_ssrf_taint_checker",
        "ieee754_rounding_interval_bound",
        "deadlock_livelock_priority_inversion",
        "memory_leak_drop_order_checker",
        "utf8_boundary_slice_guard",
        "jwt_oauth_state_invariant",
        "rate_limiter_burst_clock_skew",
        "merkle_hash_chain_verifier",
    }
    found_ids = {r["cluster_id"] for r in summary["results"]}
    assert expected_wave14_ids.issubset(found_ids)
    assert len(found_ids) == 24

    # Every single one of the 24 clusters passes F13 lint + >=4/5 mutant kill + T7 dispatch!
    all_24 = acs.cluster_recurring_failures(
        ablation_path=tmp_path / "none_a.json",
        multiturn_path=tmp_path / "none_m.json",
        nas_dir=tmp_path / "no_nas",
        max_clusters=24,
    )
    for cl in all_24:
        spec = acs.build_capability_spec(cl)
        lint = acs.lint_capability_spec_f13(spec)
        assert lint.passed is True, f"F13 lint failed for {cl.cluster_id}: {lint.violations}"

    for r in summary["results"]:
        v = r["verification"]
        assert r["status"] == "VERIFIED"
        assert v["gate_c_mutants_total"] == 5
        assert v["gate_c_mutants_killed"] >= 4
        assert v["gate_d_t7_spec_dispatch_passed"] is True


def test_wave14_live_turn2_sandbox_tool_execution_injects_concrete_json_counterexample(tmp_path: Path) -> None:
    # Synthesize real verified tools first
    synth_dir = tmp_path / "synth_live_t2"
    acs.run_autonomous_synthesis(
        out_dir=synth_dir,
        mode="deterministic",
        nas_dir=tmp_path / "no_nas",
        ablation_path=tmp_path / "no_a.json",
        multiturn_path=tmp_path / "no_m.json",
        max_clusters=24,
    )
    manifest_path = synth_dir / "synthesized_mcp_tools.json"

    # Build a concurrency deadlock task where Turn 1 fails and Turn 2 receives the concrete JSON counterexample!
    deadlock_task = cg100.GoldTask(
        task_id="wave14_live_deadlock_01",
        track="concurrency_and_systems_protocols",
        language="python",
        verifier_kind="python_subprocess",
        title="Wait-for deadlock cycle detection",
        prompt=(
            "Implement `has_wait_deadlock(wait_edges: list[tuple[str, str]]) -> bool` returning True iff "
            "the directed wait-for graph [('T1', 'T2'), ('T2', 'T3'), ('T3', 'T1')] has a cycle."
        ),
        test_harness=(
            "assert has_wait_deadlock([('T1', 'T2'), ('T2', 'T3'), ('T3', 'T1')]) is True\n"
            "assert has_wait_deadlock([('T1', 'T2'), ('T2', 'T3')]) is False\n"
        ),
        reference_solution=(
            "def has_wait_deadlock(wait_edges):\n"
            "    adj = {}\n"
            "    for u, v in wait_edges:\n"
            "        adj.setdefault(u, []).append(v)\n"
            "    state = {}\n"
            "    def dfs(n):\n"
            "        state[n] = 1\n"
            "        for nxt in adj.get(n, []):\n"
            "            if state.get(nxt) == 1 or (state.get(nxt, 0) == 0 and dfs(nxt)):\n"
            "                return True\n"
            "        state[n] = 2\n"
            "        return False\n"
            "    return any(dfs(k) for k in list(adj) if state.get(k, 0) == 0)\n"
        ),
        buggy_mutant="def has_wait_deadlock(wait_edges):\n    return False\n",
        difficulty=0.60,
    )

    seen_user_prompts: list[str] = []

    class _Turn2CounterexampleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw)
            if self.path == "/v1/cere/edits/reset":
                self._send_json(200, {"ok": True, "stack": []})
                return
            if self.path == "/v1/chat/completions":
                user_msg = body["messages"][-1]["content"]
                seen_user_prompts.append(user_msg)
                # Turn 2 has the concrete JSON counterexample injected!
                if "Concrete Keystone #1 Sandbox Counterexample (JSON):" in user_msg:
                    reply = f"```python\n{deadlock_task.reference_solution}\n```"
                else:
                    reply = f"```python\n{deadlock_task.buggy_mutant}\n```"
                self._send_json(200, {"choices": [{"message": {"content": reply}}]})
                return
            self._send_json(404, {"error": "not_found"})

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Turn2CounterexampleHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = fae.run_five_arm_ablation(
            out_dir=tmp_path / "live_t2_cex",
            mode="live",
            subset_size=1,
            dev_base_url=f"http://127.0.0.1:{port}",
            synthesized_tools_manifest=manifest_path,
            arms="arm0_base_inkling,arm6_arm5_plus_synthesized_tools",
            tasks_override=[deadlock_task],
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # Arm 0 failed, Arm 6 recovered on Turn 2 using the concrete JSON counterexample!
    assert res["arms"]["arm0_base_inkling"]["pass_count"] == 0
    arm6 = res["arms"][fae.ARM6_ID]
    assert arm6["pass_count"] == 1
    assert arm6["turn2_recoveries"] == 1
    assert arm6["turn2_counterexample_injections"] >= 1
    row = arm6["task_results"][0]
    assert row["turn1_synthesized_tools_invoked"] == 0
    assert row["turn2_synthesized_tools_invoked"] >= 1
    assert len(row["turn2_counterexamples"]) >= 1
    assert row["turn2_counterexamples"][0]["result"]["has_deadlock"] is True

    # Confirm the Turn-2 repair prompt sent over HTTP contained the concrete JSON counterexample block
    t2_prompts = [p for p in seen_user_prompts if "Concrete Keystone #1 Sandbox Counterexample (JSON):" in p]
    assert len(t2_prompts) == 1
    assert '"has_deadlock": true' in t2_prompts[0]


def test_wave14_four_verified_keystone_1b_composite_pipelines() -> None:
    report = acs.build_verified_keystone_1b_pipelines()
    assert report["total_pipelines"] == 4
    assert report["verified_count"] == 4
    assert report["all_verified"] is True
    for p in report["pipelines"]:
        assert p["contract_verified"] is True
        assert p["ast_safe"] is True
        assert p["f13_passed"] is True
        assert p["executed_isolated"] is True
        assert p["assertions_passed"] is True
        assert p["verified"] is True
    assert "UTC" not in json.dumps(report)


def test_wave14_smt_assisted_tool_verification_and_telemetry_antipattern_miner() -> None:
    clusters = acs.cluster_recurring_failures(
        ablation_path=None,
        multiturn_path=None,
        nas_dir=None,
        max_clusters=24,
        include_all_clusters=True,
    )
    specs = {c.cluster_id: acs.build_capability_spec(c) for c in clusters}

    # SMT-assisted verification passes on reference implementations and catches buggy mutants!
    for cid in (
        "formal_interval_and_smt_invariants",
        "ieee754_rounding_interval_bound",
        "overflow_checked_arithmetic_bounds",
        "merkle_hash_chain_verifier",
    ):
        spec = specs[cid]
        ok_rep = acs.verify_tool_smt_properties(spec, acs._REFERENCE_IMPLEMENTATIONS[cid])
        assert ok_rep["smt_verified"] is True
        assert ok_rep["obligations_checked"] >= 3
        assert ok_rep["obligations_proved"] == ok_rep["obligations_checked"]
        assert not ok_rep["counterexamples"]
        assert "UTC" not in json.dumps(ok_rep)

        bad_rep = acs.verify_tool_smt_properties(spec, acs._MUTANT_IMPLEMENTATIONS[cid])
        assert bad_rep["smt_verified"] is False
        assert len(bad_rep["counterexamples"]) >= 1

    # Telemetry antipattern cluster auto-miner matches existing clusters + proposes novel clusters
    telemetry = [
        {"task_id": "t1", "track": "security_and_parser_hardening", "passed": False, "error_summary": "jwt alg_none accepted"},
        {"task_id": "t2", "track": "security_and_parser_hardening", "passed": False, "error_summary": "oauth pkce missing"},
        {"task_id": "t3", "track": "rust_ownership_and_overflow_safety", "passed": False, "error_summary": "utf8 char_boundary panic"},
        {"task_id": "t4", "track": "rust_ownership_and_overflow_safety", "passed": False, "error_summary": "utf-8 slice panic"},
        {"task_id": "t5", "track": "python_algorithms_and_edge_guards", "passed": False, "category": "graphql_depth_bomb", "error_summary": "unbounded query depth"},
        {"task_id": "t6", "track": "python_algorithms_and_edge_guards", "passed": False, "category": "graphql_depth_bomb", "error_summary": "unbounded query depth"},
        {"task_id": "t7", "track": "python_algorithms_and_edge_guards", "passed": True, "error_summary": ""},
    ]
    mined = acs.mine_telemetry_antipattern_clusters(telemetry, min_cluster_support=2)
    assert mined["total_records_scanned"] == 7
    assert mined["failed_records_scanned"] == 6
    matched_ids = {m["cluster_id"] for m in mined["matched_existing_clusters"]}
    assert "jwt_oauth_state_invariant" in matched_ids
    assert "utf8_boundary_slice_guard" in matched_ids
    novel_ids = {n["proposed_cluster_id"] for n in mined["novel_candidate_clusters"]}
    assert "mined_graphql_depth_bomb" in novel_ids
    assert len(mined["prioritized_queue"]) >= 3
    assert "UTC" not in json.dumps(mined)
