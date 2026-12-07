#!/usr/bin/env python3
"""One-command pure-CPU RSI Smoke-All Verification Suite (< 30s).

Runs fast unit tests and self-tests across all 10 RSI pillars (Fusen Router,
WeightLab, Loopgate RSI, CERE Math RSI, Autoresearch, Mode Selector, Watchdog,
and Command Center) plus Golden Invariant checks (`WrongAcc == 0`, GPU 1 untouched).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

CHECKS: list[tuple[str, list[str]]] = [
    ("fusen_router_unit", [sys.executable, "-m", "unittest", "tests_fusen_router.py"]),
    ("ecosystem_autoresearch_unit", [sys.executable, "-m", "unittest", "tests_ecosystem_autoresearch.py"]),
    ("mode_selector_unit", [sys.executable, "-m", "unittest", "tests_mode_ab_bench_and_selector.py"]),
    ("weightlab_v2_unit", [sys.executable, "-m", "unittest", "tests_weightlab_v2.py"]),
    ("loopgate_rsi_selftest", [sys.executable, "loopgate_rsi_runner.py", "--self-test"]),
    ("cere_math_rsi_selftest", [sys.executable, "cere_math_rsi_runner.py", "--self-test"]),
    ("watchdog_selftest", [sys.executable, "axon_rsi_health_watchdog.py", "--self-test"]),
    ("command_center_selftest", [sys.executable, "rsi_command_center.py", "--self-test"]),
    ("causal_worker_selftest", [sys.executable, str(THIS_DIR.parent / "cere_intelligence" / "causal_verification_worker.py"), "--self-test"]),
    ("rlvr_contamination_selftest", [sys.executable, str(THIS_DIR.parent / "looped_coder" / "rlvr_contamination_guard.py"), "--self-test"]),
    ("neon_diff_verifier_selftest", [sys.executable, "neon_diff_verifier.py", "--self-test"]),
    ("lora_canary_gate_selftest", [sys.executable, "lora_canary_gate.py", "--self-test"]),
    ("micode_trace_miner_selftest", [sys.executable, "micode_trace_rlvr_miner.py", "--self-test"]),
    ("axon_rsi_dispatch_selftest", [sys.executable, "axon_rsi_dispatch.py", "--self-test"]),
    ("north_star_scorecard_selftest", [sys.executable, "rsi_north_star_scorecard.py", "--self-test"]),
    ("repo_lora_builder_selftest", [sys.executable, "repo_lora_dataset_builder.py", "--self-test"]),
    ("neon_review_harvester_selftest", [sys.executable, "neon_review_rlvr_harvester.py", "--self-test"]),
    ("repo_lora_refresh_selftest", [sys.executable, "repo_lora_nightly_refresh.py", "--self-test"]),
    ("repo_lora_autoresearch_selftest", [sys.executable, "repo_lora_autoresearch.py", "--self-test"]),
    ("nanogpt_speedrun_arch_selftest", [sys.executable, "nanogpt_speedrun_arch.py", "--self-test"]),
    ("trainbench_selftest", [sys.executable, "trainbench.py", "--self-test"]),
    ("trainbench_telemetry_selftest", [sys.executable, "trainbench_telemetry.py", "--self-test"]),
    ("cere_grpo_rlvr_selftest", [sys.executable, "cere_grpo_rlvr.py", "--self-test"]),
    ("dual_code_reviewer_selftest", [sys.executable, "dual_code_reviewer.py", "--self-test"]),
    ("best_of_n_verifier_selftest", [sys.executable, "best_of_n_verifier.py", "--self-test"]),
    ("polyglot_hotloop_rsi_selftest", [sys.executable, "polyglot_hotloop_rsi_runner.py", "--self-test"]),
    ("superopt_worker_dryrun", [sys.executable, "axon_superopt_worker.py", "--dry-run", "--max-tickets", "1"]),
    ("live_failure_harvester_selftest", [sys.executable, "live_failure_to_rlvr_harvester.py", "--self-test"]),
    ("rsi_artifact_gc_selftest", [sys.executable, "rsi_artifact_gc.py", "--self-test"]),
    ("axon_smallmodel_selftest", [sys.executable, "axon_train_smallmodel.py", "--self-test"]),
    ("smallmodel_rsi_selftest", [sys.executable, "axon_smallmodel_rsi_runner.py", "--self-test"]),
    ("axon_smallmodel_infer_selftest", [sys.executable, "axon_smallmodel_infer.py", "--self-test"]),
    ("axon_decision_heads_selftest", [sys.executable, "axon_train_decision_heads.py", "--self-test"]),
    ("axon_drafter_export_selftest", [sys.executable, "axon_drafter_export.py", "--self-test"]),
    ("axon_bpe_corpus_selftest", [sys.executable, "axon_build_bpe_corpus.py", "--self-test"]),
    ("axon_calibrate_jev_selftest", [sys.executable, "axon_calibrate_jev.py", "--self-test"]),
    ("axon_drafter_distill_kd_selftest", [sys.executable, "axon_drafter_distill_kd.py", "--self-test"]),
    ("axon_reviewer_lora_selftest", [sys.executable, "axon_train_reviewer_lora.py", "--self-test"]),
    ("repo_lora_ablation_selftest", [sys.executable, "repo_lora_ablation_eval.py", "--self-test"]),
    ("axon_spec_decode_bench_selftest", [sys.executable, "axon_spec_decode_bench.py", "--self-test"]),
    ("axon_meta_contracts_selftest", [sys.executable, "axon_meta_contracts.py", "--self-test"]),
    ("axon_contained_selftest", [sys.executable, str(THIS_DIR.parent / "axon_contained" / "axon_contained.py"), "--self-test"]),
    ("axon_mcp_server_selftest", [sys.executable, str(THIS_DIR.parent / "axon_contained" / "axon_mcp_server.py"), "--self-test"]),
    ("axon_ci_gate_selftest", [sys.executable, str(THIS_DIR.parent / "axon_contained" / "axon_ci_gate.py"), "--self-test"]),
    ("cere_control_selftest", [sys.executable, str(THIS_DIR.parent / "axon_stack" / "cere_control.py"), "--self-test"]),
    ("loopgate_enterprise_selftest", [sys.executable, str(THIS_DIR.parent / "axon_stack" / "loopgate_enterprise.py"), "--self-test"]),
    ("axon_pkg_micode_selftest", [sys.executable, str(THIS_DIR.parent / "axon_stack" / "axon_pkg_and_micode.py"), "--self-test"]),
    ("axon_stack_selftest", [sys.executable, str(THIS_DIR.parent / "axon_stack" / "axon_stack.py"), "--self-test"]),
    ("axon_anchor_parity_check", [sys.executable, "-c", "import subprocess; from pathlib import Path; import axon_rsi_dispatch as a; p=Path('rsi_smoke_all.py'); assert not Path('/usr/local/bin/axon-anchor').is_file() or a.extract_symbol_anchors(p, 10) == subprocess.check_output(['/usr/local/bin/axon-anchor', str(p), '10'], text=True).splitlines()"]),
    ("warm_weightlab_syntax_and_imports", [sys.executable, "-c", "import ast; src=open('warm_weightlab_daemon.py').read(); ast.parse(src); assert 'from datetime import datetime, timezone' in src"]),
]


def main() -> int:
    t0 = time.perf_counter()
    failed: list[str] = []
    for name, cmd in CHECKS:
        st = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(THIS_DIR), capture_output=True, text=True, timeout=60, check=False)
        ms = round((time.perf_counter() - st) * 1000.0, 1)
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"[{status}] {name:30s} ({ms:6.1f}ms)")
        if proc.returncode != 0:
            failed.append(name)
            print(proc.stdout[-400:])
            print(proc.stderr[-400:])
    total_s = round(time.perf_counter() - t0, 2)
    print(f"\nrsi-smoke-all: {len(CHECKS) - len(failed)}/{len(CHECKS)} passed in {total_s}s")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
