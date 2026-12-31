"""Hermetic unit tests for tools/forge_inkling_eval/rsi_6h_snapshot_and_remediator.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "forge_inkling_eval"))
import rsi_6h_snapshot_and_remediator as mod


def test_parse_watchdog_and_cooldown_plan() -> None:
    md = (
        "| Severity | Category | Unit / Sink | Summary |\n"
        "|---|---|---|---|\n"
        "| **CRITICAL** | `cere_nightly_gpu_failure` | `cere-nightly-gpu.service` | 5 failed |\n"
        "| **HIGH** | `green_exit0_zombie` | `axon-local-distill.service` | stale 105h |\n"
        "| **HIGH** | `unit_nonzero_exit` | `axon-rsi-telemetry-benches.service` | rc=1 |\n"
        "| **WARN** | `auto_upgrade_drift` | `axon-auto-upgrade` | wrong branch |\n"
    )
    parsed = mod.parse_watchdog_findings(md)
    assert len(parsed) == 4
    assert parsed[0]["severity"] == "critical" and parsed[0]["unit"] == "cere-nightly-gpu.service"

    history = [{"ts": 99000.0, "unit": "axon-local-distill.service", "category": "green_exit0_zombie"}]
    active, skipped = mod.build_watchdog_remediation_plan(parsed, history, now_ts=100000.0, cooldown_hours=24.0)
    assert [a["unit"] for a in active] == ["cere-nightly-gpu.service", "axon-rsi-telemetry-benches.service"]
    assert active[0]["action_type"] == "worktree_code_fix"
    assert active[1]["action_type"] == "safe_service_triage"
    assert len(skipped) == 2


def test_deltas_regressions_lessons_gpu0_and_roi(tmp_path: Path) -> None:
    prev = [
        {"ts": 80000.0, "metrics": {"local_solve_rate": 0.60, "watchdog_critical_count": 0}},
        {"ts": 90000.0, "metrics": {"local_solve_rate": 0.55, "watchdog_critical_count": 0}},
    ]
    d = mod.compute_snapshot_deltas(
        {"local_solve_rate": 0.48, "watchdog_critical_count": 1},
        prev,
        regression_threshold=0.03,
        now_ts=100000.0,
    )
    assert d["delta_vs_prev_6h"]["local_solve_rate"] == -0.07
    assert d["delta_vs_7d_best"]["local_solve_rate"] == -0.12
    assert {r["metric"] for r in d["regressions"]} == {"local_solve_rate", "watchdog_critical_count"}

    lp = tmp_path / "lessons.jsonl"
    for i in range(5):
        rec = mod.append_lesson_or_failure(
            loop_name="zero_yield_loop",
            verdict="ZOMBIE",
            failure_class="green_exit0_zombie",
            root_cause_why="zero output streak",
            git_sha="abc1234",
            adapter_sha256="sha999",
            before_metrics={"acc": 0.50},
            after_metrics={"acc": 0.48},
            wall_s=1800.0,
            now_ts=95000.0 + i,
            ledger_path=lp,
        )
        assert rec["metric_deltas"]["acc"] == -0.02 and rec["wrong_acc"] == 0

    roi = mod.compute_loop_roi_and_throttles(mod._read_jsonl_safe(lp), now_ts=100000.0)
    assert len(roi["throttle_candidates"]) == 1
    assert roi["throttle_candidates"][0]["loop_name"] == "zero_yield_loop"

    assert mod.check_gpu0_admission(temp_c=72.0, free_vram_gib=32.0, priority_tier=2)["admitted"] is True
    assert mod.check_gpu0_admission(temp_c=89.0, free_vram_gib=32.0, priority_tier=2)["admitted"] is False
    assert mod.check_gpu0_admission(temp_c=83.0, free_vram_gib=20.0, priority_tier=0)["admitted"] is True


def test_run_6h_cycle_and_selftest(tmp_path: Path) -> None:
    wmd = tmp_path / "RSI_HEALTH_WATCHDOG.md"
    wmd.write_text("| **CRITICAL** | `cere_nightly_gpu_failure` | `cere-nightly-gpu.service` | failed |\n", encoding="utf-8")
    (tmp_path / "NEON_RELIANCE_RSI_LEDGER.jsonl").write_text(json.dumps({"local_solve_rate": 0.50}) + "\n", encoding="utf-8")
    sl = tmp_path / "snaps.jsonl"
    ll = tmp_path / "lessons.jsonl"
    rep = mod.run_6h_cycle(
        telemetry_dir=tmp_path,
        snapshot_ledger=sl,
        lessons_ledger=ll,
        watchdog_md=wmd,
        git_sha="head123",
        execute_remediations=True,
        remediate_fn=lambda item: {"ok": True, "verdict": "FIXED", "wrong_acc": 0},
        now_ts=100000.0,
    )
    assert rep["ok"] is True and rep["wrong_acc"] == 0
    assert len(mod._read_jsonl_safe(sl)) == 1
    assert len(mod._read_jsonl_safe(ll)) == 1
    assert mod._self_test()["ok"] is True
