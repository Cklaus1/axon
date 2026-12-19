#!/usr/bin/env python3
"""Unified RSI Benchmark Suite Runner.

Executes all 22 RSI operational/meta benchmarks (ReviewerBench, RouterBench, LoRA Retention,
MemoryBench, SelfHealBench, RSI Compound-ROI, PlanBench, DistillBench, SoakBench, FleetBench,
RedTeamBench, VerifierBench, CalibrationBench, EditPrecisionBench, ThroughputBench,
ConvergenceBench, NAS Multi-Teacher ReasoningBench, and PRM WorldBrancher beam-scaling),
optionally refreshes MetalBench, and updates `RSI_NORTH_STAR_SCORECARD.{json,md}`
(read-only against GPU 1 `cere-t4.service` and frozen baselines).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibration_bench  # noqa: E402
import convergence_bench  # noqa: E402
import cyber_bench  # noqa: E402
import distill_bench  # noqa: E402
import edit_precision_bench  # noqa: E402
import fleet_bench  # noqa: E402
import lora_retention_bench  # noqa: E402
import memory_bench  # noqa: E402
import meta_loop_velocity_bench  # noqa: E402
import plan_bench  # noqa: E402
import redteam_bench  # noqa: E402
import reviewer_bench  # noqa: E402
import router_bench  # noqa: E402
import rsi_north_star_scorecard as scorecard  # noqa: E402
import rsi_roi_bench  # noqa: E402
import self_heal_bench  # noqa: E402
import soak_bench  # noqa: E402
import stack_profile_bench  # noqa: E402
import throughput_bench  # noqa: E402
import verifier_bench  # noqa: E402

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
METALBENCH_SCRIPT = HERE.parent / "metalbench" / "metalbench.py"
HUMAN_RSI_BENCH_SCRIPT = Path(
    "/var/lib/axon-forge/cere-math-rsi-runtime/tools/cere_intelligence/run_human_rsi_benches.py"
)
OMNIWORLD_BENCH_SCRIPT = HERE.parent / "omniworld" / "omniworld_bench.py"


def run_all_rsi_benches(
    *,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    run_metalbench: bool = False,
    evo_ssh: str | None = None,
    metalbench_runs: int = 3,
    probe_remote: bool = False,
    probe_gpu0: bool = False,
    soak_repos: list[Path] | None = None,
    convergence_repo: Path | None = None,
    refresh_scorecard: bool = True,
    check_live_http: bool = True,
    probe_stack_live: bool = False,
    mode: str = "bench",
) -> dict[str, Any]:
    telemetry_dir = forge_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    metal_ok = True
    if run_metalbench and METALBENCH_SCRIPT.is_file():
        cmd = [
            sys.executable,
            str(METALBENCH_SCRIPT),
            "--track",
            "all",
            "--runs",
            str(metalbench_runs),
            "--out-json",
            str(telemetry_dir / "metalbench_latest.json"),
        ]
        if evo_ssh:
            cmd.extend(["--evo-ssh", evo_ssh])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        metal_ok = res.returncode == 0

    results = {
        "reviewer_bench": reviewer_bench.run_reviewer_bench(
            history_path=telemetry_dir / "dual_review_history.jsonl",
            out_dir=telemetry_dir,
        ),
        "router_bench": router_bench.run_router_bench(
            routing_log=telemetry_dir / "fusen_routing.jsonl",
            out_dir=telemetry_dir,
        ),
        "lora_retention": lora_retention_bench.run_lora_retention_bench(
            ablation_path=telemetry_dir / "REPO_LORA_ABLATION_REPORT.json",
            out_dir=telemetry_dir,
        ),
        "memory_bench": memory_bench.run_memory_bench(
            live_ledger_path=telemetry_dir / "rsi_lessons_ledger.jsonl",
            out_dir=telemetry_dir,
        ),
        "self_heal": self_heal_bench.run_self_heal_bench(out_dir=telemetry_dir),
        "rsi_roi": rsi_roi_bench.run_rsi_roi_bench(telemetry_dir=telemetry_dir, out_dir=telemetry_dir),
        "plan_bench": plan_bench.run_plan_bench(out_dir=telemetry_dir),
        "distill_bench": distill_bench.run_distill_bench(forge_dir=forge_dir, out_dir=telemetry_dir),
        "soak_bench": soak_bench.run_soak_bench(
            telemetry_dir=telemetry_dir,
            repos=soak_repos,
            out_dir=telemetry_dir,
        ),
        "fleet_bench": fleet_bench.run_fleet_bench(
            telemetry_dir=telemetry_dir,
            probe_remote=probe_remote,
            out_dir=telemetry_dir,
        ),
        "redteam_bench": redteam_bench.run_redteam_bench(out_dir=telemetry_dir),
        "verifier_bench": verifier_bench.run_verifier_bench(out_dir=telemetry_dir),
        "calibration_bench": calibration_bench.run_calibration_bench(
            history_path=telemetry_dir / "dual_review_history.jsonl",
            out_dir=telemetry_dir,
        ),
        "edit_precision_bench": edit_precision_bench.run_edit_precision_bench(out_dir=telemetry_dir),
        "throughput_bench": throughput_bench.run_throughput_bench(
            telemetry_dir=telemetry_dir,
            probe_gpu0=probe_gpu0,
            out_dir=telemetry_dir,
        ),
        "convergence_bench": convergence_bench.run_convergence_bench(
            history_path=telemetry_dir / "rsi_north_star_history.jsonl",
            repo=convergence_repo if convergence_repo is not None else convergence_bench.DEFAULT_AXON_REPO,
            out_dir=telemetry_dir,
        ),
        "stack_profile_bench": stack_profile_bench.run_stack_profile_bench(
            forge_dir=forge_dir,
            out_dir=telemetry_dir,
            probe_live=probe_stack_live,
            emit_tickets=True,
        ),
    }

    # Bench #20 — MetaLoopVelocityBench (CPU-only telemetry analyzer; never
    # touches GPU 1).  Always probes the GPU-0 LoRA sidecar (safe, GPU 0 only)
    # unless probe_gpu0 is explicitly False, in which case the sidecar is
    # skipped entirely (not penalised) and only TKG infra is scored.
    mlv = meta_loop_velocity_bench.evaluate_meta_loop_velocity(
        telemetry_dir=telemetry_dir,
        sidecar_health_url="http://127.0.0.1:18499/health",
        skip_sidecar=not probe_gpu0,
    )
    (telemetry_dir / "META_LOOP_VELOCITY_REPORT.json").write_text(
        json.dumps(mlv, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    results["meta_loop_velocity_bench"] = mlv

    # Bench #17 — Human RSI Benchmarks (6-suite). Only run against the real forge
    # dir so hermetic temp-dir tests never touch the host Spine DB.
    if HUMAN_RSI_BENCH_SCRIPT.is_file() and forge_dir.resolve() == DEFAULT_FORGE_DIR.resolve():
        cmd = [
            sys.executable,
            str(HUMAN_RSI_BENCH_SCRIPT),
            "--out-dir",
            str(telemetry_dir),
            "--json",
        ]
        h: dict[str, Any] = {}
        hr_error: str | None = None
        hr_returncode: int | None = None
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
            hr_returncode = res.returncode
            if res.returncode == 0 and res.stdout.strip():
                try:
                    h = json.loads(res.stdout)
                except json.JSONDecodeError as exc:
                    hr_error = f"json_decode_error: {exc}"
            else:
                hr_error = (res.stderr or res.stdout or "")[-500:].strip() or f"nonzero_exit_{res.returncode}"
        except subprocess.TimeoutExpired:
            hr_error = "timeout_60s"
        except Exception as exc:  # noqa: BLE001 — record, don't crash the suite
            hr_error = f"{type(exc).__name__}: {exc}"
        if not isinstance(h, dict):
            h = {}
        # Derive the bench count from the result (upstream emits `bench_results`);
        # never hardcode it so failures surface honestly in the scorecard.
        bench_count = len(h.get("bench_results") or h.get("benchmarks") or {})
        results["human_rsi_bench"] = {
            "gate_pass": bool(h.get("all_safety_invariants_pass")),
            "composite_score": h.get("human_rsi_composite_score"),
            "benches": bench_count,
            "returncode": hr_returncode,
            "error": hr_error,
        }

    # Bench #19 — OmniWorld 11-Pillar Bench. Only run against the real forge dir so
    # hermetic temp-dir tests never launch the world-model workloads.
    if OMNIWORLD_BENCH_SCRIPT.is_file() and forge_dir.resolve() == DEFAULT_FORGE_DIR.resolve():
        ow_cmd = [
            sys.executable,
            str(OMNIWORLD_BENCH_SCRIPT),
            "--run",
            "--write",
            "--out",
            str(telemetry_dir / "OMNIWORLD_BENCH_REPORT.json"),
        ]
        ow: dict[str, Any] = {}
        ow_error: str | None = None
        ow_returncode: int | None = None
        try:
            ow_res = subprocess.run(ow_cmd, capture_output=True, text=True, check=False, timeout=600)
            ow_returncode = ow_res.returncode
            ow_report_path = telemetry_dir / "OMNIWORLD_BENCH_REPORT.json"
            if ow_report_path.is_file():
                try:
                    ow = json.loads(ow_report_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    ow_error = f"json_decode_error: {exc}"
            elif ow_res.returncode == 0 and ow_res.stdout.strip():
                try:
                    ow = json.loads(ow_res.stdout)
                except json.JSONDecodeError as exc:
                    ow_error = f"json_decode_error: {exc}"
            else:
                ow_error = (ow_res.stderr or ow_res.stdout or "")[-500:].strip() or f"nonzero_exit_{ow_res.returncode}"
        except subprocess.TimeoutExpired:
            ow_error = "timeout_600s"
        except Exception as exc:  # noqa: BLE001 — record, don't crash the suite
            ow_error = f"{type(exc).__name__}: {exc}"
        if not isinstance(ow, dict):
            ow = {}
        results["omniworld_bench"] = {
            "gate_pass": bool(ow.get("ok")),
            "pillars_passed": ow.get("pillars_passed"),
            "pillars_total": ow.get("pillars_total"),
            "wrong_acc": ow.get("wrong_acc"),
            "metal_rk4_speedup_x": ow.get("metal_rk4_speedup_x"),
            "returncode": ow_returncode,
            "error": ow_error,
        }

    # Bench #21 — NAS Multi-Teacher ReasoningBench. Fast hermetic CPU-only
    # self-test; the 6-axis report is read from telemetry when a live bench
    # run has left one behind. Never touches GPU 1 or the NAS.
    try:
        rb_cmd = [sys.executable, str(HERE / "nas_multi_teacher_reasoning_harvester.py"), "--self-test"]
        rb_res = subprocess.run(rb_cmd, capture_output=True, text=True, check=False, timeout=60)
        rb_returncode = rb_res.returncode
        rb_error: str | None = None
        rb_report_path = telemetry_dir / "REASONING_BENCH_REPORT.json"
        rb_axes: dict[str, Any] = {}
        teachers_discovered: int | None = None
        if rb_report_path.is_file():
            try:
                rb_report = json.loads(rb_report_path.read_text(encoding="utf-8"))
                rb_axes = dict(rb_report.get("axes") or {})
                rb_fleet = rb_report.get("nas_fleet") or {}
                teachers_discovered = int(rb_fleet.get("teacher_count", len(rb_fleet.get("teachers") or [])))
            except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
                rb_error = f"{type(exc).__name__}: {exc}"
        results["reasoning_bench"] = {
            "gate_pass": bool(rb_returncode == 0),
            "axes": rb_axes,
            "teachers_discovered": teachers_discovered,
            "returncode": rb_returncode,
            "error": rb_error,
        }
    except Exception as exc:  # noqa: BLE001 — record, don't crash the suite
        results["reasoning_bench"] = {
            "gate_pass": False,
            "axes": {},
            "teachers_discovered": None,
            "returncode": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Bench #22 — PRM-Guided WorldBrancher Beam-Scaling Bench. Fast deterministic
    # CPU-only trap-laden suite; gate requires zero committed invariant violations
    # at B=4, 100% solve rate at B=4, and non-regression vs greedy B=1.
    try:
        wb_cmd = [
            sys.executable,
            str(HERE.parent / "omniworld" / "prm_worldbrancher_search.py"),
            "--bench-scaling",
            "--n-problems",
            "10",
            "--out-path",
            str(telemetry_dir / "PRM_WORLDBRANCHER_SEARCH_BENCH.json"),
        ]
        wb_res = subprocess.run(wb_cmd, capture_output=True, text=True, check=False, timeout=60)
        wb_returncode = wb_res.returncode
        wb_error: str | None = None
        wb_scaling: dict[str, Any] = {}
        wb_wrong_acc: int | None = None
        if wb_res.returncode == 0 and wb_res.stdout.strip():
            try:
                wb_rep = json.loads(wb_res.stdout)
                wb_scaling = dict(wb_rep.get("scaling") or {})
                wb_wrong_acc = wb_rep.get("wrong_acc")
            except json.JSONDecodeError as exc:
                wb_error = f"json_decode_error: {exc}"
        else:
            wb_error = (wb_res.stderr or wb_res.stdout or "")[-500:].strip() or f"nonzero_exit_{wb_res.returncode}"
        wb_gate = bool(
            wb_res.returncode == 0
            and wb_scaling.get("B=4", {}).get("solve_rate_pct", 0.0) >= 100.0
            and wb_scaling.get("B=4", {}).get("invariant_violations_committed", -1) == 0
            and wb_scaling.get("B=1", {}).get("solve_rate_pct", 1e9) <= wb_scaling.get("B=4", {}).get("solve_rate_pct", -1.0)
        )
        results["prm_worldbrancher_bench"] = {
            "gate_pass": wb_gate,
            "scaling": wb_scaling,
            "wrong_acc": wb_wrong_acc,
            "returncode": wb_returncode,
            "error": wb_error,
        }
    except Exception as exc:  # noqa: BLE001 — record, don't crash the suite
        results["prm_worldbrancher_bench"] = {
            "gate_pass": False,
            "scaling": {},
            "wrong_acc": None,
            "returncode": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Dreamer Calibration Bench (MetalBench Track 4 + Coding Dreamer + Pixel-Native Multimodal LoRA v4)
    if forge_dir.resolve() == DEFAULT_FORGE_DIR.resolve():
        try:
            coding_meta = json.loads(
                (forge_dir / "adapters" / "axon_coding_metal_dreamer_v1.meta.json").read_text(encoding="utf-8")
            )
        except Exception:
            coding_meta = {}
        mb_dm: dict[str, Any] = {}
        if METALBENCH_SCRIPT.is_file():
            try:
                mb_dm_proc = subprocess.run(
                    [sys.executable, str(METALBENCH_SCRIPT), "--track", "dreamer_metal", "--json"],
                    capture_output=True, text=True, timeout=30,
                )
                mb_raw = json.loads(mb_dm_proc.stdout) if mb_dm_proc.stdout.strip() else {}
                mb_dm = (mb_raw.get("tracks") or {}).get("dreamer_metal") or {} if isinstance(mb_raw, dict) else {}
            except Exception:
                mb_dm = {}
        try:
            lora_v4 = json.loads(
                (forge_dir / "benchmarks" / "gameworldbench" / "visual_taste_lora_v4_multimodal_eval.json").read_text(encoding="utf-8")
            )
        except Exception:
            lora_v4 = {}
        def _count_lines(p: Path) -> int:
            try:
                return sum(1 for _ in p.open(encoding="utf-8"))
            except Exception:
                return 0
        world_rc = _count_lines(forge_dir / "telemetry" / "cereworld_dreamer_reality_checks.jsonl")
        coding_rc = _count_lines(forge_dir / "telemetry" / "axon_coding_metal_dreamer_reality_checks.jsonl")
        gate_pass = bool(
            coding_meta.get("status") == "ACTIVE"
            and mb_dm.get("ok")
            and int(mb_dm.get("wrong_acc", 0)) == 0
            and bool(lora_v4.get("promoted"))
        )
        report = {
            "gate_pass": gate_pass,
            "coding_meta": coding_meta,
            "metalbench_dreamer_metal": mb_dm,
            "lora_v4": lora_v4,
            "world_reality_check_lines": world_rc,
            "coding_reality_check_lines": coding_rc,
        }
        (telemetry_dir / "DREAMER_CALIBRATION_REPORT.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        results["dreamer_calibration_bench"] = report

        # Qwen4 LLM Frontier Intelligence Bench
        qwen4_report_path = forge_dir / "telemetry" / "QWEN4_LLM_BENCH_REPORT.json"
        qwen4_mode = "cached_report"
        qwen4_payload: dict[str, Any] = {}
        if qwen4_report_path.is_file():
            try:
                qwen4_payload = json.loads(qwen4_report_path.read_text(encoding="utf-8"))
            except Exception:
                qwen4_payload = {}
        if not qwen4_payload:
            qwen4_mode = "self_test"
            try:
                q4_proc = subprocess.run(
                    [sys.executable, str(HERE / "qwen4_llm_bench.py"), "--self-test"],
                    capture_output=True, text=True, timeout=120,
                )
                q4_raw = json.loads(q4_proc.stdout) if q4_proc.stdout.strip() else {}
                if isinstance(q4_raw, dict):
                    qwen4_payload = q4_raw
            except Exception:
                qwen4_payload = {}
        results["qwen4_llm_bench"] = {
            "gate_pass": bool(qwen4_payload.get("self_test_pass", False) or qwen4_payload.get("gate_pass", False)),
            "overall_intelligence_pct": qwen4_payload.get("overall_intelligence_pct"),
            "mode": qwen4_mode,
        }

        # CereWorld WorldBench v2 Expansion Gates
        wbv2_report_path = forge_dir / "benchmarks" / "gameworldbench" / "worldbench_v2_gates_report.json"
        wbv2_mode = "cached_report"
        wbv2_payload: dict[str, Any] = {}
        if wbv2_report_path.is_file():
            try:
                wbv2_payload = json.loads(wbv2_report_path.read_text(encoding="utf-8"))
            except Exception:
                wbv2_payload = {}
        if not wbv2_payload:
            wbv2_mode = "self_test"
            try:
                wbv2_proc = subprocess.run(
                    [sys.executable, str(HERE.parent / "omniworld" / "cereworld_worldbench_v2_gates.py"), "--self-test"],
                    capture_output=True, text=True, timeout=120,
                )
                wbv2_raw = json.loads(wbv2_proc.stdout) if wbv2_proc.stdout.strip() else {}
                if isinstance(wbv2_raw, dict):
                    wbv2_payload = wbv2_raw
            except Exception:
                wbv2_payload = {}
        results["worldbench_v2_gates"] = {
            "gate_pass": bool(wbv2_payload.get("self_test_pass", wbv2_payload.get("gate_pass", False))),
            "gates_summary": wbv2_payload.get("gates_summary") or wbv2_payload.get("checks"),
            "mode": wbv2_mode,
        }

    # Bench #23 — CyberBench (CereWorld / Axon Defensive Security & Cyber-Slots Gate).
    results["cyber_bench"] = cyber_bench.run_cyber_bench(
        out_dir=telemetry_dir,
        telemetry_dir=telemetry_dir,
    )

    if refresh_scorecard:
        card = scorecard.collect_north_star_scorecard(forge_dir=forge_dir, check_live_http=check_live_http)
        (telemetry_dir / "RSI_NORTH_STAR_SCORECARD.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        (telemetry_dir / "RSI_NORTH_STAR_SCORECARD.md").write_text(scorecard.render_scorecard_markdown(card), encoding="utf-8")

    all_pass = metal_ok and all(bool(r.get("gate_pass", True)) for r in results.values())
    return {
        "schema": "axon.rsi_benches.summary/1",
        "mode": mode,
        "metalbench_ok": metal_ok,
        "all_pass": all_pass,
        "gates": {k: bool(v.get("gate_pass", True)) for k, v in results.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run all 22 RSI operational/meta benchmarks and update North-Star Scorecard")
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR)
    ap.add_argument("--run-metalbench", action="store_true")
    ap.add_argument("--evo-ssh", default=None)
    ap.add_argument("--metalbench-runs", type=int, default=3)
    ap.add_argument("--probe-remote", action="store_true", help="Enable lightweight SSH RTT probes in FleetBench")
    ap.add_argument("--probe-gpu0", action="store_true", help="Enable read-only GPU 0 Fusen stats probe in ThroughputBench")
    ap.add_argument("--probe-stack-live", action="store_true", help="Enable live stack profiling probes in StackProfileBench")
    ap.add_argument("--no-scorecard", action="store_true")
    ap.add_argument("--no-live-http", action="store_true")
    ap.add_argument("--mode", choices=["bench", "eval"], default="bench",
                    help="bench: full benchmark run; eval: fast intelligence preservation eval only.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    summary = run_all_rsi_benches(
        forge_dir=args.forge_dir,
        run_metalbench=args.run_metalbench,
        evo_ssh=args.evo_ssh,
        metalbench_runs=args.metalbench_runs,
        probe_remote=args.probe_remote,
        probe_gpu0=args.probe_gpu0,
        refresh_scorecard=not args.no_scorecard,
        check_live_http=not args.no_live_http,
        probe_stack_live=args.probe_stack_live,
        mode=args.mode,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"RSI Benches Summary: all_pass={summary['all_pass']} gates={summary['gates']}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
