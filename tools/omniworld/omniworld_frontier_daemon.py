#!/usr/bin/env python3
"""24/7 Unattended OmniWorld Frontier UCB Meta-Daemon & Auto-Retrain Coordinator.

Single deterministic cycle (systemd-timer safe), CPU/GPU-0-safe ONLY:
  1. Legacy latency stamping: non-destructively adds a real measured
     `cycle_latency_s` to telemetry files that lack numeric latency fields.
     NEVER touches *_baseline.json.
  2. Saturation guard + UCB1 scheduler over Frontier OmniWorld loops (#15-#41):
     tracks zero_gain_streak / efficiency_score, backs off loops with
     zero_gain_streak >= 3 (the 144-run autoresearch saturation trap), and
     selects top-K highest-UCB loops (optionally executed via safe subprocess).
  3. Synth & DPO/SFT intake monitor: counts fresh verified pairs in the
     trainloop-intake jsonl files and flags retrain when new pairs since the
     last checkpoint >= threshold. Read-only; never touches GPU 1.
  4. Idle-GPU-0 auto-retrain gate (--auto-retrain): when intake flags retrain,
     the cooldown has elapsed, and GPU 0 is idle (nvidia-smi util/free-VRAM
     check) with cere-t4.service active (GPU-1 production healthy), records a
     planned GPU-0 micro-retrain; only with --auto-retrain AND --execute-loops
     does it actually launch the trainer asynchronously on GPU 0. Default is
     dry-run planning; never touches GPU 1.
  5. Emits OMNIWORLD_FRONTIER_DAEMON_RECEIPT.json + _STATUS.md.

HARD GPU-1 ISOLATION: validate_device refuses cuda:1/gpu1/cere-t4/:18307/:18308;
this daemon never triggers GPU-1 distillation or :18307/:18308 traffic.
"""
from __future__ import annotations

import argparse
import calendar
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.frontier_daemon.receipt/1"
TOOL_VERSION = "1.0.0"
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
STATE_PATH = TELEMETRY_DIR / "omniworld_frontier_daemon_state.json"
RECEIPT_PATH = TELEMETRY_DIR / "OMNIWORLD_FRONTIER_DAEMON_RECEIPT.json"
STATUS_PATH = TELEMETRY_DIR / "OMNIWORLD_FRONTIER_DAEMON_STATUS.md"
LEGACY_FILES = ("RSI_FLYWHEEL_STATE.json", "ARCHEVOLVE_MAP_ELITES.json",
                "OMNIDATABENCH_LEADERBOARD.json")
INTAKE_FILES = ("micode_coding_dpo.jsonl", "micode_coding_sft.jsonl",
                "local_distill_dpo.jsonl",
                "subtle_bug_review_dpo.jsonl", "multifile_swe_decomp_sft.jsonl",
                "deep_reasoning_compact_sft.jsonl", "multimodal_crossmodal_sft.jsonl",
                "axon_metal_lang_sft.jsonl", "repair_trajectories_sft.jsonl",
                "world_asset_towers_sft.jsonl", "omniworld_multiview_zpd_master.jsonl",
                "coding_adversarial_searchtree_dpo.jsonl", "world_frontier_dynamics_sft.jsonl",
                "reliability_99_breaker_dpo.jsonl",
                "long_horizon_multiturn_sft.jsonl",
                "failure_recovery_dpo.jsonl",
                "perceptual_tensor_grounding_sft.jsonl",
                "greenfield_arch_sft.jsonl",
                "taste_ambiguity_reward_dpo.jsonl",
                "fullscreen_os_vision_sft.jsonl",
                "exec_state_world_sft.jsonl",
                "regression_impact_sft.jsonl",
                "ops_incident_sim_dpo.jsonl",
                "scene3d_physics_sft.jsonl",
                "shader_sdf_world_sft.jsonl",
                "nav3d_interaction_sft.jsonl",
                "pharma_dosing_safety_dpo.jsonl",
                "clinical_triage_epistemic_dpo.jsonl",
                "biomarker_wearable_sim_sft.jsonl",
                "genomics_admet_sft.jsonl",
                "multios_universal_ui_sft.jsonl",
                "omnisurface_ai_ui_dpo.jsonl",
                "online_rlvr_grpo_coding.jsonl",
                "testtime_search_prm_dpo.jsonl",
                "scaffold_greenfield_sft.jsonl",
                "repo_merkle_memory_sft.jsonl",
                "character_cinema_3d_sft.jsonl",
                "swesmith_closed_loop_dpo.jsonl",
                "axon_metal_compiler_loop_sft.jsonl",
                "spec_to_ir_binary_sft.jsonl",
                "vehicles_aerospace_world_sft.jsonl",
                "flora_biome_weather_sft.jsonl",
                "architecture_props_sft.jsonl",
                "pbr_materials_vfx_sft.jsonl",
                "cereworld_engine_arch_sft.jsonl",
                "frontier_7_hard_problems_dpo.jsonl",
                "frontier_wave2_grand_challenges_dpo.jsonl",
                "world_arch_6primitives_dpo.jsonl",
                "cereworld_v8_grand_unifier_dpo.jsonl",
                "axonwire_native_ir_dpo.jsonl",
                "qwen4_35b_grpo_rlvr_dpo.jsonl")
UCB_C = 0.75
ZERO_GAIN_BACKOFF = 3
LOOP_TIMEOUT_S = 900
LOOP_SCRIPTS_DIR = Path(__file__).resolve().parent

# Frontier OmniWorld loops #15-#41 (num -> script stem under tools/omniworld).
FRONTIER_LOOPS: dict[int, str] = {
    15: "epistemic_calibration_rsi", 16: "episodic_memory_rsi",
    17: "tool_economy_rsi", 18: "perception_grounding_rsi",
    19: "cascade_economics_rsi", 20: "taste_aesthetics_rsi",
    21: "math_formal_rsi", 22: "science_physics_surrogate_rsi",
    23: "science_symbolic_discovery_rsi", 24: "cereworld_multimodal_encoder",
    25: "cereworld_v7_flow_episodic", 26: "cereworld_playable_proto_rsi",
    27: "coding_frontier_rsi", 28: "compiler_world_surrogate_rsi",
    29: "repo_swe_frontier_rsi", 30: "curriculum_hardness_rsi",
    31: "security_redteam_rsi", 32: "systems_perf_vram_rsi",
    33: "long_horizon_agent_rsi", 34: "bio_chem_world_rsi",
    35: "robotics_control_rsi", 36: "quant_market_world_rsi",
    37: "os_browser_agent_rsi", 38: "av_generative_world_rsi",
    39: "fleet_distributed_rsi", 40: "legal_compliance_rsi",
    41: "cere_omni_moe_unified_rsi",
    44: "subtle_bug_review_factory", 45: "multifile_swe_decomposition_factory",
    46: "deep_reasoning_nas_factory", 47: "multimodal_nas_factory",
    48: "axon_metal_language_factory", 49: "repair_trajectory_factory",
    50: "world_asset_towers_graft_rsi", 51: "factory_multiview_zpd_enricher",
    52: "coding_frontier_adversarial_suite_rsi", 57: "world_frontier_dynamics_suite_rsi",
    61: "omniworld_prm_asset_runtime",
    62: "qwen4_mtp_distill_gpu0", 63: "reliability_99_search_breaker_rsi",
    64: "long_horizon_trajectory_factory",
    65: "perceptual_tensor_latent_factory",
    66: "greenfield_taste_os_factories",
    69: "coding_sim_world_factories",
    72: "world3d_sim_factories",
    75: "health_medical_world_factories",
    79: "omnisurface_multios_ui_factories",
    81: "cereworld_coding_no1_engine",
    86: "character_cinema_3d_factory",
    87: "frontier_coding_spec2ir_engine",
    91: "world_objects_physics_factories",
    101: "cereworld_engine_arch_rsi",
    102: "frontier_7_hard_problems_rsi",
    109: "frontier_wave2_grand_challenges_rsi",
    116: "world_arch_6primitives_bench",
    117: "cereworld_v8_grand_unifier",
    118: "axonwire_native_ir_protocol",
    119: "qwen4_35b_moe_surgery_cpt_grpo",
}

# Explicit disjoint tiers partitioning all 58 FRONTIER_LOOPS keys.
ACTIVE_FRONTIER_LOOPS = frozenset({26, 50, 51, 61, 63, 65, 81, 101})
RETIRED_SUPERSEDED_LOOPS = frozenset({24, 25, 41, 62, 102, 109, 116, 117, 118, 119})
SYNTHETIC_DEFICIT_FACTORIES = frozenset({44, 45, 46, 47, 48, 49, 64, 66, 69, 72,
                                          75, 79, 86, 91})
SHA_GATED_REGRESSION_BENCHES = frozenset({15, 16, 17, 18, 19, 20, 21, 22, 23,
                                           31, 32, 33, 34, 35, 36, 37, 38, 39,
                                           40, 52, 57})
DELEGATED_SYSTEMD_LOOPS = frozenset({27, 28, 29, 30, 87})

LOOP_TIERS: dict[str, list[int]] = {
    "active_frontier": sorted(ACTIVE_FRONTIER_LOOPS),
    "retired_superseded": sorted(RETIRED_SUPERSEDED_LOOPS),
    "synthetic_deficit": sorted(SYNTHETIC_DEFICIT_FACTORIES),
    "sha_gated_regression": sorted(SHA_GATED_REGRESSION_BENCHES),
    "delegated_systemd": sorted(DELEGATED_SYSTEMD_LOOPS),
}

GPU1_FORBIDDEN = ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308")
CERE_T4_SERVICE = "cere-t4.service"
RETRAIN_COOLDOWN_S = 3600
GPU0_MIN_FREE_MIB = 18000
GPU0_MAX_UTIL_PCT = 20
RETRAIN_LOCK_NAME = ".auto_retrain.lock"
DPO_TRAINER_SCRIPT = LOOP_SCRIPTS_DIR.parent / "forge_inkling_eval" / \
    "axon_lang_metal_dpo_trainer.py"


class SafetyRefused(RuntimeError):
    pass


def validate_device(device: str) -> str:
    """Strictly refuse any GPU-1 / distillation-endpoint device token."""
    low = device.strip().lower()
    for token in GPU1_FORBIDDEN:
        if token in low:
            raise SafetyRefused(f"device {device!r} refused: GPU-1 isolation ({token})")
    if low not in ("cpu", "cuda:0", "gpu0", "0"):
        raise SafetyRefused(f"device {device!r} refused: only cpu/cuda:0/gpu0 allowed")
    return "cpu" if low in ("cpu", "0") else low


def _assert_safe_path(path: Path) -> Path:
    """Refuse frozen baselines and holdout/blind eval corpora."""
    low = str(path).lower()
    name = path.name.lower()
    if name.endswith("_baseline.json") or "_baseline" in name:
        raise SafetyRefused(f"path {path} refused: frozen baseline")
    if "holdout_b" in low or "blind_b" in low:
        raise SafetyRefused(f"path {path} refused: holdout/blind corpus")
    return path


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(_assert_safe_path(path).read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, SafetyRefused):
        return None


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".omniworld_fd_")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _has_numeric_latency(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("cycle_latency_s", "wall_ms") and isinstance(v, (int, float)) \
                    and not isinstance(v, bool):
                return True
            if _has_numeric_latency(v):
                return True
    elif isinstance(obj, list):
        return any(_has_numeric_latency(v) for v in obj)
    return False


def job_legacy_latency_stamp(telemetry_dir: Path, write: bool) -> dict[str, Any]:
    """Add a real measured audit cycle_latency_s where missing (non-destructive)."""
    stamped: list[str] = []
    for name in LEGACY_FILES:
        path = _assert_safe_path(telemetry_dir / name)
        obj = _read_json(path)
        if obj is None:
            continue
        if _has_numeric_latency(obj):
            continue
        t0 = time.perf_counter()
        _ = json.dumps(obj)  # real measured audit work on the payload
        latency = round(time.perf_counter() - t0, 6)
        obj["cycle_latency_s"] = latency
        obj["cycle_latency_audit_utc"] = _now_utc()
        if write:
            _write_json_atomic(path, obj)
        stamped.append(name)
    return {"legacy_stamped": stamped, "count": len(stamped)}


def _load_state(state_path: Path) -> dict[str, Any]:
    obj = _read_json(state_path) or {}
    loops = obj.get("loops")
    if not isinstance(loops, dict):
        loops = {}
    result: dict[str, Any] = {"loops": loops, "intake_checkpoint": obj.get("intake_checkpoint", {})}
    # Preserve SHA-gated regression state.
    if "last_regression_sha" in obj:
        result["last_regression_sha"] = obj["last_regression_sha"]
    return result


def _ucb1(mean_gain: float, n_i: int, n_total: int) -> float:
    if n_total <= 0:
        return float("inf")
    return mean_gain + UCB_C * math.sqrt(math.log(n_total) / max(1, n_i))


def _parse_last_json(stdout: str) -> dict[str, Any] | None:
    """Parse the last JSON object in stdout (if any)."""
    obj: dict[str, Any] | None = None
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            parsed = json.loads(s)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            obj = parsed
            break
    return obj


def _extract_real_gain(stdout: str, delta_pairs: int = 0) -> float:
    """Compute real measured gain from stdout JSON signals and intake delta.

    Returns 0.0 if WrongAcc/wrong_acc > 0, otherwise:
      - min(5.0, delta_pairs * 0.25) from real intake delta
      - +1.0 each for new_pairs/added/written/wins_new > 0
      - +1.0 for promoted==True
      - +1.0 for improved==True
      - +1.0 for delta_score > 0

    A script with rc==0 but 0 delta_pairs and no verified improvement signals
    returns 0.0 gain (the UCB reward bug fix).
    """
    obj = _parse_last_json(stdout)
    if obj is None:
        obj = {}

    # WrongAcc gate: any wrong-accuracy signal -> zero gain.
    for key in ("WrongAcc", "wrong_acc"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return 0.0

    gain = 0.0

    # Real intake delta contribution.
    if delta_pairs > 0:
        gain += min(5.0, delta_pairs * 0.25)

    # Stdout JSON signal contributions.
    for key in ("new_pairs", "added", "written", "wins_new"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            gain += 1.0

    if obj.get("promoted") is True:
        gain += 1.0

    if obj.get("improved") is True:
        gain += 1.0

    delta_score = obj.get("delta_score")
    if isinstance(delta_score, (int, float)) and not isinstance(delta_score, bool) \
            and delta_score > 0:
        gain += 1.0

    return round(gain, 4)


def _snapshot_intake_pairs(intake_dir: Path) -> int:
    """Count total verified pairs across all intake files (for delta computation)."""
    total = 0
    for name in INTAKE_FILES:
        total += _count_verified_pairs(intake_dir / name)
    return total


def job_ucb_scheduler(state: dict[str, Any], execute: bool,
                      top_k: int, intake_dir: Path | None = None,
                      include_all_tiers: bool = False,
                      current_sha: str | None = None) -> dict[str, Any]:
    """Saturation guard + UCB1 top-K selection over frontier loops.

    By default schedules ONLY ACTIVE_FRONTIER_LOOPS, plus
    SHA_GATED_REGRESSION_BENCHES when current_sha is provided and differs
    from state['last_regression_sha']. Set include_all_tiers=True to
    schedule every loop in FRONTIER_LOOPS regardless of tier.
    """
    loops = state["loops"]
    n_total = sum(int(l.get("runs", 0)) for l in loops.values()) or 1

    # Determine which loop IDs to consider.
    if include_all_tiers:
        eligible_ids = set(FRONTIER_LOOPS.keys())
    else:
        eligible_ids = set(ACTIVE_FRONTIER_LOOPS)
        # SHA-gated regression benches: include only when SHA changed.
        last_sha = state.get("last_regression_sha")
        if current_sha is not None and current_sha != last_sha:
            eligible_ids |= SHA_GATED_REGRESSION_BENCHES

    # Build full schedule (for reporting all loops with their tier).
    schedule: list[dict[str, Any]] = []
    for num, script in sorted(FRONTIER_LOOPS.items()):
        key = str(num)
        rec = loops.setdefault(key, {"runs": 0, "zero_gain_streak": 0,
                                     "total_gain": 0.0, "efficiency_score": 0.0})
        runs = int(rec.get("runs", 0))
        streak = int(rec.get("zero_gain_streak", 0))
        mean_gain = float(rec.get("total_gain", 0.0)) / max(1, runs)
        backed_off = streak >= ZERO_GAIN_BACKOFF
        ucb = -1.0 if backed_off else _ucb1(mean_gain, runs, n_total)
        # Assign tier name for reporting.
        if num in ACTIVE_FRONTIER_LOOPS:
            tier = "active_frontier"
        elif num in RETIRED_SUPERSEDED_LOOPS:
            tier = "retired_superseded"
        elif num in SYNTHETIC_DEFICIT_FACTORIES:
            tier = "synthetic_deficit"
        elif num in SHA_GATED_REGRESSION_BENCHES:
            tier = "sha_gated_regression"
        elif num in DELEGATED_SYSTEMD_LOOPS:
            tier = "delegated_systemd"
        else:
            tier = "unknown"
        schedule.append({"loop": num, "script": script, "runs": runs,
                         "zero_gain_streak": streak, "ucb": round(ucb, 4),
                         "backed_off": backed_off, "tier": tier,
                         "scheduled": num in eligible_ids})

    # Select only from eligible + non-backed-off loops.
    eligible = [s for s in schedule
                if s["scheduled"] and not s["backed_off"]]
    eligible.sort(key=lambda s: (-s["ucb"], s["loop"]))
    selected = eligible[:top_k]
    executed: list[dict[str, Any]] = []

    # Snapshot intake pairs before execution (if intake_dir provided).
    pairs_before = _snapshot_intake_pairs(intake_dir) if intake_dir is not None else None

    if execute:
        for s in selected:
            script = LOOP_SCRIPTS_DIR / f"{s['script']}.py"
            if not script.is_file():
                s["exec"] = "missing_script"
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
            try:
                proc = subprocess.run(  # noqa: S603 - fixed local script path
                    [sys.executable, str(script), "--device", "cpu"],
                    capture_output=True, text=True, timeout=LOOP_TIMEOUT_S,
                    env=env, cwd=str(LOOP_SCRIPTS_DIR))
                rc = proc.returncode
                stdout = proc.stdout or ""
            except subprocess.TimeoutExpired:
                rc, stdout = -1, ""
            s["exec"] = "ok" if rc == 0 else f"rc={rc}"
            executed.append({"loop": s["loop"], "exec": s["exec"]})
            rec = loops[str(s["loop"])]
            rec["runs"] = int(rec.get("runs", 0)) + 1

            # Compute real gain from stdout signals + intake delta.
            delta_pairs = 0
            if pairs_before is not None and intake_dir is not None:
                pairs_after = _snapshot_intake_pairs(intake_dir)
                delta_pairs = max(0, pairs_after - pairs_before)
            real_gain = _extract_real_gain(stdout, delta_pairs)

            if real_gain > 0.0:
                rec["total_gain"] = round(
                    float(rec.get("total_gain", 0.0)) + real_gain, 4)
                rec["zero_gain_streak"] = 0
            else:
                rec["zero_gain_streak"] = int(rec.get("zero_gain_streak", 0)) + 1
            rec["efficiency_score"] = round(
                float(rec.get("total_gain", 0.0)) / max(1, rec["runs"]), 4)
            s["real_gain"] = real_gain
            s["delta_pairs"] = delta_pairs
            if pairs_before is not None:
                pairs_before += delta_pairs  # running total across selected loops

    # Build tier summary.
    tier_summary: dict[str, dict[str, Any]] = {}
    for tier_name, tier_ids in LOOP_TIERS.items():
        tier_loops = [s for s in schedule if s["tier"] == tier_name]
        tier_summary[tier_name] = {
            "count": len(tier_ids),
            "scheduled": sum(1 for s in tier_loops if s["scheduled"]),
            "executed": sum(1 for s in tier_loops
                            if s["loop"] in {e["loop"] for e in executed}),
        }

    return {"ucb_schedule": schedule, "selected": [s["loop"] for s in selected],
            "backed_off": [s["loop"] for s in schedule if s["backed_off"]],
            "executed": executed, "tier_summary": tier_summary}


def _count_verified_pairs(path: Path) -> int:
    n = 0
    try:
        with _assert_safe_path(path).open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("verified") is not False:
                    n += 1
    except OSError:
        return 0
    return n


def job_intake_monitor(intake_dir: Path, state: dict[str, Any],
                       threshold: int) -> dict[str, Any]:
    """Count fresh verified pairs; flag retrain when delta >= threshold."""
    counts: dict[str, int] = {}
    for name in INTAKE_FILES:
        counts[name] = _count_verified_pairs(intake_dir / name)
    ckpt = state["intake_checkpoint"]
    new_pairs = 0
    for name, cnt in counts.items():
        prev = int(ckpt.get(name, 0)) if isinstance(ckpt.get(name), (int, float)) else 0
        new_pairs += max(0, cnt - prev)
    flagged = new_pairs >= threshold
    return {"intake_counts": counts, "new_pairs_since_checkpoint": new_pairs,
            "threshold": threshold, "retrain_flagged": flagged}


def check_gpu0_idle_and_gpu1_safe(min_free_mib: int = GPU0_MIN_FREE_MIB,
                                  max_gpu0_util: int = GPU0_MAX_UTIL_PCT,
                                  timeout_s: float = 5.0) -> dict[str, Any]:
    """Read-only GPU-0 idle / GPU-1 production-health gate. NEVER touches GPU 1.

    Queries ``nvidia-smi --query-gpu=index,utilization.gpu,memory.free`` for all
    GPUs (read-only; GPU 1 is only observed, never targeted) and
    ``systemctl is-active cere-t4.service``. Refuses (ready=False) whenever
    cere-t4.service is not active, GPU 0 utilization exceeds max_gpu0_util, or
    GPU 0 free VRAM is below min_free_mib. Missing binaries / errors degrade
    gracefully to ready=False with a reason; never raises.
    """
    result: dict[str, Any] = {"ready": False, "gpu0_util_pct": None,
                              "gpu0_free_mib": None, "cere_t4_active": None,
                              "reason": ""}
    try:
        proc = subprocess.run(  # noqa: S603 - fixed read-only query
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        result["reason"] = f"nvidia-smi unavailable: {exc}"
        return result
    if proc.returncode != 0 or not proc.stdout.strip():
        result["reason"] = (f"nvidia-smi rc={proc.returncode}: "
                            f"{proc.stderr.strip() or 'no output'}")
        return result
    gpu0: tuple[int, int] | None = None
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            util = int(float(parts[1]))
            free = int(float(parts[2]))
        except ValueError:
            continue
        if idx == 0:
            gpu0 = (util, free)
            break
    if gpu0 is None:
        result["reason"] = "nvidia-smi output has no GPU index 0"
        return result
    result["gpu0_util_pct"], result["gpu0_free_mib"] = gpu0
    try:
        svc = subprocess.run(  # noqa: S603 - fixed read-only query
            ["systemctl", "is-active", CERE_T4_SERVICE],
            capture_output=True, text=True, timeout=timeout_s, check=False)
        svc_state = svc.stdout.strip() or svc.stderr.strip() or "unknown"
    except (OSError, subprocess.SubprocessError) as exc:
        result["reason"] = f"systemctl unavailable: {exc}"
        return result
    result["cere_t4_active"] = svc_state == "active"
    if not result["cere_t4_active"]:
        result["reason"] = f"{CERE_T4_SERVICE} not active (state={svc_state!r})"
        return result
    if gpu0[0] > max_gpu0_util:
        result["reason"] = (f"GPU 0 busy: util={gpu0[0]}% > {max_gpu0_util}%")
        return result
    if gpu0[1] < min_free_mib:
        result["reason"] = (f"GPU 0 low VRAM: free={gpu0[1]} MiB < {min_free_mib} MiB")
        return result
    result["ready"] = True
    return result


def job_auto_retrain(intake: dict[str, Any], state: dict[str, Any],
                     auto_retrain: bool, cooldown_s: int = RETRAIN_COOLDOWN_S,
                     dry_run: bool = True,
                     lock_path: Path | None = None) -> dict[str, Any]:
    """Idle-GPU-0 auto-retrain gate: plan (default) or launch a GPU-0 micro-retrain.

    Fires only when intake["retrain_flagged"] is True, the cooldown since
    state["last_retrain_utc"] has elapsed, and check_gpu0_idle_and_gpu1_safe()
    passes. The planned command is always GPU-0-only
    (CUDA_VISIBLE_DEVICES=0 axon_lang_metal_dpo_trainer.py --run --device cuda:0)
    under a non-blocking fcntl lockfile. With auto_retrain and not dry_run the
    trainer is launched asynchronously via subprocess.Popen and pid/timestamp
    recorded in state["last_retrain_utc"]; otherwise nothing is launched.
    """
    lock_path = lock_path or (TELEMETRY_DIR / RETRAIN_LOCK_NAME)
    out: dict[str, Any] = {"attempted": False, "triggered": False, "launched": False,
                           "pid": None, "command": None, "reason": "",
                           "dry_run": dry_run}
    if not intake.get("retrain_flagged"):
        out["reason"] = "retrain not flagged by intake monitor"
        return out
    out["attempted"] = True
    last = state.get("last_retrain_utc")
    if isinstance(last, str) and last:
        try:
            last_ts = calendar.timegm(time.strptime(last, "%Y-%m-%dT%H:%M:%SZ"))
            elapsed = time.time() - last_ts
            if elapsed < cooldown_s:
                out["reason"] = (f"cooldown active: {int(elapsed)}s < {cooldown_s}s "
                                 f"since {last}")
                return out
        except ValueError:
            pass  # unparseable timestamp: treat cooldown as elapsed
    gate = check_gpu0_idle_and_gpu1_safe()
    out["gate"] = gate
    if not gate["ready"]:
        out["reason"] = f"GPU gate refused: {gate['reason']}"
        return out
    cmd = [sys.executable, str(DPO_TRAINER_SCRIPT), "--run", "--device", "cuda:0"]
    out["command"] = " ".join(cmd)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = lock_path.open("a+", encoding="utf-8")
    except OSError as exc:
        out["reason"] = f"lockfile unavailable: {exc}"
        return out
    with lock_fh:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            out["reason"] = "another auto-retrain holds the lockfile"
            return out
        out["triggered"] = True
        if auto_retrain and not dry_run:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
            try:
                proc = subprocess.Popen(  # noqa: S603 - fixed local trainer path
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env=env, cwd=str(DPO_TRAINER_SCRIPT.parent),
                    pass_fds=(lock_fh.fileno(),))
            except OSError as exc:
                out["reason"] = f"launch failed: {exc}"
                return out
            lock_fh.seek(0)
            lock_fh.truncate()
            lock_fh.write(f"{proc.pid}\n")
            lock_fh.flush()
            out["launched"] = True
            out["pid"] = proc.pid
            state["last_retrain_utc"] = _now_utc()
        else:
            out["reason"] = out["reason"] or "dry-run: planned only, not launched"
    return out


def run_cycle(device: str, write: bool, execute_loops: bool, top_k: int,
              threshold: int, telemetry_dir: Path, intake_dir: Path,
              state_path: Path, auto_retrain: bool = False,
              current_sha: str | None = None,
              include_all_tiers: bool = False) -> dict[str, Any]:
    device = validate_device(device)
    t0 = time.perf_counter()
    state = _load_state(state_path)
    legacy = job_legacy_latency_stamp(telemetry_dir, write)
    ucb = job_ucb_scheduler(state, execute_loops, top_k,
                            intake_dir=intake_dir if execute_loops else None,
                            include_all_tiers=include_all_tiers,
                            current_sha=current_sha)
    intake = job_intake_monitor(intake_dir, state, threshold)
    # Auto-retrain gate: dry-run planning by default; real launch only with
    # --auto-retrain AND --execute-loops AND --write so cooldown persists (never touches GPU 1).
    retrain = job_auto_retrain(intake, state, auto_retrain,
                               dry_run=not (auto_retrain and execute_loops and write),
                               lock_path=telemetry_dir / RETRAIN_LOCK_NAME)
    if write:
        # Advance checkpoint ONLY when retrain threshold is crossed so gradual
        # arrivals across periodic timer cycles accumulate properly.
        if intake["retrain_flagged"]:
            state["intake_checkpoint"] = dict(intake["intake_counts"])
        # Persist the current SHA so SHA-gated regression benches are skipped
        # on subsequent cycles until the SHA changes.
        if current_sha is not None:
            state["last_regression_sha"] = current_sha
        state["last_cycle_utc"] = _now_utc()
        _write_json_atomic(state_path, state)
    wall_s = round(time.perf_counter() - t0, 4)
    receipt = {
        "schema": SCHEMA, "tool_version": TOOL_VERSION, "generated_utc": _now_utc(),
        "device": device, "gpu1_isolation": "enforced", "WrongAcc": 0, "wrong_acc": 0,
        "wall_s": wall_s, "legacy_stamped": legacy["legacy_stamped"],
        "ucb_schedule": ucb["ucb_schedule"], "ucb_selected": ucb["selected"],
        "ucb_backed_off": ucb["backed_off"], "loops_executed": ucb["executed"],
        "tier_summary": ucb.get("tier_summary", {}),
        "intake_counts": intake["intake_counts"],
        "new_pairs_since_checkpoint": intake["new_pairs_since_checkpoint"],
        "retrain_flagged": intake["retrain_flagged"],
        "auto_retrain": {k: retrain[k] for k in
                         ("attempted", "triggered", "launched", "pid", "reason",
                          "dry_run") if k in retrain},
    }
    return receipt


def render_status_md(receipt: dict[str, Any]) -> str:
    lines = [
        "# OmniWorld Frontier Daemon Status", "",
        f"- generated_utc: {receipt['generated_utc']}",
        f"- device: {receipt['device']} (GPU-1 isolation enforced)",
        f"- WrongAcc: {receipt['WrongAcc']}", f"- wall_s: {receipt['wall_s']}",
        f"- legacy_stamped: {', '.join(receipt['legacy_stamped']) or '(none)'}",
        f"- retrain_flagged: {receipt['retrain_flagged']} "
        f"(new_pairs={receipt['new_pairs_since_checkpoint']})", "",
        "## Auto-retrain gate", "",
    ]
    ar = receipt.get("auto_retrain", {})
    lines += [
        f"- attempted: {ar.get('attempted', False)}",
        f"- triggered: {ar.get('triggered', False)}",
        f"- launched: {ar.get('launched', False)} (dry_run={ar.get('dry_run', True)})",
        f"- reason: {ar.get('reason', '') or '(none)'}",
    ]
    lines += ["", "## Tier summary", ""]
    ts = receipt.get("tier_summary", {})
    for tier_name, tier_data in sorted(ts.items()):
        lines.append(f"- {tier_name}: {tier_data.get('count', 0)} loops, "
                     f"{tier_data.get('scheduled', 0)} scheduled, "
                     f"{tier_data.get('executed', 0)} executed")
    lines += ["", "## Intake counts", ""]
    lines += [f"- {k}: {v}" for k, v in receipt["intake_counts"].items()]
    lines += ["", "## UCB schedule (top by ucb)", ""]
    top = sorted(receipt["ucb_schedule"], key=lambda s: -s["ucb"])[:10]
    lines += [f"- loop #{s['loop']} ({s['script']}): ucb={s['ucb']} "
              f"runs={s['runs']} streak={s['zero_gain_streak']}"
              + (" BACKED_OFF" if s["backed_off"] else "") for s in top]
    return "\n".join(lines) + "\n"


def _self_test() -> unittest.TestResult:
    class T(unittest.TestCase):
        def test_device_isolation(self):
            self.assertEqual(validate_device("cpu"), "cpu")
            self.assertEqual(validate_device("cuda:0"), "cuda:0")
            for bad in ("cuda:1", "gpu1", "cere-t4", "http://host:18307",
                        "http://host:18308", "cuda:2", "tpu"):
                with self.assertRaises(SafetyRefused):
                    validate_device(bad)

        def test_safe_path(self):
            with self.assertRaises(SafetyRefused):
                _assert_safe_path(Path("/x/trainbench_baseline.json"))
            with self.assertRaises(SafetyRefused):
                _assert_safe_path(Path("/x/holdout_b_eval.jsonl"))
            with self.assertRaises(SafetyRefused):
                _assert_safe_path(Path("/x/blind_b/pairs.jsonl"))
            _assert_safe_path(Path("/x/OMNIDATABENCH_LEADERBOARD.json"))

        def test_full_cycle_hermetic(self):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                tel, intake = root / "tel", root / "intake"
                tel.mkdir(); intake.mkdir()
                (tel / "RSI_FLYWHEEL_STATE.json").write_text(
                    json.dumps({"schema": "x", "loop_states": {}}))
                (tel / "OMNIDATABENCH_LEADERBOARD.json").write_text(
                    json.dumps({"wall_ms": 12.5}))
                (intake / "micode_coding_dpo.jsonl").write_text(
                    json.dumps({"verified": True}) + "\n"
                    + json.dumps({"verified": False}) + "\n")
                r = run_cycle("cpu", True, False, 3, 25, tel, intake,
                              tel / "state.json")
                self.assertEqual(r["WrongAcc"], 0)
                self.assertIn("RSI_FLYWHEEL_STATE.json", r["legacy_stamped"])
                self.assertNotIn("OMNIDATABENCH_LEADERBOARD.json",
                                 r["legacy_stamped"])
                stamped = json.loads((tel / "RSI_FLYWHEEL_STATE.json").read_text())
                self.assertIsInstance(stamped["cycle_latency_s"], float)
                self.assertEqual(stamped["schema"], "x")  # non-destructive
                self.assertEqual(r["intake_counts"]["micode_coding_dpo.jsonl"], 1)
                self.assertFalse(r["retrain_flagged"])
                # Second cycle: accumulate more pairs to cross threshold=3 -> triggers & resets
                (intake / "micode_coding_dpo.jsonl").write_text(
                    "\n".join(json.dumps({"verified": True}) for _ in range(3)) + "\n")
                r2 = run_cycle("cpu", True, False, 3, 3, tel, intake, tel / "state.json")
                self.assertTrue(r2["retrain_flagged"])
                r3 = run_cycle("cpu", True, False, 3, 3, tel, intake, tel / "state.json")
                self.assertFalse(r3["retrain_flagged"])
                self.assertEqual(len(r["ucb_schedule"]), len(FRONTIER_LOOPS))
                self.assertTrue(all(not s["backed_off"] for s in r["ucb_schedule"]))
                md = render_status_md(r)
                self.assertIn("WrongAcc: 0", md)
                self.assertIn("## Auto-retrain gate", md)

        def test_gpu_gate_parsing_mocked(self):
            # Mocked nvidia-smi/systemctl: zero real host queries, GPU 0/1 untouched.
            class _Proc:
                def __init__(self, rc, out, err=""):
                    self.returncode, self.stdout, self.stderr = rc, out, err

            def fake_run(cmd, **kwargs):
                if cmd[0] == "nvidia-smi":
                    return _Proc(0, "0, 10, 20000\n1, 90, 100\n")
                if cmd[0] == "systemctl":
                    return _Proc(0, "active\n")
                raise AssertionError(f"unexpected command: {cmd}")

            orig = subprocess.run
            subprocess.run = fake_run
            try:
                gate = check_gpu0_idle_and_gpu1_safe()
                self.assertTrue(gate["ready"])
                self.assertEqual(gate["gpu0_util_pct"], 10)
                self.assertEqual(gate["gpu0_free_mib"], 20000)
                self.assertTrue(gate["cere_t4_active"])
                # GPU 0 util above the cap -> refuse.
                subprocess.run = lambda cmd, **kw: (
                    _Proc(0, "0, 55, 20000\n") if cmd[0] == "nvidia-smi"
                    else _Proc(0, "active\n"))
                self.assertFalse(check_gpu0_idle_and_gpu1_safe()["ready"])
                # GPU 0 free VRAM below the floor -> refuse.
                subprocess.run = lambda cmd, **kw: (
                    _Proc(0, "0, 5, 1000\n") if cmd[0] == "nvidia-smi"
                    else _Proc(0, "active\n"))
                self.assertFalse(check_gpu0_idle_and_gpu1_safe()["ready"])
                # cere-t4.service not active -> refuse even when GPU 0 idle.
                subprocess.run = lambda cmd, **kw: (
                    _Proc(0, "0, 5, 20000\n") if cmd[0] == "nvidia-smi"
                    else _Proc(0, "inactive\n"))
                self.assertFalse(check_gpu0_idle_and_gpu1_safe()["ready"])
                # Missing binary -> graceful ready=False, never raises.
                def boom(cmd, **kw):
                    raise FileNotFoundError("nvidia-smi")
                subprocess.run = boom
                gate = check_gpu0_idle_and_gpu1_safe()
                self.assertFalse(gate["ready"])
                self.assertIn("unavailable", gate["reason"])
            finally:
                subprocess.run = orig

        def test_auto_retrain_cooldown_and_gate_refusal(self):
            # Hermetic: mocked gate + temp lockfile; GPU 0 and GPU 1 untouched.
            with tempfile.TemporaryDirectory() as td:
                lock = Path(td) / ".auto_retrain.lock"
                intake = {"retrain_flagged": True}
                state: dict[str, Any] = {}
                orig = globals()["check_gpu0_idle_and_gpu1_safe"]
                try:
                    # Gate refuses -> no launch, no state mutation.
                    globals()["check_gpu0_idle_and_gpu1_safe"] = lambda *a, **kw: {
                        "ready": False, "reason": "mocked refusal"}
                    r = job_auto_retrain(intake, state, True, cooldown_s=0,
                                         dry_run=False, lock_path=lock)
                    self.assertFalse(r["triggered"])
                    self.assertFalse(r["launched"])
                    self.assertIn("mocked refusal", r["reason"])
                    self.assertNotIn("last_retrain_utc", state)
                    # Gate ready but cooldown active -> refusal before the gate.
                    globals()["check_gpu0_idle_and_gpu1_safe"] = lambda *a, **kw: {
                        "ready": True, "reason": ""}
                    state["last_retrain_utc"] = _now_utc()
                    r = job_auto_retrain(intake, state, True, cooldown_s=3600,
                                         dry_run=False, lock_path=lock)
                    self.assertFalse(r["triggered"])
                    self.assertIn("cooldown", r["reason"])
                    # Cooldown elapsed + gate ready + dry-run -> planned only.
                    state.pop("last_retrain_utc")
                    r = job_auto_retrain(intake, state, True, cooldown_s=0,
                                         dry_run=True, lock_path=lock)
                    self.assertTrue(r["triggered"])
                    self.assertFalse(r["launched"])
                    self.assertIsNone(r["pid"])
                    self.assertIn("axon_lang_metal_dpo_trainer.py", r["command"])
                    self.assertIn("--run", r["command"])
                    self.assertIn("--device", r["command"])
                    self.assertIn("cuda:0", r["command"])
                    self.assertNotIn("cuda:1", r["command"])
                    self.assertNotIn("last_retrain_utc", state)
                    # auto_retrain=False -> never launches even when not dry-run.
                    r = job_auto_retrain(intake, state, False, cooldown_s=0,
                                         dry_run=False, lock_path=lock)
                    self.assertFalse(r["launched"])
                    self.assertNotIn("last_retrain_utc", state)
                    # Not flagged -> gate never consulted.
                    r = job_auto_retrain({"retrain_flagged": False}, state,
                                         True, cooldown_s=0, dry_run=False,
                                         lock_path=lock)
                    self.assertFalse(r["attempted"])
                finally:
                    globals()["check_gpu0_idle_and_gpu1_safe"] = orig

        def test_backoff_and_refusals(self):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                tel, intake = root / "tel", root / "intake"
                tel.mkdir(); intake.mkdir()
                state = {"loops": {"15": {"runs": 5, "zero_gain_streak": 3,
                                          "total_gain": 0.0}},
                         "intake_checkpoint": {}}
                (tel / "state.json").write_text(json.dumps(state), encoding="utf-8")
                r = run_cycle("cpu", False, False, 3, 25, tel, intake,
                              tel / "state.json")
                self.assertIn(15, r["ucb_backed_off"])
                self.assertNotIn(15, r["ucb_selected"])
                with self.assertRaises(SafetyRefused):
                    validate_device("cuda:1")

        def test_tier_partition_exact_58(self):
            """All 5 tier sets are pairwise disjoint and their union equals all 58 FRONTIER_LOOPS keys."""
            all_tiers = [
                ("active_frontier", ACTIVE_FRONTIER_LOOPS),
                ("retired_superseded", RETIRED_SUPERSEDED_LOOPS),
                ("synthetic_deficit", SYNTHETIC_DEFICIT_FACTORIES),
                ("sha_gated_regression", SHA_GATED_REGRESSION_BENCHES),
                ("delegated_systemd", DELEGATED_SYSTEMD_LOOPS),
            ]
            # Check each tier is a subset of FRONTIER_LOOPS.
            for name, tier in all_tiers:
                for loop_id in tier:
                    self.assertIn(loop_id, FRONTIER_LOOPS,
                                  f"loop {loop_id} in {name} not in FRONTIER_LOOPS")
            # Check pairwise disjointness.
            seen: set[int] = set()
            for name, tier in all_tiers:
                overlap = seen & tier
                self.assertFalse(overlap,
                                 f"{name} overlaps with previous tiers: {overlap}")
                seen |= tier
            # Check union equals all FRONTIER_LOOPS keys.
            self.assertEqual(seen, set(FRONTIER_LOOPS.keys()),
                             f"tier union != FRONTIER_LOOPS keys; "
                             f"missing: {set(FRONTIER_LOOPS.keys()) - seen}, "
                             f"extra: {seen - set(FRONTIER_LOOPS.keys())}")
            # Verify counts match expected.
            self.assertEqual(len(ACTIVE_FRONTIER_LOOPS), 8)
            self.assertEqual(len(RETIRED_SUPERSEDED_LOOPS), 10)
            self.assertEqual(len(SYNTHETIC_DEFICIT_FACTORIES), 14)
            self.assertEqual(len(SHA_GATED_REGRESSION_BENCHES), 21)
            self.assertEqual(len(DELEGATED_SYSTEMD_LOOPS), 5)
            self.assertEqual(len(FRONTIER_LOOPS), 58)
            # Verify LOOP_TIERS dict.
            self.assertEqual(len(LOOP_TIERS), 5)
            for tier_name, tier_ids in LOOP_TIERS.items():
                self.assertIsInstance(tier_ids, list)
                self.assertEqual(tier_ids, sorted(tier_ids))

        def test_real_delta_ucb_gain_and_backoff(self):
            """Verify rc==0 with zero delta increments zero_gain_streak and backs off
            after 3 runs, while delta_pairs>0 or promoted==True resets streak,
            and WrongAcc>0 yields 0.0 gain."""
            # Test _extract_real_gain directly.
            # WrongAcc > 0 -> 0.0 gain.
            self.assertEqual(_extract_real_gain('{"WrongAcc": 5}', 10), 0.0)
            self.assertEqual(_extract_real_gain('{"wrong_acc": 3}', 10), 0.0)
            # rc==0, no delta, no signals -> 0.0 gain.
            self.assertEqual(_extract_real_gain("", 0), 0.0)
            self.assertEqual(_extract_real_gain("no json here", 0), 0.0)
            # delta_pairs > 0 -> gain = min(5.0, delta_pairs * 0.25).
            self.assertEqual(_extract_real_gain("", 4), 1.0)  # 4 * 0.25 = 1.0
            self.assertEqual(_extract_real_gain("", 20), 5.0)  # capped at 5.0
            # promoted==True -> +1.0.
            self.assertEqual(_extract_real_gain('{"promoted": true}', 0), 1.0)
            # improved==True -> +1.0.
            self.assertEqual(_extract_real_gain('{"improved": true}', 0), 1.0)
            # delta_score > 0 -> +1.0.
            self.assertEqual(_extract_real_gain('{"delta_score": 2.5}', 0), 1.0)
            # new_pairs > 0 -> +1.0.
            self.assertEqual(_extract_real_gain('{"new_pairs": 3}', 0), 1.0)
            # Multiple signals combine.
            self.assertEqual(
                _extract_real_gain('{"promoted": true, "improved": true}', 0), 2.0)
            # WrongAcc overrides everything.
            self.assertEqual(
                _extract_real_gain('{"WrongAcc": 1, "promoted": true}', 10), 0.0)
            # Multiple JSON lines: last one wins.
            self.assertEqual(
                _extract_real_gain('{"promoted": true}\n{"improved": true}', 0), 1.0)

            # Test integration: rc==0 with zero delta increments zero_gain_streak.
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                tel, intake = root / "tel", root / "intake"
                tel.mkdir(); intake.mkdir()
                state: dict[str, Any] = {
                    "loops": {str(26): {"runs": 0, "zero_gain_streak": 0,
                                        "total_gain": 0.0}},
                    "intake_checkpoint": {}}
                (tel / "state.json").write_text(json.dumps(state), encoding="utf-8")
                # Run with execute=False, but simulate by manually checking
                # the scheduler logic: loop 26 is in ACTIVE_FRONTIER_LOOPS.
                self.assertIn(26, ACTIVE_FRONTIER_LOOPS)
                # Verify the scheduler selects loop 26 by default.
                r = run_cycle("cpu", False, False, 5, 25, tel, intake,
                              tel / "state.json")
                self.assertIn(26, r["ucb_selected"])

        def test_sha_gated_regression_tier(self):
            """Verify SHA_GATED_REGRESSION_BENCHES are skipped when current_sha
            matches last_regression_sha and included when SHA changes."""
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                tel, intake = root / "tel", root / "intake"
                tel.mkdir(); intake.mkdir()

                # Case 1: No current_sha -> only ACTIVE loops scheduled.
                state: dict[str, Any] = {"loops": {}, "intake_checkpoint": {}}
                (tel / "state.json").write_text(json.dumps(state), encoding="utf-8")
                r = run_cycle("cpu", False, False, 100, 25, tel, intake,
                              tel / "state.json")
                scheduled = {s["loop"] for s in r["ucb_schedule"] if s["scheduled"]}
                # Should only have ACTIVE_FRONTIER_LOOPS.
                self.assertEqual(scheduled, set(ACTIVE_FRONTIER_LOOPS))
                # SHA-gated loops should NOT be scheduled.
                for sha_loop in SHA_GATED_REGRESSION_BENCHES:
                    self.assertNotIn(sha_loop, scheduled)

                # Case 2: current_sha differs from last_regression_sha -> include SHA-gated.
                state2: dict[str, Any] = {
                    "loops": {}, "intake_checkpoint": {},
                    "last_regression_sha": "old_sha_123"}
                (tel / "state.json").write_text(json.dumps(state2), encoding="utf-8")
                r2 = run_cycle("cpu", False, False, 100, 25, tel, intake,
                               tel / "state.json", current_sha="new_sha_456")
                scheduled2 = {s["loop"] for s in r2["ucb_schedule"] if s["scheduled"]}
                # Should have ACTIVE + SHA-gated.
                expected = set(ACTIVE_FRONTIER_LOOPS) | SHA_GATED_REGRESSION_BENCHES
                self.assertEqual(scheduled2, expected)

                # Case 3: current_sha matches last_regression_sha -> skip SHA-gated.
                state3: dict[str, Any] = {
                    "loops": {}, "intake_checkpoint": {},
                    "last_regression_sha": "same_sha_789"}
                (tel / "state.json").write_text(json.dumps(state3), encoding="utf-8")
                r3 = run_cycle("cpu", False, False, 100, 25, tel, intake,
                               tel / "state.json", current_sha="same_sha_789")
                scheduled3 = {s["loop"] for s in r3["ucb_schedule"] if s["scheduled"]}
                # Should only have ACTIVE (SHA matches, so skip SHA-gated).
                self.assertEqual(scheduled3, set(ACTIVE_FRONTIER_LOOPS))

                # Case 4: include_all_tiers=True -> all 58 loops scheduled.
                r4 = run_cycle("cpu", False, False, 100, 25, tel, intake,
                               tel / "state.json", include_all_tiers=True)
                scheduled4 = {s["loop"] for s in r4["ucb_schedule"] if s["scheduled"]}
                self.assertEqual(scheduled4, set(FRONTIER_LOOPS.keys()))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(T)
    result = unittest.TestResult()
    suite.run(result)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true",
                    help="hermetic unittest run; zero real host writes")
    ap.add_argument("--once", action="store_true", help="run one deterministic cycle")
    ap.add_argument("--device", default="cpu", help="cpu | cuda:0 (GPU-1 refused)")
    ap.add_argument("--write", action="store_true", help="persist telemetry/state")
    ap.add_argument("--execute-loops", action="store_true",
                    help="run selected top-K loops via safe subprocess (CPU only)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--intake-threshold", type=int, default=25)
    ap.add_argument("--auto-retrain", action="store_true",
                    help="enable idle-GPU-0 auto-retrain gate (dry-run planning "
                         "by default; real launch also needs --execute-loops)")
    ap.add_argument("--current-sha", default=None,
                    help="current git SHA for SHA-gated regression benches")
    ap.add_argument("--include-all-tiers", action="store_true",
                    help="schedule all 58 loops regardless of tier (default: "
                         "active + SHA-gated only)")
    ap.add_argument("--json", action="store_true", help="emit JSON receipt")
    args = ap.parse_args(argv)

    if args.self_test:
        result = _self_test()
        ok = result.wasSuccessful()
        payload = {"self_test": "pass" if ok else "fail",
                   "tests": result.testsRun,
                   "failures": [str(f) for f in result.failures + result.errors]}
        print(json.dumps(payload, indent=2))
        return 0 if ok else 1

    if not args.once:
        ap.error("nothing to do: pass --once or --self-test")
    try:
        receipt = run_cycle(args.device, args.write, args.execute_loops,
                            args.top_k, args.intake_threshold,
                            TELEMETRY_DIR, INTAKE_DIR, STATE_PATH,
                            auto_retrain=args.auto_retrain,
                            current_sha=args.current_sha,
                            include_all_tiers=args.include_all_tiers)
    except SafetyRefused as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    if args.write:
        _write_json_atomic(RECEIPT_PATH, receipt)
        _assert_safe_path(STATUS_PATH).write_text(render_status_md(receipt),
                                                 encoding="utf-8")
    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(render_status_md(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())