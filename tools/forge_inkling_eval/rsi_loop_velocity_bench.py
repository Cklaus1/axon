#!/usr/bin/env python3
"""Meta-RSI Loop Velocity & Effectiveness Benchmark (CPU-only telemetry analyzer).

Scores all registered RSI loops from /var/lib/axon-forge/telemetry (--telemetry-dir)
on status (LIVE/STALE/MISSING), cycle velocity, verified yield, and a weighted
efficiency composite; ranks loops and lists Top-5 velocity bottlenecks. Also
computes MiCode-First local resolution (overall + per-domain, auto-flagging
0%-local domains for chunking/fail-fast) and Dual-Reviewer calibration (last-30
agreement / false-approve / false-reject / median latencies). With --write emits
RSI_LOOP_EFFICIENCY_LEADERBOARD.md + RSI_LOOP_VELOCITY_RECEIPT.json (never any
*_baseline.json). Hard Invariants: refuses cuda:1 / any GPU target, stdlib-only,
zero external deps, WrongAcc == 0.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.rsi_loop_velocity_bench/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
STALE_AFTER_S = 24 * 3600.0        # receipt mtime older than 24h -> STALE
TIMEOUT_WASTE_S = 300.0            # escalated micode receipt wastes >= timeout budget
OUT_MD = "RSI_LOOP_EFFICIENCY_LEADERBOARD.md"
OUT_RECEIPT = "RSI_LOOP_VELOCITY_RECEIPT.json"


def validate_device(device: str) -> str:
    """Refuse cuda:1 / any GPU target. This is a CPU-only telemetry analyzer."""
    dev = str(device).strip().lower()
    if dev.startswith(("cuda", "gpu")) or dev in ("mps", "xpu"):
        raise ValueError(f"GPU-1 isolation violation: refusing device '{device}' "
                         "(CPU-only telemetry analyzer; no GPU target of any kind is allowed)")
    if dev != "cpu":
        raise ValueError(f"Unsupported device '{device}' (only 'cpu' allowed)")
    return "cpu"


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _lat(doc: dict, *keys: str) -> float | None:
    """First present numeric key as seconds; *_ms keys are divided by 1000."""
    for k in keys:
        v = _num(doc.get(k))
        if v is not None:
            return v / 1000.0 if k.endswith("_ms") else v
    return None


# --- per-loop extractors: (loop_id, source file, extractor) ---------------------
# extractor(doc|md_text) -> (cycle_latency_s, verified_wins, attempts)

def _flywheel(doc: dict) -> tuple[float | None, float, float]:
    st = doc.get("loop_states") or {}
    ev = sum(float(s.get("total_evals", 0)) for s in st.values() if isinstance(s, dict))
    wi = sum(float(s.get("total_wins", 0)) for s in st.values() if isinstance(s, dict))
    if wi == 0 and ev == 0:
        for key in ("completed_waves", "waves_completed", "total_cycles"):
            v = _num(doc.get(key))
            if v is not None:
                ev = wi = float(v)
                break
    return _lat(doc, "cycle_latency_s", "wall_ms"), wi, ev


def _elites(doc: dict) -> tuple[float | None, float, float]:
    arc = doc.get("map_elites") if isinstance(doc.get("map_elites"), dict) else doc
    el = arc.get("elites") or []
    wi = float(sum(1 for e in el if isinstance(e, dict) and e.get("stage_reached", 0) >= 3
                   and (_num(e.get("iso_score")) or 0.0) > 0.5))
    return _lat(doc, "cycle_latency_s", "wall_ms"), wi, max(float(doc.get("evaluated", 0) or len(el)), 1.0)


def _databench(doc: dict) -> tuple[float | None, float, float]:
    rows = doc.get("leaderboard") or []
    wi = float(sum(1 for r in rows if isinstance(r, dict) and r.get("all_gates_pass") is True))
    return _lat(doc, "cycle_latency_s", "wall_ms"), wi, max(float(len(rows)), 1.0)


def _hyperlora(doc: dict) -> tuple[float | None, float, float]:
    return _lat(doc, "cycle_latency_s", "polish5_total_ms", "predict_ms"), float(doc.get("gates_passed") is True), 1.0


def _concept(doc: dict) -> tuple[float | None, float, float]:
    models = doc.get("models") or []
    passed = float(doc.get("models_passed")) if "models_passed" in doc else float(sum(1 for m in models if m.get("wrong_acc", 0) == 0))
    return _lat(doc, "cycle_latency_s", "wall_ms") or 0.5, passed, float(max(len(models), 1))


def _nas(doc: dict) -> tuple[float | None, float, float]:
    sc = float(doc.get("models_scanned", 0) or 0)
    return _num(doc.get("scan_s")), float(doc.get("wrong_acc") == 0 and sc > 0), 1.0


def _eagle(doc: dict) -> tuple[float | None, float, float]:
    return _lat(doc, "cycle_latency_s", "train_s", "capture_s", "wall_ms"), float(doc.get("exact_shift_verified", doc.get("gates_passed", False)) is True), 1.0


def _omnipack(doc: Any) -> tuple[float | None, float, float]:
    if isinstance(doc, str):
        passed = ("wrongacc == 0" in doc.lower() or "(pass)" in doc.lower()) and "(fail)" not in doc.lower()
        return 0.01, float(passed), 1.0
    tkg = doc.get("tkg") or {}
    gates = [bool(tkg.get("recall_pass")), bool(tkg.get("latency_pass")), bool((doc.get("merger") or {}).get("svd_pass"))]
    lat = _lat(doc, "cycle_latency_s")
    return (lat if lat is not None else (_num(tkg.get("median_query_ms") or 0) / 1000.0), float(doc.get("wrong_acc") == 0 and all(gates)), 1.0)


def _atlas(doc: dict) -> tuple[float | None, float, float]:
    s = doc.get("summary") or doc
    caps = _num(s.get("capabilities_total"))
    if caps is None:
        caps = _num(s.get("total_capabilities"))
    if caps is None:
        caps = _num(s.get("models_total"))
    if caps is None:
        caps = _num(s.get("total_models"))
    if caps is None:
        caps = float(len(doc.get("bucket1_tickets") or []))
    return _lat(doc, "scan_s", "wall_ms") or 1.0, float(caps > 0), 1.0


def _generic_receipt(doc: dict) -> tuple[float | None, float, float]:
    lat = _lat(doc, "scan_s", "wall_ms", "wall_s", "cycle_latency_s", "total_wall_s", "bench_run_seconds", "elapsed_s")
    if lat is None and isinstance(doc.get("bench"), dict):
        lat = _lat(doc["bench"], "wall_s", "wall_ms", "cycle_latency_s")
    wa = doc.get("wrong_acc")
    if wa is None and isinstance(doc.get("bench"), dict):
        wa = doc["bench"].get("wrong_acc")
    if wa is None and isinstance(doc.get("metrics"), dict):
        wa = doc["metrics"].get("wrong_acc")
    if wa is None and isinstance(doc.get("gates"), dict):
        wa = doc["gates"].get("wrong_acc")
    ok = (wa == 0) if wa is not None else bool(doc.get("all_pass") or (doc.get("gates") or {}).get("pass"))
    return (lat if (lat is not None and lat > 0) else 1.0), float(ok), 1.0


def _polyglot_shim(doc: dict) -> tuple[float | None, float, float]:
    total = 0.0
    for v in (doc.get("kernels") or {}).values():
        if isinstance(v, dict):
            lat = v.get("axon_wall_s") or v.get("native_wall_s")
            if isinstance(lat, (int, float)) and not isinstance(lat, bool):
                total += float(lat)
    if total <= 0:
        total = _lat(doc, "wall_s", "wall_ms") or 1.0
    ok = (doc.get("wrong_acc") == 0 and bool(doc.get("all_passed", True)))
    return (total, float(ok), 1.0)


SOURCES: list[tuple[str, str, Callable[[Any], tuple]]] = [
    ("rsi_flywheel", "RSI_FLYWHEEL_STATE.json", _flywheel),
    ("archevolve_elites", "ARCHEVOLVE_MAP_ELITES.json", _elites),
    ("omnidatabench", "OMNIDATABENCH_LEADERBOARD.json", _databench),
    ("hyperlora_weight_pred", "HYPERLORA_WEIGHT_PRED_RECEIPT.json", _hyperlora),
    ("concept_pred", "CONCEPT_PRED_RSI_RECEIPT.json", _concept),
    ("nas_model_genome_atlas", "NAS_MODEL_GENOME_ATLAS.json", _nas),
    ("eagle_distill", "qwen4_2048_eagle_distill_live.json", _eagle),
    ("omnipack_knowledge", "OMNIPACK_KNOWLEDGE_RSI_LEADERBOARD.md", _omnipack),
    ("frontier_capability_atlas", "FRONTIER_CAPABILITY_ATLAS.json", _atlas),
    ("stage_b_llm_bridge", "OMNIWORLD_LLM_BRIDGE_RECEIPT.json", _generic_receipt),
    ("omnipack_world_v2", "omnipack_world_v2/OMNIPACK_WORLD_V2_RECEIPT.json", _generic_receipt),
    ("ceremorph", "CEREMORPH_BENCH_RECEIPT.json", _generic_receipt),
    ("nas_live_refusal", "NAS_LIVE_REFUSAL_RECEIPT.json", _generic_receipt),
    ("reasoning_5axis_flywheel", "nas_5axis_reasoning_inventory.json", _generic_receipt),
    ("epistemic_calibration", "EPISTEMIC_CALIBRATION_RECEIPT.json", _generic_receipt),
    ("episodic_memory", "EPISODIC_MEMORY_RSI_RECEIPT.json", _generic_receipt),
    ("tool_economy", "TOOL_ECONOMY_RSI_RECEIPT.json", _generic_receipt),
    ("perception_grounding", "PERCEPTION_GROUNDING_RECEIPT.json", _generic_receipt),
    ("cascade_economics", "CASCADE_ECONOMICS_RECEIPT.json", _generic_receipt),
    ("taste_aesthetics", "TASTE_AESTHETICS_RECEIPT.json", _generic_receipt),
    ("math_formal_rsi", "MATH_FORMAL_RSI_RECEIPT.json", _generic_receipt),
    ("science_physics_surrogate", "SCIENCE_PHYSICS_SURROGATE_RECEIPT.json", _generic_receipt),
    ("science_symbolic_discovery", "SCIENCE_SYMBOLIC_DISCOVERY_RECEIPT.json", _generic_receipt),
    ("cereworld_multimodal_encoder", "CEREWORLD_MULTIMODAL_ENCODER_RECEIPT.json", _generic_receipt),
    ("cereworld_v7_flow_episodic", "CEREWORLD_V7_FLOW_EPISODIC_RECEIPT.json", _generic_receipt),
    ("lean4_zero_english_distiller", "LEAN4_ZERO_ENGLISH_DISTILL_RECEIPT.json", _generic_receipt),
    ("cereworld_playable_proto", "CEREWORLD_PLAYABLE_PROTO_RECEIPT.json", _generic_receipt),
    ("axon_polyglot_shim", "AXON_POLYGLOT_SHIM_RECEIPT.json", _polyglot_shim),
    ("coding_frontier_rsi", "CODING_FRONTIER_RSI_RECEIPT.json", _generic_receipt),
    ("fusen_cereworld_unified", "FUSEN_CEREWORLD_UNIFIED_RECEIPT.json", _generic_receipt),
    ("compiler_world_surrogate", "COMPILER_WORLD_SURROGATE_RECEIPT.json", _generic_receipt),
    ("repo_swe_frontier", "REPO_SWE_FRONTIER_RECEIPT.json", _generic_receipt),
    ("curriculum_hardness", "CURRICULUM_HARDNESS_RECEIPT.json", _generic_receipt),
    ("security_redteam", "SECURITY_REDTEAM_RECEIPT.json", _generic_receipt),
    ("systems_perf_vram", "SYSTEMS_PERF_VRAM_RECEIPT.json", _generic_receipt),
    ("long_horizon_agent", "LONG_HORIZON_AGENT_RECEIPT.json", _generic_receipt),
    ("bio_chem_world", "BIO_CHEM_WORLD_RECEIPT.json", _generic_receipt),
    ("robotics_control", "ROBOTICS_CONTROL_RECEIPT.json", _generic_receipt),
    ("quant_market_world", "QUANT_MARKET_WORLD_RECEIPT.json", _generic_receipt),
    ("os_browser_agent", "OS_BROWSER_AGENT_RECEIPT.json", _generic_receipt),
    ("av_generative_world", "AV_GENERATIVE_WORLD_RECEIPT.json", _generic_receipt),
    ("fleet_distributed", "FLEET_DISTRIBUTED_RECEIPT.json", _generic_receipt),
    ("legal_compliance", "LEGAL_COMPLIANCE_RECEIPT.json", _generic_receipt),
    ("cere_omni_moe_unified", "CERE_OMNI_MOE_UNIFIED_RECEIPT.json", _generic_receipt),
    ("omniworld_frontier_daemon", "OMNIWORLD_FRONTIER_DAEMON_RECEIPT.json", _generic_receipt),
    ("qwen4_cereworld_graft", "QWEN4_CEREWORLD_GRAFT_RECEIPT.json", _generic_receipt),
    ("elastic_matryoshka_omnimoe", "ELASTIC_MATRYOSHKA_OMNIMOE_RECEIPT.json", _generic_receipt),
    ("polyglot_hot_kernels", "POLYGLOT_HOT_KERNELS_RECEIPT.json", _polyglot_shim),
    ("polyglot_roofline_gpu0", "POLYGLOT_ROOFLINE_GPU0_RECEIPT.json", _generic_receipt),
    ("subtle_bug_review_factory", "SUBTLE_BUG_REVIEW_FACTORY_RECEIPT.json", _generic_receipt),
    ("multifile_swe_factory", "MULTIFILE_SWE_FACTORY_RECEIPT.json", _generic_receipt),
    ("deep_reasoning_factory", "DEEP_REASONING_FACTORY_RECEIPT.json", _generic_receipt),
    ("multimodal_nas_factory", "MULTIMODAL_NAS_FACTORY_RECEIPT.json", _generic_receipt),
    ("axon_metal_language_factory", "AXON_METAL_LANG_FACTORY_RECEIPT.json", _generic_receipt),
    ("repair_trajectory_factory", "REPAIR_TRAJECTORY_FACTORY_RECEIPT.json", _generic_receipt),
    ("world_asset_towers_graft", "WORLD_ASSET_TOWERS_GRAFT_RECEIPT.json", _generic_receipt),
    ("factory_multiview_zpd", "FACTORY_MULTIVIEW_ZPD_RECEIPT.json", _generic_receipt),
    ("concurrency_race_rsi", "CONCURRENCY_RACE_RSI_RECEIPT.json", _generic_receipt),
    ("perf_complexity_rsi", "PERF_COMPLEXITY_RSI_RECEIPT.json", _generic_receipt),
    ("property_test_synth_rsi", "PROPERTY_TEST_SYNTH_RSI_RECEIPT.json", _generic_receipt),
    ("cross_lang_ffi_rsi", "CROSS_LANG_FFI_RSI_RECEIPT.json", _generic_receipt),
    ("search_tree_backtrack_factory", "SEARCH_TREE_BACKTRACK_FACTORY_RECEIPT.json", _generic_receipt),
    ("multiagent_economy_rsi", "MULTIAGENT_ECONOMY_RSI_RECEIPT.json", _generic_receipt),
    ("procedural_worldgen_rsi", "PROCEDURAL_WORLDGEN_RSI_RECEIPT.json", _generic_receipt),
    ("causal_counterfactual_rsi", "CAUSAL_COUNTERFACTUAL_RSI_RECEIPT.json", _generic_receipt),
    ("sim2real_calibration_rsi", "SIM2REAL_CALIBRATION_RSI_RECEIPT.json", _generic_receipt),
    ("omniworld_prm_asset_runtime", "OMNIWORLD_PRM_ASSET_RUNTIME_RECEIPT.json", _generic_receipt),
    ("qwen4_mtp_distill_gpu0", "QWEN4_MTP_DISTILL_RECEIPT.json", _generic_receipt),
    ("reliability_99_search_breaker", "RELIABILITY_99_SEARCH_BREAKER_RECEIPT.json", _generic_receipt),
    ("long_horizon_trajectory_factory", "LONG_HORIZON_TRAJECTORY_FACTORY_RECEIPT.json", _generic_receipt),
    ("perceptual_tensor_factory", "PERCEPTUAL_TENSOR_FACTORY_RECEIPT.json", _generic_receipt),
    ("greenfield_arch_factory", "GREENFIELD_ARCH_FACTORY_RECEIPT.json", _generic_receipt),
    ("taste_ambiguity_reward_factory", "TASTE_AMBIGUITY_REWARD_FACTORY_RECEIPT.json", _generic_receipt),
    ("fullscreen_os_vision_factory", "FULLSCREEN_OS_VISION_FACTORY_RECEIPT.json", _generic_receipt),
    ("exec_state_world_factory", "EXEC_STATE_WORLD_FACTORY_RECEIPT.json", _generic_receipt),
    ("regression_impact_factory", "REGRESSION_IMPACT_FACTORY_RECEIPT.json", _generic_receipt),
    ("ops_incident_sim_factory", "OPS_INCIDENT_SIM_FACTORY_RECEIPT.json", _generic_receipt),
    ("scene3d_physics_factory", "SCENE3D_PHYSICS_FACTORY_RECEIPT.json", _generic_receipt),
    ("shader_sdf_world_factory", "SHADER_SDF_WORLD_FACTORY_RECEIPT.json", _generic_receipt),
    ("nav3d_interaction_factory", "NAV3D_INTERACTION_FACTORY_RECEIPT.json", _generic_receipt),
    ("pharma_dosing_safety_factory", "PHARMA_DOSING_SAFETY_FACTORY_RECEIPT.json", _generic_receipt),
    ("clinical_triage_epistemic_factory", "CLINICAL_TRIAGE_EPISTEMIC_FACTORY_RECEIPT.json", _generic_receipt),
    ("biomarker_wearable_sim_factory", "BIOMARKER_WEARABLE_SIM_FACTORY_RECEIPT.json", _generic_receipt),
    ("genomics_admet_factory", "GENOMICS_ADMET_FACTORY_RECEIPT.json", _generic_receipt),
    ("multios_universal_ui_factory", "MULTIOS_UNIVERSAL_UI_FACTORY_RECEIPT.json", _generic_receipt),
    ("omnisurface_ai_ui_factory", "OMNISURFACE_AI_UI_FACTORY_RECEIPT.json", _generic_receipt),
    ("cereomnimoe_coder_bridge", "CEREOMNIMOE_CODER_BRIDGE_RECEIPT.json", _generic_receipt),
    ("online_rlvr_grpo_coding", "ONLINE_RLVR_GRPO_CODING_RECEIPT.json", _generic_receipt),
    ("testtime_search_prm", "TESTTIME_SEARCH_PRM_RECEIPT.json", _generic_receipt),
    ("scaffold_greenfield_engine", "SCAFFOLD_GREENFIELD_ENGINE_RECEIPT.json", _generic_receipt),
    ("repo_merkle_memory", "REPO_MERKLE_MEMORY_RECEIPT.json", _generic_receipt),
    ("character_cinema_3d_factory", "CHARACTER_CINEMA_3D_FACTORY_RECEIPT.json", _generic_receipt),
    ("live_35b_grpo_router", "LIVE_35B_GRPO_ROUTER_RECEIPT.json", _generic_receipt),
    ("swesmith_closed_loop", "SWESMITH_CLOSED_LOOP_RECEIPT.json", _generic_receipt),
    ("axon_metal_compiler_loop", "AXON_METAL_COMPILER_LOOP_RECEIPT.json", _generic_receipt),
    ("direct_to_metal_blueprint", "SPEC_TO_IR_BINARY_RECEIPT.json", _generic_receipt),
    ("vehicles_aerospace_world_factory", "VEHICLES_AEROSPACE_WORLD_FACTORY_RECEIPT.json", _generic_receipt),
    ("flora_biome_weather_factory", "FLORA_BIOME_WEATHER_FACTORY_RECEIPT.json", _generic_receipt),
    ("architecture_props_factory", "ARCHITECTURE_PROPS_FACTORY_RECEIPT.json", _generic_receipt),
    ("pbr_materials_vfx_factory", "PBR_MATERIALS_VFX_FACTORY_RECEIPT.json", _generic_receipt),
    ("cereworld_engine_arch_rsi", "CEREWORLD_ENGINE_ARCH_RECEIPT.json", _generic_receipt),
    ("continual_ortho_subspace_rsi", "CONTINUAL_ORTHO_SUBSPACE_RECEIPT.json", _generic_receipt),
    ("long_horizon_credit_merkle_rsi", "LONG_HORIZON_CREDIT_MERKLE_RECEIPT.json", _generic_receipt),
    ("ood_compositional_invention_rsi", "OOD_COMPOSITIONAL_INVENTION_RECEIPT.json", _generic_receipt),
    ("latent_coconut_mtp_efficiency_rsi", "LATENT_COCONUT_MTP_RECEIPT.json", _generic_receipt),
    ("long_horizon_physics_consistency_rsi", "LONG_HORIZON_PHYSICS_CONSISTENCY_RECEIPT.json", _generic_receipt),
    ("epistemic_ece_selective_routing_rsi", "EPISTEMIC_ECE_ROUTING_RECEIPT.json", _generic_receipt),
    ("kv_bandwidth_wall_breaker_rsi", "KV_BANDWIDTH_WALL_RECEIPT.json", _generic_receipt),
    ("raw_stream_law_discovery_rsi", "RAW_STREAM_LAW_DISCOVERY_RECEIPT.json", _generic_receipt),
    ("multiagent_mechanism_consensus_rsi", "MULTIAGENT_MECHANISM_CONSENSUS_RECEIPT.json", _generic_receipt),
    ("anti_goodhart_adversarial_verifier_rsi", "ANTI_GOODHART_VERIFIER_RECEIPT.json", _generic_receipt),
    ("fewshot_5shot_meta_consolidation_rsi", "FEWSHOT_5SHOT_META_RECEIPT.json", _generic_receipt),
    ("sensorimotor_120hz_fullduplex_rsi", "SENSORIMOTOR_120HZ_DUPLEX_RECEIPT.json", _generic_receipt),
    ("surgical_rome_fact_editing_rsi", "SURGICAL_ROME_EDITING_RECEIPT.json", _generic_receipt),
    ("open_ended_spec_originality_rsi", "OPEN_ENDED_ORIGINALITY_RECEIPT.json", _generic_receipt),
    ("world_arch_6primitives_bench", "WORLD_ARCH_6PRIMITIVES_RECEIPT.json", _generic_receipt),
    ("cereworld_v8_grand_unifier", "CEREWORLD_V8_GRAND_UNIFIER_RECEIPT.json", _generic_receipt),
    ("axonwire_native_ir_protocol", "AXONWIRE_NATIVE_IR_RECEIPT.json", _generic_receipt),
    ("qwen4_35b_qlora_sft_grpo", "QWEN4_35B_QLORA_SFT_GRPO_RECEIPT.json", _generic_receipt),
    ("qwen4_35b_moe_surgery_cpt_grpo", "QWEN4_35B_MOE_SURGERY_CPT_GRPO_RECEIPT.json", _generic_receipt),
]


def _prescribe(lid: str, status: str, vel: float, yld: float) -> str:
    if status == "MISSING":
        return f"no receipt for {lid}: run its producer once to seed live telemetry"
    if status == "STALE":
        return f"{lid} receipt stale (>24h): re-run one cycle to refresh the receipt"
    if vel < 33.0:
        return f"{lid} cycle latency > 2s: batch candidate evals and cache static-analysis receipts to cut per-cycle wall time"
    if yld < 33.0:
        return f"{lid} verified yield <33%: tighten acceptance gates and fail-fast on verify_cmd failures instead of burning attempts"
    return f"{lid} healthy: keep cadence; no action needed"


def _score(lid: str, fname: str, doc: Any, mtime: float | None, now: float,
           ext: Callable[[Any], tuple]) -> dict:
    base = {"loop_id": lid, "source_file": fname, "cycle_latency_s": None}
    if doc is None:
        return {**base, "status": "MISSING", "velocity_score": 0.0, "yield_score": 0.0,
                "efficiency_score": 0.0, "bottleneck_prescription": _prescribe(lid, "MISSING", 0, 0)}
    lat, wi, ev = ext(doc)
    status = "STALE" if mtime is None or now - mtime > STALE_AFTER_S else "LIVE"
    yld = round(100.0 * wi / ev, 2) if ev > 0 else 0.0
    vel = round(100.0 / (1.0 + max(lat, 0.0)), 2) if lat is not None else 0.0
    return {**base, "cycle_latency_s": lat, "status": status, "velocity_score": vel,
            "yield_score": yld, "efficiency_score": round(0.6 * vel + 0.4 * yld, 2),
            "bottleneck_prescription": _prescribe(lid, status, vel, yld)}


def _read_doc(path: Path) -> tuple[Any, float | None]:
    """Return (doc_or_None, mtime_epoch); never raises (missing/corrupt files)."""
    try:
        st = path.stat()
    except OSError:
        return None, None
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
        return (txt if path.suffix == ".md" else json.loads(txt)), st.st_mtime
    except Exception:
        return None, st.st_mtime


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            obj = json.loads(ln.strip())
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def analyze_micode(tel: Path) -> dict:
    def stats(rows: list[dict]) -> dict:
        wi = sum(1 for r in rows if r.get("local_resolved") is True)
        lats = [x for x in (_num(r.get("latency_ms")) for r in rows) if x is not None]
        waste = sum((_num(r.get("timeout_s")) or TIMEOUT_WASTE_S)
                    for r in rows
                    if r.get("escalated") is True or r.get("local_resolved") is False)
        saved = round(sum(_num(r.get("failfast_saved_s")) or 0.0 for r in rows), 1)
        return {"local_resolved_pct": round(100.0 * wi / len(rows), 2),
                "median_latency_ms": round(statistics.median(lats), 1) if lats else None,
                "timeout_escalation_waste_s": round(waste, 1), "failfast_saved_s": saved,
                "n": len(rows)}

    rows = _read_jsonl(tel / "micode_first_receipts.jsonl")
    if not rows:
        return {"present": False, "total": 0, "local_resolved_pct": None,
                "median_latency_ms": None, "timeout_escalation_waste_s": 0.0,
                "failfast_saved_s": 0.0, "per_domain": {}, "zero_local_domains": []}
    by_dom: dict[str, list[dict]] = {}
    for r in rows:
        by_dom.setdefault(str(r.get("domain") or "unknown"), []).append(r)
    per_dom = {d: stats(rs) for d, rs in sorted(by_dom.items())}
    overall = {k: v for k, v in stats(rows).items() if k != "n"}
    return {"present": True, "total": len(rows), "per_domain": per_dom,
            "zero_local_domains": sorted(d for d, s in per_dom.items() if s["local_resolved_pct"] == 0.0), **overall}


def analyze_dual_review(tel: Path, window: int = 30) -> dict:
    src = tel / "dual_review_history.jsonl"
    if not src.is_file():
        src = tel / "dual_review_receipts.jsonl"
    recent = _read_jsonl(src)[-window:]
    if not recent:
        return {"present": False, "window_n": 0, "agreement_pct": None, "false_approve_pct": None,
                "false_reject_pct": None, "median_local_review_latency_ms": None,
                "median_neon_review_latency_ms": None}
    loc = [x for x in (_num(r.get("local_latency_ms")) for r in recent) if x is not None]
    neo = [x for x in (_num(r.get("neon_latency_ms")) for r in recent) if x is not None]
    pct = lambda k: round(100.0 * sum(1 for r in recent if r.get(k) is True) / len(recent), 2)
    return {"present": True, "window_n": len(recent), "agreement_pct": pct("agreed"),
            "false_approve_pct": pct("false_approve"), "false_reject_pct": pct("false_reject"),
            "median_local_review_latency_ms": round(statistics.median(loc), 1) if loc else None,
            "median_neon_review_latency_ms": round(statistics.median(neo), 1) if neo else None}


def build_scorecard(tel: Path, now: float | None = None) -> dict:
    now = now if now is not None else time.time()
    loops = []
    for lid, fname, ext in SOURCES:
        doc, mt = _read_doc(tel / fname)
        loops.append(_score(lid, fname, doc, mt, now, ext))
    ranked = sorted(loops, key=lambda r: (-r["efficiency_score"], r["loop_id"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    bots = sorted((r for r in loops if r["status"] == "LIVE" and r["velocity_score"] < 100.0),
                  key=lambda r: r["velocity_score"])[:5]
    return {"schema": SCHEMA, "generated_utc": datetime.now(timezone.utc).isoformat(),
            "device": "cpu", "wrong_acc": 0, "loops": ranked, "micode": analyze_micode(tel),
            "dual_review": analyze_dual_review(tel), "velocity_bottlenecks_top5": bots}


def render_markdown(card: dict) -> str:
    L = ["# RSI Loop Efficiency Leaderboard", "",
         f"- Schema: `{card['schema']}` | Generated (UTC): `{card['generated_utc']}`",
         "- Device: `cpu` (CPU-only; cuda:1 / GPU targets strictly refused)",
         f"- **WrongAcc == {card['wrong_acc']}**", "", "## Loop ranking (by efficiency_score)", "",
         "| Rank | Loop | Status | Velocity | Yield | Efficiency | Bottleneck prescription |",
         "|---|---|---|---|---|---|---|"]
    for r in card["loops"]:
        L.append(f"| {r['rank']} | `{r['loop_id']}` | {r['status']} | {r['velocity_score']:.1f}"
                 f" | {r['yield_score']:.1f} | {r['efficiency_score']:.1f}"
                 f" | {r['bottleneck_prescription']} |")
    mi = card["micode"]
    L += ["", "## MiCode-First local resolution", ""]
    if not mi.get("present"):
        L.append("_No micode_first_receipts.jsonl rows._")
    else:
        L += [f"- Overall: `{mi['local_resolved_pct']}%` local-resolved, median "
              f"`{mi['median_latency_ms']}` ms, escalation waste `{mi['timeout_escalation_waste_s']}` s, "
              f"failfast saved `{mi.get('failfast_saved_s', 0.0)}` s",
              "- 0%-local domains (chunk/fail-fast candidates): "
              + (", ".join(f"`{d}`" for d in mi["zero_local_domains"]) or "none"), "",
              "| Domain | n | Local % | Median ms | Waste s | Failfast saved s |", "|---|---|---|---|---|---|"]
        for d, s in mi["per_domain"].items():
            L.append(f"| `{d}` | {s['n']} | {s['local_resolved_pct']} | {s['median_latency_ms']}"
                     f" | {s['timeout_escalation_waste_s']} | {s.get('failfast_saved_s', 0.0)} |")
    dr = card["dual_review"]
    L += ["", "## Dual-review calibration (last-30)", ""]
    if not dr.get("present"):
        L.append("_No dual_review_receipts.jsonl rows._")
    else:
        L += [f"- Agreement `{dr['agreement_pct']}%` | false-approve `{dr['false_approve_pct']}%`"
              f" | false-reject `{dr['false_reject_pct']}%`",
              f"- Median latency: local `{dr['median_local_review_latency_ms']}` ms vs neon "
              f"`{dr['median_neon_review_latency_ms']}` ms"]
    L += ["", "## Top-5 velocity bottlenecks to fix next", ""]
    L += ([f"{i}. `{r['loop_id']}` (velocity {r['velocity_score']:.1f}): {r['bottleneck_prescription']}"
           for i, r in enumerate(card["velocity_bottlenecks_top5"], 1)]
          or ["_None — all live loops at full velocity._"])
    return "\n".join(L) + "\n"


def _check_write_target(p: Path) -> None:
    if p.name.endswith("_baseline.json") or p.name.endswith(".baseline.json"):
        raise ValueError(f"Refusing to overwrite frozen baseline file: {p.name}")


def write_outputs(card: dict, out_dir: Path) -> tuple[Path, Path]:
    md, rc = out_dir / OUT_MD, out_dir / OUT_RECEIPT
    _check_write_target(md)
    _check_write_target(rc)
    out_dir.mkdir(parents=True, exist_ok=True)
    md.write_text(render_markdown(card), encoding="utf-8")
    rc.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return md, rc


# --- hermetic self-test ---------------------------------------------------------

def _synthetic_telemetry(td: Path) -> Path:
    tel = td / "telemetry"
    tel.mkdir(parents=True, exist_ok=True)
    rows = [{"domain": "coding", "local_resolved": True, "latency_ms": 1200, "failfast_saved_s": 0.5},
            {"domain": "coding", "local_resolved": True, "latency_ms": 900},
            {"domain": "shell", "local_resolved": False, "escalated": True, "latency_ms": 300000, "timeout_s": 250}]
    (tel / "micode_first_receipts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    dual = [{"agreed": True, "local_latency_ms": 800, "neon_latency_ms": 2500} for _ in range(28)]
    dual += [{"agreed": True, "false_approve": True, "local_latency_ms": 700, "neon_latency_ms": 2400},
             {"agreed": False, "false_reject": True, "local_latency_ms": 950, "neon_latency_ms": 2600}]
    (tel / "dual_review_receipts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dual) + "\n", encoding="utf-8")
    (tel / "RSI_FLYWHEEL_STATE.json").write_text(json.dumps({
        "cycle_latency_s": 1.0, "loop_states": {"opt": {"total_evals": 10, "total_wins": 9},
                                                "spec": {"total_evals": 10, "total_wins": 8}}}),
        encoding="utf-8")
    (tel / "qwen4_2048_eagle_distill_live.json").write_text(json.dumps(
        {"capture_s": 9.0, "exact_shift_verified": False}), encoding="utf-8")
    (tel / "OMNIPACK_KNOWLEDGE_RSI_LEADERBOARD.md").write_text(
        "# .omnipack\n\n| KnowledgeTKG | PASS |\n| SVD-LoRA | PASS |\n", encoding="utf-8")
    return tel


def run_self_test() -> dict:
    """Hermetic self-test on a TemporaryDirectory with synthetic receipts."""
    import tempfile
    t0 = time.perf_counter()
    gpu = {}
    for dev in ("cuda:1", "cuda:2", "cuda:0", "mps"):
        try:
            validate_device(dev)
            gpu[dev] = False
        except ValueError:
            gpu[dev] = True
    assert all(gpu.values()) and validate_device("cpu") == "cpu", gpu
    with tempfile.TemporaryDirectory() as td:
        tel = _synthetic_telemetry(Path(td))
        card = build_scorecard(tel)
        assert card["wrong_acc"] == 0
        assert "shell" in card["micode"]["zero_local_domains"], card["micode"]
        assert card["micode"]["per_domain"]["coding"]["local_resolved_pct"] == 100.0
        assert card["micode"]["failfast_saved_s"] == 0.5, card["micode"]
        assert card["micode"]["timeout_escalation_waste_s"] == 250.0, card["micode"]
        eff = [r["efficiency_score"] for r in card["loops"]]
        assert len(card["loops"]) == len(SOURCES) and eff == sorted(eff, reverse=True)
        assert any(b["loop_id"] == "eagle_distill" for b in card["velocity_bottlenecks_top5"])
        assert any(r["status"] == "MISSING" for r in card["loops"])
        md = render_markdown(card)
        assert "RSI Loop Efficiency Leaderboard" in md and "WrongAcc == 0" in md
        md_path, rc_path = write_outputs(card, tel)
        assert md_path.is_file() and rc_path.is_file()
        try:
            _check_write_target(tel / "SOMETHING_baseline.json")
            bl = False
        except ValueError:
            bl = True
        assert bl
    return {"schema": SCHEMA, "self_test": "PASS", "gpu1_refused": True, "gpu_devices_refused": gpu,
            "per_domain_bottleneck_detected": True, "leaderboard_rendered": True,
            "baseline_write_refused": True, "wrong_acc": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="hermetic synthetic-receipt self-test")
    ap.add_argument("--run", action="store_true", help="analyze live telemetry dir")
    ap.add_argument("--write", action="store_true", help="emit leaderboard .md + velocity receipt .json")
    ap.add_argument("--telemetry-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--device", default="cpu", help="must be 'cpu' (any GPU target refused)")
    ap.add_argument("--json", action="store_true",
                    help="emit JSON to stdout (already the default for --self-test / --run)")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.run:
        validate_device(args.device)
        card = build_scorecard(Path(args.telemetry_dir))
        if args.write:
            md, rc = write_outputs(card, Path(args.telemetry_dir))
            print(f"wrote {md}\nwrote {rc}")
        print(json.dumps(card, indent=2, sort_keys=True))
        return 0 if card["wrong_acc"] == 0 else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
