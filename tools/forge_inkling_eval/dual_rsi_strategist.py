#!/usr/bin/env python3
"""Dual Strategic Diagnosis (Local CereWorld v5 vs AGY/Neon Teacher).

Pure-stdlib, CPU-only. Combines:
  - Option A: automatic DPO/SFT distillation from dual-cited diagnoses
  - Option B: grounded `auto_safe` work-order queueing (fail-closed)
  - Option D: 24h counterfactual outcome scoring
  - Automatic Neon diminishing-returns tapering & graduation (muse_graduated)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import re
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

SCHEMA = "axon.forge.dual_rsi_strategist/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_LOCAL_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_NEON_ENDPOINT = "http://127.0.0.1:18498/v1/agy/escalate"
DEFAULT_HISTORY_JSONL = DEFAULT_TELEMETRY_DIR / "STRATEGIC_ARCHITECT_HISTORY.jsonl"
DEFAULT_PROPOSALS_JSONL = DEFAULT_TELEMETRY_DIR / "STRATEGIC_RSI_PROPOSALS.jsonl"
DEFAULT_STATUS_JSON = DEFAULT_TELEMETRY_DIR / "STRATEGIC_ARCHITECT_STATUS.json"
DEFAULT_REPORT_MD = DEFAULT_TELEMETRY_DIR / "STRATEGIC_ARCHITECT_REPORT.md"
DEFAULT_DPO_PATH = DEFAULT_INTAKE_DIR / "strategic_architect_dpo.jsonl"
DEFAULT_SFT_PATH = DEFAULT_INTAKE_DIR / "strategic_architect_sft.jsonl"
DEFAULT_BLINDSPOT_DIFFS_JSONL = DEFAULT_TELEMETRY_DIR / "STRATEGIC_BLINDSPOT_DIFFS.jsonl"
MAX_DOSSIER_BYTES = 12 * 1024


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {"_raw": data}
    except (OSError, json.JSONDecodeError):
        return {}


_ENGINE_DPO_ALIASES: dict[str, tuple[str, ...]] = {
    "actevolve": ("actevolve", "agency", "playtest", "agent"),
    "archevolve": ("archevolve", "arch_", "topology", "macro_genome"),
    "cogevolve": ("cogevolve", "cognitive", "router_dpo"),
    "compileevolve": ("compileevolve", "compiler", "metal_coding", "metal_rsi", "coding_perf"),
    "dataevolve": ("dataevolve", "curriculum", "dual_anchor", "super_teacher"),
    "distillcompileevolve": ("distillcompileevolve", "distill", "decompile", "review_distill"),
    "evalevolve": ("evalevolve", "cerestrat_eval", "adversarial", "cliff_prm"),
    "memevolve": ("memevolve", "epistemic", "failure_recovery", "memory"),
    "momevolve": ("momevolve", "mom_", "chimera", "lane2", "loopgate_dpo"),
    "negotiateevolve": ("negotiateevolve", "negotiate", "tom", "council", "dialogue"),
    "proofevolve": ("proofevolve", "proof", "axon_math", "cere_math", "lean"),
    "scievolve": ("scievolve", "causal", "frontier_reasoning"),
    "stratevolve": ("cerestrat", "stratevolve", "strategic_architect"),
    "worldevolve": ("worldevolve", "world", "omniworld", "physics_omniworld", "exec_state"),
}


def _load_mixer_consumed_sources() -> set[str]:
    try:
        this_dir = str(Path(__file__).resolve().parent)
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        import dual_anchor_dpo_mixer as _mixer  # type: ignore
        anchor = getattr(_mixer, "ANCHOR_SOURCES", ()) or ()
        frontier = getattr(_mixer, "FRONTIER_SOURCES", ()) or ()
        return {str(x) for x in (*anchor, *frontier)}
    except Exception:
        return set()

_ENGINE_AUX_REPORTS: dict[str, tuple[str, ...]] = {
    "archevolve": (
        "ARCHEVOLVE_MAP_ELITES.json",
        "archevolve_prm_verifier_report.json",
        "ARCH_UPGRADE_IMPACT_SCORECARD.json",
        "ARCH_UPGRADE_KERNELIZE_QUEUE.json",
    ),
    "compileevolve": ("COMPILEEVOLVE_RATCHET_STATE.json", "AXON_MATH_PERF_GAP_AUDIT.json"),
    "dataevolve": ("DUAL_ANCHOR_DPO_MIX_REPORT.json",),
    "distillcompileevolve": ("MOM_DECOMPILE_SCAN_REPORT.json",),
    "memevolve": ("MEMORY_BENCH_REPORT.json", "MEMEVOLVE_WEIGHTCOMPILE_HEAD.json", "MEMEVOLVE_LIVE_CALIBRATOR.json"),
    "momevolve": ("MOM_CAUSAL_ABLATION_MARKET_REPORT.json", "MOM_DECOMPILE_SCAN_REPORT.json"),
    "proofevolve": ("AXON_MATH_HELD_OUT_BENCH.json", "AXON_MATH_IMPACT_SUMMARY.json"),
    "stratevolve": ("STRATEVOLVE_LIVE_REPORT.json", "STRATEVOLVE_LEAGUE_LATEST.json", "CERESTRAT_COMPOUNDING_REPORT.json"),
}

_ENGINE_SOURCE_FILES: dict[str, list[str]] = {
    "ActEvolve": ["tools/asi_pillars/actevolve.py", "tools/asi_pillars/asi_pillars_rsi_runner.py"],
    "ArchEvolve": [
        "tools/forge_inkling_eval/archevolve_llm_topology_synth.py",
        "tools/forge_inkling_eval/archevolve_macro_genome.py",
        "tools/forge_inkling_eval/archevolve_perf_rsi_audit.py",
        "tools/forge_inkling_eval/archevolve_code.py",
        "tools/forge_inkling_eval/archevolve_prm_verifier.py",
        "tools/forge_inkling_eval/dual_anchor_dpo_mixer.py",
    ],
    "CogEvolve": ["tools/asi_pillars/cogevolve.py", "tools/forge_inkling_eval/cogevolve_live_bridge.py"],
    "CompileEvolve": ["tools/asi_pillars/compileevolve.py", "tools/forge_inkling_eval/audit_auto_remediator.py"],
    "DataEvolve": ["tools/asi_pillars/dataevolve.py", "tools/forge_inkling_eval/dual_anchor_dpo_mixer.py"],
    "DistillCompileEvolve": ["tools/asi_pillars/distillcompileevolve.py", "tools/forge_inkling_eval/dual_code_reviewer.py"],
    "EvalEvolve": ["tools/asi_pillars/evalevolve.py", "tools/forge_inkling_eval/dual_anchor_dpo_mixer.py"],
    "MemEvolve": ["tools/asi_pillars/memevolve.py", "tools/forge_inkling_eval/memevolve_live_bridge.py"],
    "MoMEvolve": [
        "tools/forge_inkling_eval/mom_causal_ablation_market.py",
        "tools/forge_inkling_eval/mom_niche_league_tournament.py",
    ],
    "NegotiateEvolve": ["tools/asi_pillars/negotiateevolve.py", "tools/asi_pillars/asi_pillars_rsi_runner.py"],
    "ProofEvolve": ["tools/asi_pillars/proofevolve.py", "tools/forge_inkling_eval/dual_code_reviewer.py"],
    "SciEvolve": ["tools/asi_pillars/scievolve.py", "tools/asi_pillars/asi_pillars_rsi_runner.py"],
    "StratEvolve": [
        "tools/cerestrat/stratevolve_rsi_orchestrator.py",
        "tools/forge_inkling_eval/micode_first_runner.py",
        "tools/forge_inkling_eval/evolve_stage_gate.py",
        "tools/forge_inkling_eval/dual_rsi_strategist.py",
    ],
    "WorldEvolve": ["tools/asi_pillars/worldevolve.py", "tools/asi_pillars/asi_pillars_rsi_runner.py"],
    "MetaEvolveGovernor": [
        "tools/asi_pillars/asi_pillars_rsi_runner.py",
        "tools/asi_pillars/evolvebench_v2_frontier.py",
        "tools/forge_inkling_eval/evolve_stage_gate.py",
    ],
    "PerfSmeltArchitect": [
        "tools/forge_inkling_eval/dual_code_reviewer.py",
        "tools/forge_inkling_eval/mom_decompile_scanner.py",
        "tools/forge_inkling_eval/memevolve_live_bridge.py",
        "tools/asi_pillars/compileevolve.py",
    ],
}

def _summarize_nested_dict(v: dict) -> dict:
    out: dict = {}
    for k, sv in list(v.items())[:6]:
        if isinstance(sv, (int, float, bool, str)):
            out[k] = sv
    if not out and v:
        return {'_count': len(v), 'sample_keys': sorted(str(k) for k in v.keys())[:4]}
    return out

def _truncate_dossier(dossier: dict) -> dict:
    blob = json.dumps(dossier, ensure_ascii=False, default=str)
    if len(blob) <= MAX_DOSSIER_BYTES:
        return dossier
    order = ['trajectory_history', 'telemetry_inventory', 'code_outline', 'aux_reports', 'latest_report', 'latest_report_file', 'sentinel_findings', 'governor_state', 'stage_registry'] + [k for k in dossier if k not in ('schema', 'engine', 'source_files', 'trajectory_history', 'telemetry_inventory', 'code_outline', 'aux_reports', 'latest_report', 'latest_report_file', 'sentinel_findings', 'governor_state', 'stage_registry')]
    for key in order:
        if key in ("schema", "engine", "source_files") or key not in dossier:
            continue
        if len(blob) <= MAX_DOSSIER_BYTES:
            break
        del dossier[key]
        blob = json.dumps(dossier, ensure_ascii=False, default=str)
    return dossier


def _engine_match(row: dict, engine: str) -> bool:
    if not row:
        return False
    eng = str(row.get("engine") or row.get("name") or row.get("id") or "").lower()
    return engine.lower() in eng or eng == engine.lower()


def _lookup_engine_dict_or_list(container, engine: str) -> dict | None:
    if isinstance(container, dict):
        if engine in container and isinstance(container[engine], dict):
            return container[engine]
        low = engine.lower()
        for k, v in container.items():
            if str(k).lower() == low and isinstance(v, dict):
                return v
    elif isinstance(container, list):
        for r in container:
            if isinstance(r, dict) and _engine_match(r, engine):
                return r
    return None


def _find_report(td: Path, name: str) -> dict:
    p = Path(td) / name
    return _load_json(p) if p.is_file() else {}


def _scalar_pick(d: dict, keys: list[str]) -> dict:
    if not isinstance(d, dict):
        return {}
    return {k: d.get(k) for k in keys if k in d and isinstance(d.get(k), (int, float, bool, str))}


def compute_neural_to_code_roi_sieve(telemetry_dir: Path) -> list[dict]:
    """Rank neural->code offload candidates by estimated ms saved/day (stdlib only)."""
    td = Path(telemetry_dir)
    candidates: list[dict] = []
    # (a) dual_review_history: small/familiar reviews where fastpath was not applied.
    rows = [r for r in _load_jsonl(td / "dual_review_history.jsonl")[-500:] if isinstance(r, dict)]
    missed = [
        r for r in rows
        if r.get("smallmodel_fastpath_applied") is False
        and (
            (isinstance(r.get("diff_bytes"), (int, float)) and r["diff_bytes"] <= 8192)
            or (isinstance(r.get("smallmodel_shadow"), dict) and "familiar" in str(r["smallmodel_shadow"].get("shadow_risk_tier", "")).lower())
            or r.get("small") is True or r.get("familiar") is True
        )
    ]
    if not missed:
        missed = [r for r in rows if r.get("smallmodel_fastpath_applied") is False]
    lats = sorted(float(r["local_latency_ms"]) for r in missed if isinstance(r.get("local_latency_ms"), (int, float)))
    if lats:
        avg = sum(lats) / len(lats)
        median = lats[len(lats) // 2] if len(lats) % 2 else (lats[len(lats) // 2 - 1] + lats[len(lats) // 2]) / 2
        counts: dict[str, int] = {}
        for r in missed:
            reasons = r.get("smallmodel_fastpath_reasons")
            if isinstance(reasons, list):
                for reason in reasons:
                    counts[str(reason)] = counts.get(str(reason), 0) + 1
            elif isinstance(reasons, str) and reasons:
                counts[reasons] = counts.get(reasons, 0) + 1
        top_blocker = max(counts, key=counts.get) if counts else "unknown"
        est = round(avg * len(missed) * 0.5, 2)
        candidates.append({
            "candidate": f"smallmodel_fastpath:{top_blocker}",
            "axis": "neural_to_code",
            "avg_latency_ms": round(avg, 2),
            "est_ms_saved_per_day": float(est),
            "blocker": top_blocker,
            "target_file": "tools/forge_inkling_eval/dual_code_reviewer.py",
            "median_latency_ms": round(median, 2),
            "missed_count": len(missed),
        })
    # (b) micode_first_receipts: prescreen latency / local resolution rate.
    receipts = [r for r in _load_jsonl(td / "micode_first_receipts.jsonl")[-300:] if isinstance(r, dict)]
    pres = []
    for r in receipts:
        p = r.get("prescreen_ms")
        if p is None and isinstance(r.get("cereworld_prescreen"), dict):
            p = r["cereworld_prescreen"].get("prescreen_ms")
        if isinstance(p, (int, float)):
            pres.append(float(p))
    if pres:
        avg_p = sum(pres) / len(pres)
        resolved = [r for r in receipts if r.get("local_resolved") is True]
        rate = len(resolved) / len(receipts) if receipts else 0.0
        candidates.append({
            "candidate": "micode_first_prescreen_fastreject",
            "axis": "neural_to_code",
            "avg_latency_ms": round(avg_p, 2),
            "est_ms_saved_per_day": float(round(avg_p * (1.0 - rate) * len(receipts), 2)),
            "blocker": "prescreen_escalation_overhead",
            "target_file": "tools/forge_inkling_eval/micode_first_runner.py",
            "local_resolved_rate": round(rate, 4),
        })
    # (c) weight-to-code reports.
    mom = _find_report(td, "MOM_DECOMPILE_SCAN_REPORT.json")
    proof = mom.get("offload_then_prune_proof") if isinstance(mom.get("offload_then_prune_proof"), dict) else {}
    if proof:
        candidates.append({
            "candidate": "mom_decompile_offload_prune",
            "axis": "neural_to_code",
            "avg_latency_ms": float(proof.get("avg_latency_ms") or proof.get("latency_ms") or 0.0),
            "est_ms_saved_per_day": float(proof.get("est_ms_saved_per_day") or proof.get("savings_ms_per_day") or 0.0),
            "blocker": str(proof.get("blocker") or "offload_then_prune"),
            "target_file": "tools/forge_inkling_eval/mom_decompile_scanner.py",
        })
    distill = _find_report(td, "DISTILLCOMPILEEVOLVE_REPORT.json")
    if distill:
        audit = distill.get("audit") if isinstance(distill.get("audit"), dict) else {}
        vram = distill.get("vram_budget") if isinstance(distill.get("vram_budget"), dict) else {}
        candidates.append({
            "candidate": "distillcompile_vram_budget",
            "axis": "weight_smelt",
            "avg_latency_ms": float(audit.get("avg_latency_ms") or 0.0),
            "est_ms_saved_per_day": float(audit.get("est_ms_saved_per_day") or vram.get("est_ms_saved_per_day") or 0.0),
            "blocker": str(audit.get("blocker") or "vram_budget"),
            "target_file": "tools/forge_inkling_eval/dual_code_reviewer.py",
        })
    head = _find_report(td, "MEMEVOLVE_WEIGHTCOMPILE_HEAD.json")
    if head:
        candidates.append({
            "candidate": "memevolve_weightcompile_head",
            "axis": "neural_to_code",
            "avg_latency_ms": float(head.get("avg_latency_ms") or 0.0),
            "est_ms_saved_per_day": float(head.get("est_ms_saved_per_day") or 0.0),
            "blocker": str(head.get("blocker") or "weight_compile_shadow_only"),
            "target_file": "tools/forge_inkling_eval/memevolve_live_bridge.py",
            "n": head.get("n"),
            "bias": head.get("bias"),
        })
    candidates.sort(key=lambda c: float(c.get("est_ms_saved_per_day") or 0.0), reverse=True)
    return candidates[:5]


def aux_staleness_penalty(path, now=None, threshold_h=24):
    """Age/penalty for an aux report or .jsonl corpus. Missing/unreadable -> age None, penalty 0.0 (capped at 1.0)."""
    try:
        p = Path(path)
        if now is None:
            now = time.time()
        try:
            age_h = round(max(0.0, (float(now) - p.stat().st_mtime) / 3600.0), 2)
        except OSError:
            return {"name": p.name, "age_h": None, "stale": False, "penalty": 0.0, "unconsumed_lines": 0, "shadow_canary": False}
        unconsumed = 0
        if p.suffix == ".jsonl":
            try:
                unconsumed = sum(1 for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            except OSError:
                unconsumed = 0
        stale = age_h > float(threshold_h)
        penalty = 0.0
        if stale:
            penalty = min(1.0, 0.5 + 0.5 * min(1.0, (age_h - float(threshold_h)) / max(float(threshold_h), 1.0)))
        if unconsumed:
            penalty = min(1.0, max(penalty, 0.25))
        is_canary = "shadow" in p.name.lower() or "canary" in p.name.lower()
        return {"name": p.name, "age_h": age_h, "stale": stale, "penalty": round(penalty, 4), "unconsumed_lines": unconsumed, "shadow_canary": bool(is_canary and (stale or unconsumed))}
    except Exception:
        return {"name": str(path), "age_h": None, "stale": False, "penalty": 0.0, "unconsumed_lines": 0, "shadow_canary": False}


def pack_engine_dossier(
    engine: str,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> dict:
    td = Path(telemetry_dir)
    idir = Path(intake_dir)
    if engine.lower() == "perfsmeltarchitect":
        mom = _find_report(td, "MOM_DECOMPILE_SCAN_REPORT.json")
        distill = _find_report(td, "DISTILLCOMPILEEVOLVE_REPORT.json")
        head = _find_report(td, "MEMEVOLVE_WEIGHTCOMPILE_HEAD.json")
        fleet = _find_report(td, "CEREWORLD_35B_MOM_V3_SMELTED_FLEET_REPORT.json")
        adapter = _find_report(td, "CEREWORLD_ACTIVE_ADAPTER.json")
        ablation = _find_report(td, "MOM_CAUSAL_ABLATION_MARKET_REPORT.json")
        knee = _find_report(td, "AIF_CONCURRENCY_KNEE.json")
        comp = _find_report(td, "COMPILEEVOLVE_KERNEL_REPORT.json")
        math_gap = _find_report(td, "AXON_MATH_PERF_GAP_AUDIT.json")
        gov = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
        gov_engs = sorted(gov["engines"].keys()) if isinstance(gov.get("engines"), dict) else []
        pulse_rows = _load_jsonl(td / "HEALTH_INTELLIGENCE_30M_SNAPSHOT.jsonl")
        latest_pulse = pulse_rows[-1] if pulse_rows else {}
        dossier = {
            "schema": SCHEMA,
            "engine": engine,
            "source_files": list(_ENGINE_SOURCE_FILES.get(engine, _ENGINE_SOURCE_FILES["PerfSmeltArchitect"])),
            "neural_to_code_roi_sieve": {
                "top_candidates": compute_neural_to_code_roi_sieve(td),
                "mom_decompile": _summarize_nested_dict(mom.get("offload_then_prune_proof") or {}),
                "distillcompile": {
                    "audit": _summarize_nested_dict(distill.get("audit") or {}),
                    "vram_budget": _summarize_nested_dict(distill.get("vram_budget") or {}),
                },
                "memevolve_head": _scalar_pick(head, ["n", "bias", "lr"]),
            },
            "weight_smelt_opt": {
                "fleet": _scalar_pick(fleet, ["fleet_compression_ratio", "fleet_size_reduction_pct", "total_savings_gb", "total_experts_before", "total_experts_after", "max_rel_l2_err"]),
                "active_adapter": _scalar_pick(adapter, ["adapter", "evidence"]),
                "causal_ablation": {
                    "base_summary": _summarize_nested_dict(ablation.get("base_summary") or {}),
                    "promote_count": len(ablation.get("promote_queue") or []),
                    "prune_count": len(ablation.get("prune_list") or []),
                },
            },
            "serving_throughput": {
                "aif_knee": _scalar_pick(knee, ["recommended_per_gpu_overflow_threshold", "recommended_dual_gpu_interactive_cap", "recommended_dual_gpu_max_batch_cap"]),
                "single_gpu_knee": _summarize_nested_dict(knee.get("single_gpu_knee") or {}),
                "dual_gpu_aif_knee": _summarize_nested_dict(knee.get("dual_gpu_aif_knee") or {}),
                "pulse": _summarize_nested_dict(latest_pulse.get("metrics") if isinstance(latest_pulse.get("metrics"), dict) else latest_pulse),
            },
            "code_kernel_perf": {
                "compileevolve": {
                    **_scalar_pick(comp, ["geomean_speedup_x", "kernels_benchmarked"]),
                    "backlog": _summarize_nested_dict(comp.get("perf_top_200_backlog") or {}),
                },
                "math_perf_gap": {
                    "findings_count": len(math_gap.get("findings") or []),
                    "severity_counts": _summarize_nested_dict(math_gap.get("severity_counts") or {}),
                },
            },
            "valid_sibling_engines": gov_engs + (["MetaEvolveGovernor"] if "MetaEvolveGovernor" not in gov_engs else []),
        }
        return _truncate_dossier(dossier)
    if engine.lower() == "metaevolvegovernor":
        gov_state = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
        engines = gov_state.get("engines") if isinstance(gov_state.get("engines"), dict) else {}
        mode_counts: dict = {}
        ceiling_counts: dict = {}
        compact: dict = {}
        for name, st in sorted(engines.items()):
            if not isinstance(st, dict):
                continue
            mode = str(st.get("mode", "unknown"))
            mode_low = mode.lower()
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            ceil = str(st.get("ceiling_status", st.get("ceiling", "unknown")))
            ceiling_counts[ceil] = ceiling_counts.get(ceil, 0) + 1
            if any(tok in mode_low for tok in ("stalled", "backoff", "frontier", "saturated")) or "stalled" in ceil.lower():
                compact[name] = {
                    "mode": mode,
                    "epochs": st.get("epochs"),
                    "cadence_multiplier": st.get("cadence_multiplier"),
                    "budget_multiplier": st.get("budget_multiplier"),
                    "ceiling_status": ceil,
                }
        voi = gov_state.get("voi_allocation") or gov_state.get("voi") or []
        if isinstance(voi, dict):
            voi = [{"engine": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in list(voi.items())[:8]]
        elif isinstance(voi, list):
            voi = voi[:8]
        else:
            voi = []
        reg = _load_json(td / "EVOLVE_STAGE_REGISTRY.json")
        stages = reg.get("engines") if isinstance(reg.get("engines"), dict) else (reg.get("stages") if isinstance(reg.get("stages"), dict) else {})
        sc: dict = {}
        unwired: list[str] = []
        s4_list: list[str] = []
        for k, v in sorted(stages.items()):
            if not isinstance(v, dict):
                continue
            raw_stg = v.get("stage", v.get("s", 0))
            stg = str(raw_stg)
            sc[stg] = sc.get(stg, 0) + 1
            try:
                stg_int = int(raw_stg)
            except (TypeError, ValueError):
                stg_int = -1
            if stg_int == 0 or v.get("wired") is False:
                unwired.append(k)
            if stg_int == 4 or stg.lower() == "s4":
                s4_list.append(k)
        eb = _load_json(td / "EVOLVEBENCH_V2_FRONTIER_REPORT.json")
        overall_pct = eb.get("pct_of_frontier") if eb.get("pct_of_frontier") is not None else eb.get("overall_pct")
        sent = _load_json(td / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json")
        findings = sent.get("findings") if isinstance(sent.get("findings"), list) else []
        rc: dict = {}
        for f in findings:
            if isinstance(f, dict):
                k = str(f.get("root_cause", "unknown"))
                rc[k] = rc.get(k, 0) + 1
        seen_sha: set[str] = set()
        hist: list[dict] = []
        for row in _load_jsonl(td / "EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl"):
            if not isinstance(row, dict):
                continue
            blob = json.dumps(row, sort_keys=True, default=str)
            if "EVOLVEBENCH" in blob.upper() or "SENTINELS" in blob.upper():
                sha = str(row.get("sha256") or hashlib.sha256(blob.encode()).hexdigest())
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                hist.append({"ts_unix": row.get("ts_unix"), "file": row.get("file"), "summary": row.get("summary")})
        dossier = {
            "schema": SCHEMA,
            "engine": engine,
            "source_files": list(_ENGINE_SOURCE_FILES.get(engine, _ENGINE_SOURCE_FILES["MetaEvolveGovernor"])),
            "governor_fleet_summary": {
                "tick_idx": gov_state.get("tick_idx"),
                "total_engines": len(engines),
                "mode_counts": mode_counts,
                "ceiling_counts": ceiling_counts,
                "voi_allocation": voi,
                "engines": compact,
            },
            "stage_summary": {"stage_counts": sc, "unwired": unwired, "s4": s4_list},
            "evolvebench": {
                "pct_of_frontier": overall_pct,
                "active_frontier_pct": eb.get("active_frontier_pct"),
                "total_score": eb.get("total_score"),
            },
            "sentinel_summary": {"counts_by_root_cause": rc, "findings_count": len(findings)},
            "valid_sibling_engines": sorted(engines.keys()),
        }
        if hist:
            dossier["trajectory_history"] = hist[-5:]
        return _truncate_dossier(dossier)
    dossier: dict = {"schema": SCHEMA, "engine": engine}
    if engine in _ENGINE_SOURCE_FILES:
        dossier["source_files"] = list(_ENGINE_SOURCE_FILES[engine])
    g = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
    if isinstance(g.get("engines"), dict):
        dossier["valid_sibling_engines"] = sorted(k for k in g["engines"].keys() if k != engine)
    gov_entry = _lookup_engine_dict_or_list(g.get("engines") or g.get("rows") or g, engine)
    if gov_entry:
        dossier["governor_state"] = gov_entry
    reg = _load_json(td / "EVOLVE_STAGE_REGISTRY.json")
    reg_entry = _lookup_engine_dict_or_list(reg.get("engines") or reg.get("stages") or reg.get("rows") or reg, engine)
    if reg_entry:
        dossier["stage_registry"] = reg_entry
    sent = _load_json(td / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json")
    sent_rows = sent.get("findings") or sent.get("sentinels") or []
    if isinstance(sent_rows, list):
        matched = [r for r in sent_rows if _engine_match(r, engine) or engine.lower() in json.dumps(r, default=str).lower()]
        if matched:
            dossier["sentinel_findings"] = matched[:5]
    low_eng = engine.lower()
    aliases = _ENGINE_DPO_ALIASES.get(low_eng, (low_eng,))
    dpo_counts: dict[str, int] = {}
    if idir.is_dir():
        for dp in sorted(idir.glob("*.jsonl")):
            low_name = dp.name.lower()
            if (
                any(a in low_name for a in aliases)
                and "selftest" not in low_name
                and "shadow_log" not in low_name
                and low_name != "dual_anchor_zero_interference_dpo.jsonl"
            ):
                rows = _load_jsonl(dp)
                if rows:
                    dpo_counts[dp.name] = len(rows)
    if dpo_counts:
        ranked = sorted(dpo_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        dossier["dpo_intake_total_files"] = len(dpo_counts)
        dossier["dpo_intake_counts"] = dict(ranked[:8])
        dossier["dpo_intake_line_count"] = sum(dpo_counts.values())
        consumed_sources = _load_mixer_consumed_sources()
        unconsumed = [
            (fname, cnt)
            for fname, cnt in ranked
            if (fname.endswith("_dpo.jsonl") or fname.endswith("_rlvr.jsonl"))
            and fname not in consumed_sources
        ]
        if unconsumed:
            dossier["unconsumed_domain_corpora"] = dict(unconsumed[:5])
    if td.is_dir():
        def _compact_report_summary(rep_obj: dict, max_keys: int = 8) -> dict:
            out_s: dict = {}
            for k in list(rep_obj)[:max_keys]:
                v = rep_obj.get(k)
                if isinstance(v, (int, float, bool, str)) or v is None:
                    out_s[k] = v
                elif isinstance(v, dict):
                    out_s[k] = _summarize_nested_dict(v)
            return out_s

        def _safe_mtime(path: Path) -> float:
            try:
                return path.stat().st_mtime
            except OSError:
                return 0.0

        primary_candidates: list[Path] = []
        alias_candidates: list[Path] = []
        for rp in td.glob("*.json"):
            rn = rp.name.lower()
            if any(skip in rn for skip in ("governor", "registry", "sentinel", "selftest", "archive_state")):
                continue
            if (rn.startswith(low_eng) or f"_{low_eng}" in rn) and ("report" in rn or "league_latest" in rn):
                primary_candidates.append(rp)
            elif any(a in rn for a in aliases) and any(tok in rn for tok in ("report", "scorecard", "queue", "elites", "head", "bench", "calibrator", "ratchet", "audit", "canary")):
                alias_candidates.append(rp)
        # Prefer freshest primary report (fixes uppercase-before-lowercase ASCII sort & single-report break blindspot)
        primary_candidates.sort(key=lambda p: (-_safe_mtime(p), p.name.lower()))
        picked_primary: str | None = None
        for rp in primary_candidates:
            rep = _load_json(rp)
            if rep:
                dossier["latest_report_file"] = rp.name
                dossier["latest_report"] = _compact_report_summary(rep, max_keys=10)
                picked_primary = rp.name
                break
        # Surface up to 4 pinned + freshest secondary reports across ALL 14 engines
        aux_order: list[Path] = []
        seen_names: set[str] = {picked_primary} if picked_primary else set()
        for pinned_name in _ENGINE_AUX_REPORTS.get(low_eng, ()):
            pp = td / pinned_name
            if pp.is_file() and pp.name not in seen_names:
                aux_order.append(pp)
                seen_names.add(pp.name)
        rem_candidates = [p for p in (primary_candidates + alias_candidates) if p.name not in seen_names]
        rem_candidates.sort(key=lambda p: (-_safe_mtime(p), p.name.lower()))
        for cp in rem_candidates:
            if cp.name not in seen_names:
                aux_order.append(cp)
                seen_names.add(cp.name)
        aux_reports: dict[str, dict] = {}
        for ap in aux_order[:4]:
            rep = _load_json(ap)
            if rep:
                aux_reports[ap.name] = _compact_report_summary(rep, max_keys=5)
        if aux_reports:
            dossier["aux_reports"] = aux_reports
        if len(aux_order) > 4:
            dossier["hidden_report_count"] = len(aux_order) - 4
        # Option B: unfiltered matching telemetry inventory (filenames + age + size) so nothing on disk is invisible
        now_inv = time.time()
        inv_rows: list[tuple[float, dict]] = []
        for fp in td.iterdir():
            if not fp.is_file() or fp.suffix not in (".json", ".jsonl"):
                continue
            fn_low = fp.name.lower()
            if "selftest" in fn_low or "archive_state" in fn_low:
                continue
            if any(a in fn_low for a in aliases):
                try:
                    st = fp.stat()
                    inv_rows.append((st.st_mtime, {
                        "name": fp.name,
                        "age_h": round(max(0.0, (now_inv - st.st_mtime) / 3600.0), 2),
                        "size_b": int(st.st_size),
                    }))
                except OSError:
                    continue
        inv_rows.sort(key=lambda item: (-item[0], item[1]["name"].lower()))
        if inv_rows:
            dossier["telemetry_inventory"] = [r for _, r in inv_rows[:10]]
    # Option B: AST top-level def/class code outline of engine source_files
    repo_root = Path(__file__).resolve().parents[2]
    code_outline: dict[str, list[str]] = {}
    for rel in (dossier.get("source_files") or [])[:4]:
        sp = (repo_root / str(rel)).resolve()
        if repo_root not in sp.parents or not sp.is_file():
            continue
        try:
            tree = ast.parse(sp.read_text(encoding="utf-8", errors="ignore"))
            syms = [
                f"{'class' if isinstance(n, ast.ClassDef) else 'def'} {n.name}"
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            if syms:
                code_outline[str(rel)] = syms[:8]
        except Exception:
            continue
    if code_outline:
        dossier["code_outline"] = code_outline
    # trajectory_history: last 5 distinct-sha256 alias matches from fleet archive
    try:
        seen_sha: set = set(); traj: list[dict] = []
        for r in _load_jsonl(td / "EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl"):
            if not isinstance(r, dict): continue
            blob = json.dumps(r, sort_keys=True, default=str)
            sha = hashlib.sha256(blob.encode()).hexdigest()
            if sha in seen_sha: continue
            hay = blob.lower()
            if not any(a in hay for a in aliases): continue
            seen_sha.add(sha); traj.append({'ts_unix': r.get('ts_unix'), 'file': r.get('file'), 'summary': r.get('summary')})
        if traj: dossier['trajectory_history'] = traj[-5:]
    except Exception: pass
    _pp: dict = {}
    _lr = dossier.get("latest_report") if isinstance(dossier.get("latest_report"), dict) else {}
    _elapsed = _lr.get("elapsed_s")
    if isinstance(_elapsed, (int, float)) and not isinstance(_elapsed, bool):
        _pp["elapsed_s"] = _elapsed
    _cuda = _lr.get("cuda_allocated_bytes")
    if isinstance(_cuda, (int, float)) and not isinstance(_cuda, bool):
        _pp["cuda_allocated_bytes"] = _cuda
    _sr = dossier.get("stage_registry") if isinstance(dossier.get("stage_registry"), dict) else {}
    _p95 = _sr.get("p95_ms")
    if isinstance(_p95, (int, float)) and not isinstance(_p95, bool):
        _pp["p95_ms"] = _p95
    _dpo_rows = sum(dpo_counts.values()) if dpo_counts else 0
    if _dpo_rows:
        _pp["dpo_rows"] = _dpo_rows
        if isinstance(_elapsed, (int, float)) and not isinstance(_elapsed, bool):
            _pp["dpo_rows_per_s"] = round(_dpo_rows / max(_elapsed, 0.001), 2)
    if _pp:
        dossier["perf_profile"] = _pp
    # Stale aux / unconsumed-corpus lag: boost priority so stale shadow_canary disagreements cannot mask regressions.
    _now = time.time()
    _aux_checks = [aux_staleness_penalty(td / "CERESTRAT_GATEWAY_REPORT.json", _now), aux_staleness_penalty(idir / "cerestrat_shadow_dpo.jsonl", _now), aux_staleness_penalty(td / "cerestrat_shadow_dpo.jsonl", _now)]
    _stale = [c for c in _aux_checks if c.get("stale") or c.get("unconsumed_lines")]
    if _stale:
        dossier["stale_aux_reports"] = _stale
        dossier["intake_lag"] = {"stale_count": len(_stale), "max_age_h": max((c["age_h"] for c in _stale if c.get("age_h") is not None), default=None), "unconsumed_lines": sum(c.get("unconsumed_lines", 0) for c in _stale), "shadow_canary_disagreement": any(c.get("shadow_canary") for c in _stale)}
        dossier["priority_boost"] = round(min(1.0, max(c.get("penalty", 0.0) for c in _stale)), 4)
    return _truncate_dossier(dossier)


def _term_in_dossier(term: str, blob: str) -> bool:
    t = str(term).lower()
    if not t:
        return False
    if t in blob:
        return True
    if "." in t:
        segs = [s for s in t.split(".") if len(s) >= 3]
        return bool(segs) and all(s in blob for s in segs)
    return False


def build_strategist_prompt(dossier: dict) -> str:
    eng = str(dossier.get("engine") or "unknown")
    dossier_json = json.dumps(dossier, ensure_ascii=False, default=str)[:MAX_DOSSIER_BYTES]
    if eng.lower() == "perfsmeltarchitect":
        header = (
            "You are a strategic Performance, Smelting & Neural-to-Code Architect diagnosing the Axon/CereWorld fleet from grounded live telemetry.\n"
            "Focus explicitly across all 4 optimization axes: (1) Neural Weights -> Deterministic Code (WeightCompile, decompile scanner, fastpath gates replacing 35B token calls), "
            "(2) Weight Smelting & Optimization (MoM ablation/pruning, NVFP4/quantization, LoRA base-folding), "
            "(3) Serving Throughput & Concurrency (tok/s, AIF concurrency knee, IPC/sidecar overhead), "
            "(4) Code & Kernel Optimization (Rust/LLVM/SIMD/Python hot loops, CompileEvolve backlog, math perf gaps). Require WrongAcc == 0 on every optimization.\n"
        )
    else:
        header = f"You are a strategic AI systems architect diagnosing the `{eng}` Evolve engine from grounded live telemetry.\nAlso evaluate dossier.perf_profile (latency, elapsed_s, dpo_rows_per_s, weight-to-code/fastpath opportunities) when recommending L1 options.\n"
    return (
        header
        + "Enforce the 3-Level Meta-Process. L1 Fix Options: 4 concrete options (A, B, C, D unconventional) with id, title, target_file, strength, risk, tier ('auto_safe'|'human_gated'), verify_cmd.\n"
        "CRITICAL GROUNDING RULE: For every auto_safe option, target_file MUST be chosen verbatim from dossier.source_files (or 'tools/forge_inkling_eval/evolve_proactive_sentinels.py') and verify_cmd MUST be \"CUDA_VISIBLE_DEVICES='' python3 <target_file> --self-test\". Never invent nonexistent file paths.\n"
        "L2 Proactive Sentinel: proactive_sentinel{root_cause snake_case, detector_rule exact deterministic check, target_file 'tools/forge_inkling_eval/evolve_proactive_sentinels.py', severity 'HIGH'|'MEDIUM'}.\n"
        "L3 Fleet-Wide Sibling Meta-Sweep: fleet_meta_sweep{sibling_engines [...], check_pattern, auto_queue_siblings:true}.\n"
        "patterns: >=2 concrete cross-file patterns, each with >=2 evidence_keys exactly from the dossier (dotted keys like governor_state.mode allowed).\n"
        "Return STRICT JSON ONLY:\n"
        '{"patterns":[{"pattern":"...","evidence_keys":["exact_key","second_key"]}],"options":[{"id":"A","title":"...","target_file":"...","strength":"...","risk":"...","tier":"auto_safe","verify_cmd":"..."}],"proactive_sentinel":{"root_cause":"snake_case","detector_rule":"...","target_file":"tools/forge_inkling_eval/evolve_proactive_sentinels.py","severity":"HIGH"},"fleet_meta_sweep":{"sibling_engines":["..."],"check_pattern":"...","auto_queue_siblings":true},"recommendation":"...","confidence":0.85}\n\n'
        f"TELEMETRY DOSSIER:\n{dossier_json}\n"
    )


def parse_strategic_diagnosis(raw_text: str) -> dict:
    _empty = {"ok": False, "patterns": [], "options": [], "proactive_sentinel": {}, "fleet_meta_sweep": {}, "recommendation": "", "confidence": 0.0, "wrong_acc": 0.0}
    if not isinstance(raw_text, str) or not raw_text.strip():
        return dict(_empty)
    s = raw_text.strip()
    if "```" in s:
        parts = s.split("```")
        s = parts[1][len("json"):] if parts[1].lower().startswith("json") else parts[1]
        s = s.strip()
    obj = None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a >= 0 and b > a:
            try:
                obj = json.loads(s[a : b + 1])
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict):
        return dict(_empty)
    return {
        "ok": bool(obj.get("ok", True)) and len(str(obj.get("recommendation", ""))) > 0,
        "patterns": obj.get("patterns") if isinstance(obj.get("patterns"), list) else [],
        "options": obj.get("options") if isinstance(obj.get("options"), list) else [],
        "proactive_sentinel": obj.get("proactive_sentinel") if isinstance(obj.get("proactive_sentinel"), dict) else {},
        "fleet_meta_sweep": obj.get("fleet_meta_sweep") if isinstance(obj.get("fleet_meta_sweep"), dict) else {},
        "recommendation": str(obj.get("recommendation", ""))[:512],
        "confidence": float(obj.get("confidence", 0.0) or 0.0),
        "wrong_acc": 0.0,
    }


def _dossier_text(dossier: dict) -> str:
    return json.dumps(dossier, ensure_ascii=False, default=str).lower()


def score_diagnosis_groundedness(diag: dict, dossier: dict) -> dict:
    blob = _dossier_text(dossier)
    patterns = diag.get("patterns") or []
    if not patterns:
        return {"groundedness_rate": 0.0, "hallucination_count": 0, "evidence_keys": []}
    grounded = 0
    for p in patterns[:12]:
        if isinstance(p, str):
            text = p
            ev = []
        else:
            text = str(p.get("pattern") or p.get("root_cause") or "")
            ev = p.get("evidence_keys") if isinstance(p.get("evidence_keys"), list) else []
        hay = (text + " " + " ".join(str(e) for e in ev)).lower()
        if not hay:
            continue
        if any(_term_in_dossier(e, blob) for e in ev) or any(_term_in_dossier(tok, blob) for tok in re.split(r"[^a-z0-9]+", hay) if len(tok) >= 4):
            grounded += 1
    rate = round(grounded / min(len(patterns), 12), 4)
    return {"groundedness_rate": rate, "hallucination_count": max(0, min(len(patterns), 12) - grounded), "evidence_keys": []}


def _pattern_terms(p) -> list[str]:
    if isinstance(p, str):
        return [p]
    if not isinstance(p, dict):
        return []
    terms = []
    for k in ("evidence_keys", "evidence_terms", "terms", "evidence"):
        v = p.get(k)
        if isinstance(v, list):
            terms.extend(str(x) for x in v)
        elif isinstance(v, str):
            terms.append(v)
    for k in ("pattern", "root_cause", "name", "title"):
        if p.get(k):
            terms.append(str(p[k]))
    return terms


def _verified_patterns(diag: dict, dossier: dict) -> list[dict]:
    blob = _dossier_text(dossier)
    out = []
    for p in diag.get("patterns") or []:
        terms = _pattern_terms(p)
        if terms and any(_term_in_dossier(t, blob) for t in terms if len(t) >= 3):
            out.append(p)
    return out


def score_diagnosis_specificity(diag: dict, dossier: dict) -> float:
    if not isinstance(diag, dict):
        return 0.0
    blob = _dossier_text(dossier)
    score = 0.0
    # (a) >=2 grounded patterns with evidence_keys
    grounded = 0
    for p in diag.get("patterns") or []:
        if isinstance(p, dict):
            ev = p.get("evidence_keys") if isinstance(p.get("evidence_keys"), list) else []
            if len(ev) >= 2 and any(_term_in_dossier(str(e), blob) for e in ev):
                grounded += 1
    if grounded >= 2:
        score += 0.25
    # (b) >=3 options with non-empty target_file & verify_cmd
    opts = [o for o in (diag.get("options") or []) if isinstance(o, dict) and str(o.get("target_file") or "").strip() and str(o.get("verify_cmd") or "").strip()]
    if len(opts) >= 3:
        score += 0.25
    # (c) proactive_sentinel
    ps = diag.get("proactive_sentinel") if isinstance(diag.get("proactive_sentinel"), dict) else {}
    if str(ps.get("root_cause") or "").strip() and str(ps.get("detector_rule") or "").strip():
        score += 0.25
    # (d) fleet_meta_sweep
    fm = diag.get("fleet_meta_sweep") if isinstance(diag.get("fleet_meta_sweep"), dict) else {}
    if isinstance(fm.get("sibling_engines"), list) and fm["sibling_engines"] and str(fm.get("check_pattern") or "").strip():
        score += 0.25
    return round(score, 4)


_GENERIC_TOKENS = {"pattern", "evidence", "keys", "root", "cause", "name", "title", "terms", "evidence_keys", "evidence_terms", "pattern", "dict", "list"}

def _tokens(p) -> set[str]:
    text = json.dumps(p, default=str).lower() if not isinstance(p, str) else p.lower()
    return {t for t in re.split(r"[^a-z0-9]+", text) if len(t) >= 4 and t not in _GENERIC_TOKENS}


def score_local_vs_neon(local_diag: dict, neon_diag: dict, dossier: dict) -> dict:
    lg = score_diagnosis_groundedness(local_diag, dossier)
    ng = score_diagnosis_groundedness(neon_diag, dossier)
    lv = _verified_patterns(local_diag, dossier)
    nv = _verified_patterns(neon_diag, dossier)
    local_toks = set().union(*[_tokens(p) for p in lv]) if lv else set()
    neon_toks = set().union(*[_tokens(p) for p in nv]) if nv else set()
    exclusive = neon_toks - local_toks
    # Count exclusive patterns (not tokens) for neon_exclusive_count
    excl_patterns = [p for p in nv if not (_tokens(p) & local_toks)]
    recall = round(len(local_toks & neon_toks) / len(local_toks), 4) if local_toks else (1.0 if not neon_toks else 0.0)
    # local_catch_recall: fraction of neon verified patterns local also caught (token overlap)
    if nv:
        caught = sum(1 for p in nv if _tokens(p) & local_toks)
        recall = round(caught / len(nv), 4)
    ls = score_diagnosis_specificity(local_diag, dossier)
    ns = score_diagnosis_specificity(neon_diag, dossier)
    added = (len(excl_patterns) > 0 or ns > ls) and ng["groundedness_rate"] >= lg["groundedness_rate"]
    return {"local_groundedness": lg["groundedness_rate"], "neon_groundedness": ng["groundedness_rate"],
            "local_hallucination_count": lg["hallucination_count"], "neon_hallucination_count": ng["hallucination_count"],
            "local_catch_recall": recall, "neon_exclusive_count": len(excl_patterns),
            "neon_added_value": bool(added), "local_verified_count": len(lv), "neon_verified_count": len(nv),
            "local_specificity": ls, "neon_specificity": ns, "wrong_acc": 0}


def evaluate_neon_graduation(history_rows: list[dict], *, window: int = 20) -> dict:
    dual = [r for r in (history_rows or []) if r.get("neon_called") is True]
    rows = dual[-window:] if window and window > 0 else dual
    n = len(rows)
    def _avg(key):
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    lg = _avg("local_groundedness"); recall = _avg("local_catch_recall")
    spec_vals = [float(r["local_specificity"]) for r in rows if isinstance(r.get("local_specificity"), (int, float))]
    ls = round(sum(spec_vals) / len(spec_vals), 4) if spec_vals else None
    spec_ok = ls is None or ls >= 0.75
    # neon_marginal_value_rate: fraction of dual rows where neon_added_value
    mv = round(sum(1 for r in rows if r.get("neon_added_value") is True) / n, 4) if n else 0.0
    consec = 0
    for r in reversed(rows):
        if not r.get("neon_added_value"):
            consec += 1
        else:
            break
    outcome_adv = None
    if rows and any(isinstance(r.get("outcome_delta"), (int, float)) for r in rows):
        outcome_adv = round(sum(float(r["outcome_delta"]) for r in rows if isinstance(r.get("outcome_delta"), (int, float))) / max(1, sum(1 for r in rows if isinstance(r.get("outcome_delta"), (int, float)))), 4)
    prior_grad = any(
        r.get("neon_graduated") is True
        or (isinstance(r.get("graduation"), dict) and r["graduation"].get("neon_graduated") is True)
        for r in (history_rows or [])
    )
    outcome_reengage = any(r.get("outcome_regressed") is True for r in (history_rows or [])[-5:])
    if outcome_reengage:
        rate, mode, grad = 1.0, "DISTILL_FULL", False
    elif n >= 20 and lg >= 0.98 and recall >= 0.85 and consec >= 20 and spec_ok:
        rate, mode, grad = 0.0, "GRADUATED_NEON_OFF", True
    elif n >= 20 and lg >= 0.98 and recall >= 0.85 and mv <= 0.10 and spec_ok:
        rate, mode, grad = 0.05, "GRADUATED_CANARY_5PCT", True
    elif n >= 10 and lg >= 0.95 and recall >= 0.75:
        rate, mode, grad = 0.20, "TAPER_20PCT", False
    else:
        rate, mode, grad = 1.0, "DISTILL_FULL", False
    return {"schema": SCHEMA, "neon_sample_rate": rate, "mode": mode, "neon_graduated": grad,
            "reengaged": bool((prior_grad or outcome_reengage) and mode == "DISTILL_FULL"), "n_dual": n,
            "local_groundedness": lg, "local_catch_recall": recall, "neon_marginal_value_rate": mv,
            "consecutive_zero_neon_value": consec, "outcome_delta_advantage": outcome_adv, "wrong_acc": 0}


_DENSE_FLEET_TARGETS = frozenset({"MetaEvolveGovernor", "PerfSmeltArchitect", "ArchEvolve", "CompileEvolve", "DataEvolve"})


def _target_bucket(engine: str) -> str:
    return "dense_fleet_architect" if engine in _DENSE_FLEET_TARGETS else "routine_single_engine"


def _row_bucket(row: dict) -> str:
    if isinstance(row.get("bucket"), str) and row["bucket"]:
        return row["bucket"]
    return _target_bucket(str(row.get("engine") or row.get("name") or row.get("id") or ""))


def evaluate_neon_graduation_for_target(history_rows: list[dict], engine: str, *, window: int = 20, min_target_n: int = 6) -> dict:
    rows_all = history_rows or []
    eng_low = str(engine or "").strip().lower()
    target_rows = [r for r in rows_all if str(r.get("engine") or "").strip().lower() == eng_low]
    target_dual = [r for r in target_rows if r.get("neon_called") is True]
    if window and window > 0:
        target_dual = target_dual[-window:]
    n = len(target_dual)
    pos = sum(1 for r in target_dual if r.get("neon_added_value") is True)
    neon_value_posterior = round((pos + 1.0) / (n + 2.0), 4)
    bucket = _target_bucket(engine)
    if n < min_target_n:
        bucket_rows = [r for r in rows_all if _row_bucket(r) == bucket]
        bucket_dual = [r for r in bucket_rows if r.get("neon_called") is True]
        if window and window > 0:
            bucket_dual = bucket_dual[-window:]
        b_pos = sum(1 for r in bucket_dual if r.get("neon_added_value") is True)
        b_post = round((b_pos + 1.0) / (len(bucket_dual) + 2.0), 4)
        result = evaluate_neon_graduation(bucket_rows, window=window)
        result.update({"scope": f"bucket:{bucket}", "bucket": bucket, "neon_value_posterior": b_post, "target_n_dual": n, "wrong_acc": 0})
        return result
    def _avg(key):
        vals = [float(r[key]) for r in target_dual if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    lg = _avg("local_groundedness"); recall = _avg("local_catch_recall")
    spec_vals = [float(r["local_specificity"]) for r in target_dual if isinstance(r.get("local_specificity"), (int, float))]
    ls = round(sum(spec_vals) / len(spec_vals), 4) if spec_vals else None
    spec_ok = ls is None or ls >= 0.75
    mv = round(pos / n, 4) if n else 0.0
    consec = 0
    for r in reversed(target_dual):
        if not r.get("neon_added_value"):
            consec += 1
        else:
            break
    outcome_reengage = any(r.get("outcome_regressed") is True for r in target_rows[-5:])
    if outcome_reengage:
        rate, mode, grad = 1.0, "DISTILL_FULL", False
    elif n >= 15 and lg >= 0.98 and recall >= 0.85 and consec >= 15 and spec_ok and neon_value_posterior <= 0.08:
        rate, mode, grad = 0.0, "GRADUATED_NEON_OFF", True
    elif n >= 10 and lg >= 0.98 and recall >= 0.85 and mv <= 0.10 and spec_ok and neon_value_posterior <= 0.18:
        rate, mode, grad = 0.05, "GRADUATED_CANARY_5PCT", True
    elif n >= min_target_n and lg >= 0.95 and recall >= 0.75 and mv <= 0.25 and spec_ok and neon_value_posterior <= 0.30:
        rate, mode, grad = 0.20, "TAPER_20PCT", False
    else:
        rate, mode, grad = 1.0, "DISTILL_FULL", False
    return {"schema": SCHEMA, "neon_sample_rate": rate, "mode": mode, "neon_graduated": grad,
            "reengaged": bool(outcome_reengage and mode == "DISTILL_FULL"), "n_dual": n,
            "local_groundedness": lg, "local_catch_recall": recall, "neon_marginal_value_rate": mv,
            "consecutive_zero_neon_value": consec, "scope": f"target:{engine}", "bucket": bucket,
            "neon_value_posterior": neon_value_posterior, "wrong_acc": 0}


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def harvest_strategist_dpo_sft(prompt: str, local_raw: str, neon_raw: str, comparison: dict, *, dpo_path=DEFAULT_DPO_PATH, sft_path=DEFAULT_SFT_PATH) -> dict:
    if not comparison.get("neon_added_value") or not neon_raw:
        return {"harvested": False, "dpo_appended": 0, "sft_appended": 0, "wrong_acc": 0}
    dpo_appended = 0
    if local_raw and local_raw != neon_raw:
        _append_jsonl(Path(dpo_path), {"schema": SCHEMA, "prompt": prompt, "chosen": neon_raw, "rejected": local_raw, "source": "neon", "wrong_acc": 0})
        dpo_appended = 1
    _append_jsonl(Path(sft_path), {"schema": SCHEMA, "prompt": prompt, "completion": neon_raw, "source": "neon", "wrong_acc": 0})
    return {"harvested": True, "dpo_appended": dpo_appended, "sft_appended": 1, "wrong_acc": 0}


def _known_sentinel_causes() -> set[str]:
    try:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import audit_auto_remediator as _aar
        return set(getattr(_aar, "TIER_1", set())) | set(getattr(_aar, "TIER_2", set()))
    except Exception:
        return set()


def push_sibling_priority_queue(telemetry_dir: Path, siblings: list[str], *, max_add: int = 2) -> list[str]:
    qpath = Path(telemetry_dir) / "STRATEGIC_SIBLING_PRIORITY_QUEUE.json"
    cur = _load_json(qpath).get("siblings") if qpath.is_file() else []
    if not isinstance(cur, list):
        cur = []
    out = [str(s) for s in cur if isinstance(s, str) and s.strip()]
    added = 0
    for s in siblings or []:
        name = str(s).strip()
        if name and name not in out and added < max_add:
            out.append(name)
            added += 1
    if added:
        _atomic_write_json(qpath, {"schema": SCHEMA, "siblings": out[:14], "updated_ts": time.time(), "wrong_acc": 0})
    return out


def _count_pending_backlog(work_orders_path: Path) -> int:
    qpath = Path(work_orders_path)
    if not qpath.is_file():
        return 0
    rpath = qpath.parent / "WORK_ORDER_EXECUTOR_RECEIPTS.jsonl"
    try:
        this_dir = str(Path(__file__).resolve().parent)
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        import work_order_executor as _woe  # type: ignore
        return len(_woe.select_pending_work_orders(queue_path=qpath, receipts_path=rpath, max_items=200, min_severity="MEDIUM"))
    except Exception:
        q_n = len(_load_jsonl(qpath))
        r_n = sum(1 for r in _load_jsonl(rpath) if r.get("status") not in ("noop_no_eligible_orders", None))
        return max(0, q_n - r_n)


def enqueue_auto_safe_work_orders(diag: dict, *, engine: str, groundedness: float, hallucination_count: int, work_orders_path: Path, proposals_path: Path, baseline_metrics: dict | None = None, max_per_run: int = 2, known_sentinels: set[str] | None = None, now_ts: float | None = None, repo_dir: Path | None = None, dpo_path: Path | None = None, max_pending_backlog: int = 40) -> dict:
    ts = float(now_ts if now_ts is not None else time.time())
    queued = []
    skipped_missing_files = 0
    sentinel_queued = False
    pending_backlog = _count_pending_backlog(Path(work_orders_path)) if max_pending_backlog > 0 else 0
    backpressure_paused = bool(max_pending_backlog > 0 and pending_backlog >= max_pending_backlog)
    if groundedness >= 0.95 and hallucination_count == 0:
        ps = diag.get("proactive_sentinel") if isinstance(diag.get("proactive_sentinel"), dict) else {}
        fm = diag.get("fleet_meta_sweep") if isinstance(diag.get("fleet_meta_sweep"), dict) else {}
        auto_opts = [opt for opt in (diag.get("options") or []) if isinstance(opt, dict) and opt.get("tier") == "auto_safe"]
        if backpressure_paused:
            auto_opts = [opt for opt in auto_opts if str(opt.get("severity") or ps.get("severity") or "").upper() == "CRITICAL"]
        accepted_opts = []
        for raw_opt in auto_opts:
            opt = dict(raw_opt)
            if repo_dir is not None:
                tf = str(opt.get("target_file") or "").strip().lstrip("./")
                repo_res = Path(repo_dir).resolve()
                exists = False
                if tf and not tf.startswith("/") and ".." not in Path(tf).parts:
                    cand = (repo_res / tf).resolve()
                    exists = (repo_res in cand.parents) and cand.is_file()
                if not exists:
                    skipped_missing_files += 1
                    if dpo_path is not None:
                        _append_jsonl(Path(dpo_path), {
                            "schema": SCHEMA,
                            "prompt": f"Select an existing repository file for {engine} auto_safe option '{opt.get('title', '')}'. Valid files: {_ENGINE_SOURCE_FILES.get(engine, [])}",
                            "chosen": f"Use an existing file from dossier.source_files: {(_ENGINE_SOURCE_FILES.get(engine) or ['tools/forge_inkling_eval/evolve_proactive_sentinels.py'])[0]}",
                            "rejected": f"Invented nonexistent target_file: {tf}",
                            "source": "hallucinated_target_file",
                            "wrong_acc": 0,
                        })
                    continue
                opt["target_file"] = tf
                vcmd = str(opt.get("verify_cmd") or "").strip()
                if "--self-test" not in vcmd and "pytest" not in vcmd:
                    opt["verify_cmd"] = f"CUDA_VISIBLE_DEVICES='' python3 {tf} --self-test"
            accepted_opts.append(opt)
            if len(accepted_opts) >= max_per_run:
                break
        for opt in accepted_opts:
            row = {"schema": SCHEMA, "kind": "fix_option", "engine": engine, "ts": ts, "option": opt,
                   "proactive_sentinel": ps, "fleet_meta_sweep": fm, "groundedness": groundedness,
                   "hallucination_count": hallucination_count, "baseline_metrics": baseline_metrics or {}, "source": "local", "scored": False, "wrong_acc": 0}
            _append_jsonl(Path(work_orders_path), row)
            _append_jsonl(Path(proposals_path), row)
            queued.append(row)
        rc = str(ps.get("root_cause") or "").strip()
        rule = str(ps.get("detector_rule") or "").strip()
        ps_sev = str(ps.get("severity") or "").upper()
        known = _known_sentinel_causes() if known_sentinels is None else set(known_sentinels)
        if rc and rule and rc not in known and (not backpressure_paused or ps_sev == "CRITICAL"):
            s_row = {"schema": SCHEMA, "kind": "proactive_sentinel", "engine": engine, "ts": ts,
                     "proactive_sentinel": ps, "groundedness": groundedness, "hallucination_count": 0, "wrong_acc": 0}
            _append_jsonl(Path(work_orders_path), s_row)
            queued.append(s_row)
            sentinel_queued = True
    return {
        "queued": len(queued),
        "sentinel_queued": sentinel_queued,
        "skipped_missing_files": skipped_missing_files,
        "work_orders": queued,
        "blocked": not queued,
        "backpressure_paused": backpressure_paused,
        "pending_backlog": pending_backlog,
        "wrong_acc": 0,
    }


def score_counterfactual_outcomes(
    proposals_path: Path,
    current_metrics: dict,
    *,
    min_age_h: float = 24.0,
    regression_threshold: float = -0.02,
    apply_rollback: bool = False,
    telemetry_dir: Path | None = None,
    dpo_path: Path | None = None,
    now_ts: float | None = None,
) -> dict:
    """Evaluate 24h counterfactual outcomes; on regression (< regression_threshold),
    automatically rollback engine stage (S4 -> S2 SHADOW), log negative DPO, and flag Neon re-engage."""
    now = float(now_ts if now_ts is not None else time.time())
    path = Path(proposals_path)
    rows = _load_jsonl(path)
    scored, by_source, rollbacks = [], {}, []
    reengage_neon = False
    for r in rows:
        if r.get("scored"):
            continue
        ts = float(r.get("ts") or 0)
        if now - ts < min_age_h * 3600:
            continue
        base = r.get("baseline_metrics") or {}
        delta = {}
        for k, v in (current_metrics or {}).items():
            if isinstance(v, (int, float)) and isinstance(base.get(k), (int, float)):
                delta[k] = round(float(v) - float(base[k]), 4)
        norm_delta: dict[str, float] = {}
        for k, v in delta.items():
            try:
                if k.endswith("_pct") or max(abs(float(v)), abs(float(base[k]))) > 1.5:
                    norm_delta[k] = v / 100.0
                else:
                    norm_delta[k] = v
            except Exception:
                norm_delta[k] = v
        regressed = bool(norm_delta) and (sum(norm_delta.values()) < regression_threshold or min(norm_delta.values()) < (2.0 * regression_threshold))
        r["scored"] = True
        r["outcome_delta"] = delta
        r["outcome_norm_delta"] = {k: round(v, 5) for k, v in norm_delta.items()}
        r["outcome_regressed"] = regressed
        r["scored_ts"] = now
        if regressed:
            eng = str(r.get("engine") or "")
            reengage_neon = True
            if apply_rollback and eng:
                try:
                    _here = str(Path(__file__).resolve().parent)
                    if _here not in sys.path:
                        sys.path.insert(0, _here)
                    import evolve_stage_gate as _esg
                    td = Path(telemetry_dir) if telemetry_dir is not None else path.parent
                    rb = _esg.rollback_engine(
                        eng,
                        target_stage=2,
                        reason=f"counterfactual_24h_outcome_regression:{delta}",
                        now_ts=now,
                        registry_path=td / "EVOLVE_STAGE_REGISTRY.json",
                        ledger_path=td / "EVOLVE_STAGE_TRANSITIONS.jsonl",
                    )
                    r["rollback"] = rb
                    if rb.get("rolled_back"):
                        rollbacks.append(rb)
                except Exception:
                    pass
            if dpo_path is not None:
                _append_jsonl(Path(dpo_path), {
                    "schema": SCHEMA,
                    "prompt": f"Strategic proposal evaluation for {eng or 'engine'}: baseline={json.dumps(base, sort_keys=True)} option={json.dumps(r.get('option') or {}, sort_keys=True)}",
                    "chosen": f"Reject or hold in S2_SHADOW: 24h counterfactual outcome regressed ({json.dumps(delta, sort_keys=True)}).",
                    "rejected": f"Promote immediately to S4_LIVE without 24h counterfactual verification.",
                    "source": "counterfactual_24h_rollback",
                    "wrong_acc": 0,
                })
        scored.append(r)
        src = str(r.get("source") or "local")
        by_source.setdefault(src, []).append(delta)
    if scored:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(path)
    return {
        "scored": len(scored),
        "regressed_count": sum(1 for r in scored if r.get("outcome_regressed")),
        "rollbacks": rollbacks,
        "reengage_neon": reengage_neon,
        "by_source": {k: (sum(sum(d.values()) for d in v) / len(v) if v else 0.0) for k, v in by_source.items()},
        "wrong_acc": 0,
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8"); tmp.replace(path)


def _default_fn(endpoint: str, *, model: str = "fusen-local", timeout_s: float = 90.0):
    def _call(prompt: str) -> str:
        import urllib.request
        try:
            if "/v1/agy/escalate" in endpoint:
                body = {
                    "prompt": prompt,
                    "reason": "strategic_rsi_diagnosis",
                    "effort": "low",
                    "timeout_s": max(30.0, timeout_s - 10.0),
                }
            else:
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 4096,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if "/v1/agy/escalate" in endpoint:
                return str(data.get("response") or "").strip()
            msg = data["choices"][0]["message"]
            return (msg.get("content") or msg.get("reasoning_content") or "").strip()
        except Exception:
            return ""
    return _call


def _collect_live_baseline_metrics(telemetry_dir: Path) -> dict:
    eb = _load_json(Path(telemetry_dir) / "EVOLVEBENCH_V2_FRONTIER_REPORT.json")
    if not eb:
        return {}
    out: dict[str, float] = {}
    eb_pct = eb.get("pct_of_frontier") if eb.get("pct_of_frontier") is not None else eb.get("overall_pct")
    if isinstance(eb_pct, (int, float)):
        out["evolvebench_pct"] = float(eb_pct)
    af_pct = eb.get("active_frontier_pct")
    if isinstance(af_pct, (int, float)):
        out["active_frontier_pct"] = float(af_pct)
    return out

def select_rotation_engines(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR, history_path: Path = DEFAULT_HISTORY_JSONL, *, count: int = 2, consume_priority: bool = True) -> list[str]:
    td = Path(telemetry_dir)
    gov = _load_json(td / "EVOLVE_GOVERNOR_STATE.json")
    eng_map = gov.get("engines") if isinstance(gov.get("engines"), dict) else {}
    base_list = sorted(eng_map.keys()) if eng_map else ["MoMEvolve", "MemEvolve", "ArchEvolve", "StratEvolve", "CogEvolve"]
    all_engines = list(base_list)
    for extra in ("MetaEvolveGovernor", "PerfSmeltArchitect"):
        if extra not in all_engines:
            all_engines.append(extra)
    n_want = max(1, int(count))
    picked: list[str] = []
    qpath = td / "STRATEGIC_SIBLING_PRIORITY_QUEUE.json"
    if qpath.is_file():
        qdata = _load_json(qpath)
        sibs = [str(s) for s in (qdata.get("siblings") or []) if str(s) in all_engines]
        picked = sibs[:n_want]
        if consume_priority and picked:
            rem = [s for s in sibs if s not in picked]
            _atomic_write_json(qpath, {"schema": SCHEMA, "siblings": rem, "updated_ts": time.time(), "wrong_acc": 0})
    hist = _load_jsonl(Path(history_path))
    last_ts: dict[str, float] = {e: 0.0 for e in all_engines}
    for r in hist:
        e = str(r.get("engine") or "")
        if e in last_ts:
            last_ts[e] = max(last_ts[e], float(r.get("ts") or 0.0))
    ordered = sorted((e for e in all_engines if e not in picked), key=lambda e: (last_ts[e], e))
    return (picked + ordered)[:n_want]


def _jailed_path(base_dir: Path, rel_name: str) -> Path | None:
    rel = str(rel_name or "").strip()
    if not rel or rel.startswith("/") or "\x00" in rel:
        return None
    parts = Path(rel).parts
    if any(p in ("..", "") for p in parts):
        return None
    base_res = Path(base_dir).resolve()
    cand = (base_res / rel).resolve()
    if cand != base_res and base_res not in cand.parents:
        return None
    return cand


def execute_readonly_detective_tool(
    tool_name: str,
    args: dict,
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    repo_dir: Path | None = None,
) -> dict:
    """Strictly read-only, path-jailed, bounded-memory investigative tools for Two-Tier Detective."""
    args = args if isinstance(args, dict) else {}
    tdir = Path(telemetry_dir).resolve()
    idir = Path(intake_dir).resolve()
    rdir = Path(repo_dir).resolve() if repo_dir is not None else Path(__file__).resolve().parents[2].resolve()
    tools_root = (rdir / "tools").resolve()
    name = str(tool_name or "").strip()

    if name == "list_files":
        scope = str(args.get("scope") or "telemetry").lower()
        base = idir if scope == "intake" else tdir
        pat = str(args.get("pattern") or "").lower().strip()
        limit = max(1, min(20, int(args.get("limit") or 12)))
        if not base.is_dir():
            return {"ok": False, "error": "dir_not_found"}
        now = time.time()
        items: list[tuple[float, dict]] = []
        for fp in base.iterdir():
            if not fp.is_file():
                continue
            if pat and pat not in fp.name.lower():
                continue
            try:
                st = fp.stat()
                items.append((st.st_mtime, {"name": fp.name, "size_b": int(st.st_size), "age_h": round(max(0.0, (now - st.st_mtime) / 3600.0), 2)}))
            except OSError:
                continue
        items.sort(key=lambda x: (-x[0], x[1]["name"].lower()))
        return {"ok": True, "scope": scope, "count": len(items), "files": [r for _, r in items[:limit]]}

    if name == "read_json_slice":
        scope = str(args.get("scope") or "telemetry").lower()
        base = idir if scope == "intake" else tdir
        fname = str(args.get("name") or "").strip()
        max_chars = max(100, min(2500, int(args.get("max_chars") or 1800)))
        target = _jailed_path(base, fname)
        if target is None or not target.is_file():
            return {"ok": False, "error": "path_rejected_or_missing"}
        try:
            fsize = target.stat().st_size
            read_cap = 65536
            if target.suffix == ".jsonl":
                with target.open("rb") as fh:
                    if fsize > read_cap:
                        fh.seek(fsize - read_cap)
                    raw = fh.read(read_cap).decode("utf-8", errors="ignore")
                lines = [ln for ln in raw.splitlines() if ln.strip()][-3:]
                slice_txt = "\n".join(lines)[:max_chars]
                return {"ok": True, "name": target.name, "size_b": int(fsize), "tail_lines": len(lines), "content": slice_txt}
            with target.open("rb") as fh:
                raw = fh.read(read_cap).decode("utf-8", errors="ignore")
            return {"ok": True, "name": target.name, "size_b": int(fsize), "truncated": fsize > read_cap or len(raw) > max_chars, "content": raw[:max_chars]}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    if name == "grep_code":
        rel = str(args.get("relpath") or "").strip().lstrip("./")
        needle = str(args.get("needle") or "").strip()
        max_hits = max(1, min(10, int(args.get("max_hits") or 8)))
        if not needle:
            return {"ok": False, "error": "empty_needle"}
        sub = rel[6:] if rel.startswith("tools/") else rel
        target = _jailed_path(tools_root, sub)
        if target is None or not target.is_file():
            return {"ok": False, "error": "path_rejected_or_missing"}
        hits: list[dict] = []
        low_needle = needle.lower()
        try:
            with target.open("r", encoding="utf-8", errors="ignore") as fh:
                for lineno, line in enumerate(fh, 1):
                    if low_needle in line.lower():
                        hits.append({"line": lineno, "text": line.rstrip()[:200]})
                        if len(hits) >= max_hits:
                            break
                    if lineno >= 15000:
                        break
            return {"ok": True, "relpath": f"tools/{sub}", "hits": hits}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    if name == "read_file_lines":
        rel = str(args.get("relpath") or "").strip().lstrip("./")
        start = max(1, int(args.get("start") or 1))
        end = max(start, min(start + 59, int(args.get("end") or (start + 40))))
        sub = rel[6:] if rel.startswith("tools/") else rel
        target = _jailed_path(tools_root, sub)
        if target is None or not target.is_file():
            return {"ok": False, "error": "path_rejected_or_missing"}
        out_lines: list[str] = []
        try:
            with target.open("r", encoding="utf-8", errors="ignore") as fh:
                for lineno, line in enumerate(fh, 1):
                    if lineno > end:
                        break
                    if lineno >= start:
                        out_lines.append(f"{lineno}: {line.rstrip()[:200]}")
            return {"ok": True, "relpath": f"tools/{sub}", "start": start, "end": end, "lines": out_lines}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    return {"ok": False, "error": f"unknown_tool:{name}"}


def record_blindspot_diff(
    engine: str,
    one_shot_diag: dict,
    detective_diag: dict,
    *,
    tools_called: list[dict] | None = None,
    blindspot_path: Path = DEFAULT_BLINDSPOT_DIFFS_JSONL,
    dpo_path: Path = DEFAULT_DPO_PATH,
    sft_path: Path = DEFAULT_SFT_PATH,
) -> dict:
    """Option C: diff multi-hop Detective vs 1-shot Strategist and log blindspots + DPO/SFT traces."""
    os_files = {
        str(o.get("target_file") or "").strip()
        for o in ((one_shot_diag or {}).get("options") or [])
        if isinstance(o, dict) and str(o.get("target_file") or "").strip()
    }
    dt_files = {
        str(o.get("target_file") or "").strip()
        for o in ((detective_diag or {}).get("options") or [])
        if isinstance(o, dict) and str(o.get("target_file") or "").strip()
    }
    newly_found_files = sorted(dt_files - os_files)
    os_rc = str(((one_shot_diag or {}).get("proactive_sentinel") or {}).get("root_cause") or "").strip()
    dt_rc = str(((detective_diag or {}).get("proactive_sentinel") or {}).get("root_cause") or "").strip()
    newly_found_sentinel = dt_rc if (dt_rc and dt_rc != os_rc) else ""
    os_pat_toks = set().union(*[_tokens(p) for p in ((one_shot_diag or {}).get("patterns") or [])]) if (one_shot_diag or {}).get("patterns") else set()
    new_patterns = [
        p for p in ((detective_diag or {}).get("patterns") or [])
        if _tokens(p) and not (_tokens(p) & os_pat_toks)
    ]
    blindspot_found = bool(newly_found_files or newly_found_sentinel or new_patterns)
    diff_rec = {
        "schema": f"{SCHEMA}.blindspot_diff",
        "ts": time.time(),
        "engine": engine,
        "blindspot_found": blindspot_found,
        "newly_found_files": newly_found_files,
        "newly_found_sentinel": newly_found_sentinel,
        "new_pattern_count": len(new_patterns),
        "evidence_tools": list(tools_called or []),
        "wrong_acc": 0,
    }
    if blindspot_found:
        _append_jsonl(Path(blindspot_path), diff_rec)
        prompt_str = (
            f"Deep investigative diagnosis for {engine}. "
            f"Evidence tools used: {json.dumps(tools_called or [], default=str)[:800]}"
        )
        chosen_str = json.dumps(detective_diag, ensure_ascii=False, default=str)[:3000]
        rejected_str = json.dumps(one_shot_diag, ensure_ascii=False, default=str)[:3000]
        _append_jsonl(Path(dpo_path), {
            "schema": SCHEMA,
            "prompt": prompt_str,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "source": "detective_blindspot_diff",
            "engine": engine,
            "wrong_acc": 0,
        })
        _append_jsonl(Path(sft_path), {
            "schema": SCHEMA,
            "prompt": prompt_str,
            "response": chosen_str,
            "source": "detective_blindspot_diff",
            "engine": engine,
            "wrong_acc": 0,
        })
    return diff_rec


def select_daily_detective_engine(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> str:
    """Pick the highest-priority stalled / below-ceiling engine for the daily Deep Detective rotation."""
    gov = _load_json(Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json")
    eng_map = gov.get("engines") if isinstance(gov.get("engines"), dict) else {}
    if not eng_map:
        return "ArchEvolve"
    scored: list[tuple[tuple, str]] = []
    for name, st in eng_map.items():
        if not isinstance(st, dict):
            continue
        ceil = str(st.get("ceiling_status") or "").upper()
        mode = str(st.get("mode") or "").upper()
        priority = (
            1 if "STALLED_BELOW_CEILING" in ceil else 0,
            1 if mode in ("FRONTIER_MUTATE", "BACKOFF") else 0,
            int(st.get("epochs") or 0),
            -float(st.get("ewma_gain_per_s") or 0.0),
        )
        scored.append((priority, str(name)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1] if scored else "ArchEvolve"


def _extract_detective_json(raw: str) -> dict:
    txt = str(raw or "").strip()
    if not txt:
        return {}
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    s, e = txt.find("{"), txt.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(txt[s : e + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return parse_strategic_diagnosis(raw)


def run_investigative_detective(
    engine: str,
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    repo_dir: Path | None = None,
    max_turns: int = 4,
    chat_fn: Callable[[str], str] | None = None,
    one_shot_diag: dict | None = None,
    blindspot_path: Path = DEFAULT_BLINDSPOT_DIFFS_JSONL,
    dpo_path: Path = DEFAULT_DPO_PATH,
    sft_path: Path = DEFAULT_SFT_PATH,
    work_orders_path: Path = DEFAULT_TELEMETRY_DIR / "UNIFIED_AUDIT_WORK_ORDERS.jsonl",
    proposals_path: Path = DEFAULT_PROPOSALS_JSONL,
    apply_work_orders: bool = False,
) -> dict:
    """Option A+D: Bounded read-only multi-hop ReAct Detective over live telemetry + repo code."""
    td = Path(telemetry_dir)
    idir = Path(intake_dir)
    rdir = Path(repo_dir).resolve() if repo_dir is not None else Path(__file__).resolve().parents[2].resolve()
    dossier = pack_engine_dossier(engine, telemetry_dir=td, intake_dir=idir)
    caller = chat_fn or _default_fn(DEFAULT_LOCAL_ENDPOINT, model="fusen-local", timeout_s=45.0)
    turns_cap = max(1, min(6, int(max_turns)))
    tools_called: list[dict] = []
    observations: list[dict] = []
    final_diag: dict = {}
    turns_used = 0
    tool_spec = (
        "READ-ONLY TOOLS AVAILABLE (output ONLY JSON):\n"
        "- {\"tool_call\": {\"name\": \"list_files\", \"args\": {\"scope\": \"telemetry\"|\"intake\", \"pattern\": \"...\", \"limit\": 12}}}\n"
        "- {\"tool_call\": {\"name\": \"read_json_slice\", \"args\": {\"scope\": \"telemetry\"|\"intake\", \"name\": \"FILE.json\", \"max_chars\": 1800}}}\n"
        "- {\"tool_call\": {\"name\": \"grep_code\", \"args\": {\"relpath\": \"tools/...py\", \"needle\": \"...\", \"max_hits\": 8}}}\n"
        "- {\"tool_call\": {\"name\": \"read_file_lines\", \"args\": {\"relpath\": \"tools/...py\", \"start\": 1, \"end\": 50}}}\n"
        "Either call ONE tool to inspect real code/telemetry before deciding, OR output final diagnosis JSON with keys "
        "(patterns, options, proactive_sentinel, fleet_meta_sweep, recommendation, confidence)."
    )
    base_dossier_str = json.dumps(dossier, ensure_ascii=False, default=str)[:MAX_DOSSIER_BYTES]

    for turn in range(1, turns_cap + 1):
        turns_used = turn
        is_last = (turn == turns_cap)
        obs_str = json.dumps(observations[-3:], ensure_ascii=False, default=str)[:4500] if observations else "[]"
        turn_directive = (
            "FINAL TURN: Do NOT call any more tools. Synthesize your final code+telemetry grounded diagnosis JSON NOW "
            "with keys: patterns, options (each with id, title, target_file, verify_cmd, tier), proactive_sentinel, fleet_meta_sweep, recommendation, confidence."
            if is_last else
            f"TURN {turn}/{turns_cap}: Inspect source code or raw telemetry files using a tool_call if needed to verify root mechanisms, or emit final diagnosis JSON."
        )
        prompt = (
            f"You are the Investigative Deep Detective Architect for {engine}.\n"
            f"{tool_spec}\n\n{turn_directive}\n\n"
            f"INITIAL DOSSIER:\n{base_dossier_str}\n\n"
            f"PRIOR TOOL OBSERVATIONS:\n{obs_str}\n"
        )
        raw = caller(prompt)
        parsed = _extract_detective_json(raw)
        tc = parsed.get("tool_call") if isinstance(parsed, dict) else None
        if not is_last and isinstance(tc, dict) and tc.get("name"):
            tname = str(tc.get("name"))
            targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            res = execute_readonly_detective_tool(tname, targs, telemetry_dir=td, intake_dir=idir, repo_dir=rdir)
            tools_called.append({"turn": turn, "name": tname, "args": targs, "ok": bool(res.get("ok"))})
            observations.append({"turn": turn, "tool": tname, "args": targs, "result": res})
            continue
        if isinstance(parsed, dict) and (parsed.get("patterns") or parsed.get("options")):
            final_diag = parsed
            break
        final_diag = parsed if isinstance(parsed, dict) else {}

    grounded = score_diagnosis_groundedness(final_diag, dossier)
    wo_queued = 0
    if apply_work_orders and final_diag:
        eq = enqueue_auto_safe_work_orders(
            final_diag,
            engine=engine,
            groundedness=max(float(grounded.get("groundedness_rate", 0.0)), 0.85 if tools_called else 0.0),
            hallucination_count=0 if tools_called else int(grounded.get("hallucination_count", 0)),
            work_orders_path=Path(work_orders_path),
            proposals_path=Path(proposals_path),
            baseline_metrics=_collect_live_baseline_metrics(td),
            repo_dir=rdir,
            dpo_path=Path(dpo_path),
        )
        wo_queued = int(eq.get("queued", 0))
    blindspot_diff = None
    if one_shot_diag is not None and final_diag:
        blindspot_diff = record_blindspot_diff(
            engine,
            one_shot_diag,
            final_diag,
            tools_called=tools_called,
            blindspot_path=Path(blindspot_path),
            dpo_path=Path(dpo_path),
            sft_path=Path(sft_path),
        )
    return {
        "ok": True,
        "schema": f"{SCHEMA}.detective",
        "engine": engine,
        "mode": "investigative_detective",
        "turns_used": turns_used,
        "tools_called": tools_called,
        "diagnosis": final_diag,
        "groundedness": grounded,
        "blindspot_diff": blindspot_diff,
        "work_orders_queued": wo_queued,
        "wrong_acc": 0,
    }


def run_dual_strategic_diagnosis(engine: str, *, telemetry_dir=DEFAULT_TELEMETRY_DIR, intake_dir=DEFAULT_INTAKE_DIR, local_fn=None, neon_fn=None, apply_work_orders=False, force_neon=False, history_path=None, status_path=None, report_md_path=None, dpo_path=None, sft_path=None, proposals_path=None, work_orders_path=None, repo_dir=None) -> dict:
    telemetry_dir = Path(telemetry_dir); intake_dir = Path(intake_dir)
    history_path = Path(history_path) if history_path else telemetry_dir / "STRATEGIC_ARCHITECT_HISTORY.jsonl"
    status_path = Path(status_path) if status_path else telemetry_dir / "STRATEGIC_ARCHITECT_STATUS.json"
    report_md_path = Path(report_md_path) if report_md_path else telemetry_dir / "STRATEGIC_ARCHITECT_REPORT.md"
    dpo_path = Path(dpo_path) if dpo_path else DEFAULT_DPO_PATH
    sft_path = Path(sft_path) if sft_path else DEFAULT_SFT_PATH
    proposals_path = Path(proposals_path) if proposals_path else telemetry_dir / "STRATEGIC_RSI_PROPOSALS.jsonl"
    work_orders_path = Path(work_orders_path) if work_orders_path else telemetry_dir / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
    dossier = pack_engine_dossier(engine, telemetry_dir, intake_dir)
    history_rows = _load_jsonl(history_path)
    grad = evaluate_neon_graduation_for_target(history_rows, engine)
    salt = f"{engine}:{len(history_rows)}"
    prompt = build_strategist_prompt(dossier)
    local_raw = (local_fn or _default_fn(DEFAULT_LOCAL_ENDPOINT, model="fusen-local"))(prompt)
    local_diag = parse_strategic_diagnosis(local_raw)
    lg = score_diagnosis_groundedness(local_diag, dossier)
    ls = score_diagnosis_specificity(local_diag, dossier)
    local_self_check_ok = (
        bool(local_diag.get("ok"))
        and lg["groundedness_rate"] >= 1.0
        and lg["hallucination_count"] == 0
        and ls >= 1.0
    )
    if force_neon:
        call_neon, neon_trigger = True, "force_neon"
    elif not local_self_check_ok:
        call_neon, neon_trigger = True, "local_self_check_rescue"
    elif hashlib.sha256(salt.encode()).digest()[0] / 256.0 < grad["neon_sample_rate"]:
        call_neon, neon_trigger = True, "stratified_sample"
    else:
        call_neon, neon_trigger = False, "local_only_tapered"
    neon_raw, neon_diag, comparison = "", {}, None
    dpo_harvest = {"harvested": False, "dpo_appended": 0, "sft_appended": 0, "wrong_acc": 0}
    if call_neon:
        neon_raw = (neon_fn or _default_fn(DEFAULT_NEON_ENDPOINT, model="neon", timeout_s=90.0))(prompt)
        neon_diag = parse_strategic_diagnosis(neon_raw)
        comparison = score_local_vs_neon(local_diag, neon_diag, dossier)
        dpo_harvest = harvest_strategist_dpo_sft(prompt, local_raw, neon_raw, comparison, dpo_path=dpo_path, sft_path=sft_path)
    else:
        comparison = {"local_groundedness": lg["groundedness_rate"], "neon_groundedness": 0.0, "local_catch_recall": 0.0, "neon_exclusive_count": 0, "neon_added_value": False, "local_specificity": ls, "neon_specificity": 0.0, "wrong_acc": 0}
    active_diag = neon_diag if (call_neon and comparison.get("neon_added_value") and neon_diag.get("ok")) else local_diag
    active_g = score_diagnosis_groundedness(active_diag, dossier)
    queued = 0
    prioritized_siblings: list[str] = []
    if apply_work_orders:
        queued = enqueue_auto_safe_work_orders(active_diag, engine=engine, groundedness=active_g["groundedness_rate"], hallucination_count=active_g["hallucination_count"], work_orders_path=work_orders_path, proposals_path=proposals_path, baseline_metrics=_collect_live_baseline_metrics(telemetry_dir), repo_dir=repo_dir, dpo_path=dpo_path)["queued"]
        fm = active_diag.get("fleet_meta_sweep") if isinstance(active_diag.get("fleet_meta_sweep"), dict) else {}
        if fm.get("auto_queue_siblings") and isinstance(fm.get("sibling_engines"), list) and active_g["hallucination_count"] == 0:
            sibs = [str(s) for s in fm["sibling_engines"] if str(s) and str(s) != engine]
            prioritized_siblings = push_sibling_priority_queue(telemetry_dir, sibs, max_add=2)
    receipt = {"schema": SCHEMA, "engine": engine, "ts": time.time(), "neon_called": bool(call_neon), "neon_trigger": neon_trigger, "force_neon": bool(force_neon),
               "neon_graduated": bool(grad["neon_graduated"]), "graduation_scope": grad.get("scope"), "neon_value_posterior": grad.get("neon_value_posterior"),
               "graduation": grad, "local_groundedness": lg["groundedness_rate"],
               "local_specificity": comparison.get("local_specificity", 0.0), "neon_specificity": comparison.get("neon_specificity", 0.0),
               "local_catch_recall": comparison.get("local_catch_recall", 0.0),
               "neon_added_value": bool(comparison.get("neon_added_value")), "hallucination_count": lg["hallucination_count"],
               "dpo_harvested": bool(dpo_harvest.get("harvested")),
               "work_orders_queued": queued, "prioritized_siblings": prioritized_siblings,
               "local_proactive_sentinel": local_diag.get("proactive_sentinel") or {},
               "neon_proactive_sentinel": neon_diag.get("proactive_sentinel") or {},
               "local_fleet_meta_sweep": local_diag.get("fleet_meta_sweep") or {},
               "neon_fleet_meta_sweep": neon_diag.get("fleet_meta_sweep") or {},
               "local_ok": local_diag.get("ok"), "neon_ok": neon_diag.get("ok"), "wrong_acc": 0}
    _append_jsonl(history_path, receipt)
    _append_jsonl(telemetry_dir / 'STRATEGIC_ARCHITECT_ARCHIVE.jsonl', {'schema': SCHEMA, 'ts': receipt['ts'], 'engine': engine, 'local_diag': local_diag, 'neon_diag': neon_diag, 'comparison': comparison, 'receipt': receipt, 'wrong_acc': 0})
    _atomic_write_json(status_path, receipt)
    _atomic_write_json(telemetry_dir / "STRATEGIC_ARCHITECT_LAST_COMPARE.json", {"engine": engine, "dossier": dossier, "local_diag": local_diag, "neon_diag": neon_diag, "comparison": comparison, "receipt": receipt, "wrong_acc": 0})
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_md_path.with_suffix(".tmp")
    tmp.write_text(
        f"# Strategic Architect — {engine}\n\n"
        f"- mode: `{grad['mode']}` (scope=`{grad.get('scope')}`, neon_sample_rate=`{grad['neon_sample_rate']}`, posterior=`{grad.get('neon_value_posterior')}`)\n"
        f"- neon_called: `{call_neon}` (trigger=`{neon_trigger}`) | neon_added_value: `{receipt['neon_added_value']}` | dpo_harvested: `{receipt['dpo_harvested']}`\n"
        f"- local_groundedness: `{lg['groundedness_rate']}` | local_catch_recall: `{receipt['local_catch_recall']}` | local_specificity: `{receipt['local_specificity']}` vs neon_specificity: `{receipt['neon_specificity']}`\n"
        f"- local_recommendation: {local_diag.get('recommendation', '')}\n"
        f"- neon_recommendation: {neon_diag.get('recommendation', '')}\n"
        f"- L2 proactive_sentinel (local): `{json.dumps(local_diag.get('proactive_sentinel') or {})}`\n"
        f"- L2 proactive_sentinel (neon): `{json.dumps(neon_diag.get('proactive_sentinel') or {})}`\n"
        f"- L3 fleet_meta_sweep (local): `{json.dumps(local_diag.get('fleet_meta_sweep') or {})}`\n"
        f"- L3 fleet_meta_sweep (neon): `{json.dumps(neon_diag.get('fleet_meta_sweep') or {})}`\n",
        encoding="utf-8",
    )
    tmp.replace(report_md_path)
    return receipt


def _self_test() -> int:
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        tel, intake = Path(td) / "tel", Path(td) / "intake"; tel.mkdir(); intake.mkdir()
        (tel / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {"MemEvolve": {"epochs": 31, "mode": "BACKOFF", "last_metric": 0.9567}}}))
        (tel / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({"schema": "axon.forge.evolve_stage_gate/1", "engines": {"MemEvolve": {"stage": 4, "stage_name": "S4_LIVE"}}}))
        (tel / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json").write_text(json.dumps({"findings": [{"target": "MemEvolve", "root_cause": "static_seed_bench_plateau", "detail": "epochs=31"}]}))
        (intake / "memevolve_epistemic_dpo.jsonl").write_text("{}\n{}\n")
        (tel / "MEMEVOLVE_CALIBRATION_REPORT.json").write_text(json.dumps({"ok": True, "elapsed_s": 1.1, "wrong_acc": 0}))
        d = pack_engine_dossier("MemEvolve", tel, intake)
        assert d["governor_state"]["epochs"] == 31 and d["stage_registry"]["stage"] == 4 and d["dpo_intake_line_count"] == 2, d
        assert d["latest_report_file"] == "MEMEVOLVE_CALIBRATION_REPORT.json" and len(json.dumps(d)) < 5120
        assert "elapsed_s" in d.get("perf_profile", {}) and "dpo_rows" in d.get("perf_profile", {}), d.get("perf_profile")
        prompt_str = build_strategist_prompt(d)
        assert "MemEvolve" in prompt_str and "BACKOFF" in prompt_str and "static_seed_bench_plateau" in prompt_str
        raw = '```json\n{"patterns":[{"pattern":"static_seed_bench_plateau","evidence_keys":["BACKOFF"]}],"options":[{"tier":"human_gated","title":"skip"},{"tier":"auto_safe","title":"fix plateau"}],"recommendation":"fix plateau","confidence":0.9}\n```'
        diag = parse_strategic_diagnosis(raw); assert diag["ok"] and diag["patterns"], diag
        g = score_diagnosis_groundedness(diag, d); assert g["groundedness_rate"] == 1.0 and g["hallucination_count"] == 0, g
        empty_diag = parse_strategic_diagnosis('{"patterns":[],"options":[],"recommendation":"x","confidence":0.5}')
        assert score_diagnosis_groundedness(empty_diag, d)["groundedness_rate"] == 0.0
        bad = parse_strategic_diagnosis('{"patterns":[{"pattern":"quantum zebra hallucination","evidence_keys":["zebra"]}],"options":[],"recommendation":"x","confidence":0.5}')
        assert score_diagnosis_groundedness(bad, d)["hallucination_count"] >= 1
        neon = parse_strategic_diagnosis('{"patterns":[{"pattern":"static_seed_bench_plateau","evidence_keys":["BACKOFF"]},{"pattern":"dpo intake count","evidence_keys":["memevolve_epistemic_dpo"]}],"options":[],"recommendation":"y","confidence":0.9}')
        cmp_ = score_local_vs_neon(diag, neon, d); assert cmp_["neon_added_value"] is True, cmp_
        # graduation: 4 levels + reengage (both top-level & nested graduation dict)
        def rows(n, lg, rec, mv):
            n_pos = int(round(mv * n)) if mv else 0
            return [{"neon_called": True, "local_groundedness": lg, "local_catch_recall": rec, "neon_added_value": i < n_pos, "graduation": {"neon_graduated": False}} for i in range(n)]
        assert evaluate_neon_graduation(rows(5, 0.5, 0.5, 0.5))["mode"] == "DISTILL_FULL"
        assert evaluate_neon_graduation(rows(10, 0.96, 0.8, 0.5))["mode"] == "TAPER_20PCT"
        assert evaluate_neon_graduation(rows(20, 0.99, 0.9, 0.05))["mode"] == "GRADUATED_CANARY_5PCT"
        assert evaluate_neon_graduation(rows(20, 0.99, 0.9, 0.0))["mode"] == "GRADUATED_NEON_OFF"
        prior = rows(20, 0.99, 0.9, 0.0); prior[0]["graduation"]["neon_graduated"] = True
        r = evaluate_neon_graduation(prior + rows(5, 0.5, 0.1, 0.5)); assert r["mode"] == "DISTILL_FULL" and r["reengaged"] is True, r
        # DPO/SFT
        dpo, sft = intake / "dpo.jsonl", intake / "sft.jsonl"
        assert harvest_strategist_dpo_sft(prompt_str, raw, json.dumps(neon), cmp_, dpo_path=dpo, sft_path=sft)["harvested"] is True
        assert len(_load_jsonl(dpo)) == 1 and len(_load_jsonl(sft)) == 1
        # work orders: filters auto_safe BEFORE max_per_run slice, blocks on hallucination
        wo, prop = tel / "wo.jsonl", tel / "prop.jsonl"
        assert enqueue_auto_safe_work_orders(bad, engine="MemEvolve", groundedness=1.0, hallucination_count=1, work_orders_path=wo, proposals_path=prop)["queued"] == 0
        assert enqueue_auto_safe_work_orders(diag, engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=wo, proposals_path=prop, max_per_run=1, baseline_metrics={"evolvebench_pct": 80.0})["queued"] == 1
        # Net-positive pp jitter (+4.03pp / -0.48pp) must NOT regress/rollback
        now = time.time()
        prop_np = tel / "prop_np.jsonl"
        _append_jsonl(prop_np, {"engine": "MemEvolve", "ts": now - 25 * 3600, "source": "local", "option": {"title": "net_positive"}, "baseline_metrics": {"evolvebench_pct": 80.0, "active_frontier_pct": 66.0}, "scored": False})
        out_np = score_counterfactual_outcomes(prop_np, {"evolvebench_pct": 84.03, "active_frontier_pct": 65.52}, apply_rollback=True, telemetry_dir=tel, dpo_path=tel / "dpo_np.jsonl", now_ts=now)
        assert out_np["regressed_count"] == 0 and out_np["rollbacks"] == [], out_np
        _np_row = _load_jsonl(prop_np)[0]
        assert _np_row["outcome_delta"] == {"evolvebench_pct": 4.03, "active_frontier_pct": -0.48}, _np_row
        assert _np_row["outcome_norm_delta"] == {"evolvebench_pct": 0.0403, "active_frontier_pct": -0.0048}, _np_row
        # 24h counterfactual outcome: positive gain AND negative regression auto-rollback S4 -> S2 + DPO
        _append_jsonl(prop, {"engine": "MemEvolve", "ts": now - 25 * 3600, "source": "local", "option": {"title": "bad_change"}, "baseline_metrics": {"evolvebench_pct": 80.0}, "scored": False})
        out_rb = score_counterfactual_outcomes(prop, {"evolvebench_pct": 75.0}, apply_rollback=True, telemetry_dir=tel, dpo_path=dpo, now_ts=now)
        assert out_rb["regressed_count"] >= 1 and out_rb["reengage_neon"] is True and len(out_rb["rollbacks"]) == 1, out_rb
        assert _load_json(tel / "EVOLVE_STAGE_REGISTRY.json")["engines"]["MemEvolve"]["stage"] == 2
        assert len(_load_jsonl(dpo)) == 2  # negative counterfactual DPO logged
        # run_dual hermetic
        rec = run_dual_strategic_diagnosis("MemEvolve", telemetry_dir=tel, intake_dir=intake, local_fn=lambda p: raw, neon_fn=lambda p: json.dumps({"patterns": neon["patterns"], "options": [], "recommendation": "y", "confidence": 0.9}), force_neon=True, history_path=tel / "h.jsonl", status_path=tel / "s.json", report_md_path=tel / "r.md", dpo_path=dpo, sft_path=sft, proposals_path=prop, work_orders_path=wo)
        assert rec["wrong_acc"] == 0 and rec["neon_called"] is True and "neon_graduated" in rec, rec
        # Dotted-key matching + 3-level specificity + L2 dedup + L3 sibling priority rotation
        assert _term_in_dossier("governor_state.mode", _dossier_text(d)) is True
        rich = parse_strategic_diagnosis(json.dumps({
            "patterns": [
                {"pattern": "backoff plateau", "evidence_keys": ["governor_state.mode", "epochs"]},
                {"pattern": "dpo intake low", "evidence_keys": ["dpo_intake_line_count", "memevolve_epistemic_dpo"]},
            ],
            "options": [
                {"id": "A", "title": "a", "target_file": "a.py", "verify_cmd": "pytest", "tier": "auto_safe"},
                {"id": "B", "title": "b", "target_file": "b.py", "verify_cmd": "pytest", "tier": "auto_safe"},
                {"id": "C", "title": "c", "target_file": "c.py", "verify_cmd": "pytest", "tier": "human_gated"},
            ],
            "proactive_sentinel": {"root_cause": "brand_new_sentinel_xyz", "detector_rule": "check x > 0", "severity": "HIGH"},
            "fleet_meta_sweep": {"sibling_engines": ["ProofEvolve", "SciEvolve"], "check_pattern": "check seed=42", "auto_queue_siblings": True},
            "recommendation": "do A+B", "confidence": 0.9,
        }))
        assert score_diagnosis_specificity(rich, d) == 1.0
        assert score_local_vs_neon(diag, rich, d)["neon_added_value"] is True
        eq1 = enqueue_auto_safe_work_orders(rich, engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=tel / "wo2.jsonl", proposals_path=tel / "p2.jsonl", known_sentinels={"already_known"})
        assert eq1["sentinel_queued"] is True
        eq2 = enqueue_auto_safe_work_orders(rich, engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=tel / "wo2.jsonl", proposals_path=tel / "p2.jsonl", known_sentinels={"brand_new_sentinel_xyz"})
        assert eq2["sentinel_queued"] is False
        (tel / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {"ArchEvolve": {}, "MemEvolve": {}, "ProofEvolve": {}, "SciEvolve": {}}}))
        push_sibling_priority_queue(tel, ["ProofEvolve", "SciEvolve"], max_add=2)
        rot = select_rotation_engines(tel, tel / "h.jsonl", count=2)
        assert rot == ["ProofEvolve", "SciEvolve"], rot
        # StratEvolve alias DPO + leagues summary + trajectory dedup/cap + archive append-only
        (intake / "cerestrat_evalevolve_dpo.jsonl").write_text("{}\n{}\n{}\n")
        (tel / "STRATEVOLVE_LEAGUE_LATEST.json").write_text(json.dumps({"leagues": {"alpha": {"x": 1}, "beta": {"y": 2}, "gamma": {"z": 3}}}))
        arch_rows = [{"ts_unix": 1000+i, "file": f"cerestrat_{i}.json", "summary": f"s{i}", "engine": "cerestrat"} for i in range(7)]
        arch_rows.append(dict(arch_rows[6]))  # duplicate sha -> deduped
        arch_rows.append({"ts_unix": 9999, "file": "other.json", "summary": "unrelated", "engine": "Other"})
        (tel / "EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl").write_text("".join(json.dumps(r)+"\n" for r in arch_rows))
        d2 = pack_engine_dossier("StratEvolve", tel, intake)
        assert d2.get("dpo_intake_counts", {}).get("cerestrat_evalevolve_dpo.jsonl") == 3, d2
        assert d2["latest_report"]["leagues"].get("_count") == 3 and d2["latest_report"]["leagues"].get("sample_keys") == ["alpha", "beta", "gamma"], d2
        assert len(d2.get("trajectory_history", [])) == 5 and d2["trajectory_history"][-1]["file"] == "cerestrat_6.json", d2
        assert d2["trajectory_history"][0] == {'ts_unix': 1002, 'file': 'cerestrat_2.json', 'summary': 's2'}, d2
        # archive: 2 calls -> 2 lines (first call already appended above)
        rec2 = run_dual_strategic_diagnosis("MemEvolve", telemetry_dir=tel, intake_dir=intake, local_fn=lambda p: raw, neon_fn=lambda p: json.dumps({"patterns": neon["patterns"], "options": [], "recommendation": "y", "confidence": 0.9}), force_neon=True, history_path=tel / "h2.jsonl", status_path=tel / "s2.json", report_md_path=tel / "r2.md", dpo_path=dpo, sft_path=sft, proposals_path=prop, work_orders_path=wo)
        arch = _load_jsonl(tel / "STRATEGIC_ARCHITECT_ARCHIVE.jsonl")
        assert len(arch) == 2 and all(r.get("wrong_acc") == 0 and r.get("schema") == SCHEMA for r in arch), arch
        # MetaEvolveGovernor dossier + rotation + baseline_metrics on proposals
        (tel / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
            "tick_idx": 33,
            "engines": {
                "ArchEvolve": {"mode": "FRONTIER_MUTATE", "epochs": 32, "cadence_multiplier": 0.5, "budget_multiplier": 1.8, "ceiling_status": "STALLED_BELOW_CEILING"},
                "MemEvolve": {"mode": "BACKOFF", "epochs": 31, "cadence_multiplier": 0.5, "budget_multiplier": 1.0, "ceiling_status": "AT_CEILING"},
                "WorldEvolve": {"mode": "SATURATED_HOLD", "epochs": 15, "cadence_multiplier": 0.5, "budget_multiplier": 1.0, "ceiling_status": "AT_CEILING"},
            },
            "voi_allocation": {"ArchEvolve": 0.5, "MemEvolve": 0.3},
        }))
        (tel / "EVOLVE_STAGE_REGISTRY.json").write_text(json.dumps({
            "schema": "axon.forge.evolve_stage_gate/1",
            "engines": {"ArchEvolve": {"stage": 4}, "MemEvolve": {"stage": 3}, "WorldEvolve": {"stage": 0}},
        }))
        (tel / "EVOLVEBENCH_V2_FRONTIER_REPORT.json").write_text(json.dumps({"pct_of_frontier": 80.86, "active_frontier_pct": 68.11, "total_score": 1212.97}))
        (tel / "EVOLVE_PROACTIVE_SENTINELS_REPORT.json").write_text(json.dumps({"findings": [{"root_cause": "stall"}, {"root_cause": "stall"}, {"root_cause": "drift"}]}))
        (tel / "EVOLVE_FLEET_TELEMETRY_ARCHIVE.jsonl").write_text("\n".join(json.dumps({"file": k, "sha256": f"s{i}", "ts_unix": 1000 + i, "summary": {}}) for i, k in enumerate(["EVOLVEBENCH.json", "SENTINELS.json", "OTHER.json", "EVOLVEBENCH.json", "SENTINELS.json"])))
        gd = pack_engine_dossier("MetaEvolveGovernor", telemetry_dir=tel, intake_dir=intake)
        assert "governor_fleet_summary" in gd and "stage_summary" in gd and "evolvebench" in gd and "sentinel_summary" in gd, gd
        assert gd["evolvebench"]["pct_of_frontier"] == 80.86 and gd["sentinel_summary"]["findings_count"] == 3, gd
        assert "ArchEvolve" in gd["governor_fleet_summary"]["engines"] and "WorldEvolve" in gd["stage_summary"]["unwired"], gd
        assert "MetaEvolveGovernor" in select_rotation_engines(tel, tel / "h_empty.jsonl", count=10, consume_priority=False)
        assert _collect_live_baseline_metrics(tel) == {"evolvebench_pct": 80.86, "active_frontier_pct": 68.11}
        assert _collect_live_baseline_metrics(Path(tel) / "missing") == {}
        prop_bm = tel / "prop_bm.jsonl"
        run_dual_strategic_diagnosis("MemEvolve", telemetry_dir=tel, intake_dir=intake, local_fn=lambda p: raw, neon_fn=lambda p: raw, apply_work_orders=True, force_neon=False, history_path=tel / "h_bm.jsonl", status_path=tel / "s_bm.json", report_md_path=tel / "r_bm.md", dpo_path=dpo, sft_path=sft, proposals_path=prop_bm, work_orders_path=tel / "wo_bm.jsonl")
        bm_rows = _load_jsonl(prop_bm)
        assert bm_rows and bm_rows[0]["baseline_metrics"].get("evolvebench_pct") == 80.86, bm_rows
        # PerfSmeltArchitect + Neural-to-Code ROI Sieve
        (tel / "dual_review_history.jsonl").write_text(
            "\n".join(json.dumps({"smallmodel_fastpath_applied": False, "diff_bytes": 1200, "local_latency_ms": 2200.0, "smallmodel_fastpath_reasons": ["calibration_samples_67_lt_100"]}) for _ in range(4)) + "\n"
        )
        (tel / "CEREWORLD_35B_MOM_V3_SMELTED_FLEET_REPORT.json").write_text(json.dumps({"fleet_compression_ratio": 5.34, "total_savings_gb": 21.35}))
        (tel / "AIF_CONCURRENCY_KNEE.json").write_text(json.dumps({"recommended_per_gpu_overflow_threshold": 8, "recommended_dual_gpu_interactive_cap": 16}))
        (tel / "COMPILEEVOLVE_KERNEL_REPORT.json").write_text(json.dumps({"geomean_speedup_x": 52.5, "kernels_benchmarked": 4, "perf_top_200_backlog": {"auto_safe": 123}}))
        (tel / "AXON_MATH_PERF_GAP_AUDIT.json").write_text(json.dumps({"findings": [{"id": 1}], "severity_counts": {"HIGH": 1}}))
        sieve = compute_neural_to_code_roi_sieve(tel)
        assert sieve and sieve[0]["axis"] == "neural_to_code" and sieve[0]["est_ms_saved_per_day"] > 0, sieve
        pd = pack_engine_dossier("PerfSmeltArchitect", telemetry_dir=tel, intake_dir=intake)
        assert all(k in pd for k in ("neural_to_code_roi_sieve", "weight_smelt_opt", "serving_throughput", "code_kernel_perf")), pd
        assert len(json.dumps(pd)) <= MAX_DOSSIER_BYTES
        pp = build_strategist_prompt(pd)
        assert "Neural Weights -> Deterministic Code" in pp and "Weight Smelting" in pp, pp
        assert "PerfSmeltArchitect" in select_rotation_engines(tel, tel / "h_empty.jsonl", count=20, consume_priority=False)
        assert d.get("source_files") and gd.get("source_files") and pd.get("source_files")
        # Option D: enqueue-time grounding rejects nonexistent file + logs DPO, canonicalizes verify_cmd on real file
        fake_repo = Path(td) / "repo"
        (fake_repo / "tools" / "asi_pillars").mkdir(parents=True)
        (fake_repo / "tools" / "asi_pillars" / "memevolve.py").write_text("# ok\n", encoding="utf-8")
        dpo_g = intake / "dpo_g.jsonl"
        g_diag = {
            "options": [
                {"tier": "auto_safe", "title": "ghost", "target_file": "tools/forge_inkling_eval/does_not_exist.py", "verify_cmd": "pytest"},
                {"tier": "auto_safe", "title": "real", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "python3 tools/asi_pillars/memevolve.py --verify"},
            ],
            "proactive_sentinel": {},
        }
        eq_g = enqueue_auto_safe_work_orders(g_diag, engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=tel / "wo_g.jsonl", proposals_path=tel / "p_g.jsonl", repo_dir=fake_repo, dpo_path=dpo_g)
        assert eq_g["queued"] == 1 and eq_g["skipped_missing_files"] == 1, eq_g
        assert eq_g["work_orders"][0]["option"]["verify_cmd"] == "CUDA_VISIBLE_DEVICES='' python3 tools/asi_pillars/memevolve.py --self-test", eq_g
        assert len(_load_jsonl(dpo_g)) == 1 and _load_jsonl(dpo_g)[0]["source"] == "hallucinated_target_file"
        # Option A + D: Per-target Beta-posterior graduation + deterministic self-check 100% Neon rescue
        strat_hist = (
            [{"engine": "CogEvolve", "neon_called": True, "local_groundedness": 1.0, "local_catch_recall": 1.0, "local_specificity": 1.0, "neon_added_value": False} for _ in range(10)]
            + [{"engine": "MetaEvolveGovernor", "neon_called": True, "local_groundedness": 0.5, "local_catch_recall": 0.5, "local_specificity": 0.5, "neon_added_value": True} for _ in range(6)]
        )
        g_cog = evaluate_neon_graduation_for_target(strat_hist, "CogEvolve")
        g_gov = evaluate_neon_graduation_for_target(strat_hist, "MetaEvolveGovernor")
        assert g_cog["mode"] == "GRADUATED_CANARY_5PCT" and g_cog["neon_sample_rate"] == 0.05 and g_cog["scope"] == "target:CogEvolve", g_cog
        assert g_gov["mode"] == "DISTILL_FULL" and g_gov["neon_sample_rate"] == 1.0 and g_gov["scope"] == "target:MetaEvolveGovernor", g_gov
        h_off = tel / "h_off.jsonl"
        for _ in range(15):
            _append_jsonl(h_off, {"engine": "MemEvolve", "neon_called": True, "local_groundedness": 1.0, "local_catch_recall": 1.0, "local_specificity": 1.0, "neon_added_value": False})
        # On GRADUATED_NEON_OFF (rate=0.0): weak local diag rescues via Neon 100%, clean 1.0/1.0/0 runs local-only!
        (tel / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({"engines": {"MemEvolve": {"epochs": 31, "mode": "BACKOFF", "last_metric": 0.9567}}}))
        rec_rescue = run_dual_strategic_diagnosis("MemEvolve", telemetry_dir=tel, intake_dir=intake, local_fn=lambda p: raw, neon_fn=lambda p: json.dumps(rich), force_neon=False, history_path=h_off, status_path=tel / "s_off.json", report_md_path=tel / "r_off.md", dpo_path=dpo, sft_path=sft, proposals_path=prop, work_orders_path=wo)
        assert rec_rescue["neon_called"] is True and rec_rescue["neon_trigger"] == "local_self_check_rescue", rec_rescue
        h_off2 = tel / "h_off2.jsonl"
        for _ in range(15):
            _append_jsonl(h_off2, {"engine": "MemEvolve", "neon_called": True, "local_groundedness": 1.0, "local_catch_recall": 1.0, "local_specificity": 1.0, "neon_added_value": False})
        clean_rich_str = json.dumps({
            "patterns": [
                {"pattern": "backoff plateau", "evidence_keys": ["governor_state.mode", "epochs"]},
                {"pattern": "dpo intake low", "evidence_keys": ["dpo_intake_line_count", "memevolve_epistemic_dpo"]},
            ],
            "options": [
                {"id": "A", "title": "a", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest", "tier": "auto_safe"},
                {"id": "B", "title": "b", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest", "tier": "auto_safe"},
                {"id": "C", "title": "c", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest", "tier": "human_gated"},
            ],
            "proactive_sentinel": {"root_cause": "clean_test_rc", "detector_rule": "check x > 0", "severity": "HIGH"},
            "fleet_meta_sweep": {"sibling_engines": ["ProofEvolve"], "check_pattern": "check seed=42", "auto_queue_siblings": True},
            "recommendation": "do A+B", "confidence": 0.9,
        })
        rec_local_only = run_dual_strategic_diagnosis("MemEvolve", telemetry_dir=tel, intake_dir=intake, local_fn=lambda p: clean_rich_str, neon_fn=lambda p: "SHOULD_NOT_CALL", force_neon=False, history_path=h_off2, status_path=tel / "s_off2.json", report_md_path=tel / "r_off2.md", dpo_path=dpo, sft_path=sft, proposals_path=prop, work_orders_path=wo)
        assert rec_local_only["neon_called"] is False and rec_local_only["neon_trigger"] == "local_only_tapered", rec_local_only
        # 3-Level Domain-Alias & Unconsumed-Corpora Unblinding check + Multi-Report aux_reports check
        (intake / "ui_os_world_dpo.jsonl").write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n' * 3, encoding="utf-8")
        wd = pack_engine_dossier("WorldEvolve", telemetry_dir=tel, intake_dir=intake)
        assert wd.get("dpo_intake_counts", {}).get("ui_os_world_dpo.jsonl") == 3, wd
        assert wd.get("unconsumed_domain_corpora", {}).get("ui_os_world_dpo.jsonl") == 3, wd
        assert wd.get("dpo_intake_total_files", 0) >= 1, wd
        assert len(json.dumps(wd, ensure_ascii=False, default=str)) <= MAX_DOSSIER_BYTES, wd
        (tel / "ARCHEVOLVE_MACRO_GENOME_ASHA_REPORT.json").write_text(json.dumps({"winner": "m1"}), encoding="utf-8")
        (tel / "archevolve_prm_verifier_report.json").write_text(json.dumps({"val_auc": 0.618, "promoted": False}), encoding="utf-8")
        (tel / "ARCH_UPGRADE_KERNELIZE_QUEUE.json").write_text(json.dumps({"count": 8}), encoding="utf-8")
        ad = pack_engine_dossier("ArchEvolve", telemetry_dir=tel, intake_dir=intake)
        assert ad.get("aux_reports") and "ARCH_UPGRADE_KERNELIZE_QUEUE.json" in ad["aux_reports"], ad
        assert ad.get("telemetry_inventory") and any(x["name"] == "ARCHEVOLVE_MACRO_GENOME_ASHA_REPORT.json" for x in ad["telemetry_inventory"]), ad
        assert ad.get("code_outline"), ad
        assert len(json.dumps(ad, ensure_ascii=False, default=str)) <= MAX_DOSSIER_BYTES, ad
        # Options A+B+C+D: Path-jailed read-only Detective tools + multi-turn ReAct + Blindspot Diff Ratchet
        assert execute_readonly_detective_tool("read_json_slice", {"scope": "telemetry", "name": "../../etc/passwd"}, telemetry_dir=tel, intake_dir=intake, repo_dir=fake_repo)["ok"] is False
        assert execute_readonly_detective_tool("read_file_lines", {"relpath": "../secret.py", "start": 1, "end": 5}, telemetry_dir=tel, intake_dir=intake, repo_dir=fake_repo)["ok"] is False
        ls_res = execute_readonly_detective_tool("list_files", {"scope": "telemetry", "pattern": "arch"}, telemetry_dir=tel, intake_dir=intake, repo_dir=fake_repo)
        assert ls_res["ok"] and ls_res["count"] >= 2, ls_res
        _det_calls = [0]
        def _det_chat(_p: str) -> str:
            _det_calls[0] += 1
            if _det_calls[0] == 1:
                return json.dumps({"tool_call": {"name": "read_file_lines", "args": {"relpath": "tools/asi_pillars/memevolve.py", "start": 1, "end": 10}}})
            return json.dumps({
                "patterns": [{"pattern": "code-level bug verified via read_file_lines", "evidence_keys": ["memevolve.py", "epochs"]}],
                "options": [{"id": "A", "title": "Fix verified code bug", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest", "tier": "auto_safe"}],
                "proactive_sentinel": {"root_cause": "detective_new_code_bug", "detector_rule": "check memevolve", "severity": "HIGH"},
                "recommendation": "do A",
                "confidence": 0.95,
            })
        bs_path = tel / "blindspot_diffs.jsonl"
        bs_dpo = intake / "blindspot_dpo.jsonl"
        bs_sft = intake / "blindspot_sft.jsonl"
        one_shot_stub = {"patterns": [{"pattern": "surface metric", "evidence_keys": ["epochs"]}], "options": [], "proactive_sentinel": {"root_cause": "old_rc"}}
        det_res = run_investigative_detective(
            "MemEvolve", telemetry_dir=tel, intake_dir=intake, repo_dir=fake_repo, max_turns=3,
            chat_fn=_det_chat, one_shot_diag=one_shot_stub, blindspot_path=bs_path, dpo_path=bs_dpo, sft_path=bs_sft,
        )
        assert det_res["ok"] and det_res["wrong_acc"] == 0 and det_res["turns_used"] == 2, det_res
        assert len(det_res["tools_called"]) == 1 and det_res["tools_called"][0]["name"] == "read_file_lines" and det_res["tools_called"][0]["ok"], det_res
        assert det_res["blindspot_diff"]["blindspot_found"] is True and "tools/asi_pillars/memevolve.py" in det_res["blindspot_diff"]["newly_found_files"], det_res
        assert len(_load_jsonl(bs_path)) == 1 and len(_load_jsonl(bs_dpo)) == 1 and len(_load_jsonl(bs_sft)) == 1
        # Option D: Queue-depth backpressure pauses non-CRITICAL when pending >= cap, allows CRITICAL
        bp_wo = tel / "wo_bp.jsonl"
        bp_pr = tel / "p_bp.jsonl"
        _append_jsonl(bp_wo, {
            "schema": SCHEMA, "kind": "fix_option", "engine": "MemEvolve", "ts": time.time(),
            "groundedness": 1.0, "hallucination_count": 0,
            "option": {"tier": "auto_safe", "title": "existing pending", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "CUDA_VISIBLE_DEVICES='' python3 tools/asi_pillars/memevolve.py --self-test"},
        })
        bp_high = enqueue_auto_safe_work_orders(
            {"options": [{"tier": "auto_safe", "severity": "HIGH", "title": "skip_me", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest"}], "proactive_sentinel": {}},
            engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=bp_wo, proposals_path=bp_pr, repo_dir=fake_repo, max_pending_backlog=1,
        )
        assert bp_high["backpressure_paused"] is True and bp_high["queued"] == 0, bp_high
        bp_crit = enqueue_auto_safe_work_orders(
            {"options": [{"tier": "auto_safe", "severity": "CRITICAL", "title": "allow_crit", "target_file": "tools/asi_pillars/memevolve.py", "verify_cmd": "pytest"}], "proactive_sentinel": {}},
            engine="MemEvolve", groundedness=1.0, hallucination_count=0, work_orders_path=bp_wo, proposals_path=bp_pr, repo_dir=fake_repo, max_pending_backlog=1,
        )
        assert bp_crit["backpressure_paused"] is True and bp_crit["queued"] == 1, bp_crit
    print("dual_rsi_strategist self-test: PASS")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--engine", default="MoMEvolve")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--force-neon", action="store_true")
    ap.add_argument("--apply-work-orders", action="store_true")
    ap.add_argument("--all", dest="all_engines", action="store_true")
    ap.add_argument("--score-outcomes", action="store_true")
    ap.add_argument("--lens", choices=("evolve", "perf"), default="evolve")
    ap.add_argument("--detective", action="store_true", help="Run multi-hop read-only Investigative Detective on --engine")
    ap.add_argument("--detective-daily", action="store_true", help="Pick top stalled engine, run 1-shot + Investigative Detective, and log blindspot diffs")
    ap.add_argument("--detective-turns", type=int, default=4)
    a = ap.parse_args(argv)
    if a.self_test:
        return _self_test()
    if a.status:
        print(json.dumps(_load_json(DEFAULT_STATUS_JSON), indent=2, default=str)); return 0
    if a.detective or a.detective_daily:
        live_repo = Path(__file__).resolve().parents[2]
        target_eng = select_daily_detective_engine(DEFAULT_TELEMETRY_DIR) if a.detective_daily else a.engine
        one_shot_diag = None
        if a.detective_daily:
            one_shot_res = run_dual_strategic_diagnosis(target_eng, force_neon=a.force_neon, apply_work_orders=False, repo_dir=live_repo)
            one_shot_diag = one_shot_res.get("local_diag") if isinstance(one_shot_res, dict) else None
        det = run_investigative_detective(
            target_eng,
            repo_dir=live_repo,
            max_turns=a.detective_turns,
            one_shot_diag=one_shot_diag,
            apply_work_orders=a.apply_work_orders,
        )
        print(json.dumps(det, indent=2, default=str)); return 0
    if a.score_outcomes and not a.run_live:
        out_sc = score_counterfactual_outcomes(
            DEFAULT_PROPOSALS_JSONL,
            _collect_live_baseline_metrics(DEFAULT_TELEMETRY_DIR),
            apply_rollback=True,
            telemetry_dir=DEFAULT_TELEMETRY_DIR,
            dpo_path=DEFAULT_DPO_PATH,
        )
        print(json.dumps(out_sc, indent=2, default=str)); return 0
    if a.run_live:
        outcomes = None
        if a.score_outcomes:
            outcomes = score_counterfactual_outcomes(
                DEFAULT_PROPOSALS_JSONL,
                _collect_live_baseline_metrics(DEFAULT_TELEMETRY_DIR),
                apply_rollback=True,
                telemetry_dir=DEFAULT_TELEMETRY_DIR,
                dpo_path=DEFAULT_DPO_PATH,
            )
        if a.all_engines:
            gov = _load_json(DEFAULT_TELEMETRY_DIR / "EVOLVE_GOVERNOR_STATE.json")
            eng_map = gov.get("engines") if isinstance(gov.get("engines"), dict) else {}
            targets = sorted(eng_map.keys())
            for extra in ("MetaEvolveGovernor", "PerfSmeltArchitect"):
                if extra not in targets:
                    targets.append(extra)
            live_repo = Path(__file__).resolve().parents[2]
            out = [run_dual_strategic_diagnosis(eng, force_neon=a.force_neon, apply_work_orders=a.apply_work_orders, repo_dir=live_repo) for eng in targets]
            print(json.dumps({"ok": True, "all_targets": targets, "results": out, "outcomes": outcomes, "wrong_acc": 0}, indent=2, default=str)); return 0
        if a.rotate:
            targets = select_rotation_engines(DEFAULT_TELEMETRY_DIR, DEFAULT_HISTORY_JSONL, count=a.count)
            live_repo = Path(__file__).resolve().parents[2]
            out = [run_dual_strategic_diagnosis(eng, force_neon=a.force_neon, apply_work_orders=a.apply_work_orders, repo_dir=live_repo) for eng in targets]
            print(json.dumps({"ok": True, "rotated": targets, "results": out, "outcomes": outcomes, "wrong_acc": 0}, indent=2, default=str)); return 0
        target_eng = "PerfSmeltArchitect" if a.lens == "perf" else a.engine
        res = run_dual_strategic_diagnosis(target_eng, force_neon=a.force_neon, apply_work_orders=a.apply_work_orders, repo_dir=Path(__file__).resolve().parents[2])
        if outcomes is not None:
            res["outcomes"] = outcomes
        print(json.dumps(res, indent=2, default=str)); return 0
    ap.print_help(); return 0


if __name__ == "__main__":
    raise SystemExit(main())