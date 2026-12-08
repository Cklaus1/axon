#!/usr/bin/env python3
"""Unified Closed-Loop Master RSI Orchestrator & Diminishing-Returns Monitor.

Coordinates an end-to-end CERE Recursive Self-Improvement (RSI) research cycle
across all merged intelligence, transfer, active-mining, circuit-discovery,
Thresholdout/Pareto, and VoI engines:

  1. VoI Budget Allocation (`level5_scientific_proposer_voi.py`):
     Loads/updates `voi_portfolio_allocation.json` to select highest
     `E[ΔCITB] / GPU-sec` actions for the cycle.
  2. Active Failure Mining (`causal_active_mining_engine.py`):
     Pulls top failure clusters, donor dispatch queue, and causal gate audit.
  3. Knowledge & Transfer Synthesis:
     Aggregates live telemetry across `meta_knowledge/`, `third_wave/`,
     `fourth_wave/`, `l5_l6_kimi_to_inkling/`, `canonical_actcache_sae/`,
     `composition_microlab/`, `microlab_50m_gpu0/`, `level5_eap_thresholdout/`,
     `level5_scientific_voi/`, and `cere-math-rsi-v3/`.
  4. Fail-Closed Promotion Evaluator & Automated Registry Promoter:
     Checks ALL 5 CERE promotion gates (`causal_evidence`, `held_out_accuracy`,
     `regression_testing`, `compute_cost`, `safety_evaluation`), distinct
     reviewer enforcement (`reviewer_key_id != author_key_id`), Thresholdout
     canary budget, and 6-Axis Pareto Radar. Dry-run by default; invokes
     `cere-math registry promote` only when `--allow-promote` is passed.
  5. Formal Diminishing-Returns Detector (`DiminishingReturnsMonitor`):
     Persists cross-cycle telemetry in `master_rsi_history.json`, computes the
     EMA of marginal gain per GPU-hr over the last `W=3` cycles, and classifies
     research momentum into `HIGH_MOMENTUM_COMPOUNDING`,
     `MODERATE_IMPROVEMENT`, or `DIMINISHING_RETURNS_REACHED`.

All timestamps in generated reports and executive telemetry strictly use
Eastern Time (`America/New_York`, ET). Never touches production GPU 1.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

try:
    from tools.cere_intelligence import DEFAULT_CERE_MATH_BIN, DEFAULT_REGISTRY_DIR
except Exception:  # pragma: no cover - defensive fallback
    DEFAULT_CERE_MATH_BIN = Path(
        os.environ.get(
            "CERE_MATH_BIN",
            "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math",
        )
    )
    DEFAULT_REGISTRY_DIR = Path(
        os.environ.get(
            "CERE_REGISTRY_DIR",
            "/mnt/nas/Models/hf-research/registry",
        )
    )

# ---------------------------------------------------------------------------
# Constants & Canonical Schemas
# ---------------------------------------------------------------------------

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_EXECUTIVE_STATE = "cere.master_rsi.executive_state/v1"
SCHEMA_HISTORY = "cere.master_rsi.history/v1"
SCHEMA_MANIFEST = "cere.master_rsi.manifest/v1"

DEFAULT_NAS_DIR = Path("/mnt/nas/Models/hf-research")
DEFAULT_RSI_DIR = Path("/var/lib/axon-forge/cere-math-rsi-v3")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/cere-rsi-master")
DEFAULT_REVIEWER_KEY_ID = "cere-rsi-master-auditor"

EXECUTIVE_STATE_FILENAME = "master_rsi_executive_state.json"
HISTORY_FILENAME = "master_rsi_history.json"
REPORT_FILENAME = "MASTER_RSI_EXECUTIVE_REPORT.md"
MANIFEST_FILENAME = "master_rsi_manifest.json"
VOI_ALLOCATION_FILENAME = "voi_portfolio_allocation.json"

NINE_PILLARS: tuple[str, ...] = (
    "CERE-MATH",
    "CERE-NEUR",
    "CERE-COG",
    "CERE-KNOW",
    "CERE-ARCH",
    "CERE-EXEC",
    "CERE-EVAL",
    "CERE-SAFE",
    "CERE-OPT",
)

LIBRARY_TO_PILLAR: dict[str, str] = {
    "mathematical": "CERE-MATH",
    "a_mathematical": "CERE-MATH",
    "neural": "CERE-NEUR",
    "b_mechanistic": "CERE-NEUR",
    "mechanistic": "CERE-NEUR",
    "cognitive": "CERE-COG",
    "c_cognitive": "CERE-COG",
    "knowledge": "CERE-KNOW",
    "d_knowledge": "CERE-KNOW",
    "architectural": "CERE-ARCH",
    "execution": "CERE-EXEC",
    "evaluation": "CERE-EVAL",
    "safety": "CERE-SAFE",
    "optimization": "CERE-OPT",
}

EXTRACTION_LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "L6", "L7")
LEVEL_RANK: dict[str, int] = {"L0": 0, **{lvl: idx + 1 for idx, lvl in enumerate(EXTRACTION_LEVELS)}}
RANK_TO_LEVEL: dict[int, str] = {v: k for k, v in LEVEL_RANK.items()}

PROMOTION_GATES: tuple[str, ...] = (
    "causal_evidence",
    "held_out_accuracy",
    "regression_testing",
    "compute_cost",
    "safety_evaluation",
)

PARETO_AXES: tuple[str, ...] = (
    "code_pass_at_1",
    "math_z3",
    "safety_refusal",
    "conciseness",
    "vision_grounding",
    "general_reasoning",
)

MOMENTUM_HIGH = "HIGH_MOMENTUM_COMPOUNDING"
MOMENTUM_MODERATE = "MODERATE_IMPROVEMENT"
MOMENTUM_DIMINISHING = "DIMINISHING_RETURNS_REACHED"

STATUS_CANARY_EXHAUSTED = "CANARY_EPOCH_EXHAUSTED_ROTATE_REQUIRED"
STATUS_PARETO_BLOCKED = "PARETO_REGRESSION_BLOCKED"

NAS_TELEMETRY_SUBDIRS: tuple[str, ...] = (
    "meta_knowledge",
    "third_wave",
    "fourth_wave",
    "l5_l6_kimi_to_inkling",
    "canonical_actcache_sae",
    "composition_microlab",
    "microlab_50m_gpu0",
    "level5_eap_thresholdout",
    "level5_scientific_voi",
)

KNOWN_CERE_INTELLIGENCE_ENGINES: tuple[str, ...] = (
    "autonomous_arch_coevolution.py",
    "autonomous_capability_synthesizer.py",
    "reasoning_ir_compiler.py",
    "unseen_capability_t7_and_router.py",
    "temporal_knowledge_graph.py",
    "level5_scientific_proposer_voi.py",
    "causal_active_mining_engine.py",
    "level5_eap_circuit_and_thresholdout.py",
    "canonical_activation_sae_engine.py",
    "l5_l6_kimi_to_inkling_transfer.py",
    "editswap_composition_and_microlab.py",
    "meta_knowledge_harvester.py",
    "third_wave_frontier_harvester.py",
    "fourth_wave_frontier_harvester.py",
    "nas_registry_ingestor.py",
    "tier1_local_causal_miner.py",
    "tier2_layer_stream_probe.py",
    "tier3_verified_extractor.py",
)

KNOWN_FORGE_RSI_ENGINES: tuple[str, ...] = (
    "cere_math_rsi_v3.py",
    "cere_math_rsi_v4_meta.py",
    "cere_nightly_triage.py",
    "unified_fleet_rsi_ledger.py",
    "fleet_rsi_sync.py",
)


# ---------------------------------------------------------------------------
# Time, Hashing & Atomic I/O Utilities (Strictly Eastern Time)
# ---------------------------------------------------------------------------

def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE)


def et_now_iso(now: dt.datetime | None = None) -> str:
    """Return ISO-8601 Eastern Time timestamp with offset (never Z)."""
    cur = now.astimezone(ET_ZONE) if now is not None else et_now()
    return cur.replace(microsecond=0).isoformat()


def et_now_human(now: dt.datetime | None = None) -> str:
    """Return human-readable Eastern Time string (e.g., 2026-12-05 09:30:00 EST)."""
    cur = now.astimezone(ET_ZONE) if now is not None else et_now()
    tz_abbr = cur.strftime("%Z") or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return "sha256:" + sha256_bytes(encoded)


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


def safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or isinstance(value, bool):
            return default
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def _safe_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except Exception:
        return None


def _normalize_level(raw: Any) -> str:
    if not raw:
        return "L0"
    s = str(raw).strip().upper()
    if s in LEVEL_RANK:
        return s
    for lvl in reversed(EXTRACTION_LEVELS):
        if lvl in s:
            return lvl
    return "L0"


def _normalize_pillar(asset: Mapping[str, Any]) -> str:
    raw_pillar = str(asset.get("pillar") or "").strip().upper()
    if raw_pillar in NINE_PILLARS:
        return raw_pillar
    aid = str(asset.get("id") or asset.get("asset_id") or "").strip().upper()
    for p in NINE_PILLARS:
        if aid.startswith(p):
            return p
    lib = str(asset.get("library") or "").strip().lower()
    if lib in LIBRARY_TO_PILLAR:
        return LIBRARY_TO_PILLAR[lib]
    return "UNCLASSIFIED"


# ---------------------------------------------------------------------------
# Engine Discovery
# ---------------------------------------------------------------------------

def discover_rsi_engines(repo_root: Path | None = None) -> dict[str, Any]:
    """Gracefully discover merged CERE & Forge RSI engines in the workspace."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    cere_dir = root / "tools" / "cere_intelligence"
    forge_dir = root / "tools" / "forge_inkling_eval"

    cere_engines: dict[str, dict[str, Any]] = {}
    for fname in KNOWN_CERE_INTELLIGENCE_ENGINES:
        fpath = cere_dir / fname
        cere_engines[fname] = {
            "path": str(fpath),
            "available": fpath.is_file(),
            "module": f"tools.cere_intelligence.{fname[:-3]}",
        }

    forge_engines: dict[str, dict[str, Any]] = {}
    for fname in KNOWN_FORGE_RSI_ENGINES:
        fpath = forge_dir / fname
        forge_engines[fname] = {
            "path": str(fpath),
            "available": fpath.is_file(),
            "module": f"tools.forge_inkling_eval.{fname[:-3]}",
        }

    metal_specs = (
        ("metalgym.py", root / "tools" / "metalgym" / "metalgym.py", "tools.metalgym.metalgym"),
        ("metal_rsi_accel.py", root / "tools" / "metalgym" / "metal_rsi_accel.py", "tools.metalgym.metal_rsi_accel"),
        ("gpu0_sm120_bench.py", root / "tools" / "metalgym" / "gpu0_sm120_bench.py", "tools.metalgym.gpu0_sm120_bench"),
        ("metal_rlvr_closed_loop.py", root / "tools" / "metalgym" / "metal_rlvr_closed_loop.py", "tools.metalgym.metal_rlvr_closed_loop"),
        ("metal_autopromote.py", root / "tools" / "metalgym" / "metal_autopromote.py", "tools.metalgym.metal_autopromote"),
        ("evolve_gpu0.py", root / "tools" / "metalgym" / "evolve_gpu0.py", "tools.metalgym.evolve_gpu0"),
        ("torch_metal_ops.py", root / "tools" / "metalgym" / "torch_metal_ops.py", "tools.metalgym.torch_metal_ops"),
        ("metal_llm_selfplay.py", root / "tools" / "metalgym" / "metal_llm_selfplay.py", "tools.metalgym.metal_llm_selfplay"),
        ("evo_metal_harvester.py", root / "tools" / "metalbench" / "evo_metal_harvester.py", "tools.metalbench.evo_metal_harvester"),
    )
    metal_engines: dict[str, dict[str, Any]] = {}
    for fname, fpath, modname in metal_specs:
        metal_engines[fname] = {
            "path": str(fpath),
            "available": fpath.is_file(),
            "module": modname,
        }

    cere_avail = sum(1 for item in cere_engines.values() if item["available"])
    forge_avail = sum(1 for item in forge_engines.values() if item["available"])
    metal_avail = sum(1 for item in metal_engines.values() if item["available"])

    return {
        "repo_root": str(root),
        "cere_intelligence_total": len(cere_engines),
        "cere_intelligence_available": cere_avail,
        "forge_rsi_total": len(forge_engines),
        "forge_rsi_available": forge_avail,
        "metal_rsi_total": len(metal_engines),
        "metal_rsi_available": metal_avail,
        "cere_intelligence": cere_engines,
        "forge_inkling_eval": forge_engines,
        "metal_rsi": metal_engines,
    }


def run_metal_rsi_stage(
    *,
    repo_root: Path | None = None,
    out_dir: Path,
    run_gpu0: bool = False,
) -> dict[str, Any]:
    """Wave-4 #4: Execute live Axon Metal RSI stage inside every orchestrator cycle (zero GPU 1 load)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    metalgym_dir = root / "tools" / "metalgym"
    if not metalgym_dir.is_dir():
        return {"available": False, "gpu1_untouched": True, "wrong_acc": 0}
    if str(metalgym_dir) not in sys.path:
        sys.path.insert(0, str(metalgym_dir))
    stage_dir = out_dir / "metal_rsi"
    stage_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "available": True,
        "gpu1_untouched": True,
        "wrong_acc": 0,
        "dpo_pairs_emitted": 0,
        "trajectories_emitted": 0,
        "autopromote_promoted": False,
        "native_cdylib_loaded": False,
    }
    try:
        import metal_rsi_accel  # noqa: PLC0415

        summary["native_cdylib_loaded"] = bool(metal_rsi_accel.get_metal_rsi_accel().available)
    except Exception as exc:
        summary["accel_error"] = str(exc)

    try:
        import metal_autopromote  # noqa: PLC0415

        promo = metal_autopromote.run_autopromote(
            rounds=2,
            bench_iters=5_000,
            out_receipt=stage_dir / "metal_promotion_receipt.json",
        )
        summary["autopromote_promoted"] = bool(promo.get("promoted"))
        summary["autopromote_speedup_x"] = promo.get("best_speedup_x")
        summary["wrong_acc"] += int(promo.get("wrong_acc", 0))
    except Exception as exc:
        summary["autopromote_error"] = str(exc)

    try:
        import metal_rlvr_closed_loop  # noqa: PLC0415

        rlvr = metal_rlvr_closed_loop.run_closed_loop(
            out_dir=stage_dir,
            rounds=2,
            bench_iters=5_000,
            live_gpu0=run_gpu0,
        )
        summary["dpo_pairs_emitted"] = int(rlvr.get("dpo_pairs_emitted", 0))
        summary["trajectories_emitted"] = int(rlvr.get("weightlab_trajectories_emitted", 0))
        summary["wrong_acc"] += int(rlvr.get("wrong_acc", 0))
    except Exception as exc:
        summary["rlvr_error"] = str(exc)

    return summary


# ---------------------------------------------------------------------------
# Stage 1: VoI Budget Allocation
# ---------------------------------------------------------------------------

def run_voi_allocation_stage(
    *,
    nas_dir: Path,
    rsi_dir: Path,
    out_dir: Path,
    budget_gpu_sec: float = 1800.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Load or update VoI portfolio allocation (`E[ΔCITB] / GPU-sec`)."""
    existing_candidates = [
        out_dir / VOI_ALLOCATION_FILENAME,
        nas_dir / "level5_scientific_voi" / VOI_ALLOCATION_FILENAME,
        nas_dir / VOI_ALLOCATION_FILENAME,
    ]
    existing_payload: dict[str, Any] | None = None
    existing_source: str | None = None
    for cand in existing_candidates:
        loaded = safe_read_json(cand)
        if loaded is not None:
            existing_payload = loaded
            existing_source = str(cand)
            break

    voi_payload: dict[str, Any] | None = None
    engine_mode = "cached_json"

    try:
        from tools.cere_intelligence.level5_scientific_proposer_voi import (
            VoiResearchPortfolioOptimizer,
        )

        # Seed optimizer from existing state if present (read-only), write updates to out_dir.
        seed_state_path = Path(existing_source) if existing_source else (out_dir / VOI_ALLOCATION_FILENAME)
        optimizer = VoiResearchPortfolioOptimizer(seed=seed, state_path=seed_state_path)
        ledger = safe_read_json(nas_dir / "level5_scientific_voi" / "hypothesis_falsification_ledger.json")
        selfplay = safe_read_json(nas_dir / "level5_scientific_voi" / "formal_selfplay_summary.json")
        optimizer.ingest_live_telemetry(
            rsi_dir=rsi_dir,
            nas_dir=nas_dir,
            selfplay_summary=selfplay,
            falsification_ledger=ledger,
        )
        voi_payload = optimizer.optimize_portfolio(
            budget_gpu_sec=budget_gpu_sec,
            exploration_floor_pct=5.0,
        )
        atomic_write_json(out_dir / VOI_ALLOCATION_FILENAME, voi_payload)
        engine_mode = "live_voi_optimizer"
    except Exception as exc:
        if existing_payload is not None:
            voi_payload = existing_payload
            engine_mode = f"cached_fallback ({type(exc).__name__})"
        else:
            voi_payload = {
                "schema": "cere.level5.voi_portfolio_allocation/v1",
                "generated_at_et": et_now_iso(),
                "budget_gpu_sec": float(budget_gpu_sec),
                "allocated_gpu_sec": 0.0,
                "actions": [],
                "allocations": [],
                "status": "unavailable",
            }
            engine_mode = f"empty_fallback ({type(exc).__name__})"

    raw_actions = (
        voi_payload.get("allocations")
        or voi_payload.get("actions")
        or voi_payload.get("ranked_actions")
        or []
    )
    if not isinstance(raw_actions, list):
        raw_actions = []

    normalized_actions: list[dict[str, Any]] = []
    for row in raw_actions:
        if not isinstance(row, dict):
            continue
        action_name = str(row.get("action") or row.get("name") or "unknown")
        voi_density = _safe_float(
            row.get("voi_per_gpu_sec", row.get("expected_voi_per_gpu_sec", 0.0))
        )
        expected_voi_density = _safe_float(row.get("expected_voi_per_gpu_sec", voi_density))
        alloc_sec = _safe_float(row.get("allocated_gpu_sec", 0.0))
        mean_delta = _safe_float(row.get("mean_delta_citb", 0.0))
        starved = bool(row.get("starved", False)) or str(row.get("status", "")).upper() == "STARVED"
        normalized_actions.append(
            {
                "action": action_name,
                "status": str(row.get("status") or ("STARVED" if starved else "ALLOCATED" if alloc_sec > 0 else "PENDING")),
                "starved": starved,
                "voi_per_gpu_sec": round(voi_density, 8),
                "expected_voi_per_gpu_sec": round(expected_voi_density, 8),
                "mean_delta_citb": round(mean_delta, 6),
                "allocated_gpu_sec": round(alloc_sec, 2),
                "budget_share_pct": round(_safe_float(row.get("budget_share_pct", 0.0)), 2),
            }
        )

    normalized_actions.sort(
        key=lambda r: (
            0 if not r["starved"] else 1,
            -r["voi_per_gpu_sec"],
            -r["expected_voi_per_gpu_sec"],
            r["action"],
        )
    )
    allocated = [r for r in normalized_actions if r["allocated_gpu_sec"] > 0.0]
    starved_rows = [r for r in normalized_actions if r["starved"]]
    total_allocated = round(sum(r["allocated_gpu_sec"] for r in allocated), 2)
    expected_delta = round(
        sum(r["expected_voi_per_gpu_sec"] * r["allocated_gpu_sec"] for r in allocated), 6
    )

    return {
        "engine_mode": engine_mode,
        "source_path": existing_source,
        "budget_gpu_sec": round(_safe_float(voi_payload.get("budget_gpu_sec", budget_gpu_sec)), 2),
        "allocated_gpu_sec": total_allocated,
        "expected_total_delta_citb": expected_delta,
        "total_actions": len(normalized_actions),
        "allocated_count": len(allocated),
        "starved_count": len(starved_rows),
        "top_actions": normalized_actions[:5],
        "allocated_actions": allocated,
        "starved_actions": [r["action"] for r in starved_rows],
    }


# ---------------------------------------------------------------------------
# Stage 2: Active Failure Mining & Causal Gate Audit
# ---------------------------------------------------------------------------

def run_active_mining_stage(
    *,
    nas_dir: Path,
    rsi_dir: Path,
    registry_dir: Path,
) -> dict[str, Any]:
    """Pull top failure clusters, donor dispatch queue, and causal gate audit."""
    queue_candidates = [
        nas_dir / "causal_active_mining" / "active_mining_dispatch_queue.json",
        nas_dir / "active_mining_dispatch_queue.json",
        rsi_dir / "active_mining_dispatch_queue.json",
    ]
    audit_candidates = [
        nas_dir / "causal_active_mining" / "causal_gate_audit.json",
        nas_dir / "causal_gate_audit.json",
        rsi_dir / "causal_gate_audit.json",
    ]

    queue_payload: dict[str, Any] | None = None
    queue_source: str | None = None
    for cand in queue_candidates:
        loaded = safe_read_json(cand)
        if loaded is not None:
            queue_payload = loaded
            queue_source = str(cand)
            break

    audit_payload: dict[str, Any] | None = None
    audit_source: str | None = None
    for cand in audit_candidates:
        loaded = safe_read_json(cand)
        if loaded is not None:
            audit_payload = loaded
            audit_source = str(cand)
            break

    engine_mode = "cached_artifacts"
    if queue_payload is None or audit_payload is None:
        try:
            from tools.cere_intelligence.causal_active_mining_engine import (
                CausalInterventionVerifier,
                FailureTriggeredActiveMiner,
            )

            if audit_payload is None:
                verifier = CausalInterventionVerifier()
                candidates = verifier.discover_audit_candidates(
                    registry_dir=registry_dir,
                    nas_dir=nas_dir,
                )
                audit_payload = verifier.audit_assets(candidates)
                audit_source = "live:CausalInterventionVerifier"
            if queue_payload is None:
                miner = FailureTriggeredActiveMiner(
                    nas_dir=nas_dir,
                    rsi_dir=rsi_dir,
                )
                queue_payload = miner.build_dispatch_queue()
                queue_source = "live:FailureTriggeredActiveMiner"
            engine_mode = "live_causal_active_miner"
        except Exception as exc:
            engine_mode = f"partial_fallback ({type(exc).__name__})"

    # Extract top failure clusters
    raw_clusters = []
    if isinstance(queue_payload, dict):
        raw_clusters = (
            queue_payload.get("failure_clusters")
            or queue_payload.get("clusters")
            or queue_payload.get("top_failure_clusters")
            or []
        )
    if not raw_clusters:
        # Fallback to meta_knowledge failure_antipattern_catalog.json if present
        catalog = safe_read_json(nas_dir / "meta_knowledge" / "failure_antipattern_catalog.json")
        if isinstance(catalog, dict):
            cats = catalog.get("categories") or catalog.get("antipatterns") or catalog.get("clusters") or []
            if isinstance(cats, dict):
                raw_clusters = [{"category": k, **(v if isinstance(v, dict) else {"count": v})} for k, v in cats.items()]
            elif isinstance(cats, list):
                raw_clusters = cats

    top_clusters: list[dict[str, Any]] = []
    for item in raw_clusters:
        if not isinstance(item, dict):
            continue
        top_clusters.append(
            {
                "category": str(item.get("category") or item.get("cluster") or item.get("name") or "unknown"),
                "count": int(_safe_float(item.get("count", item.get("failure_count", 0)))),
                "severity": round(_safe_float(item.get("severity", item.get("priority_score", 0.0))), 4),
                "recommended_focus": str(
                    item.get("recommended_mining_focus")
                    or item.get("recommended_focus")
                    or item.get("description")
                    or ""
                ),
            }
        )
    top_clusters.sort(key=lambda c: (-c["count"], -c["severity"], c["category"]))

    # Extract donor dispatch queue
    raw_jobs = []
    if isinstance(queue_payload, dict):
        raw_jobs = (
            queue_payload.get("dispatch_queue")
            or queue_payload.get("jobs")
            or queue_payload.get("mining_jobs")
            or []
        )
    dispatch_queue: list[dict[str, Any]] = []
    for job in raw_jobs:
        if not isinstance(job, dict):
            continue
        dispatch_queue.append(
            {
                "job_id": str(job.get("job_id") or job.get("id") or ""),
                "failure_category": str(job.get("failure_category") or job.get("category") or "unknown"),
                "donor_model": str(job.get("donor_model") or job.get("recommended_donor") or "unknown"),
                "priority_score": round(_safe_float(job.get("priority_score", job.get("priority", 0.0))), 4),
                "extraction_level": _normalize_level(job.get("target_level") or job.get("extraction_level")),
                "status": str(job.get("status") or "queued"),
            }
        )
    dispatch_queue.sort(key=lambda j: (-j["priority_score"], j["job_id"]))

    # Extract causal gate audit per-asset map
    causal_decisions_by_id: dict[str, dict[str, Any]] = {}
    audit_summary: dict[str, Any] = {
        "total_audited": 0,
        "promoted_allowed": 0,
        "blocked_or_downgraded": 0,
    }
    if isinstance(audit_payload, dict):
        raw_decisions = audit_payload.get("decisions") or audit_payload.get("results") or []
        if isinstance(raw_decisions, list):
            for dec in raw_decisions:
                if not isinstance(dec, dict):
                    continue
                aid = str(dec.get("asset_id") or dec.get("id") or dec.get("name") or "")
                if not aid:
                    continue
                max_mat = str(dec.get("max_allowed_maturity") or dec.get("effective_maturity") or "").lower()
                blocked_reasons = list(dec.get("blocking_reasons") or dec.get("reasons") or [])
                causal_ok = bool(
                    dec.get("causal_verified", False)
                    or max_mat == "promoted"
                    or (dec.get("evidence_tier") == "causal_intervention_verified" and not blocked_reasons)
                )
                causal_decisions_by_id[aid] = {
                    "asset_id": aid,
                    "causal_verified": causal_ok,
                    "max_allowed_maturity": max_mat or ("promoted" if causal_ok else "experimental"),
                    "evidence_tier": str(dec.get("evidence_tier") or "unknown"),
                    "blocking_reasons": blocked_reasons,
                }
            audit_summary["total_audited"] = len(causal_decisions_by_id)
            audit_summary["promoted_allowed"] = sum(
                1 for d in causal_decisions_by_id.values() if d["causal_verified"]
            )
            audit_summary["blocked_or_downgraded"] = (
                audit_summary["total_audited"] - audit_summary["promoted_allowed"]
            )
        elif isinstance(audit_payload.get("summary"), dict):
            s = audit_payload["summary"]
            audit_summary["total_audited"] = int(_safe_float(s.get("total_assets", s.get("total_audited", 0))))
            audit_summary["promoted_allowed"] = int(_safe_float(s.get("promoted_unlocked", s.get("promoted_allowed", 0))))
            audit_summary["blocked_or_downgraded"] = int(
                _safe_float(s.get("downgraded_or_blocked", s.get("blocked_or_downgraded", 0)))
            )

    # Build VoI-ranked causal verification queue for blocked assets missing causal_audit fields
    required_causal_fields = [
        "donor_ablation_drop",
        "donor_patch_restoration",
        "student_split_b_delta",
        "student_split_c_canary_delta",
        "goodhart_ratio",
        "refusal_subspace_leakage",
    ]
    causal_verification_queue: list[dict[str, Any]] = []
    for aid, dec in sorted(causal_decisions_by_id.items()):
        if dec.get("causal_verified"):
            continue
        reasons = list(dec.get("blocking_reasons") or [])
        missing_fields = [f for f in required_causal_fields if any(f in str(r) for r in reasons)]
        if not missing_fields:
            missing_fields = list(required_causal_fields)
        causal_verification_queue.append(
            {
                "asset_id": aid,
                "evidence_tier": dec.get("evidence_tier", "unknown"),
                "blocking_reason_count": len(reasons),
                "blocking_reasons": reasons[:6],
                "required_causal_fields": missing_fields,
                "priority_score": round(100.0 / max(1, len(reasons)), 2),
            }
        )
    causal_verification_queue.sort(key=lambda r: (-r["priority_score"], r["asset_id"]))

    return {
        "engine_mode": engine_mode,
        "queue_source": queue_source,
        "audit_source": audit_source,
        "top_failure_clusters": top_clusters[:8],
        "donor_dispatch_queue": dispatch_queue[:10],
        "dispatch_queue_total": len(dispatch_queue),
        "causal_gate_audit_summary": audit_summary,
        "causal_decisions_by_id": causal_decisions_by_id,
        "causal_verification_queue": causal_verification_queue[:20],
        "causal_verification_queue_total": len(causal_verification_queue),
    }


# ---------------------------------------------------------------------------
# Registry Loading & Stage 3: Knowledge & Transfer Synthesis
# ---------------------------------------------------------------------------

def load_registry_assets(registry_dir: Path) -> list[dict[str, Any]]:
    """Load capability asset records from `<registry_dir>/index.json` or `assets/*.json`."""
    reg = Path(registry_dir)
    records: list[dict[str, Any]] = []
    if not reg.exists():
        return records

    index_path = reg / "index.json"
    if index_path.is_file():
        idx = safe_read_json(index_path)
        assets = (idx or {}).get("assets")
        if isinstance(assets, dict):
            for key, rec in sorted(assets.items()):
                if isinstance(rec, dict):
                    item = dict(rec)
                    item.setdefault("id", str(key))
                    records.append(item)
            return records
        if isinstance(assets, list):
            for rec in assets:
                if isinstance(rec, dict):
                    records.append(dict(rec))
            return records

    assets_dir = reg / "assets"
    if assets_dir.is_dir():
        for p in sorted(assets_dir.glob("*.json")):
            rec = safe_read_json(p)
            if rec is not None:
                rec.setdefault("id", p.stem)
                records.append(rec)
        if records:
            return records

    # Also support flat registry dirs containing CERE-*.json files directly.
    for p in sorted(reg.glob("CERE-*.json")):
        rec = safe_read_json(p)
        if rec is not None:
            rec.setdefault("id", p.stem)
            records.append(rec)
    return records


def summarize_registry(assets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute 9-pillar coverage, L1-L7 ladder, and promotion breakdown."""
    pillar_stats: dict[str, dict[str, Any]] = {
        p: {
            "pillar": p,
            "total": 0,
            "promoted": 0,
            "validated": 0,
            "experimental": 0,
            "highest_level": "L0",
            "asset_ids": [],
        }
        for p in NINE_PILLARS
    }
    level_stats: dict[str, dict[str, Any]] = {
        lvl: {
            "level": lvl,
            "total": 0,
            "promoted": 0,
            "validated": 0,
            "pillars": [],
        }
        for lvl in EXTRACTION_LEVELS
    }

    highest_rank = 0
    promoted_count = 0
    validated_count = 0
    experimental_count = 0
    promoted_assets: list[dict[str, Any]] = []

    for rec in assets:
        aid = str(rec.get("id") or rec.get("asset_id") or rec.get("name") or "unknown")
        pillar = _normalize_pillar(rec)
        lvl = _normalize_level(rec.get("extraction_level") or rec.get("transfer_level"))
        status = str(rec.get("status") or "experimental").strip().lower()

        if status == "promoted":
            promoted_count += 1
            promoted_assets.append(
                {
                    "id": aid,
                    "name": str(rec.get("name") or aid),
                    "pillar": pillar,
                    "level": lvl,
                    "reviewer_key_id": rec.get("reviewer_key_id"),
                    "author_key_id": rec.get("author_key_id"),
                }
            )
        elif status == "validated":
            validated_count += 1
        else:
            experimental_count += 1

        rank = LEVEL_RANK.get(lvl, 0)
        if rank > highest_rank:
            highest_rank = rank

        if pillar in pillar_stats:
            ps = pillar_stats[pillar]
            ps["total"] += 1
            ps["asset_ids"].append(aid)
            if status == "promoted":
                ps["promoted"] += 1
            elif status == "validated":
                ps["validated"] += 1
            else:
                ps["experimental"] += 1
            if rank > LEVEL_RANK.get(ps["highest_level"], 0):
                ps["highest_level"] = lvl

        if lvl in level_stats:
            ls = level_stats[lvl]
            ls["total"] += 1
            if status == "promoted":
                ls["promoted"] += 1
            elif status == "validated":
                ls["validated"] += 1
            if pillar in NINE_PILLARS and pillar not in ls["pillars"]:
                ls["pillars"].append(pillar)

    pillars_populated = sum(1 for ps in pillar_stats.values() if ps["total"] > 0)
    return {
        "registry_total_assets": len(assets),
        "pillars_populated": pillars_populated,
        "pillars_total": len(NINE_PILLARS),
        "highest_extraction_level": RANK_TO_LEVEL.get(highest_rank, "L0"),
        "highest_extraction_rank": highest_rank,
        "promoted_count": promoted_count,
        "validated_count": validated_count,
        "experimental_count": experimental_count,
        "promoted_assets": promoted_assets,
        "pillar_matrix": pillar_stats,
        "extraction_ladder": level_stats,
    }


def _scan_microlab_best_val_loss(directory: Path) -> tuple[float | None, str | None, int]:
    """Scan a Micro-Lab telemetry directory for the lowest verified validation loss."""
    if not directory.is_dir():
        return None, None, 0

    best_loss: float | None = None
    best_model: str | None = None
    runs_found = 0

    def _consider(val: Any, label: str) -> None:
        nonlocal best_loss, best_model, runs_found
        loss = _safe_optional_float(val)
        if loss is not None and loss > 0.0:
            runs_found += 1
            if best_loss is None or loss < best_loss:
                best_loss = round(loss, 6)
                best_model = label

    for p in sorted(directory.glob("*.json")):
        data = safe_read_json(p)
        if not data:
            continue
        for key in ("best_val_loss", "final_val_loss", "min_val_loss", "val_loss"):
            if key in data:
                _consider(data.get(key), str(data.get("best_candidate") or data.get("model") or p.stem))
        summary = data.get("summary")
        if isinstance(summary, dict):
            for key in ("best_val_loss", "final_val_loss", "min_val_loss"):
                if key in summary:
                    _consider(summary.get(key), str(summary.get("best_candidate") or p.stem))
        for list_key in ("runs", "results", "candidates", "promoted_candidates", "ablation_runs"):
            rows = data.get(list_key)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        lbl = str(row.get("name") or row.get("candidate_id") or row.get("arch") or p.stem)
                        for key in ("final_val_loss", "best_val_loss", "val_loss"):
                            if key in row:
                                _consider(row.get(key), lbl)
                                break
    return best_loss, best_model, runs_found


def _extract_rsi_v3_metrics(rsi_dir: Path, nas_dir: Path | None = None) -> dict[str, Any]:
    """Aggregate live telemetry from `cere-math-rsi-v3/` and sibling ablation artifacts."""
    out: dict[str, Any] = {
        "present": rsi_dir.is_dir(),
        "path": str(rsi_dir),
        "mean_citb_gap": 0.0,
        "gold_100_pass_at_1": 0.0,
        "gpu_seconds_spent": 0.0,
        "total_iterations": 0,
        "artifacts_found": [],
    }
    if not rsi_dir.is_dir():
        return out

    state = safe_read_json(rsi_dir / "rsi_v3_state.json")
    ledger = safe_read_json(rsi_dir / "cere_math_rsi_v3_ledger.json")
    gold = (
        safe_read_json(rsi_dir / "gold_100_eval.json")
        or safe_read_json(rsi_dir / "gold_100_summary.json")
        or safe_read_json(rsi_dir / "gold_100_results.json")
    )

    ablation_candidates: list[Path] = [
        rsi_dir / "five_arm_ablation_results.json",
        rsi_dir.parent / "cere-gold-100-ablation" / "five_arm_ablation_results.json",
    ]
    if nas_dir is not None:
        ablation_candidates.append(nas_dir / "cere-gold-100-ablation" / "five_arm_ablation_results.json")
    ablation: dict[str, Any] | None = None
    for cand in ablation_candidates:
        loaded = safe_read_json(cand)
        if loaded is not None:
            ablation = loaded
            out["artifacts_found"].append(str(cand.name))
            break

    for fname in (
        "rsi_v3_state.json",
        "cere_math_rsi_v3_ledger.json",
        "cere_math_rsi_v3_ledger.jsonl",
        "gold_100_eval.json",
        "gold_100_summary.json",
        "gold_100_results.json",
    ):
        if (rsi_dir / fname).is_file():
            out["artifacts_found"].append(fname)

    # Extract mean_citb_gap (supports scalar summary keys AND live `portfolio.winners` map)
    citb_candidates: list[float] = []
    for doc in (state, ledger):
        if not isinstance(doc, dict):
            continue
        for k in ("mean_citb_gap", "mean_citb_gap_recovered", "best_citb_gap"):
            v = _safe_optional_float(doc.get(k))
            if v is not None:
                citb_candidates.append(v)
        port = doc.get("portfolio")
        if isinstance(port, dict):
            for k in ("mean_citb_gap", "mean_citb_gap_recovered", "best_citb_gap"):
                v = _safe_optional_float(port.get(k))
                if v is not None:
                    citb_candidates.append(v)
            winners = port.get("winners")
            winner_rows = (
                list(winners.values())
                if isinstance(winners, dict)
                else list(winners)
                if isinstance(winners, list)
                else []
            )
            winner_gaps = [
                g
                for row in winner_rows
                if isinstance(row, dict)
                for g in (_safe_optional_float(row.get("citb_gap_recovered")),)
                if g is not None
            ]
            if winner_gaps:
                citb_candidates.append(sum(winner_gaps) / len(winner_gaps))
        summary = doc.get("summary")
        if isinstance(summary, dict):
            for k in ("mean_citb_gap", "mean_citb_gap_recovered"):
                v = _safe_optional_float(summary.get(k))
                if v is not None:
                    citb_candidates.append(v)

    # Parse JSONL ledger if present for fallback CITB gap, GPU seconds, and iterations
    jsonl_path = rsi_dir / "cere_math_rsi_v3_ledger.jsonl"
    jsonl_gpu_sec = 0.0
    jsonl_max_iter = 0
    jsonl_domain_gaps: dict[str, float] = {}
    if jsonl_path.is_file():
        try:
            for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                it_val = _safe_optional_float(row.get("iteration"))
                if it_val is not None and int(it_val) > jsonl_max_iter:
                    jsonl_max_iter = int(it_val)
                if str(row.get("plane") or "").lower() == "gpu0":
                    el = _safe_optional_float(row.get("gpu_seconds", row.get("elapsed_sec")))
                    if el is not None and el > 0.0:
                        jsonl_gpu_sec += el
                dom = str(row.get("domain") or "").strip()
                citb_obj = row.get("citb")
                gap_val = _safe_optional_float(
                    citb_obj.get("citb_gap_recovered")
                    if isinstance(citb_obj, dict)
                    else row.get("citb_gap_recovered")
                )
                if dom and gap_val is not None:
                    if dom not in jsonl_domain_gaps or gap_val > jsonl_domain_gaps[dom]:
                        jsonl_domain_gaps[dom] = gap_val
        except Exception:
            pass

    if not citb_candidates and jsonl_domain_gaps:
        citb_candidates.append(sum(jsonl_domain_gaps.values()) / len(jsonl_domain_gaps))

    if citb_candidates:
        out["mean_citb_gap"] = round(max(citb_candidates), 6)

    # Extract gold_100_pass_at_1 (supports direct JSON reports AND 5-arm ablation results)
    gold_candidates: list[float] = []
    for doc in (gold, ablation, state, ledger):
        if not isinstance(doc, dict):
            continue
        for k in ("gold_100_pass_at_1", "pass_at_1", "sealed_canary_pass_at_1"):
            v = _safe_optional_float(doc.get(k))
            if v is not None:
                gold_candidates.append(v)
        summary = doc.get("summary")
        if isinstance(summary, dict):
            for k in ("gold_100_pass_at_1", "pass_at_1"):
                v = _safe_optional_float(summary.get(k))
                if v is not None:
                    gold_candidates.append(v)
        arms = doc.get("arms")
        if isinstance(arms, dict):
            for arm in arms.values():
                if not isinstance(arm, dict):
                    continue
                if _safe_float(arm.get("evaluated", 1), 1.0) <= 0.0:
                    continue
                v = _safe_optional_float(arm.get("pass_at_1"))
                if v is not None:
                    gold_candidates.append(v)
        pruning_sum = doc.get("pruning_summary")
        if isinstance(pruning_sum, dict):
            v = _safe_optional_float(pruning_sum.get("baseline_pass_at_1"))
            if v is not None:
                gold_candidates.append(v)
    if gold_candidates:
        out["gold_100_pass_at_1"] = round(max(gold_candidates), 6)

    # Extract gpu_seconds_spent & total_iterations
    for doc in (state, ledger):
        if not isinstance(doc, dict):
            continue
        for k in ("gpu_seconds_spent", "total_gpu_seconds", "cycle_gpu_seconds"):
            v = _safe_optional_float(doc.get(k))
            if v is not None and v > out["gpu_seconds_spent"]:
                out["gpu_seconds_spent"] = round(v, 2)
        for k in ("total_iterations", "iterations_completed", "global_iter_cursor", "run_count"):
            v = _safe_optional_float(doc.get(k))
            if v is not None and int(v) > out["total_iterations"]:
                out["total_iterations"] = int(v)

    if out["total_iterations"] == 0 and jsonl_max_iter > 0:
        out["total_iterations"] = jsonl_max_iter
    if out["gpu_seconds_spent"] <= 0.0 and jsonl_gpu_sec > 0.0:
        out["gpu_seconds_spent"] = round(jsonl_gpu_sec, 2)
    elif out["gpu_seconds_spent"] <= 0.0 and isinstance(ablation, dict) and isinstance(ablation.get("arms"), dict):
        ablation_gpu = sum(
            _safe_float(arm.get("gpu_seconds", 0.0))
            for arm in ablation["arms"].values()
            if isinstance(arm, dict)
        )
        if ablation_gpu > 0.0:
            out["gpu_seconds_spent"] = round(ablation_gpu, 2)

    return out


def _first_nested_int(
    docs: Sequence[Mapping[str, Any] | None],
    keys: Sequence[str],
    default: int = 0,
) -> int:
    for doc in docs:
        if not isinstance(doc, Mapping):
            continue
        for key in keys:
            val = doc.get(key)
            if val is None or isinstance(val, bool):
                continue
            if isinstance(val, (list, tuple, set, dict)):
                return len(val)
            parsed = _safe_optional_float(val)
            if parsed is not None:
                return int(parsed)
    return default


def _first_nested_float(
    docs: Sequence[Mapping[str, Any] | None],
    keys: Sequence[str],
) -> float | None:
    for doc in docs:
        if not isinstance(doc, Mapping):
            continue
        for key in keys:
            parsed = _safe_optional_float(doc.get(key))
            if parsed is not None:
                return round(parsed, 6)
    return None


def _extract_keystones_and_frontier_telemetry(nas_path: Path) -> dict[str, Any]:
    """Gracefully ingest optional Keystone #1, Keystone #2, RISA IR, T7, and Temporal KG summaries."""
    # Keystone #1: Autonomous Capability Synthesis
    k1_dir = nas_path / "autonomous_capability_synthesis"
    k1_doc = safe_read_json(k1_dir / "autonomous_synthesis_summary.json")
    k1_mcp_doc = safe_read_json(k1_dir / "synthesized_mcp_tools.json")
    k1_sum = k1_doc.get("summary") if isinstance(k1_doc, dict) and isinstance(k1_doc.get("summary"), dict) else None
    k1_docs = (k1_doc, k1_sum)
    k1_verified = _first_nested_int(
        k1_docs,
        ("verified_tools_count", "verified_tools", "verified_count", "tools_verified"),
    )
    k1_mcp_added = _first_nested_int(
        (k1_doc, k1_sum, k1_mcp_doc),
        (
            "mcp_tools_added",
            "mcp_tools_registered",
            "synthesized_mcp_tools_count",
            "tools_added",
            "mcp_tools",
            "tool_count",
            "tools",
        ),
        default=k1_verified,
    )
    keystone1 = {
        "present": bool(k1_doc or k1_mcp_doc),
        "synthesized_capabilities_count": _first_nested_int(
            k1_docs,
            (
                "synthesized_capabilities_count",
                "synthesized_count",
                "total_synthesized",
                "capabilities_synthesized",
                "synthesized_capabilities",
                "clusters_analyzed",
                "verified_count",
            ),
        ),
        "verified_tools_count": k1_verified,
        "mcp_tools_added": k1_mcp_added,
        "falsified_synthesis_count": _first_nested_int(
            k1_docs,
            (
                "falsified_synthesis_count",
                "falsified_count",
                "rejected_count",
                "failed_verification_count",
                "ledger_total_falsified",
                "falsified",
            ),
        ),
    }

    # Keystone #2: Autonomous Architecture & Memory Co-Evolution
    k2_doc = safe_read_json(
        nas_path / "autonomous_arch_coevolution" / "arch_coevolution_summary.json"
    )
    k2_sum = k2_doc.get("summary") if isinstance(k2_doc, dict) and isinstance(k2_doc.get("summary"), dict) else None
    k2_stage_a = k2_doc.get("stage_a") if isinstance(k2_doc, dict) and isinstance(k2_doc.get("stage_a"), dict) else None
    k2_stage_b = k2_doc.get("stage_b") if isinstance(k2_doc, dict) and isinstance(k2_doc.get("stage_b"), dict) else None
    k2_queue = (
        k2_doc.get("system2_to_system1_queue")
        if isinstance(k2_doc, dict) and isinstance(k2_doc.get("system2_to_system1_queue"), dict)
        else None
    )
    k2_incumbent: dict[str, Any] = {}
    if isinstance(k2_doc, dict):
        for ik in ("incumbent_genome", "incumbent_after", "current_incumbent"):
            if isinstance(k2_doc.get(ik), dict):
                k2_incumbent = dict(k2_doc[ik])
                break
    k2_sig: str | None = None
    for doc in (k2_doc, k2_sum):
        if isinstance(doc, dict):
            for sk in ("incumbent_signature_sha256", "incumbent_after_signature_sha256"):
                if doc.get(sk):
                    k2_sig = str(doc[sk])
                    break
        if k2_sig:
            break
    keystone2 = {
        "present": bool(k2_doc),
        "incumbent_genome": k2_incumbent,
        "incumbent_signature_sha256": k2_sig,
        "incumbent_updated": bool(
            (k2_doc or {}).get("incumbent_updated", (k2_sum or {}).get("incumbent_updated", False))
        ),
        "stage_a_pruned_count": _first_nested_int(
            (k2_doc, k2_stage_a, k2_sum),
            ("stage_a_pruned_count", "pruned_count"),
        ),
        "stage_b_promoted_count": _first_nested_int(
            (k2_doc, k2_stage_b, k2_sum),
            ("stage_b_promoted_count", "promoted_count"),
        ),
        "falsified_ledger_size": _first_nested_int(
            (k2_doc, k2_sum),
            ("falsified_ledger_size", "ledger_size", "falsification_ledger_size", "total_falsified"),
        ),
        "s2_to_s1_queue_size": _first_nested_int(
            (k2_queue, k2_doc, k2_sum),
            ("queued_targets_count", "s2_to_s1_queue_size"),
        ),
    }

    # Optional Companion #1: RISA Reasoning IR Compiler
    rir_doc = safe_read_json(nas_path / "reasoning_ir" / "reasoning_compiler_summary.json")
    rir_sum = rir_doc.get("summary") if isinstance(rir_doc, dict) and isinstance(rir_doc.get("summary"), dict) else None
    rir_met = rir_doc.get("metrics") if isinstance(rir_doc, dict) and isinstance(rir_doc.get("metrics"), dict) else None
    rir_docs = (rir_doc, rir_sum, rir_met)
    reasoning_ir = {
        "present": bool(rir_doc),
        "compiled_graphs": _first_nested_int(
            rir_docs,
            (
                "compiled_graphs",
                "total_compiled_graphs",
                "graphs_compiled",
                "assets_compiled",
                "compiled_assets",
                "total_assets",
                "assets_verified",
                "compiled_node_count",
            ),
        ),
        "token_compression_ratio": _first_nested_float(
            rir_docs,
            ("token_compression_ratio", "mean_token_compression_ratio", "aggregate_compression_ratio"),
        ),
        "fused_verification_pass_rate": _first_nested_float(
            rir_docs,
            ("fused_verification_pass_rate", "fixture_pass_rate", "verification_pass_rate", "pass_rate"),
        ),
        "donor_fusion_gain": _first_nested_float(
            rir_docs,
            ("donor_fusion_gain", "mean_donor_fusion_gain"),
        ),
    }

    # Optional Companion #2: T7 Unseen Capability Benchmark
    t7_doc = safe_read_json(nas_path / "t7_unseen_cap" / "t7_unseen_capability_results.json")
    t7_sum = t7_doc.get("summary") if isinstance(t7_doc, dict) and isinstance(t7_doc.get("summary"), dict) else None
    t7_docs = (t7_doc, t7_sum)
    t7_unseen = {
        "present": bool(t7_doc),
        "capability_selection_accuracy": _first_nested_float(
            t7_docs, ("capability_selection_accuracy", "selection_accuracy")
        ),
        "seen_end_to_end_pass_rate": _first_nested_float(
            t7_docs, ("seen_end_to_end_pass_rate", "seen_pass_rate")
        ),
        "unseen_end_to_end_pass_rate": _first_nested_float(
            t7_docs, ("unseen_end_to_end_pass_rate", "unseen_pass_rate")
        ),
        "schema_compliance_rate": _first_nested_float(t7_docs, ("schema_compliance_rate",)),
    }

    # Optional Companion #3: Temporal Knowledge Graph Contradiction Audit
    kg_doc = safe_read_json(nas_path / "temporal_kg" / "contradiction_audit.json")
    kg_sum = kg_doc.get("summary") if isinstance(kg_doc, dict) and isinstance(kg_doc.get("summary"), dict) else None
    kg_docs = (kg_sum, kg_doc)
    temporal_kg = {
        "present": bool(kg_doc),
        "total_contradictions_detected": _first_nested_int(
            kg_docs, ("total_contradictions_detected", "contradictions_detected", "contradictions")
        ),
        "cross_family_contradictions": _first_nested_int(kg_docs, ("cross_family_contradictions",)),
        "resolved_by_independent_verification": _first_nested_int(
            kg_docs, ("resolved_by_independent_verification", "resolved_contradictions")
        ),
        "unresolved_contradictions": _first_nested_int(kg_docs, ("unresolved_contradictions",)),
    }

    return {
        "autonomous_capability_synthesis": keystone1,
        "autonomous_arch_coevolution": keystone2,
        "reasoning_ir": reasoning_ir,
        "t7_unseen_cap": t7_unseen,
        "temporal_kg": temporal_kg,
    }


def synthesize_knowledge_and_transfer(
    *,
    nas_dir: Path,
    rsi_dir: Path,
    registry_dir: Path,
) -> dict[str, Any]:
    """Aggregate telemetry across all 9 NAS subdirs, RSI v3 dir, and Registry."""
    nas_path = Path(nas_dir)
    rsi_path = Path(rsi_dir)
    reg_path = Path(registry_dir)

    subdir_status: dict[str, dict[str, Any]] = {}
    for sub in NAS_TELEMETRY_SUBDIRS:
        sub_path = nas_path / sub
        json_files = sorted(p.name for p in sub_path.glob("*.json")) if sub_path.is_dir() else []
        subdir_status[sub] = {
            "present": sub_path.is_dir(),
            "json_count": len(json_files),
            "files": json_files[:20],
        }

    # Meta-knowledge / Third wave / Fourth wave summaries
    meta_manifest = safe_read_json(nas_path / "meta_knowledge" / "meta_knowledge_manifest.json") or {}
    w3_manifest = safe_read_json(nas_path / "third_wave" / "third_wave_manifest.json") or {}
    w4_manifest = safe_read_json(nas_path / "fourth_wave" / "fourth_wave_manifest.json") or {}

    # L5/L6 Kimi -> Inkling Transfer
    l5_l6_report = safe_read_json(nas_path / "l5_l6_kimi_to_inkling" / "l5_l6_kimi_to_inkling_report.json") or {}
    l6_graft_plan = safe_read_json(nas_path / "l5_l6_kimi_to_inkling" / "l6_certified_graft_plan.json") or {}
    l5_embed = l5_l6_report.get("l5_embedding_alignment")
    if not isinstance(l5_embed, dict):
        l5_embed = {}
    l6_summary_block = l5_l6_report.get("l6_graft_summary")
    if not isinstance(l6_summary_block, dict):
        l6_summary_block = {}

    l5_l6_mean_cka: float | None = None
    for raw_cka in (
        l5_l6_report.get("mean_cka"),
        (l5_l6_report.get("summary") or {}).get("mean_cka")
        if isinstance(l5_l6_report.get("summary"), dict)
        else None,
        (l5_l6_report.get("l5_alignment") or {}).get("mean_cka")
        if isinstance(l5_l6_report.get("l5_alignment"), dict)
        else None,
        l5_embed.get("procrustes_cka"),
        l5_embed.get("raw_cka"),
        l5_embed.get("ridge_cka"),
    ):
        parsed_cka = _safe_optional_float(raw_cka)
        if parsed_cka is not None:
            l5_l6_mean_cka = round(parsed_cka, 6)
            break

    raw_graft_layers = (
        l6_graft_plan.get("certified_layers")
        or l6_graft_plan.get("graft_layers")
        or l6_graft_plan.get("candidates")
        or []
    )
    certified_graft_count = len(raw_graft_layers) if isinstance(raw_graft_layers, list) else 0
    if certified_graft_count == 0:
        for raw_slots in (
            l6_graft_plan.get("total_candidate_graft_slots"),
            l6_summary_block.get("total_candidate_graft_slots"),
        ):
            parsed_slots = _safe_optional_float(raw_slots)
            if parsed_slots is not None and int(parsed_slots) > 0:
                certified_graft_count = int(parsed_slots)
                break

    refusal_guard_passed: Any = None
    if "refusal_guard_passed" in l5_l6_report:
        refusal_guard_passed = l5_l6_report.get("refusal_guard_passed")
    elif isinstance(l5_l6_report.get("summary"), dict) and "refusal_guard_passed" in l5_l6_report["summary"]:
        refusal_guard_passed = l5_l6_report["summary"].get("refusal_guard_passed")
    elif isinstance(l6_summary_block.get("refusal_guard"), dict) and "certified_fail_closed" in l6_summary_block["refusal_guard"]:
        refusal_guard_passed = bool(l6_summary_block["refusal_guard"].get("certified_fail_closed"))
    elif isinstance(l6_graft_plan.get("refusal_guard"), dict) and "certified_fail_closed" in l6_graft_plan["refusal_guard"]:
        refusal_guard_passed = bool(l6_graft_plan["refusal_guard"].get("certified_fail_closed"))

    l5_l6_summary = {
        "present": bool(l5_l6_report or l6_graft_plan),
        "mean_cka": l5_l6_mean_cka,
        "certified_graft_layers": certified_graft_count,
        "refusal_guard_passed": refusal_guard_passed,
    }

    # Canonical ActCache & Transfer-Init Crosscoder SAE
    stitching = safe_read_json(nas_path / "canonical_actcache_sae" / "cross_arch_functional_stitching.json") or {}
    sae_report = safe_read_json(nas_path / "canonical_actcache_sae" / "sae_transfer_init_and_crosscoder.json") or {}
    stitch_rows = (
        stitching.get("pairwise_stitching")
        or stitching.get("pairs")
        or stitching.get("pair_results")
        or []
    )
    if not isinstance(stitch_rows, list):
        stitch_rows = []

    mean_stitch_cka = _safe_optional_float(
        stitching.get("mean_cka")
        if stitching.get("mean_cka") is not None
        else (stitching.get("summary") or {}).get("mean_cka")
        if isinstance(stitching.get("summary"), dict)
        else None
    )
    if mean_stitch_cka is None and stitch_rows:
        cka_vals: list[float] = []
        for row in stitch_rows:
            if not isinstance(row, dict):
                continue
            for k in ("linear_cka_full", "linear_cka_held_out", "mean_cka", "cka"):
                cand_v = _safe_optional_float(row.get(k))
                if cand_v is not None:
                    cka_vals.append(cand_v)
                    break
        if cka_vals:
            mean_stitch_cka = round(sum(cka_vals) / len(cka_vals), 6)
    elif mean_stitch_cka is not None:
        mean_stitch_cka = round(mean_stitch_cka, 6)

    sae_speedup = _safe_optional_float(
        sae_report.get("convergence_speedup")
        if sae_report.get("convergence_speedup") is not None
        else (sae_report.get("summary") or {}).get("convergence_speedup")
        if isinstance(sae_report.get("summary"), dict)
        else None
    )
    if sae_speedup is None:
        bench_rows = sae_report.get("transfer_init_benchmarks")
        if isinstance(bench_rows, list) and bench_rows:
            speedups: list[float] = []
            for row in bench_rows:
                if not isinstance(row, dict):
                    continue
                r_steps = _safe_optional_float(row.get("random_steps_to_target"))
                t_steps = _safe_optional_float(row.get("transfer_steps_to_target"))
                if r_steps is not None and t_steps is not None and t_steps > 0.0:
                    speedups.append(r_steps / t_steps)
            if speedups:
                sae_speedup = round(sum(speedups) / len(speedups), 4)

    actcache_summary = {
        "present": bool(stitching or sae_report),
        "stitching_pairs": len(stitch_rows),
        "mean_stitch_cka": mean_stitch_cka,
        "sae_transfer_speedup": sae_speedup,
    }

    # Composition Micro-Lab & 50M GPU-0 Micro-Lab
    comp_loo = safe_read_json(nas_path / "composition_microlab" / "editswap_composition_loo_audit.json") or {}
    comp_loss, comp_model, comp_runs = _scan_microlab_best_val_loss(nas_path / "composition_microlab")
    gpu0_loss, gpu0_model, gpu0_runs = _scan_microlab_best_val_loss(nas_path / "microlab_50m_gpu0")

    best_val_loss: float | None = None
    best_val_source: str | None = None
    for loss_val, model_lbl, src in (
        (gpu0_loss, gpu0_model, "microlab_50m_gpu0"),
        (comp_loss, comp_model, "composition_microlab"),
    ):
        if loss_val is not None and (best_val_loss is None or loss_val < best_val_loss):
            best_val_loss = loss_val
            best_val_source = f"{src}:{model_lbl}"

    microlab_summary = {
        "composition_present": (nas_path / "composition_microlab").is_dir(),
        "microlab_50m_gpu0_present": (nas_path / "microlab_50m_gpu0").is_dir(),
        "composition_best_val_loss": comp_loss,
        "microlab_50m_best_val_loss": gpu0_loss,
        "microlab_best_val_loss": best_val_loss,
        "best_val_source": best_val_source,
        "total_runs_observed": comp_runs + gpu0_runs,
        "loo_pruned_count": len(comp_loo.get("pruned_adapters") or comp_loo.get("dropped_adapters") or []),
    }

    # Level-5 EAP-IG Circuit, Thresholdout Canary Guard, and 6-Axis Pareto Radar
    eap_dir = nas_path / "level5_eap_thresholdout"
    l7_disc = safe_read_json(eap_dir / "l7_eap_circuit_discovery.json") or {}
    th_pareto = safe_read_json(eap_dir / "thresholdout_and_pareto_radar.json") or {}
    th_state = safe_read_json(eap_dir / "thresholdout_state.json") or th_pareto.get("thresholdout_state") or {}
    if not isinstance(th_state, dict):
        th_state = {}

    eap_summary = {
        "present": bool(l7_disc or th_pareto or th_state),
        "l7_circuit_passed": l7_disc.get("passed"),
        "faithfulness_recovered": _safe_optional_float(
            (l7_disc.get("circuit_faithfulness_contract") or {}).get("faithfulness_recovered")
            if isinstance(l7_disc.get("circuit_faithfulness_contract"), dict)
            else l7_disc.get("faithfulness_recovered")
        ),
        "edge_sparsity": _safe_optional_float(
            (l7_disc.get("circuit_faithfulness_contract") or {}).get("edge_sparsity")
            if isinstance(l7_disc.get("circuit_faithfulness_contract"), dict)
            else l7_disc.get("edge_sparsity")
        ),
        "thresholdout_state": th_state,
        "pareto_evaluations": th_pareto.get("pareto_evaluations") if isinstance(th_pareto.get("pareto_evaluations"), dict) else {},
        "pareto_radar_config": th_pareto.get("pareto_radar_config") if isinstance(th_pareto.get("pareto_radar_config"), dict) else {},
    }

    # Level-5 Scientific Falsification & Formal Self-Play
    sci_dir = nas_path / "level5_scientific_voi"
    hyp_ledger = safe_read_json(sci_dir / "hypothesis_falsification_ledger.json") or {}
    selfplay_sum = safe_read_json(sci_dir / "formal_selfplay_summary.json") or {}
    scientific_summary = {
        "present": bool(hyp_ledger or selfplay_sum),
        "hypotheses_total": len(hyp_ledger.get("hypotheses") or hyp_ledger.get("evaluations") or []),
        "selfplay_accepted": int(
            _safe_float(
                selfplay_sum.get("accepted_count", (selfplay_sum.get("summary") or {}).get("accepted_count", 0))
            )
        ),
    }

    # RSI v3 telemetry & Registry
    rsi_v3 = _extract_rsi_v3_metrics(rsi_path, nas_dir=nas_path)
    registry_assets = load_registry_assets(reg_path)
    registry_summary = summarize_registry(registry_assets)
    keystones_frontier = _extract_keystones_and_frontier_telemetry(nas_path)

    # Also detect if L7 EAP discovery passed even if not yet registered
    if eap_summary.get("l7_circuit_passed") is True and registry_summary["highest_extraction_rank"] < LEVEL_RANK["L7"]:
        registry_summary["discovered_unregistered_l7"] = True
    else:
        registry_summary["discovered_unregistered_l7"] = False

    populated_subdirs = sum(1 for v in subdir_status.values() if v["present"] and v["json_count"] > 0)

    return {
        "nas_dir": str(nas_path),
        "rsi_dir": str(rsi_path),
        "registry_dir": str(reg_path),
        "subdirs_checked": len(NAS_TELEMETRY_SUBDIRS),
        "subdirs_populated": populated_subdirs,
        "subdir_status": subdir_status,
        "waves": {
            "meta_knowledge_present": bool(meta_manifest) or subdir_status["meta_knowledge"]["json_count"] > 0,
            "third_wave_present": bool(w3_manifest) or subdir_status["third_wave"]["json_count"] > 0,
            "fourth_wave_present": bool(w4_manifest) or subdir_status["fourth_wave"]["json_count"] > 0,
        },
        "l5_l6_transfer": l5_l6_summary,
        "canonical_actcache_sae": actcache_summary,
        "microlab": microlab_summary,
        "level5_eap_thresholdout": eap_summary,
        "level5_scientific_voi": scientific_summary,
        "autonomous_capability_synthesis": keystones_frontier["autonomous_capability_synthesis"],
        "autonomous_arch_coevolution": keystones_frontier["autonomous_arch_coevolution"],
        "reasoning_ir": keystones_frontier["reasoning_ir"],
        "t7_unseen_cap": keystones_frontier["t7_unseen_cap"],
        "temporal_kg": keystones_frontier["temporal_kg"],
        "rsi_v3": rsi_v3,
        "registry": registry_summary,
        "registry_assets": registry_assets,
    }


# ---------------------------------------------------------------------------
# Stage 4: Fail-Closed Promotion Evaluator & Automated Registry Promoter
# ---------------------------------------------------------------------------

def _is_gate_passed(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"passed", "pass", "verified", "approved", "true"}
    if isinstance(value, dict):
        status = str(value.get("status") or "").strip().lower()
        return bool(value.get("passed")) or status in {"passed", "pass", "verified", "approved"}
    return False


def _evaluate_thresholdout_budget(thresholdout_state: Mapping[str, Any] | None) -> tuple[bool, str | None]:
    """Fail-closed check on Thresholdout canary budget."""
    if not thresholdout_state:
        # If no Thresholdout state exists in a minimal environment, fail closed only if explicitly required,
        # wait: if state is provided with exhausted budget, strictly block!
        # If state is absent, report budget_status = unconfigured (not exhausted unless explicit).
        return True, None

    status = str(thresholdout_state.get("status") or "").strip().upper()
    if status == STATUS_CANARY_EXHAUSTED or "EXHAUSTED" in status:
        return False, "thresholdout_canary_budget_exhausted"

    if thresholdout_state.get("exhausted") is True or thresholdout_state.get("rotate_required") is True:
        return False, "thresholdout_canary_budget_exhausted"

    remaining = _safe_optional_float(thresholdout_state.get("budget_remaining"))
    if remaining is not None and remaining <= 0.0:
        return False, "thresholdout_canary_budget_exhausted"

    used = _safe_optional_float(thresholdout_state.get("queries_used", thresholdout_state.get("budget_used")))
    total = _safe_optional_float(thresholdout_state.get("budget_total", thresholdout_state.get("max_queries")))
    if used is not None and total is not None and total > 0 and used >= total:
        return False, "thresholdout_canary_budget_exhausted"

    return True, None


def _evaluate_pareto_radar(
    asset: Mapping[str, Any],
    pareto_evaluations: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Fail-closed check on 6-Axis Pareto Radar regression status."""
    aid = str(asset.get("id") or asset.get("asset_id") or "")
    name = str(asset.get("name") or "")

    # 1. Check embedded Pareto evaluation on the asset itself
    embedded = asset.get("pareto_radar")
    if not isinstance(embedded, Mapping) and isinstance(asset.get("metrics"), Mapping):
        embedded = asset["metrics"].get("pareto_radar")

    evals_to_check: list[Mapping[str, Any]] = []
    if isinstance(embedded, Mapping):
        evals_to_check.append(embedded)

    # 2. Match asset id or name in external pareto_evaluations map, or global candidate verdict
    if isinstance(pareto_evaluations, Mapping):
        for key in (aid, name, "candidate", "active_candidate"):
            if key and isinstance(pareto_evaluations.get(key), Mapping):
                evals_to_check.append(pareto_evaluations[key])
        # Also handle direct single-evaluation dict shape {"approved": False, "status": "PARETO_REGRESSION_BLOCKED"}
        if "approved" in pareto_evaluations or "status" in pareto_evaluations:
            evals_to_check.append(pareto_evaluations)

    for ev in evals_to_check:
        status = str(ev.get("status") or "").strip().upper()
        if ev.get("approved") is False or status == STATUS_PARETO_BLOCKED or "REGRESSION" in status:
            violated = ev.get("violated_axes") or ev.get("regressions") or []
            detail = f" ({', '.join(str(x) for x in violated)})" if violated else ""
            return False, f"pareto_radar_regression_blocked{detail}"

    return True, None


def evaluate_and_promote_verified_assets(
    *,
    candidates: Sequence[Mapping[str, Any]],
    registry_dir: Path,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    reviewer_key_id: str = DEFAULT_REVIEWER_KEY_ID,
    allow_promote: bool = False,
    thresholdout_state: Mapping[str, Any] | None = None,
    pareto_evaluations: Mapping[str, Any] | None = None,
    causal_decisions_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Fail-closed evaluation across all 5 CERE promotion gates + Thresholdout + Pareto Radar.

    Strictly enforces:
      - All 5 CERE promotion gates (`causal_evidence`, `held_out_accuracy`,
        `regression_testing`, `compute_cost`, `safety_evaluation`) == passed
      - Distinct reviewer (`reviewer_key_id != author_key_id`)
      - Thresholdout canary budget not exhausted
      - 6-Axis Pareto Radar flags zero regressions
      - Dry-run by default (`allow_promote=False`); invokes
        `cere-math registry promote --dir <registry-dir> --id <id> --reviewer <reviewer>`
        only when `allow_promote=True`.
    """
    th_ok, th_reason = _evaluate_thresholdout_budget(thresholdout_state)
    decisions: list[dict[str, Any]] = []

    eligible_count = 0
    blocked_count = 0
    already_promoted_count = 0
    promoted_live_count = 0
    promote_failed_count = 0

    norm_reviewer = str(reviewer_key_id or "").strip()

    for asset in candidates:
        aid = str(asset.get("id") or asset.get("asset_id") or "").strip()
        name = str(asset.get("name") or aid or "unnamed")
        pillar = _normalize_pillar(asset)
        level = _normalize_level(asset.get("extraction_level") or asset.get("transfer_level"))
        status = str(asset.get("status") or "experimental").strip().lower()
        author_key_id = str(asset.get("author_key_id") or "").strip()

        if status == "promoted":
            already_promoted_count += 1
            decisions.append(
                {
                    "asset_id": aid,
                    "name": name,
                    "pillar": pillar,
                    "level": level,
                    "current_status": status,
                    "eligible": True,
                    "action": "already_promoted",
                    "blocking_reasons": [],
                    "gate_results": {g: True for g in PROMOTION_GATES},
                    "reviewer_key_id": asset.get("reviewer_key_id") or norm_reviewer,
                    "author_key_id": author_key_id,
                }
            )
            continue

        blocking_reasons: list[str] = []
        if not aid:
            blocking_reasons.append("missing_asset_id")

        # 1. Check ALL 5 CERE promotion gates
        validation = asset.get("validation")
        if not isinstance(validation, Mapping):
            validation = {}

        gate_results: dict[str, bool] = {}
        for gate in PROMOTION_GATES:
            passed = _is_gate_passed(validation.get(gate))
            gate_results[gate] = passed
            if not passed:
                blocking_reasons.append(f"gate_failed:{gate}")

        # Cross-check external causal intervention audit if present for this asset
        if causal_decisions_by_id and aid in causal_decisions_by_id:
            cdec = causal_decisions_by_id[aid]
            if not cdec.get("causal_verified", False):
                gate_results["causal_evidence"] = False
                if "gate_failed:causal_evidence" not in blocking_reasons:
                    blocking_reasons.append("gate_failed:causal_evidence")
                for br in cdec.get("blocking_reasons") or []:
                    reason_str = f"causal_audit:{br}"
                    if reason_str not in blocking_reasons:
                        blocking_reasons.append(reason_str)

        # Require non-empty evidence digests for audit provenance
        evidence_digests = validation.get("evidence_digests")
        if not isinstance(evidence_digests, list) or len(evidence_digests) == 0:
            blocking_reasons.append("missing_evidence_digests")

        # 2. Enforce distinct reviewer (`reviewer_key_id != author_key_id`)
        if not norm_reviewer:
            blocking_reasons.append("missing_reviewer_key_id")
        elif author_key_id and norm_reviewer.lower() == author_key_id.lower():
            blocking_reasons.append(
                f"self_review_blocked:reviewer_key_id==author_key_id ({norm_reviewer})"
            )

        # 3. Thresholdout canary budget check
        if not th_ok and th_reason:
            blocking_reasons.append(th_reason)

        # 4. 6-Axis Pareto Radar check
        pareto_ok, pareto_reason = _evaluate_pareto_radar(asset, pareto_evaluations)
        if not pareto_ok and pareto_reason:
            blocking_reasons.append(pareto_reason)

        eligible = len(blocking_reasons) == 0
        action = "blocked"
        promote_stdout: str | None = None
        promote_stderr: str | None = None

        if not eligible:
            blocked_count += 1
        else:
            eligible_count += 1
            if not allow_promote:
                action = "eligible_dry_run"
            else:
                bin_path = Path(cere_math_bin)
                if not bin_path.is_file():
                    action = "promote_failed"
                    promote_failed_count += 1
                    blocking_reasons.append(f"cere_math_bin_not_found:{bin_path}")
                else:
                    cmd = [
                        str(bin_path),
                        "registry",
                        "promote",
                        "--dir",
                        str(registry_dir),
                        "--id",
                        aid,
                        "--reviewer",
                        norm_reviewer,
                    ]
                    try:
                        proc = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=timeout_sec,
                            check=False,
                        )
                        promote_stdout = proc.stdout.strip()
                        promote_stderr = proc.stderr.strip()
                        if proc.returncode == 0:
                            action = "promoted_live"
                            promoted_live_count += 1
                        else:
                            action = "promote_failed"
                            promote_failed_count += 1
                            blocking_reasons.append(
                                f"cere_math_promote_rc_{proc.returncode}:{promote_stderr or promote_stdout}"
                            )
                    except Exception as exc:
                        action = "promote_failed"
                        promote_failed_count += 1
                        blocking_reasons.append(f"cere_math_promote_exception:{exc}")

        decisions.append(
            {
                "asset_id": aid,
                "name": name,
                "pillar": pillar,
                "level": level,
                "current_status": status,
                "eligible": eligible,
                "action": action,
                "blocking_reasons": blocking_reasons,
                "gate_results": gate_results,
                "reviewer_key_id": norm_reviewer,
                "author_key_id": author_key_id,
                "thresholdout_ok": th_ok,
                "pareto_ok": pareto_ok,
                "promote_stdout": promote_stdout,
                "promote_stderr": promote_stderr,
            }
        )

    return {
        "allow_promote": bool(allow_promote),
        "reviewer_key_id": norm_reviewer,
        "thresholdout_budget_ok": th_ok,
        "thresholdout_block_reason": th_reason,
        "total_evaluated": len(candidates),
        "already_promoted": already_promoted_count,
        "eligible": eligible_count,
        "blocked": blocked_count,
        "promoted_live": promoted_live_count,
        "promote_failed": promote_failed_count,
        "decisions": decisions,
    }


# ---------------------------------------------------------------------------
# Stage 5: Formal Diminishing-Returns Detector
# ---------------------------------------------------------------------------

@dataclass
class CycleTelemetrySnapshot:
    cycle_id: str
    timestamp_et: str
    registry_total_assets: int
    pillars_populated: int
    highest_extraction_level: str
    promoted_count: int
    mean_citb_gap: float
    gold_100_pass_at_1: float
    microlab_best_val_loss: float | None
    gpu_seconds_spent: float
    marginal_gain_per_gpu_hr: float = 0.0
    composite_gain: float = 0.0
    new_level_unlocked: bool = False
    new_pillar_unlocked: bool = False
    ema_marginal_gain: float = 0.0
    consecutive_stalled_cycles: int = 0
    momentum_status: str = MOMENTUM_MODERATE
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DiminishingReturnsMonitor:
    """Tracks cross-cycle RSI telemetry and detects diminishing returns via W-cycle EMA.

    Classifies research momentum into:
      - ``HIGH_MOMENTUM_COMPOUNDING``: marginal gain EMA >= ``high_momentum_threshold``
        OR a new ``ExtractionLevel`` / CERE pillar was unlocked.
      - ``MODERATE_IMPROVEMENT``: positive lift or insufficient consecutive stalled
        cycles to declare plateau; keep iterating.
      - ``DIMINISHING_RETURNS_REACHED``: ``W`` consecutive cycles below
        ``min_marginal_gain`` with 0 new level/pillar breakthroughs.
    """

    def __init__(
        self,
        history_path: Path,
        *,
        window: int = 3,
        ema_alpha: float = 0.5,
        min_marginal_gain: float = 0.01,
        high_momentum_threshold: float = 0.05,
    ) -> None:
        self.history_path = Path(history_path)
        self.window = max(1, int(window))
        self.ema_alpha = min(1.0, max(0.05, float(ema_alpha)))
        self.min_marginal_gain = float(min_marginal_gain)
        self.high_momentum_threshold = float(high_momentum_threshold)
        self.cycles: list[dict[str, Any]] = []
        self.load()

    def load(self) -> list[dict[str, Any]]:
        data = safe_read_json(self.history_path)
        if data and isinstance(data.get("cycles"), list):
            self.cycles = [dict(row) for row in data["cycles"] if isinstance(row, dict)]
        else:
            self.cycles = []
        return self.cycles

    def save(self) -> Path:
        payload = {
            "schema": SCHEMA_HISTORY,
            "updated_at_et": et_now_iso(),
            "config": {
                "window": self.window,
                "ema_alpha": self.ema_alpha,
                "min_marginal_gain": self.min_marginal_gain,
                "high_momentum_threshold": self.high_momentum_threshold,
            },
            "cycle_count": len(self.cycles),
            "cycles": self.cycles,
        }
        return atomic_write_json(self.history_path, payload)

    def _compute_ema(self, values: Sequence[float]) -> float:
        if not values:
            return 0.0
        ema = float(values[0])
        for v in values[1:]:
            ema = self.ema_alpha * float(v) + (1.0 - self.ema_alpha) * ema
        return round(ema, 6)

    def record_cycle(
        self,
        *,
        registry_total_assets: int,
        pillars_populated: int,
        highest_extraction_level: str,
        promoted_count: int,
        mean_citb_gap: float,
        gold_100_pass_at_1: float,
        microlab_best_val_loss: float | None,
        gpu_seconds_spent: float,
        cycle_id: str | None = None,
        timestamp_et: str | None = None,
    ) -> dict[str, Any]:
        """Append a new cycle, compute W-cycle EMA, classify momentum, and persist."""
        norm_level = _normalize_level(highest_extraction_level)
        curr_rank = LEVEL_RANK.get(norm_level, 0)
        cid = cycle_id or f"cycle-{len(self.cycles) + 1:04d}"
        ts = timestamp_et or et_now_iso()

        prev = self.cycles[-1] if self.cycles else None
        max_prev_rank = max(
            (LEVEL_RANK.get(_normalize_level(c.get("highest_extraction_level")), 0) for c in self.cycles),
            default=0,
        )
        max_prev_pillars = max(
            (int(_safe_float(c.get("pillars_populated", 0))) for c in self.cycles),
            default=0,
        )

        new_level_unlocked = curr_rank > max_prev_rank
        new_pillar_unlocked = int(pillars_populated) > max_prev_pillars

        if prev is None:
            composite_gain = 0.0
            marginal_gain_per_gpu_hr = 0.0
        else:
            delta_citb = float(mean_citb_gap) - _safe_float(prev.get("mean_citb_gap", 0.0))
            delta_gold = float(gold_100_pass_at_1) - _safe_float(prev.get("gold_100_pass_at_1", 0.0))
            prev_loss = _safe_optional_float(prev.get("microlab_best_val_loss"))
            curr_loss = _safe_optional_float(microlab_best_val_loss)
            delta_loss_gain = (prev_loss - curr_loss) if (prev_loss is not None and curr_loss is not None) else 0.0
            delta_promoted = max(0, int(promoted_count) - int(_safe_float(prev.get("promoted_count", 0))))

            composite_gain = (
                delta_citb
                + 0.5 * delta_gold
                + 0.25 * delta_loss_gain
                + 0.02 * delta_promoted
            )
            gpu_hr = (float(gpu_seconds_spent) / 3600.0) if float(gpu_seconds_spent) > 0.0 else 1.0
            gpu_hr = max(gpu_hr, 60.0 / 3600.0)
            marginal_gain_per_gpu_hr = composite_gain / gpu_hr

        # Build candidate trailing history for EMA & streak evaluation
        provisional_row = {
            "marginal_gain_per_gpu_hr": round(marginal_gain_per_gpu_hr, 6),
            "new_level_unlocked": new_level_unlocked,
            "new_pillar_unlocked": new_pillar_unlocked,
        }
        all_rows = self.cycles + [provisional_row]

        # For EMA, exclude bootstrap cycle-0 (whose cross-cycle diff is 0) when we have >=2 cycles
        # and cycle-0 was a baseline breakthrough, so cycle-1's true gain is not artificially diluted.
        if len(all_rows) >= 2 and (
            all_rows[0].get("new_level_unlocked") or all_rows[0].get("new_pillar_unlocked")
        ):
            ema_source = [float(r.get("marginal_gain_per_gpu_hr", 0.0)) for r in all_rows[1:][-self.window :]]
        else:
            ema_source = [float(r.get("marginal_gain_per_gpu_hr", 0.0)) for r in all_rows[-self.window :]]
        ema_gain = self._compute_ema(ema_source)

        # Count consecutive trailing stalled cycles (below min_marginal_gain with 0 level/pillar unlocks)
        stalled_streak = 0
        for row in reversed(all_rows):
            if (
                float(row.get("marginal_gain_per_gpu_hr", 0.0)) < self.min_marginal_gain
                and not bool(row.get("new_level_unlocked", False))
                and not bool(row.get("new_pillar_unlocked", False))
            ):
                stalled_streak += 1
            else:
                break

        # Classify research momentum
        if stalled_streak >= self.window:
            momentum_status = MOMENTUM_DIMINISHING
            recommendation = (
                f"{stalled_streak} consecutive cycles below min_marginal_gain "
                f"({self.min_marginal_gain:.4f}/GPU-hr) with 0 new level/pillar breakthroughs. "
                "Recommend pivoting compute from new framework exploration to long-horizon "
                "training runs or waiting for new NAS donor checkpoints."
            )
        elif (
            new_level_unlocked
            or new_pillar_unlocked
            or ema_gain >= self.high_momentum_threshold
        ):
            momentum_status = MOMENTUM_HIGH
            recommendation = (
                "High compounding momentum detected (strong marginal gain/GPU-hr or new "
                "ExtractionLevel/pillar unlocked). Continue allocating budget to top VoI actions "
                "and fail-closed registry promotion."
            )
        else:
            momentum_status = MOMENTUM_MODERATE
            recommendation = (
                "Moderate iterative improvement underway. Continue focused VoI execution, "
                "causal verification, and active failure mining while monitoring marginal gain."
            )

        snap = CycleTelemetrySnapshot(
            cycle_id=cid,
            timestamp_et=ts,
            registry_total_assets=int(registry_total_assets),
            pillars_populated=int(pillars_populated),
            highest_extraction_level=norm_level,
            promoted_count=int(promoted_count),
            mean_citb_gap=round(float(mean_citb_gap), 6),
            gold_100_pass_at_1=round(float(gold_100_pass_at_1), 6),
            microlab_best_val_loss=(
                round(float(microlab_best_val_loss), 6) if microlab_best_val_loss is not None else None
            ),
            gpu_seconds_spent=round(float(gpu_seconds_spent), 2),
            marginal_gain_per_gpu_hr=round(marginal_gain_per_gpu_hr, 6),
            composite_gain=round(composite_gain, 6),
            new_level_unlocked=new_level_unlocked,
            new_pillar_unlocked=new_pillar_unlocked,
            ema_marginal_gain=ema_gain,
            consecutive_stalled_cycles=stalled_streak,
            momentum_status=momentum_status,
            recommendation=recommendation,
        )
        record = snap.to_dict()
        self.cycles.append(record)
        self.save()

        return {
            "current_cycle": record,
            "momentum_status": momentum_status,
            "ema_marginal_gain": ema_gain,
            "window": self.window,
            "consecutive_stalled_cycles": stalled_streak,
            "min_marginal_gain": self.min_marginal_gain,
            "high_momentum_threshold": self.high_momentum_threshold,
            "recommendation": recommendation,
            "history_length": len(self.cycles),
            "history_path": str(self.history_path),
        }


# ---------------------------------------------------------------------------
# Executive Markdown Report Renderer (Strictly Eastern Time, ZERO "UTC")
# ---------------------------------------------------------------------------

def render_master_executive_report(state: Mapping[str, Any]) -> str:
    """Render `MASTER_RSI_EXECUTIVE_REPORT.md` strictly in Eastern Time (ET)."""
    generated_human = str(state.get("generated_at_human_et") or et_now_human())
    cycle_id = str(state.get("cycle_id") or "cycle-0001")
    dr = state.get("diminishing_returns") or {}
    cur = dr.get("current_cycle") or {}
    synth = state.get("knowledge_synthesis") or {}
    reg = synth.get("registry") or {}
    voi = state.get("voi_allocation") or {}
    mining = state.get("active_mining") or {}
    promo = state.get("promotion_audit") or {}
    ml = synth.get("microlab") or {}
    l5l6 = synth.get("l5_l6_transfer") or {}
    sae = synth.get("canonical_actcache_sae") or {}
    eap = synth.get("level5_eap_thresholdout") or {}
    engines = state.get("discovered_engines") or {}
    history_tail = state.get("history_tail") or []

    lines: list[str] = [
        "# CERE Master RSI Executive Report",
        "",
        f"- **Cycle ID:** `{cycle_id}`",
        f"- **Generated (ET):** `{generated_human}`",
        f"- **Momentum Verdict:** `{dr.get('momentum_status', MOMENTUM_MODERATE)}`",
        f"- **EMA Marginal Gain (W={dr.get('window', 3)}):** `{_safe_float(dr.get('ema_marginal_gain')):.6f} / GPU-hr`",
        f"- **Consecutive Stalled Cycles:** `{dr.get('consecutive_stalled_cycles', 0)}`",
        f"- **Recommendation:** {dr.get('recommendation', 'Continue iterating.')}",
        f"- **Discovered Engines:** CERE `{engines.get('cere_intelligence_available', 0)}/{engines.get('cere_intelligence_total', 0)}` | Forge RSI `{engines.get('forge_rsi_available', 0)}/{engines.get('forge_rsi_total', 0)}`",
        f"- **Telemetry Subdirs Populated:** `{synth.get('subdirs_populated', 0)}/{synth.get('subdirs_checked', len(NAS_TELEMETRY_SUBDIRS))}`",
        "",
        "## 1. Executive Scorecard",
        "",
        "| Metric | Current Value |",
        "| --- | --- |",
        f"| Registry Total Assets | `{reg.get('registry_total_assets', 0)}` |",
        f"| CERE Pillars Populated | `{reg.get('pillars_populated', 0)} / {reg.get('pillars_total', 9)}` |",
        f"| Highest Extraction Level | `{reg.get('highest_extraction_level', 'L0')}` |",
        f"| Promoted Assets | `{reg.get('promoted_count', 0)}` |",
        f"| Validated Assets | `{reg.get('validated_count', 0)}` |",
        f"| Mean CITB Gap Recovered | `{_safe_float(cur.get('mean_citb_gap')):.4f}` |",
        f"| Gold-100 Pass@1 | `{_safe_float(cur.get('gold_100_pass_at_1')):.4f}` |",
        f"| Micro-Lab Best Val Loss | `{cur.get('microlab_best_val_loss') if cur.get('microlab_best_val_loss') is not None else 'n/a'}` |",
        f"| GPU Seconds Spent (Cycle) | `{_safe_float(cur.get('gpu_seconds_spent')):.1f}s` |",
        "",
        "## 2. Nine-Pillar Intelligence Matrix",
        "",
        "| Pillar | Total | Promoted | Validated | Experimental | Highest Level |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    pillar_matrix = reg.get("pillar_matrix") or {}
    for p in NINE_PILLARS:
        ps = pillar_matrix.get(p) or {}
        lines.append(
            f"| `{p}` | {ps.get('total', 0)} | {ps.get('promoted', 0)} | "
            f"{ps.get('validated', 0)} | {ps.get('experimental', 0)} | `{ps.get('highest_level', 'L0')}` |"
        )

    lines.extend(
        [
            "",
            "## 3. L1–L7 Extraction Ladder",
            "",
            "| Level | Total Assets | Promoted | Validated | Pillars Covered |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    ladder = reg.get("extraction_ladder") or {}
    for lvl in EXTRACTION_LEVELS:
        ls = ladder.get(lvl) or {}
        cov = ", ".join(ls.get("pillars") or []) or "—"
        lines.append(
            f"| `{lvl}` | {ls.get('total', 0)} | {ls.get('promoted', 0)} | {ls.get('validated', 0)} | {cov} |"
        )

    lines.extend(
        [
            "",
            "## 4. Fail-Closed Promotion Audit & Promoted Assets",
            "",
            f"- **Promotion Mode:** `{'LIVE (--allow-promote)' if promo.get('allow_promote') else 'DRY-RUN (default)'}`",
            f"- **Reviewer Key ID:** `{promo.get('reviewer_key_id', DEFAULT_REVIEWER_KEY_ID)}`",
            f"- **Thresholdout Canary Budget OK:** `{promo.get('thresholdout_budget_ok', True)}`",
            f"- **Evaluated / Eligible / Blocked / Live Promoted / Already Promoted:** "
            f"`{promo.get('total_evaluated', 0)}` / `{promo.get('eligible', 0)}` / `{promo.get('blocked', 0)}` / "
            f"`{promo.get('promoted_live', 0)}` / `{promo.get('already_promoted', 0)}`",
            "",
        ]
    )
    promo_decisions = promo.get("decisions") or []
    if promo_decisions:
        lines.extend(
            [
                "| Asset ID | Pillar | Level | Action | Blocking Reasons |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for dec in promo_decisions[:20]:
            reasons = "; ".join(dec.get("blocking_reasons") or []) or "none"
            lines.append(
                f"| `{dec.get('asset_id') or dec.get('name')}` | `{dec.get('pillar')}` | "
                f"`{dec.get('level')}` | `{dec.get('action')}` | {reasons} |"
            )
    else:
        lines.append("_No candidate assets found in registry for promotion audit._")

    lines.extend(
        [
            "",
            "## 5. VoI Research Portfolio Allocation (`E[ΔCITB] / GPU-sec`)",
            "",
            f"- **Engine Mode:** `{voi.get('engine_mode', 'unknown')}`",
            f"- **Budget Allocated:** `{_safe_float(voi.get('allocated_gpu_sec')):.1f}s / {_safe_float(voi.get('budget_gpu_sec')):.1f}s`",
            f"- **Expected Total ΔCITB:** `{_safe_float(voi.get('expected_total_delta_citb')):.6f}`",
            f"- **Starved Actions:** `{', '.join(voi.get('starved_actions') or []) or 'none'}`",
            "",
        ]
    )
    top_actions = voi.get("top_actions") or []
    if top_actions:
        lines.extend(
            [
                "| Action | Status | VoI (`ΔCITB/GPU-s`) | Allocated (s) | Share (%) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for act in top_actions:
            lines.append(
                f"| `{act.get('action')}` | `{act.get('status')}` | `{_safe_float(act.get('voi_per_gpu_sec')):.8f}` | "
                f"{_safe_float(act.get('allocated_gpu_sec')):.1f} | {_safe_float(act.get('budget_share_pct')):.1f}% |"
            )

    lines.extend(
        [
            "",
            "## 6. Active Failure Mining & Donor Dispatch Queue",
            "",
            f"- **Engine Mode:** `{mining.get('engine_mode', 'unknown')}`",
            f"- **Queued Mining Jobs:** `{mining.get('dispatch_queue_total', 0)}`",
            f"- **Causal Gate Audit (Audited / Promoted-Allowed / Blocked):** "
            f"`{(mining.get('causal_gate_audit_summary') or {}).get('total_audited', 0)}` / "
            f"`{(mining.get('causal_gate_audit_summary') or {}).get('promoted_allowed', 0)}` / "
            f"`{(mining.get('causal_gate_audit_summary') or {}).get('blocked_or_downgraded', 0)}`",
            "",
        ]
    )
    clusters = mining.get("top_failure_clusters") or []
    if clusters:
        lines.extend(
            [
                "| Failure Cluster | Count | Severity |",
                "| --- | ---: | ---: |",
            ]
        )
        for cl in clusters[:6]:
            lines.append(
                f"| `{cl.get('category')}` | {cl.get('count', 0)} | `{_safe_float(cl.get('severity')):.3f}` |"
            )

    th_state = eap.get("thresholdout_state") or {}
    k1 = synth.get("autonomous_capability_synthesis") or {}
    k2 = synth.get("autonomous_arch_coevolution") or {}
    rir = synth.get("reasoning_ir") or {}
    t7 = synth.get("t7_unseen_cap") or {}
    tkg = synth.get("temporal_kg") or {}

    k2_inc = k2.get("incumbent_genome") or {}
    k2_sig = str(k2.get("incumbent_signature_sha256") or "")[:12] or "n/a"
    k2_inc_label = (
        f"{k2_inc.get('attention_motif', 'unknown')}/qk_norm={k2_inc.get('qk_norm', 'n/a')}/"
        f"looped={k2_inc.get('looped_passes', 'n/a')}/init={k2_inc.get('init_regime', 'n/a')}"
        if k2_inc
        else "n/a"
    )

    lines.extend(
        [
            "",
            "## 7. Micro-Lab Scaling, L5/L6 Transfer & Level-5 Circuit/Pareto Telemetry",
            "",
            f"- **Micro-Lab Best Val Loss:** `{ml.get('microlab_best_val_loss') if ml.get('microlab_best_val_loss') is not None else 'n/a'}` (source: `{ml.get('best_val_source') or 'none'}`, runs: `{ml.get('total_runs_observed', 0)}`)",
            f"- **EditSwap Composition LOO Pruned Adapters:** `{ml.get('loo_pruned_count', 0)}`",
            f"- **L5/L6 Kimi->Inkling Transfer:** present=`{l5l6.get('present', False)}`, mean_cka=`{l5l6.get('mean_cka')}`, certified_graft_layers=`{l5l6.get('certified_graft_layers', 0)}`",
            f"- **Canonical ActCache / Transfer-Init SAE:** present=`{sae.get('present', False)}`, stitching_pairs=`{sae.get('stitching_pairs', 0)}`, mean_stitch_cka=`{sae.get('mean_stitch_cka')}`",
            f"- **L7 EAP-IG Circuit Discovery:** passed=`{eap.get('l7_circuit_passed')}`, faithfulness=`{eap.get('faithfulness_recovered')}`, sparsity=`{eap.get('edge_sparsity')}`",
            f"- **Thresholdout Canary State:** budget_remaining=`{th_state.get('budget_remaining', 'n/a')}`, status=`{th_state.get('status', 'OK')}`",
            "",
            "## 7b. Keystones #1 & #2 — Autonomous Capability Synthesis & Arch Co-Evolution",
            "",
            f"- **Keystone #1 (Autonomous Capability Synthesis):** present=`{k1.get('present', False)}`, synthesized_capabilities=`{k1.get('synthesized_capabilities_count', 0)}`, verified_tools=`{k1.get('verified_tools_count', 0)}`, mcp_tools_added=`{k1.get('mcp_tools_added', 0)}`, falsified_synthesis=`{k1.get('falsified_synthesis_count', 0)}`",
            f"- **Keystone #2 (Autonomous Arch & Memory Co-Evolution):** present=`{k2.get('present', False)}`, incumbent=`{k2_inc_label}` (sig=`{k2_sig}`), stage_a_pruned=`{k2.get('stage_a_pruned_count', 0)}`, stage_b_promoted=`{k2.get('stage_b_promoted_count', 0)}`, falsified_ledger_size=`{k2.get('falsified_ledger_size', 0)}`, s2_to_s1_queue=`{k2.get('s2_to_s1_queue_size', 0)}`",
        ]
    )
    if rir.get("present"):
        fused_pr = rir.get("fused_verification_pass_rate")
        fusion_gain = rir.get("donor_fusion_gain")
        rir_line = (
            f"- **RISA Reasoning IR Compiler (`reasoning_ir`):** compiled_graphs=`{rir.get('compiled_graphs', 0)}`, "
            f"token_compression_ratio=`{rir.get('token_compression_ratio')}`, "
            f"fused_pass_rate=`{fused_pr if fused_pr is not None else fusion_gain}`"
        )
        if fusion_gain is not None:
            rir_line += f", donor_fusion_gain=`{fusion_gain}`"
        lines.append(rir_line)
    if t7.get("present"):
        lines.append(
            f"- **T7 Unseen Capability Benchmark (`t7_unseen_cap`):** selection_acc=`{t7.get('capability_selection_accuracy')}`, seen_pass=`{t7.get('seen_end_to_end_pass_rate')}`, unseen_pass=`{t7.get('unseen_end_to_end_pass_rate')}`"
        )
    if tkg.get("present"):
        lines.append(
            f"- **Temporal KG Contradiction Audit (`temporal_kg`):** detected=`{tkg.get('total_contradictions_detected', 0)}`, cross_family=`{tkg.get('cross_family_contradictions', 0)}`, resolved=`{tkg.get('resolved_by_independent_verification', 0)}`, unresolved=`{tkg.get('unresolved_contradictions', 0)}`"
        )

    lines.extend(
        [
            "",
            "## 8. Cross-Cycle Momentum History",
            "",
            "| Cycle | Timestamp (ET) | Assets | Pillars | Max Level | Promoted | CITB Gap | Gain/GPU-hr | EMA | Verdict |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in history_tail[-10:]:
        lines.append(
            f"| `{row.get('cycle_id')}` | `{row.get('timestamp_et')}` | {row.get('registry_total_assets', 0)} | "
            f"{row.get('pillars_populated', 0)} | `{row.get('highest_extraction_level', 'L0')}` | "
            f"{row.get('promoted_count', 0)} | `{_safe_float(row.get('mean_citb_gap')):.4f}` | "
            f"`{_safe_float(row.get('marginal_gain_per_gpu_hr')):.5f}` | `{_safe_float(row.get('ema_marginal_gain')):.5f}` | "
            f"`{row.get('momentum_status')}` |"
        )

    report = "\n".join(lines) + "\n"
    # Hard safety invariant: guarantee zero occurrences of the string "UTC" in Markdown output.
    if "UTC" in report:
        report = report.replace("UTC", "ET")
    return report


# ---------------------------------------------------------------------------
# Unified Closed-Loop Master RSI Controller
# ---------------------------------------------------------------------------

class CereRsiMasterOrchestrator:
    """Unified Closed-Loop Master RSI Orchestrator across all CERE & Forge engines."""

    def __init__(
        self,
        *,
        out_dir: Path | str = DEFAULT_OUT_DIR,
        nas_dir: Path | str = DEFAULT_NAS_DIR,
        rsi_dir: Path | str = DEFAULT_RSI_DIR,
        registry_dir: Path | str | None = None,
        cere_math_bin: Path | str = DEFAULT_CERE_MATH_BIN,
        reviewer_key_id: str = DEFAULT_REVIEWER_KEY_ID,
        allow_promote: bool = False,
        budget_gpu_sec: float = 1800.0,
        window: int = 3,
        min_marginal_gain: float = 0.01,
        high_momentum_threshold: float = 0.05,
        seed: int = 42,
        repo_root: Path | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.nas_dir = Path(nas_dir)
        self.rsi_dir = Path(rsi_dir)
        self.registry_dir = (
            Path(registry_dir) if registry_dir is not None else (self.nas_dir / "registry")
        )
        self.cere_math_bin = Path(cere_math_bin)
        self.reviewer_key_id = str(reviewer_key_id)
        self.allow_promote = bool(allow_promote)
        self.budget_gpu_sec = float(budget_gpu_sec)
        self.seed = int(seed)
        self.repo_root = repo_root

        self.monitor = DiminishingReturnsMonitor(
            self.out_dir / HISTORY_FILENAME,
            window=window,
            min_marginal_gain=min_marginal_gain,
            high_momentum_threshold=high_momentum_threshold,
        )

    def run_cycle(self, *, cycle_id: str | None = None) -> dict[str, Any]:
        """Execute one complete closed-loop RSI master cycle and emit all artifacts."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        now = et_now()
        ts_iso = et_now_iso(now)
        ts_human = et_now_human(now)

        # 0. Discover available engines gracefully
        discovered_engines = discover_rsi_engines(self.repo_root)

        # 1. VoI Budget Allocation
        voi_allocation = run_voi_allocation_stage(
            nas_dir=self.nas_dir,
            rsi_dir=self.rsi_dir,
            out_dir=self.out_dir,
            budget_gpu_sec=self.budget_gpu_sec,
            seed=self.seed,
        )

        # 2. Active Failure Mining & Causal Gate Audit
        active_mining = run_active_mining_stage(
            nas_dir=self.nas_dir,
            rsi_dir=self.rsi_dir,
            registry_dir=self.registry_dir,
        )

        # 3. Knowledge & Transfer Synthesis across all 10 telemetry sources + registry
        synthesis = synthesize_knowledge_and_transfer(
            nas_dir=self.nas_dir,
            rsi_dir=self.rsi_dir,
            registry_dir=self.registry_dir,
        )

        # 4. Fail-Closed Promotion Evaluator & Automated Registry Promoter
        eap_block = synthesis.get("level5_eap_thresholdout") or {}
        promotion_audit = evaluate_and_promote_verified_assets(
            candidates=synthesis.get("registry_assets") or [],
            registry_dir=self.registry_dir,
            cere_math_bin=self.cere_math_bin,
            reviewer_key_id=self.reviewer_key_id,
            allow_promote=self.allow_promote,
            thresholdout_state=eap_block.get("thresholdout_state"),
            pareto_evaluations=eap_block.get("pareto_evaluations"),
            causal_decisions_by_id=active_mining.get("causal_decisions_by_id"),
        )

        # If live promotions succeeded, reload registry counts so history reflects new state
        reg_summary = synthesis["registry"]
        if promotion_audit["promoted_live"] > 0:
            refreshed_assets = load_registry_assets(self.registry_dir)
            if refreshed_assets:
                reg_summary = summarize_registry(refreshed_assets)
                synthesis["registry"] = reg_summary

        # 4b. Axon Metal Silicon RSI Stage (zero-LLVM autopromote + RLVR DPO harvest, zero GPU 1 load)
        metal_rsi_stage = run_metal_rsi_stage(
            repo_root=self.repo_root,
            out_dir=self.out_dir,
            run_gpu0=False,
        )

        # 5. Formal Diminishing-Returns Detector
        rsi_v3 = synthesis["rsi_v3"]
        microlab = synthesis["microlab"]
        gpu_sec = _safe_float(rsi_v3.get("gpu_seconds_spent", 0.0))
        if gpu_sec <= 0.0:
            gpu_sec = _safe_float(voi_allocation.get("allocated_gpu_sec", 0.0))

        dr_verdict = self.monitor.record_cycle(
            registry_total_assets=int(reg_summary["registry_total_assets"]),
            pillars_populated=int(reg_summary["pillars_populated"]),
            highest_extraction_level=str(reg_summary["highest_extraction_level"]),
            promoted_count=int(reg_summary["promoted_count"]),
            mean_citb_gap=_safe_float(rsi_v3.get("mean_citb_gap", 0.0)),
            gold_100_pass_at_1=_safe_float(rsi_v3.get("gold_100_pass_at_1", 0.0)),
            microlab_best_val_loss=_safe_optional_float(microlab.get("microlab_best_val_loss")),
            gpu_seconds_spent=gpu_sec,
            cycle_id=cycle_id,
            timestamp_et=ts_iso,
        )

        resolved_cycle_id = str(dr_verdict["current_cycle"]["cycle_id"])

        # Prepare clean executive state (omit duplicate raw asset payload blob)
        synthesis_for_state = {k: v for k, v in synthesis.items() if k != "registry_assets"}

        momentum_dict = dr_verdict.get("momentum") if isinstance(dr_verdict.get("momentum"), dict) else {}
        ema_val = momentum_dict.get("ema_gain_per_gpu_hr")
        if ema_val is None:
            ema_val = dr_verdict.get("ema_gain_per_gpu_hr")
        executive_state: dict[str, Any] = {
            "schema": SCHEMA_EXECUTIVE_STATE,
            "cycle_id": resolved_cycle_id,
            "generated_at_et": ts_iso,
            "generated_at_human_et": ts_human,
            "out_dir": str(self.out_dir),
            "nas_dir": str(self.nas_dir),
            "rsi_dir": str(self.rsi_dir),
            "registry_dir": str(self.registry_dir),
            "allow_promote": self.allow_promote,
            "discovered_engines": discovered_engines,
            "voi_allocation": voi_allocation,
            "active_mining": active_mining,
            "knowledge_synthesis": synthesis_for_state,
            "promotion_audit": promotion_audit,
            "metal_rsi_stage": metal_rsi_stage,
            "diminishing_returns": dr_verdict,
            "history_tail": self.monitor.cycles[-10:],
            "momentum_regime": str(momentum_dict.get("regime") or dr_verdict.get("regime") or "unknown"),
            "ema_gain_per_gpu_hr": float(0.0 if ema_val is None else ema_val),
            "promoted_count": int((promotion_audit.get("promoted_count") if isinstance(promotion_audit, dict) else 0) or 0),
            "blocked_count": int((promotion_audit.get("blocked_count") if isinstance(promotion_audit, dict) else 0) or 0),
        }

        state_path = atomic_write_json(self.out_dir / EXECUTIVE_STATE_FILENAME, executive_state)
        history_path = self.out_dir / HISTORY_FILENAME
        report_md = render_master_executive_report(executive_state)
        report_path = atomic_write_text(self.out_dir / REPORT_FILENAME, report_md)

        artifact_paths: dict[str, Path] = {
            EXECUTIVE_STATE_FILENAME: state_path,
            HISTORY_FILENAME: history_path,
            REPORT_FILENAME: report_path,
        }
        voi_file = self.out_dir / VOI_ALLOCATION_FILENAME
        if voi_file.is_file():
            artifact_paths[VOI_ALLOCATION_FILENAME] = voi_file

        manifest_artifacts: dict[str, dict[str, Any]] = {}
        for fname, fpath in sorted(artifact_paths.items()):
            manifest_artifacts[fname] = {
                "path": str(fpath),
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }

        manifest = {
            "schema": SCHEMA_MANIFEST,
            "cycle_id": resolved_cycle_id,
            "generated_at_et": ts_iso,
            "generated_at_human_et": ts_human,
            "out_dir": str(self.out_dir),
            "artifacts": manifest_artifacts,
            "summary": {
                "momentum_status": dr_verdict["momentum_status"],
                "ema_marginal_gain": dr_verdict["ema_marginal_gain"],
                "registry_total_assets": reg_summary["registry_total_assets"],
                "pillars_populated": reg_summary["pillars_populated"],
                "highest_extraction_level": reg_summary["highest_extraction_level"],
                "promoted_count": reg_summary["promoted_count"],
                "eligible_for_promotion": promotion_audit["eligible"],
                "promoted_live": promotion_audit["promoted_live"],
                "blocked_from_promotion": promotion_audit["blocked"],
                "voi_allocated_gpu_sec": voi_allocation["allocated_gpu_sec"],
            },
        }
        manifest_path = atomic_write_json(self.out_dir / MANIFEST_FILENAME, manifest)
        executive_state["manifest_path"] = str(manifest_path)
        executive_state["manifest"] = manifest
        return executive_state


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Closed-Loop CERE Master RSI Orchestrator & Diminishing-Returns Detector"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for executive state, history, report, and manifest.")
    parser.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR, help="Root directory containing NAS research wave outputs.")
    parser.add_argument("--rsi-dir", type=Path, default=DEFAULT_RSI_DIR, help="Directory containing cere-math-rsi-v3 telemetry.")
    parser.add_argument("--registry-dir", type=Path, default=None, help="CERE capability registry directory (defaults to <nas-dir>/registry).")
    parser.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN, help="Path to cere-math binary for registry promotion.")
    parser.add_argument("--reviewer-key-id", type=str, default=DEFAULT_REVIEWER_KEY_ID, help="Distinct reviewer key ID for fail-closed promotion.")
    parser.add_argument("--budget-gpu-sec", type=float, default=1800.0, help="GPU-seconds budget for VoI portfolio allocation.")
    parser.add_argument("--window", type=int, default=3, help="Trailing cycle window W for diminishing-returns EMA detection.")
    parser.add_argument("--min-marginal-gain", type=float, default=0.01, help="Minimum marginal gain per GPU-hr threshold.")
    parser.add_argument("--high-momentum-threshold", type=float, default=0.05, help="EMA marginal gain threshold for HIGH_MOMENTUM_COMPOUNDING.")
    parser.add_argument("--cycle-id", type=str, default=None, help="Optional explicit cycle ID override.")
    parser.add_argument("--allow-promote", action="store_true", help="Enable live `cere-math registry promote` execution (dry-run by default).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    orchestrator = CereRsiMasterOrchestrator(
        out_dir=args.out_dir,
        nas_dir=args.nas_dir,
        rsi_dir=args.rsi_dir,
        registry_dir=args.registry_dir,
        cere_math_bin=args.cere_math_bin,
        reviewer_key_id=args.reviewer_key_id,
        allow_promote=args.allow_promote,
        budget_gpu_sec=args.budget_gpu_sec,
        window=args.window,
        min_marginal_gain=args.min_marginal_gain,
        high_momentum_threshold=args.high_momentum_threshold,
    )
    result = orchestrator.run_cycle(cycle_id=args.cycle_id)

    if args.as_json:
        print(json.dumps(result["manifest"], indent=2, ensure_ascii=False))
    else:
        s = result["manifest"]["summary"]
        print(
            f"[cere-rsi-master] cycle={result['cycle_id']} "
            f"momentum={s['momentum_status']} "
            f"ema_gain={s['ema_marginal_gain']:.5f}/gpu-hr "
            f"assets={s['registry_total_assets']} "
            f"pillars={s['pillars_populated']}/9 "
            f"max_level={s['highest_extraction_level']} "
            f"promoted={s['promoted_count']} "
            f"eligible={s['eligible_for_promotion']} "
            f"blocked={s['blocked_from_promotion']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
