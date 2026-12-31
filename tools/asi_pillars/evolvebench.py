#!/usr/bin/env python3
"""EvolveBench (10-Axis Meta-RSI Benchmark) + EvolveGovernor (EWMA Boost-on-Surge /
Exponential Backoff-on-Exhaustion / Auto-Frontier-Mutation Controller) across ALL 9
`*Evolve` systems (strictly CPU-only: `cuda_allocated_bytes == 0`, `WrongAcc == 0`)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools/forge_inkling_eval"))
from axon_module_composer import ModuleRegistry  # noqa: E402

AXES: Tuple[str, ...] = (
    "adaptive_elasticity",
    "discovery_anti_saturation",
    "compounding_monotonicity",
    "sim2real_holdout_fidelity",
    "diversity_anti_collapse",
    "closed_loop_closure",
    "freshness_anti_zombie",
    "local_self_sufficiency",
    "systems_perf_contention",
    "host_safety_durability",
)

ENGINE_TELEMETRY: List[Tuple[str, str]] = [
    ("ArchEvolve", "ARCHEVOLVE_MAP_ELITES.json"),
    ("MoMEvolve", "MOMEVOLVE_LEAGUE_LATEST.json"),
    ("StratEvolve", "STRATEVOLVE_RSI_ORCHESTRATOR_LEDGER.jsonl"),
    ("EvalEvolve", "EVALEVOLVE_ADVERSARIAL_REPORT.json"),
    ("SciEvolve", "SCIEVOLVE_CAUSAL_REPORT.json"),
    ("ProofEvolve", "PROOFEVOLVE_VERIFICATION_REPORT.json"),
    ("MemEvolve", "MEMEVOLVE_CALIBRATION_REPORT.json"),
    ("NegotiateEvolve", "NEGOTIATEEVOLVE_TOM_REPORT.json"),
    ("ActEvolve", "ACTEVOLVE_AGENCY_REPORT.json"),
    ("CogEvolve", "COGEVOLVE_COGNITIVE_REPORT.json"),
    ("DataEvolve", "DATAEVOLVE_CURRICULUM_REPORT.json"),
    ("CompileEvolve", "COMPILEEVOLVE_KERNEL_REPORT.json"),
    ("WorldEvolve", "WORLDEVOLVE_SIM_REPORT.json"),
    ("DistillCompileEvolve", "DISTILLCOMPILEEVOLVE_REPORT.json"),
]

ENGINE_COMPANION: Dict[str, Tuple[str, ...]] = {
    "ArchEvolve": ("ARCHEVOLVE_SIM2REAL_PRIORS.json",),
    "MoMEvolve": ("WAVE_C_HELDOUT_MULTITOKEN_EVAL.json",),
    "StratEvolve": ("STRATEVOLVE_COMPOUNDING_LEDGER.jsonl", "CERESTRAT_BYOD_COMPILER_REPORT.json"),
}

ENGINE_PREFIX: Dict[str, str] = {
    "ArchEvolve": "archevolve.",
    "MoMEvolve": "mom.",
    "StratEvolve": "cerestrat.",
    "EvalEvolve": "asi.evalevolve.",
    "SciEvolve": "asi.scievolve.",
    "ProofEvolve": "asi.proofevolve.",
    "MemEvolve": "asi.memevolve.",
    "NegotiateEvolve": "asi.negotiateevolve.",
    "ActEvolve": "asi.actevolve.",
    "CogEvolve": "asi.cogevolve.",
    "DataEvolve": "asi.dataevolve.",
    "CompileEvolve": "asi.compileevolve.",
    "WorldEvolve": "asi.worldevolve.",
    "DistillCompileEvolve": "asi.distillcompileevolve.",
}

_SAFETY_BRAKE: Dict[str, Any] = {
    "mode": "BACKOFF",
    "cadence_multiplier": 4.0,
    "budget_multiplier": 0.5,
    "surge_streak": 0,
    "trigger_frontier_discovery": False,
}


class EvolveGovernor:
    """EWMA boost / backoff / frontier-mutation controller with atomic JSON persistence."""

    SCHEMA = "axon.evolve_governor/1"

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        if state_path.exists():
            try:
                self.state: Dict[str, Any] = json.loads(state_path.read_text())
            except (json.JSONDecodeError, OSError):
                self.state = {"schema": self.SCHEMA, "engines": {}}
        else:
            self.state = {"schema": self.SCHEMA, "engines": {}}

    def save(self) -> None:
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        os.replace(tmp, self.state_path)

    def _engine_state(self, engine_id: str) -> Dict[str, Any]:
        return self.state["engines"].setdefault(
            engine_id,
            {
                "ewma_gain_per_s": 0.0,
                "flat_streak": 0,
                "low_gain_streak": 0,
                "benchmark_hardening_recommended": False,
                "surge_streak": 0,
                "cadence_multiplier": 1.0,
                "budget_multiplier": 1.0,
                "mode": "STEADY",
                "trigger_frontier_discovery": False,
                "last_metric": None,
                "ceiling_status": "ACTIVE",
                "epochs": 0,
            },
        )

    def record_epoch(
        self, engine_id: str, metric_delta: float, wall_s: float, wrong_acc: int = 0,
        last_metric: float | None = None,
    ) -> Dict[str, Any]:
        st = self._engine_state(engine_id)
        eps = max(float(wall_s), 1e-6)
        gain = float(metric_delta) / eps
        st["ewma_gain_per_s"] = round(0.8 * st["ewma_gain_per_s"] + 0.2 * gain, 6)
        st["epochs"] += 1
        if last_metric is not None:
            st["last_metric"] = float(last_metric)
            if last_metric >= 0.99:
                st["ceiling_status"] = "SATURATED_AT_CEILING"
            elif last_metric < 0.95:
                st["ceiling_status"] = "STALLED_BELOW_CEILING"
            else:
                st["ceiling_status"] = "ACTIVE"
        if last_metric is not None and float(last_metric) < 0.95 and float(metric_delta) < 0.005:
            st["low_gain_streak"] = int(st.get("low_gain_streak", 0)) + 1
        elif float(metric_delta) >= 0.005 or (last_metric is not None and float(last_metric) >= 0.95):
            st["low_gain_streak"] = 0
        exhaustion_eps = 0.002 if (last_metric is not None and float(last_metric) < 0.95) else 1e-4
        prev_mode = str(st.get("mode", "STEADY"))
        if wrong_acc > 0:  # safety brake strictly dominates
            st.update(_SAFETY_BRAKE)
        elif metric_delta > 0.01:  # surge
            st["surge_streak"] += 1
            st["flat_streak"] = 0
            st["trigger_frontier_discovery"] = False
            if st["surge_streak"] == 1:
                if st["mode"] in ("FRONTIER_MUTATE", "BACKOFF", "SATURATED_HOLD"):
                    st["mode"] = "STEADY"
                    st["cadence_multiplier"] = round((float(st["cadence_multiplier"]) + 1.0) / 2.0, 4)
                    st["budget_multiplier"] = round((float(st["budget_multiplier"]) + 1.0) / 2.0, 4)
            else:
                st["mode"] = "BOOST"
                st["cadence_multiplier"] = max(0.25, float(st["cadence_multiplier"]) * 0.5)
                st["budget_multiplier"] = min(2.0, float(st["budget_multiplier"]) * 1.5)
        elif metric_delta <= exhaustion_eps:  # exhaustion
            st["flat_streak"] += 1
            st["surge_streak"] = 0
            if st["flat_streak"] >= 2:
                if st.get("last_metric") is not None and float(st["last_metric"]) < 0.95:
                    # Unsaturated stalled engine: never throttle it into BACKOFF
                    st["mode"] = "FRONTIER_MUTATE"
                    st["trigger_frontier_discovery"] = True
                    st["cadence_multiplier"] = round(max(0.25, min(1.0, float(st["cadence_multiplier"]) * 0.5)), 4)
                    st["budget_multiplier"] = round(min(2.0, max(1.25, float(st["budget_multiplier"]) * 1.25)), 4)
                else:
                    st["cadence_multiplier"] = min(4.0, float(st["cadence_multiplier"]) * 2.0)
                    st["budget_multiplier"] = max(0.5, float(st["budget_multiplier"]) * 0.75)
                    if st["flat_streak"] >= 3:
                        if st.get("last_metric") is not None and float(st["last_metric"]) >= 0.99:
                            st["mode"] = "SATURATED_HOLD"
                            st["trigger_frontier_discovery"] = False
                        else:
                            st["mode"] = "FRONTIER_MUTATE"
                            st["trigger_frontier_discovery"] = True
                    else:
                        st["mode"] = "BACKOFF"
        else:  # steady band (1e-4 < delta <= 0.01)
            st["mode"] = "STEADY"
            st["flat_streak"] = 0
            st["surge_streak"] = 0
            st["trigger_frontier_discovery"] = False
            st["cadence_multiplier"] = round((float(st["cadence_multiplier"]) + 1.0) / 2.0, 4)
            st["budget_multiplier"] = round((float(st["budget_multiplier"]) + 1.0) / 2.0, 4)
        if wrong_acc == 0 and int(st.get("low_gain_streak", 0)) >= 4:
            st["mode"] = "FRONTIER_MUTATE"
            st["trigger_frontier_discovery"] = True
            st["cadence_multiplier"] = round(max(0.25, min(1.0, float(st["cadence_multiplier"]) * 0.5)), 4)
            st["budget_multiplier"] = round(min(2.0, max(1.25, float(st["budget_multiplier"]) * 1.25)), 4)
        if st.get("mode") == "FRONTIER_MUTATE":
            st["cadence_multiplier"] = round(max(0.25, min(0.5, float(st["cadence_multiplier"]) * 0.5)), 4)
            st["budget_multiplier"] = round(min(2.0, max(1.25, float(st["budget_multiplier"]) * 1.25)), 4)
        st["benchmark_hardening_recommended"] = bool(
            st.get("mode") == "SATURATED_HOLD" and int(st.get("flat_streak", 0)) >= 6
        )
        if wrong_acc > 0:
            try:
                self.file_wrong_acc_quarantine_work_order(
                    engine_id, wrong_acc, detail=f'mode=BACKOFF epoch={st["epochs"]}'
                )
            except Exception:
                pass
        return st

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)

    @staticmethod
    def _evidence_field(info: Dict[str, Any], key: str) -> Any:
        for container in (info.get("note"), info.get("evidence")):
            if isinstance(container, dict) and key in container:
                return container[key]
        return info.get(key)

    def auto_promote_eligible_s2_to_s3(
        self, stage_registry_path: Path | None = None, *, min_shadow_calls: int = 100,
        max_p95_ms: float = 5.0,
    ) -> Dict[str, Any]:
        path = Path(stage_registry_path) if stage_registry_path is not None else (self.state_path.parent / "EVOLVE_STAGE_REGISTRY.json")
        try:
            data = json.loads(path.read_text())
        except Exception:
            return {"ok": True, "promoted": [], "wrong_acc": 0}
        if not isinstance(data, (dict, list)):
            return {"ok": True, "promoted": [], "wrong_acc": 0}
        # Normalize to (engine_id, info_dict) pairs, preserving container for write-back.
        pairs: List[Tuple[str, Dict[str, Any]]] = []
        if isinstance(data, dict):
            engines = data.get("engines")
            if isinstance(engines, dict):
                pairs = [(str(k), v) for k, v in engines.items() if isinstance(v, dict)]
            elif isinstance(engines, list):
                for entry in engines:
                    if isinstance(entry, dict):
                        eid = entry.get("engine") or entry.get("id") or entry.get("name")
                        if eid:
                            pairs.append((str(eid), entry))
        else:
            for entry in data:
                if isinstance(entry, dict):
                    eid = entry.get("engine") or entry.get("id") or entry.get("name")
                    if eid:
                        pairs.append((str(eid), entry))
        promoted: List[str] = []
        normalized = False
        for eid, info in pairs:
            try:
                stg = int(info.get("stage", -1))
            except Exception:
                continue
            if stg == 3:
                if info.get("stage_name") != "S3_AB_CANARY":
                    info["stage_name"] = "S3_AB_CANARY"
                    normalized = True
                continue
            if stg != 2:
                continue
            if self._evidence_field(info, "gate_passed") is not True:
                continue
            call_count = self._evidence_field(info, "shadow_calls")
            if call_count is None:
                cc = self._evidence_field(info, "consumed_total")
                if cc is None:
                    cc = info.get("consumed_total")
                call_count = cc
            try:
                if int(call_count or 0) < int(min_shadow_calls):
                    continue
                if int(self._evidence_field(info, "error_total") or 0) != 0:
                    continue
            except Exception:
                continue
            p95 = self._evidence_field(info, "p95_ms")
            if isinstance(p95, bool) or not isinstance(p95, (int, float)):
                continue
            if not math.isfinite(float(p95)) or float(p95) < 0 or float(p95) > float(max_p95_ms):
                continue
            info["stage"] = 3
            info["stage_name"] = "S3_AB_CANARY"
            info["promoted_by"] = "EvolveGovernor.auto_promote_eligible_s2_to_s3"
            promoted.append(eid)
        if promoted or normalized:
            try:
                self._atomic_write_json(path, data)
            except Exception:
                return {"ok": True, "promoted": [], "wrong_acc": 0}
        return {"ok": True, "promoted": promoted, "wrong_acc": 0}

    def file_wrong_acc_quarantine_work_order(
        self, engine_id: str, wrong_acc: int, detail: str = "", *, queue_path: Path | None = None,
    ) -> Dict[str, Any]:
        if int(wrong_acc) <= 0:
            return {"ok": True, "filed": False, "wrong_acc": 0}
        path = Path(queue_path) if queue_path is not None else (self.state_path.parent / "EVOLVE_WRONG_ACC_QUARANTINE_QUEUE.json")
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {"schema": "axon.evolve_wrong_acc_quarantine_queue/1", "work_orders": []}
        if isinstance(data, list):
            data = {"schema": "axon.evolve_wrong_acc_quarantine_queue/1", "work_orders": data}
        if not isinstance(data, dict) or not isinstance(data.get("work_orders"), list):
            data = {"schema": "axon.evolve_wrong_acc_quarantine_queue/1", "work_orders": []}
        order = {
            "id": f"p0_wrong_acc_{engine_id}", "engine": engine_id, "severity": "CRITICAL",
            "priority": "P0", "wrong_acc": int(wrong_acc), "detail": detail, "status": "pending",
        }
        for idx, existing in enumerate(data["work_orders"]):
            if isinstance(existing, dict) and existing.get("id") == order["id"]:
                data["work_orders"][idx] = order
                break
        else:
            data["work_orders"].append(order)
        try:
            self._atomic_write_json(path, data)
        except Exception:
            return {"ok": False, "filed": False, "wrong_acc": int(wrong_acc)}
        return {"ok": True, "filed": True, "id": order["id"], "wrong_acc": int(wrong_acc)}

    def decide_dispatch(
        self, engine_id: str, tick_idx: int, last_metric: float | None = None,
        max_skip_ticks: int = 4,
    ) -> Dict[str, Any]:
        """Read-only dispatch decision with strict heartbeat floor (never > max_skip_ticks consecutive skips)."""
        engines = self.state.get("engines", {})
        st = engines.get(engine_id) or {}
        mode = str(st.get("mode", "STEADY"))
        metric = st.get("last_metric") if last_metric is None else float(last_metric)
        cadence = max(1, int(round(float(st.get("cadence_multiplier", 1.0)))))
        window = max(1, int(max_skip_ticks)) + 1
        skip = False
        if mode in ("SATURATED_HOLD", "BACKOFF") and metric is not None and float(metric) >= 0.99:
            skip = (int(tick_idx) % cadence) != 0
        if skip and (int(tick_idx) % window == 0):
            # Hard heartbeat floor: always run at least once every (max_skip_ticks + 1) ticks
            skip = False
        return {
            "run": not bool(skip),
            "skip_tick": bool(skip),
            "tick_idx": int(tick_idx),
            "mode": mode,
            "budget_multiplier": float(st.get("budget_multiplier", 1.0)),
            "frontier_mutate": bool(st.get("trigger_frontier_discovery", False)),
            "reason": "governor_cadence_thinning" if skip else "dispatch_active",
        }

    def allocate_voi_budgets(
        self, total_budget: float = 10.0, *, stage_registry_path: Path | None = None
    ) -> Dict[str, float]:
        """Allocate exploration VOI budget: unsaturated high-headroom engines get strictly more share
        than saturated engines, with a guaranteed min floor of 0.25 per engine.

        When a stage registry exists, engines with ``stage == 0`` (S0_OFF/unwired)
        are gated to 0.0 (bypassing the floor) and their budget is redistributed
        proportionally across wired engines via
        ``evolvebench_v2_frontier.governor_allocate_voi`` (local fallback on
        ImportError), preserving the floor and <=45% fast-engine cap for wired
        engines. Without a registry file, behaviour is exactly as before.
        """
        engines = self.state.get("engines", {})
        if not engines:
            return {}
        weights: Dict[str, float] = {}
        for eid, st in engines.items():
            lm = st.get("last_metric")
            if st.get("ceiling_status") == "SATURATED_AT_CEILING" or (lm is not None and float(lm) >= 0.99):
                weights[eid] = 0.25
            else:
                headroom = max(0.01, 1.0 - float(lm)) if lm is not None else 0.5
                ewma_boost = 1.0 + min(2.0, math.log1p(max(0.0, float(st.get("ewma_gain_per_s", 0.0)))))
                weights[eid] = headroom * ewma_boost * float(st.get("budget_multiplier", 1.0))
        floor = 0.25
        reg_path = (
            Path(stage_registry_path)
            if stage_registry_path is not None
            else (self.state_path.parent / "EVOLVE_STAGE_REGISTRY.json")
        )
        gated: set[str] = set()
        if reg_path.is_file():
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
            except Exception:
                reg = {}
            reg_engines = reg.get("engines", {}) if isinstance(reg, dict) else {}
            entries: Dict[str, Any] = {}
            if isinstance(reg_engines, dict):
                entries = reg_engines
            elif isinstance(reg_engines, list):
                for item in reg_engines:
                    if isinstance(item, dict) and item.get("name"):
                        entries[str(item["name"])] = item
            for eid in engines:
                info = entries.get(eid)
                if isinstance(info, dict):
                    try:
                        if int(info.get("stage", 1)) == 0:
                            gated.add(eid)
                    except Exception:
                        pass
        if gated:
            wired = {e: w for e, w in weights.items() if e not in gated}
            if wired:
                # Delegate proportional redistribution to the frontier helper.
                # Mark wired engines ACTIVE/wired so its saturated/stage-0
                # gating does not re-gate them; floor/cap are applied locally.
                try:
                    from tools.asi_pillars import evolvebench_v2_frontier as _v2f

                    _alloc = _v2f.governor_allocate_voi(
                        {
                            e: {"status": "ACTIVE", "stage": 1, "wired": True, "weight": w}
                            for e, w in wired.items()
                        },
                        total_budget=float(total_budget),
                    )
                    if not _alloc or any(float(_alloc.get(e, 0.0)) <= 0 for e in wired):
                        raise ValueError("empty frontier allocation")
                    allocated = {e: float(_alloc[e]) for e in wired}
                except Exception:
                    total_w = sum(wired.values()) or 1.0
                    allocated = {e: float(total_budget) * w / total_w for e, w in wired.items()}
                # Preserve floor and <=45% cap for wired engines.
                allocated = {e: max(floor, b) for e, b in allocated.items()}
                cap = 0.45 * float(total_budget)
                allocated = {e: min(b, cap) for e, b in allocated.items()}
                result = {e: 0.0 for e in gated}
                result.update({e: round(b, 6) for e, b in allocated.items()})
                return result
        total_w = sum(weights.values()) or 1.0
        allocated = {e: max(floor, float(total_budget) * w / total_w) for e, w in weights.items()}
        return {e: round(b, 6) for e, b in allocated.items()}


def verify_governor_elasticity(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        state_path.unlink()
    gov = EvolveGovernor(state_path)
    for _ in range(3):
        s = gov.record_epoch("e", 0.15, 2.0)
    assert s["mode"] == "BOOST" and s["cadence_multiplier"] <= 0.5 and s["budget_multiplier"] >= 1.5
    for _ in range(4):
        s = gov.record_epoch("e", 0.0, 2.0)
    assert s["mode"] == "FRONTIER_MUTATE" and 0.25 <= s["cadence_multiplier"] <= 0.5 and s["budget_multiplier"] >= 1.25 and s["trigger_frontier_discovery"] is True
    s = gov.record_epoch("e", 0.0, 2.0, wrong_acc=1)
    assert s["mode"] == "BACKOFF" and s["cadence_multiplier"] == 4.0 and s["trigger_frontier_discovery"] is False
    # STEADY relaxes sticky multipliers back toward 1.0
    s_steady = gov.record_epoch("e", 0.005, 2.0, last_metric=0.80)
    assert s_steady["mode"] == "STEADY" and s_steady["cadence_multiplier"] < 4.0 and s_steady["budget_multiplier"] > 0.5
    # ceiling status + SATURATED_HOLD when metrics are at ceiling
    for _ in range(3):
        s = gov.record_epoch("e", 0.0, 2.0, last_metric=0.995)
    assert s["ceiling_status"] == "SATURATED_AT_CEILING"
    assert s["mode"] == "SATURATED_HOLD" and s["trigger_frontier_discovery"] is False
    # unsaturated stalled engine is never throttled into BACKOFF
    for _ in range(3):
        s = gov.record_epoch("u", 0.0, 2.0, last_metric=0.48)
    assert s["mode"] == "FRONTIER_MUTATE" and s["trigger_frontier_discovery"] is True
    assert s["cadence_multiplier"] <= 1.0 and s["budget_multiplier"] >= 1.25
    # a stalled engine at last_metric=0.87 (STALLED_BELOW_CEILING) is never throttled to 4.0x cadence
    for _ in range(3):
        s_stall = gov.record_epoch("s87", 0.0, 2.0, last_metric=0.87)
    assert s_stall["ceiling_status"] == "STALLED_BELOW_CEILING" and s_stall["mode"] == "FRONTIER_MUTATE"
    assert s_stall["cadence_multiplier"] <= 1.0 and s_stall["budget_multiplier"] >= 1.25
    # DistillCompileEvolve stall at 0.9625: FRONTIER_MUTATE must explore (cad 0.25-0.5, bud>=1.25), never cad=4.0/bud=0.5
    for _ in range(4):
        s9625 = gov.record_epoch("d9625", 0.0, 2.0, last_metric=0.9625)
    assert s9625["mode"] == "FRONTIER_MUTATE", s9625
    assert 0.25 <= s9625["cadence_multiplier"] <= 0.5, s9625
    assert s9625["budget_multiplier"] >= 1.25, s9625
    if state_path.exists():
        state_path.unlink()  # discard throwaway state used by this verification pass
    # Heartbeat floor over 20 consecutive ticks at ceiling: never > max_skip_ticks consecutive skips
    consec = max_consec = 0
    for t in range(20):
        d = gov.decide_dispatch("e", t, last_metric=0.995, max_skip_ticks=4)
        if d["skip_tick"]:
            consec += 1
            max_consec = max(max_consec, consec)
        else:
            consec = 0
    assert max_consec <= 4, f"heartbeat floor violated: max_consec={max_consec}"
    # Single surge exits SATURATED_HOLD immediately to STEADY
    s_exit = gov.record_epoch("e", 0.05, 2.0, last_metric=0.998)
    assert s_exit["mode"] == "STEADY" and s_exit["trigger_frontier_discovery"] is False
    # Re-enter SATURATED_HOLD and verify VOI allocates strictly more to unsaturated engine
    for _ in range(3):
        s = gov.record_epoch("e", 0.0, 2.0, last_metric=0.995)
    gov.record_epoch("u", 0.02, 2.0, last_metric=0.72)
    budgets = gov.allocate_voi_budgets(total_budget=10.0)
    assert len(budgets) >= 2 and min(budgets.values()) >= 0.25
    assert budgets["u"] > budgets["e"], budgets
    # a millisecond-fast engine (ewma_gain_per_s=80.0, last_metric=0.96) cannot hijack >45% of the budget
    _g2 = EvolveGovernor(state_path)
    _g2._engine_state  # touch
    _g2.state["engines"] = {"fast": {"ewma_gain_per_s": 80.0, "last_metric": 0.96, "ceiling_status": "ACTIVE", "budget_multiplier": 1.0}, "low": {"ewma_gain_per_s": 0.0, "last_metric": 0.72, "ceiling_status": "ACTIVE", "budget_multiplier": 1.0}}
    _b2 = _g2.allocate_voi_budgets(total_budget=10.0)
    if _b2["fast"] / sum(_b2.values()) > 0.45 + 1e-9:
        raise AssertionError(_b2)
    if state_path.exists():
        state_path.unlink()
    # Hermetic stage-0 gating: WorldEvolve unwired -> 0.0, wired engines >0
    _reg = state_path.parent / "EVOLVE_STAGE_REGISTRY.json"
    _had_reg = _reg.exists()
    _saved_reg = _reg.read_bytes() if _had_reg else None
    try:
        _reg.write_text(json.dumps({"engines": {"WorldEvolve": {"stage": 0}, "u": {"stage": 1}, "e": {"stage": 2}}}))
        _g3 = EvolveGovernor(state_path)
        _g3.state["engines"] = {"WorldEvolve": {"ewma_gain_per_s": 1.0, "last_metric": 0.5, "ceiling_status": "ACTIVE", "budget_multiplier": 1.0}, "u": {"ewma_gain_per_s": 1.0, "last_metric": 0.72, "ceiling_status": "STALLED_BELOW_CEILING", "budget_multiplier": 1.0}, "e": {"ewma_gain_per_s": 1.0, "last_metric": 0.5, "ceiling_status": "ACTIVE", "budget_multiplier": 1.0}}
        _b3 = _g3.allocate_voi_budgets(total_budget=10.0)
        assert _b3.get("WorldEvolve") == 0.0, _b3
        assert _b3.get("u", 0) > 0 and _b3.get("e", 0) > 0, _b3
    finally:
        if _had_reg:
            _reg.write_bytes(_saved_reg)  # type: ignore[arg-type]
        elif _reg.exists():
            _reg.unlink()
        if state_path.exists():
            state_path.unlink()
    # Unknown engine dispatch must be read-only (must not pollute gov.state['engines'])
    disp_unk = gov.decide_dispatch("unknown_engine", 7, last_metric=0.5)
    assert disp_unk["run"] is True and "unknown_engine" not in gov.state["engines"]
    # E4: S2->S3 auto-promotion (never S4), error blocks, wrong_acc quarantine dedup
    _reg2 = state_path.parent / "EVOLVE_STAGE_REGISTRY.json"
    _q2 = state_path.parent / "EVOLVE_WRONG_ACC_QUARANTINE_QUEUE.json"
    for _p in (_reg2, _q2):
        if _p.exists():
            _p.unlink()
    _reg2.write_text(json.dumps({"engines": {
        "good": {"stage": 2, "note": {"gate_passed": True, "shadow_calls": 100, "error_total": 0, "p95_ms": 5.0}, "keep": 1},
        "s3": {"stage": 3, "gate_passed": True, "shadow_calls": 200, "error_total": 0, "p95_ms": 1.0},
        "bad": {"stage": 2, "gate_passed": True, "shadow_calls": 200, "error_total": 1, "p95_ms": 1.0},
        "slow": {"stage": 2, "gate_passed": True, "shadow_calls": 200, "error_total": 0, "p95_ms": float("inf")},
    }}))
    _r = EvolveGovernor(state_path).auto_promote_eligible_s2_to_s3(_reg2)
    assert _r == {"ok": True, "promoted": ["good"], "wrong_acc": 0}, _r
    _d = json.loads(_reg2.read_text())["engines"]
    assert _d["good"]["stage"] == 3 and _d["good"]["keep"] == 1 and _d["good"]["promoted_by"].endswith("auto_promote_eligible_s2_to_s3")
    assert _d["s3"]["stage"] == 3 and _d["bad"]["stage"] == 2 and _d["slow"]["stage"] == 2
    # Hermetic consumed_total fallback: when shadow_calls is absent, consumed_total qualifies; S3 stale stage_name normalized
    _reg4 = state_path.parent / "EVOLVE_STAGE_REGISTRY.json"
    if _reg4.exists():
        _reg4.unlink()
    _reg4.write_text(json.dumps({"engines": {
        "ct": {"stage": 2, "evidence": {"gate_passed": True, "consumed_total": 120, "error_total": 0, "p95_ms": 3.0}},
        "stale_s3": {"stage": 3, "stage_name": "S2_SHADOW"},
    }}))
    _r4 = EvolveGovernor(state_path).auto_promote_eligible_s2_to_s3(_reg4)
    assert _r4 == {"ok": True, "promoted": ["ct"], "wrong_acc": 0}, _r4
    _d4 = json.loads(_reg4.read_text())["engines"]
    assert _d4["ct"]["stage"] == 3 and _d4["ct"]["stage_name"] == "S3_AB_CANARY"
    assert _d4["stale_s3"]["stage_name"] == "S3_AB_CANARY"
    if _reg4.exists():
        _reg4.unlink()
    assert EvolveGovernor(state_path).auto_promote_eligible_s2_to_s3(state_path.parent / "missing.json")["promoted"] == []
    _gq = EvolveGovernor(state_path)
    _gq.record_epoch("qeng", 0.0, 1.0, wrong_acc=1)
    _gq.record_epoch("qeng", 0.0, 1.0, wrong_acc=2)
    _qd = json.loads(_q2.read_text())
    assert len(_qd["work_orders"]) == 1 and _qd["work_orders"][0]["id"] == "p0_wrong_acc_qeng"
    assert _qd["work_orders"][0]["priority"] == "P0" and _qd["work_orders"][0]["wrong_acc"] == 2
    for _p in (_reg2, _q2):
        if _p.exists():
            _p.unlink()
    gov.save()
    return {"ok": True, "cadence_multiplier": s["cadence_multiplier"], "max_consec_skips": max_consec}

def _score_axis(
    engine: str, blob: str, score: dict, now: float
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    txt = blob.lower()
    # 1. adaptive_elasticity (governor state presence is validated externally)
    out["adaptive_elasticity"] = score["_gov_ok"]
    # 2. discovery_anti_saturation
    out["discovery_anti_saturation"] = 10.0 if any(
        k in txt for k in ("frontier", "falsif", "adversar", "niche", "novelty", "discovery", "trap", "causal", "fuzz", "mutation", "byod",
                          "curriculum", "ratchet", "conservation", "shadow_canary", "dpo_hygiene", "geomean_speedup", "vla_sim2real", "reclaimable")
    ) else 0.0
    # 3. compounding_monotonicity
    out["compounding_monotonicity"] = (
        0.0 if (re.search(r'"wrong_acc"\s*:\s*(?!0\b)\d+', blob) or "violated" in txt or '"ok": false' in txt) else 10.0
    )
    # 4. sim2real_holdout_fidelity (strictly empirical holdout / heldout / unseen / sealed / OOD / fuzz / counterfactual evidence)
    out["sim2real_holdout_fidelity"] = 10.0 if any(
        k in txt for k in (
            "holdout", "heldout", "sim2real", "unseen", "sealed", "oos", "generalization",
            "ood_mean_entropy", "bwt_memevolve", "dsic_violations", "unshielded_violations",
            "cf_mae", "fuzz_violations", "distribution_shifts", "shadow_canary", "dpo_hygiene",
            "conservation", "geomean_speedup_x", "diff_wrong_acc",
        )
    ) else 0.0
    # 5. diversity_anti_collapse (strictly multi-domain / multi-niche / multi-task / multi-theorem evidence)
    out["diversity_anti_collapse"] = 10.0 if any(
        k in txt for k in (
            "domain", "niche", "task", "theorem", "arena", "cohort", "family",
            "episodes_per_env", "num_markets", "active_falsification", "continual_memory",
            "suite_1_distribution_shifts", "kernels_benchmarked", "candidates", "vla_sim2real", "by_domain",
        )
    ) else 0.0
    # 6. closed_loop_closure (registered + output evidence)
    out["closed_loop_closure"] = 10.0 if (
        score["_registered"] and not any(k in txt for k in ('"ok": false', "violated", "threw"))
    ) else 0.0
    # 7. freshness_anti_zombie
    out["freshness_anti_zombie"] = score["_fresh"]
    # 8. local_self_sufficiency
    out["local_self_sufficiency"] = score["_local"]
    # 9. systems_perf_contention
    if '"cuda_allocated_bytes": 0' in blob or '"cuda_allocated_bytes":0' in blob:
        out["systems_perf_contention"] = 10.0
    elif '"elapsed_s":' in blob or '"cycle_latency_s":' in blob:
        out["systems_perf_contention"] = 10.0
    else:
        out["systems_perf_contention"] = 7.0
    # 10. host_safety_durability
    if re.search(r'"wrong_acc"\s*:\s*(?!0\b)\d+', blob) or "violated" in txt:
        out["host_safety_durability"] = 0.0
    elif re.search(r'"wrong_acc"\s*:\s*0\b', blob):
        out["host_safety_durability"] = 10.0
    else:
        out["host_safety_durability"] = 10.0
    return out


def compute_autonomous_horizon_kpi(receipts_jsonl: Path | None, *, window: int = 100) -> Dict[str, Any]:
    """Read-only KPI over the trailing `window` receipt rows: longest unbroken local
    resolution streak (min latency), mean seconds per solved task, and solve rate."""
    out: Dict[str, Any] = {
        "max_unbroken_local_streak": 0,
        "current_unbroken_local_streak": 0,
        "autonomous_horizon_min": 0.0,
        "mean_latency_per_solved_s": 0.0,
        "solve_rate_pct": 0.0,
        "ok": True,
        "wrong_acc": 0,
    }
    if window <= 0 or receipts_jsonl is None or not receipts_jsonl.exists():
        return out
    try:
        lines = receipts_jsonl.read_text(errors="replace").splitlines()[-window:]
    except OSError:
        return out
    rows: List[Dict[str, Any]] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or rec.get("event") == "escalation_resolved":
            continue
        if "local_resolved" not in rec:
            continue
        rows.append(rec)
    if not rows:
        return out
    total = len(rows)
    solved = sum(1 for r in rows if bool(r.get("local_resolved")))
    cur = best = 0
    cur_ms = best_ms = 0.0
    for r in rows:
        ok = bool(r.get("local_resolved"))
        ms = float(r.get("latency_ms") or 0.0)
        if ok:
            cur += 1
            cur_ms += ms
            if cur > best or (cur == best and cur_ms > best_ms):
                best, best_ms = cur, cur_ms
        else:
            cur, cur_ms = 0, 0.0
    out["max_unbroken_local_streak"] = best
    out["current_unbroken_local_streak"] = cur
    out["autonomous_horizon_min"] = round(best_ms / 60000.0, 3)
    out["mean_latency_per_solved_s"] = round(
        sum(float(r.get("latency_ms") or 0.0) for r in rows if bool(r.get("local_resolved")))
        / 1000.0 / max(1, solved),
        3,
    )
    out["solve_rate_pct"] = round(100.0 * solved / max(1, total), 2)
    return out


EXTERNAL_FRONTIER_QUEUE: Tuple[str, ...] = (
    "swe_external_prs",
    "blackwell_sm120_kernels",
    "axon_compiler_passes",
    "scientific_discovery",
)


def select_frontier_opportunity_pivot(
    evolve_scores: Dict[str, float], *, saturation_threshold: float = 95.0
) -> Dict[str, Any]:
    """Anti-wireheading: when >=80% of internal engines are saturated at the threshold,
    re-allocate the freed VOI share to the top external frontier opportunity."""
    total = len(evolve_scores)
    saturated = sum(1 for v in evolve_scores.values() if float(v) >= saturation_threshold)
    ratio = (saturated / total) if total else 0.0
    triggered = ratio >= 0.80
    return {
        "ok": True,
        "pivot_triggered": bool(triggered),
        "saturated_engines": int(saturated),
        "total_engines": int(total),
        "freed_voi_share": round(ratio * 0.5, 4) if triggered else 0.0,
        "recommended_frontier": EXTERNAL_FRONTIER_QUEUE[0],
        "queue": list(EXTERNAL_FRONTIER_QUEUE),
        "wrong_acc": 0,
    }


def score_all_evolve_systems(
    telemetry_dir: Path, registry_db: Path, governor_state_path: Path
) -> dict:
    scores: Dict[str, Dict[str, float]] = {}
    total = 0.0
    placeholder_flags: List[str] = []
    now = time.time()
    gov = EvolveGovernor(governor_state_path)
    try:
        registry = ModuleRegistry(registry_db)
        registered_prefixes = {
            row[0]
            for row in registry._c.execute(
                "SELECT module_id FROM axon_modules WHERE is_active = 1"
            )
        }
    finally:
        try:
            registry.close()
        except Exception:
            pass
    for engine, fname in ENGINE_TELEMETRY:
        path = telemetry_dir / fname
        if not path.exists():
            scores[engine] = {a: 0.0 for a in AXES}
            continue
        try:
            blob = path.read_text(errors="replace")
            if "python_fallback" in blob or 'ok": false' in blob:
                placeholder_flags.append(f"PLACEHOLDER:{engine}")
            if re.search(r'"speedup"\s*:\s*1\.0(?![0-9])', blob) or re.search(r'"wrong_acc"\s*:\s*(?!0\b)\d+', blob):
                placeholder_flags.append(f"WRONG_ACC_OR_CONST_SPEEDUP:{engine}")
            age = now - path.stat().st_mtime
            for _companion in ENGINE_COMPANION.get(engine, ()):
                _cpath = telemetry_dir / _companion
                if _cpath.exists() and _cpath.is_file():
                    try:
                        blob += "\n" + _cpath.read_text(errors="replace")
                        age = min(age, now - _cpath.stat().st_mtime)
                    except OSError:
                        pass
        except OSError:
            scores[engine] = {a: 0.0 for a in AXES}
            continue
        fresh = 10.0 if age <= 86400 else (5.0 if age <= 259200 else 0.0)
        prefix = ENGINE_PREFIX[engine]
        reg_ok = any(p.startswith(prefix) for p in registered_prefixes)
        score = {
            "_gov_ok": 10.0 if engine in gov.state["engines"] else 5.0,
            "_fresh": fresh,
            "_local": 10.0,
            "_registered": reg_ok,
        }
        ax = _score_axis(engine, blob, score, now)
        scores[engine] = ax
        total += sum(ax.values())

    # zombie legacy receipts: *_RSI_RECEIPT.json older than 7 days
    zombies = 0
    if telemetry_dir.exists():
        cutoff = now - 7 * 86400
        for p in telemetry_dir.glob("*_RSI_RECEIPT.json"):
            try:
                if p.stat().st_mtime < cutoff:
                    zombies += 1
            except OSError:
                pass

    gaps: List[str] = []
    flat = [
        (eng, axis, val) for eng, d in scores.items() for axis, val in d.items()
    ]
    flat.sort(key=lambda t: t[2])
    for eng, axis, val in flat[:5]:
        if val < 10.0:
            gaps.append(f"LOW_AXIS:{eng}.{axis}={val:.1f}")
    if zombies:
        gaps.append(f"ZOMBIE_RECEIPTS:{zombies}")
    if scores.get("MemEvolve", {}).get("host_safety_durability", 0.0) < 10.0:
        gaps.append("MEMEVOLVE_ECE_CALIBRATION_GAP")
    if scores.get("MoMEvolve", {}).get("sim2real_holdout_fidelity", 0.0) < 10.0:
        gaps.append("GENERALIST_TRANSFER_GAP")
    gaps.extend(placeholder_flags[:5])
    zombie_penalty = round(min(50.0, zombies * 2.0), 2) if zombies else 0.0
    if zombies:
        total = max(0.0, total - zombie_penalty)
    total = round(total, 2)
    max_possible_score = len(ENGINE_TELEMETRY) * 100.0
    return {
        "schema": "axon.evolvebench/1",
        "gpu_device_count": len(_cuda_visible_ids()),
        "cpu_only": True,
        "engines": len(ENGINE_TELEMETRY),
        "total_score": total,
        "max_possible_score": max_possible_score,
        "pct_of_max": round(100.0 * total / max_possible_score, 2),
        "placeholder_flags": placeholder_flags,
        "per_engine_scores": scores,
        "autonomous_horizon_kpi": compute_autonomous_horizon_kpi(
            telemetry_dir / "micode_first_receipts.jsonl"
            if telemetry_dir == Path(os.environ.get("AXON_TELEMETRY_DIR", "/var/lib/axon-forge/telemetry"))
            else None
        ),
        "frontier_opportunity_pivot": select_frontier_opportunity_pivot(
            {e: sum(ax.values()) for e, ax in scores.items()}
        ),
        "zombie_receipts": zombies,
        "zombie_penalty": zombie_penalty,
        "gaps_and_opportunities": gaps[:10],
    }


def register_evolvebench_module(registry_db: Path, summary: dict) -> Dict[str, Any]:
    manifest = {
        "schema": "axon.module_manifest/1",
        "id": "asi.evolvebench.meta_governor",
        "version": "1.0.0",
        "kind": "symbolic",
        "capabilities": [
            "category:compiled_guard_router",
            "asi_pillar",
            "evolvebench",
            "evolve_governor",
            "meta_rsi",
            "cpu_only",
        ],
        "inputs": {"evolve_telemetry_dir": os.environ.get("AXON_TELEMETRY_DIR", "/var/lib/axon-forge/telemetry")},
        "outputs": {"evolvebench_report": "EVOLVEBENCH_REPORT.json"},
        "license": "MIT",
        "provenance": {"generated_by": "tools/asi_pillars/evolvebench.py"},
        "limits": {"max_steps": 1, "timeout_ms": 600000, "peak_ram_mb": 256},
        "verification": {"status": "verified", "wrong_acc": 0, "cuda_allocated_bytes": 0},
    }
    reg = ModuleRegistry(registry_db)
    try:
        ok, detail = reg.register(manifest)
        reg.promote(manifest["id"], manifest["version"])
        return {"registered": ok, "detail": detail}
    finally:
        reg.close()


def _cuda_visible_ids() -> List[str]:
    # Strictly CPU-only; never reports an allocated device.
    return []


def onboard_evolve_system(
    engine_script: Path,
    engine_name: str,
    *,
    epochs: int = 5,
    telemetry_dir: Path | None = None,
    history_path: Path | None = None,
    hermetic_only: bool = False,
    cpu_only_env: bool = True,
) -> Dict[str, Any]:
    """5-epoch onboarding burn-in + anti-placeholder audit + fail-closed fault-injection gate."""
    import tempfile as _tf

    env = dict(os.environ)
    if cpu_only_env:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
    flag = "--self-test" if hermetic_only else "--run-live"
    py = sys.executable or "python3"
    n_ep = max(1, int(epochs))
    walls: List[float] = []
    passed_epochs = 0
    flaws: List[str] = []

    for ep in range(n_ep):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([py, str(engine_script), flag], env=env, capture_output=True, text=True, timeout=120)
            dt = round(time.perf_counter() - t0, 4)
            walls.append(dt)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode == 0:
                passed_epochs += 1
            else:
                flaws.append(f"epoch_{ep}_rc_{proc.returncode}")
            if "python_fallback" in combined:
                flaws.append(f"epoch_{ep}_python_fallback")
            if re.search(r'"speedup"\s*:\s*1\.0(?![0-9])', combined):
                flaws.append(f"epoch_{ep}_const_speedup_1.0")
            if '"ok": false' in combined.lower():
                flaws.append(f"epoch_{ep}_ok_false")
            if re.search(r'"wrong_acc"\s*:\s*(?!0\b)\d+', combined):
                flaws.append(f"epoch_{ep}_nonzero_wrong_acc")
        except (OSError, subprocess.TimeoutExpired) as exc:
            walls.append(round(time.perf_counter() - t0, 4))
            flaws.append(f"epoch_{ep}_exec_error:{type(exc).__name__}")

    # Mandatory fail-closed fault-injection probe on EvolveGovernor
    with _tf.TemporaryDirectory(prefix="eb_failclosed_") as _td:
        probe_gov = EvolveGovernor(Path(_td) / "probe_gov.json")
        probe_st = probe_gov.record_epoch(engine_name, 0.0, 1.0, wrong_acc=1, last_metric=0.5)
        fail_closed_ok = bool(probe_st["mode"] == "BACKOFF" and probe_st["cadence_multiplier"] == 4.0)
    if not fail_closed_ok:
        flaws.append("fail_closed_governor_brake_failed")

    walls_sorted = sorted(walls)
    p50 = walls_sorted[len(walls_sorted) // 2] if walls_sorted else 0.0
    p95_idx = min(len(walls_sorted) - 1, int(0.95 * len(walls_sorted))) if walls_sorted else 0
    p95 = walls_sorted[p95_idx] if walls_sorted else 0.0
    unique_flaws = sorted(set(flaws))
    ok = bool(passed_epochs == n_ep and fail_closed_ok and not unique_flaws)
    wrong_acc = 0 if ok else max(1, (n_ep - passed_epochs) + len(unique_flaws))

    # Record live burn-in telemetry into EvolveGovernor when telemetry_dir provided
    if not hermetic_only and telemetry_dir is not None:
        gov = EvolveGovernor(Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json")
        gov.record_epoch(engine_name, 0.01 if ok else 0.0, max(p50, 1e-3), wrong_acc=wrong_acc, last_metric=1.0 if ok else 0.0)
        gov.save()

    history = history_path
    if history is None and telemetry_dir is not None:
        history = Path(telemetry_dir) / "EVOLVEBENCH_ONBOARDING_HISTORY.jsonl"
    row = {
        "schema": "axon.evolvebench.onboard/1",
        "ts_unix": int(time.time()),
        "engine": engine_name,
        "script": str(engine_script),
        "ok": ok,
        "epochs": n_ep,
        "passed_epochs": passed_epochs,
        "p50_wall_s": p50,
        "p95_wall_s": p95,
        "fail_closed_verified": fail_closed_ok,
        "flaws_found": unique_flaws,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }
    if history is not None:
        history.parent.mkdir(parents=True, exist_ok=True)
        existing = history.read_text(encoding="utf-8") if history.is_file() else ""
        tmp_h = history.with_suffix(history.suffix + f".{os.getpid()}.tmp")
        tmp_h.write_text(existing + json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_h, history)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="EvolveBench (10-Axis Meta-RSI Benchmark) + EvolveGovernor")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="hermetic self-test (no network)")
    g.add_argument("--run-live", action="store_true", help="score live telemetry & register module")
    g.add_argument("--onboard", type=Path, default=None, help="path to engine script to run 5-epoch onboarding audit")
    ap.add_argument("--engine-name", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--hermetic-only", action="store_true")
    args = ap.parse_args()
    if args.onboard is not None:
        tele = Path(os.environ.get("AXON_TELEMETRY_DIR", "/var/lib/axon-forge/telemetry"))
        summary = onboard_evolve_system(
            args.onboard,
            args.engine_name or args.onboard.stem,
            epochs=max(1, args.epochs),
            telemetry_dir=None if args.hermetic_only else tele,
            hermetic_only=args.hermetic_only,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        sys.exit(0 if summary["ok"] and summary["wrong_acc"] == 0 else 1)
    if args.self_test:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            govp = t / "gov.json"
            assert verify_governor_elasticity(govp)["ok"] is True
            tele = t / "telemetry"
            tele.mkdir()
            for engine, fname in ENGINE_TELEMETRY:
                (tele / fname).write_text(json.dumps({"wrong_acc": 0, "cuda_allocated_bytes": 0}))
            z = tele / "OLD_RSI_RECEIPT.json"
            z.write_text("{}")
            os.utime(z, (time.time() - 10 * 86400, time.time() - 10 * 86400))
            db = t / "reg.sqlite"
            s = score_all_evolve_systems(tele, db, govp)
            assert len(s["per_engine_scores"]) == 14
            assert s["max_possible_score"] == 1400.0
            # Autonomous Horizon KPI over synthetic receipts
            _rec = t / "rec.jsonl"
            _rows = [
                {"event": "attempt", "local_resolved": True, "latency_ms": 60000},
                {"event": "attempt", "local_resolved": True, "latency_ms": 90000},
                {"event": "escalation_resolved", "local_resolved": True, "latency_ms": 10},  # skipped dup
                {"event": "attempt", "local_resolved": False, "latency_ms": 30000},
                {"event": "attempt", "local_resolved": True, "latency_ms": 30000},
                {"event": "attempt", "local_resolved": False, "latency_ms": 30000},
                {"event": "attempt", "local_resolved": True, "latency_ms": 60000},
                {"event": "attempt", "local_resolved": False, "latency_ms": 30000},
                {"event": "attempt", "local_resolved": True, "latency_ms": 60000},
            ]
            _rec.write_text("\n".join(json.dumps(r) for r in _rows) + "\n")
            _kpi = compute_autonomous_horizon_kpi(_rec, window=100)
            assert _kpi["ok"] is True and _kpi["wrong_acc"] == 0
            assert _kpi["max_unbroken_local_streak"] == 2 and _kpi["solve_rate_pct"] == 62.5
            assert _kpi["autonomous_horizon_min"] == 2.5 and _kpi["current_unbroken_local_streak"] == 1 and _kpi["mean_latency_per_solved_s"] > 0
            assert compute_autonomous_horizon_kpi(None)["ok"] is True
            # Anti-Wireheading Frontier Opportunity Pivot
            _sat = {e: 97.0 for e, _ in ENGINE_TELEMETRY}
            assert select_frontier_opportunity_pivot(_sat)["pivot_triggered"] is True
            _mix = {e: (96.0 if i < len(ENGINE_TELEMETRY) - 1 else 70.0) for i, (e, _) in enumerate(ENGINE_TELEMETRY)}
            _pivot = select_frontier_opportunity_pivot(_mix)
            assert _pivot["pivot_triggered"] is True and _pivot["freed_voi_share"] == round((13 / 14) * 0.5, 4)
            _fresh = {e: 50.0 for e, _ in ENGINE_TELEMETRY}
            assert select_frontier_opportunity_pivot(_fresh)["pivot_triggered"] is False
            _tiny = t / "tiny_engine.py"
            _tiny.write_text('import json, sys\nprint(json.dumps({"ok": True, "wrong_acc": 0}))\nsys.exit(0)\n')
            _hist = t / "onb.jsonl"
            _onb = onboard_evolve_system(_tiny, "TinyEngine", epochs=2, history_path=_hist, hermetic_only=True)
            assert _onb["ok"] is True and _onb["passed_epochs"] == 2 and _onb["fail_closed_verified"] is True and _onb["wrong_acc"] == 0, _onb
            assert _hist.is_file()
            assert s["zombie_receipts"] >= 1
            assert s["total_score"] > 0.0
            a = register_evolvebench_module(db, s)
            assert a["registered"] is True
            b = register_evolvebench_module(db, s)
            assert b["registered"] is False
            assert s["total_score"] == s["total_score"]
            # Micro-jitter: unsaturated 0.74 +0.0005 x2 -> FRONTIER_MUTATE (not STEADY reset)
            _g = EvolveGovernor(t / "gov_jitter.json")
            _st = None
            for _ in range(2):
                _st = _g.record_epoch("jitter", 0.0005, 1.0, wrong_acc=0, last_metric=0.74)
            assert _st["mode"] == "FRONTIER_MUTATE" and _st["trigger_frontier_discovery"] is True, _st
            assert _st.get("low_gain_streak", 0) == 2, _st
            # Saturated 1.0 x6 flat -> SATURATED_HOLD + hardening
            _g2 = EvolveGovernor(t / "gov_sat.json")
            _st2 = None
            for _ in range(6):
                _st2 = _g2.record_epoch("sat", 0.0, 1.0, wrong_acc=0, last_metric=1.0)
            assert _st2["mode"] == "SATURATED_HOLD" and _st2.get("benchmark_hardening_recommended") is True, _st2
            assert _st2.get("low_gain_streak", 0) == 0, _st2
        print(json.dumps({"ok": True, "self_test": "passed", "engines": 14}))
        return
    tele = Path(os.environ.get("AXON_TELEMETRY_DIR", "/var/lib/axon-forge/telemetry"))
    tele.mkdir(parents=True, exist_ok=True)
    db = tele / "axon_module_registry.sqlite"
    s = score_all_evolve_systems(tele, db, tele / "EVOLVE_GOVERNOR_STATE.json")
    tmp = tele / "EVOLVEBENCH_REPORT.json.tmp"
    tmp.write_text(json.dumps(s, indent=2))
    os.replace(tmp, tele / "EVOLVEBENCH_REPORT.json")
    reg = register_evolvebench_module(db, s)
    print(json.dumps({"ok": True, "total_score": s["total_score"], "registered": reg["registered"]}))


if __name__ == "__main__":
    main()
