#!/usr/bin/env python3
"""evolve_stage_gate.py — 4-stage safe wire-in, promotion, and 0s-rollback controller.

STAGE 0 (S0_OFF)        → engine not wired
STAGE 1 (S1_SIGNAL)     → emit-only; does NOT mutate output
STAGE 2 (S2_SHADOW)     → read but not applied
STAGE 3 (S3_AB_CANARY)  → A/B canary
STAGE 4 (S4_LIVE)       → fully wired into output
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

__all__ = ["SCHEMA", "STAGE_NAMES", "STAGE_WEIGHTS", "DEFAULT_TELEMETRY_DIR",
           "DEFAULT_REGISTRY_PATH", "DEFAULT_LEDGER_PATH", "DEFAULT_BASELINE_STAGES",
           "load_stage_registry", "get_engine_stage", "is_engine_live",
           "is_engine_shadow_or_live", "promote_engine", "rollback_engine",
           "record_stage_consumption", "auto_demote_recent_promotions",
           "compute_stage_weighted_wiring", "bootstrap_registry_from_telemetry",
           "main"]

SCHEMA = "axon.forge.evolve_stage_gate/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REGISTRY_PATH = DEFAULT_TELEMETRY_DIR / "EVOLVE_STAGE_REGISTRY.json"
DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "EVOLVE_STAGE_TRANSITIONS.jsonl"
STAGE_NAMES = {0: "S0_OFF", 1: "S1_SIGNAL", 2: "S2_SHADOW", 3: "S3_AB_CANARY", 4: "S4_LIVE"}
STAGE_WEIGHTS = {0: 0.0, 1: 0.25, 2: 0.50, 3: 0.75, 4: 1.0}
_THROUGHPUT_ONLY_METRICS = frozenset({'live_tok_per_s', 'p50_tok_per_s', 'median_tok_per_s', 'cered_tok_per_s'})
_THROUGHPUT_ENGINES = frozenset({'CompileEvolve', 'DistillCompileEvolve', 'ArchEvolve'})
DEFAULT_BASELINE_STAGES: Dict[str, int] = {
    "ArchEvolve": 4, "MoMEvolve": 4, "StratEvolve": 4, "CogEvolve": 4,
    "ActEvolve": 3, "SciEvolve": 3, "EvalEvolve": 3,
    "DataEvolve": 1, "ProofEvolve": 1, "MemEvolve": 1,
    "CompileEvolve": 1, "DistillCompileEvolve": 1,
    "WorldEvolve": 0, "NegotiateEvolve": 0,
}


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()


def _now() -> float:
    return time.time()


def _utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_now()))


class _MtimeCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._mt_ns: int | None = None
        self._data: Any = None

    def invalidate(self) -> None:
        self._mt_ns = None
        self._data = None

    def load(self) -> Any:
        try:
            mt_ns = self._path.stat().st_mtime_ns
        except (OSError, FileNotFoundError):
            self.invalidate()
            return None
        if self._data is None or self._mt_ns != mt_ns:
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                    self._mt_ns = mt_ns
            except (json.JSONDecodeError, OSError):
                self.invalidate()
        return copy.deepcopy(self._data) if self._data is not None else None


_CACHE: dict[Path, _MtimeCache] = {}


def _get_cache(path: Path) -> _MtimeCache:
    p = Path(path)
    if p not in _CACHE:
        _CACHE[p] = _MtimeCache(p)
    return _CACHE[p]


def _default_registry() -> dict:
    return {"schema": SCHEMA, "engines": {}, "wrong_acc": 0}


def load_stage_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict:
    data = _get_cache(registry_path).load()
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return _default_registry()
    if not isinstance(data.get("engines"), dict):
        data["engines"] = {}
    if not isinstance(data.get("wrong_acc"), int) or data["wrong_acc"] < 0:
        data["wrong_acc"] = 0
    return data


def _save_registry(reg: dict, path: Path) -> None:
    p = Path(path)
    _atomic_write_json(p, reg)
    _get_cache(p).invalidate()


def get_engine_stage(engine: str, *, registry_path: Path = DEFAULT_REGISTRY_PATH,
                     default: int = 0) -> int:
    reg = load_stage_registry(registry_path)
    entry = reg.get("engines", {}).get(engine)
    if isinstance(entry, dict) and isinstance(entry.get("stage"), int) and 0 <= entry["stage"] <= 4:
        return entry["stage"]
    return default


def is_engine_live(engine: str, *, registry_path: Path = DEFAULT_REGISTRY_PATH,
                   default_live: bool = False) -> bool:
    reg = load_stage_registry(registry_path)
    entry = reg.get("engines", {}).get(engine)
    if isinstance(entry, dict) and isinstance(entry.get("stage"), int):
        return entry["stage"] >= 4
    return default_live


def is_engine_shadow_or_live(engine: str, *, registry_path: Path = DEFAULT_REGISTRY_PATH,
                             default_active: bool = False) -> bool:
    reg = load_stage_registry(registry_path)
    entry = reg.get("engines", {}).get(engine)
    if isinstance(entry, dict) and isinstance(entry.get("stage"), int):
        return entry["stage"] >= 2
    return default_active


def promote_engine(engine: str, target_stage: int, *, reason: str,
                   evidence: dict | None = None, wrong_acc: int = 0,
                   ate: float | None = None, now_ts: float | None = None,
                   registry_path: Path = DEFAULT_REGISTRY_PATH,
                   ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict:
    if not (0 <= target_stage <= 4):
        return {"ok": False, "promoted": False, "engine": engine, "prev_stage": -1,
                "stage": -1, "reasons": [f"invalid target_stage {target_stage}"],
                "wrong_acc": 0}
    if wrong_acc != 0:
        return {"ok": False, "promoted": False, "engine": engine, "prev_stage": -1,
                "stage": -1, "reasons": [f"wrong_acc={wrong_acc} != 0, refusing promotion"],
                "wrong_acc": 0}
    if ate is not None and target_stage >= 3 and ate <= 0.0:
        return {"ok": False, "promoted": False, "engine": engine, "prev_stage": -1,
                "stage": -1, "reasons": [f"ate={ate} <= 0.0, refusing promotion to stage >= 3"],
                "wrong_acc": 0}
    if target_stage == 4:
        reg = load_stage_registry(registry_path)
        cur = reg.get("engines", {}).get(engine, {})
        cur_stage = cur.get("stage", 0) if isinstance(cur, dict) else 0
        if cur_stage <= 1 and (evidence is None or evidence.get("gate_passed") is not True):
            return {"ok": False, "promoted": False, "engine": engine,
                    "prev_stage": cur_stage, "stage": -1,
                    "reasons": ["S1→S4 requires evidence.gate_passed=True"],
                    "wrong_acc": 0}
    now = _now() if now_ts is None else now_ts
    reg = load_stage_registry(registry_path)
    engines = reg.setdefault("engines", {})
    entry = engines.setdefault(engine, {"stage": 0, "stage_name": "S0_OFF"})
    prev_stage = entry.get("stage", 0)
    if prev_stage == target_stage:
        return {"ok": True, "promoted": False, "engine": engine,
                "prev_stage": prev_stage, "stage": target_stage,
                "reasons": ["already at target stage"], "wrong_acc": 0}
    entry["stage"] = target_stage
    entry["stage_name"] = STAGE_NAMES[target_stage]
    entry["prev_stage"] = prev_stage
    entry["promoted_at_ts"] = now
    entry["updated_utc"] = _utc_iso()
    entry["reason"] = reason
    if evidence is not None:
        entry["evidence"] = evidence
    entry["wrong_acc"] = 0
    if target_stage == 4:
        entry.setdefault("consumed_total", 0)
        entry.setdefault("matched_total", 0)
        entry.setdefault("error_total", 0)
        entry.setdefault("p95_ms", 0.0)
    _save_registry(reg, registry_path)
    _append_jsonl(ledger_path, {"ts": now, "event": "promote", "engine": engine,
                                 "prev_stage": prev_stage, "stage": target_stage,
                                 "reason": reason, "wrong_acc": 0})
    return {"ok": True, "promoted": True, "engine": engine, "prev_stage": prev_stage,
            "stage": target_stage, "reasons": [reason], "wrong_acc": 0}


def rollback_engine(engine: str, *, target_stage: int = 2,
                    reason: str = "manual_rollback",
                    now_ts: float | None = None,
                    registry_path: Path = DEFAULT_REGISTRY_PATH,
                    ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict:
    now = _now() if now_ts is None else now_ts
    reg = load_stage_registry(registry_path)
    engines = reg.get("engines", {})
    entry = engines.get(engine)
    if not isinstance(entry, dict):
        entry = {"stage": 0, "stage_name": "S0_OFF"}
        engines[engine] = entry
    cur = int(entry.get("stage", 0))
    ts = max(0, min(target_stage, min(cur, 3)))
    if cur == ts:
        return {"ok": True, "rolled_back": False, "engine": engine,
                "prev_stage": cur, "stage": ts, "reason": reason, "wrong_acc": 0}
    entry["stage"] = ts
    entry["stage_name"] = STAGE_NAMES[ts]
    entry["rolled_back_from"] = cur
    entry["last_rollback_reason"] = reason
    entry["last_rollback_ts"] = now
    entry["updated_utc"] = _utc_iso()
    _save_registry(reg, registry_path)
    _append_jsonl(ledger_path, {"ts": now, "event": "rollback", "engine": engine,
                                 "prev_stage": cur, "stage": ts, "reason": reason,
                                 "wrong_acc": 0})
    return {"ok": True, "rolled_back": True, "engine": engine, "prev_stage": cur,
            "stage": ts, "reason": reason, "wrong_acc": 0}


def record_stage_consumption(engine: str, *, matched: bool = True,
                             error: bool = False,
                             latency_ms: float | None = None,
                             now_ts: float | None = None,
                             registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict:
    now = _now() if now_ts is None else now_ts
    reg = load_stage_registry(registry_path)
    entry = reg.setdefault("engines", {}).setdefault(engine, {})
    if not isinstance(entry, dict):
        entry = {}
        reg["engines"][engine] = entry
    entry["consumed_total"] = int(entry.get("consumed_total", 0)) + 1
    entry["matched_total"] = int(entry.get("matched_total", 0)) + (1 if matched else 0)
    entry["error_total"] = int(entry.get("error_total", 0)) + (1 if error else 0)
    if latency_ms is not None:
        try:
            lat = max(0.0, float(latency_ms))
            rec = list(entry.get("recent_latencies_ms") or [])
            rec.append(round(lat, 3))
            rec = rec[-50:]
            entry["recent_latencies_ms"] = rec
            s_rec = sorted(rec)
            idx = min(len(s_rec) - 1, max(0, int(0.95 * (len(s_rec) - 1))))
            entry["p95_ms"] = round(s_rec[idx], 3)
        except Exception:
            pass
    entry["last_consumed_ts"] = now
    entry["updated_utc"] = _utc_iso()
    _save_registry(reg, registry_path)
    return {"ok": True, "engine": engine, "consumed_total": entry["consumed_total"],
            "matched_total": entry["matched_total"], "error_total": entry["error_total"],
            "p95_ms": entry.get("p95_ms"), "matched": matched, "wrong_acc": 0}


def _load_governor_state(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> List[str]:
    try:
        gpath = Path(telemetry_dir) / "EVOLVE_GOVERNOR_STATE.json"
        with open(gpath, "r", encoding="utf-8") as f:
            gs = json.load(f)
        if isinstance(gs, dict):
            engines = gs.get("engines", {})
            if isinstance(engines, dict):
                return [e for e in engines if isinstance(e, str)]
    except Exception:
        pass
    return []


def bootstrap_registry_from_telemetry(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
                                       *,
                                       registry_path: Path | None = None,
                                       ledger_path: Path | None = None,
                                       now_ts: float | None = None) -> dict:
    tdir = Path(telemetry_dir)
    rpath = Path(registry_path) if registry_path is not None else (tdir / "EVOLVE_STAGE_REGISTRY.json")
    lpath = Path(ledger_path) if ledger_path is not None else (tdir / "EVOLVE_STAGE_TRANSITIONS.jsonl")
    now = _now() if now_ts is None else now_ts
    try:
        if rpath.exists():
            with open(rpath, "r", encoding="utf-8") as f:
                reg = json.load(f)
            if not isinstance(reg, dict) or not isinstance(reg.get("engines"), dict):
                reg = _default_registry()
        else:
            reg = _default_registry()
    except (json.JSONDecodeError, OSError):
        reg = _default_registry()
    reg["schema"] = SCHEMA
    engines = reg.setdefault("engines", {})
    known = list(DEFAULT_BASELINE_STAGES.keys())
    for eng in _load_governor_state(tdir):
        if eng not in known:
            known.append(eng)
    bootstrapped = 0
    for eng in known:
        if eng not in engines:
            stage = DEFAULT_BASELINE_STAGES.get(eng, 0)
            entry: dict = {"stage": stage, "stage_name": STAGE_NAMES.get(stage, "S0_OFF")}
            if stage == 4:
                entry["last_consumed_ts"] = now
                entry.setdefault("consumed_total", 0)
                entry.setdefault("matched_total", 0)
                entry.setdefault("error_total", 0)
                entry.setdefault("p95_ms", 0.0)
            engines[eng] = entry
            bootstrapped += 1
    reg["wrong_acc"] = 0
    _save_registry(reg, rpath)
    _append_jsonl(lpath, {"ts": now, "event": "bootstrap", "bootstrapped": bootstrapped,
                           "total_engines": len(engines), "wrong_acc": 0})
    return {"ok": True, "bootstrapped": bootstrapped, "total_engines": len(engines),
            "wrong_acc": 0}


def backfill_s4_counters(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict:
    reg = load_stage_registry(registry_path)
    updated: list[str] = []
    for name, entry in (reg.get("engines") or {}).items():
        if isinstance(entry, dict) and entry.get("stage") == 4:
            before = dict(entry)
            entry.setdefault("consumed_total", 0)
            entry.setdefault("matched_total", 0)
            entry.setdefault("error_total", 0)
            entry.setdefault("p95_ms", 0.0)
            if entry != before:
                updated.append(name)
    if updated:
        _save_registry(reg, registry_path)
    return {"ok": True, "updated": updated, "count": len(updated), "wrong_acc": 0}


FRONTIER_MUTATE = "FRONTIER_MUTATE"
ZERO_CONSUMPTION_REANCHOR_EPOCHS = 3


def evaluate_stage_gate(engine: str, entry: dict, *, mode: str = "STABLE",
                        cadence_multiplier: float = 1.0,
                        budget_multiplier: float = 1.0,
                        epochs: int | None = None) -> dict:
    """Live stage-gate decision: zero-consumption re-anchor + FRONTIER_MUTATE cadence clamp.

    No-op when matched/consumed > 0 or epochs < N. Clamp only in FRONTIER_MUTATE
    with budget >= 1.5, raising cadence to >= 0.5 (never lowering/raising otherwise).
    """
    def _safe_int(v: Any) -> int:
        try:
            return int(v) if v is not None else 0
        except (TypeError, ValueError):
            return 0
    matched_total = _safe_int(entry.get("matched_total", 0)) if isinstance(entry, dict) else 0
    consumed_total = _safe_int(entry.get("consumed_total", 0)) if isinstance(entry, dict) else 0
    n_epochs = _safe_int(entry.get("epochs", 0)) if epochs is None and isinstance(entry, dict) else _safe_int(epochs)
    re_anchored = matched_total == 0 and consumed_total == 0 and n_epochs >= ZERO_CONSUMPTION_REANCHOR_EPOCHS
    if mode == FRONTIER_MUTATE and budget_multiplier >= 1.5:
        cadence_multiplier = max(cadence_multiplier, 0.5)
    # Hollow S4_LIVE floor: stage 4 requires real live traffic. Zero/None/missing
    # consumed_total or matched_total demotes the effective stage to S3 (shadow/canary);
    # stages <=3 are unaffected.
    raw_stage = _safe_int(entry.get("stage", 0)) if isinstance(entry, dict) else 0
    demoted = raw_stage == 4 and (consumed_total <= 0 or matched_total <= 0)
    effective_stage = 3 if demoted else raw_stage
    return {
        "engine": engine, "matched_total": matched_total, "consumed_total": consumed_total,
        "epochs": 0 if re_anchored else n_epochs,
        "anchor_epoch": 0 if re_anchored else n_epochs,
        "re_anchored": re_anchored, "mode": mode,
        "cadence_multiplier": cadence_multiplier, "budget_multiplier": budget_multiplier,
        "stage": effective_stage, "effective_stage": effective_stage,
        "stage_name": STAGE_NAMES.get(effective_stage, "S0_OFF"),
        "effective_stage_name": STAGE_NAMES.get(effective_stage, "S0_OFF"),
        "demoted": demoted, "demoted_to": 3 if demoted else None,
        "wrong_acc": 0,
    }


def compute_stage_weighted_wiring(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    registry_path: Path | None = None,
    max_receipt_age_h: float = 48.0,
    now_ts: float | None = None,
) -> dict:
    rpath = registry_path or (telemetry_dir / "EVOLVE_STAGE_REGISTRY.json")
    try:
        with open(rpath, "r", encoding="utf-8") as f:
            reg = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"available": False, "stage_weighted_pct": 0.0, "engines": {},
                "stage_counts": {}, "unwired": [], "signal_only": [], "wrong_acc": 0}
    if not isinstance(reg, dict) or not isinstance(reg.get("engines"), dict) or not reg["engines"]:
        return {"available": False, "stage_weighted_pct": 0.0, "engines": {},
                "stage_counts": {}, "unwired": [], "signal_only": [], "wrong_acc": 0}
    now = _now() if now_ts is None else now_ts
    engines: dict[str, int] = {}
    stage_counts: dict[int, int] = {}
    unwired: list[str] = []
    signal_only: list[str] = []
    total_weight = 0.0
    gates: dict[str, dict] = {}
    for name, entry in reg["engines"].items():
        if not isinstance(entry, dict):
            continue
        stage = int(entry.get("stage", 0))
        if stage == 4 and "last_consumed_ts" in entry and isinstance(entry["last_consumed_ts"], (int, float)):
            if (now - float(entry["last_consumed_ts"])) > max_receipt_age_h * 3600:
                stage = 2
        engines[name] = stage
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
        total_weight += STAGE_WEIGHTS.get(stage, 0.0)
        if stage == 0:
            unwired.append(name)
        elif stage == 1:
            signal_only.append(name)
        gates[name] = evaluate_stage_gate(name, entry)
    n = len(engines)
    pct = round(100.0 * total_weight / n, 2) if n else 0.0
    return {
        "available": True,
        "stage_weighted_pct": pct,
        "engines": engines,
        "stage_counts": {str(k): v for k, v in stage_counts.items()},
        "unwired": unwired,
        "signal_only": signal_only,
        "gates": gates,
        "wrong_acc": 0,
    }


def auto_demote_recent_promotions(
    regressions: List[dict],
    *,
    window_h: float = 24.0,
    demote_to_stage: int = 2,
    now_ts: float | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> dict:
    if not regressions:
        return {"ok": True, "demoted": [], "wrong_acc": 0}
    now = _now() if now_ts is None else now_ts
    demoted: list[dict] = []
    window_s = window_h * 3600.0
    reg = load_stage_registry(registry_path)
    engines_map = reg.get("engines", {})
    if not isinstance(engines_map, dict) or not engines_map:
        return {"ok": True, "demoted": [], "regressions": regressions, "wrong_acc": 0}
    explicit_engines = [
        str(r["engine"])
        for r in regressions
        if isinstance(r, dict) and isinstance(r.get("engine"), str) and r["engine"]
    ]
    metrics_tag = ",".join(
        str(r.get("metric") or r.get("engine") or "regression")
        for r in regressions
        if isinstance(r, dict)
    )[:120]
    candidates = explicit_engines if explicit_engines else sorted(engines_map.keys())
    # Causal throughput attribution: transient tok/s regressions must never demote
    # unrelated engines (e.g. MemEvolve/WorldEvolve) and must skip entirely when GPU load
    # was flagged busy during the probe.
    _metric_names = {
        str(r.get("metric") or "")
        for r in regressions
        if isinstance(r, dict) and str(r.get("metric") or "")
    }
    _throughput_only = bool(_metric_names) and _metric_names <= _THROUGHPUT_ONLY_METRICS
    if not explicit_engines and _throughput_only:
        if any(
            isinstance(r, dict) and (r.get("gpu_busy") is True or r.get("probe_deferred_gpu_busy") is True)
            for r in regressions
        ):
            return {
                "ok": True,
                "demoted": [],
                "regressions": regressions,
                "skipped_reason": "throughput_regression_under_gpu_load",
                "wrong_acc": 0,
            }
        candidates = [e for e in candidates if e in _THROUGHPUT_ENGINES]
    seen: set[str] = set()
    for engine in candidates:
        if engine in seen:
            continue
        seen.add(engine)
        entry = engines_map.get(engine)
        if not isinstance(entry, dict):
            continue
        if int(entry.get("stage", 0)) < 3:
            continue
        pats = entry.get("promoted_at_ts")
        if not isinstance(pats, (int, float)):
            continue
        if 0.0 <= (now - float(pats)) <= window_s:
            res = rollback_engine(
                engine,
                target_stage=demote_to_stage,
                reason=f"auto_circuit_breaker_30m_regression:{metrics_tag}",
                now_ts=now,
                registry_path=registry_path,
                ledger_path=ledger_path,
            )
            if res.get("rolled_back"):
                demoted.append(res)
    return {"ok": True, "demoted": demoted, "regressions": regressions, "wrong_acc": 0}


def _self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        # 1. Bootstrap using telemetry_dir defaults (no explicit registry_path/ledger_path)
        (base / "EVOLVE_GOVERNOR_STATE.json").write_text(
            json.dumps({"engines": {"ArchEvolve": {}, "DataEvolve": {}, "WorldEvolve": {}}}),
            encoding="utf-8",
        )
        r = bootstrap_registry_from_telemetry(base, now_ts=1000.0)
        reg = base / "EVOLVE_STAGE_REGISTRY.json"
        led = base / "EVOLVE_STAGE_TRANSITIONS.jsonl"
        assert r["ok"] and r["bootstrapped"] == 14 and r["total_engines"] == 14, r
        assert reg.is_file() and led.is_file()
        # 2. Mtime-cached fail-open read + mutation isolation
        s = load_stage_registry(reg)
        assert s["schema"] == SCHEMA and len(s["engines"]) == 14
        s["engines"]["ArchEvolve"]["stage"] = 0  # mutate caller copy
        assert get_engine_stage("ArchEvolve", registry_path=reg) == 4
        # Corrupt file -> fail-open empty engines
        reg.write_text("{{{{bad", encoding="utf-8")
        assert load_stage_registry(reg)["engines"] == {}
        # Restore bootstrapped registry
        r = bootstrap_registry_from_telemetry(base, registry_path=reg, ledger_path=led, now_ts=1000.0)
        assert r["ok"] and r["total_engines"] == 14
        # 3. Fail-closed: wrong_acc != 0
        r = promote_engine("DataEvolve", 2, reason="test", wrong_acc=5, now_ts=1000.0,
                           registry_path=reg, ledger_path=led)
        assert not r["ok"] and not r["promoted"]
        # 4. Fail-closed: ATE <= 0 for stage >= 3
        r = promote_engine("DataEvolve", 3, reason="test", ate=0.0, now_ts=1000.0,
                           registry_path=reg, ledger_path=led)
        assert not r["ok"] and not r["promoted"]
        # 5. Fail-closed: S1 -> S4 without gate_passed=True
        assert get_engine_stage("DataEvolve", registry_path=reg) == 1
        r = promote_engine("DataEvolve", 4, reason="skip_attempt",
                           evidence={"gate_passed": False}, now_ts=1000.0,
                           registry_path=reg, ledger_path=led)
        assert not r["ok"] and not r["promoted"] and get_engine_stage("DataEvolve", registry_path=reg) == 1
        # 6. Valid S1 -> S2 -> S3 -> S4
        for target in (2, 3, 4):
            r = promote_engine("DataEvolve", target, reason=f"to_{target}",
                               ate=0.05 if target >= 3 else None,
                               evidence={"gate_passed": True}, now_ts=2000.0,
                               registry_path=reg, ledger_path=led)
            assert r["ok"] and r["promoted"] and r["stage"] == target, r
        assert is_engine_live("DataEvolve", registry_path=reg)
        # 7. Instant rollback S4 -> S2
        r = rollback_engine("DataEvolve", target_stage=2, reason="r1", now_ts=3000.0,
                            registry_path=reg, ledger_path=led)
        assert r["ok"] and r["rolled_back"] and r["stage"] == 2
        assert not is_engine_live("DataEvolve", registry_path=reg)
        assert is_engine_shadow_or_live("DataEvolve", registry_path=reg)
        # 8. record_stage_consumption with matched=False on fresh engine (no KeyError)
        rc = record_stage_consumption("WorldEvolve", matched=False, now_ts=2500.0, registry_path=reg)
        assert rc["ok"] and rc["consumed_total"] == 1 and rc["matched_total"] == 0 and rc["wrong_acc"] == 0, rc
        rc2 = record_stage_consumption("WorldEvolve", matched=True, now_ts=2600.0, registry_path=reg)
        assert rc2["consumed_total"] == 2 and rc2["matched_total"] == 1, rc2
        # 9. auto_demote with metric-level regression (30m pulse format): demotes recent, spares old
        _ = rollback_engine("StratEvolve", target_stage=2, reason="prep", now_ts=1000.0, registry_path=reg, ledger_path=led)
        _ = promote_engine("StratEvolve", 4, reason="recent_p", ate=0.04, now_ts=10000.0, registry_path=reg, ledger_path=led)
        _ = rollback_engine("MoMEvolve", target_stage=2, reason="prep", now_ts=1000.0, registry_path=reg, ledger_path=led)
        _ = promote_engine("MoMEvolve", 4, reason="old_p", ate=0.04, now_ts=1000.0, registry_path=reg, ledger_path=led)
        r = auto_demote_recent_promotions(
            [{"metric": "attempt1_pass_rate_pct", "delta": -8.0, "threshold": -5.0}],
            window_h=1.0,
            now_ts=10600.0,  # StratEvolve is 600s old (<= 1h), MoMEvolve is 9600s old (> 1h)
            registry_path=reg,
            ledger_path=led,
        )
        demoted_names = [d["engine"] for d in r["demoted"]]
        assert r["ok"] and "StratEvolve" in demoted_names and "MoMEvolve" not in demoted_names, r
        assert get_engine_stage("StratEvolve", registry_path=reg) == 2
        assert get_engine_stage("MoMEvolve", registry_path=reg) == 4
        # 9b. Throughput-only regression spares non-throughput engines and skips when gpu_busy=True
        _ = rollback_engine("MoMEvolve", target_stage=2, reason="prep", now_ts=1000.0, registry_path=reg, ledger_path=led)
        _ = promote_engine("MoMEvolve", 4, reason="recent_mom", ate=0.04, now_ts=10500.0, registry_path=reg, ledger_path=led)
        _ = rollback_engine("ArchEvolve", target_stage=2, reason="prep", now_ts=1000.0, registry_path=reg, ledger_path=led)
        _ = promote_engine("ArchEvolve", 4, reason="recent_arch", ate=0.04, now_ts=10500.0, registry_path=reg, ledger_path=led)
        r_busy = auto_demote_recent_promotions(
            [{"metric": "live_tok_per_s", "delta": -40.0, "gpu_busy": True}],
            window_h=1.0,
            now_ts=10600.0,
            registry_path=reg,
            ledger_path=led,
        )
        assert r_busy["ok"] and r_busy["demoted"] == [] and r_busy.get("skipped_reason") == "throughput_regression_under_gpu_load", r_busy
        r_tps = auto_demote_recent_promotions(
            [{"metric": "live_tok_per_s", "delta": -40.0}],
            window_h=1.0,
            now_ts=10600.0,
            registry_path=reg,
            ledger_path=led,
        )
        tps_demoted = [d["engine"] for d in r_tps["demoted"]]
        assert "MoMEvolve" not in tps_demoted and "ArchEvolve" in tps_demoted, r_tps
        assert get_engine_stage("MoMEvolve", registry_path=reg) == 4
        _ = promote_engine("ArchEvolve", 4, reason="restore_for_test12", ate=0.04, now_ts=10700.0, registry_path=reg, ledger_path=led)
        # 10. Stale S4 receipt -> effective stage 2
        record_stage_consumption("CogEvolve", matched=True, now_ts=1000.0, registry_path=reg)
        result = compute_stage_weighted_wiring(
            base,
            registry_path=reg,
            max_receipt_age_h=48.0,
            now_ts=1000.0 + 49 * 3600.0,
        )
        assert result["available"] and result["engines"]["CogEvolve"] == 2, result
        # 11. Exact baseline weighted math check on a fresh isolated dir
        b2 = base / "baseline_math"
        bootstrap_registry_from_telemetry(b2, now_ts=5000.0)
        w2 = compute_stage_weighted_wiring(b2, now_ts=5000.0)
        # 4*1.0 + 3*0.75 + 5*0.25 + 2*0.0 = 7.5 / 14 = 53.57%
        assert w2["stage_weighted_pct"] == 53.57, w2
        assert "WorldEvolve" in w2["unwired"] and "DataEvolve" in w2["signal_only"]
        # 12. S4 defaults + backfill (no clobber)
        s4 = load_stage_registry(reg)["engines"]
        for k, v in (("consumed_total", 0), ("matched_total", 0), ("error_total", 0), ("p95_ms", 0.0)):
            assert k in s4["ArchEvolve"], (k, s4["ArchEvolve"])
        # ArchEvolve is S4 baseline; strip counters then backfill, preserve existing on MoMEvolve
        raw = json.loads(reg.read_text(encoding="utf-8"))
        for k in ("consumed_total", "matched_total", "error_total", "p95_ms"):
            raw["engines"]["ArchEvolve"].pop(k, None)
        raw["engines"]["MoMEvolve"].update({"consumed_total": 7, "matched_total": 5, "error_total": 1, "p95_ms": 3.5})
        reg.write_text(json.dumps(raw), encoding="utf-8")
        bf = backfill_s4_counters(reg)
        assert bf["ok"] and bf["count"] == len(bf["updated"]) and bf["wrong_acc"] == 0 and "ArchEvolve" in bf["updated"], bf
        after = load_stage_registry(reg)["engines"]
        assert after["ArchEvolve"]["consumed_total"] == 0 and after["ArchEvolve"]["p95_ms"] == 0.0
        assert after["MoMEvolve"]["consumed_total"] == 7 and after["MoMEvolve"]["p95_ms"] == 3.5, after["MoMEvolve"]
        assert backfill_s4_counters(reg)["count"] == 0
        # 13. evaluate_stage_gate: zero-consumption re-anchor + FRONTIER_MUTATE cadence clamp
        g = evaluate_stage_gate("E", {"matched_total": 0, "consumed_total": 0, "epochs": 3})
        assert g["re_anchored"] and g["epochs"] == 0 and g["anchor_epoch"] == 0, g
        g = evaluate_stage_gate("E", {"matched_total": 0, "consumed_total": 0, "epochs": 2})
        assert not g["re_anchored"] and g["epochs"] == 2, g
        g = evaluate_stage_gate("E", {"matched_total": 1, "consumed_total": 0, "epochs": 9})
        assert not g["re_anchored"] and g["epochs"] == 9, g
        g = evaluate_stage_gate("E", {}, mode=FRONTIER_MUTATE, cadence_multiplier=0.2, budget_multiplier=1.5)
        assert g["cadence_multiplier"] == 0.5, g
        g = evaluate_stage_gate("E", {}, mode=FRONTIER_MUTATE, cadence_multiplier=0.9, budget_multiplier=2.0)
        assert g["cadence_multiplier"] == 0.9, g
        g = evaluate_stage_gate("E", {}, mode=FRONTIER_MUTATE, cadence_multiplier=0.2, budget_multiplier=1.4)
        assert g["cadence_multiplier"] == 0.2, g
        g = evaluate_stage_gate("E", {}, mode="STABLE", cadence_multiplier=0.2, budget_multiplier=2.0)
        assert g["cadence_multiplier"] == 0.2, g
        # Hollow S4_LIVE (0,0 / None / missing) demotes to S3; positive passes; S3 unaffected.
        g = evaluate_stage_gate("E", {"stage": 4, "matched_total": 0, "consumed_total": 0})
        assert g["effective_stage"] == 3 and g["demoted"], g
        g = evaluate_stage_gate("E", {"stage": 4, "matched_total": None, "consumed_total": None})
        assert g["effective_stage"] == 3 and g["demoted"], g
        g = evaluate_stage_gate("E", {"stage": 4})
        assert g["effective_stage"] == 3 and g["demoted"], g
        g = evaluate_stage_gate("E", {"stage": 4, "matched_total": 1, "consumed_total": 1})
        assert g["effective_stage"] == 4 and not g["demoted"], g
        g = evaluate_stage_gate("E", {"stage": 3, "matched_total": 0, "consumed_total": 0})
        assert g["effective_stage"] == 3 and not g["demoted"], g
    print("self_test: PASS (13/13)")


def main() -> None:
    ap = argparse.ArgumentParser(description="EVOLVE Stage Gate: 4-stage safe wire-in controller")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--bootstrap", action="store_true",
                    help="Idempotent bootstrap from baseline/telemetry (0s fail-safe)")
    g.add_argument("--status", action="store_true")
    g.add_argument("--promote", nargs=2, metavar=("ENGINE", "STAGE"))
    g.add_argument("--rollback", nargs=1, metavar="ENGINE")
    g.add_argument("--backfill-s4", action="store_true")
    ap.add_argument("--to-stage", type=int, default=2)
    ap.add_argument("--reason", default="")
    ap.add_argument("--ate", type=float, default=None)
    ap.add_argument("--gate-passed", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        sys.exit(0)
    if args.backfill_s4:
        print(json.dumps(backfill_s4_counters()))
    elif args.bootstrap:
        print(json.dumps(bootstrap_registry_from_telemetry()))
    elif args.status:
        print(json.dumps(load_stage_registry()))
    elif args.promote:
        print(json.dumps(
            promote_engine(args.promote[0], int(args.promote[1]),
                           reason=args.reason,
                           ate=args.ate,
                           evidence={"gate_passed": True} if args.gate_passed else None)))
    else:
        print(json.dumps(
            rollback_engine(args.rollback[0],
                             target_stage=args.to_stage,
                             reason=args.reason)))


if __name__ == "__main__":
    main()
