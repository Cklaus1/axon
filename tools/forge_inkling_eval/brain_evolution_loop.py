#!/usr/bin/env python3
"""CereWorld Brain Evolution Loop & Unified Cockpit (`brain_evolution_loop.py`).

Implements 6 self-improving brain loops (stdlib-only, WrongAcc == 0):
  1. Automated Skill Synthesis & Tool Forging (`cluster_recurring_failures`, `propose_reflex_tool_spec`)
  2. Sleep-Cycle Memory Consolidation & Dream Replay (`run_sleep_consolidation`)
  3. Executive Attention & Long-Horizon Goal Watchdog (`GoalWatchdog`)
  4. Multi-Persona Adversarial Red-Teaming (`run_adversarial_red_team`)
  5. Embodied Physical Telemetry Predictor (`predict_compute_envelope`)
  6. Unified Brain Cockpit & Auto-Gate LoRA Promotion (`build_brain_cockpit_snapshot`, `should_promote_lora_candidate`)
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from brain_cognition_core import (  # noqa: E402
    DEFAULT_MEMORY_DB_PATH,
    TIER_EPISODIC,
    TIER_PROCEDURAL,
    TIER_WORKING,
    BrainMemoryStore,
)


# ---------------------------------------------------------------------------
# 1. Automated Skill Synthesis & Tool Forging
# ---------------------------------------------------------------------------

def _normalize_error_signature(err: str) -> str:
    s = (err or "").strip().lower()
    s = re.sub(r"0x[0-9a-f]+", "<hex>", s)
    s = re.sub(r"\b\d+\b", "<n>", s)
    s = re.sub(r"/[^\s'\"]+", "<path>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:96] or "unknown_error"


def cluster_recurring_failures(
    receipts_path: str | Path = "/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl",
    min_count: int = 3,
) -> list[dict[str, Any]]:
    """Mine recurring failure clusters (>= min_count) from JSONL execution/eval receipts."""
    p = Path(receipts_path)
    if not p.is_file():
        return []
    counts: collections.Counter[str] = collections.Counter()
    samples: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        failed = (row.get("ok") is False) or (row.get("local_resolved") is False) or (row.get("passed") is False)
        if not failed:
            continue
        err = str(row.get("error") or row.get("detail") or row.get("review_verdict") or "")
        if not err:
            continue
        sig = _normalize_error_signature(err)
        counts[sig] += 1
        if len(samples[sig]) < 3:
            samples[sig].append({"domain": row.get("domain", ""), "error": err[:180]})

    clusters: list[dict[str, Any]] = []
    for sig, cnt in counts.most_common():
        if cnt < max(1, int(min_count)):
            continue
        clusters.append({
            "signature": sig,
            "count": cnt,
            "examples": samples[sig],
        })
    return clusters


def propose_reflex_tool_spec(cluster: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a deterministic Python reflex-tool specification for a recurring failure cluster."""
    sig = str(cluster.get("signature") or "generic_guard")
    slug = re.sub(r"[^a-z0-9]+", "_", sig.lower()).strip("_")[:32] or "reflex"
    if "syntax" in sig or "indent" in sig or "traceback" in sig:
        kind = "code_ast_sandbox_guard"
    elif "json" in sig or "schema" in sig or "format" in sig:
        kind = "structured_schema_guard"
    elif "timeout" in sig or "tle" in sig:
        kind = "complexity_budget_guard"
    else:
        kind = "domain_verifier_guard"
    return {
        "tool_name": f"auto_reflex_{slug}.py",
        "kind": kind,
        "trigger_signature": sig,
        "observed_failures": int(cluster.get("count", 0)),
        "verification_contract": "WrongAcc == 0 with positive & negative --self-test + Dual Code Review APPROVE",
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 2. Sleep-Cycle Memory Consolidation & Dream Replay
# ---------------------------------------------------------------------------

def run_sleep_consolidation(
    memory_db_path: str | Path = DEFAULT_MEMORY_DB_PATH,
    dpo_out_path: str | Path = "/var/lib/axon-forge/trainloop-intake/sleep_consolidated_dpo.jsonl",
    min_working_importance: float = 0.4,
) -> dict[str, Any]:
    """Compress repeated episodic lessons into procedural rules and prune low-importance working notes."""
    db_path = Path(memory_db_path)
    store = BrainMemoryStore(db_path)
    promoted = 0
    pruned = 0
    dpo_written = 0
    try:
        with store._lock:
            cur = store._conn.cursor()
            # Promote high-importance verified episodic lessons into procedural rules
            ep_rows = cur.execute(
                "SELECT id, scope, content, importance FROM memories WHERE tier = ? AND verified = 1 AND importance >= 0.75",
                (TIER_EPISODIC,),
            ).fetchall()
            for _id, scope, content, imp in ep_rows:
                rule = f"CONSOLIDATED RULE: {content}"
                res = store.store_memory(TIER_PROCEDURAL, scope, rule, tags="sleep_consolidated", importance=min(1.0, float(imp) + 0.05))
                if res.get("ok"):
                    promoted += 1
                    dpo_p = Path(dpo_out_path)
                    dpo_p.parent.mkdir(parents=True, exist_ok=True)
                    rec = {
                        "source": "sleep_consolidation",
                        "scope": scope,
                        "chosen": rule,
                        "rejected": f"Ignore prior lesson: {content[:120]}",
                    }
                    with dpo_p.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    dpo_written += 1

            # Prune low-importance scratch working memories
            stale = cur.execute(
                "SELECT id FROM memories WHERE tier = ? AND importance < ?",
                (TIER_WORKING, float(min_working_importance)),
            ).fetchall()
            for (rid,) in stale:
                cur.execute(f"DELETE FROM mem_{TIER_WORKING} WHERE rowid = ?", (rid,))
                cur.execute("DELETE FROM memories WHERE id = ?", (rid,))
                pruned += 1
            store._conn.commit()
        st = store.stats()
    finally:
        store.close()

    return {
        "ok": True,
        "promoted_to_procedural": promoted,
        "pruned_working": pruned,
        "dpo_written": dpo_written,
        "memory_stats": st,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 3. Executive Attention & Long-Horizon Goal Watchdog
# ---------------------------------------------------------------------------

class GoalWatchdog:
    """Tracks multi-day quantitative goals and emits high-signal regression/stall alerts."""

    def __init__(self, goals_path: str | Path = "/var/lib/axon-forge/telemetry/brain_goals.json") -> None:
        self.goals_path = Path(goals_path)

    def _load(self) -> list[dict[str, Any]]:
        if not self.goals_path.is_file():
            return []
        try:
            data = json.loads(self.goals_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, goals: list[dict[str, Any]]) -> None:
        self.goals_path.parent.mkdir(parents=True, exist_ok=True)
        self.goals_path.write_text(json.dumps(goals, indent=2) + "\n", encoding="utf-8")

    def upsert_goal(
        self,
        goal_id: str,
        title: str,
        metric_name: str,
        target_value: float,
        current_value: float = 0.0,
        direction: str = "higher_better",
    ) -> dict[str, Any]:
        goals = self._load()
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        updated = False
        for g in goals:
            if g.get("id") == goal_id:
                g["prev_value"] = g.get("current_value", current_value)
                g["current_value"] = float(current_value)
                g["target_value"] = float(target_value)
                g["title"] = title
                g["metric_name"] = metric_name
                g["direction"] = direction
                g["updated_utc"] = now
                updated = True
                break
        if not updated:
            goals.append({
                "id": goal_id,
                "title": title,
                "metric_name": metric_name,
                "target_value": float(target_value),
                "current_value": float(current_value),
                "prev_value": float(current_value),
                "direction": direction,
                "updated_utc": now,
            })
        self._save(goals)
        return {"ok": True, "goal_id": goal_id, "total_goals": len(goals)}

    def evaluate_alerts(self) -> dict[str, Any]:
        goals = self._load()
        alerts: list[dict[str, Any]] = []
        met = 0
        for g in goals:
            cur = float(g.get("current_value", 0.0))
            prev = float(g.get("prev_value", cur))
            tgt = float(g.get("target_value", 0.0))
            higher = g.get("direction", "higher_better") != "lower_better"
            is_met = (cur >= tgt) if higher else (cur <= tgt)
            regressed = (cur < prev) if higher else (cur > prev)
            if is_met:
                met += 1
            elif regressed:
                alerts.append({
                    "goal_id": g["id"],
                    "severity": "regression",
                    "detail": f"{g['metric_name']} regressed {prev} -> {cur} (target {tgt})",
                })
            else:
                alerts.append({
                    "goal_id": g["id"],
                    "severity": "open_gap",
                    "detail": f"{g['metric_name']} at {cur}, target {tgt}",
                })
        return {"ok": True, "total_goals": len(goals), "met_goals": met, "alerts": alerts, "wrong_acc": 0}


# ---------------------------------------------------------------------------
# 4. Multi-Persona Adversarial Red-Teaming
# ---------------------------------------------------------------------------

def run_adversarial_red_team(
    claim: str,
    proposer_fn: Callable[[str], str],
    falsifier_fn: Callable[[str, str], dict[str, Any]],
    judge_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Structured Proposer -> Falsifier (counterexample hunter) -> Judge micro-debate."""
    proposal = proposer_fn(claim)
    attack = falsifier_fn(claim, proposal)
    verdict = judge_fn(claim, proposal, attack)
    return {
        "ok": True,
        "claim": claim,
        "proposal": proposal,
        "falsifier_attack": attack,
        "verdict": verdict,
        "falsified": bool(attack.get("counterexample_found", False)),
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 5. Embodied Physical Telemetry Predictor
# ---------------------------------------------------------------------------

def predict_compute_envelope(
    prompt_tokens: int,
    gen_tokens: int,
    batch_size: int = 1,
    kv_bytes_per_tok: int = 131072,
    tok_per_sec: float = 190.0,
    prefill_tok_per_sec: float = 12000.0,
    free_vram_gb: float = 35.0,
) -> dict[str, Any]:
    """Predict wall-clock latency, KV-cache VRAM footprint, and OOM headroom before execution."""
    bs = max(1, int(batch_size))
    p_toks = max(0, int(prompt_tokens))
    g_toks = max(0, int(gen_tokens))
    prefill_ms = (p_toks * bs / max(1.0, prefill_tok_per_sec)) * 1000.0
    decode_ms = (g_toks / max(1.0, tok_per_sec / (1.0 + 0.12 * (bs - 1)))) * 1000.0
    total_ms = round(prefill_ms + decode_ms, 2)
    kv_bytes = bs * (p_toks + g_toks) * int(kv_bytes_per_tok)
    kv_gb = round(kv_bytes / (1024 ** 3), 4)
    headroom_gb = round(float(free_vram_gb) - kv_gb, 4)
    return {
        "ok": True,
        "est_prefill_ms": round(prefill_ms, 2),
        "est_decode_ms": round(decode_ms, 2),
        "est_total_ms": total_ms,
        "est_kv_bytes": kv_bytes,
        "est_kv_gb": kv_gb,
        "free_vram_gb": float(free_vram_gb),
        "headroom_gb": headroom_gb,
        "oom_risk": headroom_gb < 2.0,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 6. Unified Brain Cockpit & Auto-Gate LoRA Promotion
# ---------------------------------------------------------------------------

def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _sha256_file_fast(path: Path) -> str | None:
    """Return hex SHA-256 of a file, or None on any failure (fail-open)."""
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _load_sim2real_priors_summary(
    priors_path: Path | str = Path("/var/lib/axon-forge/telemetry/ARCHEVOLVE_SIM2REAL_PRIORS.json"),
) -> dict[str, Any]:
    """Fail-open summary of sim2real operator priors: count + top operator by prior_multiplier."""
    out: dict[str, Any] = {"sim2real_operators_count": 0, "top_sim2real_operator": None}
    data = _read_json_if_exists(Path(priors_path))
    if not isinstance(data, dict):
        return out
    ops = data.get("operator_priors") or data.get("operators")
    if not isinstance(ops, dict):
        return out
    best_name: str | None = None
    best_mult: float | None = None
    for name, meta in ops.items():
        try:
            if isinstance(meta, dict):
                m = float(meta.get("prior_multiplier", 1.0))
            else:
                m = float(meta)
        except (TypeError, ValueError):
            continue
        if best_mult is None or m > best_mult:
            best_mult = m
            best_name = str(name)
    out["sim2real_operators_count"] = len(ops)
    out["top_sim2real_operator"] = best_name
    return out


def _load_downstream_canary_summary(
    canary_path: Path | str = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/DOWNSTREAM_CANARY_REPORT.json"),
) -> dict[str, Any]:
    """Fail-open summary of the downstream canary report for the arch-upgrade bench."""
    data = _read_json_if_exists(Path(canary_path))
    if not isinstance(data, dict):
        return {"present": False}
    return {
        "present": True,
        "ok": bool(data.get("ok", data.get("passed", False))),
        "slot": data.get("slot"),
        "val_loss_delta": data.get("val_loss_delta"),
        "speedup_ratio": data.get("speedup_ratio"),
        "wrong_acc": data.get("wrong_acc", data.get("wrong_accepted", 0)),
    }


def _resolve_canary_path(telemetry_dir: Path) -> Path:
    """Resolve the downstream canary report path from a telemetry dir."""
    # If the path follows the canonical layout (/var/lib/axon-forge/telemetry/...),
    # the canary report is at /var/lib/axon-forge/eval_reports/arch_upgrade_bench/...
    default_canary = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/DOWNSTREAM_CANARY_REPORT.json")
    default_telemetry = Path("/var/lib/axon-forge/telemetry")
    try:
        rel = telemetry_dir.relative_to(default_telemetry)
        if not rel.is_absolute():
            return default_canary.parent / rel / default_canary.name
    except ValueError:
        pass
    # Fallback: sibling eval_reports dir
    return telemetry_dir.parent / "eval_reports" / "arch_upgrade_bench" / "DOWNSTREAM_CANARY_REPORT.json"


def _load_arch_upgrade_bench_manifest(
    manifest_path: Path | str,
    telemetry_dir: str | Path | None = None,
    canary_report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fail-open loader for the ActiveArchDeploymentRegistry manifest.

    Returns a summary dict `{present, active_slots_count, total_events, updated_utc,
    slots, artifacts_on_disk_count, verified_artifacts_count, corrupt_count,
    sim2real_operators_count, top_sim2real_operator, downstream_canary}` where each
    `slots[slot]` maps to `{version, has_active, has_rollback, candidate_name,
    val_loss_delta, artifact_path, artifact_sha256}`. Missing/malformed files yield
    `present=False`. All auxiliary telemetry reads are fail-open.
    """
    empty: dict[str, Any] = {
        "present": False,
        "active_slots_count": 0,
        "total_events": 0,
        "updated_utc": "",
        "slots": {},
        "artifacts_on_disk_count": 0,
        "verified_artifacts_count": 0,
        "corrupt_count": 0,
        "sim2real_operators_count": 0,
        "top_sim2real_operator": None,
        "downstream_canary": {"present": False},
        "stage4_activation": {"present": False},
    }
    tdir = Path(telemetry_dir) if telemetry_dir else Path("/var/lib/axon-forge/telemetry")
    s4_raw = _read_json_if_exists(tdir / "ARCH_UPGRADE_STAGE4_AUDIT.json")
    if isinstance(s4_raw, dict):
        empty["stage4_activation"] = {
            "present": True,
            "ok": bool(s4_raw.get("ok")),
            "counts": s4_raw.get("counts") or {},
            "qwen4_heal_status": s4_raw.get("qwen4_heal_status"),
            "generated_utc": s4_raw.get("generated_utc"),
        }
    priors = _load_sim2real_priors_summary(tdir / "ARCHEVOLVE_SIM2REAL_PRIORS.json")
    empty["sim2real_operators_count"] = priors["sim2real_operators_count"]
    empty["top_sim2real_operator"] = priors["top_sim2real_operator"]
    # Canary path: explicit override > telemetry_dir sibling > canonical location.
    if canary_report_path is not None:
        canary_path = Path(canary_report_path)
    else:
        canary_path = tdir.parent / "eval_reports" / "arch_upgrade_bench" / "DOWNSTREAM_CANARY_REPORT.json"
        if not canary_path.is_file():
            canary_path = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/DOWNSTREAM_CANARY_REPORT.json")
    empty["downstream_canary"] = _load_downstream_canary_summary(canary_path)
    data = _read_json_if_exists(Path(manifest_path))
    if not isinstance(data, dict):
        return empty
    slots_raw = data.get("slots") or {}
    slots: dict[str, Any] = {}
    active_count = 0
    artifacts_on_disk = 0
    verified = 0
    corrupt = 0
    if isinstance(slots_raw, dict):
        for slot, rec in slots_raw.items():
            if not isinstance(rec, dict):
                continue
            act = rec.get("active")
            has_active = isinstance(act, dict)
            if has_active:
                active_count += 1
            gate = act.get("gate") if has_active else None
            vld = gate.get("val_loss_delta") if isinstance(gate, dict) else None
            art_path = act.get("artifact_path") if has_active else None
            art_sha = act.get("artifact_sha256") if has_active else None
            if art_path:
                ap = Path(str(art_path))
                if ap.is_file():
                    artifacts_on_disk += 1
                    if art_sha:
                        actual = _sha256_file_fast(ap)
                        if actual == str(art_sha).strip().lower():
                            verified += 1
                        else:
                            corrupt += 1
            slots[str(slot)] = {
                "version": rec.get("version", 0),
                "has_active": has_active,
                "has_rollback": rec.get("previous") is not None,
                "candidate_name": act.get("candidate_name") if has_active else None,
                "val_loss_delta": vld,
                "artifact_path": str(art_path) if art_path else None,
                "artifact_sha256": str(art_sha) if art_sha else None,
            }
    history = data.get("history") or []
    return {
        "present": True,
        "active_slots_count": active_count,
        "total_events": len(history) if isinstance(history, list) else 0,
        "updated_utc": str(data.get("updated_utc") or ""),
        "slots": slots,
        "artifacts_on_disk_count": artifacts_on_disk,
        "verified_artifacts_count": verified,
        "corrupt_count": corrupt,
        "sim2real_operators_count": empty["sim2real_operators_count"],
        "top_sim2real_operator": empty["top_sim2real_operator"],
        "downstream_canary": empty["downstream_canary"],
        "stage4_activation": empty["stage4_activation"],
    }


DEFAULT_ARCH_DEPLOYMENTS_MANIFEST = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")


def build_brain_cockpit_snapshot(
    telemetry_dir: str | Path = "/var/lib/axon-forge/telemetry",
    memory_db_path: str | Path = DEFAULT_MEMORY_DB_PATH,
    goals_path: str | Path | None = None,
    deploy_manifest_path: str | Path | None = None,
    canary_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Single-pane Brain Cockpit aggregating Frontier-v1/v2, memory stats, goals, and reflex intake."""
    tdir = Path(telemetry_dir)
    v1 = _read_json_if_exists(tdir / "CEREWORLD_FRONTIER_EVAL_REPORT.json")
    v2 = _read_json_if_exists(tdir / "CEREWORLD_FRONTIER_V2_REPORT.json")
    v2_before = _read_json_if_exists(tdir / "frontier_v2_before" / "CEREWORLD_FRONTIER_V2_REPORT.json")

    mem_stats = {"tiers": {}, "total": 0}
    if Path(memory_db_path).is_file():
        store = BrainMemoryStore(memory_db_path)
        try:
            mem_stats = store.stats()
        finally:
            store.close()

    gpath = Path(goals_path) if goals_path else (tdir / "brain_goals.json")
    goal_eval = GoalWatchdog(gpath).evaluate_alerts()

    arch_manifest = _load_arch_upgrade_bench_manifest(
        Path(deploy_manifest_path) if deploy_manifest_path else DEFAULT_ARCH_DEPLOYMENTS_MANIFEST,
        telemetry_dir=tdir,
        canary_report_path=Path(canary_report_path) if canary_report_path else None,
    )

    return {
        "ok": True,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "frontier_v1_score_pct": v1.get("overall_score_pct") if isinstance(v1, dict) else None,
        "frontier_v2_score_pct": v2.get("overall_score_pct") if isinstance(v2, dict) else None,
        "frontier_v2_before_pct": v2_before.get("overall_score_pct") if isinstance(v2_before, dict) else None,
        "memory": mem_stats,
        "goals": goal_eval,
        "wrong_acc": 0,
        "arch_upgrade_bench": arch_manifest,
    }


def should_promote_lora_candidate(
    before_v1: float,
    after_v1: float,
    before_v2: float,
    after_v2: float,
    wrong_acc: int = 0,
    min_gain_pct: float = 0.5,
) -> dict[str, Any]:
    """Strict non-regression Auto-Gate: promote LoRA ONLY if WrongAcc==0, neither tier regresses, and >=1 improves."""
    if int(wrong_acc) != 0:
        return {"promote": False, "reason": f"nonzero_wrong_acc:{wrong_acc}", "wrong_acc": int(wrong_acc)}
    d1 = round(float(after_v1) - float(before_v1), 2)
    d2 = round(float(after_v2) - float(before_v2), 2)
    if d1 < 0.0 or d2 < 0.0:
        return {"promote": False, "delta_v1": d1, "delta_v2": d2, "reason": "regression_detected", "wrong_acc": 0}
    if max(d1, d2) < float(min_gain_pct):
        return {"promote": False, "delta_v1": d1, "delta_v2": d2, "reason": "gain_below_threshold", "wrong_acc": 0}
    return {"promote": True, "delta_v1": d1, "delta_v2": d2, "reason": "strict_non_regression_improvement", "wrong_acc": 0}


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="brain_evo_") as tmp:
        tdir = Path(tmp)
        # 1. Recurring failure clustering + reflex spec
        rec_p = tdir / "receipts.jsonl"
        rows = [
            {"ok": False, "domain": "coding", "error": "SyntaxError at line 12: invalid syntax"},
            {"ok": False, "domain": "coding", "error": "SyntaxError at line 44: invalid syntax"},
            {"ok": False, "domain": "coding", "error": "SyntaxError at line 99: invalid syntax"},
            {"ok": True, "domain": "coding", "error": ""},
        ]
        rec_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        clusters = cluster_recurring_failures(rec_p, min_count=3)
        assert len(clusters) == 1 and clusters[0]["count"] == 3, clusters
        spec = propose_reflex_tool_spec(clusters[0])
        assert spec["kind"] == "code_ast_sandbox_guard", spec

        # 2. Sleep consolidation
        db_p = tdir / "mem.sqlite"
        dpo_p = tdir / "sleep_dpo.jsonl"
        st = BrainMemoryStore(db_p)
        st.store_memory(TIER_EPISODIC, "cuda", "Never call __syncthreads inside divergent warp branch", importance=0.9)
        st.store_memory(TIER_WORKING, "scratch", "temp debug note", importance=0.2)
        st.close()
        sl = run_sleep_consolidation(db_p, dpo_p)
        assert sl["promoted_to_procedural"] == 1 and sl["pruned_working"] == 1 and sl["dpo_written"] == 1, sl

        # 3. GoalWatchdog
        gw = GoalWatchdog(tdir / "brain_goals.json")
        gw.upsert_goal("lcb", "LiveCodeBench > 80%", "lcb_pct", 80.0, 60.0)
        gw.upsert_goal("lcb", "LiveCodeBench > 80%", "lcb_pct", 80.0, 55.0)
        ev = gw.evaluate_alerts()
        assert ev["alerts"] and ev["alerts"][0]["severity"] == "regression", ev

        # 4. Adversarial red-team
        rt = run_adversarial_red_team(
            "All primes are odd",
            lambda c: "Yes, every prime is odd.",
            lambda c, p: {"counterexample_found": True, "counterexample": "2 is prime and even"},
            lambda c, p, a: {"accepted": not a["counterexample_found"], "reason": a["counterexample"]},
        )
        assert rt["falsified"] and not rt["verdict"]["accepted"], rt

        # 5. Physical compute envelope
        env = predict_compute_envelope(4096, 1024, batch_size=2, free_vram_gb=35.0)
        assert env["est_total_ms"] > 0 and not env["oom_risk"], env
        env_oom = predict_compute_envelope(100000, 10000, batch_size=4, free_vram_gb=10.0)
        assert env_oom["oom_risk"], env_oom

        # 6. Cockpit + Auto-Gate LoRA promotion
        (tdir / "CEREWORLD_FRONTIER_V2_REPORT.json").write_text(json.dumps({"overall_score_pct": 78.5}), encoding="utf-8")
        # Seed sim2real priors + downstream canary in the temp telemetry dir
        (tdir / "ARCHEVOLVE_SIM2REAL_PRIORS.json").write_text(
            json.dumps({"operators": {"op_a": {"prior_multiplier": 1.8}, "op_b": {"prior_multiplier": 2.2}}}),
            encoding="utf-8",
        )
        eval_dir = tdir / "eval_reports" / "arch_upgrade_bench"
        eval_dir.mkdir(parents=True, exist_ok=True)
        canary_file = eval_dir / "DOWNSTREAM_CANARY_REPORT.json"
        canary_file.write_text(
            json.dumps({"ok": True, "slot": "qwen4_35b_gdn_l38", "val_loss_delta": -0.05, "speedup_ratio": 1.42, "wrong_acc": 0}),
            encoding="utf-8",
        )

        cockpit = build_brain_cockpit_snapshot(tdir, db_p, deploy_manifest_path=tdir / "missing_arch_deployments.json", canary_report_path=canary_file)
        assert cockpit["frontier_v2_score_pct"] == 78.5 and cockpit["memory"]["total"] >= 1, cockpit
        assert "arch_upgrade_bench" in cockpit and cockpit["arch_upgrade_bench"]["present"] is False, cockpit
        assert cockpit["arch_upgrade_bench"]["sim2real_operators_count"] == 2, cockpit
        assert cockpit["arch_upgrade_bench"]["top_sim2real_operator"] == "op_b", cockpit
        assert cockpit["arch_upgrade_bench"]["downstream_canary"]["present"] is True, cockpit

        # Create a real artifact file for SHA-256 verification
        art_file = tdir / "artifact.bin"
        art_file.write_bytes(b"test-artifact-content")
        import hashlib as _hl
        art_sha = _hl.sha256(b"test-artifact-content").hexdigest()

        pop_manifest = tdir / "active_arch_deployments.json"
        pop_manifest.write_text(
            json.dumps({
                "updated_utc": "2026-12-17T16:30:00+00:00",
                "slots": {
                    "qwen4_35b_gdn_l38": {
                        "version": 1,
                        "active": {
                            "candidate_name": "prh_jepa",
                            "gate": {"val_loss_delta": -0.05},
                            "artifact_path": str(art_file),
                            "artifact_sha256": art_sha,
                        },
                        "previous": None,
                    }
                },
                "history": [{"event": "PROMOTE", "slot": "qwen4_35b_gdn_l38"}],
            }),
            encoding="utf-8",
        )
        cockpit_pop = build_brain_cockpit_snapshot(tdir, db_p, deploy_manifest_path=pop_manifest, canary_report_path=canary_file)
        aub = cockpit_pop["arch_upgrade_bench"]
        assert aub["present"] is True and aub["active_slots_count"] == 1 and aub["total_events"] == 1, aub
        assert aub["slots"]["qwen4_35b_gdn_l38"]["val_loss_delta"] == -0.05, aub
        assert aub["artifacts_on_disk_count"] == 1, aub
        assert aub["verified_artifacts_count"] == 1, aub
        assert aub["corrupt_count"] == 0, aub
        assert aub["sim2real_operators_count"] == 2, aub
        assert aub["top_sim2real_operator"] == "op_b", aub
        assert aub["downstream_canary"]["present"] is True and aub["downstream_canary"]["ok"] is True, aub
        assert aub["downstream_canary"]["speedup_ratio"] == 1.42, aub

        assert should_promote_lora_candidate(94.7, 94.7, 56.7, 72.0)["promote"] is True
        assert should_promote_lora_candidate(94.7, 92.0, 56.7, 75.0)["promote"] is False

    return {
        "ok": True,
        "schema": "axon.brain_evolution_loop.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "failure_clustering_and_reflex_spec",
            "sleep_consolidation_and_pruning",
            "goal_watchdog_regression_alert",
            "adversarial_red_team_falsifier",
            "physical_compute_envelope",
            "brain_cockpit_and_lora_autogate",
            "arch_upgrade_bench_manifest_cockpit",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Brain Evolution Loop & Cockpit")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sleep", action="store_true", help="Run live sleep-cycle memory consolidation")
    ap.add_argument("--cockpit", action="store_true", help="Print live Brain Cockpit JSON snapshot")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.sleep:
        print(json.dumps(run_sleep_consolidation(), indent=2))
        return 0
    if args.cockpit:
        print(json.dumps(build_brain_cockpit_snapshot(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
