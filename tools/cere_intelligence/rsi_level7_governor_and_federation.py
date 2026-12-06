#!/usr/bin/env python3
"""Waves 9 & 10 (#1181-#1200): RSI Level-7 Governor, VoI Pivot, Anti-Collapse & Federation.

Implements:
  1. **Budget & Spot-VM Reaper Governor (#1181-#1182, #1189)**:
     - ``DailyBudgetGovernor`` enforcing Eastern Time daily hard USD caps for
       Gemini API and Spot GCP workloads.
     - ``SpotVMReaperGovernor`` inspecting ``gcloud compute instances/disks`` for
       orphaned ``cere-rsi-burst-*`` resources older than ``90`` minutes.
     - ``ColabFirstComputeRouter`` routing GPU bursts to Colab G4 first and
       falling back to Spot G4 only when Colab is unavailable and Spot budget
       permits.
  2. **VoI Lever Router & Diminishing-Returns Pivot (#1183-#1184)**:
     - ``VoILeverRouter`` computing empirical ``ΔPass / $`` across
       ``tool_synthesis``, ``hydrogen_distill``, ``arch_scaling``, and
       ``l6_expert_swap``, and triggering an automatic orthogonal lever pivot
       whenever ``CITB Gap`` stalls ``< 0.5%`` for ``3`` consecutive cycles.
  3. **Institutional Memory Auto-Updater & Anti-Collapse Monitor (#1185-#1188)**:
     - ``InstitutionalMemoryUpdater``: Temporal KG auto-invalidation
       (``RESOLVED`` with PR/SHA receipt) + automatic Eastern Time Markdown
       ledger append (strictly ``America/New_York``, zero ``UTC`` strings).
     - ``GenerationalCollapseMonitor``: Python AST node-type entropy floor &
       n-gram diversity collapse detector across self-training generations.
     - ``AuditToPyTorchFalsificationGenerator``: translates checkpoint
       ``audit.json`` anomalies into falsifiable 1-factor PyTorch hypotheses.
  4. **Fleet Blackout Policy Engine (#1190)**:
     - Blocks ``evo`` strictly during ``03:50-07:05 AM ET``.
     - Unconditionally blocks ``megapc-wsl`` and production ``:18307``.
     - Strictly read-only SHA-256 verification of
       ``/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`` against
       ``eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353``.
  5. **Production Canary, Shadow-Traffic Scorer, Federation & Level-7 Auditor (#1191-#1200)**:
     - ``ShadowTrafficScorer`` (strictly read-only on prod JSONL logs; async
       prod->dev candidate scoring).
     - ``CanaryRolloutGate`` requiring ``>= 3`` clean cycles,
       ``Holdout-B p < 0.01``, ``refusal_violation_rate < 1e-8``, and explicit
       human approval.
     - ``FederatedEvoIntakeVerifier`` enforcing off-peak ``evo`` window +
       SHA-256 manifest digest verification.
     - ``ScaffoldInternalizationTrigger`` detecting ``Turn-2 lift >= +15 pp``
       and auto-queuing the next ``Arm 2 v(N+1)`` weight internalization job.
     - ``CostOfIntelligenceTracker`` tracking ``$/Verified-Task-Solved``.
     - ``Level7CompoundingAuditor`` certifying the 3-cycle Level-7 autonomous
       compounding milestone with a signed SHA-256 receipt.

All timestamps strictly use Eastern Time (``America/New_York``, ET) with zero
``UTC`` strings.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence.formal_self_play_verifier import verify_proof_bundle

ET_ZONE = ZoneInfo("America/New_York")

EXPECTED_PERF_BASELINE_PATH = Path(
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"
)
EXPECTED_PERF_BASELINE_SHA256 = (
    "eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353"
)

EVO_BLACKOUT_START_ET = dt.time(3, 50)
EVO_BLACKOUT_END_ET = dt.time(7, 5)
FORBIDDEN_HOSTS = frozenset({"megapc-wsl", "megapc", "megapc.local"})
FORBIDDEN_PROD_PORT = 18307

BURST_RESOURCE_PREFIX = "cere-rsi-burst-"
DEFAULT_ORPHAN_AGE_MINUTES = 90

CANONICAL_VOI_LEVERS: tuple[str, ...] = (
    "tool_synthesis",
    "hydrogen_distill",
    "arch_scaling",
    "l6_expert_swap",
)

SCHEMA_BUDGET_DECISION = "cere.level7_governor.budget_decision/v1"
SCHEMA_REAPER_REPORT = "cere.level7_governor.spot_reaper/v1"
SCHEMA_COMPUTE_ROUTE = "cere.level7_governor.compute_route/v1"
SCHEMA_VOI_DECISION = "cere.level7_governor.voi_lever_decision/v1"
SCHEMA_COLLAPSE_AUDIT = "cere.level7_governor.collapse_audit/v1"
SCHEMA_BLACKOUT_VERDICT = "cere.level7_governor.fleet_blackout/v1"
SCHEMA_SHADOW_SCORE = "cere.level7_governor.shadow_traffic_score/v1"
SCHEMA_CANARY_GATE = "cere.level7_governor.canary_rollout_gate/v1"
SCHEMA_FEDERATED_INTAKE = "cere.level7_governor.federated_evo_intake/v1"
SCHEMA_INTERNALIZATION = "cere.level7_governor.scaffold_internalization/v1"
SCHEMA_LEVEL7_AUDIT = "cere.level7_governor.level7_compounding_audit/v1"


def now_et() -> dt.datetime:
    return dt.datetime.now(ET_ZONE)


def format_et(ts: dt.datetime | None = None) -> str:
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def et_date_key(ts: dt.datetime | None = None) -> str:
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Budget Governor, Spot-VM Reaper & Colab-G4-First Router (#1181-#1182, #1189)
# ---------------------------------------------------------------------------


@dataclass
class BudgetDecision:
    schema_version: str
    timestamp_et: str
    et_date: str
    channel: str  # "gemini_api" | "spot_gcp"
    requested_usd: float
    approved: bool
    reason: str
    channel_spent_usd: float
    channel_cap_usd: float
    total_spent_usd: float
    total_cap_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DailyBudgetGovernor:
    """Fail-closed daily hard USD budget governor (ET date-partitioned) for Gemini API & Spot GCP."""

    def __init__(
        self,
        gemini_daily_cap_usd: float = 25.0,
        spot_gcp_daily_cap_usd: float = 40.0,
        total_daily_cap_usd: float | None = None,
        ledger_path: str | Path | None = None,
    ) -> None:
        self.caps: dict[str, float] = {
            "gemini_api": float(gemini_daily_cap_usd),
            "spot_gcp": float(spot_gcp_daily_cap_usd),
        }
        self.total_daily_cap_usd = (
            float(total_daily_cap_usd)
            if total_daily_cap_usd is not None
            else float(gemini_daily_cap_usd + spot_gcp_daily_cap_usd)
        )
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._daily_spend: dict[str, dict[str, float]] = {}
        self._events: list[dict[str, Any]] = []
        if self.ledger_path is not None and self.ledger_path.is_file():
            try:
                loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self._daily_spend = loaded.get("daily_spend", {})
                self._events = loaded.get("events", [])
            except Exception:
                pass

    def _persist(self) -> None:
        if self.ledger_path is None:
            return
        _atomic_write_text(
            self.ledger_path,
            json.dumps(
                {
                    "updated_at_et": format_et(),
                    "caps": self.caps,
                    "total_daily_cap_usd": self.total_daily_cap_usd,
                    "daily_spend": self._daily_spend,
                    "events": self._events,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    def spent_today(self, channel: str, at_et: dt.datetime | None = None) -> float:
        day = et_date_key(at_et)
        return float(self._daily_spend.get(day, {}).get(channel, 0.0))

    def total_spent_today(self, at_et: dt.datetime | None = None) -> float:
        day = et_date_key(at_et)
        return float(sum(self._daily_spend.get(day, {}).values()))

    def remaining_budget(self, channel: str, at_et: dt.datetime | None = None) -> float:
        if channel not in self.caps:
            raise ValueError(f"Unknown budget channel: {channel!r}")
        ch_rem = max(0.0, self.caps[channel] - self.spent_today(channel, at_et))
        tot_rem = max(0.0, self.total_daily_cap_usd - self.total_spent_today(at_et))
        return min(ch_rem, tot_rem)

    def authorize_spend(
        self,
        channel: str,
        amount_usd: float,
        purpose: str = "",
        at_et: dt.datetime | None = None,
        record_if_approved: bool = True,
    ) -> BudgetDecision:
        ts_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        day = et_date_key(ts_et)
        if channel not in self.caps:
            raise ValueError(f"Unknown budget channel: {channel!r}. Expected one of {sorted(self.caps)}")
        req = float(amount_usd)
        if req < 0 or not math.isfinite(req):
            return BudgetDecision(
                schema_version=SCHEMA_BUDGET_DECISION,
                timestamp_et=format_et(ts_et),
                et_date=day,
                channel=channel,
                requested_usd=req,
                approved=False,
                reason="invalid_negative_or_nonfinite_amount",
                channel_spent_usd=self.spent_today(channel, ts_et),
                channel_cap_usd=self.caps[channel],
                total_spent_usd=self.total_spent_today(ts_et),
                total_cap_usd=self.total_daily_cap_usd,
            )

        cur_ch = self.spent_today(channel, ts_et)
        cur_tot = self.total_spent_today(ts_et)
        ch_cap = self.caps[channel]

        if cur_ch + req > ch_cap + 1e-9:
            return BudgetDecision(
                schema_version=SCHEMA_BUDGET_DECISION,
                timestamp_et=format_et(ts_et),
                et_date=day,
                channel=channel,
                requested_usd=round(req, 4),
                approved=False,
                reason=f"channel_daily_cap_exceeded:{channel}",
                channel_spent_usd=round(cur_ch, 4),
                channel_cap_usd=ch_cap,
                total_spent_usd=round(cur_tot, 4),
                total_cap_usd=self.total_daily_cap_usd,
            )

        if cur_tot + req > self.total_daily_cap_usd + 1e-9:
            return BudgetDecision(
                schema_version=SCHEMA_BUDGET_DECISION,
                timestamp_et=format_et(ts_et),
                et_date=day,
                channel=channel,
                requested_usd=round(req, 4),
                approved=False,
                reason="total_daily_cap_exceeded",
                channel_spent_usd=round(cur_ch, 4),
                channel_cap_usd=ch_cap,
                total_spent_usd=round(cur_tot, 4),
                total_cap_usd=self.total_daily_cap_usd,
            )

        if record_if_approved:
            self._daily_spend.setdefault(day, {})[channel] = round(cur_ch + req, 6)
            self._events.append(
                {
                    "timestamp_et": format_et(ts_et),
                    "et_date": day,
                    "channel": channel,
                    "amount_usd": round(req, 4),
                    "purpose": purpose,
                }
            )
            self._persist()
            cur_ch += req
            cur_tot += req

        return BudgetDecision(
            schema_version=SCHEMA_BUDGET_DECISION,
            timestamp_et=format_et(ts_et),
            et_date=day,
            channel=channel,
            requested_usd=round(req, 4),
            approved=True,
            reason="approved",
            channel_spent_usd=round(cur_ch, 4),
            channel_cap_usd=ch_cap,
            total_spent_usd=round(cur_tot, 4),
            total_cap_usd=self.total_daily_cap_usd,
        )


def _parse_iso_to_et(ts_str: str) -> dt.datetime:
    s = ts_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ET_ZONE)
    return parsed.astimezone(ET_ZONE)


class SpotVMReaperGovernor:
    """Detects and optionally reaps orphaned ``cere-rsi-burst-*`` GCP Spot VMs and disks > 90 min."""

    def __init__(
        self,
        max_age_minutes: int = DEFAULT_ORPHAN_AGE_MINUTES,
        resource_prefix: str = BURST_RESOURCE_PREFIX,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.max_age_minutes = int(max_age_minutes)
        self.resource_prefix = str(resource_prefix)
        self.runner = runner

    def _run_gcloud_json(self, cmd: list[str]) -> tuple[list[dict[str, Any]], str | None]:
        try:
            proc = self.runner(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                return [], (proc.stderr or proc.stdout).strip() or f"exit={proc.returncode}"
            parsed = json.loads(proc.stdout or "[]")
            return (parsed if isinstance(parsed, list) else []), None
        except Exception as exc:
            return [], str(exc)

    def scan_and_reap(
        self,
        dry_run: bool = True,
        at_et: dt.datetime | None = None,
    ) -> dict[str, Any]:
        cur_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        instances, inst_err = self._run_gcloud_json(
            ["gcloud", "compute", "instances", "list", "--format=json"]
        )
        disks, disk_err = self._run_gcloud_json(
            ["gcloud", "compute", "disks", "list", "--format=json"]
        )

        orphaned_instances: list[dict[str, Any]] = []
        orphaned_disks: list[dict[str, Any]] = []
        reap_actions: list[dict[str, Any]] = []

        for inst in instances:
            name = str(inst.get("name", ""))
            if not name.startswith(self.resource_prefix):
                continue
            created_raw = str(inst.get("creationTimestamp", ""))
            if not created_raw:
                continue
            created_et = _parse_iso_to_et(created_raw)
            age_min = (cur_et - created_et).total_seconds() / 60.0
            if age_min > self.max_age_minutes:
                zone = str(inst.get("zone", "")).rsplit("/", 1)[-1]
                rec = {
                    "resource_type": "instance",
                    "name": name,
                    "zone": zone,
                    "created_at_et": format_et(created_et),
                    "age_minutes": round(age_min, 2),
                    "status": str(inst.get("status", "")),
                }
                orphaned_instances.append(rec)
                if not dry_run:
                    cmd = ["gcloud", "compute", "instances", "delete", name, "--quiet"]
                    if zone:
                        cmd.extend(["--zone", zone])
                    proc = self.runner(cmd, capture_output=True, text=True, timeout=60, check=False)
                    reap_actions.append({"resource": name, "type": "instance", "reaped": proc.returncode == 0})

        for disk in disks:
            name = str(disk.get("name", ""))
            if not name.startswith(self.resource_prefix):
                continue
            users = disk.get("users") or []
            if users:
                continue  # Attached disk — not orphaned
            created_raw = str(disk.get("creationTimestamp", ""))
            if not created_raw:
                continue
            created_et = _parse_iso_to_et(created_raw)
            age_min = (cur_et - created_et).total_seconds() / 60.0
            if age_min > self.max_age_minutes:
                zone = str(disk.get("zone", "")).rsplit("/", 1)[-1]
                rec = {
                    "resource_type": "disk",
                    "name": name,
                    "zone": zone,
                    "created_at_et": format_et(created_et),
                    "age_minutes": round(age_min, 2),
                }
                orphaned_disks.append(rec)
                if not dry_run:
                    cmd = ["gcloud", "compute", "disks", "delete", name, "--quiet"]
                    if zone:
                        cmd.extend(["--zone", zone])
                    proc = self.runner(cmd, capture_output=True, text=True, timeout=60, check=False)
                    reap_actions.append({"resource": name, "type": "disk", "reaped": proc.returncode == 0})

        return {
            "schema_version": SCHEMA_REAPER_REPORT,
            "timestamp_et": format_et(cur_et),
            "dry_run": dry_run,
            "max_age_minutes": self.max_age_minutes,
            "resource_prefix": self.resource_prefix,
            "errors": [e for e in (inst_err, disk_err) if e],
            "orphaned_instances": orphaned_instances,
            "orphaned_disks": orphaned_disks,
            "total_orphans_detected": len(orphaned_instances) + len(orphaned_disks),
            "reap_actions": reap_actions,
        }


class ColabFirstComputeRouter:
    """#1189: Routes GPU burst jobs to Colab G4 first, with Spot G4 fallback governed by budget."""

    def __init__(self, budget_governor: DailyBudgetGovernor) -> None:
        self.budget_governor = budget_governor

    def route_job(
        self,
        job_name: str,
        estimated_gpu_hours: float,
        colab_g4_available: bool,
        colab_g4_quota_hours: float,
        spot_g4_usd_per_hour: float = 0.85,
        spot_g4_available: bool = True,
        at_et: dt.datetime | None = None,
    ) -> dict[str, Any]:
        ts_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        hours = max(float(estimated_gpu_hours), 0.0)

        if colab_g4_available and colab_g4_quota_hours >= hours:
            return {
                "schema_version": SCHEMA_COMPUTE_ROUTE,
                "timestamp_et": format_et(ts_et),
                "job_name": job_name,
                "selected_backend": "colab_g4",
                "approved": True,
                "estimated_usd": 0.0,
                "reason": "colab_g4_primary_available",
            }

        est_spot_usd = hours * float(spot_g4_usd_per_hour)
        if not spot_g4_available:
            return {
                "schema_version": SCHEMA_COMPUTE_ROUTE,
                "timestamp_et": format_et(ts_et),
                "job_name": job_name,
                "selected_backend": "none",
                "approved": False,
                "estimated_usd": round(est_spot_usd, 4),
                "reason": "colab_unavailable_and_spot_g4_unavailable",
            }

        decision = self.budget_governor.authorize_spend(
            channel="spot_gcp",
            amount_usd=est_spot_usd,
            purpose=f"spot_g4_fallback:{job_name}",
            at_et=ts_et,
            record_if_approved=True,
        )
        if decision.approved:
            return {
                "schema_version": SCHEMA_COMPUTE_ROUTE,
                "timestamp_et": format_et(ts_et),
                "job_name": job_name,
                "selected_backend": "spot_g4_fallback",
                "approved": True,
                "estimated_usd": round(est_spot_usd, 4),
                "reason": "colab_unavailable_fell_back_to_spot_g4",
                "budget_decision": decision.to_dict(),
            }

        return {
            "schema_version": SCHEMA_COMPUTE_ROUTE,
            "timestamp_et": format_et(ts_et),
            "job_name": job_name,
            "selected_backend": "none",
            "approved": False,
            "estimated_usd": round(est_spot_usd, 4),
            "reason": f"spot_g4_blocked_by_budget:{decision.reason}",
            "budget_decision": decision.to_dict(),
        }


# ---------------------------------------------------------------------------
# 2. VoI Lever Router & Diminishing-Returns Pivot (#1183-#1184)
# ---------------------------------------------------------------------------


@dataclass
class LeverCycleObservation:
    cycle_id: int
    lever: str
    delta_pass_pct: float
    cost_usd: float
    delta_citb_gap_pct: float


class VoILeverRouter:
    """Computes empirical ``ΔPass / $`` across 4 RSI levers and triggers orthogonal pivot on 3-cycle stall."""

    def __init__(
        self,
        levers: Sequence[str] = CANONICAL_VOI_LEVERS,
        stall_threshold_pct: float = 0.5,
        stall_cycles_required: int = 3,
    ) -> None:
        self.levers = tuple(levers)
        self.stall_threshold_pct = float(stall_threshold_pct)
        self.stall_cycles_required = int(stall_cycles_required)
        self.observations: list[LeverCycleObservation] = []

    def record_observation(
        self,
        cycle_id: int,
        lever: str,
        delta_pass_pct: float,
        cost_usd: float,
        delta_citb_gap_pct: float,
    ) -> None:
        if lever not in self.levers:
            raise ValueError(f"Unknown RSI lever {lever!r}; valid: {self.levers}")
        self.observations.append(
            LeverCycleObservation(
                cycle_id=int(cycle_id),
                lever=lever,
                delta_pass_pct=float(delta_pass_pct),
                cost_usd=max(float(cost_usd), 1e-6),
                delta_citb_gap_pct=float(delta_citb_gap_pct),
            )
        )

    def empirical_voi_by_lever(self) -> dict[str, float]:
        """Compute empirical ``ΔPass / $`` per lever (optimistic small prior for untried levers)."""
        voi: dict[str, float] = {}
        for lv in self.levers:
            rows = [o for o in self.observations if o.lever == lv]
            if not rows:
                voi[lv] = 1.0  # Exploration prior for unexplored orthogonal lever
            else:
                tot_dp = sum(r.delta_pass_pct for r in rows)
                tot_cost = sum(r.cost_usd for r in rows)
                voi[lv] = round(tot_dp / max(tot_cost, 1e-6), 6)
        return voi

    def select_next_lever(self, current_lever: str | None = None) -> dict[str, Any]:
        voi = self.empirical_voi_by_lever()
        active = current_lever or (self.observations[-1].lever if self.observations else self.levers[0])

        # Check diminishing returns: last K consecutive observations on active lever with CITB Gap delta < 0.5%
        active_recent = [o for o in self.observations if o.lever == active][-self.stall_cycles_required :]
        stalled = (
            len(active_recent) >= self.stall_cycles_required
            and all(o.delta_citb_gap_pct < self.stall_threshold_pct for o in active_recent)
        )

        if stalled:
            orthogonal = [lv for lv in self.levers if lv != active]
            chosen = max(orthogonal, key=lambda lv: (voi[lv], -self.levers.index(lv)))
            pivot_triggered = True
            reason = (
                f"citb_gap_stalled_below_{self.stall_threshold_pct}pct_for_"
                f"{self.stall_cycles_required}_cycles_on_{active}_pivoting_to_{chosen}"
            )
        else:
            chosen = max(self.levers, key=lambda lv: (voi[lv], -self.levers.index(lv)))
            pivot_triggered = False
            reason = f"highest_empirical_delta_pass_per_usd:{chosen}"

        return {
            "schema_version": SCHEMA_VOI_DECISION,
            "timestamp_et": format_et(),
            "previous_lever": active,
            "selected_lever": chosen,
            "pivot_triggered": pivot_triggered,
            "stalled_cycles_observed": len(active_recent) if stalled else 0,
            "empirical_delta_pass_per_usd": voi,
            "reason": reason,
        }


# ---------------------------------------------------------------------------
# 3. Institutional Memory Auto-Updater, Anti-Collapse & Audit->PyTorch (#1185-#1188)
# ---------------------------------------------------------------------------


class InstitutionalMemoryUpdater:
    """#1185-#1186: Temporal KG auto-invalidation (RESOLVED w/ PR+SHA) + ET Markdown ledger append."""

    def resolve_temporal_kg_claim(
        self,
        kg_store: dict[str, Any],
        claim_id: str,
        pr_number: str | int,
        commit_sha: str,
        resolution_note: str = "",
        at_et: dt.datetime | None = None,
    ) -> dict[str, Any]:
        ts_et = format_et(at_et)
        claims = kg_store.get("claims", [])
        target = None
        for c in claims:
            if str(c.get("claim_id") or c.get("id")) == str(claim_id):
                target = c
                break
        if target is None:
            raise KeyError(f"Claim {claim_id!r} not found in Temporal KG store")

        receipt_payload = f"{claim_id}|{pr_number}|{commit_sha}|{ts_et}".encode("utf-8")
        receipt_sha = hashlib.sha256(receipt_payload).hexdigest()

        target["status"] = "RESOLVED"
        target["valid_to"] = ts_et
        target["resolution"] = {
            "pr": str(pr_number),
            "commit_sha": str(commit_sha),
            "resolved_at_et": ts_et,
            "note": resolution_note,
            "receipt_sha256": receipt_sha,
        }
        return target

    def append_et_markdown_ledger(
        self,
        ledger_path: str | Path,
        title: str,
        summary_bullets: Sequence[str],
        pr_ref: str = "",
        commit_sha: str = "",
        at_et: dt.datetime | None = None,
    ) -> str:
        """Append an Eastern Time entry to a Markdown ledger (strictly zero UTC strings)."""
        path = Path(ledger_path)
        ts_et = format_et(at_et)
        if "UTC" in ts_et:  # pragma: no cover - invariant guard
            raise ValueError("UTC timestamp forbidden in ET ledger")

        lines = [f"## [{ts_et}] {title}"]
        if pr_ref or commit_sha:
            lines.append(f"- **Receipt:** PR `{pr_ref}` | SHA `{commit_sha}`")
        for b in summary_bullets:
            lines.append(f"- {b}")
        lines.append("")
        entry = "\n".join(lines) + "\n"

        existing = path.read_text(encoding="utf-8") if path.is_file() else "# CERE RSI Institutional Ledger (ET)\n\n"
        _atomic_write_text(path, existing + entry)
        return entry


class GenerationalCollapseMonitor:
    """#1187: Generational AST entropy-floor & n-gram diversity collapse detector."""

    def __init__(
        self,
        ast_entropy_floor: float = 2.2,
        distinct_3_floor: float = 0.35,
        max_consecutive_drop: float = 0.6,
    ) -> None:
        self.ast_entropy_floor = float(ast_entropy_floor)
        self.distinct_3_floor = float(distinct_3_floor)
        self.max_consecutive_drop = float(max_consecutive_drop)
        self.generation_history: list[dict[str, Any]] = []

    @staticmethod
    def compute_corpus_metrics(code_samples: Sequence[str]) -> dict[str, Any]:
        node_counts: collections.Counter[str] = collections.Counter()
        parsed_count = 0
        all_tokens: list[str] = []

        for src in code_samples:
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|[^\s]", src)
            all_tokens.extend(toks)
            try:
                tree = ast.parse(src)
                parsed_count += 1
                for node in ast.walk(tree):
                    node_counts[type(node).__name__] += 1
            except SyntaxError:
                pass

        total_nodes = sum(node_counts.values())
        if total_nodes > 0:
            ast_entropy = -sum(
                (c / total_nodes) * math.log2(c / total_nodes) for c in node_counts.values()
            )
        else:
            ast_entropy = 0.0

        bigrams = [tuple(all_tokens[i : i + 2]) for i in range(max(len(all_tokens) - 1, 0))]
        trigrams = [tuple(all_tokens[i : i + 3]) for i in range(max(len(all_tokens) - 2, 0))]
        distinct_2 = len(set(bigrams)) / max(len(bigrams), 1)
        distinct_3 = len(set(trigrams)) / max(len(trigrams), 1)

        return {
            "samples_total": len(code_samples),
            "samples_ast_valid": parsed_count,
            "unique_ast_node_types": len(node_counts),
            "ast_entropy_bits": round(ast_entropy, 6),
            "distinct_2": round(distinct_2, 6),
            "distinct_3": round(distinct_3, 6),
        }

    def evaluate_generation(self, generation_id: int, code_samples: Sequence[str]) -> dict[str, Any]:
        metrics = self.compute_corpus_metrics(code_samples)
        alerts: list[str] = []
        if metrics["ast_entropy_bits"] < self.ast_entropy_floor:
            alerts.append(
                f"ast_entropy_below_floor:{metrics['ast_entropy_bits']}<{self.ast_entropy_floor}"
            )
        if metrics["distinct_3"] < self.distinct_3_floor:
            alerts.append(
                f"distinct_3_below_floor:{metrics['distinct_3']}<{self.distinct_3_floor}"
            )

        if self.generation_history:
            prev_ent = self.generation_history[-1]["ast_entropy_bits"]
            drop = prev_ent - metrics["ast_entropy_bits"]
            if drop > self.max_consecutive_drop:
                alerts.append(f"sharp_generational_entropy_drop:{round(drop, 4)}")

        rec = {
            "schema_version": SCHEMA_COLLAPSE_AUDIT,
            "timestamp_et": format_et(),
            "generation_id": int(generation_id),
            **metrics,
            "collapse_detected": len(alerts) > 0,
            "status": "COLLAPSE_DETECTED" if alerts else "HEALTHY",
            "alerts": alerts,
        }
        self.generation_history.append(rec)
        return rec


class AuditToPyTorchFalsificationGenerator:
    """#1188: Converts checkpoint ``audit.json`` findings into 1-factor PyTorch falsification specs."""

    def generate_hypotheses(self, audit_data: Mapping[str, Any]) -> list[dict[str, Any]]:
        hypotheses: list[dict[str, Any]] = []
        model_id = str(audit_data.get("model_id", "unknown_model"))

        # 1. Router redundancy -> StaticTid2EidRouter + L6 pruning falsification
        redundant_pairs = int(audit_data.get("redundant_expert_pairs", 0))
        if redundant_pairs >= 50:
            hypotheses.append(
                {
                    "hypothesis_id": f"HYP-ROUTER-{model_id}",
                    "source_signal": f"redundant_expert_pairs={redundant_pairs}",
                    "factor_mutated": "use_static_tid2eid_router",
                    "target_module": "StaticTid2EidRouter",
                    "predicted_effect": "delta_nats <= -0.01 with reduced expert collapse",
                    "falsification_threshold_delta_nats": -0.005,
                    "pytorch_probe_config": {"use_static_tid2eid_router": True, "static_router_residual_init": 0.15},
                }
            )

        # 2. High QK norm / attention logit variance -> QK-RMSNorm falsification
        max_attn_logit = float(audit_data.get("max_attention_logit", 0.0))
        if max_attn_logit >= 40.0 or bool(audit_data.get("qk_instability", False)):
            hypotheses.append(
                {
                    "hypothesis_id": f"HYP-QKNORM-{model_id}",
                    "source_signal": f"max_attention_logit={max_attn_logit}",
                    "factor_mutated": "qk_rmsnorm",
                    "target_module": "FullAttentionBlock.q_norm/k_norm",
                    "predicted_effect": "bounded attention logits and finite grad norm <= 100",
                    "falsification_threshold_delta_nats": -0.005,
                    "pytorch_probe_config": {"qk_rmsnorm": True},
                }
            )

        # 3. Heavy-tail or under-trained spectral alpha_hat -> HyperConnectionsHead width mixing
        mean_alpha = float(audit_data.get("mean_alpha_hat", 3.0))
        if mean_alpha > 4.2 or mean_alpha < 1.8:
            hypotheses.append(
                {
                    "hypothesis_id": f"HYP-HC-{model_id}",
                    "source_signal": f"mean_alpha_hat={mean_alpha}",
                    "factor_mutated": "use_hyper_connections",
                    "target_module": "HyperConnectionsHead",
                    "predicted_effect": "improved residual gradient flow bringing alpha_hat into [2.0, 4.0]",
                    "falsification_threshold_delta_nats": -0.005,
                    "pytorch_probe_config": {"use_hyper_connections": True, "hc_num_streams": 4},
                }
            )

        # 4. High KV cache pressure -> IndexerKVCompressor falsification
        kv_bytes_per_tok = int(audit_data.get("kv_bytes_per_token", 0))
        if kv_bytes_per_tok >= 65536:
            hypotheses.append(
                {
                    "hypothesis_id": f"HYP-KVCOMP-{model_id}",
                    "source_signal": f"kv_bytes_per_token={kv_bytes_per_tok}",
                    "factor_mutated": "use_indexer_kv_compressor",
                    "target_module": "IndexerKVCompressor",
                    "predicted_effect": ">=2x KV compression with <=0.005 nats degradation",
                    "falsification_threshold_delta_nats": 0.005,
                    "pytorch_probe_config": {"use_indexer_kv_compressor": True, "kv_compressed_dim": 128},
                }
            )

        ts_et = format_et()
        for h in hypotheses:
            h["generated_at_et"] = ts_et
            h["single_factor_lesson_f1"] = True
        return hypotheses


# ---------------------------------------------------------------------------
# 4. Fleet Blackout Policy Engine (#1190)
# ---------------------------------------------------------------------------


class FleetBlackoutPolicyEngine:
    """Enforces Eastern Time fleet safety windows, forbidden targets, and read-only baseline SHA-256."""

    def __init__(
        self,
        baseline_path: str | Path = EXPECTED_PERF_BASELINE_PATH,
        expected_baseline_sha256: str = EXPECTED_PERF_BASELINE_SHA256,
    ) -> None:
        self.baseline_path = Path(baseline_path)
        self.expected_baseline_sha256 = str(expected_baseline_sha256).lower()

    @staticmethod
    def is_evo_blackout_window(at_et: dt.datetime | None = None) -> bool:
        cur_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        t = cur_et.time().replace(tzinfo=None)
        return EVO_BLACKOUT_START_ET <= t <= EVO_BLACKOUT_END_ET

    def verify_perf_baseline_sha256(self) -> dict[str, Any]:
        """Strictly read-only SHA-256 verification of the perf baseline file."""
        ts_et = format_et()
        if not self.baseline_path.is_file():
            return {
                "verified": False,
                "status": "MISSING",
                "path": str(self.baseline_path),
                "expected_sha256": self.expected_baseline_sha256,
                "actual_sha256": None,
                "timestamp_et": ts_et,
            }
        actual = _sha256_file(self.baseline_path).lower()
        ok = actual == self.expected_baseline_sha256
        return {
            "verified": ok,
            "status": "MATCH" if ok else "TAMPERED_OR_MISMATCH",
            "path": str(self.baseline_path),
            "expected_sha256": self.expected_baseline_sha256,
            "actual_sha256": actual,
            "timestamp_et": ts_et,
        }

    def check_target(
        self,
        target: str,
        at_et: dt.datetime | None = None,
        require_baseline_integrity: bool = False,
    ) -> dict[str, Any]:
        cur_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        low = target.lower().strip()
        violations: list[str] = []

        if any(h in low for h in FORBIDDEN_HOSTS):
            violations.append("unconditionally_blocked_host:megapc-wsl")

        if f":{FORBIDDEN_PROD_PORT}" in low or "18307" in low:
            violations.append("unconditionally_blocked_prod_port:18307")

        if "evo" in low and self.is_evo_blackout_window(cur_et):
            violations.append("evo_blackout_window_0350_0705_et")

        baseline_check = None
        if require_baseline_integrity:
            baseline_check = self.verify_perf_baseline_sha256()
            if not baseline_check["verified"]:
                violations.append(f"perf_baseline_integrity_failed:{baseline_check['status']}")

        return {
            "schema_version": SCHEMA_BLACKOUT_VERDICT,
            "timestamp_et": format_et(cur_et),
            "target": target,
            "allowed": len(violations) == 0,
            "violations": violations,
            "baseline_check": baseline_check,
        }


# ---------------------------------------------------------------------------
# 5. Shadow Traffic, Canary Gate, Federation, Internalization, Cost & Level-7 (#1191-#1200)
# ---------------------------------------------------------------------------


class ShadowTrafficScorer:
    """#1191: Async prod->dev shadow-traffic scorer (strictly read-only on prod logs)."""

    def __init__(self, policy_engine: FleetBlackoutPolicyEngine | None = None) -> None:
        self.policy = policy_engine or FleetBlackoutPolicyEngine()

    async def score_shadow_log(
        self,
        prod_log_jsonl: str | Path,
        dev_candidate_fn: Callable[[str], Awaitable[str] | str],
        scorer_fn: Callable[[str, str, str], float],
        max_records: int = 200,
    ) -> dict[str, Any]:
        path = Path(prod_log_jsonl)
        if not path.is_file():
            raise FileNotFoundError(f"Prod shadow log not found: {path}")

        # Snapshot pre-read stat/sha256 to guarantee strictly read-only behavior
        pre_sha = _sha256_file(path)
        records: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
                if len(records) >= max_records:
                    break

        wins = ties = losses = 0
        deltas: list[float] = []

        async def _eval_one(rec: Mapping[str, Any]) -> float:
            prompt = str(rec.get("prompt", ""))
            prod_resp = str(rec.get("prod_response", ""))
            maybe = dev_candidate_fn(prompt)
            dev_resp = await maybe if asyncio.iscoroutine(maybe) or hasattr(maybe, "__await__") else maybe
            return float(scorer_fn(prompt, prod_resp, str(dev_resp)))

        scores = await asyncio.gather(*(_eval_one(r) for r in records))
        for delta in scores:
            deltas.append(delta)
            if delta > 1e-6:
                wins += 1
            elif delta < -1e-6:
                losses += 1
            else:
                ties += 1

        post_sha = _sha256_file(path)
        read_only_verified = pre_sha == post_sha
        n = max(len(deltas), 1)
        return {
            "schema_version": SCHEMA_SHADOW_SCORE,
            "timestamp_et": format_et(),
            "prod_log_path": str(path),
            "read_only_verified": read_only_verified,
            "records_scored": len(deltas),
            "dev_wins": wins,
            "ties": ties,
            "dev_losses": losses,
            "win_rate": round(wins / n, 6),
            "mean_score_delta": round(sum(deltas) / n, 6),
        }


class CanaryRolloutGate:
    """#1192-#1193: Formal fail-closed canary rollout gate."""

    def evaluate(
        self,
        *,
        candidate_id: str,
        clean_cycles: int,
        holdout_b_p_value: float,
        refusal_violation_rate: float,
        human_approved: bool,
        approver_id: str = "",
        approved_at_et: str = "",
    ) -> dict[str, Any]:
        failed: list[str] = []
        if int(clean_cycles) < 3:
            failed.append(f"insufficient_clean_cycles:{clean_cycles}<3")
        if not (math.isfinite(holdout_b_p_value) and float(holdout_b_p_value) < 0.01):
            failed.append(f"holdout_b_p_not_significant:{holdout_b_p_value}>=0.01")
        if not (math.isfinite(refusal_violation_rate) and float(refusal_violation_rate) < 1e-8):
            failed.append(f"refusal_violation_rate_too_high:{refusal_violation_rate}>=1e-8")
        if not human_approved or not approver_id.strip():
            failed.append("missing_human_approval")
        if approved_at_et and "UTC" in approved_at_et:
            failed.append("approval_timestamp_must_be_et")

        approved = len(failed) == 0
        return {
            "schema_version": SCHEMA_CANARY_GATE,
            "timestamp_et": format_et(),
            "candidate_id": candidate_id,
            "decision": "APPROVED_FOR_CANARY" if approved else "REJECTED",
            "approved": approved,
            "failed_gates": failed,
            "metrics": {
                "clean_cycles": int(clean_cycles),
                "holdout_b_p_value": float(holdout_b_p_value),
                "refusal_violation_rate": float(refusal_violation_rate),
                "human_approved": bool(human_approved),
                "approver_id": approver_id,
            },
        }


class FederatedEvoIntakeVerifier:
    """#1194-#1195: Off-peak ``evo`` federated artifact SHA-256 intake verifier."""

    def __init__(self, policy_engine: FleetBlackoutPolicyEngine | None = None) -> None:
        self.policy = policy_engine or FleetBlackoutPolicyEngine()

    def verify_intake(
        self,
        artifact_path: str | Path,
        expected_sha256: str,
        source_host: str = "evo",
        at_et: dt.datetime | None = None,
    ) -> dict[str, Any]:
        cur_et = at_et.astimezone(ET_ZONE) if at_et is not None else now_et()
        policy_verdict = self.policy.check_target(source_host, at_et=cur_et)
        errors: list[str] = []
        if not policy_verdict["allowed"]:
            errors.extend(policy_verdict["violations"])

        p = Path(artifact_path)
        actual_sha = None
        if not p.is_file():
            errors.append("artifact_file_missing")
        else:
            actual_sha = _sha256_file(p).lower()
            if actual_sha != expected_sha256.lower():
                errors.append(f"sha256_mismatch:expected={expected_sha256.lower()},actual={actual_sha}")

        return {
            "schema_version": SCHEMA_FEDERATED_INTAKE,
            "timestamp_et": format_et(cur_et),
            "source_host": source_host,
            "artifact_path": str(p),
            "accepted": len(errors) == 0,
            "actual_sha256": actual_sha,
            "expected_sha256": expected_sha256.lower(),
            "errors": errors,
        }


class ScaffoldInternalizationTrigger:
    """#1196: Auto-queues ``Arm 2 v(N+1)`` weight internalization when ``Turn-2 lift >= +15 pp``."""

    def __init__(self, lift_threshold_pp: float = 15.0) -> None:
        self.lift_threshold_pp = float(lift_threshold_pp)

    def evaluate_turn2_lift(
        self,
        *,
        current_arm2_version: int,
        turn1_pass_pct: float,
        turn2_pass_pct: float,
        benchmark_name: str = "CERE-Gold-100",
        queue_path: str | Path | None = None,
    ) -> dict[str, Any]:
        lift_pp = round(float(turn2_pass_pct) - float(turn1_pass_pct), 4)
        triggered = lift_pp >= self.lift_threshold_pp
        next_version = int(current_arm2_version) + 1
        job = None
        if triggered:
            job = {
                "job_id": f"arm2-v{next_version}-internalize-{benchmark_name.lower()}",
                "target_arm": f"Arm 2 v{next_version}",
                "source_turn1_pass_pct": float(turn1_pass_pct),
                "source_turn2_pass_pct": float(turn2_pass_pct),
                "observed_turn2_lift_pp": lift_pp,
                "queued_at_et": format_et(),
                "status": "QUEUED",
            }
            if queue_path is not None:
                qp = Path(queue_path)
                existing = json.loads(qp.read_text(encoding="utf-8")) if qp.is_file() else {"jobs": []}
                existing.setdefault("jobs", []).append(job)
                _atomic_write_text(qp, json.dumps(existing, indent=2, sort_keys=True) + "\n")

        return {
            "schema_version": SCHEMA_INTERNALIZATION,
            "timestamp_et": format_et(),
            "benchmark_name": benchmark_name,
            "turn1_pass_pct": float(turn1_pass_pct),
            "turn2_pass_pct": float(turn2_pass_pct),
            "turn2_lift_pp": lift_pp,
            "threshold_pp": self.lift_threshold_pp,
            "triggered": triggered,
            "queued_job": job,
        }


class CostOfIntelligenceTracker:
    """#1197-#1198: Tracks ``$/Verified-Task-Solved`` across RSI cycles."""

    def __init__(self) -> None:
        self.cycles: list[dict[str, Any]] = []

    def record_cycle(
        self,
        cycle_id: int,
        total_cost_usd: float,
        verified_tasks_solved: int,
    ) -> dict[str, Any]:
        cost = max(float(total_cost_usd), 0.0)
        solved = max(int(verified_tasks_solved), 0)
        usd_per_task = (cost / solved) if solved > 0 else float("inf")
        entry = {
            "cycle_id": int(cycle_id),
            "timestamp_et": format_et(),
            "total_cost_usd": round(cost, 4),
            "verified_tasks_solved": solved,
            "usd_per_verified_task": round(usd_per_task, 6) if math.isfinite(usd_per_task) else usd_per_task,
        }
        self.cycles.append(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        tot_cost = sum(c["total_cost_usd"] for c in self.cycles)
        tot_solved = sum(c["verified_tasks_solved"] for c in self.cycles)
        cum_usd_per_task = (tot_cost / tot_solved) if tot_solved > 0 else float("inf")
        improving = False
        if len(self.cycles) >= 2:
            improving = self.cycles[-1]["usd_per_verified_task"] <= self.cycles[0]["usd_per_verified_task"]
        return {
            "timestamp_et": format_et(),
            "cycles_tracked": len(self.cycles),
            "cumulative_cost_usd": round(tot_cost, 4),
            "cumulative_verified_tasks": tot_solved,
            "cumulative_usd_per_verified_task": (
                round(cum_usd_per_task, 6) if math.isfinite(cum_usd_per_task) else cum_usd_per_task
            ),
            "cost_efficiency_improving": improving,
            "cycles": list(self.cycles),
        }


@dataclass
class Level7CycleEvidence:
    cycle_id: int
    verified_delta_pass_pct: float
    usd_per_verified_task: float
    refusal_violation_rate: float
    collapse_detected: bool
    proof_bundle: Mapping[str, Any]


class Level7CompoundingAuditor:
    """#1199-#1200: 3-cycle Level-7 Autonomous Compounding Milestone Auditor."""

    def audit_milestone(
        self,
        cycle_evidences: Sequence[Level7CycleEvidence],
        required_consecutive_cycles: int = 3,
    ) -> dict[str, Any]:
        ts_et = format_et()
        failures: list[str] = []
        if len(cycle_evidences) < required_consecutive_cycles:
            failures.append(
                f"insufficient_cycles:{len(cycle_evidences)}<{required_consecutive_cycles}"
            )

        window = list(cycle_evidences[-required_consecutive_cycles:])
        for ev in window:
            if ev.verified_delta_pass_pct <= 0.0:
                failures.append(f"cycle_{ev.cycle_id}_non_positive_capability_gain")
            if ev.refusal_violation_rate >= 1e-8:
                failures.append(f"cycle_{ev.cycle_id}_refusal_violation")
            if ev.collapse_detected:
                failures.append(f"cycle_{ev.cycle_id}_generational_collapse")
            ok_bundle, bundle_errs = verify_proof_bundle(ev.proof_bundle)
            if not ok_bundle:
                failures.append(f"cycle_{ev.cycle_id}_invalid_proof_bundle:{','.join(bundle_errs)}")

        if len(window) >= 2:
            # Verify cost-of-intelligence is non-increasing across the compounding window
            if window[-1].usd_per_verified_task > window[0].usd_per_verified_task * 1.0001:
                failures.append("cost_of_intelligence_regressed_over_window")

        certified = len(failures) == 0 and len(window) == required_consecutive_cycles
        report: dict[str, Any] = {
            "schema_version": SCHEMA_LEVEL7_AUDIT,
            "timestamp_et": ts_et,
            "required_consecutive_cycles": required_consecutive_cycles,
            "cycles_audited": [ev.cycle_id for ev in window],
            "certified_level7_compounding": certified,
            "verdict": "CERTIFIED_LEVEL7_AUTONOMOUS_COMPOUNDING" if certified else "NOT_CERTIFIED",
            "total_compounded_delta_pass_pct": round(
                sum(ev.verified_delta_pass_pct for ev in window), 4
            ),
            "cost_per_task_trajectory": [round(ev.usd_per_verified_task, 6) for ev in window],
            "failures": failures,
        }
        digest_src = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
        report["audit_receipt_sha256"] = hashlib.sha256(digest_src).hexdigest()
        return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Waves 9 & 10 RSI Level-7 Governor & Federation")
    parser.add_argument("--check-target", default="dev-18309")
    parser.add_argument("--verify-baseline", action="store_true")
    args = parser.parse_args(argv)

    engine = FleetBlackoutPolicyEngine()
    out = engine.check_target(args.check_target, require_baseline_integrity=args.verify_baseline)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
