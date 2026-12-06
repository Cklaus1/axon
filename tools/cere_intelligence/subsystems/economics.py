"""#33 cere/economics -- Intelligence Economics.

Cost / value model for extracting and storing intelligence assets:

* extraction cost (GPU hours + direct or token-based API cost),
* UGREEN NAS vs local NVMe storage-tier policy (heavy assets must live on NAS),
* inference savings, amortization breakeven and value-of-information,
* rejection of negative-ROI proposals.

Total extraction cost used for breakeven / ROI / VoI is
``gpu + api + storage over the horizon`` (total cost of ownership).

Standalone; the spine is composed lazily. Timestamps are Eastern Time.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:  # lazy spine composition
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:
    _spine = None

SUBSYSTEM_ID = "cere/economics"
SUBSYSTEM_NUMBER = 33
UGREEN_NAS_LIBRARY_ROOT = Path("/mnt/nas/Models/cere-intelligence-library")
DEFAULT_HEAVY_ASSET_THRESHOLD_MB = 100.0
DEFAULT_LOCAL_NVME_BUDGET_GB = 20.0
DEFAULT_UGREEN_NAS_COST_PER_GB_MONTH_USD = 0.004
DEFAULT_LOCAL_NVME_COST_PER_GB_MONTH_USD = 0.08
DEFAULT_LOCAL_NVME_ROOT = Path("/var/lib/axon-forge/cere-intelligence-cache")

TIER_NAS = "ugreen_nas"
TIER_NVME = "local_nvme"
HEAVY_ASSET_TYPES = frozenset({"weights", "checkpoint", "lora", "sae", "dataset", "expert_module"})
_TIER_ALIASES = {
    "local_nvme": TIER_NVME,
    "nvme": TIER_NVME,
    "local": TIER_NVME,
    "ugreen_nas": TIER_NAS,
    "nas": TIER_NAS,
    "ugreen": TIER_NAS,
}
_ET = ZoneInfo("America/New_York")


def _now_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _normalize_tier(tier: str) -> str:
    key = str(tier).strip().lower()
    if key not in _TIER_ALIASES:
        raise ValueError(f"unknown storage tier {tier!r}")
    return _TIER_ALIASES[key]


def sanitize_asset_id(asset_id: str) -> str:
    """Make ``asset_id`` a single safe path component (no separators, no traversal)."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", str(asset_id))
    name = re.sub(r"\.{2,}", "_", name).lstrip(".")
    return name or "asset"


def _require_nonneg(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value}")
    return float(value)


# --------------------------------------------------------------------------- dataclasses


@dataclass(frozen=True)
class StoragePolicyConfig:
    nas_root: Path = UGREEN_NAS_LIBRARY_ROOT
    heavy_asset_threshold_mb: float = DEFAULT_HEAVY_ASSET_THRESHOLD_MB
    local_nvme_budget_gb: float = DEFAULT_LOCAL_NVME_BUDGET_GB
    local_nvme_used_gb: float = 0.0
    nas_cost_per_gb_month_usd: float = DEFAULT_UGREEN_NAS_COST_PER_GB_MONTH_USD
    nvme_cost_per_gb_month_usd: float = DEFAULT_LOCAL_NVME_COST_PER_GB_MONTH_USD
    local_nvme_root: Path = DEFAULT_LOCAL_NVME_ROOT

    def __post_init__(self) -> None:
        for name in (
            "heavy_asset_threshold_mb",
            "local_nvme_budget_gb",
            "local_nvme_used_gb",
            "nas_cost_per_gb_month_usd",
            "nvme_cost_per_gb_month_usd",
        ):
            _require_nonneg(name, getattr(self, name))
        object.__setattr__(self, "nas_root", Path(self.nas_root))
        object.__setattr__(self, "local_nvme_root", Path(self.local_nvme_root))


@dataclass(frozen=True)
class StoragePlacementDecision:
    asset_id: str
    size_mb: float
    requested_tier: str
    assigned_tier: str
    target_path: str
    monthly_cost_usd: float
    policy_compliant: bool
    enforced_nas_redirect: bool
    reasons: list[str]
    decided_at_et: str


@dataclass(frozen=True)
class ExtractionProposal:
    proposal_id: str
    asset_type: str
    gpu_hours: float
    gpu_hourly_rate_usd: float
    api_cost_usd: float
    asset_size_mb: float
    requested_storage_tier: str
    baseline_cost_per_call_usd: float
    optimized_cost_per_call_usd: float
    projected_queries: float
    horizon_months: float
    delta_pass_rate: float
    citb_r_gain: float
    api_input_tokens: float = 0
    api_output_tokens: float = 0
    api_input_rate_per_m: float = 0.0
    api_output_rate_per_m: float = 0.0
    allow_auto_nas_redirect: bool = True
    min_roi: float = 0.0


@dataclass(frozen=True)
class EconomicsReport:
    proposal_id: str
    approved: bool
    extraction_gpu_cost_usd: float
    extraction_api_cost_usd: float
    storage_horizon_cost_usd: float
    total_extraction_cost_usd: float
    savings_per_call_usd: float
    savings_per_1m_calls_usd: float
    projected_gross_savings_usd: float
    net_value_usd: float
    roi: float | None
    breakeven_queries: int | None
    voi_delta_pass_per_dollar: float | None
    voi_citb_r_per_gpu_hour: float | None
    storage_decision: StoragePlacementDecision
    rejection_reasons: list[str]
    evaluated_at_et: str


# --------------------------------------------------------------------------- calculator


class IntelligenceEconomicsCalculator:
    def __init__(self, policy: StoragePolicyConfig | None = None) -> None:
        self.policy = policy or StoragePolicyConfig()

    # -- storage

    def decide_storage(
        self,
        asset_id: str,
        asset_type: str,
        size_mb: float,
        requested_tier: str = TIER_NVME,
        allow_auto_nas_redirect: bool = True,
    ) -> StoragePlacementDecision:
        size_mb = _require_nonneg("size_mb", size_mb)
        requested = _normalize_tier(requested_tier)
        policy = self.policy
        size_gb = size_mb / 1024.0
        reasons: list[str] = []
        heavy_size = size_mb >= policy.heavy_asset_threshold_mb
        heavy_type = str(asset_type).strip().lower() in HEAVY_ASSET_TYPES
        over_budget = (policy.local_nvme_used_gb + size_gb) > policy.local_nvme_budget_gb
        if heavy_size:
            reasons.append(f"heavy asset: {size_mb:g} MB >= {policy.heavy_asset_threshold_mb:g} MB threshold")
        if heavy_type:
            reasons.append(f"heavy asset type {asset_type!r}")
        if over_budget:
            reasons.append("local NVMe budget would be exceeded")
        must_nas = heavy_size or heavy_type or over_budget

        assigned = requested
        compliant = True
        redirected = False
        if requested == TIER_NVME and must_nas:
            if allow_auto_nas_redirect:
                assigned = TIER_NAS
                redirected = True
                reasons.append("auto-redirected to UGREEN NAS")
            else:
                compliant = False
                reasons.append("policy violation: must be on UGREEN NAS and auto-redirect is disabled")

        safe = sanitize_asset_id(asset_id)
        root = policy.nas_root if assigned == TIER_NAS else policy.local_nvme_root
        target = root / safe
        if target.parent != root:  # defence in depth against traversal
            raise ValueError("unsafe asset_id produced a path outside the storage root")
        rate = policy.nas_cost_per_gb_month_usd if assigned == TIER_NAS else policy.nvme_cost_per_gb_month_usd
        return StoragePlacementDecision(
            asset_id=str(asset_id),
            size_mb=size_mb,
            requested_tier=requested,
            assigned_tier=assigned,
            target_path=str(target),
            monthly_cost_usd=size_gb * rate,
            policy_compliant=compliant,
            enforced_nas_redirect=redirected,
            reasons=reasons,
            decided_at_et=_now_et(),
        )

    # -- evaluation

    @staticmethod
    def _validate(p: ExtractionProposal) -> None:
        for name in (
            "gpu_hours",
            "gpu_hourly_rate_usd",
            "api_cost_usd",
            "asset_size_mb",
            "baseline_cost_per_call_usd",
            "optimized_cost_per_call_usd",
            "projected_queries",
            "horizon_months",
            "api_input_tokens",
            "api_output_tokens",
            "api_input_rate_per_m",
            "api_output_rate_per_m",
            "min_roi",
        ):
            _require_nonneg(name, getattr(p, name))
        for name in ("delta_pass_rate", "citb_r_gain"):
            value = getattr(p, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")

    @staticmethod
    def breakeven_queries(total_cost_usd: float, savings_per_call_usd: float) -> int | None:
        if savings_per_call_usd <= 0:
            return None
        if total_cost_usd <= 0:
            return 0
        cost = Decimal(str(total_cost_usd))
        save = Decimal(str(savings_per_call_usd))
        if save <= 0:
            return None
        return int((cost / save).to_integral_value(rounding=ROUND_CEILING))

    def evaluate(self, p: ExtractionProposal) -> EconomicsReport:
        self._validate(p)
        decision = self.decide_storage(
            p.proposal_id,
            p.asset_type,
            p.asset_size_mb,
            p.requested_storage_tier,
            p.allow_auto_nas_redirect,
        )
        gpu_cost = p.gpu_hours * p.gpu_hourly_rate_usd
        api_cost = (
            p.api_cost_usd
            + p.api_input_tokens / 1_000_000.0 * p.api_input_rate_per_m
            + p.api_output_tokens / 1_000_000.0 * p.api_output_rate_per_m
        )
        storage_cost = decision.monthly_cost_usd * p.horizon_months
        total = gpu_cost + api_cost + storage_cost
        savings_per_call = p.baseline_cost_per_call_usd - p.optimized_cost_per_call_usd
        savings_per_1m = savings_per_call * 1_000_000
        gross = savings_per_call * p.projected_queries
        net = gross - total
        roi = (net / total) if total > 0 else None
        breakeven = self.breakeven_queries(total, savings_per_call)
        voi_pass = (p.delta_pass_rate / total) if total > 0 else None
        voi_citb = (p.citb_r_gain / p.gpu_hours) if p.gpu_hours > 0 else None

        reasons: list[str] = []
        if net < 0:
            reasons.append(f"negative net value: {net:.6f} USD over {p.projected_queries:g} projected queries")
        elif roi is not None and roi < p.min_roi:
            reasons.append(f"ROI {roi:.4f} below minimum {p.min_roi:.4f}")
        if savings_per_call <= 0 and total > 0:
            reasons.append("no per-call savings to amortize the extraction cost")
        if p.delta_pass_rate < 0:
            reasons.append(f"negative delta_pass_rate {p.delta_pass_rate:g}")
        if not decision.policy_compliant:
            reasons.append("storage policy non-compliant: heavy/over-budget asset must be on UGREEN NAS")

        return EconomicsReport(
            proposal_id=p.proposal_id,
            approved=not reasons,
            extraction_gpu_cost_usd=gpu_cost,
            extraction_api_cost_usd=api_cost,
            storage_horizon_cost_usd=storage_cost,
            total_extraction_cost_usd=total,
            savings_per_call_usd=savings_per_call,
            savings_per_1m_calls_usd=savings_per_1m,
            projected_gross_savings_usd=gross,
            net_value_usd=net,
            roi=roi,
            breakeven_queries=breakeven,
            voi_delta_pass_per_dollar=voi_pass,
            voi_citb_r_per_gpu_hour=voi_citb,
            storage_decision=decision,
            rejection_reasons=reasons,
            evaluated_at_et=_now_et(),
        )


# --------------------------------------------------------------------------- spine composition


def get_subsystem_descriptor() -> dict[str, Any]:
    return {
        "id": SUBSYSTEM_ID,
        "number": SUBSYSTEM_NUMBER,
        "name": "economics",
        "title": "Intelligence Economics",
        "division": 6,
        "capabilities": [
            "extraction_cost",
            "ugreen_nas_storage_policy",
            "savings_per_1m_calls",
            "amortization_breakeven",
            "value_of_information",
            "negative_roi_rejection",
        ],
        "entrypoints": {"calculator": "IntelligenceEconomicsCalculator"},
        "spine_available": _spine is not None,
        "timezone": "America/New_York",
    }


def register_with_spine(registry: Any = None) -> dict[str, Any]:
    """Register the descriptor with ``registry`` (dict or object) or the spine, if present."""
    descriptor = get_subsystem_descriptor()
    if registry is not None:
        if isinstance(registry, dict):
            registry[SUBSYSTEM_ID] = descriptor
        else:
            for attr in ("register_subsystem", "register"):
                fn = getattr(registry, attr, None)
                if callable(fn):
                    fn(descriptor)
                    break
        return descriptor
    if _spine is not None:
        for attr in ("register_subsystem", "register"):
            fn = getattr(_spine, attr, None)
            if callable(fn):
                fn(descriptor)
                break
    return descriptor
