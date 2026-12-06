"""#34 cere/portability -- Intelligence Portability.

Describes how far an intelligence asset travels across model families:

* ``universal`` -- zero-retraining ABI; works on any target whose ABI fits,
* ``adapted``   -- calibrated prompt/interface per target family,
* ``neural``    -- aligned weight / expert module; needs matching alignment.

ABI rule: ``required.major == runtime.major`` and
``(runtime.minor, runtime.patch) >= (required.minor, required.patch)``.

Standalone; the spine is composed lazily. Timestamps are Eastern Time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Iterable
from zoneinfo import ZoneInfo

try:  # lazy spine composition
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:
    _spine = None

SUBSYSTEM_ID = "cere/portability"
SUBSYSTEM_NUMBER = 34
CANONICAL_TARGET_FAMILIES = (
    "Inkling-2-Mini",
    "Qwen3.8",
    "Qwen4-35B-A3B",
    "EMO-14B",
    "OLMo-3.1-32B",
    "DeepSeek-V4.1-Flash",
    "CERE-1.5B-v1",
)
_ET = ZoneInfo("America/New_York")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def _now_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S %Z")


class PortabilityTier(str, Enum):
    UNIVERSAL = "universal"
    ADAPTED = "adapted"
    NEURAL = "neural"


@dataclass(frozen=True)
class ABIVersion:
    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"ABI {name} must be a non-negative int, got {value!r}")

    @classmethod
    def parse(cls, text: str) -> "ABIVersion":
        if not isinstance(text, str):
            raise ValueError("ABI version must be a string")
        m = _SEMVER_RE.match(text.strip())
        if not m:
            raise ValueError(f"invalid ABI semantic version {text!r}")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def is_compatible_with(self, runtime: "ABIVersion") -> bool:
        """``self`` is the *required* ABI; ``runtime`` is what the target provides."""
        return self.major == runtime.major and (runtime.minor, runtime.patch) >= (self.minor, self.patch)


@dataclass(frozen=True)
class TargetModelSpec:
    family_name: str
    architecture: str  # 'dense' | 'moe'
    parameter_billions: float
    hidden_size: int
    tokenizer_family: str
    supported_abi: ABIVersion
    supported_interfaces: tuple[str, ...]
    alignment_group: str

    def __post_init__(self) -> None:
        if self.architecture not in ("dense", "moe"):
            raise ValueError("architecture must be 'dense' or 'moe'")


@dataclass(frozen=True)
class PortableAsset:
    asset_id: str
    name: str
    tier: PortabilityTier
    required_abi: ABIVersion
    required_interface: str | None = None
    source_family: str | None = None
    alignment_group: str | None = None
    calibrated_families: tuple[str, ...] = ()
    compatible_hidden_sizes: tuple[int, ...] = ()


@dataclass(frozen=True)
class CompatibilityResult:
    asset_id: str
    target_family: str
    tier: PortabilityTier
    compatible: bool
    abi_compatible: bool
    requires_calibration: bool
    requires_weight_alignment: bool
    reasons: list[str]
    checked_at_et: str


def _default_targets() -> list[TargetModelSpec]:
    abi = ABIVersion(1, 4, 0)
    std = ("chat", "tool_call", "json_schema")
    return [
        TargetModelSpec("Inkling-2-Mini", "dense", 2.0, 2048, "inkling", abi, std, "inkling"),
        TargetModelSpec("Qwen3.8", "dense", 8.0, 4096, "qwen", abi, std + ("fim",), "qwen"),
        TargetModelSpec("Qwen4-35B-A3B", "moe", 35.0, 2048, "qwen", ABIVersion(1, 5, 0), std + ("fim",), "qwen"),
        TargetModelSpec("EMO-14B", "dense", 14.0, 5120, "emo", abi, std, "emo"),
        TargetModelSpec("OLMo-3.1-32B", "dense", 32.0, 5120, "olmo", abi, ("chat", "json_schema"), "olmo"),
        TargetModelSpec("DeepSeek-V4.1-Flash", "moe", 284.0, 4096, "deepseek", ABIVersion(1, 5, 0), std, "deepseek"),
        TargetModelSpec("CERE-1.5B-v1", "dense", 1.5, 1536, "cere", ABIVersion(1, 5, 2), std + ("fim",), "cere"),
    ]


class PortabilityMatrix:
    def __init__(self, targets: Iterable[TargetModelSpec] | None = None) -> None:
        self._targets: dict[str, TargetModelSpec] = {}
        self._assets: dict[str, PortableAsset] = {}
        for spec in (list(targets) if targets is not None else _default_targets()):
            self.register_target(spec)

    # -- registry

    def register_target(self, spec: TargetModelSpec) -> None:
        self._targets[spec.family_name] = spec

    def register_asset(self, asset: PortableAsset) -> None:
        self._assets[asset.asset_id] = asset

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(self._targets)

    @property
    def assets(self) -> tuple[PortableAsset, ...]:
        return tuple(self._assets.values())

    def get_target(self, family: str) -> TargetModelSpec:
        try:
            return self._targets[family]
        except KeyError:
            raise KeyError(f"unknown target family {family!r}") from None

    # -- checks

    def validate_abi_compatibility(self, asset: PortableAsset, target_family: str) -> tuple[bool, str]:
        target = self.get_target(target_family)
        if asset.required_abi.is_compatible_with(target.supported_abi):
            return True, f"ABI {asset.required_abi} satisfied by {target_family} runtime ABI {target.supported_abi}"
        return False, f"ABI {asset.required_abi} not satisfied by {target_family} runtime ABI {target.supported_abi}"

    def check_compatibility(
        self, asset: PortableAsset, target_family: str, allow_uncalibrated: bool = False
    ) -> CompatibilityResult:
        """``allow_uncalibrated=True`` lets an adapted asset pass on an uncalibrated family
        (still flagging ``requires_calibration``); default is strict."""
        target = self.get_target(target_family)
        reasons: list[str] = []
        abi_ok, abi_reason = self.validate_abi_compatibility(asset, target_family)
        reasons.append(abi_reason)
        compatible = abi_ok
        needs_cal = False
        needs_align = False
        tier = PortabilityTier(asset.tier)

        if tier is PortabilityTier.UNIVERSAL:
            if abi_ok:
                reasons.append("universal tier: zero-retraining portability")
        elif tier is PortabilityTier.ADAPTED:
            if asset.required_interface is not None and asset.required_interface not in target.supported_interfaces:
                compatible = False
                reasons.append(f"interface {asset.required_interface!r} not supported by {target_family}")
            if target_family not in asset.calibrated_families:
                needs_cal = True
                if allow_uncalibrated:
                    reasons.append(f"not calibrated for {target_family}; calibration required (allowed)")
                else:
                    compatible = False
                    reasons.append(f"not calibrated for {target_family}; calibration required")
            elif abi_ok:
                reasons.append(f"calibrated for {target_family}")
        else:  # NEURAL
            aligned = target_family == asset.source_family
            if not aligned and asset.alignment_group and asset.alignment_group == target.alignment_group:
                aligned = not asset.compatible_hidden_sizes or target.hidden_size in asset.compatible_hidden_sizes
                if not aligned:
                    reasons.append(
                        f"hidden size {target.hidden_size} of {target_family} not in {list(asset.compatible_hidden_sizes)}"
                    )
            if aligned:
                reasons.append("weight/expert alignment satisfied")
            else:
                needs_align = True
                compatible = False
                reasons.append(f"weight alignment required for {target_family}")
        return CompatibilityResult(
            asset_id=asset.asset_id,
            target_family=target_family,
            tier=tier,
            compatible=bool(compatible),
            abi_compatible=abi_ok,
            requires_calibration=needs_cal,
            requires_weight_alignment=needs_align,
            reasons=reasons,
            checked_at_et=_now_et(),
        )

    def evaluate_matrix(self, assets: Iterable[PortableAsset] | None = None) -> dict[str, Any]:
        pool = list(assets) if assets is not None else list(self._assets.values())
        families = list(self._targets)
        per_asset: dict[str, dict[str, Any]] = {}
        tiers: dict[str, dict[str, Any]] = {
            t.value: {"assets": 0, "compatible_cells": 0, "total_cells": 0, "portability_ratio": 0.0}
            for t in PortabilityTier
        }
        compat_total = cells_total = 0
        for asset in pool:
            row: dict[str, Any] = {}
            ok = 0
            for fam in families:
                res = self.check_compatibility(asset, fam)
                row[fam] = {
                    "compatible": res.compatible,
                    "abi_compatible": res.abi_compatible,
                    "requires_calibration": res.requires_calibration,
                    "requires_weight_alignment": res.requires_weight_alignment,
                    "reasons": res.reasons,
                }
                ok += int(res.compatible)
            tier_key = PortabilityTier(asset.tier).value
            per_asset[asset.asset_id] = {
                "tier": tier_key,
                "compatible_count": ok,
                "family_count": len(families),
                "portability_ratio": ok / len(families) if families else 0.0,
                "families": row,
            }
            t = tiers[tier_key]
            t["assets"] += 1
            t["compatible_cells"] += ok
            t["total_cells"] += len(families)
            compat_total += ok
            cells_total += len(families)
        for t in tiers.values():
            t["portability_ratio"] = t["compatible_cells"] / t["total_cells"] if t["total_cells"] else 0.0
        return {
            "subsystem": SUBSYSTEM_ID,
            "families": families,
            "asset_count": len(pool),
            "assets": per_asset,
            "portability_ratio": compat_total / cells_total if cells_total else 0.0,
            "tier_breakdown": tiers,
            "evaluated_at_et": _now_et(),
        }


# --------------------------------------------------------------------------- spine composition


def get_subsystem_descriptor() -> dict[str, Any]:
    return {
        "id": SUBSYSTEM_ID,
        "number": SUBSYSTEM_NUMBER,
        "name": "portability",
        "title": "Intelligence Portability",
        "division": 6,
        "capabilities": ["abi_semver", "tier_universal", "tier_adapted", "tier_neural", "portability_matrix"],
        "target_families": list(CANONICAL_TARGET_FAMILIES),
        "entrypoints": {"matrix": "PortabilityMatrix"},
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
