"""CERE intelligence subsystems.

The spine (:mod:`.spine`) is always eagerly available. Every ``cere/*`` subsystem module
is exposed *lazily*: importing this package never fails when a sibling module from a
parallel change has not landed yet, and any installed module is reachable as an attribute
(``subsystems.concepts``), via :func:`load_subsystem`, or listed by
:func:`list_installed_subsystems`.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

try:
    from .spine import (  # noqa: F401 - eager re-exports
        BEHAVIORAL_STAGES,
        BLOCKED_PROD_IDENTIFIERS,
        CAUSAL_STAGES,
        ET_ZONE,
        EXTRACTION_STAGES,
        FAMILY_TO_LAYER,
        INTELLIGENCE_FAMILIES,
        INTELLIGENCE_LAYERS,
        PROD_PORT,
        STATIC_STAGES,
        AssetIntegrityError,
        CausalEvidenceStatus,
        CommonExtractionEngine,
        DimensionProfile,
        DonorComparisonReport,
        ExtractionRequest,
        ExtractionRunReport,
        IntelligenceFamily,
        IntelligenceLayer,
        ModelIntelligenceFingerprint,
        PortabilityTier,
        PortableIntelligenceAsset,
        ProdEndpointBlockedError,
        RejectedAssetError,
        StageOutcome,
        UniversalIntelligenceRegistry,
        assert_not_prod_endpoint,
        assert_safe_metadata,
        build_asset,
        compare_donor_fingerprints,
        ensure_et_timestamp,
        now_et_iso,
    )
except ImportError:  # spine absent/masked (e.g. sibling tests): stay importable
    pass

# Importing the submodule binds ``spine`` on the package; drop it so ``__getattr__`` resolves it
# lazily and always honours ``sys.modules["...subsystems.spine"] = None`` masking.
globals().pop("spine", None)

#: The four foundational subsystems shipped together with the spine.
FOUNDATIONAL_SUBSYSTEMS: tuple[str, ...] = ("concepts", "semantics", "representation", "multimodal")

#: Every horizontal subsystem across the CERE architecture (35 modules).
ALL_SUBSYSTEM_NAMES: tuple[str, ...] = (
    "concepts",
    "semantics",
    "representation",
    "multimodal",
    "worldmodel",
    "spatiotemporal",
    "social",
    "learning",
    "abstraction",
    "creativity",
    "intuition",
    "meta",
    "control",
    "evaluation",
    "alignment",
    "archaeology",
    "decompile",
    "localization",
    "reconstruct",
    "fusion",
    "interference",
    "dependencies",
    "minimality",
    "dynamics",
    "plasticity",
    "robustness",
    "composition",
    "equivalence",
    "discovery",
    "synthesis",
    "attribution",
    "preservation",
    "economics",
    "portability",
    "observability",
)

#: Alias of :data:`ALL_SUBSYSTEM_NAMES`.
SUBSYSTEM_MODULES: tuple[str, ...] = ALL_SUBSYSTEM_NAMES

_PACKAGE = __name__


def _is_installed(name: str) -> bool:
    if name not in ALL_SUBSYSTEM_NAMES:
        return False
    try:
        return importlib.util.find_spec(f"{_PACKAGE}.{name}") is not None
    except (ImportError, ValueError):
        return False


def list_installed_subsystems() -> list[str]:
    """Names (in :data:`ALL_SUBSYSTEM_NAMES` order) whose module file is present."""
    return [name for name in ALL_SUBSYSTEM_NAMES if _is_installed(name)]


def load_subsystem(name: str) -> ModuleType:
    """Import and return an installed subsystem module.

    Raises ``KeyError`` for an unknown name and ``ModuleNotFoundError`` if the sibling
    module is known but not installed yet.
    """
    if name not in ALL_SUBSYSTEM_NAMES:
        raise KeyError(f"unknown CERE subsystem {name!r}; known: {', '.join(ALL_SUBSYSTEM_NAMES)}")
    if not _is_installed(name):
        raise ModuleNotFoundError(f"CERE subsystem {name!r} is not installed", name=f"{_PACKAGE}.{name}")
    return importlib.import_module(f"{_PACKAGE}.{name}")


def __getattr__(name: str) -> ModuleType:
    if name == "spine":
        try:
            return importlib.import_module(f"{_PACKAGE}.spine")
        except ImportError as exc:  # absent or masked (sys.modules[...] = None)
            raise AttributeError(f"module {_PACKAGE!r} has no attribute 'spine' (spine unavailable)") from exc
    if name in ALL_SUBSYSTEM_NAMES:
        try:
            return load_subsystem(name)
        except ModuleNotFoundError as exc:
            raise AttributeError(f"module {_PACKAGE!r} has no attribute {name!r} (subsystem not installed)") from exc
    raise AttributeError(f"module {_PACKAGE!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(list_installed_subsystems()))


__all__ = [
    "FOUNDATIONAL_SUBSYSTEMS",
    "ALL_SUBSYSTEM_NAMES",
    "SUBSYSTEM_MODULES",
    "list_installed_subsystems",
    "load_subsystem",
    "spine",
    "concepts",
    "semantics",
    "representation",
    "multimodal",
    "worldmodel",
    "spatiotemporal",
    "social",
    "learning",
    "abstraction",
    "creativity",
    "intuition",
    "meta",
    "control",
    "evaluation",
    "alignment",
    "archaeology",
    "decompile",
    "localization",
    "reconstruct",
    "fusion",
    "interference",
    "dependencies",
    "minimality",
    "dynamics",
    "plasticity",
    "robustness",
    "composition",
    "equivalence",
    "discovery",
    "synthesis",
    "attribution",
    "preservation",
    "economics",
    "portability",
    "observability",
    "BEHAVIORAL_STAGES", "BLOCKED_PROD_IDENTIFIERS", "CAUSAL_STAGES", "ET_ZONE", "EXTRACTION_STAGES",
    "FAMILY_TO_LAYER", "INTELLIGENCE_FAMILIES", "INTELLIGENCE_LAYERS", "PROD_PORT", "STATIC_STAGES",
    "AssetIntegrityError", "CausalEvidenceStatus", "CommonExtractionEngine", "DimensionProfile",
    "DonorComparisonReport", "ExtractionRequest", "ExtractionRunReport", "IntelligenceFamily",
    "IntelligenceLayer", "ModelIntelligenceFingerprint", "PortabilityTier", "PortableIntelligenceAsset",
    "ProdEndpointBlockedError", "RejectedAssetError", "StageOutcome", "UniversalIntelligenceRegistry",
    "assert_not_prod_endpoint", "assert_safe_metadata", "build_asset", "compare_donor_fingerprints",
    "ensure_et_timestamp", "now_et_iso",
]
