"""CERE domain SDK and domain labs (finance quant lab and optional labs).

Everything here is research / simulation only: no live execution, no external
network, and a hard block on the production endpoint.  All timestamps are
US Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import importlib
from types import ModuleType

from . import domain_sdk, finance_quant_lab

#: Every vertical domain lab (20). ``finance_quant_lab`` is imported eagerly; the rest lazily.
ALL_DOMAIN_LABS: tuple[str, ...] = (
    "finance_quant_lab",
    "cybersecurity_lab",
    "biology_lab",
    "medicine_lab",
    "chemistry_lab",
    "physics_lab",
    "earth_sciences_lab",
    "software_lab",
    "engineering_lab",
    "mathematics_lab",
    "ai_research_lab",
    "robotics_lab",
    "energy_lab",
    "logistics_lab",
    "business_lab",
    "law_lab",
    "economics_lab",
    "education_lab",
    "history_lab",
    "psychology_lab",
)
_OPTIONAL_LABS: tuple[str, ...] = tuple(name for name in ALL_DOMAIN_LABS if name != "finance_quant_lab")

__all__ = [
    "ALL_DOMAIN_LABS",
    "available_domain_labs",
    "domain_sdk",
    *ALL_DOMAIN_LABS,
]


def __getattr__(name: str) -> ModuleType:
    """Lazily import optional lab modules (every entry of :data:`_OPTIONAL_LABS`)."""
    if name in _OPTIONAL_LABS:
        qualified = f"{__name__}.{name}"
        try:
            module = importlib.import_module(qualified)
        except ModuleNotFoundError as exc:
            if exc.name == qualified:
                raise AttributeError(
                    f"optional domain lab {name!r} is not installed (module {qualified!r} not found)"
                ) from exc
            raise
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(ALL_DOMAIN_LABS))


def available_domain_labs() -> list[str]:
    """Return installed lab module names in :data:`ALL_DOMAIN_LABS` order (finance is always present)."""
    labs = ["finance_quant_lab"]
    for name in _OPTIONAL_LABS:
        try:
            __getattr__(name)
        except AttributeError:
            continue
        labs.append(name)
    return labs
