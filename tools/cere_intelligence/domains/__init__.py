"""CERE domain SDK and domain labs (finance quant lab and optional labs).

Everything here is research / simulation only: no live execution, no external
network, and a hard block on the production endpoint.  All timestamps are
US Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import importlib
from types import ModuleType

from . import domain_sdk, finance_quant_lab

_OPTIONAL_LABS: tuple[str, ...] = ("cybersecurity_lab", "biology_lab")

__all__ = [
    "available_domain_labs",
    "domain_sdk",
    "finance_quant_lab",
]


def __getattr__(name: str) -> ModuleType:
    """Lazily import optional lab modules (``cybersecurity_lab``, ``biology_lab``)."""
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


def available_domain_labs() -> list[str]:
    """Return installed lab module names (``finance_quant_lab`` is always present)."""
    labs = ["finance_quant_lab"]
    for name in _OPTIONAL_LABS:
        try:
            __getattr__(name)
        except AttributeError:
            continue
        labs.append(name)
    return labs
