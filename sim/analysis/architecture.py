"""Ownership metadata for OEL analysis facade.

This module deliberately contains metadata only. Importing it must not import
any domain implementation. Domain modules remain independently importable and
the stable sim.analysis facade resolves their public names lazily.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.analysis import _MODULE_EXPORTS


@dataclass(frozen=True, slots=True)
class AnalysisFamily:
    """One analysis implementation owner and its facade exports."""

    name: str
    module: str
    facade: str
    capabilities: tuple[str, ...]


ANALYSIS_FAMILIES: tuple[AnalysisFamily, ...] = tuple(
    AnalysisFamily(
        name=module.rsplit(".", 1)[-1],
        module=module,
        facade="sim.analysis",
        capabilities=names,
    )
    for module, names in _MODULE_EXPORTS.items()
)


def analysis_module_for(capability: str) -> str:
    """Return the implementation owner for one facade export."""

    for family in ANALYSIS_FAMILIES:
        if capability in family.capabilities:
            return family.module
    raise KeyError(f"Unknown sim.analysis capability {capability!r}")


__all__ = ["ANALYSIS_FAMILIES", "AnalysisFamily", "analysis_module_for"]
