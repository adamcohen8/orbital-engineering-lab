"""Standalone batch OD adapters for executable v1.6 study receipts.

This module is intentionally a small dispatch façade.  The scientific work
stays in OEL's existing ONP, OGP, TDM and optical estimators; the adapters
only bind declared source files and normalize their evidence for review.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

METHODS = ("onp_batch", "ogp_batch", "tdm_batch", "optical_batch")
_MODULES = {
    "onp_batch": ".od_batch_onp",
    "ogp_batch": ".od_batch_ogp",
    "tdm_batch": ".od_batch_tdm",
    "optical_batch": ".od_batch_optical",
}


def _owner(method: str):
    try:
        module_name = _MODULES[str(method)]
    except KeyError as exc:
        raise ValueError(f"unsupported standalone batch OD method {method!r}") from exc
    return importlib.import_module(module_name, __package__)


def _copy_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise TypeError("settings must be a mapping")
    return dict(settings)


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate one adapter without opening an output or running a solver."""

    _owner(method).validate(method, _copy_settings(settings), dict(sources))


def resolve_settings(method: str, settings: dict, sources: dict[str, Path]) -> dict[str, Any]:
    """Materialize adapter defaults before the study identity is frozen."""

    owner = _owner(method)
    resolver = getattr(owner, "resolve_settings", None)
    if resolver is None:
        return _copy_settings(settings)
    return dict(resolver(method, _copy_settings(settings), dict(sources)))


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    """Run an existing estimator and return JSON-ready scientific evidence."""

    validate(method, settings, sources)
    from .od_batch_common import require_sources, source_receipts

    source_map = require_sources(sources)
    before = source_receipts(source_map)
    result = _owner(method).run(method, _copy_settings(settings), dict(sources), Path(output_dir))
    if not isinstance(result, dict):
        raise TypeError("batch OD adapter must return a mapping")
    after = source_receipts(source_map)
    if before != after:
        raise ValueError("declared OD source bytes changed during the batch fit; refusing unverifiable evidence")
    return result


__all__ = ["METHODS", "resolve_settings", "run", "validate"]
