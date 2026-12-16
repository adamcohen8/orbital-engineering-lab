"""Validated adapters for spacecraft facet macromodels.

The ONP force owner accepts Python callbacks so mission attitude and
environment products stay explicit.  This module provides a small, portable
JSON/dictionary boundary for the geometry and mass portion of a spacecraft
macromodel.  It deliberately does not execute imports or interpret attitude
callbacks from a file.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sim.utils.io import read_regular_file_nofollow

from .force_models import DetailedSurfaceForceModel, SurfaceFacet

MAX_MACROMODEL_BYTES = 4 * 1024 * 1024
MAX_MACROMODEL_FACETS = 10_000
MAX_MACROMODEL_METADATA_BYTES = 256 * 1024
_ROOT_FIELDS = frozenset(("schema", "mass_kg", "facets", "metadata"))
_FACET_FIELDS = frozenset(
    ("normal_body", "area_m2", "cd", "cr", "optical_fractions", "lift_coefficient", "reradiate_absorbed")
)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not result == result or not abs(result) < float("inf"):
        raise ValueError(f"{name} must be finite")
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON constant {value!r} is not allowed")


def _object_pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _json_size(value: Any, *, name: str, max_bytes: int) -> None:
    def check_keys(item: Any, path: str, depth: int = 0) -> None:
        if depth > 64:
            raise ValueError(f"{path} is nested too deeply")
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError(f"{path} contains a non-string field name")
                check_keys(child, f"{path}.{key}", depth + 1)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            for index, child in enumerate(item):
                check_keys(child, f"{path}[{index}]", depth + 1)

    check_keys(value, name)
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(f"{name} must contain JSON-compatible values") from exc
    if not encoded or len(encoded) > max_bytes:
        raise ValueError(f"{name} exceeds the {max_bytes}-byte limit")


def _vector3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three numbers")
    result = tuple(_finite(item, f"{name}[{index}]") for index, item in enumerate(value))
    if sum(component * component for component in result) <= 0.0:
        raise ValueError(f"{name} must be nonzero")
    return result


def _fractions(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two numbers")
    result = tuple(_finite(item, f"{name}[{index}]") for index, item in enumerate(value))
    if any(item < 0.0 or item > 1.0 for item in result) or sum(result) > 1.0:
        raise ValueError(f"{name} values must be in [0, 1] and sum to at most one")
    return result


def _read_source(source: Mapping[str, Any] | str | Path) -> tuple[dict[str, Any], str | None]:
    if isinstance(source, Mapping):
        data = dict(source)
        _json_size(data, name="macromodel mapping", max_bytes=MAX_MACROMODEL_BYTES)
        return data, None
    path = Path(source).expanduser().absolute()
    payload = read_regular_file_nofollow(path, min_bytes=2, max_bytes=MAX_MACROMODEL_BYTES)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_object_pairs_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Macromodel JSON is invalid: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("Macromodel root must be an object")
    return value, hashlib.sha256(payload).hexdigest()


class SpacecraftMacromodel:
    """Immutable spacecraft mass and fixed/articulated facet description."""

    schema = "oel.spacecraft_macromodel.v1"

    def __init__(
        self, mass_kg: float, facets: tuple[SurfaceFacet, ...], *, source_sha256: str | None = None, metadata=None
    ):
        mass = _finite(mass_kg, "mass_kg")
        if mass <= 0.0:
            raise ValueError("mass_kg must be positive")
        if not facets:
            raise ValueError("macromodel requires at least one facet")
        if any(not isinstance(item, SurfaceFacet) for item in facets):
            raise ValueError("facets must contain SurfaceFacet values")
        self.mass_kg = mass
        self.facets = tuple(facets)
        self.source_sha256 = source_sha256
        self._metadata = dict(metadata or {})

    @classmethod
    def from_source(cls, source: Mapping[str, Any] | str | Path) -> SpacecraftMacromodel:
        data, source_sha256 = _read_source(source)
        unknown = set(data) - _ROOT_FIELDS
        if unknown:
            raise ValueError(f"Macromodel contains unknown root fields: {sorted(unknown)}")
        if data.get("schema", cls.schema) != cls.schema:
            raise ValueError(f"Macromodel schema must be {cls.schema}")
        if (
            "mass_kg" not in data
            or not isinstance(data.get("facets"), Sequence)
            or isinstance(data["facets"], (str, bytes))
        ):
            raise ValueError("Macromodel requires mass_kg and a facets array")
        if len(data["facets"]) == 0 or len(data["facets"]) > MAX_MACROMODEL_FACETS:
            raise ValueError(f"Macromodel facets must contain 1..{MAX_MACROMODEL_FACETS} entries")
        mass = _finite(data["mass_kg"], "mass_kg")
        if mass <= 0.0:
            raise ValueError("mass_kg must be positive")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be an object")
        _json_size(metadata, name="metadata", max_bytes=MAX_MACROMODEL_METADATA_BYTES)
        facets = []
        for index, item in enumerate(data["facets"]):
            if not isinstance(item, Mapping):
                raise ValueError(f"facets[{index}] must be an object")
            unknown = set(item) - _FACET_FIELDS
            if "articulation" in item:
                raise ValueError("File macromodels cannot contain executable articulation callbacks")
            if unknown:
                raise ValueError(f"facets[{index}] contains unknown fields: {sorted(unknown)}")
            required = ("normal_body", "area_m2")
            if any(key not in item for key in required):
                raise ValueError(f"facets[{index}] requires normal_body and area_m2")
            fractions = item.get("optical_fractions")
            facets.append(
                SurfaceFacet(
                    _vector3(item["normal_body"], f"facets[{index}].normal_body"),
                    _finite(item["area_m2"], f"facets[{index}].area_m2"),
                    cd=_finite(item.get("cd", 2.2), f"facets[{index}].cd"),
                    cr=_finite(item.get("cr", 1.3), f"facets[{index}].cr"),
                    reradiate_absorbed=item.get("reradiate_absorbed", False),
                    optical_fractions=None
                    if fractions is None
                    else _fractions(fractions, f"facets[{index}].optical_fractions"),
                    lift_coefficient=_finite(item.get("lift_coefficient", 0.0), f"facets[{index}].lift_coefficient"),
                )
            )
        return cls(mass, tuple(facets), source_sha256=source_sha256, metadata=metadata)

    def to_surface_force_model(self, **kwargs) -> DetailedSurfaceForceModel:
        """Create an ONP detailed force model with this geometry and mass."""

        if "mass_kg" in kwargs:
            raise TypeError("mass_kg is owned by the macromodel")
        return DetailedSurfaceForceModel(mass_kg=self.mass_kg, facets=self.facets, **kwargs)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mass_kg": self.mass_kg,
            "facet_count": len(self.facets),
            "source_sha256": self.source_sha256,
            "metadata": dict(self._metadata),
            "facets": [
                {
                    "normal_body": list(facet.normal_body),
                    "area_m2": facet.area_m2,
                    "cd": facet.cd,
                    "cr": facet.cr,
                    "optical_fractions": facet.optical_fractions,
                    "reradiate_absorbed": facet.reradiate_absorbed,
                    "lift_coefficient": facet.lift_coefficient,
                }
                for facet in self.facets
            ],
        }


def spacecraft_macromodel(source: Mapping[str, Any] | str | Path) -> SpacecraftMacromodel:
    """Parse a trusted macromodel mapping or JSON file."""

    return SpacecraftMacromodel.from_source(source)


__all__ = [
    "MAX_MACROMODEL_BYTES",
    "MAX_MACROMODEL_FACETS",
    "MAX_MACROMODEL_METADATA_BYTES",
    "SpacecraftMacromodel",
    "spacecraft_macromodel",
]
