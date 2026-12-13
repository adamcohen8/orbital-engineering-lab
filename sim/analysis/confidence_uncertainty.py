"""Compile confidence-study uncertainty definitions to Monte Carlo inputs.

The confidence workflow describes an uncertainty in terms of its physical
owner and sampling scope.  OEL's existing Monte Carlo runner consumes the
smaller ``parameter_path``/``mode`` variation records.  This module is the
deliberately narrow boundary between those contracts.  It validates the
shared definition before execution and drops descriptive metadata that the
legacy runner cannot consume.

Only independent, per-trial aleatory bounded-uniform inputs are compiled by
this first adapter.  Epistemic choices, model alternatives, correlations, and
process histories need a sampling design of their own and are rejected
explicitly instead of being silently treated as independent draws.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["UNCERTAINTY_INPUT_SCHEMA_VERSION", "compile_uncertainty"]


UNCERTAINTY_INPUT_SCHEMA_VERSION = "oel.confidence.uncertainty.v1"

_MISSING = object()
_PATH_PART = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>[0-9]+)\])?$")
_UNCERTAINTY_TYPES = {"aleatory"}
_SCOPES = {"trial"}
_COMMON_FIELDS = {
    "id",
    "parameter_path",
    "path",
    "distribution",
    "mode",
    "uncertainty_type",
    "scope",
    "nominal",
    "units",
    "source",
    "low",
    "high",
}


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"uncertainty {field} must be a finite number, not {value!r}.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"uncertainty {field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"uncertainty {field} must be a finite number.")
    return result


def _optional_number(value: Any, field: str) -> float | None:
    if value is None:
        return None
    return _finite_number(value, field)


def _path_tokens(path: str) -> tuple[tuple[str, int | None], ...]:
    tokens: list[tuple[str, int | None]] = []
    for raw in path.split("."):
        match = _PATH_PART.fullmatch(raw)
        if match is None:
            raise ValueError(f"uncertainty parameter_path {path!r} has an invalid segment {raw!r}.")
        index = match.group("index")
        tokens.append((match.group("key"), int(index) if index is not None else None))
    return tuple(tokens)


def _path_value(root: Mapping[str, Any], path: str) -> Any:
    value: Any = root
    for key, index in _path_tokens(path):
        if not isinstance(value, Mapping) or key not in value:
            raise KeyError(path)
        value = value[key]
        if index is not None:
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                raise KeyError(path)
            if index >= len(value):
                raise KeyError(path)
            value = value[index]
    return value


def _resolved_parameter_path(scenario: Mapping[str, Any], path: str) -> str:
    """Return the canonical object path while preserving user path in output."""

    candidates = [path]
    objects = scenario.get("objects")
    first = path.split(".", 1)[0]
    if isinstance(objects, Mapping) and first != "objects" and first in objects:
        candidates.insert(0, f"objects.{path}")
    for candidate in candidates:
        try:
            _path_value(scenario, candidate)
        except KeyError:
            continue
        return candidate
    raise ValueError(f"uncertainty parameter_path {path!r} does not exist in the scenario.")


def _text(value: Any, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"uncertainty {field} must be a non-empty string.")
    return value.strip()


def _compile_one(scenario: Mapping[str, Any], raw: Any, index: int) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"uncertainty inputs[{index}] must be a mapping.")
    item = dict(raw)
    unknown = sorted(set(item) - _COMMON_FIELDS)
    if unknown:
        fields = ", ".join(str(field) for field in unknown)
        raise ValueError(f"uncertainty inputs[{index}] has unsupported field(s): {fields}.")

    path_value = item.get("parameter_path", _MISSING)
    alias_value = item.get("path", _MISSING)
    if path_value is not _MISSING and alias_value is not _MISSING and path_value != alias_value:
        raise ValueError(f"uncertainty inputs[{index}] provides conflicting parameter_path and path.")
    if path_value is _MISSING:
        path_value = alias_value
    path = _text(path_value, f"inputs[{index}].parameter_path")
    assert path is not None
    canonical_path = _resolved_parameter_path(scenario, path)

    # These fields are required in the shared plan even though the legacy
    # variation record cannot carry them.
    _text(item.get("id"), f"inputs[{index}].id")
    uncertainty_type = str(item.get("uncertainty_type", "aleatory")).strip().lower()
    if uncertainty_type not in _UNCERTAINTY_TYPES:
        allowed = ", ".join(sorted(_UNCERTAINTY_TYPES))
        raise ValueError(
            f"uncertainty inputs[{index}].uncertainty_type={uncertainty_type!r} is unsupported; "
            f"the Monte Carlo adapter accepts {allowed} only."
        )
    scope = str(item.get("scope", "trial")).strip().lower()
    if scope not in _SCOPES:
        raise ValueError(
            f"uncertainty inputs[{index}].scope={scope!r} is unsupported; "
            "the Monte Carlo adapter accepts trial scope only."
        )
    units = _text(item.get("units"), f"inputs[{index}].units")
    assert units is not None
    source = _text(item.get("source"), f"inputs[{index}].source")
    assert source is not None
    nominal = _finite_number(item.get("nominal", _MISSING), f"inputs[{index}].nominal")
    try:
        scenario_nominal = _path_value(scenario, canonical_path)
    except KeyError as exc:  # pragma: no cover - canonical path was checked above
        raise ValueError(f"uncertainty parameter_path {path!r} does not exist in the scenario.") from exc
    scenario_nominal = _finite_number(scenario_nominal, f"inputs[{index}].scenario nominal")
    if not math.isclose(nominal, scenario_nominal, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(
            f"uncertainty inputs[{index}].nominal={nominal!r} does not match "
            f"scenario value {scenario_nominal!r} at {path!r}."
        )
    if path.split(".")[-1] == "initial_soc" and units.strip().lower() != "fraction":
        raise ValueError(f"uncertainty inputs[{index}].units for initial_soc must be 'fraction'.")

    distribution_value = item.get("distribution", _MISSING)
    mode_value = item.get("mode", _MISSING)
    if distribution_value is not _MISSING and mode_value is not _MISSING:
        if str(distribution_value).strip().lower() != str(mode_value).strip().lower():
            raise ValueError(f"uncertainty inputs[{index}] provides conflicting distribution and mode.")
    if distribution_value is _MISSING:
        distribution_value = mode_value
    if distribution_value is _MISSING:
        raise ValueError(f"uncertainty inputs[{index}] requires distribution.")
    mode = str(distribution_value).strip().lower()
    if mode != "uniform":
        raise ValueError(
            f"uncertainty inputs[{index}] distribution {mode!r} is unsupported; "
            "the v1 adapter accepts bounded uniform only."
        )

    output: dict[str, Any] = {"parameter_path": path, "mode": "uniform"}
    low = _optional_number(item.get("low"), f"inputs[{index}].low")
    high = _optional_number(item.get("high"), f"inputs[{index}].high")
    if low is None or high is None:
        raise ValueError(f"uncertainty inputs[{index}] with uniform requires low and high.")
    if high <= low:
        raise ValueError(f"uncertainty inputs[{index}] high must be > low.")
    if path.split(".")[-1] == "initial_soc" and (low < 0.0 or high > 1.0):
        raise ValueError(f"uncertainty inputs[{index}] initial_soc fraction support must lie within [0, 1].")
    if not low <= nominal <= high:
        raise ValueError(f"uncertainty inputs[{index}] nominal must lie within low/high support.")
    output.update(low=low, high=high)

    return canonical_path, output


def compile_uncertainty(scenario: Mapping[str, Any], inputs: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate shared bounded-uniform definitions and emit legacy variations.

    ``scenario`` is inspected read-only.  Each result is accepted directly by
    the existing ``analysis.monte_carlo.variations`` parser.  Required input
    metadata such as ``id``, ``units``, ``nominal`` and ``source`` is
    intentionally omitted from that legacy record, so callers should retain
    the normalized input plan alongside the generated configuration for
    provenance.
    """

    if not isinstance(scenario, Mapping):
        raise TypeError("scenario must be a mapping.")
    if not isinstance(inputs, list):
        raise TypeError("inputs must be a list of mappings.")

    compiled: list[dict[str, Any]] = []
    canonical_paths: dict[str, int] = {}
    identifiers: dict[str, int] = {}
    for index, raw in enumerate(inputs):
        canonical_path, variation = _compile_one(scenario, raw, index)
        previous = canonical_paths.get(canonical_path)
        if previous is not None:
            raise ValueError(
                f"uncertainty inputs[{index}] duplicates parameter path from inputs[{previous}] "
                f"({canonical_path!r})."
            )
        canonical_paths[canonical_path] = index
        if isinstance(raw, Mapping) and raw.get("id") is not None:
            identifier = str(raw["id"]).strip()
            previous_id = identifiers.get(identifier)
            if previous_id is not None:
                raise ValueError(f"uncertainty input id {identifier!r} is duplicated at inputs[{previous_id}] and inputs[{index}].")
            identifiers[identifier] = index
        compiled.append(variation)
    return compiled
