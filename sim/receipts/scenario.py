"""Executable scenario mappings and scientific configuration identities.

This module is deliberately a small adapter around the established scenario
loader.  The loader remains responsible for validation, defaults, presets and
path policy; this owner only turns an already validated typed configuration
into a replayable YAML mapping and records the decisions that YAML cannot
express without changing the input grammar.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sim.config.campaign_file_paths import is_file_location_path
from sim.config.scenario.models import SimulationScenarioConfig
from sim.scenarios import ScenarioArtifact

__all__ = [
    "SCENARIO_RESOLUTION_SCHEMA",
    "effective_identity",
    "effective_identity_digest",
    "resolve",
]


SCENARIO_RESOLUTION_SCHEMA = "oel.receipt.scenario_resolution.v1"

_NON_SCIENTIFIC_ROOT_FIELDS = {"scenario_name", "scenario_description", "metadata", "schema_version"}
_NON_SCIENTIFIC_OUTPUT_FIELDS = {
    "output_dir",
    "output_path",
    "output_directory",
    "database_path",
    "review_db_path",
    "manifest_path",
    "packet_path",
    "config_path",
    "run_log_json_path",
}
_PARAMETER_PATH_FIELDS = {"parameter_path", "metric_path"}


def _path_field(path: tuple[str, ...], key: Any) -> bool:
    """Return whether a mapping key denotes a filesystem location.

    ``parameter_path`` is an estimator/campaign binding, not a filesystem
    path, even though its spelling ends in ``_path``.  Dotted campaign keys
    are checked as a complete path so file-valued overrides remain portable.
    """

    key_text = str(key)
    if key_text in _PARAMETER_PATH_FIELDS:
        return False
    candidate = key_text if "." in key_text else ".".join((*path, key_text))
    return is_file_location_path(candidate)


def _plain(value: Any, *, path: str = "$") -> Any:
    """Copy JSON-compatible values while rejecting ambiguous executable data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{path} contains unsupported value type {type(value).__name__}")


def _plain_scalar(value: Any) -> bool:
    # Exact builtins have identity deepcopy semantics. Subclasses may own
    # mutable data or implement their own conversion/copy protocol.
    cls = type(value)
    return value is None or cls is str or cls is bool or cls is float or cls is int


def _plain_vector(value: Any) -> bool:
    return type(value) is list and all(map(_plain_scalar, value))


def _authored_paths(raw: Any, normalized: Any, path: tuple[str, ...] = ()) -> Any:
    """Restore authored path spellings after typed loading made them absolute."""

    if _plain_scalar(raw) and _plain_scalar(normalized):
        return normalized
    if isinstance(raw, Mapping) and isinstance(normalized, Mapping):
        result = dict(normalized)
        if not all(type(k) is str and _plain_scalar(v) for k, v in result.items()):
            result = copy.deepcopy(result)
        for key, raw_value in raw.items():
            if key not in normalized:
                continue
            if _path_field(path, key):
                result[key] = copy.deepcopy(raw_value)
            else:
                result[key] = _authored_paths(raw_value, normalized[key], (*path, str(key)))
        return result
    if isinstance(raw, list) and isinstance(normalized, list):
        if type(raw) is list and _plain_vector(normalized) and all(map(_plain_scalar, raw[:len(normalized)])):
            return normalized.copy()
        result = copy.deepcopy(normalized)
        for index, raw_value in enumerate(raw[: len(normalized)]):
            result[index] = _authored_paths(raw_value, normalized[index], (*path, f"[{index}]"))
        return result
    return copy.deepcopy(normalized)


def _scenario_mapping(cfg: Any) -> dict[str, Any]:
    """Obtain the accepted, grammar-shaped mapping from the typed owner."""

    if isinstance(cfg, SimulationScenarioConfig):
        mapping = ScenarioArtifact.from_config(cfg).to_artifact_dict()
        source_metadata = dict(getattr(cfg, "metadata", {}) or {})
    else:
        to_scenario_config = getattr(cfg, "to_scenario_config", None)
        if not callable(to_scenario_config):
            raise TypeError("cfg must be a SimulationScenarioConfig or a compatible public config wrapper")
        scenario_cfg = to_scenario_config()
        mapping = ScenarioArtifact.from_config(scenario_cfg).to_artifact_dict()
        source_metadata = dict(getattr(scenario_cfg, "metadata", {}) or {})
    # Seed is a receipt-level deterministic default. It is intentionally
    # carried in the executable mapping even though the legacy scenario
    # grammar does not prescribe a dedicated seed field.
    mapping.setdefault("metadata", {})["seed"] = source_metadata.get("seed", 123)
    return mapping


def _record_diff(
    raw: Any, normalized: Any, path: tuple[str, ...] = ()
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Record fields added by normalization and authored fields that changed."""

    defaults: list[dict[str, Any]] = []
    overrides: list[dict[str, Any]] = []
    if isinstance(normalized, Mapping):
        raw_mapping = raw if isinstance(raw, Mapping) else {}
        for key, value in normalized.items():
            child_path = (*path, str(key))
            if _path_field(path, key):
                continue
            if key not in raw_mapping:
                defaults.append({"path": ".".join(child_path), "value": copy.deepcopy(value)})
                continue
            if isinstance(value, Mapping):
                child_defaults, child_overrides = _record_diff(raw_mapping[key], value, child_path)
                defaults.extend(child_defaults)
                overrides.extend(child_overrides)
            elif isinstance(value, list):
                raw_list = raw_mapping[key] if isinstance(raw_mapping[key], list) else []
                for index, item in enumerate(value):
                    item_path = (*child_path, f"[{index}]")
                    if index >= len(raw_list):
                        defaults.append({"path": ".".join(item_path), "value": copy.deepcopy(item)})
                    elif isinstance(item, Mapping):
                        child_defaults, child_overrides = _record_diff(raw_list[index], item, item_path)
                        defaults.extend(child_defaults)
                        overrides.extend(child_overrides)
                    elif item != raw_list[index]:
                        overrides.append(
                            {
                                "path": ".".join(item_path),
                                "requested": copy.deepcopy(raw_list[index]),
                                "effective": copy.deepcopy(item),
                            }
                        )
            elif value != raw_mapping[key]:
                overrides.append(
                    {
                        "path": ".".join(child_path),
                        "requested": copy.deepcopy(raw_mapping[key]),
                        "effective": copy.deepcopy(value),
                    }
                )
    elif isinstance(normalized, list) and isinstance(raw, list):
        for index, item in enumerate(normalized):
            if index >= len(raw):
                defaults.append({"path": ".".join((*path, f"[{index}]")), "value": copy.deepcopy(item)})
    elif raw != normalized:
        overrides.append(
            {
                "path": ".".join(path),
                "requested": copy.deepcopy(raw),
                "effective": copy.deepcopy(normalized),
            }
        )
    return defaults, overrides


def _nonportable_reasons(
    value: Any,
    *,
    base: Path,
    managed_paths: set[str],
    path: tuple[str, ...] = (),
) -> list[str]:
    reasons: list[str] = []
    if _plain_scalar(value) or _plain_vector(value):
        return reasons
    if callable(value):
        return [f"{'.'.join(path) or '$'} contains a Python callable"]
    if isinstance(value, Path):
        return [f"{'.'.join(path) or '$'} contains a Path object rather than a YAML scalar"]
    if isinstance(value, Mapping):
        for key, item in value.items():
            child_path = (*path, str(key))
            if _path_field(path, key) and isinstance(item, str):
                dotted = ".".join(child_path)
                if (
                    dotted not in managed_paths
                    and str(key) not in _NON_SCIENTIFIC_OUTPUT_FIELDS
                    and not str(key).endswith("output_dir")
                ):
                    candidate = Path(os.path.expanduser(item))
                    if candidate.is_absolute():
                        reasons.append(f"{dotted} is an absolute input path")
                    if "$" in item or item.startswith("~"):
                        reasons.append(f"{dotted} depends on host path expansion")
            reasons.extend(_nonportable_reasons(item, base=base, managed_paths=managed_paths, path=child_path))
        return reasons
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reasons.extend(
                _nonportable_reasons(item, base=base, managed_paths=managed_paths, path=(*path, f"[{index}]"))
            )
        return reasons
    if isinstance(value, (str, bool, int, float)) or value is None:
        return reasons
    return [f"{'.'.join(path) or '$'} contains unsupported value type {type(value).__name__}"]


def _identity_without_paths(value: Any, *, path: tuple[str, ...] = ()) -> Any:
    if _plain_scalar(value):
        return value
    if _plain_vector(value):
        return value.copy()
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _path_field(path, key_text):
                continue
            result[key_text] = _identity_without_paths(item, path=(*path, key_text))
        return result
    if isinstance(value, list):
        return [_identity_without_paths(item, path=(*path, f"[{index}]")) for index, item in enumerate(value)]
    return copy.deepcopy(value)


def effective_identity(cfg: Any) -> dict[str, Any]:
    """Return the canonical scientific configuration, independent of storage paths."""

    mapping = _scenario_mapping(cfg)
    seed = dict(mapping.get("metadata", {}) or {}).get("seed", 123)
    normalized = _identity_without_paths(mapping)
    if not isinstance(normalized, dict):  # pragma: no cover - guarded by _scenario_mapping
        raise TypeError("normalized scenario must be a mapping")
    for field in _NON_SCIENTIFIC_ROOT_FIELDS:
        normalized.pop(field, None)
    from .core import omit_scheduling

    omit_scheduling(normalized)
    normalized["metadata"] = {"seed": seed}
    outputs = normalized.pop("outputs", None)
    if isinstance(outputs, Mapping):
        orbital_analysis = outputs.get("orbital_analysis")
        if isinstance(orbital_analysis, Mapping) and bool(orbital_analysis.get("enabled", False)):
            normalized.setdefault("analysis", {})["orbital_analysis"] = copy.deepcopy(orbital_analysis)
    return normalized


def effective_identity_digest(cfg: Any) -> str:
    """Return the stable SHA-256 digest of :func:`effective_identity`."""

    payload = json.dumps(
        _plain(effective_identity(cfg)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve(study: dict[str, Any], cfg: Any, base: Path) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Resolve an authored study against its validated typed configuration.

    The executable mapping is accepted by the ordinary scenario loader.  Any
    path already written by the author remains in that spelling; only values
    represented by the typed config are expanded.  ``base`` is used as the
    portability reference for diagnostics and is never embedded in the
    executable mapping.
    """

    if not isinstance(study, dict):
        raise TypeError("study must be a mapping")
    base_path = Path(base).expanduser()
    normalized = _scenario_mapping(cfg)
    executable = _authored_paths(study, normalized)
    executable.setdefault("metadata", {})["seed"] = dict(normalized.get("metadata", {}) or {}).get("seed", 123)
    defaults, overrides = _record_diff(study, executable)
    managed_paths = {
        str(item.get("field"))
        for item in dict(study.get("metadata", {}) or {}).get("acquisition_inputs", [])
        if isinstance(item, Mapping) and isinstance(item.get("field"), str)
    }
    reasons = sorted(set(_nonportable_reasons(study, base=base_path, managed_paths=managed_paths)))
    metadata = {
        "schema": SCENARIO_RESOLUTION_SCHEMA,
        "defaults": defaults,
        "overrides": overrides,
        "effective_identity_sha256": effective_identity_digest(cfg),
    }
    return executable, metadata, reasons
