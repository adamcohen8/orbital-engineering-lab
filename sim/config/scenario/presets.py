from __future__ import annotations

from pathlib import Path
from typing import Any

from sim.config.scenario.primitives import _as_dict, _load_unique_yaml
from sim.security import ConfigPathPolicy

_AGENT_PRESET_KEYS = ("preset", "preset_yaml", "preset_path")
_AGENT_FRAGMENT_KEYS = {
    "object_id",
    "kind",
    "enabled",
    "role",
    "runtime_profile",
    "propagation_method",
    "general",
    "specs",
    "initial_state",
    "reference_orbit",
    "flight_software",
    "guidance",
    "base_guidance",
    "guidance_modifiers",
    "orbit_control",
    "attitude_control",
    "mission_strategy",
    "mission_execution",
    "mission_objectives",
    "force_models",
    "bridge",
    "knowledge",
}
_PRESET_METADATA_KEYS = {
    "name",
    "description",
    "preset_type",
    "object_type",
    "version",
    "metadata",
}


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(dict(merged[key]), dict(value))
        else:
            merged[key] = value
    return merged


def _resolve_preset_path(
    preset_ref: str,
    base_dir: Path | None,
    role: str,
    path_policy: ConfigPathPolicy | None = None,
) -> Path:
    ref_path = Path(preset_ref).expanduser()
    candidates: list[Path] = []
    if ref_path.is_absolute():
        candidates.append(ref_path)
    else:
        if base_dir is not None:
            candidates.append(base_dir / ref_path)
        candidates.append(Path.cwd() / ref_path)
        repo_root = Path(__file__).resolve().parents[3]
        candidates.append(repo_root / ref_path)
        candidates.append(repo_root / "sim" / "presets" / "objects" / ref_path)
        if ref_path.suffix == "":
            candidates.append(repo_root / "sim" / "presets" / "objects" / ref_path.with_suffix(".yaml"))

    for candidate in candidates:
        if path_policy is None:
            if candidate.is_file():
                return candidate
            continue
        try:
            # Resolve the logical candidate here and perform the one
            # descriptor-bound content read in ``_read_preset``.  A
            # separate retained-file check would authorize one inode and then
            # reopen the visible path for YAML parsing, leaving a replacement
            # window between the two operations.
            return path_policy.resolve_input_file(candidate, purpose=f"{role}.preset")
        except FileNotFoundError:
            continue

    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not resolve {role} preset YAML '{preset_ref}'. Checked: {checked}")


def _load_yaml_mapping(
    path: Path,
    section_name: str,
    *,
    path_policy: ConfigPathPolicy | None = None,
) -> dict[str, Any]:
    return _read_preset(path, section_name, path_policy, {})


class _NonPlainPreset(Exception):
    """Reparse YAML-specific types instead of approximating their copy semantics."""


def _copy_preset(value: Any, memo: dict[int, Any]) -> Any:
    """Copy plain YAML containers once per object, retaining aliases within it."""
    kind = type(value)
    if kind is str or kind is float or kind is int or kind is bool or value is None:
        return value
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        mapping: dict[str, Any] = {}
        memo[identity] = mapping
        for key, item in value.items():
            if type(key) is not str:
                raise _NonPlainPreset
            mapping[key] = _copy_preset(item, memo)
        return mapping
    if kind is list:
        items: list[Any] = []
        memo[identity] = items
        for item in value:
            items.append(_copy_preset(item, memo))
        return items
    raise _NonPlainPreset


def _read_preset(
    path: Path,
    section_name: str,
    path_policy: ConfigPathPolicy | None,
    previous: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if path_policy is None:
        text = path.read_text(encoding="utf-8")
    else:
        _logical, text = path_policy.read_input_text(
            path,
            purpose=section_name,
            max_bytes=2_000_000,
        )
    # Always authorize and read each reference. Only reuse the most recent
    # successful parse in this object batch, and only for identical text.
    # Merging copies every modified branch, leaving the original parse intact.
    if text in previous:
        try:
            return dict(_copy_preset(previous[text], {}))
        except (_NonPlainPreset, RecursionError):
            # The original parser handles special YAML types and deep inputs.
            pass
    previous.clear()
    raw = _load_unique_yaml(text) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{section_name} YAML root must be a mapping/object.")
    previous[text] = raw
    return dict(raw)


def _agent_fragment_from_preset(preset: dict[str, Any], role: str, preset_path: Path) -> dict[str, Any]:
    if "specs" in preset:
        fragment = {k: v for k, v in preset.items() if k not in _PRESET_METADATA_KEYS}
        fragment["specs"] = dict(fragment.get("specs", {}) or {})
        return fragment

    if any(k in preset for k in _AGENT_FRAGMENT_KEYS - {"specs"}):
        return {k: v for k, v in preset.items() if k not in _PRESET_METADATA_KEYS}

    specs = {k: v for k, v in preset.items() if k not in _PRESET_METADATA_KEYS}
    if not specs:
        raise ValueError(f"{role} preset YAML '{preset_path}' does not define specs.")
    return {"specs": specs}


def _resolve_agent_preset(
    value: Any,
    role: str,
    base_dir: Path | None,
    path_policy: ConfigPathPolicy | None = None,
) -> dict[str, Any]:
    return _resolve_one_preset(value, role, base_dir, path_policy, {})


def _resolve_one_preset(
    value: Any,
    role: str,
    base_dir: Path | None,
    path_policy: ConfigPathPolicy | None,
    previous: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    d = _as_dict(value, role)
    preset_ref = next((d.get(key) for key in _AGENT_PRESET_KEYS if d.get(key) is not None), None)
    if preset_ref is None:
        return d
    if not isinstance(preset_ref, str) or not preset_ref.strip():
        raise ValueError(f"{role}.preset must be a non-empty YAML file path.")

    for key in _AGENT_PRESET_KEYS:
        other = d.get(key)
        if other is not None and (not isinstance(other, str) or other.strip() != preset_ref.strip()):
            raise ValueError(f"{role} has conflicting preset references. Use one of preset, preset_yaml or preset_path.")

    preset_path = _resolve_preset_path(
        preset_ref.strip(),
        base_dir=base_dir,
        role=role,
        path_policy=path_policy,
    )
    preset_raw = _read_preset(
        preset_path,
        f"{role} preset",
        path_policy=path_policy,
        previous=previous,
    )
    preset_fragment = _agent_fragment_from_preset(preset_raw, role=role, preset_path=preset_path)
    local_fragment = {k: v for k, v in d.items() if k not in _AGENT_PRESET_KEYS}
    merged = _deep_merge_dicts(preset_fragment, local_fragment)

    local_specs = local_fragment.get("specs")
    merged_specs = merged.get("specs")
    if isinstance(local_specs, dict) and isinstance(merged_specs, dict):
        if "mass_kg" in local_specs and "dry_mass_kg" not in local_specs and "fuel_mass_kg" not in local_specs:
            merged_specs.pop("dry_mass_kg", None)
            merged_specs.pop("fuel_mass_kg", None)

    return merged


def _resolve_agent_presets(
    root: dict[str, Any],
    base_dir: Path | None,
    path_policy: ConfigPathPolicy | None = None,
) -> dict[str, Any]:
    resolved = dict(root)
    objects_raw = resolved.get("objects")
    if isinstance(objects_raw, dict):
        resolved_objects = {}
        previous: dict[str, dict[str, Any]] = {}
        for object_id, object_value in objects_raw.items():
            resolved_objects[object_id] = _resolve_one_preset(
                object_value,
                role=f"objects.{object_id}",
                base_dir=base_dir,
                path_policy=path_policy,
                previous=previous,
            )
        resolved["objects"] = resolved_objects
    return resolved
