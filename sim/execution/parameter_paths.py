from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from sim.config.campaign_file_paths import is_campaign_input_file_path, is_file_location_path


@lru_cache(maxsize=1024)
def _path_parts(path: str) -> tuple[str, ...]:
    """Cache the immutable tokenization shared by campaign path operations."""
    return tuple(path.split("."))


def _reject_path_parameter(path: str, *, allow_input_file: bool = False, value: Any = None) -> None:
    if is_file_location_path(path):
        if allow_input_file and is_campaign_input_file_path(path):
            if value is None:
                return
            if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_file():
                raise ValueError(f"Monte Carlo bundle input '{path}' must name an existing absolute file or null.")
            return
        raise ValueError(
            f"Parameter path '{path}' targets a filesystem location. "
            "Only allowlisted Monte Carlo bundle inputs may change file paths."
        )


def deep_set(root: dict[str, Any], path: str, value: Any) -> None:
    parts = _path_parts(path)
    cur: Any = root
    for i, tok in enumerate(parts):
        last = i == len(parts) - 1
        if "[" in tok and tok.endswith("]"):
            key, idx_txt = tok[:-1].split("[", 1)
            idx = int(idx_txt)
            if key:
                cur = cur[key]
            if not isinstance(cur, list):
                raise TypeError(f"'{tok}' is not a list segment in path '{path}'.")
            if last:
                if idx < 0 or idx >= len(cur):
                    raise KeyError(f"List index {idx} is out of range in parameter path '{path}'.")
                cur[idx] = value
                return
            if idx < 0 or idx >= len(cur):
                raise KeyError(f"List index {idx} is out of range in parameter path '{path}'.")
            cur = cur[idx]
            continue
        if last:
            if not isinstance(cur, dict):
                raise TypeError(f"Cannot set '{tok}' on non-mapping segment in parameter path '{path}'.")
            if tok not in cur:
                raise KeyError(f"Parameter path '{path}' does not exist in the base config.")
            cur[tok] = value
            return
        cur = cur[tok]


def path_exists(root: dict[str, Any], path: str) -> bool:
    cur: Any = root
    try:
        for tok in _path_parts(path):
            if "[" in tok and tok.endswith("]"):
                key, idx_txt = tok[:-1].split("[", 1)
                idx = int(idx_txt)
                if key:
                    if not isinstance(cur, dict) or key not in cur:
                        return False
                    cur = cur[key]
                if not isinstance(cur, list) or idx < 0 or idx >= len(cur):
                    return False
                cur = cur[idx]
                continue
            if not isinstance(cur, dict) or tok not in cur:
                return False
            cur = cur[tok]
    except (TypeError, ValueError):
        return False
    return True


def object_synced_parameter_paths(root: dict[str, Any], path: str) -> list[str]:
    """Return config paths that should be kept consistent for object aliases."""
    paths = [path]
    objects = root.get("objects")
    if not isinstance(objects, dict):
        return paths

    parts = _path_parts(path)
    if len(parts) >= 3 and parts[0] == "objects" and parts[1] in objects:
        alias = ".".join([parts[1], *parts[2:]])
        paths = [path]
        if path_exists(root, alias):
            paths.append(alias)
        return _dedupe(paths)

    if len(parts) >= 2 and "[" not in parts[0] and parts[0] in objects:
        canonical = ".".join(["objects", *parts])
        paths = [canonical]
        if path_exists(root, path):
            paths.append(path)
    return _dedupe(paths)


def set_parameter_path_value(root: dict[str, Any], path: str, value: Any, *, allow_input_file: bool = False) -> None:
    _reject_path_parameter(path, allow_input_file=allow_input_file, value=value)
    synced_paths = object_synced_parameter_paths(root, path)
    existing_paths = [synced_path for synced_path in synced_paths if path_exists(root, synced_path)]
    if not existing_paths:
        raise KeyError(f"Parameter path '{path}' does not exist in the base config.")
    for synced_path in existing_paths:
        deep_set(root, synced_path, value)


def validate_parameter_path_exists(
    root: dict[str, Any], path: str, *, allow_input_file: bool = False
) -> tuple[str, ...]:
    """Validate one campaign path without mutating the base config."""

    _reject_path_parameter(path, allow_input_file=allow_input_file)
    synced_paths = object_synced_parameter_paths(root, path)
    existing_paths = tuple(synced_path for synced_path in synced_paths if path_exists(root, synced_path))
    if not existing_paths:
        raise KeyError(f"Parameter path '{path}' does not exist in the base config.")
    return existing_paths


def _claim_components(path: str) -> tuple[str | int, ...]:
    """Normalize list indices the same way as deep_set, including a.[0]."""
    components: list[str | int] = []
    for token in _path_parts(path):
        if "[" in token and token.endswith("]"):
            key, index = token[:-1].split("[", 1)
            if key:
                components.append(key)
            components.append(int(index))
        else:
            components.append(token)
    return tuple(components)


def validate_parameter_path_claims(root: dict[str, Any], claims: list[tuple[str, str, bool]]) -> None:
    """Reject aliases and overlapping writes that invalidate recorded draws."""

    claimed: dict[tuple[str | int, ...], tuple[str, str]] = {}
    ancestors: dict[tuple[str | int, ...], tuple[str, str]] = {}
    for owner, path, allow_input_file in claims:
        for resolved in validate_parameter_path_exists(root, path, allow_input_file=allow_input_file):
            field = _claim_components(resolved)
            previous = claimed.get(field) or ancestors.get(field)
            for length in range(1, len(field)):
                prefix = field[:length]
                previous = previous or claimed.get(prefix)
                ancestors.setdefault(prefix, (owner, path))
            if previous is not None:
                previous_owner, previous_path = previous
                relation = "resolve to the same field" if field in claimed else "overlap"
                raise ValueError(
                    "Monte Carlo parameter paths must assign distinct fields; "
                    f"{previous_owner} path '{previous_path}' and {owner} path '{path}' {relation}."
                )
            claimed[field] = (owner, path)


def _dedupe(paths: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out
