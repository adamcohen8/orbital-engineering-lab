"""Shared strict selection of the native and reference numeric implementations."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np


def validate_binary_mask(
    values: Any,
    *,
    name: str,
    expected_ndim: int,
    shape_description: str,
) -> np.ndarray:
    """Validate a boolean or 0/1 numeric mask without copying boolean inputs."""

    raw = np.asarray(values)
    if raw.ndim != expected_ndim:
        raise ValueError(f"{name} must have shape {shape_description}.")
    if raw.dtype.kind == "b":
        return raw
    if raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"{name} must contain only boolean or 0/1 numeric values.")
    if raw.dtype.kind == "f" and not np.all(np.isfinite(raw)):
        raise ValueError(
            f"{name} must contain only finite boolean or 0/1 numeric values."
        )
    if np.any((raw != 0) & (raw != 1)):
        raise ValueError(f"{name} must contain only boolean or 0/1 numeric values.")
    return raw.astype(bool, copy=False)


def normalize_numeric_backend(value: Any, *, field_name: str = "numeric_backend", error_message: str | None = None) -> str:
    message = error_message or f"{field_name} must be python or rust."
    if value is None:
        return "rust"
    if not isinstance(value, str):
        raise ValueError(message)
    backend = value.strip().lower()
    if backend not in {"python", "rust"}:
        raise ValueError(message)
    return backend


class _ImplicitRust(str):
    """Preserve the public string default while distinguishing an omitted argument."""


DEFAULT_RUST = _ImplicitRust("rust")


def normalize_ogp_fit_backend(value: Any) -> str:
    from sim.numeric_capabilities import OGP_FIT_BACKENDS

    if value is None:
        return "rust"
    backend = value.strip().lower() if isinstance(value, str) else ""
    if backend not in OGP_FIT_BACKENDS:
        raise ValueError("propagation_backend must be scalar_reference, accelerated, python or rust.")
    return "scalar_reference" if backend == "python" else backend


def orbit_binary_identity() -> dict[str, str]:
    """Use the loaded binary, including the compiled child of a package wheel."""
    from sim.rust_orbit_backend import native_extension_path
    return dict(_binary_identity(native_extension_path(), "oel-rust-orbit"))


@lru_cache(maxsize=8)
def _binary_identity(path, distribution):
    import hashlib
    from importlib.metadata import version
    return {"distribution": distribution, "version": version(distribution),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def stage_receipt(stage, requested, normalized, observed, *, binding=None, fallback=None, binary=None):
    """Aggregate at a result boundary. Never infer a native call from installation."""
    if requested is DEFAULT_RUST:
        requested = None
    paths = sorted(set(filter(None, observed)))
    if not paths:
        kind = "unknown"
    elif any(path.startswith("rust") and "callback" in path for path in paths) and all(
        path.startswith("rust") for path in paths
    ):
        kind = "mixed"
    elif all(path.startswith("rust") or path == "ogp_rust" for path in paths):
        kind = "rust"
    elif normalized == "accelerated" or normalized == "scalar":
        kind = "legacy_dispatch"
    elif normalized in {"template", "plugin", "orchestration"}:
        kind = normalized
    else:
        kind = "reference"
    if normalized in {"python", "scalar_reference"} and any(
        path.startswith("rust") or path == "ogp_rust" for path in paths
    ):
        raise ValueError(f"{stage}: reference selection contradicts observed paths {paths}")
    if normalized == "rust" and kind not in {"unknown", "rust", "mixed"}:
        raise ValueError(f"{stage}: strict Rust selection contradicts observed paths {paths}")
    return dict(schema="oel.numeric_stage.v1", stage=stage, requested=requested,
                omitted=requested is None, normalized=normalized, observed=paths,
                kind=kind, binding=binding, binary=binary,
                admission="executed" if paths else "unknown", fallback=fallback)
