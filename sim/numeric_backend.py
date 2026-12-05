"""Shared strict selection of the native and reference numeric implementations."""
from __future__ import annotations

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
