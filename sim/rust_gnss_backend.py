"""Strict Rust adapters for prepared dual-frequency GNSS arithmetic."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from sim.rust_orbit_backend import _extension


def _values(value: Iterable[float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.dtype("<f8")).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return np.ascontiguousarray(result)


def _native(name: str):
    function = getattr(_extension(), name, None)
    if function is None:
        raise RuntimeError(f"Rust GNSS backend requires an orbit wheel with {name}")
    return function


def _scalar_values(value, name):
    # The scalar binding expects a flat list. Reuse that list for the small
    # finite check rather than allocating three temporary NumPy masks per row.
    if type(value) is np.ndarray and value.dtype.type is np.float64 and value.size <= 4:
        items = value.tolist() if value.ndim == 1 else value.ravel().tolist()
        if not all(map(math.isfinite, items)):
            raise ValueError(f"{name} must contain finite values")
        return items
    return _values(value, name).tolist()


def ionosphere_free(values, covariance, weights) -> tuple[float, float]:
    """Apply one dual-frequency combination in the Rust measurement owner."""

    result = _native("gnss_ionosphere_free")(
        _scalar_values(values, "values"),
        _scalar_values(covariance, "covariance"),
        _scalar_values(weights, "weights"),
    )
    return float(result[0]), float(result[1])


def ionosphere_free_batch(values, covariance, weights) -> np.ndarray:
    values = _values(values, "values")
    covariance = _values(covariance, "covariance")
    weights = _values(weights, "weights")
    if values.size % 2 or covariance.size != (values.size // 2) * 4 or weights.size != 2:
        raise ValueError("GNSS batch dimensions do not match")
    raw = _native("gnss_ionosphere_free_batch_bytes")(
        values.tobytes(), covariance.tobytes(), weights.tobytes(), values.size // 2
    )
    return np.frombuffer(raw, dtype="<f8").copy().reshape(-1, 2)
