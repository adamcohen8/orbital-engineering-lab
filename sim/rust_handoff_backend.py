"""Rust dispatch for fixed-epoch estimate-handoff transforms.

The interchange layer retains frame, model, digest and continuation policy.
This adapter forwards the repeated six-state affine and covariance algebra to
the primary orbit extension and returns writable NumPy arrays.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Sequence

import numpy as np


@lru_cache(maxsize=1)
def _extension():
    try:
        return import_module("oel_rust_orbit")
    except ImportError as exc:  # pragma: no cover - depends on optional wheel
        raise RuntimeError(
            "Rust handoff backend requested but oel_rust_orbit is unavailable; "
            "install the compatible oel_rust_orbit wheel first"
        ) from exc


def _require(name: str):
    function = getattr(_extension(), name, None)
    if function is None:
        raise RuntimeError(
            f"installed oel_rust_orbit wheel does not provide {name}; "
            "rebuild the wheel with the handoff kernels"
        )
    return function


def _values(value: Sequence[float] | np.ndarray, shape: tuple[int, ...], name: str) -> list[float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and contain only finite values")
    return array.reshape(-1).tolist()


def _optional_matrix(value: Sequence[Sequence[float]] | np.ndarray | None, name: str) -> list[float]:
    if value is None:
        return []
    return _values(value, (6, 6), name)


def jacobian(rotation: Sequence[Sequence[float]] | np.ndarray, rate: Sequence[float] | np.ndarray) -> np.ndarray:
    raw = _require("handoff_jacobian")(
        _values(rotation, (3, 3), "rotation"), _values(rate, (3,), "rotation_rate_rad_s")
    )
    return np.asarray(raw, dtype=np.float64).reshape(6, 6)


def state_map(
    state: Sequence[float] | np.ndarray,
    transform: Sequence[Sequence[float]] | np.ndarray,
    offset: Sequence[float] | np.ndarray,
) -> np.ndarray:
    raw = _require("handoff_state_map")(
        _values(state, (6,), "state"),
        _values(transform, (6, 6), "transform"),
        _values(offset, (6,), "offset"),
    )
    return np.asarray(raw, dtype=np.float64).reshape(6)


def covariance_map(
    covariance: Sequence[Sequence[float]] | np.ndarray,
    transform: Sequence[Sequence[float]] | np.ndarray,
    mapping_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    mapping_cross_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> np.ndarray:
    raw = _require("handoff_covariance_map")(
        _values(covariance, (6, 6), "covariance"),
        _values(transform, (6, 6), "transform"),
        _optional_matrix(mapping_covariance, "mapping_covariance"),
        _optional_matrix(mapping_cross_covariance, "mapping_cross_covariance"),
    )
    return np.asarray(raw, dtype=np.float64).reshape(6, 6)


def transition_map(
    transition: Sequence[Sequence[float]] | np.ndarray,
    start: Sequence[Sequence[float]] | np.ndarray,
    end: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    raw = _require("handoff_transition_map")(
        _values(transition, (6, 6), "transition"),
        _values(start, (6, 6), "start transform"),
        _values(end, (6, 6), "end transform"),
    )
    return np.asarray(raw, dtype=np.float64).reshape(6, 6)


def parameter_cross_map(
    cross: Sequence[Sequence[float]] | np.ndarray,
    transform: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    array = np.asarray(cross, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != 6 or not np.all(np.isfinite(array)):
        raise ValueError("parameter cross-covariance must have shape (6, N) and contain finite values")
    raw = _require("handoff_parameter_cross_map")(
        array.reshape(-1).tolist(), int(array.shape[1]), _values(transform, (6, 6), "transform")
    )
    return np.asarray(raw, dtype=np.float64).reshape(array.shape)


def cross_time_map(
    cross_time: Sequence[Sequence[float]] | np.ndarray,
    transform: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    raw = _require("handoff_cross_time_map")(
        _values(cross_time, (6, 6), "cross_time_covariance"),
        _values(transform, (6, 6), "transform"),
    )
    return np.asarray(raw, dtype=np.float64).reshape(6, 6)


def inverse(
    rotation: Sequence[Sequence[float]] | np.ndarray,
    position: Sequence[float] | np.ndarray,
    velocity: Sequence[float] | np.ndarray,
    rate: Sequence[float] | np.ndarray,
    mapping_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    mapping_cross_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    raw = _require("handoff_inverse")(
        _values(rotation, (3, 3), "rotation"),
        _values(position, (3,), "position_offset_km"),
        _values(velocity, (3,), "velocity_offset_km_s"),
        _values(rate, (3,), "rotation_rate_rad_s"),
        _optional_matrix(mapping_covariance, "mapping_covariance"),
        _optional_matrix(mapping_cross_covariance, "mapping_cross_covariance"),
    )
    inverse_rotation, inverse_position, inverse_velocity, inverse_rate, covariance, cross = raw
    return (
        np.asarray(inverse_rotation, dtype=np.float64).reshape(3, 3),
        np.asarray(inverse_position, dtype=np.float64).reshape(3),
        np.asarray(inverse_velocity, dtype=np.float64).reshape(3),
        np.asarray(inverse_rate, dtype=np.float64).reshape(3),
        None if not covariance else np.asarray(covariance, dtype=np.float64).reshape(6, 6),
        None if not cross else np.asarray(cross, dtype=np.float64).reshape(6, 6),
    )


__all__ = [
    "jacobian",
    "state_map",
    "covariance_map",
    "transition_map",
    "parameter_cross_map",
    "cross_time_map",
    "inverse",
]
