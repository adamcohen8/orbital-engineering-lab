"""Bindings for Rust-owned sequential OD algebra."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module

import numpy as np


@lru_cache(maxsize=1)
def _extension():
    try:
        return import_module("oel_rust_orbit")
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Rust sequential backend requested but oel_rust_orbit is unavailable"
        ) from exc


def process_noise(model: str, spectral_density, dt_s: float) -> np.ndarray:
    """Build one six-state process covariance in the native units."""

    normalized = str(model).strip().lower()
    code = {"white_acceleration": 0, "state_random_walk": 1}.get(normalized)
    if code is None:
        raise ValueError("process-noise model must be white_acceleration or state_random_walk")
    values = np.ascontiguousarray(np.asarray(spectral_density, dtype="<f8").reshape(-1))
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("process-noise spectral density must be finite and nonnegative")
    function = getattr(_extension(), "sequential_process_noise_bytes", None)
    if function is None or getattr(_extension(), "SEQUENTIAL_PROCESS_NOISE_VERSION", None) != 1:
        raise RuntimeError(
            "installed oel_rust_orbit wheel does not provide sequential process-noise support"
        )
    raw = function(code, values.tobytes(), float(dt_s))
    return np.frombuffer(raw, dtype="<f8").copy().reshape(6, 6)


def masked_ekf_update(
    state,
    covariance,
    innovation,
    measurement_matrix,
    measurement_covariance,
    update_mask,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Apply a native Joseph update with a row-wise Schmidt state mask."""

    x = np.ascontiguousarray(np.asarray(state, dtype="<f8").reshape(-1))
    p = np.ascontiguousarray(np.asarray(covariance, dtype="<f8"))
    y = np.ascontiguousarray(np.asarray(innovation, dtype="<f8").reshape(-1))
    h = np.ascontiguousarray(np.asarray(measurement_matrix, dtype="<f8"))
    r = np.ascontiguousarray(np.asarray(measurement_covariance, dtype="<f8"))
    if p.shape != (x.size, x.size):
        raise ValueError("covariance must be square and match state dimension")
    if h.shape != (y.size, x.size):
        raise ValueError("measurement_matrix must have shape (measurement_dimension, state_dimension)")
    if r.shape != (y.size, y.size):
        raise ValueError("measurement_covariance must be square and match measurement dimension")
    if any(np.any(~np.isfinite(value)) for value in (x, p, y, h, r)):
        raise ValueError("masked EKF inputs must contain only finite values")
    raw_mask = np.asarray(update_mask)
    if raw_mask.ndim != 1 or raw_mask.size != x.size:
        raise ValueError("update_mask must contain one binary value per state")
    if raw_mask.dtype.kind == "b":
        mask = raw_mask.astype(np.uint8, copy=False)
    elif raw_mask.dtype.kind in {"i", "u", "f"}:
        if raw_mask.dtype.kind == "f" and not np.isfinite(raw_mask).all():
            raise ValueError("update_mask must contain one binary value per state")
        if np.any((raw_mask != 0) & (raw_mask != 1)):
            raise ValueError("update_mask must contain one binary value per state")
        mask = raw_mask.astype(np.uint8, copy=False)
    else:
        raise ValueError("update_mask must contain one binary value per state")
    function = getattr(_extension(), "sequential_masked_ekf_update_bytes", None)
    if function is None or getattr(_extension(), "SEQUENTIAL_MASKED_EKF_UPDATE_VERSION", None) != 1:
        raise RuntimeError(
            "installed oel_rust_orbit wheel does not provide masked Schmidt EKF support"
        )
    raw = function(
        x.tobytes(),
        p.tobytes(),
        y.tobytes(),
        h.tobytes(),
        r.tobytes(),
        np.ascontiguousarray(mask).tobytes(),
    )
    return (
        np.frombuffer(raw[0], dtype="<f8").copy().reshape(x.shape),
        np.frombuffer(raw[1], dtype="<f8").copy().reshape(p.shape),
        np.frombuffer(raw[2], dtype="<f8").copy().reshape(y.shape),
        np.frombuffer(raw[3], dtype="<f8").copy().reshape(r.shape),
        float(raw[4]),
    )
