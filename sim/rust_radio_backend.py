"""Strict Rust adapters for prepared coherent-radio arithmetic."""

from __future__ import annotations

import numpy as np

from sim.rust_orbit_backend import _extension


def doppler_count(metadata, ramps) -> tuple[float, float, float, float]:
    little_endian = np.dtype("<f8")
    metadata = np.asarray(metadata, dtype=little_endian).reshape(-1)
    ramps = np.asarray(ramps, dtype=little_endian).reshape(-1)
    if metadata.shape != (8,) or ramps.size % 4 or not np.isfinite(metadata).all() or not np.isfinite(ramps).all():
        raise ValueError("radio count inputs must be finite with metadata shape (8,)")
    function = getattr(_extension(), "radio_doppler_count_bytes", None)
    if function is None:
        raise RuntimeError("Rust radio backend requires an orbit wheel with radio_doppler_count_bytes")
    raw = function(metadata.tobytes(), ramps.tobytes())
    result = np.frombuffer(raw, dtype="<f8")
    if result.shape != (4,):
        raise RuntimeError("Rust radio backend returned an invalid count shape")
    return tuple(float(value) for value in result)
