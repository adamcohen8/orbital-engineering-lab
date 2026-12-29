"""Native Lambert adapters kept separate from the retained control backend."""

from __future__ import annotations

from typing import Any

import numpy as np


def _extension() -> Any:
    try:
        import oel_rust_orbit

        return oel_rust_orbit
    except ImportError as exc:  # pragma: no cover - depends on optional wheel
        raise RuntimeError(
            "Rust Lambert backend requested but oel_rust_orbit is unavailable; "
            "install the compatible oel_rust_orbit wheel first"
        ) from exc


def _rust_function(name: str) -> Any:
    function = getattr(_extension(), name, None)
    if function is None:
        raise RuntimeError(
            f"Installed oel_rust_orbit wheel does not provide {name}; "
            "install a targeting-enabled wheel"
        )
    return function


def lambert_multi_revolution(
    r1_km: np.ndarray,
    r2_km: np.ndarray,
    time_of_flight_s: float,
    *,
    revolutions: int,
    mu_km3_s2: float,
    short_way: bool,
    tolerance_s: float,
) -> tuple[float, list[tuple[int, np.ndarray]]]:
    """Enumerate native elliptic Lambert branches at a positive winding count."""

    r1 = np.asarray(r1_km, dtype=np.float64).reshape(3)
    r2 = np.asarray(r2_km, dtype=np.float64).reshape(3)
    minimum, rows = _rust_function("targeting_multi_lambert")(
        r1.tolist(), r2.tolist(), float(time_of_flight_s), int(revolutions),
        float(mu_km3_s2), bool(short_way), float(tolerance_s),
    )
    branches = [(int(label), np.asarray(values, dtype=np.float64)) for label, values in rows]
    return float(minimum), branches
