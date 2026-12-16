"""Adapters from the validated planetary atmosphere resource to ONP callbacks."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .atmosphere import PreparedAtmosphere


def prepared_atmosphere_callbacks(
    prepared: PreparedAtmosphere,
    *,
    central_body_position_at: Callable[[float], Sequence[float]] | None = None,
    body_to_inertial_at: Callable[[float], Sequence[Sequence[float]]] | None = None,
) -> tuple[Callable[[float, np.ndarray], float], Callable[[float, np.ndarray], np.ndarray]]:
    """Return state-dependent ``density_at`` and ``wind_body_at`` callbacks.

    ``PreparedAtmosphere.sample`` owns altitude datum, interpolation and
    out-of-domain policy.  This adapter only converts an inertial J2000
    position in km to the atmosphere resource's body-fixed position.  A
    missing rotation is valid for a body-centered, body-fixed resource whose
    frame is already aligned with J2000.  Callers using a rotating body must
    provide the same body-to-inertial rotation used by the force model.
    """

    if not isinstance(prepared, PreparedAtmosphere):
        raise TypeError("prepared must be a PreparedAtmosphere")

    def body_position(t_s: float, state: np.ndarray) -> np.ndarray:
        center = (
            np.zeros(3) if central_body_position_at is None else np.asarray(central_body_position_at(t_s), dtype=float)
        )
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("central_body_position_at must return a finite three-vector")
        position = np.asarray(state, dtype=float)[:3] - center
        if body_to_inertial_at is None:
            return position
        rotation = np.asarray(body_to_inertial_at(t_s), dtype=float)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("body_to_inertial_at must return a finite 3x3 matrix")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-10, rtol=0.0):
            raise ValueError("body_to_inertial_at must return an orthonormal rotation")
        if np.linalg.det(rotation) <= 0.0:
            raise ValueError("body_to_inertial_at must return a proper rotation")
        return rotation.T @ position

    def sample(t_s: float, state: np.ndarray):
        return prepared.sample(body_position(float(t_s), state), t_s=float(t_s))

    def density_at(t_s: float, state: np.ndarray) -> float:
        return float(sample(t_s, state).density_kg_m3)

    def wind_body_at(t_s: float, state: np.ndarray) -> np.ndarray:
        return np.asarray(sample(t_s, state).wind_body_m_s, dtype=float)

    return density_at, wind_body_at


__all__ = ["prepared_atmosphere_callbacks"]
