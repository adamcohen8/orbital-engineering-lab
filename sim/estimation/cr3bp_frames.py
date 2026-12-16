"""Fixed-system CR3BP coordinate changes for orbit estimates and sensitivities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.dynamics.orbit.cr3bp import EARTH_MOON_CR3BP, CR3BPSystem
from sim.dynamics.orbit.cr3bp_research import transform_cr3bp_state
from sim.estimation.covariance import validate_covariance


@dataclass(frozen=True, kw_only=True)
class CR3BPFrameTransform:
    """One ideal CR3BP system with known orientation, origins and times.

    Each Cartesian block contains xyz in km followed by coordinate derivatives
    in km/s. Inertial means the nonrotating model axes, without J2000 alignment.
    """

    source_axes: str = "rotating"
    target_axes: str = "inertial"
    source_origin: str = "barycenter"
    target_origin: str = "barycenter"
    reference_time_s: float = 0.0
    reference_angle_rad: float = 0.0
    system: CR3BPSystem = EARTH_MOON_CR3BP

    def __post_init__(self) -> None:
        if not isinstance(self.system, CR3BPSystem):
            raise ValueError("system must be a CR3BPSystem")
        for field in ("reference_time_s", "reference_angle_rad"):
            object.__setattr__(self, field, _scalar(getattr(self, field)))
        # Validate origins, axes and constants with the same owner as propagation.
        self._map(np.zeros(6), self.reference_time_s)

    def _map(self, states: np.ndarray, time_s: float, *, linear: bool = False) -> np.ndarray:
        result = transform_cr3bp_state(
            states,
            _scalar(time_s),
            source_axes=self.source_axes,
            target_axes=self.target_axes,
            source_origin="barycenter" if linear else self.source_origin,
            target_origin="barycenter" if linear else self.target_origin,
            reference_time_s=self.reference_time_s,
            reference_angle_rad=self.reference_angle_rad,
            system=self.system,
        )
        if not np.isfinite(result).all():
            raise ValueError("Non-finite transformed CR3BP state")
        return result

    def jacobian(self, time_s: float) -> np.ndarray:
        """Exact fixed-epoch 6x6 derivative, including velocity transport."""
        if self.source_axes == self.target_axes:
            _scalar(time_s)
            return np.eye(6)
        # The map is affine. Transform basis vectors with the translation
        # removed, avoiding subtraction of nearly equal lunar-scale positions.
        return self._map(np.eye(6), time_s, linear=True).T

    def transform_estimate(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        time_s: float,
        *,
        cartesian_starts: tuple[int, ...] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform one state or explicit Cartesian blocks of a joint estimate.

        Unselected coordinates must be frame-independent parameters. Their
        cross-covariances with each selected spacecraft are transformed too.
        """
        x = np.asarray(state, dtype=float)
        if x.ndim != 1 or x.size < 6 or not np.isfinite(x).all():
            raise ValueError("Expected a finite state vector with at least six components")
        if cartesian_starts is None:
            if x.size != 6:
                raise ValueError("Specify cartesian_starts for a joint or augmented state")
            cartesian_starts = (0,)
        if not isinstance(cartesian_starts, tuple) or not cartesian_starts:
            raise ValueError("cartesian_starts must be a nonempty tuple of block offsets")
        used = np.zeros(x.size, dtype=bool)
        for start in cartesian_starts:
            if type(start) is not int or not 0 <= start <= x.size - 6 or used[start : start + 6].any():
                raise ValueError("Cartesian blocks must be disjoint and inside the state vector")
            used[start : start + 6] = True

        p = validate_covariance(covariance, x.size)
        if self.source_axes == self.target_axes and self.source_origin == self.target_origin:
            _scalar(time_s)
            return x.copy(), p.copy()
        rows = np.flatnonzero(used).reshape(-1, 6)
        transformed = x.copy()
        transformed[rows] = self._map(x[rows], time_s)
        if self.source_axes == self.target_axes:
            return transformed, p.copy()
        j = self.jacobian(time_s)
        # Apply the block diagonal Jacobian on both sides, including joint
        # terms, without materializing a dense augmented transition matrix.
        out = p.copy()
        out[rows, :] = j @ out[rows, :]
        out[:, rows] = out[:, rows] @ j.T
        out = 0.5 * out + 0.5 * out.T
        return transformed, validate_covariance(out, x.size)

    def transform_stm(self, stm: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
        """Express a single-spacecraft state transition in the target frame."""
        phi = np.asarray(stm, dtype=float)
        if phi.shape != (6, 6) or not np.isfinite(phi).all():
            raise ValueError("Expected a finite 6x6 Cartesian state transition matrix")
        initial = self.jacobian(start_s)
        final = self.jacobian(end_s)
        result = np.linalg.solve(initial.T, (final @ phi).T).T
        if not np.isfinite(result).all():
            raise ValueError("Non-finite transformed transition matrix")
        return result


def _scalar(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer)):
        raise ValueError("Times and reference angle must be finite scalars")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Times and reference angle must be finite scalars")
    return result
