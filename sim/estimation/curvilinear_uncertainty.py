"""Local curved-orbit forecast errors in OEL's rotating RIC convention."""

from __future__ import annotations

import numpy as np

from sim.estimation.covariance import validate_covariance
from sim.estimation.forecast_verification import _rtn_matrix
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_to_curv


def _state(value):
    state = np.asarray(value, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("expected a finite Cartesian six-state")
    return state


def curvilinear_forecast_error(estimate, reference, covariance):
    """Return estimate-minus-reference error and its local covariance.

    The forecast is the RIC chief. Use simultaneous inertial states in km
    and km/s and the full covariance of the Cartesian difference. The error
    uses the exact OEL curvilinear coordinate map. The covariance uses its
    tangent at zero separation, where the rectangular-to-curvilinear
    Jacobian is the identity. Rates include the fixed-plane RIC rotation.
    The map is local to the forward hemisphere. It cannot represent wrapping
    phase uncertainty or multi-revolution ambiguities.
    """
    chief, other = _state(estimate), _state(reference)
    basis = _rtn_matrix(chief)
    radius = np.linalg.norm(chief[:3])
    if basis[0] @ other[:3] <= 0:
        raise ValueError("reference must lie in the forecast's forward hemisphere")
    cartesian = validate_covariance(covariance, 6)
    try:
        factor = np.linalg.cholesky(cartesian)
    except np.linalg.LinAlgError as exc:
        raise ValueError("curvilinear scoring requires positive definite covariance") from exc
    rate = (basis[1] @ chief[3:]) / radius
    jacobian = np.kron(np.eye(2), basis)
    jacobian[3][:3] = rate * basis[1]
    jacobian[4][:3] = -rate * basis[0]
    rotated_factor = jacobian @ factor
    projected = rotated_factor @ rotated_factor.T
    if 3 * np.sqrt(np.max(np.diag(projected)[:3])) >= radius:
        raise ValueError("uncertainty exceeds the local curvilinear chart")
    difference = eci_relative_to_ric_rect(other, chief, numeric_backend="python")
    return -ric_rect_to_curv(difference, radius), projected
