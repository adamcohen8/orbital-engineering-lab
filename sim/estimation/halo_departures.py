"""Near-family departures and open-arc controls for cislunar structure fits.

The periodic-family fit in :mod:`sim.estimation.structure_fits` answers a
deliberately constrained question.  This module provides the companion
diagnostics needed when a vehicle follows a family approximately.  It keeps
the reference trajectory, the transverse departure, and the unrestricted
open-arc control separate.  None of the functions turns a small residual into
an intent or maintenance claim.

All states use OEL's native Cartesian convention of km and km/s.  The
reference and observed arrays are sampled at the same epochs.  The phase
tangent is estimated from the reference trajectory and is projected out
before transverse statistics are reported.  The open-arc control uses the
existing CR3BP propagator through ``periodic_orbits.propagate_states``.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import log, pi
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.covariance import validate_covariance

SCHEMA = "oel.orbint.halo_departure.v1"
OPEN_ARC_SCHEMA = "oel.orbint.open_arc.v1"
_STATE_DIM = 6


def _finite_array(value: Any, *, shape: tuple[int, ...] | None = None, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if result.ndim == 0 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numerical values")
    return result.copy()


def _states(value: Any, name: str) -> np.ndarray:
    result = _finite_array(value, name=name)
    if result.ndim != 2 or result.shape[1] != _STATE_DIM:
        raise ValueError(f"{name} must have shape (N, 6)")
    return result


def _times(value: Any, *, name: str = "times_s") -> np.ndarray:
    result = _finite_array(value, name=name)
    if result.ndim != 1 or result.size < 3 or np.any(np.diff(result) <= 0):
        raise ValueError(f"{name} must contain at least three strictly increasing epochs")
    if result[0] < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _covariances(value: Any, count: int, *, name: str = "covariances") -> np.ndarray:
    result = _finite_array(value, name=name)
    if result.shape != (count, _STATE_DIM, _STATE_DIM):
        raise ValueError(f"{name} must have shape ({count}, 6, 6)")
    for index, matrix in enumerate(result):
        validate_covariance(matrix, _STATE_DIM, name=f"{name}[{index}]")
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name}[{index}] must be positive definite") from exc
    return result


def _validate_arc(
    times_s: Any, reference_states: Any, observed_states: Any, covariances: Any | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    times = _times(times_s)
    reference = _states(reference_states, "reference_states")
    observed = _states(observed_states, "observed_states")
    expected = (len(times), _STATE_DIM)
    if reference.shape != expected or observed.shape != expected:
        raise ValueError("times, reference and observed rows must have equal shape (N, 6)")
    covariance = None if covariances is None else _covariances(covariances, len(times))
    return times, reference, observed, covariance


def _frame(state: np.ndarray) -> np.ndarray:
    """Return radial, along-track and cross-track unit vectors for one state."""

    position, velocity = state[:3], state[3:]
    radius = float(np.linalg.norm(position))
    if radius <= 0.0:
        raise ValueError("A local frame requires a nonzero reference position")
    radial = position / radius
    normal = np.cross(position, velocity)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1.0e-14:
        raise ValueError("A local frame requires non-collinear position and velocity")
    cross_track = normal / normal_norm
    along_track = np.cross(cross_track, radial)
    return np.stack((radial, along_track, cross_track))


def _tangent(times: np.ndarray, states: np.ndarray, index: int) -> np.ndarray:
    if index == 0:
        return (states[1] - states[0]) / (times[1] - times[0])
    if index == len(times) - 1:
        return (states[-1] - states[-2]) / (times[-1] - times[-2])
    return (states[index + 1] - states[index - 1]) / (times[index + 1] - times[index - 1])


def _normal_log_score(residual: np.ndarray, covariance: np.ndarray) -> tuple[float, float, float]:
    """Return log score, NIS and upper-tail probability for one joint block."""

    covariance = 0.5 * (covariance + covariance.T)
    try:
        chol = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("comparison covariance must be positive definite") from exc
    whitened = np.linalg.solve(chol, residual)
    nis = float(whitened @ whitened)
    logdet = 2.0 * float(np.log(np.diag(chol)).sum())
    dimension = len(residual)
    log_score = -0.5 * (nis + logdet + dimension * log(2.0 * pi))
    return log_score, nis, float(chi2.sf(nis, dimension))


def transverse_departures(
    times_s: Any,
    reference_states: Any,
    observed_states: Any,
    *,
    covariances: Any | None = None,
) -> dict[str, Any]:
    """Resolve observed-minus-reference error into phase and transverse parts.

    The phase coefficient is the least-squares projection onto the local
    reference tangent.  Position and velocity components are also reported in
    a radial/along-track/cross-track basis.  The projection is descriptive and
    does not refit the reference family or imply a causal maneuver.
    """

    times, reference, observed, covariance = _validate_arc(times_s, reference_states, observed_states, covariances)
    errors = observed - reference
    phases: list[float] = []
    transverse: list[list[float]] = []
    rtn_position: list[list[float]] = []
    rtn_velocity: list[list[float]] = []
    tangent_norms: list[float] = []
    projected: list[list[float]] = []
    for index, (ref, error) in enumerate(zip(reference, errors, strict=True)):
        basis = _frame(ref)
        tangent = _tangent(times, reference, index)
        norm = float(tangent @ tangent)
        if norm <= 1.0e-24:
            raise ValueError("Reference phase tangent is unobservable")
        coefficient = float(error @ tangent / norm)
        along_phase = coefficient * tangent
        residual = error - along_phase
        phases.append(coefficient)
        tangent_norms.append(float(np.sqrt(norm)))
        projected.append(along_phase.tolist())
        transverse.append(residual.tolist())
        rtn_position.append((basis @ error[:3]).tolist())
        rtn_velocity.append((basis @ error[3:]).tolist())
    transverse_array = np.asarray(transverse)
    phase_array = np.asarray(phases)
    output: dict[str, Any] = {
        "schema": SCHEMA,
        "times_s": times.tolist(),
        "position_units": "km",
        "velocity_units": "km/s",
        "phase_shift_s": phase_array.tolist(),
        "phase_shift_rms_s": float(np.sqrt(np.mean(phase_array**2))),
        "transverse_error_km_km_s": transverse_array.tolist(),
        "transverse_position_rms_km": float(np.sqrt(np.mean(transverse_array[:, :3] ** 2))),
        "transverse_velocity_rms_km_s": float(np.sqrt(np.mean(transverse_array[:, 3:] ** 2))),
        "rtn_position_error_km": rtn_position,
        "rtn_velocity_error_km_s": rtn_velocity,
        "phase_tangent_norm_km_s": tangent_norms,
        "phase_projection_km_km_s": projected,
        "samples": len(times),
        "covariance_supplied": covariance is not None,
        "intent_established": False,
        "limitations": "Local tangent projection is descriptive and conditional on the supplied reference trajectory.",
    }
    if covariance is not None:
        nis = []
        for error, matrix in zip(errors, covariance, strict=True):
            _score, value, _tail = _normal_log_score(error, matrix)
            nis.append(value)
        output["state_nis"] = nis
        output["state_nis_mean"] = float(np.mean(nis))
    output["sha256"] = canonical_digest(output)
    return output


def _near_basis(times: np.ndarray, reference: np.ndarray, index: int) -> np.ndarray:
    """Build a five-column near-family basis in Cartesian state coordinates."""

    basis = _frame(reference[index])
    tangent = _tangent(times, reference, index)
    # Position and velocity transverse columns are independent physical
    # departures.  The phase tangent is retained as one nuisance column.
    columns = [tangent]
    for axis in (basis[0], basis[2]):
        columns.append(np.r_[axis, np.zeros(3)])
    for axis in (basis[0], basis[2]):
        columns.append(np.r_[np.zeros(3), axis])
    matrix = np.column_stack(columns)
    if np.linalg.matrix_rank(matrix, tol=1.0e-12) < matrix.shape[1]:
        raise ValueError("Near-family transverse basis is rank deficient")
    return matrix


def fit_near_family(
    times_s: Any,
    reference_states: Any,
    observed_states: Any,
    *,
    covariances: Any | None = None,
    max_position_departure_km: float = 500.0,
    max_velocity_departure_km_s: float = 0.05,
) -> dict[str, Any]:
    """Fit bounded transverse departures to a supplied periodic reference.

    A single phase nuisance and four transverse amplitudes are fitted across
    the complete arc.  The amplitude bounds are part of the result and a
    bound hit remains visible.  Predictions are the supplied reference plus
    the fitted local departure columns at each epoch.  This is intentionally a
    local diagnostic rather than an unrestricted alternative initial state.
    """

    times, reference, observed, covariance = _validate_arc(times_s, reference_states, observed_states, covariances)
    max_position = float(max_position_departure_km)
    max_velocity = float(max_velocity_departure_km_s)
    if not np.isfinite(max_position) or max_position <= 0:
        raise ValueError("max_position_departure_km must be positive and finite")
    if not np.isfinite(max_velocity) or max_velocity <= 0:
        raise ValueError("max_velocity_departure_km_s must be positive and finite")
    blocks = [_near_basis(times, reference, i) for i in range(len(times))]
    design = np.vstack(blocks)
    residual = (observed - reference).reshape(-1)
    if covariance is None:
        whitening = np.eye(len(residual))
    else:
        joint = np.zeros((len(residual), len(residual)))
        for index, matrix in enumerate(covariance):
            start = index * _STATE_DIM
            joint[start : start + _STATE_DIM, start : start + _STATE_DIM] = matrix
        whitening = np.linalg.inv(np.linalg.cholesky(joint))
    weighted_design = whitening @ design
    weighted_residual = whitening @ residual
    lower = np.array([-np.inf, -max_position, -max_position, -max_velocity, -max_velocity])
    upper = np.array([np.inf, max_position, max_position, max_velocity, max_velocity])
    solution = least_squares(
        lambda parameters: weighted_design @ parameters - weighted_residual,
        np.zeros(5),
        bounds=(lower, upper),
        xtol=1.0e-13,
        ftol=1.0e-13,
        gtol=1.0e-13,
        max_nfev=200,
    )
    if not solution.success:
        raise ValueError("Near-family departure solve did not converge")
    parameters = solution.x
    predictions = reference + (design @ parameters).reshape(-1, _STATE_DIM)
    residuals = observed - predictions
    if covariance is None:
        nis = float(residuals.reshape(-1) @ residuals.reshape(-1))
    else:
        nis = float((whitening @ residuals.reshape(-1)) @ (whitening @ residuals.reshape(-1)))
    rank = int(np.linalg.matrix_rank(weighted_design, tol=1.0e-11))
    bound_hit = [
        bool(np.isclose(abs(parameters[i]), upper[i], rtol=0.0, atol=1.0e-9)) if np.isfinite(upper[i]) else False
        for i in range(len(parameters))
    ]
    result = {
        "schema": SCHEMA,
        "status": "fitted" if rank == design.shape[1] else "rank_deficient",
        "times_s": times.tolist(),
        "parameters": {
            "phase_shift_s": float(parameters[0]),
            "radial_position_km": float(parameters[1]),
            "cross_track_position_km": float(parameters[2]),
            "radial_velocity_km_s": float(parameters[3]),
            "cross_track_velocity_km_s": float(parameters[4]),
        },
        "parameter_order": [
            "phase_shift_s",
            "radial_position_km",
            "cross_track_position_km",
            "radial_velocity_km_s",
            "cross_track_velocity_km_s",
        ],
        "bounds": {
            "position_km": max_position,
            "velocity_km_s": max_velocity,
        },
        "bound_hit": bound_hit,
        "rank": rank,
        "dimension": int(design.shape[1]),
        "fit_nis": nis,
        "predictions": predictions.tolist(),
        "residuals": residuals.tolist(),
        "reference_sha256": canonical_digest(reference.tolist()),
        "intent_established": False,
        "limitations": "A local transverse basis does not establish strict periodicity or deliberate control.",
    }
    result["sha256"] = canonical_digest(result)
    return result


def recurrence_diagnostics(
    times_s: Any,
    states: Any,
    period_s: float,
    *,
    position_tolerance_km: float = 10.0,
    velocity_tolerance_km_s: float = 1.0e-3,
) -> dict[str, Any]:
    """Measure state closure at one declared period using interpolation.

    Every comparison uses one continuous phase offset of ``period_s``.  The
    helper never chooses a different nearest phase independently for each
    sample, which would make an open arc appear periodic.
    """

    times = _times(times_s)
    history = _states(states, "states")
    if history.shape[0] != len(times):
        raise ValueError("times and states must have equal row count")
    period = float(period_s)
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period_s must be positive and finite")
    pos_tol = float(position_tolerance_km)
    vel_tol = float(velocity_tolerance_km_s)
    if not np.isfinite(pos_tol) or pos_tol <= 0 or not np.isfinite(vel_tol) or vel_tol <= 0:
        raise ValueError("recurrence tolerances must be positive and finite")
    valid = times + period <= times[-1] + 1.0e-9
    indices = np.flatnonzero(valid)
    if not len(indices):
        return {
            "schema": "oel.orbint.recurrence.v1",
            "status": "insufficient_evidence",
            "period_s": period,
            "return_count": 0,
            "recurring": False,
            "reason": "arc shorter than one declared period",
            "intent_established": False,
        }
    comparison_times = times[indices] + period
    comparison = np.column_stack(
        [np.interp(comparison_times, times, history[:, component]) for component in range(_STATE_DIM)]
    )
    errors = comparison - history[indices]
    position_norm = np.linalg.norm(errors[:, :3], axis=1)
    velocity_norm = np.linalg.norm(errors[:, 3:], axis=1)
    recurring = bool(np.all(position_norm <= pos_tol) and np.all(velocity_norm <= vel_tol))
    output = {
        "schema": "oel.orbint.recurrence.v1",
        "status": "complete",
        "period_s": period,
        "times_s": times[indices].tolist(),
        "comparison_times_s": comparison_times.tolist(),
        "return_count": int(len(indices)),
        "position_error_km": position_norm.tolist(),
        "velocity_error_km_s": velocity_norm.tolist(),
        "position_rms_km": float(np.sqrt(np.mean(position_norm**2))),
        "velocity_rms_km_s": float(np.sqrt(np.mean(velocity_norm**2))),
        "position_max_km": float(np.max(position_norm)),
        "velocity_max_km_s": float(np.max(velocity_norm)),
        "position_tolerance_km": pos_tol,
        "velocity_tolerance_km_s": vel_tol,
        "recurring": recurring,
        "intent_established": False,
        "limitations": "Interpolation and a finite tested arc cannot prove indefinite recurrence.",
    }
    output["sha256"] = canonical_digest(output)
    return output


def fit_open_arc(
    times_s: Any,
    observed_states: Any,
    *,
    covariances: Any | None = None,
    initial_state: Any | None = None,
) -> dict[str, Any]:
    """Fit an unrestricted Cartesian initial state with the existing CR3BP owner."""

    # The periodic-family owner is loaded when this route is used. This keeps
    # structural diagnostics importable while a clean installation is still
    # assembling the family library.
    from .periodic_orbits import propagate_states

    times, observed, _unused, covariance = _validate_arc(times_s, observed_states, observed_states, covariances)
    if initial_state is None:
        initial = observed[0].copy()
    else:
        initial = _finite_array(initial_state, shape=(_STATE_DIM,), name="initial_state")
    if times[0] != 0.0:
        raise ValueError("Open-arc fitting requires the initial epoch at t=0")
    if covariance is None:
        whitening = np.eye(len(times) * _STATE_DIM)
    else:
        joint = np.zeros((len(times) * _STATE_DIM, len(times) * _STATE_DIM))
        for index, matrix in enumerate(covariance):
            begin = index * _STATE_DIM
            joint[begin : begin + _STATE_DIM, begin : begin + _STATE_DIM] = matrix
        whitening = np.linalg.inv(np.linalg.cholesky(joint))

    def prediction(state: np.ndarray) -> np.ndarray:
        return propagate_states(state, times)

    def residual(state: np.ndarray) -> np.ndarray:
        return whitening @ (prediction(state) - observed).reshape(-1)

    solution = least_squares(
        residual,
        initial,
        x_scale=np.array([100.0, 100.0, 100.0, 0.1, 0.1, 0.1]),
        max_nfev=100,
        xtol=1.0e-12,
        ftol=1.0e-12,
        gtol=1.0e-12,
    )
    if not solution.success:
        raise ValueError("Open-arc CR3BP solve did not converge")
    fitted = prediction(solution.x)
    fit_nis = float(residual(solution.x) @ residual(solution.x))
    covariance_state = np.linalg.pinv(solution.jac.T @ solution.jac)
    output = {
        "schema": OPEN_ARC_SCHEMA,
        "status": "fitted",
        "model": "free_cartesian_cr3bp",
        "times_s": times.tolist(),
        "initial_state_km_km_s": solution.x.tolist(),
        "predictions": fitted.tolist(),
        "fit_nis": fit_nis,
        "state_covariance": covariance_state.tolist(),
        "rank": int(np.linalg.matrix_rank(solution.jac, tol=1.0e-10)),
        "intent_established": False,
        "limitations": "Free CR3BP OD is a finite-arc predictive control and does not identify operator intent.",
    }
    output["sha256"] = canonical_digest(output)
    return output


def compare_open_arc(
    forecast_times_s: Any,
    observed_states: Any,
    *,
    forecast_origin_s: float,
    candidates: Mapping[str, Any],
    covariances: Any | None = None,
) -> dict[str, Any]:
    """Score frozen periodic, near-family, and open-arc forecasts on a holdout."""

    times = _times(forecast_times_s, name="forecast_times_s")
    observed = _states(observed_states, "observed_states")
    if len(times) != len(observed):
        raise ValueError("forecast times and observations must have equal row count")
    origin = float(forecast_origin_s)
    if not np.isfinite(origin) or np.any(times <= origin):
        raise ValueError("every comparison epoch must be strictly after forecast_origin_s")
    covariance = (
        np.repeat(np.eye(_STATE_DIM)[None, :, :], len(times), axis=0)
        if covariances is None
        else _covariances(covariances, len(times))
    )
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError("candidates must contain at least one frozen forecast")
    rows = []
    for name, prediction in candidates.items():
        values = _states(prediction, f"candidates[{name}]")
        if values.shape != observed.shape:
            raise ValueError(f"candidate {name!r} has wrong forecast shape")
        residual = (observed - values).reshape(-1)
        joint = np.zeros((len(times) * _STATE_DIM, len(times) * _STATE_DIM))
        for index, matrix in enumerate(covariance):
            begin = index * _STATE_DIM
            joint[begin : begin + _STATE_DIM, begin : begin + _STATE_DIM] = matrix
        score, nis, tail = _normal_log_score(residual, joint)
        rows.append({"id": str(name), "log_score": score, "nis": nis, "upper_tail": tail})
    rows.sort(key=lambda row: (-row["log_score"], row["id"]))
    result = {
        "schema": "oel.orbint.open_arc_comparison.v1",
        "status": "complete",
        "forecast_origin_s": origin,
        "forecast_count": len(times),
        "scores": rows,
        "best_tested": rows[0]["id"],
        "margin_nats": rows[0]["log_score"] - rows[1]["log_score"] if len(rows) > 1 else None,
        "intent_established": False,
        "limitations": "Scores are conditional on the frozen candidate forecasts and supplied covariance.",
    }
    result["sha256"] = canonical_digest(result)
    return result


def _sealed(data: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(data)
    return {"data": body, "sha256": canonical_digest(body)}


def verify_departure_packet(packet: Mapping[str, Any], *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Verify an immutable departure or comparison result and return its body."""

    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"} or not isinstance(packet["data"], Mapping):
        raise ValueError("Expected a sealed departure packet")
    digest = packet["sha256"]
    if not isinstance(digest, str) or canonical_digest(packet["data"]) != digest:
        raise ValueError("Departure packet digest mismatch")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Departure packet does not match expected digest")
    return dict(packet["data"])


ROUTES = {
    "transverse_departures": (
        "compute",
        "times_s reference_states observed_states covariances",
        "",
        "Project observed motion into phase and transverse departures from a frozen family reference.",
    ),
    "fit_near_family": (
        "compute",
        "times_s reference_states observed_states covariances max_position_departure_km max_velocity_departure_km_s",
        "",
        "Fit bounded transverse departures while retaining a separate phase nuisance.",
    ),
    "recurrence_diagnostics": (
        "compute",
        "times_s states period_s position_tolerance_km velocity_tolerance_km_s",
        "",
        "Check one continuous phase period for finite-arc recurrence.",
    ),
    "fit_open_arc": (
        "compute",
        "times_s observed_states covariances initial_state",
        "",
        "Fit the free Cartesian CR3BP open-arc control using OEL propagation.",
    ),
    "compare_open_arc": (
        "compute",
        "forecast_times_s observed_states forecast_origin_s candidates covariances",
        "",
        "Score frozen structural and open-arc forecasts on an independent holdout.",
    ),
}


def dispatch(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch a typed route for the installed ORBINT interface."""

    if name not in ROUTES:
        raise ValueError(f"Unknown halo-departure operation {name!r}")
    if not isinstance(args, Mapping):
        raise ValueError("Route inputs must be a mapping")
    function = globals()[name]
    return function(**dict(args))


__all__ = [
    "SCHEMA",
    "OPEN_ARC_SCHEMA",
    "ROUTES",
    "compare_open_arc",
    "dispatch",
    "fit_near_family",
    "fit_open_arc",
    "recurrence_diagnostics",
    "transverse_departures",
    "verify_departure_packet",
]
