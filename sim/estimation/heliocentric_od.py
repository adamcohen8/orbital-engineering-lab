"""Sun-centered tracking, sparse astrometry, and encounter prediction.

This module is deliberately a thin estimation layer over :class:`PlanetaryONP`.
It does not provide a second propagator.  The caller supplies every observer
state in the same Sun-centered J2000 frame as the spacecraft state, including
the observer's coverage and correction disposition.  This makes a moving
ground or relay endpoint usable without silently changing the meaning of an
OD state when the integration origin is changed.

The signal model is geometric.  One-way range and Doppler may solve a
retarded spacecraft event; optical astrometry is geometric at the declared
receive epoch unless ``light_time=True`` is explicitly selected.  Relativity,
aberration, media, clock, and attitude corrections remain outside this
public adapter and must not be implied by its results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from .batch_least_squares import BatchLeastSquaresResult, solve_batch_least_squares
from .covariance import validate_covariance
from .od_dynamics import CartesianEstimate, PlanetaryONP, _vector
from .parameters import EstimatedParameter, ParameterSet

C_KM_S = 299_792.458
SUN_FRAME = "NAIF:10/J2000/TT"
SUN_STATE_UNITS = "km,km/s"
_STATE_NAMES = ("x", "y", "z", "vx", "vy", "vz")
_STATE_UNITS = ("km", "km", "km", "km/s", "km/s", "km/s")
_STATE_STEPS = np.array([5.0e-3, 5.0e-3, 5.0e-3, 5.0e-7, 5.0e-7, 5.0e-7])


def _finite_scalar(value: float, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be finite")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not np.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _positive_scalar(value: float, field: str) -> float:
    value = _finite_scalar(value, field)
    if value <= 0.0:
        raise ValueError(f"{field} must be positive")
    return value


def _wrap_angle(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def _radec(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    distance = float(np.linalg.norm(vector))
    if vector.shape != (3,) or not np.isfinite(vector).all() or distance <= 0.0:
        raise ValueError("Direction is undefined for a zero or invalid line of sight")
    return np.array([np.arctan2(vector[1], vector[0]), np.arcsin(np.clip(vector[2] / distance, -1.0, 1.0))])


@dataclass(frozen=True)
class HeliocentricEndpoint:
    """A moving endpoint in the declared heliocentric signal frame."""

    name: str
    frame: str
    coverage_s: tuple[float, float]
    state_at: Callable[[float], Sequence[float]]
    corrections: str = "NONE"
    epoch_anchor: str = ""
    state_units: str = SUN_STATE_UNITS

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Endpoint name must be non-empty")
        if self.frame != SUN_FRAME:
            raise ValueError(f"Heliocentric endpoints require frame {SUN_FRAME!r}")
        if not callable(self.state_at) or self.corrections != "NONE":
            raise ValueError("Heliocentric endpoints require callable geometric states and corrections NONE")
        if not isinstance(self.epoch_anchor, str) or not self.epoch_anchor.strip():
            raise ValueError("Heliocentric endpoints require an explicit epoch anchor")
        if self.state_units != SUN_STATE_UNITS:
            raise ValueError(f"Heliocentric endpoint states require units {SUN_STATE_UNITS!r}")
        if len(self.coverage_s) != 2:
            raise ValueError("Endpoint coverage requires start and stop epochs")
        start, stop = (_finite_scalar(x, "endpoint coverage") for x in self.coverage_s)
        if start >= stop:
            raise ValueError("Endpoint coverage must increase")

    def at(self, epoch_s: float) -> np.ndarray:
        epoch_s = _finite_scalar(epoch_s, "endpoint epoch")
        if not self.coverage_s[0] <= epoch_s <= self.coverage_s[1]:
            raise ValueError(f"Endpoint {self.name!r} lacks coverage at {epoch_s:g} s")
        state = _vector(self.state_at(epoch_s))
        if np.linalg.norm(state[3:]) >= C_KM_S:
            raise ValueError("Endpoint speed must be below the speed of light")
        return state


@dataclass(frozen=True)
class HeliocentricObservation:
    """One reduced geometric observation at a receive epoch.

    ``optical`` values are right ascension and declination in radians,
    ``range`` is one-way geometric km, and ``doppler`` is received-minus-
    reference Hz.  Doppler uses ``-carrier_hz * range_rate / c``.
    ``integrated_doppler`` is the mean received-minus-reference Hz over the
    explicitly declared ``count_start_s``/``count_stop_s`` interval.
    """

    kind: str
    epoch_s: float
    value: tuple[float, ...] | float
    sigma: tuple[float, ...] | float
    observer: HeliocentricEndpoint
    light_time: bool = False
    carrier_hz: float | None = None
    count_start_s: float | None = None
    count_stop_s: float | None = None

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().lower()
        if kind not in {"optical", "range", "doppler", "integrated_doppler"}:
            raise ValueError("Observation kind must be optical, range, doppler, or integrated_doppler")
        if not isinstance(self.light_time, (bool, np.bool_)):
            raise ValueError("light_time must be boolean")
        epoch_s = _finite_scalar(self.epoch_s, "observation epoch")
        if not isinstance(self.observer, HeliocentricEndpoint):
            raise ValueError("Observation requires a HeliocentricEndpoint")
        count_start = count_stop = None
        if kind == "optical":
            value = tuple(_finite_scalar(x, "optical value") for x in np.asarray(self.value).reshape(-1))
            sigma = tuple(_positive_scalar(x, "optical sigma") for x in np.asarray(self.sigma).reshape(-1))
            if len(value) != 2 or len(sigma) != 2:
                raise ValueError("Optical observations require RA/Dec value and sigma pairs")
            carrier = None
        else:
            value = _finite_scalar(self.value, f"{kind} value")
            sigma = _positive_scalar(self.sigma, f"{kind} sigma")
            carrier = None if self.carrier_hz is None else _positive_scalar(self.carrier_hz, "carrier_hz")
            if kind in {"doppler", "integrated_doppler"} and carrier is None:
                raise ValueError("Doppler observations require carrier_hz")
            if kind == "integrated_doppler":
                if self.count_start_s is None or self.count_stop_s is None:
                    raise ValueError("Integrated Doppler requires count_start_s and count_stop_s")
                count_start = _finite_scalar(self.count_start_s, "count_start_s")
                count_stop = _finite_scalar(self.count_stop_s, "count_stop_s")
                if count_stop <= count_start or count_stop > epoch_s:
                    raise ValueError("Integrated Doppler count interval must increase before the receive epoch")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "epoch_s", epoch_s)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "carrier_hz", carrier)
        object.__setattr__(self, "count_start_s", count_start)
        object.__setattr__(self, "count_stop_s", count_stop)


@dataclass(frozen=True)
class HeliocentricFit:
    """A posterior state and the complete nonlinear solver evidence."""

    estimate: CartesianEstimate
    result: BatchLeastSquaresResult
    observations: tuple[HeliocentricObservation, ...]

    @property
    def residual_rms(self) -> float:
        return self.result.rms_residual


@dataclass(frozen=True)
class RangeHypothesis:
    """A sparse-angle initial-state branch and its out-of-sample score."""

    hypothesis_id: str
    range_km: float
    range_rate_km_s: float
    state: np.ndarray
    chi2: float
    max_sigma: float
    accepted: bool

    def __post_init__(self) -> None:
        state = _vector(self.state).copy()
        state.flags.writeable = False
        object.__setattr__(self, "state", state)


@dataclass(frozen=True)
class EncounterPrediction:
    """Continuous nominal and nonlinear-sample encounter evidence."""

    status: str
    tca_s: float
    relative_state: np.ndarray
    miss_distance_km: float
    relative_speed_km_s: float
    sky_ra_rad: float
    sky_dec_rad: float
    local_covariance_km2: np.ndarray
    nonlinear_covariance_km2: np.ndarray | None
    samples: tuple[dict, ...]
    event_tolerance_s: float
    encounter_radius_km: float | None

    def __post_init__(self) -> None:
        relative = _vector(self.relative_state).copy()
        covariance = np.asarray(self.local_covariance_km2, dtype=float)
        if covariance.shape != (3, 3) or not np.isfinite(covariance).all():
            raise ValueError("Encounter local covariance must be a finite 3x3 matrix")
        relative.flags.writeable = False
        covariance.flags.writeable = False
        object.__setattr__(self, "relative_state", relative)
        object.__setattr__(self, "local_covariance_km2", covariance)
        if self.nonlinear_covariance_km2 is not None:
            nonlinear = np.asarray(self.nonlinear_covariance_km2, dtype=float)
            if nonlinear.shape != (3, 3) or not np.isfinite(nonlinear).all():
                raise ValueError("Encounter nonlinear covariance must be a finite 3x3 matrix")
            nonlinear.flags.writeable = False
            object.__setattr__(self, "nonlinear_covariance_km2", nonlinear)


def _require_sun_model(model) -> PlanetaryONP:
    if not isinstance(model, PlanetaryONP) or model.origin != "NAIF:10" or model.axes != "J2000":
        raise ValueError("Heliocentric OD requires the native Sun-centered PlanetaryONP in J2000")
    return model


def _epoch_anchor(model: PlanetaryONP) -> str:
    return f"JDUTC:{model.epoch}"


def _validate_initial(model: PlanetaryONP, initial: CartesianEstimate) -> CartesianEstimate:
    _require_sun_model(model)
    if not isinstance(initial, CartesianEstimate):
        raise ValueError("Heliocentric OD requires a CartesianEstimate prior")
    prior = model.native(initial)
    if prior.frame.origin != model.origin or prior.frame.axes != model.axes:
        raise ValueError("Initial estimate is not Sun-centered J2000")
    return prior


def _validate_observations(
    model: PlanetaryONP, prior: CartesianEstimate, observations: Iterable[HeliocentricObservation]
):
    rows = tuple(observations)
    if not rows:
        raise ValueError("At least one heliocentric observation is required")
    previous = prior.frame.elapsed_s
    for row in rows:
        if not isinstance(row, HeliocentricObservation):
            raise ValueError("Observations must be HeliocentricObservation instances")
        if row.epoch_s < previous:
            raise ValueError("Heliocentric observations must be chronological")
        if row.observer.frame != SUN_FRAME or row.observer.epoch_anchor != _epoch_anchor(model):
            raise ValueError("Observation endpoint frame mismatch")
        if row.epoch_s < model.frame(0).elapsed_s or row.epoch_s > model.duration_s:
            raise ValueError("Observation epoch outside planetary OD coverage")
        if row.observer.coverage_s[0] > row.epoch_s or row.observer.coverage_s[1] < row.epoch_s:
            raise ValueError("Observation endpoint lacks receive coverage")
        previous = row.epoch_s
    return rows


def _validate_endpoint_epoch(model: PlanetaryONP, endpoint: HeliocentricEndpoint) -> None:
    if endpoint.frame != SUN_FRAME or endpoint.epoch_anchor != _epoch_anchor(model):
        raise ValueError("Endpoint epoch/frame does not match the planetary model")


def spacecraft_endpoint(model: PlanetaryONP, initial: CartesianEstimate, *, name: str = "spacecraft"):
    """Create a fresh spacecraft endpoint for one estimate revision."""

    prior = _validate_initial(model, initial)
    start = prior.frame.elapsed_s

    def state_at(epoch_s):
        return model.propagate(prior.state, start, _finite_scalar(epoch_s, "spacecraft epoch"))

    return HeliocentricEndpoint(name, SUN_FRAME, (start, model.duration_s), state_at, epoch_anchor=_epoch_anchor(model))


def _retarded_state(
    model, state: np.ndarray, start_s: float, observer: HeliocentricEndpoint, receive_s: float, enabled: bool
):
    receiver = observer.at(receive_s)
    if not enabled:
        return receive_s, model.propagate(state, start_s, receive_s), receiver
    tau = np.linalg.norm(receiver[:3] - model.propagate(state, start_s, receive_s)[:3]) / C_KM_S
    for _ in range(30):
        transmit_s = receive_s - tau
        if transmit_s < start_s:
            raise ValueError("Retarded spacecraft event precedes the fitted trajectory")
        target = model.propagate(state, start_s, transmit_s)
        updated = np.linalg.norm(receiver[:3] - target[:3]) / C_KM_S
        if abs(updated - tau) <= 1.0e-11:
            return transmit_s, target, receiver
        tau = updated
    raise ValueError("Heliocentric light-time iteration did not converge")


def _range(
    model, state: np.ndarray, start_s: float, row: HeliocentricObservation, *, light_time: bool | None = None
) -> float:
    _, target, receiver = _retarded_state(
        model, state, start_s, row.observer, row.epoch_s, row.light_time if light_time is None else light_time
    )
    return float(np.linalg.norm(target[:3] - receiver[:3]))


def _integrated_doppler(model, state: np.ndarray, start_s: float, row: HeliocentricObservation) -> float:
    count_start = float(row.count_start_s)
    count_stop = float(row.count_stop_s)
    duration = count_stop - count_start
    first = HeliocentricObservation("range", count_start, 0.0, 1.0, row.observer, row.light_time)
    last = HeliocentricObservation("range", count_stop, 0.0, 1.0, row.observer, row.light_time)
    first_range = _range(model, state, start_s, first, light_time=row.light_time)
    last_range = _range(model, state, start_s, last, light_time=row.light_time)
    # This is the constant-carrier geometric convention used by the shared
    # signal geometry owner: positive values correspond to decreasing range.
    return float(row.carrier_hz * (first_range - last_range) / (C_KM_S * duration))


def _predict_from_state(model: PlanetaryONP, state: np.ndarray, start_s: float, row: HeliocentricObservation):
    _require_sun_model(model)
    _validate_endpoint_epoch(model, row.observer)
    if row.epoch_s < start_s:
        raise ValueError("Observation precedes the supplied initial state")
    _, target, receiver = _retarded_state(model, state, start_s, row.observer, row.epoch_s, row.light_time)
    relative = target[:3] - receiver[:3]
    if row.kind == "optical":
        return _radec(relative)
    distance = float(np.linalg.norm(relative))
    if row.kind == "range":
        return distance
    if row.kind == "integrated_doppler":
        return _integrated_doppler(model, state, start_s, row)
    # Geometric received Doppler.  A centered derivative is used whenever the
    # model covers both sides of the count epoch; this remains valid when the
    # retarded event is solved anew at each side.
    left_limit = max(float(start_s), float(row.observer.coverage_s[0]))
    right_limit = min(float(model.duration_s), float(row.observer.coverage_s[1]))
    backward = row.epoch_s - left_limit
    forward = right_limit - row.epoch_s
    # Keep the finite-difference samples inside both the native propagation
    # arc and endpoint coverage.  In particular, a Doppler row exactly at the
    # final covered epoch must use a backward stencil instead of probing a
    # nonexistent endpoint state just past the arc boundary.
    if backward > 0.0 and forward > 0.0:
        h = min(0.1, backward / 2.0, forward / 2.0)
        earlier = HeliocentricObservation("range", row.epoch_s - h, distance, 1.0, row.observer, row.light_time)
        later = HeliocentricObservation("range", row.epoch_s + h, distance, 1.0, row.observer, row.light_time)
        derivative = (
            _range(model, state, start_s, later, light_time=row.light_time)
            - _range(model, state, start_s, earlier, light_time=row.light_time)
        ) / (2.0 * h)
    elif forward > 0.0:
        h = min(0.1, forward / 2.0)
        rho0 = _range(model, state, start_s, row, light_time=row.light_time)
        later = HeliocentricObservation("range", row.epoch_s + h, rho0, 1.0, row.observer, row.light_time)
        derivative = (_range(model, state, start_s, later, light_time=row.light_time) - rho0) / h
    elif backward > 0.0:
        h = min(0.1, backward / 2.0)
        rho0 = _range(model, state, start_s, row, light_time=row.light_time)
        earlier = HeliocentricObservation("range", row.epoch_s - h, rho0, 1.0, row.observer, row.light_time)
        derivative = (rho0 - _range(model, state, start_s, earlier, light_time=row.light_time)) / h
    else:
        raise ValueError("Doppler epoch has no covered finite-difference interval")
    return float(-row.carrier_hz * derivative / C_KM_S)


def predict_heliocentric_observation(
    model: PlanetaryONP, initial: CartesianEstimate | np.ndarray, row: HeliocentricObservation
):
    """Predict one reduced geometric observation from a Sun-centered state."""

    if isinstance(initial, CartesianEstimate):
        prior = _validate_initial(model, initial)
        state, start_s = prior.state, prior.frame.elapsed_s
    else:
        state, start_s = _vector(initial), model.frame(0).elapsed_s
    return _predict_from_state(model, state, start_s, row)


def _observation_residual(model, initial_state: np.ndarray, start_s: float, row: HeliocentricObservation) -> np.ndarray:
    prediction = _predict_from_state(model, initial_state, start_s, row)
    if row.kind == "optical":
        values = np.asarray(row.value, dtype=float)
        error = np.asarray(prediction, dtype=float) - values
        error[0] = _wrap_angle(error[0])
        return error / np.asarray(row.sigma, dtype=float)
    return np.array([(float(prediction) - float(row.value)) / float(row.sigma)])


def fit_heliocentric_arc(
    model: PlanetaryONP,
    prior: CartesianEstimate,
    observations: Iterable[HeliocentricObservation],
    *,
    max_nfev: int = 80,
) -> HeliocentricFit:
    """Fit Sun-centered state to optical, range, and Doppler rows.

    The prior is included explicitly in the objective.  The returned
    covariance is therefore conditional on the declared force plan,
    observer ephemerides, endpoint corrections, and prior covariance.
    """

    prior = _validate_initial(model, prior)
    rows = _validate_observations(model, prior, observations)
    scales = np.sqrt(np.diag(validate_covariance(prior.covariance, 6)))
    scales = np.maximum(scales, _STATE_STEPS)
    parameters = ParameterSet(
        [
            EstimatedParameter(name, value, scale=scale, unit=unit)
            for name, value, scale, unit in zip(_STATE_NAMES, prior.state, scales, _STATE_UNITS, strict=True)
        ]
    )

    def residual(state):
        return np.concatenate([_observation_residual(model, state, prior.frame.elapsed_s, row) for row in rows])

    result = solve_batch_least_squares(
        parameters,
        residual,
        max_nfev=max_nfev,
        prior_mean_native=prior.state,
        prior_covariance_native=prior.covariance,
        jacobian_step_native=_STATE_STEPS,
        covariance_scale_policy="absolute",
    )
    if not result.success or result.covariance_native is None:
        raise ValueError(f"Unusable heliocentric fit: {result.message}")
    estimate = CartesianEstimate(prior.frame, model._check(result.x_native), result.covariance_native)
    return HeliocentricFit(estimate, result, rows)


def predict_heliocentric_observations(
    model: PlanetaryONP, estimate: CartesianEstimate, observations: Iterable[HeliocentricObservation]
) -> tuple[np.ndarray, ...]:
    """Predict a frozen observation ledger without modifying the estimate."""

    prior = _validate_initial(model, estimate)
    rows = _validate_observations(model, prior, observations)
    return tuple(np.asarray(predict_heliocentric_observation(model, prior, row), dtype=float).copy() for row in rows)


def evaluate_range_hypotheses(
    model: PlanetaryONP,
    observations: Iterable[HeliocentricObservation],
    hypotheses: Iterable[tuple[float, float]],
    *,
    sigma_limit: float = 3.0,
) -> tuple[RangeHypothesis, ...]:
    """Score distinct range/range-rate branches from a sparse optical track.

    The first two directions initialize each branch and its local angular
    rate. At least one later observation is required. Only those later rows
    contribute to the chi-square, maximum normalized error and acceptance.
    """

    rows = tuple(observations)
    if len(rows) < 2 or any(row.kind != "optical" for row in rows):
        raise ValueError("At least two optical observations are required for range hypotheses")
    if len(rows) == 2:
        raise ValueError("Range hypotheses require a later scoring direction after the two initial observations")
    _require_sun_model(model)
    if rows[0].observer.frame != SUN_FRAME or rows[1].observer.frame != SUN_FRAME:
        raise ValueError("Sparse optical endpoints must use the heliocentric signal frame")
    _validate_endpoint_epoch(model, rows[0].observer)
    _validate_endpoint_epoch(model, rows[1].observer)
    if rows[0].light_time or rows[1].light_time:
        raise ValueError("Sparse optical initialization requires two instantaneous directions (light_time=False)")
    t0, t1 = rows[0].epoch_s, rows[1].epoch_s
    if t1 <= t0:
        raise ValueError("Sparse optical epochs must increase")
    if any(row.epoch_s <= t1 for row in rows[2:]):
        raise ValueError("Sparse optical scoring epochs must follow both initialization directions")
    rows[1].observer.at(t1)  # Retain endpoint coverage validation for the second seed direction.
    sigma_limit = _positive_scalar(sigma_limit, "sigma_limit")
    observer0 = rows[0].observer.at(t0)
    direction0 = np.array(
        [
            np.cos(rows[0].value[1]) * np.cos(rows[0].value[0]),
            np.cos(rows[0].value[1]) * np.sin(rows[0].value[0]),
            np.sin(rows[0].value[1]),
        ]
    )
    direction1 = np.array(
        [
            np.cos(rows[1].value[1]) * np.cos(rows[1].value[0]),
            np.cos(rows[1].value[1]) * np.sin(rows[1].value[0]),
            np.sin(rows[1].value[1]),
        ]
    )
    direction_rate = (direction1 - direction0) / (t1 - t0)
    # A unit direction changes tangentially. The finite chord has a radial
    # component that would otherwise change the specified range rate.
    direction_rate -= direction0 * (direction0 @ direction_rate)
    result = []
    for index, pair in enumerate(hypotheses):
        if len(pair) != 2:
            raise ValueError("Each range hypothesis requires range and range-rate")
        distance = _positive_scalar(pair[0], "hypothesis range_km")
        range_rate = _finite_scalar(pair[1], "hypothesis range_rate_km_s")
        state = np.r_[
            observer0[:3] + distance * direction0, observer0[3:] + range_rate * direction0 + distance * direction_rate
        ]
        residuals = []
        for row in rows[2:]:
            predicted = _predict_from_state(model, state, t0, row)
            error = np.asarray(predicted) - np.asarray(row.value)
            error[0] = _wrap_angle(error[0])
            residuals.extend(error / np.asarray(row.sigma))
        residuals = np.asarray(residuals, dtype=float)
        max_sigma = float(np.max(np.abs(residuals)))
        result.append(
            RangeHypothesis(
                f"range-branch-{index:02d}",
                distance,
                range_rate,
                state,
                float(residuals @ residuals),
                max_sigma,
                max_sigma <= sigma_limit,
            )
        )
    return tuple(result)


def _relative_state(model: PlanetaryONP, state: np.ndarray, start_s: float, body: HeliocentricEndpoint, epoch_s: float):
    return model.propagate(state, start_s, epoch_s) - body.at(epoch_s)


def _refine_tca(model, state, start_s, body, left, right, tolerance_s):
    def objective(t):
        delta = _relative_state(model, state, start_s, body, float(t))[:3]
        return float(delta @ delta)

    solution = minimize_scalar(
        objective, bounds=(left, right), method="bounded", options={"xatol": max(1.0e-9, float(tolerance_s))}
    )
    if not solution.success or not np.isfinite(solution.x):
        raise ValueError("Continuous closest-approach refinement failed")
    return float(solution.x)


def _single_encounter(
    model,
    state: np.ndarray,
    start_s: float,
    body: HeliocentricEndpoint,
    start: float,
    stop: float,
    coarse_samples: int,
    event_tolerance_s: float,
):
    if type(coarse_samples) is not int or coarse_samples < 5:
        raise ValueError("coarse_samples must be an integer of at least five")
    times = np.linspace(start, stop, int(coarse_samples))
    distances = np.array([np.linalg.norm(_relative_state(model, state, start_s, body, float(t))[:3]) for t in times])
    candidates = [
        i for i in range(1, len(times) - 1) if distances[i] <= distances[i - 1] and distances[i] <= distances[i + 1]
    ]
    # An endpoint can win the coarse search with an interior minimum
    # in its half-cell. Refine that one-sided bracket too, retaining
    # both exact endpoints for monotone or flat approaches.
    if distances[0] <= distances[1]:
        candidates.append(0)
    if distances[-1] <= distances[-2]:
        candidates.append(len(times) - 1)
    choices = [(float(distances[0]), float(start), False), (float(distances[-1]), float(stop), False)]
    for index in candidates:
        left = float(times[max(0, index - 1)])
        right = float(times[min(len(times) - 1, index + 1)])
        epoch = _refine_tca(model, state, start_s, body, left, right, event_tolerance_s)
        miss = np.linalg.norm(_relative_state(model, state, start_s, body, epoch)[:3])
        choices.append((float(miss), epoch, True))
    _, tca, refined = min(choices, key=lambda item: (item[0], item[2], item[1]))
    relative = _relative_state(model, state, start_s, body, tca)
    return tca, relative, refined


def predict_heliocentric_encounter(
    model: PlanetaryONP,
    estimate: CartesianEstimate,
    body: HeliocentricEndpoint,
    *,
    start_s: float | None = None,
    stop_s: float | None = None,
    observer: HeliocentricEndpoint | None = None,
    coarse_samples: int = 101,
    covariance_samples: int = 0,
    rng_seed: int = 20261213,
    encounter_radius_km: float | None = None,
    event_tolerance_s: float = 1.0e-6,
) -> EncounterPrediction:
    """Refine closest approach and propagate covariance samples to each TCA."""

    prior = _validate_initial(model, estimate)
    if not isinstance(body, HeliocentricEndpoint) or body.frame != SUN_FRAME:
        raise ValueError("Encounter body must be a heliocentric endpoint")
    _validate_endpoint_epoch(model, body)
    if observer is not None:
        _validate_endpoint_epoch(model, observer)
    start = prior.frame.elapsed_s if start_s is None else _finite_scalar(start_s, "encounter start")
    stop = model.duration_s if stop_s is None else _finite_scalar(stop_s, "encounter stop")
    if start < prior.frame.elapsed_s or stop <= start or stop > model.duration_s:
        raise ValueError("Encounter interval must lie after the estimate epoch and inside model coverage")
    if body.coverage_s[0] > start or body.coverage_s[1] < stop:
        raise ValueError("Encounter body lacks complete coverage")
    if observer is not None and (observer.coverage_s[0] > start or observer.coverage_s[1] < stop):
        raise ValueError("Encounter observer lacks complete coverage")
    if type(coarse_samples) is not int or coarse_samples < 5:
        raise ValueError("coarse_samples must be an integer of at least five")
    event_tolerance_s = _positive_scalar(event_tolerance_s, "event_tolerance_s")
    radius = None if encounter_radius_km is None else _positive_scalar(encounter_radius_km, "encounter_radius_km")
    tca, relative, refined = _single_encounter(
        model, prior.state, prior.frame.elapsed_s, body, start, stop, coarse_samples, event_tolerance_s
    )
    miss = float(np.linalg.norm(relative[:3]))
    speed = float(np.linalg.norm(relative[3:]))
    sky = (
        relative[:3]
        if observer is None
        else _relative_state(model, prior.state, prior.frame.elapsed_s, observer, tca)[:3]
    )
    radec = _radec(sky)
    phi = model.transition(prior.state, prior.frame.elapsed_s, tca).stm
    local_covariance = phi[:3] @ prior.covariance @ phi[:3].T
    status = "refined" if refined else "boundary_closest_approach"
    if radius is not None and miss > radius:
        status = "no_encounter"
    samples = []
    nonlinear_covariance = None
    if covariance_samples:
        if type(covariance_samples) is not int or covariance_samples < 2:
            raise ValueError("covariance_samples must be zero or an integer of at least two")
        rng = np.random.default_rng(rng_seed)
        draws = rng.multivariate_normal(prior.state, validate_covariance(prior.covariance, 6), covariance_samples)
        positions = []
        for index, draw in enumerate(draws):
            try:
                sample_tca, sample_relative, sample_refined = _single_encounter(
                    model, draw, prior.frame.elapsed_s, body, start, stop, coarse_samples, event_tolerance_s
                )
                sample_miss = float(np.linalg.norm(sample_relative[:3]))
                sample_status = "refined" if sample_refined else "boundary_closest_approach"
                if radius is not None and sample_miss > radius:
                    sample_status = "no_encounter"
                samples.append(
                    {
                        "sample": index,
                        "status": sample_status,
                        "tca_s": sample_tca,
                        "miss_distance_km": sample_miss,
                        "relative_state": sample_relative.tolist(),
                    }
                )
                positions.append(sample_relative[:3])
            except (ValueError, FloatingPointError) as exc:
                samples.append({"sample": index, "status": "unresolved", "reason": str(exc)})
        if len(positions) >= 2:
            nonlinear_covariance = np.cov(np.asarray(positions).T, ddof=1)
    return EncounterPrediction(
        status,
        tca,
        relative,
        miss,
        speed,
        float(radec[0]),
        float(radec[1]),
        local_covariance,
        nonlinear_covariance,
        tuple(samples),
        event_tolerance_s,
        radius,
    )


def circular_two_body_reference(initial_state: Sequence[float], mu_km3_s2: float, elapsed_s: float) -> np.ndarray:
    """Independent analytic reference for an exactly circular two-body state."""

    state = _vector(initial_state)
    mu_km3_s2 = _positive_scalar(mu_km3_s2, "mu_km3_s2")
    elapsed_s = _finite_scalar(elapsed_s, "elapsed_s")
    radius = np.linalg.norm(state[:3])
    speed = np.linalg.norm(state[3:])
    if abs(np.dot(state[:3], state[3:])) > 1.0e-7 * radius * max(speed, 1.0) or not np.isclose(
        speed * speed, mu_km3_s2 / radius, rtol=1.0e-8, atol=1.0e-12
    ):
        raise ValueError("Analytic circular control requires a circular two-body initial state")
    rhat = state[:3] / radius
    that = state[3:] / speed
    mean_motion = np.sqrt(mu_km3_s2 / radius**3)
    angle = mean_motion * elapsed_s
    c, s = np.cos(angle), np.sin(angle)
    return np.r_[radius * (c * rhat + s * that), speed * (-s * rhat + c * that)]


def compare_heliocentric_trajectory(
    model: PlanetaryONP,
    initial: CartesianEstimate,
    reference_state_at: Callable[[float], Sequence[float]],
    epochs_s: Iterable[float],
):
    """Compare native states to an independently supplied reference callback."""

    prior = _validate_initial(model, initial)
    rows = []
    for epoch in epochs_s:
        epoch = _finite_scalar(epoch, "comparison epoch")
        native = model.propagate(prior.state, prior.frame.elapsed_s, epoch)
        reference = _vector(reference_state_at(epoch))
        difference = native - reference
        rows.append(
            {
                "epoch_s": epoch,
                "position_error_km": float(np.linalg.norm(difference[:3])),
                "velocity_error_km_s": float(np.linalg.norm(difference[3:])),
                "state_error": difference,
            }
        )
    if not rows:
        raise ValueError("At least one comparison epoch is required")
    return {
        "rows": tuple(rows),
        "max_position_error_km": max(row["position_error_km"] for row in rows),
        "max_velocity_error_km_s": max(row["velocity_error_km_s"] for row in rows),
        "reference": "caller-supplied independent trajectory",
    }


__all__ = [
    "SUN_FRAME",
    "SUN_STATE_UNITS",
    "HeliocentricEndpoint",
    "HeliocentricObservation",
    "HeliocentricFit",
    "RangeHypothesis",
    "EncounterPrediction",
    "spacecraft_endpoint",
    "predict_heliocentric_observation",
    "fit_heliocentric_arc",
    "predict_heliocentric_observations",
    "evaluate_range_hypotheses",
    "predict_heliocentric_encounter",
    "circular_two_body_reference",
    "compare_heliocentric_trajectory",
]
