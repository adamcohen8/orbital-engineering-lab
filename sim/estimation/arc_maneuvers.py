"""Maneuver events for planetary orbit determination.

This module keeps discrete spacecraft events separate from continuous force
parameters.  A caller supplies the maintained propagator through a small
``propagate`` callback.  The utilities are suitable for SFF/AMD records,
scheduled burns, and residual-driven event recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from .arc_calibration import ArcCalibration, calibrate_arc
from .covariance import validate_covariance

_STATE = 6


def _state(value, name="state"):
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.shape != (_STATE,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite six-state")
    return result


@dataclass(frozen=True)
class ManeuverEvent:
    """One instantaneous inertial velocity change.

    ``delta_v_km_s`` is expressed in the propagation frame.  ``time_sigma_s``
    describes uncertainty in the event epoch.  Timing uncertainty is mapped
    into the state using the acceleration discontinuity at the event.
    """

    time_s: float
    delta_v_km_s: np.ndarray
    covariance_km2_s2: np.ndarray | None = None
    time_sigma_s: float = 0.0
    identifier: str = "maneuver"

    def __post_init__(self):
        if not np.isfinite(self.time_s):
            raise ValueError("maneuver time must be finite")
        dv = np.array(self.delta_v_km_s, dtype=float, copy=True)
        if dv.shape != (3,) or not np.all(np.isfinite(dv)):
            raise ValueError("delta_v_km_s must be a finite three-vector")
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise ValueError("identifier must be a non-empty string")
        if not np.isfinite(self.time_sigma_s) or self.time_sigma_s < 0.0:
            raise ValueError("time_sigma_s must be finite and nonnegative")
        dv.setflags(write=False)
        object.__setattr__(self, "delta_v_km_s", dv)
        object.__setattr__(self, "identifier", self.identifier.strip())
        if self.covariance_km2_s2 is not None:
            covariance = validate_covariance(self.covariance_km2_s2, 3, name="maneuver covariance")
            covariance = covariance.copy()
            covariance.setflags(write=False)
            object.__setattr__(self, "covariance_km2_s2", covariance)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        prefix = self.identifier.strip()
        names = tuple(f"{prefix}.delta_v_{axis}" for axis in "xyz")
        return names + ((f"{prefix}.time_s",) if self.time_sigma_s > 0.0 else ())


@dataclass(frozen=True)
class ManeuverSchedule:
    """Validated chronological event schedule."""

    events: tuple[ManeuverEvent, ...] = ()

    def __post_init__(self):
        events = tuple(self.events)
        if any(not isinstance(event, ManeuverEvent) for event in events):
            raise TypeError("events must contain ManeuverEvent values")
        if any(b.time_s <= a.time_s for a, b in zip(events, events[1:])):
            raise ValueError("maneuver events must be strictly chronological")
        identifiers = [event.identifier for event in events]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("maneuver identifiers must be unique")
        object.__setattr__(self, "events", events)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(name for event in self.events for name in event.parameter_names)

    @property
    def parameter_count(self) -> int:
        return len(self.parameter_names)

    def values(self) -> np.ndarray:
        values = []
        for event in self.events:
            values.extend(event.delta_v_km_s)
            if event.time_sigma_s > 0.0:
                values.append(event.time_s)
        result = np.asarray(values, dtype=float)
        result.setflags(write=False)
        return result

    def at(self, values: Sequence[float]) -> ManeuverSchedule:
        """Return a schedule with solve-for values substituted in parameter order."""

        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != (self.parameter_count,) or not np.all(np.isfinite(values)):
            raise ValueError("schedule values must match the finite parameter vector")
        events = []
        offset = 0
        for event in self.events:
            delta_v = values[offset : offset + 3]
            offset += 3
            time_s = event.time_s
            if event.time_sigma_s > 0.0:
                time_s = float(values[offset])
                offset += 1
            events.append(replace(event, time_s=time_s, delta_v_km_s=delta_v))
        return ManeuverSchedule(tuple(events))

    def covariance(self) -> np.ndarray:
        """Return the block-diagonal event covariance in ``parameter_names`` order."""

        blocks = []
        for event in self.events:
            dv_cov = event.covariance_km2_s2
            if dv_cov is None:
                # A missing execution covariance represents a fixed value. A
                # tiny invented variance changes rank and can create false
                # certainty in a downstream normal equation.
                dv_cov = np.zeros((3, 3))
            if event.time_sigma_s > 0.0:
                block = np.zeros((4, 4))
                block[:3, :3] = dv_cov
                block[3, 3] = event.time_sigma_s**2
            else:
                block = dv_cov
            blocks.append(block)
        if not blocks:
            return np.zeros((0, 0))
        result = np.zeros((sum(len(block) for block in blocks),) * 2)
        offset = 0
        for block in blocks:
            size = len(block)
            result[offset : offset + size, offset : offset + size] = block
            offset += size
        result = validate_covariance(result, len(result), name="maneuver parameter covariance").copy()
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class ManeuverPropagation:
    """States and finite-difference maps for a schedule prediction."""

    times_s: np.ndarray
    states: np.ndarray
    sensitivities: np.ndarray
    initial_sensitivities: np.ndarray

    def __post_init__(self):
        times = np.array(self.times_s, dtype=float, copy=True)
        states = np.array(self.states, dtype=float, copy=True)
        sensitivity = np.array(self.sensitivities, dtype=float, copy=True)
        initial = np.array(self.initial_sensitivities, dtype=float, copy=True)
        if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("maneuver propagation times must be finite and strictly increasing")
        if states.shape != (len(times), 6):
            raise ValueError("invalid maneuver propagation state dimensions")
        if sensitivity.ndim != 3 or sensitivity.shape[:2] != (len(times), 6):
            raise ValueError("invalid maneuver sensitivity dimensions")
        if initial.shape != (len(times), 6, 6):
            raise ValueError("invalid initial-state sensitivity dimensions")
        if not all(np.all(np.isfinite(value)) for value in (times, states, sensitivity, initial)):
            raise ValueError("maneuver propagation contains nonfinite values")
        for value in (times, states, sensitivity, initial):
            value.setflags(write=False)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "sensitivities", sensitivity)
        object.__setattr__(self, "initial_sensitivities", initial)

    def covariance_at(self, index: int, parameter_covariance, initial_covariance=None):
        """Project schedule and optional initial-state covariance at one sample."""

        if type(index) is not int or index < 0 or index >= len(self.times_s):
            raise IndexError("sample index is outside the maneuver propagation")
        covariance = validate_covariance(parameter_covariance, self.sensitivities.shape[2], name="maneuver covariance")
        result = self.sensitivities[index] @ covariance @ self.sensitivities[index].T
        if initial_covariance is not None:
            initial = validate_covariance(initial_covariance, 6, name="initial covariance")
            result = result + self.initial_sensitivities[index] @ initial @ self.initial_sensitivities[index].T
        result = validate_covariance(result, 6, name="maneuver prediction covariance").copy()
        result.setflags(write=False)
        return result


def _acceleration_difference(
    before_state: np.ndarray,
    after_state: np.ndarray,
    derivative: Callable[[float, np.ndarray], Sequence[float]],
    time_s: float,
) -> np.ndarray:
    before = np.asarray(derivative(time_s, before_state), dtype=float)
    after = np.asarray(derivative(time_s, after_state), dtype=float)
    if before.shape != (6,) or after.shape != (6,) or not np.all(np.isfinite([before, after])):
        raise ValueError("derivative callback must return finite six-state derivatives")
    return before - after


def event_state_jacobian(
    event: ManeuverEvent,
    before_state: Sequence[float],
    after_state: Sequence[float],
    *,
    derivative: Callable[[float, np.ndarray], Sequence[float]] | None = None,
) -> np.ndarray:
    """Map event solve-for errors to the state immediately after the event.

    The first three columns map inertial delta-v components.  The optional
    fourth column maps an event-time error and is the difference between the
    pre- and post-event dynamics.
    """

    before = _state(before_state, "before_state")
    after = _state(after_state, "after_state")
    columns = [np.vstack((np.zeros((3, 3)), np.eye(3)))]
    if event.time_sigma_s > 0.0:
        if derivative is None:
            raise ValueError("derivative is required for timing sensitivity")
        columns.append(_acceleration_difference(before, after, derivative, event.time_s)[:, None])
    return np.column_stack(columns)


def maneuver_covariance_at(
    event_jacobian: Sequence[Sequence[float]],
    parameter_covariance: Sequence[Sequence[float]],
    downstream_transition: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Transport event execution covariance to a later state."""

    jacobian = np.asarray(event_jacobian, dtype=float)
    if jacobian.ndim != 2 or jacobian.shape[0] != _STATE or not np.all(np.isfinite(jacobian)):
        raise ValueError("event_jacobian must have shape (6, parameters)")
    covariance = validate_covariance(parameter_covariance, jacobian.shape[1], name="event parameter covariance")
    transition = np.eye(_STATE) if downstream_transition is None else np.asarray(downstream_transition, dtype=float)
    if transition.shape != (_STATE, _STATE) or not np.all(np.isfinite(transition)):
        raise ValueError("downstream_transition must be a finite six-by-six matrix")
    mapped = transition @ jacobian
    return validate_covariance(mapped @ covariance @ mapped.T, _STATE, name="maneuver state covariance").copy()


def propagate_with_maneuvers(
    initial_state: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    schedule: ManeuverSchedule,
    propagate: Callable[[np.ndarray, float, float], Sequence[float]],
) -> np.ndarray:
    """Propagate a state through scheduled instantaneous impulses."""

    state = _state(initial_state)
    if not np.isfinite(start_time_s) or not np.isfinite(end_time_s) or end_time_s < start_time_s:
        raise ValueError("invalid propagation interval")
    return _propagate_samples(state, start_time_s, [end_time_s], schedule, propagate)[0]


def _propagate_samples(initial_state, start_time_s, sample_times, schedule, propagate):
    """Propagate samples while consuming each event exactly once."""

    samples = np.asarray(sample_times, dtype=float)
    if samples.ndim != 1 or not len(samples) or not np.all(np.isfinite(samples)) or np.any(np.diff(samples) <= 0):
        raise ValueError("sample_times must be finite and strictly increasing")
    if samples[0] < start_time_s:
        raise ValueError("sample time precedes propagation start")
    if schedule.events and schedule.events[0].time_s < start_time_s:
        raise ValueError("maneuver event precedes propagation start")
    state = _state(initial_state)
    current = float(start_time_s)
    event_index = 0
    while event_index < len(schedule.events) and schedule.events[event_index].time_s < current:
        event_index += 1
    result = []
    for sample_time in samples:
        while event_index < len(schedule.events) and schedule.events[event_index].time_s <= sample_time:
            event = schedule.events[event_index]
            if event.time_s >= current:
                if event.time_s > current:
                    state = _state(propagate(state, event.time_s - current, current))
                state = state.copy()
                state[3:] += event.delta_v_km_s
                current = event.time_s
            event_index += 1
        if sample_time > current:
            state = _state(propagate(state, sample_time - current, current))
        current = float(sample_time)
        result.append(state.copy())
    return np.asarray(result)


def propagate_maneuver_sensitivities(
    initial_state: Sequence[float],
    start_time_s: float,
    sample_times_s: Sequence[float],
    schedule: ManeuverSchedule,
    propagate: Callable[[np.ndarray, float, float], Sequence[float]],
    *,
    parameter_steps: Sequence[float] | None = None,
    initial_steps: Sequence[float] | None = None,
) -> ManeuverPropagation:
    """Evaluate an ONP schedule and complete event/initial-state maps.

    ``propagate`` is the native ONP callback with signature
    ``(state, duration_s, epoch_s)``. Central differences are intentionally
    taken around the complete schedule, so the map includes the pre-event
    trajectory, the impulse, and all downstream propagation.
    """

    initial = _state(initial_state)
    if not np.isfinite(start_time_s):
        raise ValueError("start_time_s must be finite")
    times = np.asarray(sample_times_s, dtype=float).reshape(-1)
    if not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("sample_times_s must be finite and strictly increasing")
    if times[0] < start_time_s:
        raise ValueError("sample time precedes propagation start")
    nominal = _propagate_samples(initial, start_time_s, times, schedule, propagate)
    values = schedule.values()
    if parameter_steps is None:
        steps = np.where(np.array([name.endswith("time_s") for name in schedule.parameter_names]), 1.0e-3, 1.0e-8)
    else:
        steps = np.asarray(parameter_steps, dtype=float).reshape(-1)
    if steps.shape != values.shape or not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        raise ValueError("parameter_steps must be finite and positive per schedule parameter")
    sensitivity = np.empty((len(times), 6, len(values)))
    for index, step in enumerate(steps):
        if schedule.parameter_names[index].endswith(".time_s") and np.any(np.abs(times - values[index]) <= step):
            raise ValueError("Timing perturbation straddles a measurement epoch")
        delta = np.zeros_like(values)
        delta[index] = step
        plus = _propagate_samples(initial, start_time_s, times, schedule.at(values + delta), propagate)
        minus = _propagate_samples(initial, start_time_s, times, schedule.at(values - delta), propagate)
        sensitivity[:, :, index] = (plus - minus) / (2.0 * step)
    if initial_steps is None:
        initial_delta = np.array([1.0e-5] * 3 + [1.0e-8] * 3)
    else:
        initial_delta = np.asarray(initial_steps, dtype=float).reshape(-1)
    if initial_delta.shape != (6,) or not np.all(np.isfinite(initial_delta)) or np.any(initial_delta <= 0):
        raise ValueError("initial_steps must contain six finite positive values")
    initial_sensitivity = np.empty((len(times), 6, 6))
    for index, step in enumerate(initial_delta):
        plus_state = initial.copy()
        minus_state = initial.copy()
        plus_state[index] += step
        minus_state[index] -= step
        plus = _propagate_samples(plus_state, start_time_s, times, schedule, propagate)
        minus = _propagate_samples(minus_state, start_time_s, times, schedule, propagate)
        initial_sensitivity[:, :, index] = (plus - minus) / (2.0 * step)
    return ManeuverPropagation(times, nominal, sensitivity, initial_sensitivity)


def detect_unscheduled_maneuvers(
    times_s: Sequence[float],
    state_residuals: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[Sequence[float]]],
    *,
    threshold_sigma: float = 5.0,
    minimum_separation_s: float = 60.0,
) -> tuple[dict[str, object], ...]:
    """Detect isolated state jumps using whitened residuals.

    This is a candidate generator.  It reports candidates for subsequent OD
    recovery and never removes observations or silently changes a trajectory.
    """

    times = np.asarray(times_s, dtype=float).reshape(-1)
    residuals = np.asarray(state_residuals, dtype=float)
    covariances = np.asarray(covariance, dtype=float)
    if times.ndim != 1 or len(times) < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times_s must be finite and strictly increasing")
    if residuals.shape != (len(times), _STATE) or not np.all(np.isfinite(residuals)):
        raise ValueError("state_residuals must have shape (time, 6)")
    if covariances.shape == (len(times), _STATE, _STATE):
        for item in covariances:
            validate_covariance(item, _STATE, name="state covariance")
        full_covariance = None
    elif covariances.shape == (len(times) * _STATE, len(times) * _STATE):
        validate_covariance(covariances, len(times) * _STATE, name="state covariance")
        for index in range(len(times)):
            block = covariances[index * _STATE : (index + 1) * _STATE, index * _STATE : (index + 1) * _STATE]
            validate_covariance(block, _STATE, name="state covariance block")
        full_covariance = covariances
    else:
        raise ValueError("covariance must have shape (time, 6, 6) or (time*6, time*6)")
    if (
        not np.isfinite(threshold_sigma)
        or threshold_sigma <= 0
        or not np.isfinite(minimum_separation_s)
        or minimum_separation_s < 0
    ):
        raise ValueError("invalid detection thresholds")
    candidates = []
    for index in range(1, len(times)):
        jump = residuals[index] - residuals[index - 1]
        if full_covariance is None:
            cov = covariances[index] + covariances[index - 1]
        else:
            current = slice(index * _STATE, (index + 1) * _STATE)
            previous = slice((index - 1) * _STATE, index * _STATE)
            cov = full_covariance[current, current] + full_covariance[previous, previous]
            cov -= full_covariance[current, previous] + full_covariance[previous, current]
        cov = validate_covariance(cov, _STATE, name="jump covariance")
        score, rank = _whitened_score(jump, cov)
        if score < threshold_sigma:
            continue
        if candidates and times[index] - float(candidates[-1]["time_s"]) < minimum_separation_s:
            if score > float(candidates[-1]["score_sigma"]):
                candidates[-1] = {
                    "time_s": float(times[index]),
                    "score_sigma": score,
                    "rank": rank,
                    "delta_v_km_s": jump[3:].tolist(),
                    "index": index,
                }
            continue
        candidates.append(
            {
                "time_s": float(times[index]),
                "score_sigma": score,
                "delta_v_km_s": jump[3:].tolist(),
                "index": index,
                "rank": rank,
            }
        )
    return tuple(candidates)


def recover_maneuver(
    times_s: Sequence[float],
    state_residuals: Sequence[Sequence[float]],
    covariance: Sequence[Sequence[Sequence[float]]],
    candidate: dict[str, object],
) -> ManeuverEvent:
    """Form a bounded event candidate from a detected post-fit state jump."""

    raw_index = candidate.get("index", None)
    if type(raw_index) is not int:
        raise ValueError("candidate index must be an integer")
    index = raw_index
    residuals = np.asarray(state_residuals, dtype=float)
    covariances = np.asarray(covariance, dtype=float)
    times = np.asarray(times_s, dtype=float).reshape(-1)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
        or index <= 0
        or index >= len(times)
        or residuals.shape != (len(times), _STATE)
        or not np.all(np.isfinite(residuals))
    ):
        raise ValueError("candidate index does not match residual history")
    candidate_time = candidate.get("time_s", None)
    try:
        candidate_time = float(candidate_time)
    except (TypeError, ValueError) as exc:
        raise ValueError("candidate time must match the indexed residual epoch") from exc
    if not np.isfinite(candidate_time) or abs(candidate_time - times[index]) > 1.0e-9:
        raise ValueError("candidate time must match the indexed residual epoch")
    if covariances.shape == (len(times), _STATE, _STATE):
        for item in covariances:
            validate_covariance(item, _STATE, name="state covariance")
        cov = covariances[index] + covariances[index - 1]
    elif covariances.shape == (len(times) * _STATE, len(times) * _STATE):
        validate_covariance(covariances, len(times) * _STATE, name="state covariance")
        for block_index in range(len(times)):
            block = covariances[
                block_index * _STATE : (block_index + 1) * _STATE, block_index * _STATE : (block_index + 1) * _STATE
            ]
            validate_covariance(block, _STATE, name="state covariance block")
        current = slice(index * _STATE, (index + 1) * _STATE)
        previous = slice((index - 1) * _STATE, index * _STATE)
        cov = covariances[current, current] + covariances[previous, previous]
        cov -= covariances[current, previous] + covariances[previous, current]
    else:
        raise ValueError("covariance must have shape (time, 6, 6) or (time*6, time*6)")
    delta = residuals[index] - residuals[index - 1]
    covariance_jump = validate_covariance(cov, _STATE, name="jump covariance")
    return ManeuverEvent(
        candidate_time,
        delta[3:],
        covariance_jump[3:, 3:],
        identifier=f"recovered_{index}",
    )


def _whitened_score(residual: np.ndarray, covariance: np.ndarray) -> tuple[float, int]:
    """Return RMS whitened residual and effective covariance rank."""

    sigma = np.sqrt(np.diag(covariance))
    if np.any(residual[sigma == 0]):
        raise ValueError("nonzero maneuver jump has zero covariance")
    sigma[sigma == 0] = 1.0
    correlation = covariance / np.outer(sigma, sigma)
    values, vectors = np.linalg.eigh(0.5 * (correlation + correlation.T))
    keep = values > len(sigma) * np.finfo(float).eps * values[-1]
    rank = int(np.count_nonzero(keep))
    normalized = residual / sigma
    if np.linalg.norm(vectors[:, ~keep].T @ normalized) > 1e-10 * np.linalg.norm(normalized):
        raise ValueError("nonzero maneuver jump in a zero covariance direction")
    if not rank:
        return 0.0, 0
    projected = vectors[:, keep].T @ normalized
    score = float(np.sqrt(np.sum(projected**2 / values[keep]) / rank))
    return score, rank


def fit_maneuver_parameters(
    names: Sequence[str],
    linearization: Sequence[float],
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    observed: Sequence[float],
    computed: Sequence[float],
    design: Sequence[Sequence[float]],
    *,
    sigma: Sequence[float] | float,
) -> ArcCalibration:
    """Fit event parameters through the shared Gaussian arc calibrator."""

    return calibrate_arc(
        names,
        linearization,
        prior_mean,
        prior_covariance,
        observed,
        computed,
        design,
        sigma=sigma,
    )


def fit_maneuver_schedule(
    schedule: ManeuverSchedule,
    observed: Sequence[float],
    computed: Sequence[float],
    design: Sequence[Sequence[float]],
    *,
    sigma: Sequence[float] | float,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
) -> ArcCalibration:
    """Fit schedule parameters with the shared correlated-prior calibrator."""

    linearization = schedule.values()
    if not len(linearization):
        raise ValueError("cannot fit an empty maneuver schedule")
    mean = linearization if prior_mean is None else np.asarray(prior_mean, dtype=float)
    covariance = schedule.covariance() if prior_covariance is None else np.asarray(prior_covariance, dtype=float)
    return calibrate_arc(
        schedule.parameter_names,
        linearization,
        mean,
        covariance,
        observed,
        computed,
        design,
        sigma=sigma,
    )


__all__ = [
    "ManeuverEvent",
    "ManeuverPropagation",
    "ManeuverSchedule",
    "detect_unscheduled_maneuvers",
    "event_state_jacobian",
    "fit_maneuver_parameters",
    "maneuver_covariance_at",
    "propagate_with_maneuvers",
    "propagate_maneuver_sensitivities",
    "recover_maneuver",
    "fit_maneuver_schedule",
]
