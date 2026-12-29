"""Forecast-covariance degradation and recovery studies.

The owner composes OEL's native ``OrbitPropagator``, ``AugmentedONPDynamics``
and sequential EKF/RTS implementation into a small, inspectable degradation
study.  It deliberately keeps the truth model, estimator model, observations,
covariance, filtered/smoothed histories and untouched holdout forecast
separate.  A single arc is diagnostic evidence; it is not covariance
qualification.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.estimation.augmented_dynamics import AugmentedONPDynamics, AugmentedParameter
from sim.estimation.covariance import validate_covariance
from sim.estimation.forecast_verification import score_forecast
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    predict_sequential_state_covariance,
    run_sequential_orbit_od,
)
from sim.observations import ingest_observations
from sim.security.output_writes import mkdir_output, write_output_text

SCHEMA = "oel.covariance_degradation.v1"


class CovarianceDegradationError(ValueError):
    """Raised for an invalid degradation study or incomplete evidence."""


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise CovarianceDegradationError(f"{field} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CovarianceDegradationError(f"{field} must be finite.") from exc
    if not math.isfinite(result):
        raise CovarianceDegradationError(f"{field} must be finite.")
    return result


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CovarianceDegradationError(f"{field} must be non-empty text.")
    return value.strip()


def _vec3(value: Any, field: str) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise CovarianceDegradationError(f"{field} must be a finite three-vector.")
    return tuple(float(item) for item in array)


def _matrix(value: Any, shape: tuple[int, int], field: str) -> tuple[tuple[float, ...], ...]:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise CovarianceDegradationError(f"{field} must have shape {shape} and contain finite values.")
    return tuple(tuple(float(item) for item in row) for row in array)


def _covariance(value: Any, shape: tuple[int, int], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise CovarianceDegradationError(f"{field} must have shape {shape} and contain finite values.")
    try:
        validate_covariance(array, shape[0], name=field)
    except ValueError as exc:
        raise CovarianceDegradationError(str(exc)) from exc
    return array


def _intervals(value: Sequence[Sequence[float]], field: str) -> tuple[tuple[float, float], ...]:
    result = []
    for interval in value:
        if len(interval) != 2:
            raise CovarianceDegradationError(f"{field} intervals require start and end.")
        start, end = (_finite(item, field) for item in interval)
        if end <= start:
            raise CovarianceDegradationError(f"{field} interval end must be after start.")
        result.append((start, end))
    return tuple(sorted(result))


@dataclass(frozen=True)
class CovarianceDegradationCase:
    """One frozen failure/degradation envelope."""

    case_id: str
    outage_intervals: tuple[tuple[float, float], ...] = ()
    station_failure_intervals: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    maneuver_time_s: float | None = None
    maneuver_delta_v_km_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    maneuver_execution_covariance_km2_s2: tuple[tuple[float, ...], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    maneuver_state_cross_covariance: tuple[tuple[float, ...], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    force_truth_model: str = "two_body"
    force_estimator_model: str = "two_body"
    clock_failure_start_s: float | None = None
    clock_bias_s: float = 0.0
    clock_drift_s_per_s: float = 0.0
    position_limit_m: float = 100.0
    covariance_3sigma_limit_m: float = 100.0
    recovery_consecutive_samples: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _text(self.case_id, "case_id"))
        object.__setattr__(self, "outage_intervals", _intervals(self.outage_intervals, "outage_intervals"))
        normalized_failures = {}
        for station_id, intervals in self.station_failure_intervals.items():
            normalized_failures[_text(station_id, "station_failure_intervals station")] = _intervals(
                intervals, "station_failure_intervals"
            )
        object.__setattr__(self, "station_failure_intervals", normalized_failures)
        if self.maneuver_time_s is not None:
            object.__setattr__(self, "maneuver_time_s", _finite(self.maneuver_time_s, "maneuver_time_s"))
            if self.maneuver_time_s <= 0.0:
                raise CovarianceDegradationError("maneuver_time_s must be positive.")
        object.__setattr__(self, "maneuver_delta_v_km_s", _vec3(self.maneuver_delta_v_km_s, "maneuver_delta_v_km_s"))
        q = _covariance(self.maneuver_execution_covariance_km2_s2, (3, 3), "maneuver_execution_covariance_km2_s2")
        cross = np.asarray(self.maneuver_state_cross_covariance, dtype=float)
        if cross.shape != (6, 3) or not np.all(np.isfinite(cross)):
            raise CovarianceDegradationError("maneuver_state_cross_covariance must have shape (6, 3).")
        # Joint PSD depends on the caller's physical six-state prior, which is
        # intentionally not part of this case declaration.  Validate the
        # complete normalized block at run time after the actual initial
        # covariance is supplied; an identity block here has arbitrary units
        # and can accept/reject the wrong cross terms.
        object.__setattr__(
            self, "maneuver_execution_covariance_km2_s2", _matrix(q, (3, 3), "maneuver_execution_covariance_km2_s2")
        )
        object.__setattr__(
            self, "maneuver_state_cross_covariance", _matrix(cross, (6, 3), "maneuver_state_cross_covariance")
        )
        truth_model = _text(self.force_truth_model, "force_truth_model").lower()
        estimator_model = _text(self.force_estimator_model, "force_estimator_model").lower()
        if truth_model not in {"two_body", "j2"} or estimator_model not in {"two_body", "j2"}:
            raise CovarianceDegradationError("force models must be 'two_body' or 'j2'.")
        object.__setattr__(self, "force_truth_model", truth_model)
        object.__setattr__(self, "force_estimator_model", estimator_model)
        if self.clock_failure_start_s is not None:
            object.__setattr__(
                self, "clock_failure_start_s", _finite(self.clock_failure_start_s, "clock_failure_start_s")
            )
        object.__setattr__(self, "clock_bias_s", _finite(self.clock_bias_s, "clock_bias_s"))
        object.__setattr__(self, "clock_drift_s_per_s", _finite(self.clock_drift_s_per_s, "clock_drift_s_per_s"))
        object.__setattr__(self, "position_limit_m", _finite(self.position_limit_m, "position_limit_m"))
        object.__setattr__(
            self, "covariance_3sigma_limit_m", _finite(self.covariance_3sigma_limit_m, "covariance_3sigma_limit_m")
        )
        if self.position_limit_m <= 0.0 or self.covariance_3sigma_limit_m <= 0.0:
            raise CovarianceDegradationError("degradation limits must be positive.")
        if isinstance(self.recovery_consecutive_samples, bool) or int(self.recovery_consecutive_samples) < 1:
            raise CovarianceDegradationError("recovery_consecutive_samples must be positive.")
        object.__setattr__(self, "recovery_consecutive_samples", int(self.recovery_consecutive_samples))


@dataclass(frozen=True)
class CovarianceDegradationResult:
    case_id: str
    report: Mapping[str, Any]
    forecast: Mapping[str, Any]
    breach_and_recovery: Mapping[str, Any]
    evidence_status: str
    output_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "case_id": self.case_id,
            "report": dict(self.report),
            "forecast": dict(self.forecast),
            "breach_and_recovery": dict(self.breach_and_recovery),
            "evidence_status": self.evidence_status,
            "output_dir": self.output_dir,
        }


def _truth_model(
    case: CovarianceDegradationCase,
    *,
    estimator: bool,
    step_s: float,
    mass_kg: float,
    numeric_backend: str,
    acceleration_density=(0.0, 0.0, 0.0),
):
    model_name = case.force_estimator_model if estimator else case.force_truth_model
    plugins = [j2_plugin] if model_name == "j2" else []
    propagator = OrbitPropagator(integrator="rk4", plugins=plugins, numeric_backend=numeric_backend)
    context = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=mass_kg)
    if case.maneuver_time_s is None:
        return propagator, context, None
    parameters = tuple(
        AugmentedParameter(
            name=name,
            kind="execution_error",
            unit="km/s",
            step=1.0e-7,
        )
        for name in ("burn_dvx", "burn_dvy", "burn_dvz")
    )
    control = {
        "schema": "oel.tracking_maneuvers.v1",
        "commands": [
            {
                "id": "degradation-burn",
                "time_s": case.maneuver_time_s,
                "delta_v_eci_km_s": list(case.maneuver_delta_v_km_s),
                "correction_slots": [p.name for p in parameters],
                # The joint prior already includes the execution covariance.
                # Independent event noise here would inject it a second time.
            }
        ],
    }
    model = AugmentedONPDynamics(
        propagator=propagator,
        context=context,
        environment={},
        parameters=parameters,
        step_s=step_s,
        maneuver_control=control,
        acceleration_spectral_density=acceleration_density,
    )
    return propagator, context, model


def _propagate_series(state: np.ndarray, times: np.ndarray, *, propagator, context, model=None) -> np.ndarray:
    current = np.asarray(state, dtype=float).copy()
    if len(times) == 0:
        return np.empty((0, current.size), dtype=float)
    result = [current.copy()]
    previous = float(times[0])
    for time_s in times[1:]:
        dt = float(time_s - previous)
        if model is not None:
            current = np.asarray(model.propagate_mean(current, previous, dt), dtype=float)
        else:
            elapsed = 0.0
            while elapsed < dt - 1.0e-12:
                step = min(10.0, dt - elapsed)
                current = propagator.propagate(current, step, previous + elapsed, np.zeros(3), {}, context)
                elapsed += step
        result.append(current.copy())
        previous = float(time_s)
    return np.asarray(result)


def _interval_active(time_s: float, intervals: Sequence[Sequence[float]]) -> bool:
    return any(float(left) <= time_s < float(right) for left, right in intervals)


def _build_packet(
    times: np.ndarray,
    truth_states: np.ndarray,
    *,
    case: CovarianceDegradationCase,
    station_ids: Sequence[str],
    rng: np.random.Generator,
    position_sigma_km: float,
    velocity_sigma_km_s: float,
) -> Any:
    rows = []
    for index, (time_s, state) in enumerate(zip(times, truth_states, strict=True)):
        station_id = str(station_ids[index % len(station_ids)])
        station_failed = _interval_active(float(time_s), case.station_failure_intervals.get(station_id, ()))
        outage = _interval_active(float(time_s), case.outage_intervals)
        unavailable = bool(station_failed or outage)
        clock_offset = 0.0
        if case.clock_failure_start_s is not None and float(time_s) >= case.clock_failure_start_s:
            clock_offset = case.clock_bias_s + case.clock_drift_s_per_s * (float(time_s) - case.clock_failure_start_s)
        measured = np.asarray(state, dtype=float).copy()
        measured[:3] += measured[3:] * clock_offset
        measured[:3] += rng.normal(0.0, position_sigma_km, 3)
        measured[3:] += rng.normal(0.0, velocity_sigma_km_s, 3)
        rows.append(
            {
                "observation_id": f"degradation:{index:04d}",
                "time_s": float(time_s),
                "position_eci_km": measured[:3].tolist(),
                "velocity_eci_km_s": measured[3:].tolist(),
                "position_sigma_km": position_sigma_km,
                "velocity_sigma_km_s": velocity_sigma_km_s,
                "source_record": {
                    "record_id": f"degradation:{index:04d}",
                    "values": {
                        "station_id": station_id,
                        "available": not unavailable,
                        "outage": outage,
                        "station_failure": station_failed,
                        "clock_offset_s": clock_offset,
                    },
                },
            }
        )
    return ingest_observations(object_id="degradation-target", observations=rows, source_label="covariance_degradation")


def _measurement_model(row: Mapping[str, Any], predicted: np.ndarray) -> Mapping[str, Any]:
    source = dict(row.get("source_record", {}) or {})
    values = dict(source.get("values", {}) or {})
    available = bool(values.get("available", True))
    observed = np.hstack((row["position_eci_km"], row["velocity_eci_km_s"])).astype(float)
    dimension = predicted.size
    jacobian = np.zeros((6, dimension), dtype=float)
    jacobian[:, :6] = np.eye(6)
    if not available:
        # Use an exact zero-information dummy row.  A merely large finite R
        # still changes the posterior at machine precision and can leak into
        # maneuver tests.  Keep the raw packet row and availability metadata
        # for audit, but make this estimator update mathematically identity.
        jacobian.fill(0.0)
        observed = np.zeros(6, dtype=float)
        covariance = np.eye(6)
        predicted_measurement = np.zeros(6, dtype=float)
        innovation = np.zeros(6, dtype=float)
        return {
            "observed": observed,
            "predicted": predicted_measurement,
            "jacobian": jacobian,
            "covariance": covariance,
            "innovation": innovation,
        }
    else:
        covariance = np.diag(
            [float(row.get("position_sigma_km", 1.0)) ** 2] * 3
            + [float(row.get("velocity_sigma_km_s", 1.0e-3)) ** 2] * 3
        )
    predicted_measurement = jacobian @ predicted
    innovation = observed - predicted_measurement
    return {
        "observed": observed,
        "predicted": predicted_measurement,
        "jacobian": jacobian,
        "covariance": covariance,
        "innovation": innovation,
    }


def _forecast_from_terminal(
    *,
    terminal_state: np.ndarray,
    terminal_covariance: np.ndarray,
    terminal_time_s: float,
    holdout_times: np.ndarray,
    propagator,
    context,
    model,
    config: SequentialODConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if model is None:
        # Use the same public prediction owner as the sequential EKF.  In
        # particular, this evaluates every STM from the state at the start of
        # the interval and applies the configured process noise exactly once;
        # propagating first and differentiating the terminal state would
        # silently linearize about the wrong trajectory.
        records = predict_sequential_state_covariance(
            terminal_state,
            terminal_covariance,
            initial_time_s=terminal_time_s,
            prediction_times_s=holdout_times,
            config=config,
            propagator=propagator,
            orbit_context=context,
        )
        return (
            np.asarray([record["state_eci_km_km_s"] for record in records], dtype=float),
            np.asarray([record["covariance_eci_km_km_s"] for record in records], dtype=float),
        )

    state = np.asarray(terminal_state, dtype=float).copy()
    covariance = np.asarray(terminal_covariance, dtype=float).copy()
    states, covariances = [], []
    previous = terminal_time_s
    for target in holdout_times:
        dt = float(target - previous)
        state, transition, process = model.predict(state, previous, dt)
        covariance = model.stabilize(transition @ covariance @ transition.T + process)
        states.append(np.asarray(state, dtype=float).copy())
        covariances.append(np.asarray(covariance, dtype=float).copy())
        previous = float(target)
    return np.asarray(states), np.asarray(covariances)


def _breach_recovery(
    rows: Sequence[Mapping[str, Any]], *, case: CovarianceDegradationCase, state_key: str
) -> dict[str, Any]:
    breached = []
    for row in rows:
        breached.append(
            bool(
                row["actual_position_error_m"] > case.position_limit_m
                or row["predicted_3sigma_m"] > case.covariance_3sigma_limit_m
            )
        )
    first_breach = next((row["time_s"] for row, flag in zip(rows, breached, strict=True) if flag), None)
    first_recovery = None
    if first_breach is not None:
        required = case.recovery_consecutive_samples
        for index in range(len(rows) - required + 1):
            if rows[index]["time_s"] <= first_breach:
                continue
            if not any(breached[index : index + required]):
                first_recovery = rows[index]["time_s"]
                break
    status = (
        "never_breached" if first_breach is None else "recovered" if first_recovery is not None else "never_recovered"
    )
    return {
        "state_kind": state_key,
        "position_limit_m": case.position_limit_m,
        "covariance_3sigma_limit_m": case.covariance_3sigma_limit_m,
        "first_tested_breach_s": first_breach,
        "first_recovery_s": first_recovery,
        "recovery_status": status,
        "tested_through_s": rows[-1]["time_s"] if rows else None,
        "tested_sample_count": len(rows),
    }


def run_covariance_degradation(
    case: CovarianceDegradationCase,
    *,
    initial_state_eci_km_s: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    times_s: Sequence[float],
    holdout_times_s: Sequence[float],
    station_ids: Sequence[str] = ("station-a", "station-b"),
    position_sigma_km: float = 0.005,
    velocity_sigma_km_s: float = 5.0e-6,
    process_noise: SequentialProcessNoise | None = None,
    seed: int = 0,
    numeric_backend: str = "rust",
    output_dir: str | Path | None = None,
) -> CovarianceDegradationResult:
    """Run one real OEL propagation/filter/smoother/degradation case."""

    from sim.numeric_backend import normalize_numeric_backend

    numeric_backend = normalize_numeric_backend(numeric_backend)
    state0 = np.asarray(initial_state_eci_km_s, dtype=float).reshape(-1)
    if state0.shape != (6,) or not np.all(np.isfinite(state0)):
        raise CovarianceDegradationError("initial_state_eci_km_s must be finite six-state data.")
    covariance0 = _covariance(initial_covariance, (6, 6), "initial_covariance")
    times = np.asarray(times_s, dtype=float).reshape(-1)
    holdout = np.asarray(holdout_times_s, dtype=float).reshape(-1)
    if times.size < 3 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise CovarianceDegradationError("times_s must contain at least three increasing finite epochs.")
    if (
        holdout.size < 1
        or not np.all(np.isfinite(holdout))
        or np.any(np.diff(holdout) <= 0.0)
        or np.any(holdout <= times[-1])
    ):
        raise CovarianceDegradationError("holdout_times_s must be increasing and strictly after the fit arc.")
    station_ids = tuple(_text(item, "station_id") for item in station_ids)
    if not station_ids:
        raise CovarianceDegradationError("At least one station is required.")
    unknown_failure_stations = sorted(set(case.station_failure_intervals) - set(station_ids))
    if unknown_failure_stations:
        raise CovarianceDegradationError(
            f"station_failure_intervals names stations not present in station_ids: {unknown_failure_stations}"
        )
    position_sigma_km = _finite(position_sigma_km, "position_sigma_km")
    velocity_sigma_km_s = _finite(velocity_sigma_km_s, "velocity_sigma_km_s")
    if position_sigma_km <= 0.0 or velocity_sigma_km_s <= 0.0:
        raise CovarianceDegradationError("measurement sigmas must be positive.")
    process = process_noise or SequentialProcessNoise(spectral_density=(1.0e-14,) * 3)
    step_s = min(10.0, float(np.min(np.diff(times))))
    truth_prop, truth_context, truth_model = _truth_model(
        case, estimator=False, step_s=step_s, mass_kg=100.0, numeric_backend=numeric_backend
    )
    if case.maneuver_time_s is not None:
        if process.model != "white_acceleration":
            raise CovarianceDegradationError("augmented maneuver transport requires white_acceleration process noise")
        if not times[0] < case.maneuver_time_s <= holdout[-1]:
            raise CovarianceDegradationError("maneuver must fall inside the propagated arc")
    est_prop, est_context, est_model = _truth_model(
        case, estimator=True, step_s=step_s, mass_kg=100.0, acceleration_density=process.spectral_density,
        numeric_backend=numeric_backend,
    )
    truth_initial = state0 if truth_model is None else np.hstack((state0, np.zeros(3)))
    if truth_model is not None:
        rng_exec = np.random.default_rng(seed + 73)
        q_exec = np.asarray(case.maneuver_execution_covariance_km2_s2, dtype=float)
        actual_execution = rng_exec.multivariate_normal(np.zeros(3), q_exec) if np.any(q_exec) else np.zeros(3)
        truth_initial[6:] = actual_execution
    truth_augmented = _propagate_series(
        truth_initial, np.concatenate((times, holdout)), propagator=truth_prop, context=truth_context, model=truth_model
    )
    truth_fit = truth_augmented[: len(times)]
    truth_holdout = truth_augmented[len(times) :]
    packet = _build_packet(
        times,
        truth_fit[:, :6],
        case=case,
        station_ids=station_ids,
        rng=np.random.default_rng(seed),
        position_sigma_km=position_sigma_km,
        velocity_sigma_km_s=velocity_sigma_km_s,
    )
    if est_model is None:
        estimator_state = state0
        estimator_covariance = covariance0
    else:
        estimator_state = np.hstack((state0, np.zeros(3)))
        cross = np.asarray(case.maneuver_state_cross_covariance, dtype=float)
        burn_cov = np.asarray(case.maneuver_execution_covariance_km2_s2, dtype=float)
        estimator_covariance = np.block([[covariance0, cross], [cross.T, burn_cov]])
        try:
            validate_covariance(estimator_covariance, 9, name="maneuver augmented initial covariance")
        except ValueError as exc:
            raise CovarianceDegradationError(str(exc)) from exc
    config = SequentialODConfig(
        estimator="ekf",
        process_noise=process,
        reinitialize_after_maneuver=False,
        numeric_backend=numeric_backend,
        maneuver_confirmation_count=2,
        maneuver_window=3,
    )
    report = run_sequential_orbit_od(
        packet,
        initial_state_eci_km_s=estimator_state,
        initial_covariance=estimator_covariance,
        config=config,
        propagator=est_prop,
        orbit_context=est_context,
        truth_states_eci_km_s=truth_fit,
        measurement_model=_measurement_model,
        measurement_model_id="covariance_degradation_cartesian_v1",
        dynamics_model=est_model,
    )
    availability_rows = []
    for packet_row in packet.observations:
        values = dict(dict(packet_row.get("source_record", {}) or {}).get("values", {}) or {})
        availability_rows.append(
            {
                "time_s": float(packet_row["time_s"]),
                "station_id": values.get("station_id"),
                "available": bool(values.get("available", True)),
                "outage": bool(values.get("outage", False)),
                "station_failure": bool(values.get("station_failure", False)),
                "clock_offset_s": float(values.get("clock_offset_s", 0.0)),
            }
        )
    for record, availability in zip(report["records"], availability_rows, strict=True):
        record["measurement_available"] = availability["available"]
        record["availability"] = availability
        if not availability["available"]:
            # The sequential owner records a zero-NIS dummy as accepted by
            # design. Re-label it in this study ledger so aggregate counts
            # cannot mistake a predict-only row for an observation.
            record["measurement_accepted"] = False
        record["measurement_update_mode"] = (
            "available_eci_cartesian" if availability["available"] else "predict_only_zero_information"
        )
        record["measurement_information_rank"] = 6 if availability["available"] else 0
    report["degradation"] = {
        "case_id": case.case_id,
        "outage_intervals": [list(item) for item in case.outage_intervals],
        "station_failure_intervals": {
            key: [list(item) for item in value] for key, value in case.station_failure_intervals.items()
        },
        "clock_failure_start_s": case.clock_failure_start_s,
        "clock_bias_s": case.clock_bias_s,
        "clock_drift_s_per_s": case.clock_drift_s_per_s,
        "force_truth_model": case.force_truth_model,
        "force_estimator_model": case.force_estimator_model,
        "maneuver_time_s": case.maneuver_time_s,
        "maneuver_execution_covariance_km2_s2": [list(row) for row in case.maneuver_execution_covariance_km2_s2],
        "maneuver_state_cross_covariance": [list(row) for row in case.maneuver_state_cross_covariance],
    }
    report["availability_summary"] = {
        "sample_count": len(availability_rows),
        "available_count": sum(item["available"] for item in availability_rows),
        "outage_count": sum(item["outage"] for item in availability_rows),
        "station_failure_count": sum(item["station_failure"] for item in availability_rows),
        "clock_affected_count": sum(abs(item["clock_offset_s"]) > 0.0 for item in availability_rows),
    }
    actual_records = [record for record in report["records"] if record["measurement_available"]]
    report["ledger_observation_count"] = len(report["records"])
    report["observation_count"] = len(actual_records)
    report["accepted_count"] = sum(bool(record["measurement_accepted"]) for record in actual_records)
    report["rejected_count"] = sum(not bool(record["measurement_accepted"]) for record in actual_records)
    finite_nis = np.asarray([record["nis"] for record in actual_records if np.isfinite(record["nis"])], dtype=float)
    report["innovation_statistics"] = {
        "nis_mean": None if finite_nis.size == 0 else float(np.mean(finite_nis)),
        "nis_median": None if finite_nis.size == 0 else float(np.median(finite_nis)),
        "nis_max": None if finite_nis.size == 0 else float(np.max(finite_nis)),
    }
    report["quality_gates"]["evidence_status"] = (
        "ready_for_statistical_campaign"
        if report["accepted_count"] > 0
        and report["covariance_checks"]["all_symmetric_psd"]
        and report["smoothing_improves_or_preserves_position_rms"]
        else "review_required"
    )
    terminal = report["records"][-1]
    filtered_state, filtered_covariance = _forecast_from_terminal(
        terminal_state=np.asarray(terminal["filtered_state"], dtype=float),
        terminal_covariance=np.asarray(terminal["filtered_covariance"], dtype=float),
        terminal_time_s=float(terminal["time_s"]),
        holdout_times=holdout,
        propagator=est_prop,
        context=est_context,
        model=est_model,
        config=config,
    )
    smoothed_state, smoothed_covariance = _forecast_from_terminal(
        terminal_state=np.asarray(terminal["smoothed_state"], dtype=float),
        terminal_covariance=np.asarray(terminal["smoothed_covariance"], dtype=float),
        terminal_time_s=float(terminal["time_s"]),
        holdout_times=holdout,
        propagator=est_prop,
        context=est_context,
        model=est_model,
        config=config,
    )
    forecast_rows = []
    for index, (time_s, truth, filtered, filt_cov, smoothed, smooth_cov) in enumerate(
        zip(
            holdout,
            truth_holdout,
            filtered_state,
            filtered_covariance,
            smoothed_state,
            smoothed_covariance,
            strict=True,
        )
    ):
        row = {
            "sample_id": f"holdout:{index:04d}",
            "time_s": float(time_s),
            "truth_state": truth[:6].tolist(),
            "filtered_state": filtered[:6].tolist(),
            "smoothed_state": smoothed[:6].tolist(),
            "filtered_covariance": filt_cov[:6, :6].tolist(),
            "smoothed_covariance": smooth_cov[:6, :6].tolist(),
            "filtered_actual_position_error_m": float(np.linalg.norm((filtered[:3] - truth[:3]) * 1000.0)),
            "smoothed_actual_position_error_m": float(np.linalg.norm((smoothed[:3] - truth[:3]) * 1000.0)),
            "filtered_predicted_3sigma_m": float(
                3.0 * np.sqrt(max(0.0, np.max(np.linalg.eigvalsh(filt_cov[:3, :3]))) * 1.0e6)
            ),
            "smoothed_predicted_3sigma_m": float(
                3.0 * np.sqrt(max(0.0, np.max(np.linalg.eigvalsh(smooth_cov[:3, :3]))) * 1.0e6)
            ),
        }
        forecast_rows.append(row)
    horizons = holdout - float(times[-1])
    forecast_filtered = score_forecast(
        times_s=holdout,
        predicted_states_km_km_s=filtered_state[:, :6],
        reference_states_km_km_s=truth_holdout[:, :6],
        forecast_origin_s=float(times[-1]),
        horizons_s=horizons,
        sample_ids=[row["sample_id"] for row in forecast_rows],
        predicted_covariances=filtered_covariance[:, :6, :6],
        fit_times_s=times,
        fit_sample_ids=[f"fit:{i:04d}" for i in range(len(times))],
    )
    forecast_smoothed = score_forecast(
        times_s=holdout,
        predicted_states_km_km_s=smoothed_state[:, :6],
        reference_states_km_km_s=truth_holdout[:, :6],
        forecast_origin_s=float(times[-1]),
        horizons_s=horizons,
        sample_ids=[row["sample_id"] for row in forecast_rows],
        predicted_covariances=smoothed_covariance[:, :6, :6],
        fit_times_s=times,
        fit_sample_ids=[f"fit:{i:04d}" for i in range(len(times))],
    )

    def fit_breach_rows(state_key: str) -> list[dict[str, float]]:
        rows = []
        for record in report["records"]:
            truth = np.asarray(record["truth_state"], dtype=float)
            state = np.asarray(record[f"{state_key}_state"], dtype=float)
            covariance = np.asarray(record[f"{state_key}_covariance"], dtype=float)
            rows.append(
                {
                    "time_s": float(record["time_s"]),
                    "actual_position_error_m": float(np.linalg.norm((state[:3] - truth[:3]) * 1000.0)),
                    "predicted_3sigma_m": float(
                        3.0 * np.sqrt(max(0.0, np.max(np.linalg.eigvalsh(covariance[:3, :3]))) * 1.0e6)
                    ),
                }
            )
        return rows

    filtered_breach_rows = fit_breach_rows("filtered") + [
        {
            "time_s": row["time_s"],
            "actual_position_error_m": row["filtered_actual_position_error_m"],
            "predicted_3sigma_m": row["filtered_predicted_3sigma_m"],
        }
        for row in forecast_rows
    ]
    smoothed_breach_rows = fit_breach_rows("smoothed") + [
        {
            "time_s": row["time_s"],
            "actual_position_error_m": row["smoothed_actual_position_error_m"],
            "predicted_3sigma_m": row["smoothed_predicted_3sigma_m"],
        }
        for row in forecast_rows
    ]
    breach = {
        "filtered": _breach_recovery(filtered_breach_rows, case=case, state_key="filtered"),
        "smoothed": _breach_recovery(smoothed_breach_rows, case=case, state_key="smoothed"),
    }
    evidence_status = (
        "completed_diagnostic" if report["quality_gates"]["covariance_symmetric_psd"] else "review_required"
    )
    result = CovarianceDegradationResult(
        case_id=case.case_id,
        report={"case": asdict(case), "filter_report": report, "fit_times_s": times.tolist()},
        forecast={"rows": forecast_rows, "filtered": forecast_filtered, "smoothed": forecast_smoothed},
        breach_and_recovery=breach,
        evidence_status=evidence_status,
        output_dir=None,
    )
    if output_dir is not None:
        destination = Path(output_dir).expanduser()
        if destination.exists() and any(destination.iterdir()):
            raise CovarianceDegradationError("output_dir must be absent or empty.")
        mkdir_output(destination)
        write_output_text(
            str(destination / "covariance_degradation_report.json"),
            json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        result = CovarianceDegradationResult(**{**asdict(result), "output_dir": str(destination)})
    return result


def run_degradation_campaign(cases: Sequence[CovarianceDegradationCase], **kwargs: Any) -> dict[str, Any]:
    """Run a deterministic case set and retain unresolved/non-recovered rows."""

    if not cases:
        raise CovarianceDegradationError("At least one degradation case is required.")
    results = [run_covariance_degradation(case, **kwargs) for case in cases]
    return {
        "schema_version": SCHEMA,
        "cases": [result.to_dict() for result in results],
        "summary": [
            {
                "case_id": result.case_id,
                "evidence_status": result.evidence_status,
                "filtered_recovery": result.breach_and_recovery["filtered"]["recovery_status"],
                "smoothed_recovery": result.breach_and_recovery["smoothed"]["recovery_status"],
            }
            for result in results
        ],
    }


__all__ = [
    "SCHEMA",
    "CovarianceDegradationCase",
    "CovarianceDegradationError",
    "CovarianceDegradationResult",
    "run_covariance_degradation",
    "run_degradation_campaign",
]
