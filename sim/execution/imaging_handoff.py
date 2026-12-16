"""Filtered orbit-knowledge handoff into a deterministic EO decision.

This module is the small execution owner for the v1.6 imaging continuity
study.  It deliberately composes existing OEL owners: the Cartesian EKF/RTS
implementation supplies the filtered estimate, :class:`OrbitPropagator`
supplies truth and forecast dynamics, and ``sim.imaging.geometry`` supplies
Earth-fixed target and pointing geometry.  The truth trajectory is never
installed as navigation knowledge.

The study is a reproducible synthetic control, not an operational image
quality or orbit-accuracy claim.  It distinguishes a physical visibility
failure from a knowledge-induced pointing failure and records the filtered
state product used at the phase boundary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.sequential_od import SequentialODConfig, run_sequential_orbit_od
from sim.execution.confidence_continuity import (
    FILTERED_ESTIMATE_STATE_ORDER,
    consume_filtered_estimate_bundle,
    make_filtered_estimate_bundle,
    validate_filtered_estimate_bundle,
)
from sim.execution.confidence_software_state import (
    SoftwareStateOwner,
    capture_software_state,
)
from sim.imaging.geometry import EarthPoint, ImagingPointing, compute_pointing, evaluate_point_geometry
from sim.observations import ObservationPacket
from sim.utils.geodesy import ecef_to_geodetic_deg_km

SCHEMA = "oel.imaging_continuity.v1"
OBJECT_ID = "eo_spacecraft"
INITIAL_JD_UTC = 2460000.5
MANEUVER_TIME_S = 240.0
HANDOFF_TIME_S = 420.0
EXTRA_PASS_TIME_S = 840.0
IMAGE_START_S = 900.0
IMAGE_END_S = 940.0
TARGET_EPOCH_S = 920.0
FOV_HALF_ANGLE_RAD = 8.0e-4
STATE_ORDER = tuple(FILTERED_ESTIMATE_STATE_ORDER)


class ImagingHandoffError(ValueError):
    """The synthetic EO continuity study cannot satisfy its contract."""


@dataclass(frozen=True)
class ImagingDecision:
    """The observable decision for one navigation-knowledge case."""

    case_id: str
    passed: bool
    target_in_footprint: bool
    acquisition_time_s: float | None
    pointing_error_rad: float | None
    pointing_margin_rad: float | None
    uncertainty_margin_rad: float | None
    failure_class: str | None
    physical_visibility: bool
    future_smoothed_state_used: bool = False


class _EstimatorMemory:
    """Minimal explicit snapshot owner for the filtered EKF memory ledger."""

    implementation_id = "oel.imaging_continuity.ekf_memory.v1"

    def __init__(self, *, update_count: int, estimator: str = "ekf") -> None:
        self.estimator = estimator
        self.update_count = int(update_count)
        self.smoothing_available = False

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "update_count": self.update_count,
            "smoothing_available": self.smoothing_available,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.estimator = str(state["estimator"])
        self.update_count = int(state["update_count"])
        self.smoothing_available = bool(state["smoothing_available"])


def _finite_state(value: Sequence[float], *, name: str = "state") -> np.ndarray:
    state = np.asarray(value, dtype=float).reshape(-1)
    if state.size != 6 or not np.all(np.isfinite(state)):
        raise ImagingHandoffError(f"{name} must contain six finite ECI components")
    return state


def _propagate_history(
    *,
    initial_state: Sequence[float],
    times_s: Sequence[float],
    maneuver_time_s: float | None = None,
    maneuver_delta_v_km_s: Sequence[float] | None = None,
    state_provider_id: str,
) -> tuple[np.ndarray, AnalysisHistory]:
    """Propagate through the maintained OEL ONP owner with explicit events."""

    times = np.asarray(times_s, dtype=float).reshape(-1)
    if times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ImagingHandoffError("history times must be finite and strictly increasing")
    state = _finite_state(initial_state)
    delta_v = (
        np.zeros(3, dtype=float)
        if maneuver_delta_v_km_s is None
        else np.asarray(maneuver_delta_v_km_s, dtype=float).reshape(-1)
    )
    if delta_v.size != 3 or not np.all(np.isfinite(delta_v)):
        raise ImagingHandoffError("maneuver_delta_v_km_s must be a finite three-vector")
    if maneuver_time_s is not None and (
        not np.isfinite(maneuver_time_s) or maneuver_time_s < times[0] or maneuver_time_s > times[-1]
    ):
        raise ImagingHandoffError("maneuver_time_s must lie inside the retained history")
    propagator = OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="python")
    context = OrbitContext(EARTH_MU_KM3_S2, mass_kg=250.0)
    environment: dict[str, Any] = {}
    if maneuver_time_s is not None:
        if not np.any(np.abs(times - maneuver_time_s) <= 1e-12):
            raise ImagingHandoffError("maneuver epoch must coincide with a sample")
        if abs(times[0] - maneuver_time_s) <= 1e-12:
            state = state.copy()
            state[3:] += delta_v
    states = np.empty((times.size, 6), dtype=float)
    states[0] = state
    for index in range(1, times.size):
        start = float(times[index - 1])
        end = float(times[index])
        state = propagator.propagate(state, end - start, start, np.zeros(3), environment, context)
        if maneuver_time_s is not None and abs(end - float(maneuver_time_s)) <= 1.0e-12:
            state = state.copy()
            state[3:] += delta_v
        states[index] = state
    history = AnalysisHistory(
        object_id=OBJECT_ID,
        product_kind="onp_imaging_continuity",
        state_provider_id=state_provider_id,
        frame="eci",
        initial_jd_utc=INITIAL_JD_UTC,
        times_s=times,
        position_eci_km=states[:, :3],
        velocity_eci_km_s=states[:, 3:],
        frame_model="simple_gmst",
        time_scale_model="utc_only",
    )
    return states, history


def _truth_history() -> tuple[np.ndarray, AnalysisHistory]:
    times = np.arange(0.0, IMAGE_END_S + 10.0, 10.0, dtype=float)
    return _propagate_history(
        initial_state=(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        times_s=times,
        maneuver_time_s=MANEUVER_TIME_S,
        maneuver_delta_v_km_s=(0.0, 0.02, 0.0),
        state_provider_id="truth:simulator",
    )


def _measurement_rows(
    truth_states: np.ndarray,
    truth_times_s: np.ndarray,
    *,
    fit_epochs_s: Sequence[float],
    noise_scale_km: float,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows: list[dict[str, Any]] = []
    selected_states: list[np.ndarray] = []
    covariance = np.diag([noise_scale_km**2] * 3 + [(noise_scale_km / 1000.0) ** 2] * 3)
    for index, epoch in enumerate(fit_epochs_s):
        sample = int(np.searchsorted(truth_times_s, float(epoch)))
        if sample >= truth_times_s.size or abs(float(truth_times_s[sample]) - float(epoch)) > 1.0e-12:
            raise ImagingHandoffError("tracking fit epochs must coincide with truth samples")
        selected = truth_states[sample].copy()
        selected_states.append(selected)
        # A fixed, seeded draw is evidence of a modeled measurement stream;
        # the generator state is transferred in the handoff below.
        noise = np.hstack((rng.normal(0.0, noise_scale_km, 3), rng.normal(0.0, noise_scale_km / 1000.0, 3)))
        observed = selected + noise
        rows.append(
            {
                "kind": "pv",
                "measurement_id": f"eo-fit-{index}",
                "time_s": float(epoch - fit_epochs_s[0]),
                "position_eci_km": observed[:3].tolist(),
                "velocity_eci_km_s": observed[3:].tolist(),
                "uncertainty": {"matrix": covariance.tolist()},
            }
        )
    return rows, np.asarray(selected_states, dtype=float)


def fit_filtered_estimate(
    truth_states: np.ndarray,
    truth_times_s: np.ndarray,
    *,
    output_dir: str | Path | None = None,
    rng: np.random.Generator | None = None,
    fit_epochs_s: Sequence[float] = (300.0, 360.0, 420.0),
    measurement_noise_km: float = 0.5,
) -> dict[str, Any]:
    """Fit a deliberately short synthetic PV arc with OEL's EKF owner."""

    generator = np.random.default_rng(160003) if rng is None else rng
    rows, selected_truth = _measurement_rows(
        truth_states,
        truth_times_s,
        fit_epochs_s=fit_epochs_s,
        noise_scale_km=float(measurement_noise_km),
        rng=generator,
    )
    initial = selected_truth[0] + np.array([4.0, -4.0, 4.0, 0.004, -0.004, 0.004])
    initial_covariance = np.diag([16.0, 16.0, 16.0, 0.004**2, 0.004**2, 0.004**2])
    result = run_sequential_orbit_od(
        ObservationPacket({"object_id": OBJECT_ID, "frame": "ECI", "observations": rows}),
        initial_state_eci_km_s=initial,
        initial_covariance=initial_covariance,
        config=SequentialODConfig(
            numeric_backend="python",
            integration_substep_s=10.0,
            reinitialize_after_maneuver=False,
            innovation_gate_probability=0.999,
        ),
        propagator=OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="python"),
        orbit_context=OrbitContext(EARTH_MU_KM3_S2, mass_kg=250.0),
        truth_states_eci_km_s=selected_truth,
        output_dir=output_dir,
    )
    filtered = result["records"][-1]
    return {
        "result": result,
        "filtered_state": np.asarray(filtered["filtered_state"], dtype=float),
        "filtered_covariance": np.asarray(filtered["filtered_covariance"], dtype=float),
        "last_incorporated_observation_s": float(fit_epochs_s[-1]),
        "measurement_timing": {
            "time_scale": "UTC",
            "epoch_s": [float(value) for value in fit_epochs_s],
            "cadence_s": [float(b - a) for a, b in zip(fit_epochs_s, fit_epochs_s[1:])],
        },
        "fit_observation_count": len(rows),
        "fit_epochs_s": [float(value) for value in fit_epochs_s],
        "measurement_noise_km": float(measurement_noise_km),
        "selected_truth": selected_truth,
    }


def _history_from_segment(state: Sequence[float], times_s: Sequence[float], *, provider: str) -> AnalysisHistory:
    _, history = _propagate_history(initial_state=state, times_s=times_s, state_provider_id=provider)
    return history


def _transport(state, covariance, start_s, end_s):
    model = AugmentedONPDynamics(
        propagator=OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="python"),
        context=OrbitContext(EARTH_MU_KM3_S2, mass_kg=250.0),
        environment={},
        step_s=10.0,
    )
    _, phi, noise = model.predict(state, start_s, end_s - start_s)
    return phi @ np.asarray(covariance) @ phi.T + noise


def _apply_extra_pass(
    state_at_handoff: np.ndarray,
    covariance: np.ndarray,
    *,
    times_s: np.ndarray,
    truth_history: AnalysisHistory,
    observation_noise_km: float,
    bias_km: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate the consumer, then assimilate a declared extra PV pass."""

    states, _ = _propagate_history(initial_state=state_at_handoff, times_s=times_s, state_provider_id="estimate:extra")
    index = int(np.searchsorted(times_s, EXTRA_PASS_TIME_S))
    if index >= times_s.size or abs(float(times_s[index]) - EXTRA_PASS_TIME_S) > 1.0e-12:
        raise ImagingHandoffError("extra-pass epoch must coincide with the consumer history")
    true = _finite_state(
        np.hstack(
            (
                truth_history.state_at(EXTRA_PASS_TIME_S).position_eci_km,
                truth_history.state_at(EXTRA_PASS_TIME_S).velocity_eci_km_s,
            )
        ),
        name="truth extra-pass state",
    )
    observed = true + np.array(
        [
            observation_noise_km,
            -observation_noise_km,
            observation_noise_km,
            observation_noise_km / 1000.0,
            -observation_noise_km / 1000.0,
            observation_noise_km / 1000.0,
        ]
    )
    if not np.isfinite(bias_km) or not np.isfinite(observation_noise_km) or observation_noise_km <= 0:
        raise ImagingHandoffError("expected finite bias and positive observation noise")
    observed[:3] += bias_km
    measurement_covariance = np.diag([observation_noise_km**2] * 3 + [(observation_noise_km / 1000.0) ** 2] * 3)
    prior = _transport(state_at_handoff, covariance, times_s[0], EXTRA_PASS_TIME_S)
    gain = np.linalg.solve(prior + measurement_covariance, prior.T).T
    updated = states[index] + gain @ (observed - states[index])
    residual = np.eye(6) - gain
    updated_covariance = residual @ prior @ residual.T + gain @ measurement_covariance @ gain.T
    states[index] = updated
    # Continue from the post-update state, retaining the explicit observation
    # boundary rather than retroactively changing earlier navigation commands.
    if index + 1 < times_s.size:
        continued, _ = _propagate_history(
            initial_state=updated, times_s=times_s[index:], state_provider_id="estimate:extra"
        )
        states[index:] = continued
    return states, 0.5 * (updated_covariance + updated_covariance.T)


def _state_history_from_array(states: np.ndarray, times_s: np.ndarray, provider: str) -> AnalysisHistory:
    return AnalysisHistory(
        object_id=OBJECT_ID,
        product_kind="onp_imaging_continuity",
        state_provider_id=provider,
        frame="eci",
        initial_jd_utc=INITIAL_JD_UTC,
        times_s=np.asarray(times_s, dtype=float),
        position_eci_km=np.asarray(states, dtype=float)[:, :3],
        velocity_eci_km_s=np.asarray(states, dtype=float)[:, 3:],
        frame_model="simple_gmst",
        time_scale_model="utc_only",
    )


def _target_from_truth(truth_history: AnalysisHistory, epoch_s: float) -> EarthPoint:
    frame = frame_context_from_mapping({}, jd_utc_start=INITIAL_JD_UTC, source="imaging_continuity")
    state = truth_history.state_at(epoch_s)
    from sim.imaging.geometry import _earth_relative_state

    observer, _ = _earth_relative_state(state, frame)
    # Choose the geodetic subpoint of the truth spacecraft at the scheduled
    # epoch.  This is a target definition, not a navigation observation.
    radius_projected = observer / np.linalg.norm(observer) * 6378.137
    latitude, longitude, _altitude = ecef_to_geodetic_deg_km(radius_projected)
    return EarthPoint(latitude, longitude, point_id="scheduled_target")


def evaluate_imaging_decision(
    *,
    truth_history: AnalysisHistory,
    estimate_history: AnalysisHistory,
    target: EarthPoint,
    covariance: np.ndarray | None,
    case_id: str,
    image_start_s: float = IMAGE_START_S,
    image_end_s: float = IMAGE_END_S,
    fov_half_angle_rad: float = FOV_HALF_ANGLE_RAD,
) -> ImagingDecision:
    """Score achieved target inclusion using truth geometry and commanded pointing."""

    frame = frame_context_from_mapping({}, jd_utc_start=INITIAL_JD_UTC, source="imaging_continuity")
    times = np.arange(float(image_start_s), float(image_end_s) + 0.5, 1.0)
    if times.size == 0 or image_end_s <= image_start_s:
        raise ImagingHandoffError("imaging window must be positive")
    covariance_array = None if covariance is None else np.asarray(covariance, dtype=float)
    if covariance_array is not None and covariance_array.shape != (6, 6):
        raise ImagingHandoffError("imaging covariance must be 6x6")
    observations: list[tuple[float, float, float]] = []
    physical_visible = False
    for time_s in times:
        physical = evaluate_point_geometry(truth_history, frame, target, float(time_s), ImagingPointing.nadir())
        physical_visible = physical_visible or bool(physical.visible)
        if not physical.visible:
            continue
        pointing = compute_pointing(estimate_history, frame, float(time_s), ImagingPointing.target_track(target))
        error = float(np.arccos(np.clip(pointing.boresight_ecef @ physical.line_of_sight_ecef, -1.0, 1.0)))
        sigma_angle = 0.0
        if covariance_array is not None:
            sigma_position_km = float(np.sqrt(max(float(np.linalg.eigvalsh(covariance_array[:3, :3]).max()), 0.0)))
            sigma_angle = float(np.arctan2(3.0 * sigma_position_km, max(physical.range_km, 1.0e-12)))
        observations.append((float(time_s), error, float(fov_half_angle_rad) - error - sigma_angle))
    if observations:
        first = next((row for row in observations if row[1] <= float(fov_half_angle_rad)), None)
    else:
        first = None
    if first is not None:
        failure = None
        passed = True
    elif not physical_visible:
        failure = "physical_constraint"
        passed = False
    else:
        failure = "orbit_knowledge"
        passed = False
    best = min(observations, key=lambda row: row[1]) if observations else None
    sigma_margin = None if best is None else float(best[2])
    return ImagingDecision(
        case_id=case_id,
        passed=passed,
        target_in_footprint=first is not None,
        acquisition_time_s=None if first is None else first[0],
        pointing_error_rad=None if best is None else best[1],
        pointing_margin_rad=None if best is None else float(fov_half_angle_rad) - best[1],
        uncertainty_margin_rad=sigma_margin,
        failure_class=failure,
        physical_visibility=physical_visible,
    )


def _decision_payload(decision: ImagingDecision) -> dict[str, Any]:
    return {
        "case_id": decision.case_id,
        "passed": decision.passed,
        "target_in_footprint": decision.target_in_footprint,
        "acquisition_time_s": decision.acquisition_time_s,
        "pointing_error_rad": decision.pointing_error_rad,
        "pointing_margin_rad": decision.pointing_margin_rad,
        "uncertainty_margin_rad": decision.uncertainty_margin_rad,
        "failure_class": decision.failure_class,
        "physical_visibility": decision.physical_visibility,
        "future_smoothed_state_used": decision.future_smoothed_state_used,
    }


def run_imaging_handoff_study(
    output_dir: str | Path | None = None,
    *,
    extra_pass_noise_km: float = 0.02,
    future_observation_bias_km: float = 0.0,
) -> dict[str, Any]:
    """Run the complete synthetic EO handoff and decision study.

    ``future_observation_bias_km`` changes only the declared post-outage
    extra-pass observation.  It is used by the causality control to show that
    commands before that observation are unchanged.
    """

    truth_states, truth_history = _truth_history()
    truth_times = truth_history.times_s
    rng = np.random.default_rng(160003)
    fit = fit_filtered_estimate(truth_states, truth_times, rng=rng)
    memory_owner = _EstimatorMemory(update_count=fit["fit_observation_count"])
    software_state = capture_software_state(
        producer_id="imaging-filter",
        producer_sha256=hashlib.sha256(json.dumps(fit["filtered_state"].tolist()).encode()).hexdigest(),
        object_id=OBJECT_ID,
        event_id="orbit-adjustment-filtered-handoff",
        epoch_s=HANDOFF_TIME_S,
        epoch_jd_utc=INITIAL_JD_UTC + HANDOFF_TIME_S / 86400.0,
        sample_index=fit["fit_observation_count"] - 1,
        owners={"estimator": SoftwareStateOwner(memory_owner, "estimator")},
    )
    estimator_memory = software_state["components"]["estimator"]["state"]
    handoff = make_filtered_estimate_bundle(
        producer_id="imaging-filter",
        producer_sha256=software_state["producer_sha256"],
        object_id=OBJECT_ID,
        event_id="orbit-adjustment-filtered-handoff",
        epoch_s=HANDOFF_TIME_S,
        epoch_jd_utc=INITIAL_JD_UTC + HANDOFF_TIME_S / 86400.0,
        state=fit["filtered_state"],
        covariance=fit["filtered_covariance"],
        estimator_memory=estimator_memory,
        last_incorporated_observation=fit["last_incorporated_observation_s"],
        measurement_timing=fit["measurement_timing"],
        random_stream_state=rng.bit_generator.state,
        exact_continuation_supported=False,
        metadata={
            "physical_maneuver": {"time_s": MANEUVER_TIME_S, "delta_v_km_s": [0.0, 0.02, 0.0]},
            "source_estimator_state": "filtered_state_only; smoothed_state_excluded",
            "software_state_sha256": software_state["state_sha256"],
        },
    )
    checked_handoff = validate_filtered_estimate_bundle(handoff)
    consumed = consume_filtered_estimate_bundle(
        json.loads(json.dumps(handoff, allow_nan=False)), object_id=OBJECT_ID, continuation_mode="new_estimator"
    )
    consumer_times = np.arange(HANDOFF_TIME_S, IMAGE_END_S + 10.0, 10.0, dtype=float)
    split_states, split_history = _propagate_history(
        initial_state=consumed["state"],
        times_s=consumer_times,
        state_provider_id="consumer:split",
    )
    continuous_states, _ = _propagate_history(
        initial_state=fit["filtered_state"],
        times_s=consumer_times,
        state_provider_id="consumer:continuous",
    )
    extra_states, extra_covariance = _apply_extra_pass(
        consumed["state"],
        np.asarray(consumed["covariance"], dtype=float),
        times_s=consumer_times,
        truth_history=truth_history,
        observation_noise_km=float(extra_pass_noise_km),
        bias_km=float(future_observation_bias_km),
    )
    pass_index = int(np.searchsorted(consumer_times, EXTRA_PASS_TIME_S))
    prior_at_image = _transport(consumed["state"], consumed["covariance"], HANDOFF_TIME_S, TARGET_EPOCH_S)
    after_at_image = _transport(extra_states[pass_index], extra_covariance, EXTRA_PASS_TIME_S, TARGET_EPOCH_S)
    extra_history = _state_history_from_array(extra_states, consumer_times, "consumer:extra-pass")
    perfect_history = _state_history_from_array(truth_states, truth_times, "navigation:perfect-knowledge")
    target = _target_from_truth(truth_history, TARGET_EPOCH_S)
    decisions = [
        evaluate_imaging_decision(
            truth_history=truth_history,
            estimate_history=perfect_history,
            target=target,
            covariance=None,
            case_id="perfect_knowledge",
        ),
        evaluate_imaging_decision(
            truth_history=truth_history,
            estimate_history=split_history,
            target=target,
            covariance=prior_at_image,
            case_id="estimated_knowledge",
        ),
        evaluate_imaging_decision(
            truth_history=truth_history,
            estimate_history=extra_history,
            target=target,
            covariance=after_at_image,
            case_id="estimated_knowledge_extra_pass",
        ),
    ]
    blocked_target = EarthPoint(-45.0, 0.0, point_id="physically_blocked_target")
    decisions.append(
        evaluate_imaging_decision(
            truth_history=truth_history,
            estimate_history=perfect_history,
            target=blocked_target,
            covariance=None,
            case_id="physical_visibility_control",
        )
    )
    split_delta = np.max(np.abs(split_states - continuous_states), axis=1)
    pre_extra_times = consumer_times[consumer_times < EXTRA_PASS_TIME_S]
    alternate_states, _ = _apply_extra_pass(
        consumed["state"],
        np.asarray(consumed["covariance"]),
        times_s=consumer_times,
        truth_history=truth_history,
        observation_noise_km=float(extra_pass_noise_km),
        bias_km=float(future_observation_bias_km) + 0.25,
    )
    alternate = _compare_commands(consumer_times, extra_states, alternate_states, target)
    report = {
        "schema": SCHEMA,
        "study": "orbit_estimate_carried_into_imaging_mission",
        "constants": {
            "initial_jd_utc": INITIAL_JD_UTC,
            "maneuver_time_s": MANEUVER_TIME_S,
            "handoff_time_s": HANDOFF_TIME_S,
            "outage": {"start_s": HANDOFF_TIME_S, "end_s": EXTRA_PASS_TIME_S},
            "extra_pass_time_s": EXTRA_PASS_TIME_S,
            "image_window_s": [IMAGE_START_S, IMAGE_END_S],
            "target_epoch_s": TARGET_EPOCH_S,
            "fov_half_angle_rad": FOV_HALF_ANGLE_RAD,
        },
        "truth": {
            "provider": "sim.dynamics.orbit.propagator.OrbitPropagator",
            "state_frame": "ECI",
            "state_order": list(STATE_ORDER),
            "maneuver_applied_once": True,
            "truth_not_used_as_navigation": True,
        },
        "fit": {
            "estimator": "sim.estimation.sequential_od.run_sequential_orbit_od",
            "fit_epochs_s": fit["fit_epochs_s"],
            "fit_observation_count": fit["fit_observation_count"],
            "measurement_noise_km": fit["measurement_noise_km"],
            "filtered_state": fit["filtered_state"].tolist(),
            "filtered_covariance": fit["filtered_covariance"].tolist(),
            "smoothed_state_excluded": True,
        },
        "handoff": {
            "bundle": checked_handoff,
            "consumer": consumed,
            "continuation_mode": consumed["continuation_mode"],
            "information_loss": consumed["information_loss"],
            "exact_continuation_claim": False,
            "unsupported_mapping_control": "covered_by_consumer_contract",
        },
        "decisions": [_decision_payload(row) for row in decisions],
        "verification": {
            "continuous_vs_split_status": "passed" if float(split_delta.max(initial=0.0)) <= 1.0e-12 else "failed",
            "continuous_vs_split_max_state_delta": float(split_delta.max(initial=0.0)),
            "continuous_vs_split_tolerance": 1.0e-12,
            "future_observation_causality": {
                **alternate,
                "status": "passed" if _causal(alternate) else "failed",
                "added_bias_km": 0.25,
                "future_observation_bias_km": float(future_observation_bias_km),
                "compared_through_s": float(pre_extra_times[-1]),
            },
            "knowledge_failure_separate_from_physical": (
                next(row.failure_class for row in decisions if row.case_id == "estimated_knowledge")
                == "orbit_knowledge"
                and next(row.failure_class for row in decisions if row.case_id == "physical_visibility_control")
                == "physical_constraint"
            ),
            "future_smoothed_state_used": False,
        },
        "limitations": [
            "Angular uncertainty uses the covariance transported to the central target epoch for the whole window.",
            "Synthetic PV observations and a bounded two-body truth arc; no operational accuracy claim.",
            "The target and FOV are deterministic engineering fixtures, not calibrated payload performance.",
            "The filter covariance is a local estimate and is not an independent accuracy enclosure.",
        ],
    }
    if output_dir is not None:
        path = Path(output_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        (path / "imaging_handoff_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report


def _compare_commands(times, first, second, target):
    frame = frame_context_from_mapping({}, jd_utc_start=INITIAL_JD_UTC, source="imaging_continuity")
    pointing = ImagingPointing.target_track(target)

    def commands(states):
        history = _state_history_from_array(states, times, "causality")
        return np.array([compute_pointing(history, frame, float(t), pointing).boresight_ecef for t in times])

    boundary = int(np.searchsorted(times, EXTRA_PASS_TIME_S))
    a, b = commands(first), commands(second)
    return dict(
        pre_extra_max_delta=float(np.max(abs(first[:boundary] - second[:boundary]))),
        pre_command_max_delta=float(np.max(abs(a[:boundary] - b[:boundary]))),
        post_command_max_delta=float(np.max(abs(a[boundary:] - b[boundary:]))),
        command_count=boundary,
        pre_command_sha256=hashlib.sha256(a[:boundary].astype("<f8").tobytes()).hexdigest(),
    )


def _causal(row):
    return (
        row["pre_extra_max_delta"] == row["pre_command_max_delta"] == 0
        and row["command_count"] > 0
        and 0 < row["post_command_max_delta"] <= 2
    )


def run_imaging_handoff_study_in_memory_for_future_control(*, future_observation_bias_km: float) -> dict[str, float]:
    """Compare two actual measurement updates at the declared extra pass."""
    truth, history = _truth_history()
    fit = fit_filtered_estimate(truth, history.times_s)
    times = np.arange(HANDOFF_TIME_S, IMAGE_END_S + 10.0, 10.0)
    states = [
        _apply_extra_pass(
            fit["filtered_state"],
            fit["filtered_covariance"],
            times_s=times,
            truth_history=history,
            observation_noise_km=0.02,
            bias_km=bias,
        )[0]
        for bias in (0.0, future_observation_bias_km)
    ]
    return {
        "pre_extra_max_delta": _compare_commands(times, *states, _target_from_truth(history, TARGET_EPOCH_S))[
            "pre_extra_max_delta"
        ]
    }


def verify_imaging_handoff_report(path: str | Path) -> dict[str, Any]:
    """Reopen a saved study report and verify its internal decision gates."""

    report_path = Path(path).expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ImagingHandoffError("unsupported imaging continuity report schema")
    bundle = report.get("handoff", {}).get("bundle")
    validate_filtered_estimate_bundle(bundle)
    causal = report["verification"]["future_observation_causality"]
    if causal["status"] != "passed" or not _causal(causal):
        raise ImagingHandoffError("future observation control failed")
    if (
        report["verification"]["continuous_vs_split_status"] != "passed"
        or not 0 <= report["verification"]["continuous_vs_split_max_state_delta"] <= 1e-12
    ):
        raise ImagingHandoffError("continuous/split parity did not pass")
    if not report["verification"]["knowledge_failure_separate_from_physical"]:
        raise ImagingHandoffError("physical and knowledge failures were not separated")
    if report["verification"]["future_smoothed_state_used"] is not False:
        raise ImagingHandoffError("future smoothed state was used")
    return report


__all__ = [
    "SCHEMA",
    "OBJECT_ID",
    "ImagingHandoffError",
    "ImagingDecision",
    "fit_filtered_estimate",
    "evaluate_imaging_decision",
    "run_imaging_handoff_study",
    "verify_imaging_handoff_report",
]
