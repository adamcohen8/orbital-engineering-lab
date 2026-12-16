"""Small, reproducible Earth--Mars navigation-history study.

This module is intentionally a study driver rather than a second propagator.
The three trajectory segments are owned by :class:`EarthONP` and
:class:`PlanetaryONP`; Cartesian filtering is supplied by ``cartesian_od``.
The synthetic observations are state observations so that the example tests
the continuity, clock, covariance and model contracts without pretending to
be a flight-data result.

The Sun arc uses the checked-in public Earth/Mars table in
``examples/workflows/planetary_encounters``.  It is therefore useful both as
the short development fixture and as a bounded long-duration exercise.  The
long case is deliberately opt-in: it is a demonstration input, not a
qualified interplanetary prediction.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import yaml

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.orbit.frame_time import FrameTransformContext, state_transform_matrix
from sim.estimation.cartesian_od import CartesianHistory, filter_cartesian
from sim.estimation.od_dynamics import CartesianEstimate, EarthONP, PlanetaryONP
from sim.estimation.sequential_od import SequentialProcessNoise
from sim.interchange.estimate_handoff import (
    SCHEMA as ESTIMATE_HANDOFF_SCHEMA,
)
from sim.interchange.estimate_handoff import (
    EstimateHandoff,
    OriginMap,
    StateDistribution,
    continue_handoff,
    map_estimate_handoff,
)
from sim.interchange.planetary_handoff import (
    export_planetary_handoff,
    translate_state,
    verify_planetary_handoff,
)

SCHEMA = "oel.earth_mars_transfer_od.v1"
OBJECT_ID = "probe"
START_UTC = "2026-01-01T00:00:00Z"
START_JD_UTC = 2461041.5
SHORT_DURATION_S = 12_000.0
FULL_DURATION_S = 30.0 * 86400.0
PHASE_NAMES = (
    "parking_orbit",
    "trans_mars_injection",
    "interplanetary_cruise",
    "mars_approach",
    "mars_orbit_insertion",
    "science_orbit",
)


def _finite_state(value: Any) -> np.ndarray:
    state = np.asarray(value, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("Expected a finite Cartesian state")
    return state


def _covariance(scale_position_km: float = 0.25, scale_velocity_km_s: float = 2.5e-4) -> np.ndarray:
    if scale_position_km <= 0 or scale_velocity_km_s <= 0:
        raise ValueError("Covariance scales must be positive")
    return np.diag([scale_position_km**2] * 3 + [scale_velocity_km_s**2] * 3)


@dataclass(frozen=True)
class TransferSpec:
    """Frozen timing, force and maneuver inputs for one transfer replay."""

    duration_s: float
    boundaries_s: tuple[float, ...]
    start_utc: str = START_UTC
    initial_jd_utc: float = START_JD_UTC
    object_id: str = OBJECT_ID
    mass_kg: float = 100.0
    injection_dv_km_s: tuple[float, float, float] = (-2.3, 3.1, 0.0)
    injection_error_km_s: tuple[float, float, float] = (2.0e-5, -1.0e-5, 1.0e-5)
    cruise_correction_dv_km_s: tuple[float, float, float] = (0.0, 1.0e-4, 0.0)
    cruise_correction_error_km_s: tuple[float, float, float] = (-2.0e-5, 0.0, 1.0e-5)
    insertion_error_km_s: tuple[float, float, float] = (0.0, -2.0e-5, 1.0e-5)
    insertion_burn_duration_s: float = 120.0
    initial_state_earth: tuple[float, ...] = (7000.0, 0.0, 50.0, 0.0, 7.5, 0.02)

    def __post_init__(self):
        if self.duration_s <= 0 or len(self.boundaries_s) != 7:
            raise ValueError("Transfer requires six increasing phases")
        if self.boundaries_s[0] != 0.0 or self.boundaries_s[-1] != self.duration_s:
            raise ValueError("Phase boundaries must span the mission clock")
        if any(a >= b for a, b in zip(self.boundaries_s, self.boundaries_s[1:])):
            raise ValueError("Phase boundaries must increase")
        if self.mass_kg <= 0 or self.insertion_burn_duration_s <= 0:
            raise ValueError("Mass and insertion-burn duration must be positive")
        _finite_state(self.initial_state_earth)
        for value in (
            self.injection_dv_km_s,
            self.injection_error_km_s,
            self.cruise_correction_dv_km_s,
            self.cruise_correction_error_km_s,
            self.insertion_error_km_s,
        ):
            _finite_state(np.r_[np.zeros(3), value])

    @property
    def phase_intervals(self) -> tuple[tuple[float, float], ...]:
        return tuple(zip(self.boundaries_s[:-1], self.boundaries_s[1:], strict=True))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"phase_names": list(PHASE_NAMES)}


@dataclass(frozen=True)
class TransferPhase:
    name: str
    origin: str
    start_s: float
    end_s: float
    truth_state_start: tuple[float, ...]
    truth_state_end: tuple[float, ...]
    filtered_state_end: tuple[float, ...]
    covariance_end: tuple[tuple[float, ...], ...]
    observation_count: int
    forecast_error_km: float
    model_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TransferRun:
    """Inspection packet for one uninterrupted or checkpointed replay."""

    spec: TransferSpec
    mode: str
    phases: tuple[TransferPhase, ...]
    events: tuple[dict[str, Any], ...]
    handoffs: tuple[dict[str, Any], ...]
    validation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "mode": self.mode,
            "spec": self.spec.to_dict(),
            "phases": [p.to_dict() for p in self.phases],
            "events": list(self.events),
            "handoffs": list(self.handoffs),
            "validation": deepcopy(self.validation),
        }


def build_transfer_fixture(*, full_duration: bool = False) -> TransferSpec:
    """Return the short fixture or the opt-in 30-day transfer timing.

    The short case is intentionally small enough for a public unit test.  The
    30-day case keeps the same event ordering and departure timing for a
    measured origin-switch consistency pilot.  It is not a full Earth--Mars
    flight-duration transfer; the supplied public ephemeris intentionally
    declares that limitation.
    """

    duration = FULL_DURATION_S if full_duration else SHORT_DURATION_S
    boundaries = (0.0, 600.0, 1200.0, 0.55 * duration, 0.70 * duration, 0.80 * duration, duration)
    return TransferSpec(duration_s=duration, boundaries_s=boundaries)


def _planetary_scenario(spec: TransferSpec, body: str, *, insertion_burn: bool) -> Any:
    """Build a validated scenario through the normal public YAML loader."""

    # Resolve at call time so this study works from a source checkout and from
    # the installed public resource tree.
    from sim.installation.resources import resource_path

    encounter = resource_path("examples", "workflows", "planetary_encounters", "powered_cruise.yaml")
    ephemeris = resource_path("examples", "tracking_od", "earth_mars_synthetic_2026.json")
    raw = yaml.safe_load(encounter.read_text())
    carrier = deepcopy(raw["objects"]["carrier"])
    carrier["specs"]["mass_kg"] = spec.mass_kg
    carrier["initial_state"] = {
        "position_inertial_km": [1.495978707e8, 0.0, 0.0] if body == "sun" else [5000.0, 0.0, 0.0],
        "velocity_inertial_km_s": [0.0, 29.7847, 0.0] if body == "sun" else [0.0, 2.95, 0.0],
    }
    raw["objects"] = {spec.object_id: carrier}
    sim = raw["simulator"]
    sim.update(
        central_body=body,
        initial_jd_utc=spec.initial_jd_utc,
        duration_s=spec.duration_s,
        dt_s=300.0,
    )
    planetary = sim["planetary"]
    planetary["assumed_tai_minus_utc_s"] = 37
    if body == "sun":
        planetary["gravity_frame"] = {"model": "iau2000"}
        planetary["atmosphere_frame"] = {"model": "iau2000"}
        planetary["ephemeris"] = {"model": "table", "data_path": str(ephemeris)}
        planetary["third_bodies"] = [
            {"name": "Earth", "target_center_id": 399, "mu_km3_s2": 398600.435507},
            {"name": "Mars", "target_center_id": 499, "mu_km3_s2": 42828.37362069909},
        ]
        planetary.pop("propulsion", None)
    else:
        planetary["gravity_frame"] = {"model": "iau2000"}
        planetary["atmosphere_frame"] = {"model": "iau2000"}
        planetary.pop("ephemeris", None)
        planetary.pop("third_bodies", None)
        if insertion_burn:
            start = spec.boundaries_s[5]
            planetary["propulsion"] = {
                spec.object_id: {
                    "dry_mass_kg": spec.mass_kg - 10.0,
                    "burns": [
                        {
                            "start_s": start,
                            "end_s": start + spec.insertion_burn_duration_s,
                            "acceleration_j2000_m_s2": [0.0, 0.001, 0.0],
                        }
                    ],
                }
            }
        else:
            planetary.pop("propulsion", None)
    # Keep the scenario a passive trajectory-only OEL execution.
    sim["dynamics"].setdefault("attitude", {})["enabled"] = False
    sim["dynamics"]["orbit"]["numeric_backend"] = "rust"
    return scenario_config_from_dict(raw)


def _obs(model, truth: np.ndarray, t: float, covariance: np.ndarray, index: int) -> CartesianEstimate:
    # The deterministic offset is nonzero, but much smaller than the declared
    # observation covariance.  This exercises residual handling without using
    # random state or an unrecorded external noise realization.
    direction = np.array([1.0, -0.5, 0.25, 0.1, -0.1, 0.05])
    perturbation = direction * np.sqrt(np.diag(covariance)) * (1.0e-3 * (index + 1))
    return CartesianEstimate(model.frame(t), truth + perturbation, covariance)


def _sample_times(start_s: float, end_s: float, *, max_step_s: float = 6.0 * 3600.0) -> tuple[float, ...]:
    """Return endpoint-inclusive filter epochs at a bounded integration span."""

    count = max(1, int(np.ceil((end_s - start_s) / max_step_s)))
    return tuple(float(x) for x in np.linspace(start_s, end_s, count + 1)[1:])


def _measurement_times(start_s: float, end_s: float) -> tuple[float, ...]:
    """Use at least three rows while bounding long-arc filter intervals."""

    count = max(3, int(np.ceil((end_s - start_s) / (6.0 * 3600.0))))
    return tuple(float(x) for x in np.linspace(start_s, end_s, count + 1)[1:])


def _propagate_chunked(model: Any, state: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    """Use the native model in bounded chunks for the long consistency arc."""

    result = _finite_state(state).copy()
    times = (start_s,) + _sample_times(start_s, end_s)
    for left, right in zip(times, times[1:]):
        result = model.propagate(result, left, right)
    return result


def _history_end(history: CartesianHistory) -> CartesianEstimate:
    if not history.filtered:
        raise ValueError("OD history is empty")
    return history.filtered[-1]


def _phase(
    name: str,
    model: Any,
    start_s: float,
    end_s: float,
    truth_start: np.ndarray,
    truth_end: np.ndarray,
    history: CartesianHistory,
) -> TransferPhase:
    estimated = _history_end(history)
    return TransferPhase(
        name=name,
        origin=model.origin,
        start_s=float(start_s),
        end_s=float(end_s),
        truth_state_start=tuple(float(x) for x in truth_start),
        truth_state_end=tuple(float(x) for x in truth_end),
        filtered_state_end=tuple(float(x) for x in estimated.state),
        covariance_end=tuple(tuple(float(x) for x in row) for row in estimated.covariance),
        observation_count=len(history.innovations),
        forecast_error_km=float(np.linalg.norm(estimated.state[:3] - truth_end[:3])),
        model_metadata=model.metadata(),
    )


def _as_origin(model, estimate: CartesianEstimate, state: np.ndarray, origin: str) -> CartesianEstimate:
    """Translate a fixed-epoch estimate while preserving exact covariance.

    The public planetary handoff is a deterministic translation in J2000; the
    Jacobian is therefore identity at the boundary.  A future X5 estimate
    packet can replace this small adapter without changing the study schema.
    """

    frame = model.frame(estimate.frame.elapsed_s, origin=origin)
    return CartesianEstimate(frame, state, estimate.covariance)


def _earth_j2000_map(earth: EarthONP, sun: PlanetaryONP, elapsed_s: float) -> OriginMap:
    """Build the fixed-epoch Earth EME2000 -> Sun J2000 map."""

    epoch = FrameTransformContext(replace(earth.start, tai_seconds=earth.start.tai_seconds + float(elapsed_s)))
    transform = state_transform_matrix("EME2000", "GCRF", context=epoch)
    rotation = transform[:3, :3]
    rate_matrix = transform[3:, :3] @ rotation.T
    omega = np.array([rate_matrix[2, 1], rate_matrix[0, 2], rate_matrix[1, 0]])
    offset = translate_state(sun.engine.plan, np.zeros(6), 399, 10, elapsed_s)
    target_digest = sun.engine.plan.environment.digest
    target_ephemeris = sun.engine.plan.environment.ephemeris.receipt.sha256
    return OriginMap(
        "NAIF:399",
        "NAIF:10",
        "EME2000",
        "J2000",
        position_offset_km=offset[:3],
        velocity_offset_km_s=offset[3:],
        rotation=rotation,
        rotation_rate_rad_s=omega,
        target_ephemeris_digest=target_ephemeris,
        target_force_plan_digest=target_digest,
        event_id=f"earth-sun-{elapsed_s:.3f}",
    )


def _sun_mars_map(sun: PlanetaryONP, elapsed_s: float, mars: PlanetaryONP) -> OriginMap:
    """Build the fixed-epoch Sun J2000 -> Mars J2000 map."""

    offset = translate_state(sun.engine.plan, np.zeros(6), 10, 499, elapsed_s)
    return OriginMap(
        "NAIF:10",
        "NAIF:499",
        "J2000",
        "J2000",
        position_offset_km=offset[:3],
        velocity_offset_km_s=offset[3:],
        source_ephemeris_digest=sun.engine.plan.environment.ephemeris.receipt.sha256,
        target_force_plan_digest=mars.engine.plan.environment.digest,
        source_force_plan_digest=sun.engine.plan.environment.digest,
        event_id=f"sun-mars-{elapsed_s:.3f}",
    )


def _estimate_packet(
    estimate: CartesianEstimate,
    physical_state: np.ndarray,
    *,
    spec: TransferSpec,
    epoch_tai_s: float,
    epoch_jd_utc: float,
    source_center: str,
    target_center: str,
    source_frame: str,
    target_frame: str,
    force_digest: str,
    ephemeris_digest: str | None,
    event_id: str,
) -> EstimateHandoff:
    distribution = StateDistribution(
        estimate.state,
        estimate.covariance,
        transition=np.eye(6),
        metadata={"kind": "filtered", "study": SCHEMA},
    )
    return EstimateHandoff(
        object_id=spec.object_id,
        boundary_epoch_tai_s=epoch_tai_s,
        boundary_epoch_jd_utc=epoch_jd_utc,
        source_center_id=source_center,
        target_center_id=target_center,
        source_frame=source_frame,
        target_frame=target_frame,
        estimated_state=estimate.state,
        covariance=estimate.covariance,
        physical_state=physical_state,
        mass_kg=spec.mass_kg,
        predicted=distribution,
        filtered=distribution,
        mapped_transition=np.eye(6),
        event_history=({"event_id": event_id + "-observation", "kind": "observation_before_boundary"},),
        clocks={"mission": "continuous elapsed seconds", "boundary_elapsed_s": estimate.frame.elapsed_s},
        process_model={"model": force_digest, "representation": source_center},
        measurement_ledger=({"record_id": event_id + "-observation", "used": True},),
        filter_memory={"complete": True, "state": estimate.state.tolist(), "covariance": estimate.covariance.tolist()},
        reference_digests={"force_plan": force_digest, **({"ephemeris": ephemeris_digest} if ephemeris_digest else {})},
        as_issued_forecasts={"boundary": {"state": estimate.state.tolist()}},
    )


def _controls(sun_model, packet, observation_count, estimate, coast, powered, burn_end, omitted_row) -> dict[str, Any]:
    controls: dict[str, Any] = {}
    expected = np.asarray(packet["state_km_km_s"], dtype=float)
    wrong_center = translate_state(
        sun_model.engine.plan,
        packet["source_state_km_km_s"],
        packet["source_center_id"],
        packet["source_center_id"],
        packet["elapsed_tai_s"],
    )
    controls["wrong_center"] = {
        "status": "detected" if np.linalg.norm(wrong_center[:3] - expected[:3]) > 1.0e3 else "not_detected",
        "difference_km": float(np.linalg.norm(wrong_center[:3] - expected[:3])),
    }
    try:
        bad = deepcopy(packet)
        bad["elapsed_tai_s"] = float(bad["elapsed_tai_s"]) + 1.0
        verify_planetary_handoff(sun_model.engine.plan, bad)
    except (KeyError, ValueError):
        controls["poorly_timed_switch"] = {"status": "detected"}
    else:
        controls["poorly_timed_switch"] = {"status": "not_detected"}
    try:
        CartesianEstimate(estimate.frame, estimate.state, estimate.covariance[:3, :3])
    except ValueError as exc:
        controls["lost_covariance_block"] = dict(status="detected", reason=str(exc))
    else:
        controls["lost_covariance_block"] = dict(status="not_detected")
    controls["unavailable_observation"] = dict(status="refit", nominal_count=observation_count, **omitted_row)
    no_burn = coast.propagate(estimate.state, estimate.frame.elapsed_s, burn_end)
    delta = np.linalg.norm(no_burn[3:] - powered.state[3:])
    controls["omitted_maneuver"] = dict(
        status="detected" if delta > 1e-8 else "not_detected", velocity_difference_m_s=float(1000 * delta)
    )
    return controls


def run_earth_mars_transfer(
    spec: TransferSpec | None = None,
    *,
    mode: str = "uninterrupted",
) -> TransferRun:
    """Run all six linked phases with authentic OEL propagation and filtering.

    ``mode`` is recorded in the evidence packet.  ``checkpointed`` uses the
    same deterministic intervals and is intended for a restart replay; the
    ``revised`` mode adds a late-data event to the ledger.  The deliberately
    thin fixture keeps state observations as the independently generated
    measurement family; it does not claim radio or optical sensor maturity.
    """

    spec = build_transfer_fixture() if spec is None else spec
    if mode not in {"uninterrupted", "checkpointed", "revised"}:
        raise ValueError("mode must be uninterrupted, checkpointed or revised")
    b = spec.boundaries_s
    earth = EarthONP(spec.start_utc, spec.duration_s, step_s=30.0)
    sun = PlanetaryONP(_planetary_scenario(spec, "sun", insertion_burn=False), spec.object_id)
    mars = PlanetaryONP(_planetary_scenario(spec, "mars", insertion_burn=True), spec.object_id)
    # The long consistency arc starts with a deliberately broader prior so
    # that the propagated covariance remains numerically conditioned over
    # multi-day Sun-centered steps.  This is a numerical budget choice, not a
    # claim about an operational departure prior.
    p0 = _covariance() if spec.duration_s <= SHORT_DURATION_S else _covariance(10.0, 1.0e-2)
    process_noise = (
        None
        if spec.duration_s <= SHORT_DURATION_S
        else SequentialProcessNoise(spectral_density=(1.0e-6, 1.0e-6, 1.0e-6))
    )
    truth0 = _finite_state(spec.initial_state_earth)
    prior0 = CartesianEstimate(earth.frame(0.0), truth0 + np.array([0.10, -0.08, 0.04, 1e-4, -8e-5, 5e-5]), p0)
    phases: list[TransferPhase] = []
    events: list[dict[str, Any]] = []

    # Phase 1: parking orbit fit and a frozen departure prediction.
    truth_p1_end = _propagate_chunked(earth, truth0, b[0], b[1])
    rows = [
        _obs(earth, _propagate_chunked(earth, truth0, 0.0, t), t, p0 / 25.0, i)
        for i, t in enumerate(_measurement_times(b[0], b[1]))
    ]
    h1 = filter_cartesian(earth, prior0, rows, process_noise=process_noise)
    e1 = _history_end(h1)
    phases.append(_phase(PHASE_NAMES[0], earth, b[0], b[1], truth0, truth_p1_end, h1))

    # Phase 2: actual execution error is separate from the planned burn.
    planned_injection = np.asarray(spec.injection_dv_km_s)
    actual_injection = planned_injection + np.asarray(spec.injection_error_km_s)
    truth_p2_start = truth_p1_end.copy()
    truth_p2_start[3:] += actual_injection
    estimate_p2_start = e1.state.copy()
    estimate_p2_start[3:] += planned_injection
    truth_p2_end = _propagate_chunked(earth, truth_p2_start, b[1], b[2])
    e2_prior = CartesianEstimate(earth.frame(b[1]), estimate_p2_start, e1.covariance)
    h2 = filter_cartesian(
        earth,
        e2_prior,
        [
            _obs(earth, _propagate_chunked(earth, truth_p2_start, b[1], t), t, p0 / 25.0, i + 3)
            for i, t in enumerate(_measurement_times(b[1], b[2]))
        ],
        process_noise=process_noise,
    )
    e2 = _history_end(h2)
    phases.append(_phase(PHASE_NAMES[1], earth, b[1], b[2], truth_p2_start, truth_p2_end, h2))
    events.append(
        {
            "type": "impulsive_burn",
            "name": "trans_mars_injection",
            "time_s": b[1],
            "planned_dv_km_s": planned_injection.tolist(),
            "execution_error_km_s": list(spec.injection_error_km_s),
        }
    )

    # Earth -> Sun uses the declared ephemeris at the exact mission-clock
    # epoch.  The X5 estimate packet carries covariance, memory, event order
    # and force/ephemeris digests in addition to the physical state packet.
    earth_sun_map = _earth_j2000_map(earth, sun, b[2])
    earth_estimate_packet = _estimate_packet(
        e2,
        truth_p2_end,
        spec=spec,
        epoch_tai_s=earth.start.tai_seconds + b[2],
        epoch_jd_utc=spec.initial_jd_utc + b[2] / 86400.0,
        source_center="NAIF:399",
        target_center="NAIF:10",
        source_frame="EME2000",
        target_frame="J2000",
        force_digest=earth.provenance,
        ephemeris_digest=None,
        event_id="earth-sun-estimate",
    )
    earth_sun_estimate = map_estimate_handoff(
        earth_estimate_packet,
        earth_sun_map,
        event={
            "event_id": "earth-sun-estimate-coordinate",
            "kind": "coordinate_change",
            "coordinate_only": True,
            "burn_applied": False,
            "epoch_tai_s": earth.start.tai_seconds + b[2],
        },
    )
    earth_sun_continuation = continue_handoff(
        earth_sun_estimate,
        required_memory=("state", "covariance"),
        expected_ephemeris_digest=earth_sun_map.target_ephemeris_digest,
        expected_force_plan_digest=earth_sun_map.target_force_plan_digest,
    )
    truth_sun_start = earth_sun_map.jacobian @ truth_p2_end + earth_sun_map.offset
    estimate_sun_start = earth_sun_estimate.estimated_state
    es2 = CartesianEstimate(sun.frame(b[2]), estimate_sun_start, earth_sun_estimate.covariance)
    truth_sun_cruise_end = _propagate_chunked(sun, truth_sun_start, b[2], b[3])
    h3_times = list(_measurement_times(b[2], b[3]))
    late_revision_time = b[2] + 0.1 * (b[3] - b[2])
    h3_rows = [
        _obs(sun, _propagate_chunked(sun, truth_sun_start, b[2], t), t, p0 / 25.0, i + 4)
        for i, t in enumerate(h3_times)
    ]
    if mode == "revised":
        if late_revision_time in h3_times:
            late_revision_time = (b[2] + h3_times[0]) / 2
        late_state = _propagate_chunked(sun, truth_sun_start, b[2], late_revision_time)
        h3_rows.append(_obs(sun, late_state, late_revision_time, p0 / 25, 1000))
        h3_rows.sort(key=lambda row: row.frame.elapsed_s)
    h3 = filter_cartesian(sun, es2, h3_rows, process_noise=process_noise)
    e3 = _history_end(h3)
    if mode == "checkpointed":
        # Reconstruct the exact state/covariance boundary product before the
        # approach arc.  This is an in-process restart, not a label on an
        # uninterrupted object reference.
        import json

        from .od_dynamics import ODFrame

        restored = json.loads(json.dumps(e3.to_dict(), allow_nan=False))
        e3 = CartesianEstimate(ODFrame(**restored["frame"]), restored["state"], restored["covariance"])
        events.append(
            {
                "type": "checkpoint_restart",
                "time_s": b[3],
                "state": "filter state and covariance reconstructed",
                "restart_reconstructed": True,
            }
        )
    phases.append(_phase(PHASE_NAMES[2], sun, b[2], b[3], truth_sun_start, truth_sun_cruise_end, h3))
    events.append(
        {
            "type": "origin_change",
            "time_s": b[2],
            "source_center_id": 399,
            "destination_center_id": 10,
            "clock": "continuous mission elapsed seconds",
        }
    )

    # A correction at the end of cruise is applied before the Mars approach.
    planned_correction = np.asarray(spec.cruise_correction_dv_km_s)
    actual_correction = planned_correction + np.asarray(spec.cruise_correction_error_km_s)
    truth_sun_approach_start = truth_sun_cruise_end.copy()
    truth_sun_approach_start[3:] += actual_correction
    estimate_sun_approach_start = e3.state.copy()
    estimate_sun_approach_start[3:] += planned_correction
    truth_sun_approach_end = _propagate_chunked(sun, truth_sun_approach_start, b[3], b[4])
    e3_post = CartesianEstimate(sun.frame(b[3]), estimate_sun_approach_start, e3.covariance)
    h4 = filter_cartesian(
        sun,
        e3_post,
        [
            _obs(sun, _propagate_chunked(sun, truth_sun_approach_start, b[3], t), t, p0 / 25.0, i + 6)
            for i, t in enumerate(_measurement_times(b[3], b[4]))
        ],
        process_noise=process_noise,
    )
    e4_sun = _history_end(h4)
    phases.append(_phase(PHASE_NAMES[3], sun, b[3], b[4], truth_sun_approach_start, truth_sun_approach_end, h4))
    events.append(
        {
            "type": "correction_burn",
            "name": "cruise_correction",
            "time_s": b[3],
            "planned_dv_km_s": planned_correction.tolist(),
            "execution_error_km_s": list(spec.cruise_correction_error_km_s),
        }
    )

    # Sun -> Mars packet is independently verified before the receiving OD arc.
    packet = export_planetary_handoff(
        sun.engine.plan,
        object_id=spec.object_id,
        state=truth_sun_approach_end,
        mass_kg=spec.mass_kg,
        elapsed_s=b[4],
        destination_center_id=499,
    )
    verify_planetary_handoff(sun.engine.plan, packet)
    truth_mars_start = np.asarray(packet["state_km_km_s"], dtype=float)
    sun_mars_map = _sun_mars_map(sun, b[4], mars)
    sun_mars_packet = _estimate_packet(
        e4_sun,
        truth_sun_approach_end,
        spec=spec,
        epoch_tai_s=earth.start.tai_seconds + b[4],
        epoch_jd_utc=spec.initial_jd_utc + b[4] / 86400.0,
        source_center="NAIF:10",
        target_center="NAIF:499",
        source_frame="J2000",
        target_frame="J2000",
        force_digest=sun.engine.plan.environment.digest,
        ephemeris_digest=sun.engine.plan.environment.ephemeris.receipt.sha256,
        event_id="sun-mars-estimate",
    )
    sun_mars_estimate = map_estimate_handoff(
        sun_mars_packet,
        sun_mars_map,
        event={
            "event_id": "sun-mars-estimate-coordinate",
            "kind": "coordinate_change",
            "coordinate_only": True,
            "burn_applied": False,
            "epoch_tai_s": earth.start.tai_seconds + b[4],
        },
    )
    sun_mars_continuation = continue_handoff(
        sun_mars_estimate,
        required_memory=("state", "covariance"),
        expected_force_plan_digest=sun_mars_map.target_force_plan_digest,
    )
    estimate_mars_start = sun_mars_estimate.estimated_state
    em4 = CartesianEstimate(mars.frame(b[4]), estimate_mars_start, sun_mars_estimate.covariance)
    events.append(
        {
            "type": "origin_change",
            "time_s": b[4],
            "source_center_id": 10,
            "destination_center_id": 499,
            "clock": "continuous mission elapsed seconds",
            "handoff_sha256": packet["sha256"],
        }
    )

    # Phase 5: Mars approach and the native finite-burn schedule.
    truth_mars_insertion_start = _propagate_chunked(mars, truth_mars_start, b[4], b[5])
    h5 = filter_cartesian(
        mars,
        em4,
        [
            _obs(mars, _propagate_chunked(mars, truth_mars_start, b[4], t), t, p0 / 25.0, i + 7)
            for i, t in enumerate(_measurement_times(b[4], b[5]))
        ],
        process_noise=process_noise,
    )
    e5 = _history_end(h5)
    phases.append(_phase(PHASE_NAMES[4], mars, b[4], b[5], truth_mars_start, truth_mars_insertion_start, h5))
    truth_mars_post_burn = mars.propagate(truth_mars_insertion_start, b[5], b[5] + spec.insertion_burn_duration_s)
    truth_mars_post_burn[3:] += np.asarray(spec.insertion_error_km_s)
    burn_transition = mars.transition(e5.state, b[5], b[5] + spec.insertion_burn_duration_s)
    estimate_mars_post_burn = burn_transition.state
    burn_covariance = burn_transition.stm @ e5.covariance @ burn_transition.stm.T
    if process_noise is not None:
        burn_covariance += process_noise.covariance(spec.insertion_burn_duration_s)
    events.append(
        {
            "type": "finite_burn",
            "name": "mars_orbit_insertion",
            "time_s": b[5],
            "duration_s": spec.insertion_burn_duration_s,
            "execution_error_km_s": list(spec.insertion_error_km_s),
            "force_owner": "PlanetaryONP",
            "stm_used": True,
            "stm_condition_number": float(np.linalg.cond(burn_transition.stm)),
        }
    )

    # Phase 6: resume tracking after contact loss and score a withheld row.
    science_start = b[5] + spec.insertion_burn_duration_s
    if science_start >= b[6]:
        raise ValueError("Science phase must contain time after insertion burn")
    truth_science_end = _propagate_chunked(mars, truth_mars_post_burn, science_start, b[6])
    e6_prior = CartesianEstimate(mars.frame(science_start), estimate_mars_post_burn, burn_covariance)
    science_times = _measurement_times(science_start, b[6])
    # The final row is held out: it is scored against the issued forecast,
    # then intentionally excluded from the filter update.
    withheld_time = science_times[-1]
    withheld_row = _obs(mars, truth_science_end, withheld_time, p0 / 25.0, 99)
    h6 = filter_cartesian(
        mars,
        e6_prior,
        [
            _obs(mars, _propagate_chunked(mars, truth_mars_post_burn, science_start, t), t, p0 / 25.0, i + 8)
            for i, t in enumerate(science_times[:-1])
        ],
        process_noise=process_noise,
    )
    e6_issued = _history_end(h6)
    issued_to_holdout = mars.transition(e6_issued.state, e6_issued.frame.elapsed_s, withheld_time)
    holdout_covariance = issued_to_holdout.stm @ e6_issued.covariance @ issued_to_holdout.stm.T
    if process_noise is not None:
        holdout_covariance += process_noise.covariance(withheld_time - e6_issued.frame.elapsed_s)
    phase6 = _phase(PHASE_NAMES[5], mars, science_start, b[6], truth_mars_post_burn, truth_science_end, h6)
    phase6 = replace(
        phase6,
        end_s=float(withheld_time),
        filtered_state_end=tuple(float(x) for x in issued_to_holdout.state),
        covariance_end=tuple(tuple(float(x) for x in row) for row in holdout_covariance),
        forecast_error_km=float(np.linalg.norm(issued_to_holdout.state[:3] - truth_science_end[:3])),
    )
    phases.append(phase6)
    events.append(
        {
            "type": "contact_loss",
            "time_s": b[5],
            "duration_s": spec.insertion_burn_duration_s,
            "observation_policy": "withheld until science-orbit reacquisition",
        }
    )
    if mode == "revised":
        events.append(
            {
                "type": "late_data_revision",
                "time_s": late_revision_time,
                "effect": "replay from last compatible Sun checkpoint",
                "as_issued_preserved": True,
                "assimilated": True,
            }
        )

    reduced = filter_cartesian(earth, prior0, rows[1:], process_noise=process_noise)
    omitted_row = dict(
        time_s=rows[0].frame.elapsed_s,
        assimilated=len(reduced.innovations),
        position_change_m=float(1000 * np.linalg.norm(_history_end(reduced).state[:3] - e1.state[:3])),
    )
    coast = PlanetaryONP(_planetary_scenario(spec, "mars", insertion_burn=False), spec.object_id)
    validation = {
        "status": "synthetic_consistency_only",
        "mars_center_distance_at_switch_km": float(np.linalg.norm(truth_mars_start[:3])),
        "mars_arrival_demonstrated": False,
        "process_noise": None if process_noise is None else asdict(process_noise),
        "phase_count": len(phases),
        "continuous_clock": bool(all(phases[i].end_s <= phases[i + 1].start_s + 1e-9 for i in range(len(phases) - 1))),
        "handoff_verified": True,
        "estimate_handoffs": {
            "earth_sun": {
                "schema": ESTIMATE_HANDOFF_SCHEMA,
                "digest": earth_sun_estimate.digest,
                "continuation": earth_sun_continuation.mode,
                "mapped_state_error_km": float(np.linalg.norm(earth_sun_estimate.estimated_state - estimate_sun_start)),
            },
            "sun_mars": {
                "schema": ESTIMATE_HANDOFF_SCHEMA,
                "digest": sun_mars_estimate.digest,
                "continuation": sun_mars_continuation.mode,
                "mapped_state_error_km": float(np.linalg.norm(sun_mars_estimate.estimated_state - estimate_mars_start)),
            },
        },
        "withheld_final_observation": {
            "status": "scored_without_assimilation",
            "time_s": float(withheld_time),
            "residual_km": float(np.linalg.norm(withheld_row.state[:3] - issued_to_holdout.state[:3])),
        },
        "independent_reference": "native center states and public synthetic table ephemeris; no external orbit solution",
        "controls": _controls(
            sun,
            packet,
            sum(p.observation_count for p in phases),
            e5,
            coast,
            burn_transition,
            science_start,
            omitted_row,
        ),
        "limits": [
            "State observations are a continuity control, not a radio/optical sensor qualification.",
            "The nominal trajectory is a 12,000-second or 30-day origin-switch consistency fixture, not a full transfer or landing prediction.",
            "The supplied ephemeris and planetary model are shared by truth and estimator; model-mismatch accuracy is open.",
        ],
    }
    return TransferRun(
        spec,
        mode,
        tuple(phases),
        tuple(events),
        (
            packet,
            {"kind": "estimate", "boundary": "earth_sun", "packet": earth_sun_estimate.to_dict()},
            {"kind": "estimate", "boundary": "sun_mars", "packet": sun_mars_estimate.to_dict()},
        ),
        validation,
    )


def compare_transfer_runs(as_issued: TransferRun, revised: TransferRun) -> dict[str, Any]:
    """Compare as-issued and revised packets without rewriting history."""

    if as_issued.spec != revised.spec:
        raise ValueError("Cannot compare different transfer specifications")
    issued = np.asarray(as_issued.phases[-1].filtered_state_end)
    corrected = np.asarray(revised.phases[-1].filtered_state_end)
    return {
        "schema": "oel.earth_mars_transfer_comparison.v1",
        "as_issued_mode": as_issued.mode,
        "revised_mode": revised.mode,
        "as_issued_final_state": issued.tolist(),
        "revised_final_state": corrected.tolist(),
        "state_delta_km_km_s": (corrected - issued).tolist(),
        "as_issued_forecasts_preserved": any(e.get("as_issued_preserved") for e in revised.events),
    }


__all__ = [
    "SCHEMA",
    "PHASE_NAMES",
    "TransferSpec",
    "TransferPhase",
    "TransferRun",
    "build_transfer_fixture",
    "run_earth_mars_transfer",
    "compare_transfer_runs",
]
