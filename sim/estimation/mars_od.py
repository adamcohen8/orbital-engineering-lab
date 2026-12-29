"""Synthetic Mars orbit-determination study helpers.

This module deliberately keeps the observation fixture small and inspectable.
The spacecraft trajectory is always propagated by :class:`PlanetaryONP`; the
helpers here only provide a typed Mars-centred measurement geometry and route
the resulting residuals through the existing batch and sequential estimators.

The Earth-station endpoint is a declared synthetic remote endpoint in the
Mars J2000 frame.  It is useful for a repeatable development control, but it
is not an Earth ephemeris or a calibrated MRO radio record.  Real-data claims
must use the archive readers and timing/correction products separately.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from math import atan2, cos, radians, sin
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.definitions import BODIES

from .batch_least_squares import solve_batch_least_squares
from .covariance import validate_covariance
from .od_dynamics import STEPS, CartesianEstimate, PlanetaryONP, _seconds, _vector
from .od_geometry import C, solve_retarded_leg
from .parameters import EstimatedParameter, ParameterSet
from .sequential_od import (
    SequentialProcessNoise,
    _project_covariance,
    _rts_smooth,
    joseph_update,
)

_MARS = BODIES["mars"]
_ANGLE_KINDS = {"angles", "az_el"}
_VALID_KINDS = {"range", "doppler", *_ANGLE_KINDS}


def _measurement_error(kind: str, predicted: Sequence[float], observed: Sequence[float]) -> np.ndarray:
    """Return a residual with the circular azimuth/RA component unwrapped."""

    error = np.asarray(predicted, dtype=float).reshape(-1) - np.asarray(observed, dtype=float).reshape(-1)
    if kind in _ANGLE_KINDS and error.size:
        error[0] = float((error[0] + np.pi) % (2.0 * np.pi) - np.pi)
    return error


def _finite_vector(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size != size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return result


def _positive_covariance(value: Any, size: int, name: str) -> np.ndarray:
    try:
        result = validate_covariance(value, size).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive definite {size} by {size} covariance") from exc
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class MarsTrackingSite:
    """A known endpoint in the Mars J2000 frame.

    ``state_at`` returns ``[x, y, z, vx, vy, vz]`` in km and km/s.  A site
    made with :func:`mars_surface_site` additionally stores its body-fixed
    coordinates so azimuth/elevation can be computed with the native Mars
    rotation model.
    """

    name: str
    kind: str
    frame: str
    coverage_s: tuple[float, float]
    state_at: Callable[[float], np.ndarray]
    body_fixed_position_km: np.ndarray | None = None
    position_sigma_km: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("Mars tracking site name must be non-empty")
        if self.kind not in {"earth_station", "mars_surface", "relay"}:
            raise ValueError("Mars tracking site kind must be earth_station, mars_surface, or relay")
        if self.frame != "Mars/J2000/TAI":
            raise ValueError("Mars tracking sites use the explicit Mars/J2000/TAI frame")
        left, right = map(_seconds, self.coverage_s)
        if left >= right:
            raise ValueError("Mars tracking site coverage must be increasing")
        sigma = float(self.position_sigma_km)
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("site position_sigma_km must be finite and nonnegative")
        if self.body_fixed_position_km is not None:
            body = _finite_vector(self.body_fixed_position_km, 3, "body_fixed_position_km").copy()
            body.flags.writeable = False
            object.__setattr__(self, "body_fixed_position_km", body)
        object.__setattr__(self, "coverage_s", (left, right))
        object.__setattr__(self, "position_sigma_km", sigma)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def at(self, epoch_s: float) -> np.ndarray:
        epoch = _seconds(epoch_s)
        if not self.coverage_s[0] <= epoch <= self.coverage_s[1]:
            raise ValueError(f"Missing {self.name} site coverage at {epoch} s")
        return _vector(self.state_at(epoch))


@dataclass(frozen=True)
class MarsTrackingObservation:
    """One received Mars tracking measurement and its covariance."""

    measurement_id: str
    site: str
    epoch_s: float
    kind: str
    value: np.ndarray
    covariance: np.ndarray
    light_time: bool = True
    corrections: str = "GEOMETRIC"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.measurement_id).strip() or not str(self.site).strip():
            raise ValueError("Mars observations require measurement_id and site")
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"Unsupported Mars observation kind {self.kind!r}")
        dimension = 2 if self.kind in _ANGLE_KINDS else 1
        value = _finite_vector(self.value, dimension, "observation value").copy()
        covariance = _positive_covariance(self.covariance, dimension, "observation covariance")
        value.flags.writeable = False
        object.__setattr__(self, "epoch_s", _seconds(self.epoch_s))
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "metadata", dict(self.metadata))
        if not isinstance(self.light_time, (bool, np.bool_)):
            raise ValueError("light_time must be boolean")
        if self.corrections != "GEOMETRIC":
            raise ValueError("Only explicit GEOMETRIC synthetic corrections are supported")

    @property
    def dimension(self) -> int:
        return int(self.value.size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "oel.mars_tracking_observation.v1",
            "measurement_id": self.measurement_id,
            "site": self.site,
            "epoch_s": self.epoch_s,
            "kind": self.kind,
            "value": self.value.tolist(),
            "covariance": self.covariance.tolist(),
            "light_time": bool(self.light_time),
            "corrections": self.corrections,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MarsObservationPrediction:
    """Predicted value plus signal-event and visibility diagnostics."""

    value: np.ndarray
    transmit_s: float
    receive_s: float
    range_km: float
    range_rate_km_s: float
    sightline: np.ndarray
    spacecraft_state: np.ndarray
    site_state: np.ndarray
    visible: bool
    occulted: bool
    light_time_s: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite_vector(self.value, len(self.value), "predicted value"))
        object.__setattr__(self, "sightline", _finite_vector(self.sightline, 3, "sightline"))
        object.__setattr__(self, "spacecraft_state", _finite_vector(self.spacecraft_state, 6, "spacecraft_state"))
        object.__setattr__(self, "site_state", _finite_vector(self.site_state, 6, "site_state"))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "oel.mars_observation_prediction.v1",
            "value": self.value.tolist(),
            "transmit_s": self.transmit_s,
            "receive_s": self.receive_s,
            "range_km": self.range_km,
            "range_rate_km_s": self.range_rate_km_s,
            "sightline": self.sightline.tolist(),
            "spacecraft_state": self.spacecraft_state.tolist(),
            "site_state": self.site_state.tolist(),
            "visible": self.visible,
            "occulted": self.occulted,
            "light_time_s": self.light_time_s,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MarsODFitResult:
    posterior: CartesianEstimate
    parameter_values: Mapping[str, float]
    covariance: np.ndarray
    evidence: Any
    fit_observations: tuple[MarsTrackingObservation, ...]
    holdout_predictions: tuple[dict[str, Any], ...] = ()
    maneuver_epoch_s: float | None = None

    def __post_init__(self) -> None:
        covariance = np.asarray(self.covariance, dtype=float)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not np.all(np.isfinite(covariance)):
            raise ValueError("Mars fit covariance must be finite and square")
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "parameter_values", dict(self.parameter_values))
        object.__setattr__(self, "fit_observations", tuple(self.fit_observations))
        object.__setattr__(self, "holdout_predictions", tuple(self.holdout_predictions))
        if self.maneuver_epoch_s is not None:
            object.__setattr__(self, "maneuver_epoch_s", _seconds(self.maneuver_epoch_s))

    @property
    def success(self) -> bool:
        return bool(self.evidence.success)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": "oel.mars_od_fit.v1",
            "success": self.success,
            "cost": float(self.evidence.cost),
            "initial_cost": float(self.evidence.initial_cost),
            "nfev": int(self.evidence.nfev),
            "state": self.posterior.state.tolist(),
            "parameter_values": dict(self.parameter_values),
            "covariance_status": self.evidence.covariance_evidence.get("status"),
            "observability": self.evidence.diagnostics.get("observability", {}),
            "maneuver_epoch_s": self.maneuver_epoch_s,
            "holdout_predictions": list(self.holdout_predictions),
        }


@dataclass(frozen=True)
class MarsTrackingHistory:
    filtered: tuple[CartesianEstimate, ...]
    smoothed: tuple[CartesianEstimate, ...]
    innovations: tuple[np.ndarray, ...]
    normalized_innovations: tuple[np.ndarray, ...]
    predictions: tuple[MarsObservationPrediction, ...]


@dataclass(frozen=True)
class ForceSensitivityReport:
    epochs_s: tuple[float, ...]
    point_mass_acceleration_km_s2: tuple[np.ndarray, ...]
    gmm2b_acceleration_km_s2: tuple[np.ndarray, ...]
    delta_acceleration_km_s2: tuple[np.ndarray, ...]
    component_rms_km_s2: Mapping[str, float]
    truncation_position_km: Mapping[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": "oel.mars_force_sensitivity.v1",
            "epochs_s": list(self.epochs_s),
            "component_rms_km_s2": dict(self.component_rms_km_s2),
            "truncation_position_km": dict(self.truncation_position_km),
            "max_delta_acceleration_km_s2": float(
                max((np.linalg.norm(x) for x in self.delta_acceleration_km_s2), default=0.0)
            ),
        }


def mars_od_model(
    *,
    duration_s: float = 7200.0,
    gravity_model: str = "point_mass",
    max_degree: int = 20,
    initial_jd_utc: float = 2457065.5,
    initial_state: Sequence[float] = (5000.0, 0.0, 100.0, 0.0, 2.85, 0.05),
    integrator: str = "rkf78",
    step_s: float = 30.0,
):
    """Build a validated native Mars ONP model for a synthetic OD arc."""

    duration_s = _seconds(duration_s)
    if duration_s <= 0.0:
        raise ValueError("Mars OD duration must be positive")
    state = _finite_vector(initial_state, 6, "initial_state")
    if np.linalg.norm(state[:3]) <= _MARS.reference_radius_km:
        raise ValueError("Mars OD initial state must be outside the reference radius")
    if gravity_model not in {"point_mass", "gmm2b_static"}:
        raise ValueError("Mars OD gravity_model must be point_mass or gmm2b_static")
    if gravity_model == "point_mass" and max_degree != 20:
        raise ValueError("max_degree is only meaningful for gmm2b_static")
    raw_gravity = {"model": gravity_model}
    if gravity_model == "gmm2b_static":
        raw_gravity.update(max_degree=int(max_degree), max_order=int(max_degree))
    dt_s = float(step_s)
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("step_s must be finite and positive")
    # The scenario contract requires an integer-multiple duration.  The
    # planetary runtime owns integration accuracy, so using one output step
    # for a non-multiple development arc does not alter the force model.
    if abs(duration_s / dt_s - round(duration_s / dt_s)) > 1.0e-10:
        dt_s = duration_s
    raw = {
        "scenario_name": f"mars_od_{gravity_model}",
        "objects": {
            "probe": {
                "kind": "satellite",
                "runtime_profile": "trajectory_only",
                "specs": {
                    "mass_kg": 100.0,
                    "cd": 0.0,
                    "drag_area_m2": 0.0,
                    "cr": 1.2,
                    "srp_area_m2": 0.0,
                },
                "initial_state": {
                    "reference_axes": "J2000",
                    "position_inertial_km": state[:3].tolist(),
                    "velocity_inertial_km_s": state[3:].tolist(),
                },
            }
        },
        "simulator": {
            "central_body": "mars",
            "initial_jd_utc": float(initial_jd_utc),
            "duration_s": duration_s,
            "dt_s": dt_s,
            "planetary": {"gravity": raw_gravity},
            "dynamics": {"orbit": {"integrator": integrator, "numeric_backend": "rust"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }
    cfg = scenario_config_from_dict(raw)
    return PlanetaryONP(cfg, "probe")


def _surface_state(model: PlanetaryONP, body_fixed_position_km: np.ndarray, epoch_s: float) -> np.ndarray:
    frame = model.engine.plan.environment.gravity_frame
    rotation, derivative = frame.evaluate(float(epoch_s))
    position = rotation.T @ body_fixed_position_km
    velocity = rotation.T @ (-derivative @ position)
    return np.r_[position, velocity]


def mars_surface_site(
    model: PlanetaryONP,
    name: str,
    *,
    latitude_deg: float,
    longitude_deg: float,
    altitude_km: float = 0.0,
    coverage_s: tuple[float, float] | None = None,
    position_sigma_km: float = 0.01,
) -> MarsTrackingSite:
    """Create a rotating Mars surface station using the selected frame model."""

    lat, lon = radians(float(latitude_deg)), radians(float(longitude_deg))
    radius = _MARS.reference_radius_km + float(altitude_km)
    if radius < _MARS.reference_radius_km or not np.isfinite(radius):
        raise ValueError("surface altitude_km must be finite and nonnegative")
    body_fixed = np.array([radius * cos(lat) * cos(lon), radius * cos(lat) * sin(lon), radius * sin(lat)])
    coverage = (0.0, model.duration_s) if coverage_s is None else coverage_s
    return MarsTrackingSite(
        name=name,
        kind="mars_surface",
        frame="Mars/J2000/TAI",
        coverage_s=coverage,
        state_at=lambda t: _surface_state(model, body_fixed, t),
        body_fixed_position_km=body_fixed,
        position_sigma_km=position_sigma_km,
        metadata={
            "latitude_deg": float(latitude_deg),
            "longitude_deg": float(longitude_deg),
            "altitude_km": float(altitude_km),
            "rotation_frame": model.engine.plan.environment.gravity_frame.frame_id,
        },
    )


def synthetic_earth_station_site(
    name: str = "earth-dsn-synthetic",
    *,
    position_km: Sequence[float] = (2.0e4, -1.0e4, 6.0e3),
    velocity_km_s: Sequence[float] = (-0.20, 0.12, 0.04),
    coverage_s: tuple[float, float] = (0.0, 7200.0),
    position_sigma_km: float = 0.02,
) -> MarsTrackingSite:
    """Create a documented synthetic remote Earth-station endpoint.

    The linear state is intentionally not presented as a planetary ephemeris.
    It is a deterministic Earth-link geometry control until a qualified Earth
    ephemeris and station product are admitted to the Mars study.
    """

    position = _finite_vector(position_km, 3, "position_km")
    velocity = _finite_vector(velocity_km_s, 3, "velocity_km_s")
    start, stop = map(_seconds, coverage_s)
    return MarsTrackingSite(
        name=name,
        kind="earth_station",
        frame="Mars/J2000/TAI",
        coverage_s=(start, stop),
        state_at=lambda t: np.r_[position + float(t) * velocity, velocity],
        position_sigma_km=position_sigma_km,
        metadata={"ephemeris": "synthetic_linear_mars_frame", "initial_position_km": position.tolist()},
    )


def mars_relay_site(
    model: PlanetaryONP,
    name: str,
    initial_state: Sequence[float],
    *,
    coverage_s: tuple[float, float] | None = None,
    position_sigma_km: float = 0.001,
) -> MarsTrackingSite:
    """Create a known-orbit relay endpoint propagated by the native Mars ONP."""

    relay_state = _vector(initial_state).copy()
    model._check(relay_state)
    coverage = (0.0, model.duration_s) if coverage_s is None else coverage_s
    return MarsTrackingSite(
        name=name,
        kind="relay",
        frame="Mars/J2000/TAI",
        coverage_s=coverage,
        state_at=lambda t: model.propagate(relay_state, 0.0, float(t)),
        position_sigma_km=position_sigma_km,
        metadata={"ephemeris": "native_mars_onp_relay_truth"},
    )


def _spacecraft_state(model: PlanetaryONP, initial_state: np.ndarray, epoch_s: float) -> np.ndarray:
    return model.propagate(initial_state, 0.0, _seconds(epoch_s))


def _segment_occulted(start: np.ndarray, end: np.ndarray, radius_km: float) -> bool:
    segment = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    length2 = float(segment @ segment)
    if length2 <= 0.0:
        return False
    u = float(np.clip(-np.asarray(start, dtype=float) @ segment / length2, 0.0, 1.0))
    # A station on the surface is allowed to be an endpoint.  Only an
    # interior intersection is an occultation.
    if u <= 1.0e-9 or u >= 1.0 - 1.0e-9:
        return False
    return bool(np.linalg.norm(np.asarray(start, dtype=float) + u * segment) < float(radius_km))


def _local_angles(
    model: PlanetaryONP, site: MarsTrackingSite, receive_s: float, los_inertial: np.ndarray
) -> np.ndarray:
    if site.body_fixed_position_km is None:
        right_ascension = atan2(float(los_inertial[1]), float(los_inertial[0]))
        declination = atan2(float(los_inertial[2]), float(np.hypot(los_inertial[0], los_inertial[1])))
        return np.array([right_ascension, declination])
    rotation, _ = model.engine.plan.environment.gravity_frame.evaluate(float(receive_s))
    los_body = rotation @ los_inertial
    station = site.body_fixed_position_km
    up = station / np.linalg.norm(station)
    east = np.array([-up[1], up[0], 0.0])
    if np.linalg.norm(east) < 1.0e-12:
        east = np.array([0.0, 1.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    horizontal = np.hypot(float(los_body @ east), float(los_body @ north))
    azimuth = atan2(float(los_body @ east), float(los_body @ north))
    elevation = atan2(float(los_body @ up), horizontal)
    return np.array([azimuth, elevation])


def predict_mars_observation(
    model: PlanetaryONP,
    initial_state: Sequence[float],
    site: MarsTrackingSite,
    epoch_s: float,
    kind: str,
    *,
    light_time: bool = True,
    carrier_hz: float = 8.4e9,
    require_visible: bool = True,
    tolerance_s: float = 1.0e-10,
    state_epoch_s: float = 0.0,
) -> MarsObservationPrediction:
    """Predict range, one-way Doppler or local angles for a Mars link."""

    if kind not in _VALID_KINDS:
        raise ValueError(f"Unsupported Mars observation kind {kind!r}")
    initial = _vector(initial_state)
    model._check(initial)
    receive_s = _seconds(epoch_s)
    state_epoch = _seconds(state_epoch_s)
    if receive_s < 0.0 or receive_s > model.duration_s:
        raise ValueError("Mars observation epoch outside model coverage")
    if state_epoch < 0.0 or state_epoch > model.duration_s:
        raise ValueError("Mars state epoch outside model coverage")
    receiver = site.at(receive_s)

    def spacecraft_at(epoch: float) -> np.ndarray:
        if abs(state_epoch) <= np.finfo(float).eps:
            return _spacecraft_state(model, initial, epoch)
        if epoch >= state_epoch:
            # A state supplied at a later epoch can still be propagated by the
            # native forward-time owner.  Only a retarded transmit event that
            # precedes that state needs the bounded local Taylor fallback.
            return model.propagate(initial, state_epoch, epoch)
        # Planetary ONP is a forward-time owner.  A filter measurement is
        # already represented at the receive epoch, so its retarded state is
        # evaluated with a short Taylor step using the native force-plan
        # acceleration.  Batch predictions retain the exact forward ONP path
        # from the common initial epoch.
        delta_t = float(epoch - state_epoch)
        if abs(delta_t) > 10.0:
            raise ValueError("state_epoch_s retarded approximation exceeds its bounded interval")
        acceleration = np.asarray(model.engine.plan.stage(state_epoch, initial)[0], dtype=float)
        return np.r_[
            initial[:3] + delta_t * initial[3:] + 0.5 * delta_t * delta_t * acceleration,
            initial[3:] + delta_t * acceleration,
        ]

    if light_time:
        transmit_s, spacecraft, delta, distance = solve_retarded_leg(
            receiver[:3],
            spacecraft_at,
            receive_s,
            tolerance_s=tolerance_s,
        )
    else:
        transmit_s = receive_s
        spacecraft = spacecraft_at(receive_s)
        delta = receiver[:3] - spacecraft[:3]
        distance = float(np.linalg.norm(delta))
    if distance <= 0.0 or not np.isfinite(distance):
        raise ValueError("Undefined Mars tracking line of sight")
    sightline = (spacecraft[:3] - receiver[:3]) / distance
    occulted = _segment_occulted(spacecraft[:3], receiver[:3], _MARS.reference_radius_km)
    visible = not occulted
    if require_visible and occulted:
        raise ValueError(f"Mars occulted for {site.name} at {receive_s} s")
    denominator = 1.0 + float(sightline @ spacecraft[3:]) / C
    if denominator <= 0.0:
        raise ValueError("Invalid retarded-link Doppler denominator")
    range_rate = float(sightline @ (spacecraft[3:] - receiver[3:]) / denominator)
    if kind == "range":
        value = np.array([distance])
    elif kind in _ANGLE_KINDS:
        value = _local_angles(model, site, receive_s, sightline)
    else:
        if not np.isfinite(carrier_hz) or carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be finite and positive")
        value = np.array([-float(carrier_hz) * range_rate / C])
    return MarsObservationPrediction(
        value=value,
        transmit_s=float(transmit_s),
        receive_s=receive_s,
        range_km=float(distance),
        range_rate_km_s=range_rate,
        sightline=sightline,
        spacecraft_state=spacecraft,
        site_state=receiver,
        visible=visible,
        occulted=occulted,
        light_time_s=float(receive_s - transmit_s),
        metadata={
            "site": site.name,
            "site_kind": site.kind,
            "kind": kind,
            "light_time": bool(light_time),
            "carrier_hz": float(carrier_hz),
            "station_position_sigma_km": site.position_sigma_km,
        },
    )


def generate_mars_observations(
    model: PlanetaryONP,
    truth_state: Sequence[float],
    sites: Sequence[MarsTrackingSite],
    epochs_s: Iterable[float],
    *,
    kinds: Sequence[str] = ("range",),
    sigmas: Mapping[str, float | Sequence[float]] | None = None,
    seed: int = 160001,
    add_noise: bool = True,
    include_occulted: bool = False,
    light_time: bool = True,
) -> tuple[MarsTrackingObservation, ...]:
    """Generate a deterministic synthetic network, retaining event metadata."""

    if not sites:
        raise ValueError("At least one Mars tracking site is required")
    kinds = tuple(kinds)
    if not kinds or any(k not in _VALID_KINDS for k in kinds):
        raise ValueError("kinds must contain supported Mars observation kinds")
    sigma_map = {"range": 0.01, "doppler": 1.0e-3, "angles": 5.0e-7, "az_el": 5.0e-7}
    if sigmas:
        sigma_map.update(sigmas)
    rng = np.random.default_rng(int(seed))
    # Materialize the epoch iterable once.  Callers commonly pass a generator
    # when the same cadence is intended for every endpoint; iterating it inside
    # the site loop silently left every site after the first one empty.
    epochs = tuple(sorted(float(x) for x in epochs_s))
    observations: list[MarsTrackingObservation] = []
    index = 0
    for site in sites:
        for epoch in epochs:
            for kind in kinds:
                prediction = predict_mars_observation(
                    model,
                    truth_state,
                    site,
                    epoch,
                    kind,
                    light_time=light_time,
                    require_visible=False,
                )
                if prediction.occulted and not include_occulted:
                    continue
                dimension = prediction.value.size
                raw_sigma = sigma_map[kind]
                sigma = (
                    np.full(dimension, float(raw_sigma))
                    if np.isscalar(raw_sigma)
                    else _finite_vector(raw_sigma, dimension, "measurement sigma")
                )
                if np.any(sigma <= 0.0):
                    raise ValueError("measurement sigmas must be positive")
                value = prediction.value + (rng.normal(0.0, sigma) if add_noise else 0.0)
                observations.append(
                    MarsTrackingObservation(
                        measurement_id=f"mars-{index:04d}",
                        site=site.name,
                        epoch_s=epoch,
                        kind=kind,
                        value=value,
                        covariance=np.diag(sigma * sigma),
                        light_time=light_time,
                        metadata={
                            "truth_visible": prediction.visible,
                            "transmit_s": prediction.transmit_s,
                            "light_time_s": prediction.light_time_s,
                            "source": "synthetic_mars_study4",
                        },
                    )
                )
                index += 1
    return tuple(observations)


def _model_with_parameters(model: PlanetaryONP, values: Mapping[str, float]) -> PlanetaryONP:
    if not any(name in values for name in ("mass_kg", "cd", "cr")):
        return model
    cfg = deepcopy(model._cfg)
    specs = cfg.objects[model.object_id].specs
    for name in ("mass_kg", "cd", "cr"):
        if name in values:
            value = float(values[name])
            if name != "cd" and value <= 0.0:
                raise ValueError(f"Estimated planetary parameter {name} must be positive")
            if name == "cd" and value < 0.0:
                raise ValueError(f"Estimated planetary parameter {name} must be positive")
            specs[name] = value
    return PlanetaryONP(cfg, model.object_id)


def _parameterized_state(
    model: PlanetaryONP,
    state: np.ndarray,
    epoch_s: float,
    values: Mapping[str, float],
    *,
    maneuver_epoch_s: float | None = None,
    start_epoch_s: float = 0.0,
) -> np.ndarray:
    active = _model_with_parameters(model, values)
    epoch = _seconds(epoch_s)
    start = _seconds(start_epoch_s)
    if epoch < start:
        raise ValueError("Parameterized state epoch precedes its supplied initial epoch")
    if start < 0.0 or start > active.duration_s:
        raise ValueError("start_epoch_s must lie inside the propagation arc")
    maneuver = None if maneuver_epoch_s is None else _seconds(maneuver_epoch_s)
    if maneuver is not None and (maneuver <= start or maneuver >= active.duration_s):
        raise ValueError("maneuver_epoch_s must lie inside the propagation arc")
    if maneuver is None or epoch <= maneuver:
        return active.propagate(state, start, epoch)
    at_maneuver = active.propagate(state, start, maneuver)
    dv = np.array(
        [
            float(values.get("maneuver_dv_x_km_s", 0.0)),
            float(values.get("maneuver_dv_y_km_s", 0.0)),
            float(values.get("maneuver_dv_z_km_s", 0.0)),
        ]
    )
    at_maneuver[3:] += dv
    return active.propagate(at_maneuver, maneuver, epoch)


def _predict_parameterized(
    model: PlanetaryONP,
    state: np.ndarray,
    observation: MarsTrackingObservation,
    site: MarsTrackingSite,
    values: Mapping[str, float],
    *,
    maneuver_epoch_s: float | None,
    start_epoch_s: float = 0.0,
) -> np.ndarray:
    variant = _model_with_parameters(model, values)
    start = _seconds(start_epoch_s)
    at_start = _parameterized_state(
        model, state, start, values, maneuver_epoch_s=maneuver_epoch_s, start_epoch_s=start
    )
    if maneuver_epoch_s is not None and observation.epoch_s > maneuver_epoch_s:
        # The temporary model is used by the prediction helper, while the
        # maneuver correction is applied by the state callback below.
        original_propagate = variant.propagate

        def propagated(initial, initial_epoch, end):
            if end <= maneuver_epoch_s:
                return original_propagate(initial, initial_epoch, end)
            before = original_propagate(initial, initial_epoch, maneuver_epoch_s)
            before[3:] += np.array(
                [
                    float(values.get("maneuver_dv_x_km_s", 0.0)),
                    float(values.get("maneuver_dv_y_km_s", 0.0)),
                    float(values.get("maneuver_dv_z_km_s", 0.0)),
                ]
            )
            return original_propagate(before, maneuver_epoch_s, end)

        # Construct the event-specific prediction directly so the retarded
        # solve sees the same correction at transmit time.
        receiver = site.at(observation.epoch_s)
        if observation.light_time:
            tx, craft, delta, distance = solve_retarded_leg(
                receiver[:3], lambda t: propagated(at_start, start, t), observation.epoch_s
            )
        else:
            tx = observation.epoch_s
            craft = propagated(at_start, start, tx)
            delta = receiver[:3] - craft[:3]
            distance = float(np.linalg.norm(delta))
        if distance <= 0.0 or not np.isfinite(distance):
            raise ValueError("Undefined Mars tracking line of sight")
        if _segment_occulted(craft[:3], receiver[:3], _MARS.reference_radius_km):
            raise ValueError(f"Mars occulted for {site.name} at {observation.epoch_s} s")
        sight = (craft[:3] - receiver[:3]) / distance
        if observation.kind == "range":
            return np.array([distance])
        if observation.kind in _ANGLE_KINDS:
            return _local_angles(variant, site, observation.epoch_s, sight)
        denominator = 1.0 + float(sight @ craft[3:]) / C
        if denominator <= 0.0:
            raise ValueError("Invalid retarded-link Doppler denominator")
        rate = float(sight @ (craft[3:] - receiver[3:]) / denominator)
        return np.array([-float(observation.metadata.get("carrier_hz", 8.4e9)) * rate / C])
    return predict_mars_observation(
        variant,
        at_start,
        site,
        observation.epoch_s,
        observation.kind,
        light_time=observation.light_time,
        carrier_hz=float(observation.metadata.get("carrier_hz", 8.4e9)),
        require_visible=True,
        state_epoch_s=start,
    ).value


def fit_mars_tracking(
    model: PlanetaryONP,
    prior: CartesianEstimate,
    observations: Sequence[MarsTrackingObservation],
    sites: Mapping[str, MarsTrackingSite] | Sequence[MarsTrackingSite],
    *,
    estimate_parameters: Sequence[str] = (),
    maneuver_epoch_s: float | None = None,
    parameter_priors: Mapping[str, tuple[float, float]] | None = None,
    max_nfev: int = 40,
    robust_loss: str = "linear",
) -> MarsODFitResult:
    """Fit a Mars initial state and optional native-force/maneuver parameters."""

    if isinstance(sites, Mapping):
        site_map = dict(sites)
    else:
        site_map = {site.name: site for site in sites}
    prior = model.native(prior)
    if not observations:
        raise ValueError("Mars tracking observations required")
    rows = tuple(sorted(observations, key=lambda row: row.epoch_s))
    if any(row.site not in site_map for row in rows):
        raise ValueError("Every Mars observation must reference a supplied site")
    if rows[0].epoch_s < prior.frame.elapsed_s or rows[-1].epoch_s > model.duration_s:
        raise ValueError("Mars observations outside model coverage")
    start_epoch_s = prior.frame.elapsed_s
    if maneuver_epoch_s is not None:
        maneuver_epoch_s = _seconds(maneuver_epoch_s)
        if not start_epoch_s < maneuver_epoch_s < model.duration_s:
            raise ValueError("maneuver_epoch_s must lie after the prior epoch and inside the propagation arc")
    names = ["x", "y", "z", "vx", "vy", "vz"]
    state_scales = np.maximum(np.sqrt(np.diag(prior.covariance)), np.array([1e-3] * 3 + [1e-6] * 3))
    parameters = [
        EstimatedParameter(name, float(value), scale=float(scale), unit="km" if i < 3 else "km/s")
        for i, (name, value, scale) in enumerate(zip(names, prior.state, state_scales, strict=True))
    ]
    allowed = {"mass_kg", "cd", "cr", "maneuver_dv_x_km_s", "maneuver_dv_y_km_s", "maneuver_dv_z_km_s"}
    unknown = sorted(set(estimate_parameters) - allowed)
    if unknown:
        raise ValueError(f"Unsupported Mars OD estimated parameters: {unknown}")
    physical_defaults = {
        "mass_kg": float(model.engine.plan.mass_kg),
        "cd": float(model.engine.plan.cd),
        "cr": float(model.engine.plan.cr),
        "maneuver_dv_x_km_s": 0.0,
        "maneuver_dv_y_km_s": 0.0,
        "maneuver_dv_z_km_s": 0.0,
    }
    parameter_steps = list(STEPS)
    for name in estimate_parameters:
        value = physical_defaults[name]
        if name in ("mass_kg", "cd", "cr"):
            scale = {"mass_kg": 1.0, "cd": 0.1, "cr": 0.1}[name]
            lower = 0.0 if name == "cd" else 1e-9
            upper = np.inf
            unit = {"mass_kg": "kg", "cd": "1", "cr": "1"}[name]
        else:
            scale, lower, upper, unit = 1e-5, -0.01, 0.01, "km/s"
        parameters.append(EstimatedParameter(name, value, scale=scale, lower=lower, upper=upper, unit=unit))
        parameter_steps.append(1e-5 if name in ("mass_kg", "cd", "cr") else 1e-7)
    parameter_set = ParameterSet(parameters)

    def values_for(vector: np.ndarray) -> dict[str, float]:
        return {name: float(vector[index]) for index, name in enumerate(parameter_set.names) if index >= 6}

    factors = tuple(np.linalg.cholesky(row.covariance) for row in rows)

    def residual(vector: np.ndarray) -> np.ndarray:
        state = _finite_vector(vector[:6], 6, "fit state")
        values = values_for(vector)
        result = []
        for row, factor in zip(rows, factors, strict=True):
            predicted = _predict_parameterized(
                model,
                state,
                row,
                site_map[row.site],
                values,
                maneuver_epoch_s=maneuver_epoch_s,
                start_epoch_s=start_epoch_s,
            )
            result.append(np.linalg.solve(factor, _measurement_error(row.kind, predicted, row.value)))
        return np.concatenate(result)

    prior_names = list(names)
    prior_mean = prior.state.copy()
    prior_covariance = prior.covariance.copy()
    if parameter_priors:
        unknown_priors = sorted(set(parameter_priors) - set(estimate_parameters))
        if unknown_priors:
            raise ValueError("Parameter priors require the parameter to be estimated: " + ", ".join(unknown_priors))
        prior_names.extend(parameter_priors)
        prior_values = []
        prior_sigmas = []
        for name in parameter_priors:
            mean, sigma = parameter_priors[name]
            mean, sigma = float(mean), float(sigma)
            if not np.isfinite(mean) or not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError("Parameter prior means must be finite and sigmas positive")
            prior_values.append(mean)
            prior_sigmas.append(sigma)
        prior_mean = np.concatenate((prior_mean, np.asarray(prior_values)))
        expanded = np.zeros((len(prior_names), len(prior_names)))
        expanded[:6, :6] = prior.covariance
        expanded[6:, 6:] = np.diag(np.asarray(prior_sigmas) ** 2)
        prior_covariance = expanded
    result = solve_batch_least_squares(
        parameter_set,
        residual,
        max_nfev=max_nfev,
        robust_loss=robust_loss,
        prior_mean_native=prior_mean,
        prior_covariance_native=prior_covariance,
        prior_parameter_names=prior_names,
        jacobian_step_native=np.asarray(parameter_steps, dtype=float),
        covariance_scale_policy="absolute",
    )
    values = values_for(result.x_native)
    state = _finite_vector(result.x_native[:6], 6, "posterior state")
    covariance = result.covariance_native
    if covariance is None:
        covariance = np.zeros((len(result.x_native), len(result.x_native)))
        covariance[:6, :6] = prior.covariance
    posterior_covariance = covariance[:6, :6]
    posterior_covariance = validate_covariance(posterior_covariance, 6)
    posterior = CartesianEstimate(model.frame(start_epoch_s), state, posterior_covariance)
    return MarsODFitResult(posterior, values, covariance, result, rows, maneuver_epoch_s=maneuver_epoch_s)


def score_mars_holdout(
    model: PlanetaryONP,
    fit: MarsODFitResult,
    holdout: Sequence[MarsTrackingObservation],
    sites: Mapping[str, MarsTrackingSite] | Sequence[MarsTrackingSite],
) -> dict[str, Any]:
    """Score withheld rows without mutating the fitted estimate."""

    site_map = dict(sites) if isinstance(sites, Mapping) else {site.name: site for site in sites}
    residuals: list[np.ndarray] = []
    by_site: dict[str, list[float]] = {}
    predictions = []
    for row in holdout:
        if row.site not in site_map:
            raise ValueError(f"Missing holdout site {row.site}")
        # Re-evaluate through the fitted physical parameters and any declared
        # maneuver.  Scoring only the six-state posterior silently scored a
        # different force model than the one used by the batch fit.
        predicted_value = _predict_parameterized(
            model,
            fit.posterior.state,
            row,
            site_map[row.site],
            fit.parameter_values,
            maneuver_epoch_s=fit.maneuver_epoch_s,
            start_epoch_s=fit.posterior.frame.elapsed_s,
        )
        residual = np.linalg.solve(np.linalg.cholesky(row.covariance), _measurement_error(row.kind, predicted_value, row.value))
        residuals.append(residual)
        by_site.setdefault(row.site, []).extend(residual.tolist())
        predictions.append(
            {"measurement_id": row.measurement_id, "site": row.site, "residual_sigma": residual.tolist()}
        )
    flat = np.concatenate(residuals) if residuals else np.empty(0)
    return {
        "schema": "oel.mars_holdout_score.v1",
        "count": len(holdout),
        "whitened_rms": float(np.sqrt(np.mean(flat * flat))) if flat.size else None,
        "max_abs_sigma": float(np.max(np.abs(flat))) if flat.size else None,
        "by_site": {
            site: {
                "count_components": len(values),
                "whitened_rms": float(np.sqrt(np.mean(np.asarray(values) ** 2))),
            }
            for site, values in by_site.items()
        },
        "predictions": predictions,
    }


def station_uncertainty_sensitivity(
    model: PlanetaryONP,
    initial_state: Sequence[float],
    observation: MarsTrackingObservation,
    site: MarsTrackingSite,
    offset_km: Sequence[float],
) -> dict[str, Any]:
    """Project a declared station position offset into one measurement.

    This is a deterministic geometry diagnostic.  It does not turn a site
    coordinate error into a calibrated station covariance or add that error
    to the spacecraft estimate.
    """

    offset = _finite_vector(offset_km, 3, "offset_km")
    nominal = predict_mars_observation(
        model,
        initial_state,
        site,
        observation.epoch_s,
        observation.kind,
        light_time=observation.light_time,
        carrier_hz=float(observation.metadata.get("carrier_hz", 8.4e9)),
    )

    def shifted_state(epoch_s: float) -> np.ndarray:
        state = site.at(epoch_s).copy()
        state[:3] += offset
        return state

    shifted_site = MarsTrackingSite(
        name=f"{site.name}:offset",
        kind=site.kind,
        frame=site.frame,
        coverage_s=site.coverage_s,
        state_at=shifted_state,
        body_fixed_position_km=site.body_fixed_position_km,
        position_sigma_km=site.position_sigma_km,
        metadata={**site.metadata, "applied_offset_km": offset.tolist()},
    )
    shifted = predict_mars_observation(
        model,
        initial_state,
        shifted_site,
        observation.epoch_s,
        observation.kind,
        light_time=observation.light_time,
        carrier_hz=float(observation.metadata.get("carrier_hz", 8.4e9)),
        require_visible=False,
    )
    difference = shifted.value - nominal.value
    return {
        "schema": "oel.mars_station_uncertainty_sensitivity.v1",
        "site": site.name,
        "measurement_id": observation.measurement_id,
        "offset_km": offset.tolist(),
        "nominal": nominal.value.tolist(),
        "shifted": shifted.value.tolist(),
        "measurement_delta": difference.tolist(),
        "measurement_delta_norm": float(np.linalg.norm(difference)),
    }


def _measurement_jacobian(
    model: PlanetaryONP,
    state: np.ndarray,
    row: MarsTrackingObservation,
    site: MarsTrackingSite,
    *,
    position_step_km: float = 1.0e-3,
    velocity_step_km_s: float = 1.0e-6,
) -> tuple[np.ndarray, MarsObservationPrediction]:
    baseline = predict_mars_observation(
        model,
        state,
        site,
        row.epoch_s,
        row.kind,
        light_time=row.light_time,
        carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
        state_epoch_s=row.epoch_s,
    )
    steps = np.array([position_step_km] * 3 + [velocity_step_km_s] * 3)
    columns = []
    for index, step in enumerate(steps):
        plus = state.copy()
        minus = state.copy()
        plus[index] += step
        minus[index] -= step
        yp = predict_mars_observation(
            model,
            plus,
            site,
            row.epoch_s,
            row.kind,
            light_time=row.light_time,
            carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
            state_epoch_s=row.epoch_s,
        ).value
        ym = predict_mars_observation(
            model,
            minus,
            site,
            row.epoch_s,
            row.kind,
            light_time=row.light_time,
            carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
            state_epoch_s=row.epoch_s,
        ).value
        columns.append(_measurement_error(row.kind, yp, ym) / (2.0 * step))
    return np.column_stack(columns), baseline


def _sigma_points(state: np.ndarray, covariance: np.ndarray, alpha: float = 0.3, beta: float = 2.0, kappa: float = 0.0):
    n = state.size
    lam = alpha * alpha * (n + kappa) - n
    scale = n + lam
    chol = np.linalg.cholesky(validate_covariance(covariance, n) * scale)
    points = [state.copy()]
    for column in chol.T:
        points.extend((state + column, state - column))
    wm = np.full(2 * n + 1, 1.0 / (2.0 * scale))
    wc = wm.copy()
    wm[0] = lam / scale
    wc[0] = lam / scale + (1.0 - alpha * alpha + beta)
    return np.asarray(points), wm, wc


def filter_mars_tracking(
    model: PlanetaryONP,
    prior: CartesianEstimate,
    observations: Sequence[MarsTrackingObservation],
    sites: Mapping[str, MarsTrackingSite] | Sequence[MarsTrackingSite],
    *,
    estimator: str = "ekf",
    process_noise: SequentialProcessNoise | None = None,
) -> MarsTrackingHistory:
    """Run EKF or UKF updates and a fixed-interval RTS smoother."""

    if estimator not in {"ekf", "ukf"}:
        raise ValueError("estimator must be ekf or ukf")
    site_map = dict(sites) if isinstance(sites, Mapping) else {site.name: site for site in sites}
    prior = model.native(prior)
    rows = tuple(sorted(observations, key=lambda row: row.epoch_s))
    if not rows:
        raise ValueError("Mars tracking observations required")
    q_policy = process_noise or SequentialProcessNoise(spectral_density=(0.0, 0.0, 0.0))
    filtered = [prior]
    innovations: list[np.ndarray] = []
    normalized: list[np.ndarray] = []
    predictions: list[MarsObservationPrediction] = []
    records: list[dict[str, Any]] = [
        {
            "filtered_state": prior.state.copy(),
            "filtered_covariance": prior.covariance.copy(),
            "predicted_state": prior.state.copy(),
            "predicted_covariance": prior.covariance.copy(),
            "transition_from_previous": np.eye(6),
            "smoother_cross_covariance_from_previous": None,
        }
    ]
    for row in rows:
        if row.site not in site_map:
            raise ValueError(f"Missing Mars tracking site {row.site}")
        previous = filtered[-1]
        start, end = previous.frame.elapsed_s, row.epoch_s
        if end < start:
            raise ValueError("Mars tracking observations must be chronological")
        dt = end - start
        if estimator == "ekf":
            transition = model.transition(previous.state, start, end)
            x_pred = transition.state
            p_pred = _project_covariance(
                transition.stm @ previous.covariance @ transition.stm.T + q_policy.covariance(dt), 1e-20
            )
            cross = previous.covariance @ transition.stm.T
            h, prediction = _measurement_jacobian(model, x_pred, row, site_map[row.site])
        else:
            points, wm, wc = _sigma_points(previous.state, previous.covariance)
            propagated = np.asarray([model.propagate(item, start, end) for item in points])
            x_pred = np.sum(wm[:, None] * propagated, axis=0)
            process_covariance = q_policy.covariance(dt)
            p_pred = process_covariance.copy()
            cross = np.zeros((6, 6))
            for weight, point, propagated_point in zip(wc, points, propagated, strict=True):
                dx = point - previous.state
                dy = propagated_point - x_pred
                p_pred += weight * np.outer(dy, dy)
                cross += weight * np.outer(dx, dy)
            p_pred = _project_covariance(p_pred, 1e-20)
            # The sensor sees the full prediction, including the process
            # increment. Preserve the previous/current cross term above.
            if np.any(process_covariance):
                propagated, wm, wc = _sigma_points(x_pred, p_pred)
            measured = np.asarray(
                [
                    predict_mars_observation(
                        model,
                        state,
                        site_map[row.site],
                        row.epoch_s,
                        row.kind,
                        light_time=row.light_time,
                        carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
                        state_epoch_s=row.epoch_s,
                    ).value
                    for state in propagated
                ]
            )
            # Keep right ascension / azimuth on the branch of the central
            # point before averaging. Wrapping only the final innovation
            # would still leave false jumps in both covariance terms.
            offsets = np.asarray([_measurement_error(row.kind, value, measured[0]) for value in measured])
            predicted_value = measured[0] + np.sum(wm[:, None] * offsets, axis=0)
            innovation = _measurement_error(row.kind, row.value, predicted_value)
            innovation_covariance = row.covariance.copy()
            cross_measurement = np.zeros((6, row.dimension))
            for weight, state, measurement in zip(wc, propagated, measured, strict=True):
                d = _measurement_error(row.kind, measurement, predicted_value)
                cross_measurement += weight * np.outer(state - x_pred, d)
                innovation_covariance += weight * np.outer(d, d)
            gain = np.linalg.solve(innovation_covariance.T, cross_measurement.T).T
            x_post = x_pred + gain @ innovation
            p_post = _project_covariance(p_pred - gain @ innovation_covariance @ gain.T, 1e-20)
            prediction = predict_mars_observation(
                model,
                x_pred,
                site_map[row.site],
                row.epoch_s,
                row.kind,
                light_time=row.light_time,
                carrier_hz=float(row.metadata.get("carrier_hz", 8.4e9)),
                state_epoch_s=row.epoch_s,
            )
            h = None
        if estimator == "ekf":
            innovation = _measurement_error(row.kind, row.value, prediction.value)
            innovation_covariance = h @ p_pred @ h.T + row.covariance
            gain = np.linalg.solve(innovation_covariance.T, (p_pred @ h.T).T).T
            x_post, p_post = joseph_update(x_pred, p_pred, innovation, h, row.covariance, gain=gain)
            p_post = _project_covariance(p_post, 1e-20)
        normalized_innovations = np.linalg.solve(np.linalg.cholesky(innovation_covariance), innovation)
        filtered_row = CartesianEstimate(model.frame(row.epoch_s), model._check(x_post), p_post)
        filtered.append(filtered_row)
        innovations.append(np.asarray(innovation))
        normalized.append(np.asarray(normalized_innovations))
        predictions.append(prediction)
        records.append(
            {
                "filtered_state": filtered_row.state.copy(),
                "filtered_covariance": filtered_row.covariance.copy(),
                "predicted_state": x_pred.copy(),
                "predicted_covariance": p_pred.copy(),
                "transition_from_previous": np.eye(6) if estimator == "ukf" else transition.stm.copy(),
                "smoother_cross_covariance_from_previous": cross.copy(),
            }
        )
    smoothed_states, smoothed_covariances = _rts_smooth(records, 1.0e-20)
    smoothed = tuple(
        CartesianEstimate(row.frame, model._check(state), covariance)
        for row, state, covariance in zip(filtered, smoothed_states, smoothed_covariances, strict=True)
    )
    return MarsTrackingHistory(tuple(filtered), smoothed, tuple(innovations), tuple(normalized), tuple(predictions))


def compare_mars_force_models(
    point_mass_model: PlanetaryONP,
    gmm2b_model: PlanetaryONP,
    initial_state: Sequence[float],
    epochs_s: Iterable[float],
) -> ForceSensitivityReport:
    """Compare native point-mass and GMM-2B acceleration components."""

    state = _vector(initial_state)
    epochs = tuple(float(x) for x in epochs_s)
    point_accel, gmm_accel, deltas = [], [], []
    for epoch in epochs:
        point_state = point_mass_model.propagate(state, 0.0, epoch)
        gmm_state = gmm2b_model.propagate(state, 0.0, epoch)
        point_total, point_diag = point_mass_model.engine.plan.stage(epoch, point_state)
        gmm_total, gmm_diag = gmm2b_model.engine.plan.stage(epoch, gmm_state)
        point_accel.append(np.asarray(point_total, dtype=float))
        gmm_accel.append(np.asarray(gmm_total, dtype=float))
        deltas.append(np.asarray(gmm_total - point_total, dtype=float))
    delta_array = np.asarray(deltas)
    rms = np.sqrt(np.mean(delta_array * delta_array, axis=0)) if delta_array.size else np.zeros(3)
    return ForceSensitivityReport(
        epochs,
        tuple(point_accel),
        tuple(gmm_accel),
        tuple(deltas),
        {"ax": float(rms[0]), "ay": float(rms[1]), "az": float(rms[2])},
    )


def independent_point_mass_propagation(
    model: PlanetaryONP, initial_state: Sequence[float], epochs_s: Iterable[float]
) -> tuple[np.ndarray, ...]:
    """Independent SciPy two-body control for the native point-mass model."""

    state = _vector(initial_state)
    mu = float(model.engine.plan.environment.gravity.mu_km3_s2)
    epochs = tuple(float(x) for x in epochs_s)
    if any(x < 0.0 or x > model.duration_s for x in epochs):
        raise ValueError("independent control epoch outside model coverage")

    def derivative(_time, x):
        radius = np.linalg.norm(x[:3])
        return np.r_[x[3:], -mu * x[:3] / radius**3]

    result = []
    for epoch in epochs:
        if epoch == 0.0:
            result.append(state.copy())
            continue
        integrated = solve_ivp(derivative, (0.0, epoch), state, method="DOP853", rtol=2.0e-12, atol=2.0e-13)
        if not integrated.success:
            raise ValueError(f"independent point-mass integration failed: {integrated.message}")
        result.append(np.asarray(integrated.y[:, -1]))
    return tuple(result)


def synthetic_study4(
    *,
    gravity_model: str = "gmm2b_static",
    duration_s: float = 3600.0,
    seed: int = 160001,
) -> dict[str, Any]:
    """Run the reproducible synthetic portion of study 4.

    It reports separate Earth-link, surface-station and relay fits, a
    combined fit with a withheld surface site, and force/visibility controls.
    The remote Earth endpoint is intentionally labelled synthetic.
    """

    initial = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])
    model = mars_od_model(duration_s=duration_s, gravity_model=gravity_model, initial_state=initial)
    sites = (
        synthetic_earth_station_site(coverage_s=(0.0, duration_s)),
        mars_surface_site(
            model, "mars-surface-a", latitude_deg=12.0, longitude_deg=180.0, coverage_s=(0.0, duration_s)
        ),
        mars_relay_site(model, "relay-a", (7000.0, 0.0, 400.0, 0.0, 2.45, 0.05), coverage_s=(0.0, duration_s)),
    )
    site_map = {site.name: site for site in sites}
    epochs = np.linspace(300.0, min(duration_s, 3300.0), 7)
    all_observations = generate_mars_observations(
        model,
        initial,
        sites,
        epochs,
        kinds=("range", "doppler", "angles"),
        sigmas={"range": 0.02, "doppler": 2.0e-3},
        seed=seed,
    )
    prior_covariance = np.diag([0.5**2, 0.5**2, 0.5**2, 5e-4**2, 5e-4**2, 5e-4**2])
    prior = CartesianEstimate(
        model.frame(0.0), initial + np.array([0.25, -0.15, 0.12, 2e-4, -1e-4, 3e-4]), prior_covariance
    )
    by_site = {site.name: tuple(row for row in all_observations if row.site == site.name) for site in sites}
    fit_by_site = {
        site_name: fit_mars_tracking(model, prior, rows, site_map, max_nfev=25).summary()
        for site_name, rows in by_site.items()
        if rows
    }
    withheld_site = sites[1].name
    fit_rows = tuple(row for row in all_observations if row.site != withheld_site)
    holdout_rows = tuple(row for row in all_observations if row.site == withheld_site)
    combined = fit_mars_tracking(model, prior, fit_rows, site_map, max_nfev=30)
    holdout = score_mars_holdout(model, combined, holdout_rows, site_map)
    filtered = filter_mars_tracking(model, prior, fit_rows, site_map, estimator="ekf")
    ukf = filter_mars_tracking(model, prior, fit_rows, site_map, estimator="ukf")
    point = mars_od_model(duration_s=duration_s, gravity_model="point_mass", initial_state=initial)
    force_report = (
        compare_mars_force_models(point, model, initial, np.linspace(0.0, duration_s, 4))
        if gravity_model != "point_mass"
        else None
    )
    return {
        "schema": "oel.mars_study4_synthetic.v1",
        "study": "4_mars_orbiter_reconstructed_from_tracking",
        "model": model.metadata(),
        "site_metadata": {site.name: {"kind": site.kind, **site.metadata} for site in sites},
        "observation_count": len(all_observations),
        "fit_by_site": fit_by_site,
        "combined_fit": combined.summary(),
        "withheld_site": withheld_site,
        "withheld_score": holdout,
        "ekf_final_state": filtered.filtered[-1].state.tolist(),
        "ukf_final_state": ukf.filtered[-1].state.tolist(),
        "smooth_initial_state": filtered.smoothed[0].state.tolist(),
        "force_sensitivity": None if force_report is None else force_report.summary(),
        "limits": [
            "Synthetic Earth-station endpoint is linear in Mars J2000, not a qualified Earth ephemeris.",
            "Station coordinates and force parameters are treated as fixed unless explicitly estimated.",
            "No MRO archive or empirical gravity covariance claim is closed by this fixture.",
        ],
    }


__all__ = [
    "ForceSensitivityReport",
    "MarsObservationPrediction",
    "MarsODFitResult",
    "MarsTrackingHistory",
    "MarsTrackingObservation",
    "MarsTrackingSite",
    "compare_mars_force_models",
    "filter_mars_tracking",
    "fit_mars_tracking",
    "generate_mars_observations",
    "independent_point_mass_propagation",
    "mars_od_model",
    "mars_relay_site",
    "mars_surface_site",
    "predict_mars_observation",
    "score_mars_holdout",
    "station_uncertainty_sensitivity",
    "synthetic_earth_station_site",
    "synthetic_study4",
]
