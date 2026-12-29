"""Cislunar tracking and joint OD on the checked-in Earth--Moon CR3BP.

This module is deliberately a small, auditable tracking surface around the
existing CR3BP propagator.  It does not introduce a second dynamics model:
states and state-transition matrices come from
``sim.dynamics.orbit.cr3bp.propagate_cr3bp_reference_stm``.  The measurement
layer supports the controls needed for the cislunar study: crosslinks,
Earth/lunar surface tracking, optical bearings, clocks, visibility outages,
constant biases, centralized batch OD, and EKF/UKF plus fixed-interval RTS
smoothing.

Coordinates are physical rotating barycentric CR3BP coordinates (km and
km/s).  The Earth and Moon are ideal point-mass primaries for dynamics and
finite spherical bodies for visibility.  A station is fixed on a primary in
the rotating frame.  This is an intentionally explicit research model, not a
claim about an operational Earth-orientation or ephemeris solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, atan2, cos, pi, radians, sin
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.cr3bp import (
    EARTH_MOON_CR3BP,
    CR3BPSystem,
    propagate_cr3bp_reference_stm,
    propagate_cr3bp_state,
)
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.planetary.definitions import BODIES

from .batch_least_squares import BatchLeastSquaresResult, solve_batch_least_squares
from .covariance import validate_covariance
from .parameters import EstimatedParameter, ParameterSet

LIGHT_SPEED_KM_S = 299792.458
DEFAULT_LUNAR_RADIUS_KM = float(BODIES["moon"].reference_radius_km)
_KINDS = {
    "inter_range": 1,
    "inter_range_rate": 1,
    "inter_bearing": 2,
    "station_range": 1,
    "station_range_rate": 1,
    "station_bearing": 2,
    "body_bearing": 2,
    # Absolute navigation anchors are represented as observations in the
    # same Cartesian state frame as the joint estimate.  They are useful for
    # pairing a physical ephemeris truth with a CR3BP fit without pretending
    # that a synthetic surface station is an Earth-orientation solution.
    "state_position": 3,
    "state_velocity": 3,
    "state_cartesian": 6,
}
_BODY_KEYS = {"earth", "moon", "p1", "p2"}
_SPACECRAFT_KEYS = {"a", "b", "sc_a", "sc_b", "spacecraft_a", "spacecraft_b"}


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite scalar")
    return result


def _state(value: Any, name: str = "state") -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite joint state") from exc
    if result.size < 12:
        raise ValueError(f"{name} must contain at least two six-state spacecraft blocks")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result.copy()


def _covariance(value: Any, dimension: int, name: str = "covariance") -> np.ndarray:
    result = validate_covariance(np.asarray(value, dtype=float), dimension, name=name)
    if np.any(np.linalg.eigvalsh(0.5 * (result + result.T)) <= 0.0):
        raise ValueError(f"{name} must be positive definite for joint OD")
    return result.copy()


def _normalise_spacecraft(value: str) -> str:
    key = str(value).strip().lower()
    if key in {"a", "sc_a", "spacecraft_a", "0"}:
        return "a"
    if key in {"b", "sc_b", "spacecraft_b", "1"}:
        return "b"
    raise ValueError("spacecraft must be 'a' or 'b'")


def _normalise_body(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    if key in {"earth", "p1"}:
        return "earth"
    if key in {"moon", "p2", "luna"}:
        return "moon"
    raise ValueError("station_body must be 'earth' or 'moon'")


def measurement_dimension(kind: str) -> int:
    """Return the number of scalar measurements emitted by *kind*."""

    key = str(kind).strip().lower()
    if key not in _KINDS:
        raise ValueError(f"unsupported cislunar measurement kind {kind!r}")
    return _KINDS[key]


def _sigma_vector(value: Any, dimension: int, name: str = "sigma") -> np.ndarray:
    raw = np.asarray(value, dtype=float)
    if raw.ndim == 0:
        raw = np.full(dimension, float(raw), dtype=float)
    else:
        raw = raw.reshape(-1)
    if raw.size != dimension or not np.all(np.isfinite(raw)) or np.any(raw <= 0.0):
        raise ValueError(f"{name} must contain {dimension} finite positive values")
    return raw.copy()


def _intervals(value: Iterable[Sequence[float]] | None) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    output: list[tuple[float, float]] = []
    for row in value:
        if len(row) != 2:
            raise ValueError("outage intervals must contain [start_s, end_s] pairs")
        start, end = (_scalar(item, "outage endpoint") for item in row)
        if start < 0.0 or end < start:
            raise ValueError("outage intervals must be nonnegative and increasing")
        output.append((start, end))
    return tuple(output)


def _angle_wrap(value: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(value) + pi) % (2.0 * pi) - pi


def _observation_residual(observed: np.ndarray, predicted: np.ndarray, kind: str) -> np.ndarray:
    result = np.asarray(observed, dtype=float) - np.asarray(predicted, dtype=float)
    if str(kind).strip().lower().endswith("bearing"):
        result = result.copy()
        result[0] = float(_angle_wrap(result[0]))
    return result


@dataclass(frozen=True, slots=True)
class CislunarSensor:
    """A deterministic sensor schedule entry.

    ``sigma`` is km for range, km/s for range rate, and radians for bearings.
    For inter-spacecraft observations, ``source`` and ``target`` identify the
    directed pair.  For station observations, ``target`` identifies the
    spacecraft and ``station_body`` plus latitude/longitude define the
    surveyed surface point.
    """

    kind: str
    source: str = "a"
    target: str = "b"
    sigma: float | tuple[float, ...] = 1.0
    station_body: str = "earth"
    station_latitude_rad: float = 0.0
    station_longitude_rad: float = 0.0
    station_radius_km: float | None = None
    minimum_elevation_deg: float = 5.0
    clocked: bool = True
    bias_name: str | None = None
    name: str = "sensor"

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().lower()
        measurement_dimension(kind)
        object.__setattr__(self, "kind", kind)
        source = _normalise_spacecraft(self.source)
        target = _normalise_spacecraft(self.target)
        if kind.startswith("inter_") and source == target:
            raise ValueError("inter-spacecraft sensor requires distinct source and target")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        body = _normalise_body(self.station_body)
        object.__setattr__(self, "station_body", body)
        latitude = _scalar(self.station_latitude_rad, "station_latitude_rad")
        longitude = _scalar(self.station_longitude_rad, "station_longitude_rad")
        if not -pi / 2.0 <= latitude <= pi / 2.0:
            raise ValueError("station_latitude_rad must be in [-pi/2, pi/2]")
        object.__setattr__(self, "station_latitude_rad", latitude)
        object.__setattr__(self, "station_longitude_rad", longitude)
        radius = self.station_radius_km
        if radius is not None and (_scalar(radius, "station_radius_km") <= 0.0):
            raise ValueError("station_radius_km must be positive")
        object.__setattr__(self, "station_radius_km", None if radius is None else float(radius))
        elevation = _scalar(self.minimum_elevation_deg, "minimum_elevation_deg")
        if not -90.0 < elevation < 90.0:
            raise ValueError("minimum_elevation_deg must be between -90 and 90")
        object.__setattr__(self, "minimum_elevation_deg", elevation)
        if not isinstance(self.clocked, (bool, np.bool_)):
            raise ValueError("clocked must be boolean")
        object.__setattr__(self, "clocked", bool(self.clocked))
        if self.bias_name is not None and not str(self.bias_name).strip():
            raise ValueError("bias_name must be nonempty when supplied")
        object.__setattr__(self, "bias_name", None if self.bias_name is None else str(self.bias_name))
        if not str(self.name).strip():
            raise ValueError("sensor name must be nonempty")
        object.__setattr__(self, "name", str(self.name))

    def sigma_vector(self) -> np.ndarray:
        return _sigma_vector(self.sigma, measurement_dimension(self.kind))


@dataclass(frozen=True, slots=True)
class CislunarObservation:
    """One noisy, time-tagged cislunar measurement."""

    time_s: float
    kind: str
    value: np.ndarray | Sequence[float] | float
    sigma: np.ndarray | Sequence[float] | float
    source: str = "a"
    target: str = "b"
    station_body: str = "earth"
    station_latitude_rad: float = 0.0
    station_longitude_rad: float = 0.0
    station_radius_km: float | None = None
    minimum_elevation_deg: float = 5.0
    clocked: bool = True
    bias_name: str | None = None
    sensor_name: str = "sensor"
    arc_id: str = "arc-0"
    arrival_time_s: float | None = None

    def __post_init__(self) -> None:
        time = _scalar(self.time_s, "time_s")
        if time < 0.0:
            raise ValueError("time_s must be nonnegative")
        object.__setattr__(self, "time_s", time)
        sensor = CislunarSensor(
            kind=self.kind,
            source=self.source,
            target=self.target,
            sigma=self.sigma,
            station_body=self.station_body,
            station_latitude_rad=self.station_latitude_rad,
            station_longitude_rad=self.station_longitude_rad,
            station_radius_km=self.station_radius_km,
            minimum_elevation_deg=self.minimum_elevation_deg,
            clocked=self.clocked,
            bias_name=self.bias_name,
            name=self.sensor_name,
        )
        object.__setattr__(self, "kind", sensor.kind)
        object.__setattr__(self, "source", sensor.source)
        object.__setattr__(self, "target", sensor.target)
        object.__setattr__(self, "station_body", sensor.station_body)
        object.__setattr__(self, "station_latitude_rad", sensor.station_latitude_rad)
        object.__setattr__(self, "station_longitude_rad", sensor.station_longitude_rad)
        object.__setattr__(self, "station_radius_km", sensor.station_radius_km)
        object.__setattr__(self, "minimum_elevation_deg", sensor.minimum_elevation_deg)
        object.__setattr__(self, "clocked", sensor.clocked)
        object.__setattr__(self, "bias_name", sensor.bias_name)
        object.__setattr__(self, "sensor_name", sensor.name)
        value = np.asarray(self.value, dtype=float).reshape(-1)
        sigma = _sigma_vector(self.sigma, value.size)
        expected = measurement_dimension(sensor.kind)
        if value.size != expected or not np.all(np.isfinite(value)):
            raise ValueError(f"value must contain {expected} finite values")
        value = value.copy()
        sigma = sigma.copy()
        value.flags.writeable = sigma.flags.writeable = False
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "sigma", sigma)
        if not str(self.arc_id).strip():
            raise ValueError("arc_id must be nonempty")
        object.__setattr__(self, "arc_id", str(self.arc_id))
        arrival = time if self.arrival_time_s is None else _scalar(self.arrival_time_s, "arrival_time_s")
        if arrival < time:
            raise ValueError("arrival_time_s cannot precede measurement time_s")
        object.__setattr__(self, "arrival_time_s", arrival)

    def sensor(self) -> CislunarSensor:
        return CislunarSensor(
            kind=self.kind,
            source=self.source,
            target=self.target,
            sigma=self.sigma,
            station_body=self.station_body,
            station_latitude_rad=self.station_latitude_rad,
            station_longitude_rad=self.station_longitude_rad,
            station_radius_km=self.station_radius_km,
            minimum_elevation_deg=self.minimum_elevation_deg,
            clocked=self.clocked,
            bias_name=self.bias_name,
            name=self.sensor_name,
        )


@dataclass(frozen=True, slots=True)
class CislunarObservationSet:
    observations: tuple[CislunarObservation, ...]
    requested_count: int
    omitted_count: int = 0
    omission_reasons: tuple[str, ...] = ()
    outage_intervals: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        rows = tuple(self.observations)
        if any(not isinstance(row, CislunarObservation) for row in rows):
            raise ValueError("observations must contain CislunarObservation rows")
        if any(row.time_s > later.time_s for row, later in zip(rows, rows[1:])):
            raise ValueError("observations must be chronological")
        requested = int(self.requested_count)
        omitted = int(self.omitted_count)
        if requested < len(rows) or omitted < 0 or requested != len(rows) + omitted:
            raise ValueError("requested_count must equal retained plus omitted observations")
        object.__setattr__(self, "observations", rows)
        object.__setattr__(self, "requested_count", requested)
        object.__setattr__(self, "omitted_count", omitted)
        object.__setattr__(self, "outage_intervals", _intervals(self.outage_intervals))

    @property
    def active(self) -> tuple[CislunarObservation, ...]:
        return self.observations

    def by_kind(self, kind: str) -> tuple[CislunarObservation, ...]:
        return tuple(row for row in self.observations if row.kind == str(kind).strip().lower())

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": "oel.cislunar_observation_set.v1",
            "requested_count": self.requested_count,
            "retained_count": len(self.observations),
            "omitted_count": self.omitted_count,
            "omission_reasons": list(self.omission_reasons),
            "outage_intervals_s": [list(item) for item in self.outage_intervals],
            "measurement_kinds": sorted({row.kind for row in self.observations}),
            "arc_ids": sorted({row.arc_id for row in self.observations}),
        }


def apply_cislunar_link_controls(
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    drop_indices: Iterable[int] = (),
    link_delay_s: float = 0.0,
) -> CislunarObservationSet:
    """Apply explicit crosslink drop and arrival-delay controls.

    The measurement epoch is unchanged; ``arrival_time_s`` records when a
    distributed node receives the message.  Add link_delay_s to each retained
    crosslink arrival time and preserve all other arrival times.
    Batch fits remain epoch based and cannot claim latency immunity.
    Filter replay must process rows by ``arrival_time_s`` and handle
    out-of-sequence updates.
    """

    if isinstance(observations, CislunarObservationSet):
        source = observations
    else:
        rows = tuple(observations)
        source = CislunarObservationSet(rows, len(rows))
    drops = {int(index) for index in drop_indices}
    if any(index < 0 or index >= len(source.observations) for index in drops):
        raise ValueError("drop_indices must identify retained observation rows")
    delay = _scalar(link_delay_s, "link_delay_s")
    if delay < 0.0:
        raise ValueError("link_delay_s must be nonnegative")
    kept: list[CislunarObservation] = []
    omitted = source.omitted_count + len(drops)
    reasons = list(source.omission_reasons)
    for index, row in enumerate(source.observations):
        if index in drops:
            reasons.append(f"explicit_link_drop@{row.time_s:g}")
            continue
        arrival = row.arrival_time_s + delay if row.kind.startswith("inter_") else row.arrival_time_s
        kept.append(
            CislunarObservation(
                time_s=row.time_s,
                kind=row.kind,
                value=row.value,
                sigma=row.sigma,
                source=row.source,
                target=row.target,
                station_body=row.station_body,
                station_latitude_rad=row.station_latitude_rad,
                station_longitude_rad=row.station_longitude_rad,
                station_radius_km=row.station_radius_km,
                minimum_elevation_deg=row.minimum_elevation_deg,
                clocked=row.clocked,
                bias_name=row.bias_name,
                sensor_name=row.sensor_name,
                arc_id=row.arc_id,
                arrival_time_s=arrival,
            )
        )
    return CislunarObservationSet(tuple(kept), source.requested_count, omitted, tuple(reasons), source.outage_intervals)


@dataclass(frozen=True, slots=True)
class CislunarCR3BP:
    """Validated Earth--Moon CR3BP dynamics adapter for joint OD."""

    duration_s: float
    system: CR3BPSystem = EARTH_MOON_CR3BP
    integrator: str = "dopri5"
    adaptive_atol: float = 1.0e-11
    adaptive_rtol: float = 1.0e-11
    numeric_backend: str = "rust"
    reference_angle_rad: float = 0.0

    def __post_init__(self) -> None:
        duration = _scalar(self.duration_s, "duration_s")
        if duration <= 0.0:
            raise ValueError("duration_s must be positive")
        if not isinstance(self.system, CR3BPSystem):
            raise ValueError("system must be a CR3BPSystem")
        method = str(self.integrator).strip().lower()
        if method not in {"rk4", "rkf78", "adaptive", "dopri5"}:
            raise ValueError("unsupported CR3BP integrator")
        backend = str(self.numeric_backend).strip().lower()
        if backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be python or rust")
        atol, rtol = _scalar(self.adaptive_atol, "adaptive_atol"), _scalar(self.adaptive_rtol, "adaptive_rtol")
        if atol <= 0.0 or rtol <= 0.0:
            raise ValueError("adaptive tolerances must be positive")
        object.__setattr__(self, "duration_s", duration)
        object.__setattr__(self, "integrator", method)
        object.__setattr__(self, "numeric_backend", backend)
        object.__setattr__(self, "adaptive_atol", atol)
        object.__setattr__(self, "adaptive_rtol", rtol)
        object.__setattr__(self, "reference_angle_rad", _scalar(self.reference_angle_rad, "reference_angle_rad"))

    def _time(self, value: float) -> float:
        time = _scalar(value, "epoch")
        if not 0.0 <= time <= self.duration_s:
            raise ValueError("epoch outside CR3BP OD coverage")
        return time

    def propagate(self, state: Sequence[float] | np.ndarray, start_s: float, end_s: float) -> np.ndarray:
        x = _state(state)
        start, end = self._time(start_s), self._time(end_s)
        if end < start:
            raise ValueError("CR3BP OD epochs must increase")
        if end == start:
            return x.copy()
        output: list[np.ndarray] = []
        for block in (x[:6], x[6:12]):
            state_out = propagate_cr3bp_state(
                block,
                end - start,
                start,
                system=self.system,
                integrator=self.integrator,
                adaptive_atol=self.adaptive_atol,
                adaptive_rtol=self.adaptive_rtol,
                numeric_backend=self.numeric_backend,
            )
            output.append(state_out)
        return np.concatenate((*output, x[12:]))

    def transition(
        self, state: Sequence[float] | np.ndarray, start_s: float, end_s: float
    ) -> tuple[np.ndarray, np.ndarray]:
        x = _state(state)
        start, end = self._time(start_s), self._time(end_s)
        phi = np.eye(x.size)
        if end == start:
            return x.copy(), phi
        blocks: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for block in (x[:6], x[6:12]):
            state_out, transition = propagate_cr3bp_reference_stm(
                block,
                np.eye(6),
                end - start,
                start,
                system=self.system,
                integrator=self.integrator,
                adaptive_atol=self.adaptive_atol,
                adaptive_rtol=self.adaptive_rtol,
                numeric_backend=self.numeric_backend,
            )
            values.append(state_out)
            blocks.append(transition)
        phi[:6, :6] = blocks[0]
        phi[6:12, 6:12] = blocks[1]
        return np.concatenate((*values, x[12:])), phi

    def state_at(self, initial_state: Sequence[float] | np.ndarray, time_s: float) -> np.ndarray:
        return self.propagate(initial_state, 0.0, time_s)

    def states_at(
        self, initial_state: Sequence[float] | np.ndarray, epochs_s: Sequence[float]
    ) -> tuple[np.ndarray, ...]:
        """Propagate one state to a schedule, retaining one result per epoch.

        The batch estimator calls this hook once per unique timestamp so a
        range and range-rate row at the same epoch share the same propagated
        state.  Other model adapters may provide a more efficient equivalent.
        """

        return tuple(self.state_at(initial_state, time) for time in epochs_s)

    def arc(self, initial_state: Sequence[float] | np.ndarray, epochs_s: Sequence[float]) -> tuple[np.ndarray, ...]:
        times = [_scalar(t, "epoch") for t in epochs_s]
        if any(t < 0.0 or t > self.duration_s for t in times) or any(a > b for a, b in zip(times, times[1:])):
            raise ValueError("epochs must be chronological and inside CR3BP coverage")
        return tuple(self.state_at(initial_state, t) for t in times)

    def body_center(self, body: str, time_s: float = 0.0) -> np.ndarray:
        self._time(time_s)
        key = _normalise_body(body)
        x = (
            -self.system.mu * self.system.distance_km
            if key == "earth"
            else (1.0 - self.system.mu) * self.system.distance_km
        )
        return np.array([x, 0.0, 0.0], dtype=float)

    def body_radius(self, body: str) -> float:
        return EARTH_RADIUS_KM if _normalise_body(body) == "earth" else DEFAULT_LUNAR_RADIUS_KM

    def station_state(self, sensor: CislunarSensor, time_s: float = 0.0) -> np.ndarray:
        time = self._time(time_s)
        body = _normalise_body(sensor.station_body)
        radius = self.body_radius(body) if sensor.station_radius_km is None else sensor.station_radius_km
        latitude, longitude = sensor.station_latitude_rad, sensor.station_longitude_rad
        radial = (
            np.array([cos(latitude) * cos(longitude), cos(latitude) * sin(longitude), sin(latitude)], dtype=float)
            * radius
        )
        position = self.body_center(body, time) + radial
        # Both endpoints use rotating coordinate derivatives. The station
        # is fixed here, so no inertial transport term belongs in its velocity.
        return np.hstack((position, np.zeros(3)))

    def visibility(
        self, state: Sequence[float] | np.ndarray, sensor: CislunarSensor, time_s: float
    ) -> tuple[bool, str]:
        x = _state(state)
        time = self._time(time_s)
        if sensor.kind.startswith("inter_"):
            first, second = x[:6], x[6:12]
            if not _line_clear(first[:3], second[:3], self, time):
                return False, "primary_occultation"
            return True, "visible"
        target = x[6:12] if sensor.target == "b" else x[:6]
        station = self.station_state(sensor, time)
        los = target[:3] - station[:3]
        distance = np.linalg.norm(los)
        if distance <= 0.0:
            return False, "zero_range"
        if not _line_clear(station[:3], target[:3], self, time):
            return False, "primary_occultation"
        if sensor.kind.endswith("bearing") or sensor.kind.startswith("station_"):
            radial = station[:3] - self.body_center(sensor.station_body, time)
            elevation = np.dot(los / distance, radial / np.linalg.norm(radial))
            if elevation < sin(radians(sensor.minimum_elevation_deg)):
                return False, "below_elevation_mask"
        return True, "visible"


def _line_clear(
    first: np.ndarray,
    second: np.ndarray,
    model: CislunarCR3BP,
    time_s: float,
) -> bool:
    segment = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    denominator = float(np.dot(segment, segment))
    for body in ("earth", "moon"):
        center = model.body_center(body, time_s)
        parameter = 0.0 if denominator == 0.0 else float(np.dot(center - first, segment) / denominator)
        parameter = min(max(parameter, 0.0), 1.0)
        nearest = np.asarray(first, dtype=float) + parameter * segment
        radius = model.body_radius(body)
        # A surface station is allowed to touch its own body at the endpoint;
        # an interior chord is always rejected.
        if np.linalg.norm(nearest - center) < radius - 1.0e-8:
            return False
    return True


def _local_angles(los: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    unit = np.asarray(los, dtype=float) / np.linalg.norm(los)
    up = np.array([cos(latitude) * cos(longitude), cos(latitude) * sin(longitude), sin(latitude)])
    east = np.array([-sin(longitude), cos(longitude), 0.0])
    north = np.array([-sin(latitude) * cos(longitude), -sin(latitude) * sin(longitude), cos(latitude)])
    return np.array([atan2(float(np.dot(unit, east)), float(np.dot(unit, north))), asin(float(np.dot(unit, up)))])


def _clock(state: np.ndarray, spacecraft: str, time_s: float, *, enabled: bool) -> tuple[float, float]:
    if not enabled or state.size < 16:
        return 0.0, 0.0
    start = 12 if spacecraft == "a" else 14
    return float(state[start] + state[start + 1] * time_s), float(state[start + 1])


def _bias(state: np.ndarray, bias_name: str | None, bias_names: Sequence[str], *, clock_enabled: bool) -> float:
    if bias_name is None:
        return 0.0
    names = tuple(str(name) for name in bias_names)
    if bias_name not in names:
        raise ValueError(f"observation references unestimated bias {bias_name!r}")
    offset = 16 if clock_enabled else 12
    return float(state[offset + names.index(bias_name)])


def predict_cislunar_observation(
    model: CislunarCR3BP,
    state_at_epoch: Sequence[float] | np.ndarray,
    observation: CislunarObservation | CislunarSensor,
    *,
    time_s: float | None = None,
    bias_names: Sequence[str] = (),
    estimate_clocks: bool | None = None,
) -> np.ndarray:
    """Predict one measurement from a state already expressed at its epoch."""

    x = _state(state_at_epoch)
    clock_enabled = x.size >= 16 if estimate_clocks is None else bool(estimate_clocks)
    if clock_enabled and x.size < 16:
        raise ValueError("estimate_clocks requires four clock states")
    if isinstance(observation, CislunarObservation):
        sensor, time = observation.sensor(), observation.time_s
    elif isinstance(observation, CislunarSensor):
        sensor, time = observation, _scalar(time_s, "time_s") if time_s is not None else None
        if time is None:
            raise ValueError("time_s is required when predicting from a sensor")
    else:
        raise ValueError("observation must be CislunarObservation or CislunarSensor")
    time = model._time(time)
    if sensor.kind in {"state_position", "state_velocity", "state_cartesian"}:
        target = x[6:12] if sensor.target == "b" else x[:6]
        if sensor.kind == "state_position":
            return target[:3].copy()
        if sensor.kind == "state_velocity":
            return target[3:].copy()
        return target.copy()
    if sensor.kind.startswith("inter_"):
        source = x[:6] if sensor.source == "a" else x[6:12]
        target = x[:6] if sensor.target == "a" else x[6:12]
        delta_r = target[:3] - source[:3]
        distance = float(np.linalg.norm(delta_r))
        if distance <= 0.0:
            raise ValueError("inter-spacecraft measurement has zero range")
        radial_rate = float(np.dot(delta_r, target[3:] - source[3:]) / distance)
        clock_source, drift_source = _clock(x, sensor.source, time, enabled=clock_enabled)
        clock_target, drift_target = _clock(x, sensor.target, time, enabled=clock_enabled)
        clock_bias = LIGHT_SPEED_KM_S * (clock_target - clock_source) if sensor.clocked else 0.0
        clock_rate = LIGHT_SPEED_KM_S * (drift_target - drift_source) if sensor.clocked else 0.0
        bias = _bias(x, sensor.bias_name, bias_names, clock_enabled=clock_enabled)
        if sensor.kind == "inter_range":
            return np.array([distance + clock_bias + bias])
        if sensor.kind == "inter_range_rate":
            return np.array([radial_rate + clock_rate + bias])
        return _local_angles(delta_r, 0.0, 0.0)

    target = x[6:12] if sensor.target == "b" else x[:6]
    station = model.station_state(sensor, time)
    delta_r = target[:3] - station[:3]
    distance = float(np.linalg.norm(delta_r))
    if distance <= 0.0:
        raise ValueError("station measurement has zero range")
    radial_rate = float(np.dot(delta_r, target[3:] - station[3:]) / distance)
    clock_bias, clock_rate = _clock(x, sensor.target, time, enabled=clock_enabled)
    bias = _bias(x, sensor.bias_name, bias_names, clock_enabled=clock_enabled)
    if sensor.kind == "station_range":
        return np.array([distance + (LIGHT_SPEED_KM_S * clock_bias if sensor.clocked else 0.0) + bias])
    if sensor.kind == "station_range_rate":
        return np.array([radial_rate + (LIGHT_SPEED_KM_S * clock_rate if sensor.clocked else 0.0) + bias])
    return _local_angles(delta_r, sensor.station_latitude_rad, sensor.station_longitude_rad)


def _sensor_from_mapping(value: Mapping[str, Any]) -> CislunarSensor:
    return CislunarSensor(**dict(value))


def generate_cislunar_observations(
    model: CislunarCR3BP,
    truth_state: Sequence[float] | np.ndarray,
    epochs_s: Sequence[float],
    sensors: Sequence[CislunarSensor | Mapping[str, Any]],
    *,
    seed: int = 0,
    add_noise: bool = True,
    outage_intervals: Iterable[Sequence[float]] | None = None,
    bias_names: Sequence[str] | None = None,
    estimate_clocks: bool | None = None,
) -> CislunarObservationSet:
    """Generate an auditable cislunar observation packet.

    Rows inside an outage or below a visibility mask are omitted, never
    interpolated.  ``requested_count`` and ``omission_reasons`` preserve the
    distinction between no data and a zero residual.

    Supply bias names in truth-state order after the two spacecraft and any
    clocks. Only range and range rate support additive sensor biases.
    Set ``estimate_clocks=False`` for four or more biases without clocks,
    since prediction assumes clocks for states with at least 16 entries.
    """

    truth = _state(truth_state, "truth_state")
    biases = () if bias_names is None else tuple(str(name) for name in bias_names)
    clock_enabled = truth.size >= 16 if estimate_clocks is None else bool(estimate_clocks)
    explicit_layout = bias_names is not None or estimate_clocks is not None
    if explicit_layout:
        names = joint_state_parameter_names(estimate_clocks=clock_enabled, bias_names=biases)
        if truth.size != len(names):
            raise ValueError(f"truth_state has {truth.size} elements; expected {len(names)}")
    times = [_scalar(t, "epoch") for t in epochs_s]
    if any(t < 0.0 or t > model.duration_s for t in times) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("epochs must be chronological and inside CR3BP coverage")
    sensor_rows = tuple(row if isinstance(row, CislunarSensor) else _sensor_from_mapping(row) for row in sensors)
    if not sensor_rows:
        raise ValueError("at least one sensor is required")
    if explicit_layout:
        for sensor in sensor_rows:
            if sensor.bias_name is None:
                continue
            if sensor.bias_name not in biases:
                raise ValueError(f"observation references unestimated bias {sensor.bias_name!r}")
            if sensor.kind not in {"inter_range", "inter_range_rate", "station_range", "station_range_rate"}:
                raise ValueError(f"{sensor.kind} does not support an additive sensor bias")
    outages = _intervals(outage_intervals)
    rng = np.random.default_rng(seed)
    rows: list[CislunarObservation] = []
    reasons: list[str] = []
    requested = len(times) * len(sensor_rows)
    for time in times:
        state = model.state_at(truth, time)
        for sensor in sensor_rows:
            if any(start <= time <= end for start, end in outages):
                reasons.append(f"{sensor.name}:outage@{time:g}")
                continue
            if sensor.kind in {"state_position", "state_velocity", "state_cartesian"}:
                visible = True
            else:
                visible, reason = model.visibility(state, sensor, time)
                if not visible:
                    reasons.append(f"{sensor.name}:{reason}@{time:g}")
                    continue
            exact = predict_cislunar_observation(
                model, state, sensor, time_s=time, bias_names=biases, estimate_clocks=clock_enabled
            )
            sigma = sensor.sigma_vector()
            value = exact + (rng.normal(0.0, sigma) if add_noise else 0.0)
            rows.append(
                CislunarObservation(
                    time_s=time,
                    kind=sensor.kind,
                    value=value,
                    sigma=sigma,
                    source=sensor.source,
                    target=sensor.target,
                    station_body=sensor.station_body,
                    station_latitude_rad=sensor.station_latitude_rad,
                    station_longitude_rad=sensor.station_longitude_rad,
                    station_radius_km=sensor.station_radius_km,
                    minimum_elevation_deg=sensor.minimum_elevation_deg,
                    clocked=sensor.clocked,
                    bias_name=sensor.bias_name,
                    sensor_name=sensor.name,
                )
            )
    return CislunarObservationSet(rows and tuple(rows) or (), requested, requested - len(rows), tuple(reasons), outages)


def joint_state_parameter_names(*, estimate_clocks: bool = True, bias_names: Sequence[str] = ()) -> tuple[str, ...]:
    names = tuple(
        f"{spacecraft}.{component}" for spacecraft in ("a", "b") for component in ("x", "y", "z", "vx", "vy", "vz")
    )
    if estimate_clocks:
        names += ("clock_a.bias_s", "clock_a.drift", "clock_b.bias_s", "clock_b.drift")
    names += tuple(f"bias.{name}" for name in bias_names)
    if len(names) != len(set(names)):
        raise ValueError("bias_names must be unique")
    return names


@dataclass(frozen=True, slots=True)
class CislunarJointODResult:
    state: np.ndarray
    covariance: np.ndarray | None
    observations: tuple[CislunarObservation, ...]
    residuals: np.ndarray
    batch: BatchLeastSquaresResult
    parameter_names: tuple[str, ...]
    observability: dict[str, Any]
    ambiguity_status: str

    def __post_init__(self) -> None:
        state = np.asarray(self.state, dtype=float).reshape(-1).copy()
        residuals = np.asarray(self.residuals, dtype=float).reshape(-1).copy()
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(residuals)):
            raise ValueError("joint OD result must contain finite state and residuals")
        state.flags.writeable = residuals.flags.writeable = False
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "residuals", residuals)
        if self.covariance is not None:
            covariance = validate_covariance(self.covariance, state.size).copy()
            covariance.flags.writeable = False
            object.__setattr__(self, "covariance", covariance)

    @property
    def weighted_rms(self) -> float:
        return float(np.sqrt(np.mean(self.residuals**2))) if self.residuals.size else float("nan")

    @property
    def data_rank(self) -> int:
        return int(self.observability.get("data_rank", 0))

    @property
    def data_full_rank(self) -> bool:
        return bool(self.observability.get("data_full_rank", False))


def _default_scales(
    dimension: int,
    prior_covariance: np.ndarray,
    *,
    estimate_clocks: bool,
    bias_count: int,
    spacecraft_count: int = 2,
) -> np.ndarray:
    base_values = [100.0, 100.0, 100.0, 0.01, 0.01, 0.01] * int(spacecraft_count)
    if estimate_clocks:
        base_values += [1.0e-4, 1.0e-7] * int(spacecraft_count)
    base_values += [10.0] * int(bias_count)
    base = np.asarray(base_values, dtype=float)[:dimension]
    sigma = np.sqrt(np.maximum(np.diag(prior_covariance), np.finfo(float).tiny))
    return np.maximum(base, sigma)


def fit_cislunar_joint_od(
    model: CislunarCR3BP,
    prior_state: Sequence[float] | np.ndarray,
    prior_covariance: Sequence[Sequence[float]] | np.ndarray,
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    estimate_clocks: bool = True,
    bias_names: Sequence[str] = (),
    max_nfev: int = 40,
    robust_loss: str = "linear",
    rank_rtol: float = 1.0e-10,
) -> CislunarJointODResult:
    """Run a centralized batch fit using OEL's shared least-squares solver."""

    prior = _state(prior_state, "prior_state")
    names = joint_state_parameter_names(estimate_clocks=estimate_clocks, bias_names=bias_names)
    if prior.size != len(names):
        raise ValueError(f"prior_state has {prior.size} elements; expected {len(names)}")
    covariance = _covariance(prior_covariance, prior.size, "prior_covariance")
    rows = tuple(observations.observations if isinstance(observations, CislunarObservationSet) else observations)
    if not rows:
        raise ValueError("at least one cislunar observation is required")
    rows = tuple(sorted(rows, key=lambda row: row.time_s))
    if any(not isinstance(row, CislunarObservation) for row in rows):
        raise ValueError("observations must contain CislunarObservation rows")
    expected_biases = set(str(name) for name in bias_names)
    unknown_biases = {row.bias_name for row in rows if row.bias_name is not None} - expected_biases
    if unknown_biases:
        raise ValueError(f"observations reference unestimated biases: {sorted(unknown_biases)}")
    scales = _default_scales(prior.size, covariance, estimate_clocks=estimate_clocks, bias_count=len(bias_names))
    parameters = ParameterSet(
        [EstimatedParameter(name, value, scale) for name, value, scale in zip(names, prior, scales, strict=True)]
    )
    # Velocity perturbations must remain local over the entire arc.
    # A 0.01 km/s step displaces a two-hour trajectory by 72 km.
    step_values = ([0.01] * 3 + [1.0e-5] * 3) * 2
    if estimate_clocks:
        step_values += [1.0e-8, 1.0e-11, 1.0e-8, 1.0e-11]
    step_values += [1.0e-4] * len(bias_names)
    step = np.maximum(scales * 1.0e-5, np.asarray(step_values, dtype=float)[: prior.size])

    def residual(state: np.ndarray) -> np.ndarray:
        values: list[np.ndarray] = []
        epochs = tuple(dict.fromkeys(row.time_s for row in rows))
        state_by_time = dict(
            zip(
                epochs,
                model.states_at(state, epochs)
                if hasattr(model, "states_at")
                else (model.state_at(state, time) for time in epochs),
                strict=True,
            )
        )
        for row in rows:
            predicted = predict_cislunar_observation(
                model,
                state_by_time[row.time_s],
                row,
                bias_names=bias_names,
                estimate_clocks=estimate_clocks,
            )
            values.append(_observation_residual(row.value, predicted, row.kind) / row.sigma)
        return np.concatenate(values)

    result = solve_batch_least_squares(
        parameters,
        residual,
        max_nfev=int(max_nfev),
        robust_loss=robust_loss,
        prior_mean_native=prior,
        prior_covariance_native=covariance,
        jacobian_step_native=step,
        covariance_scale_policy="absolute",
        rank_rtol=rank_rtol,
    )
    data_count = int(sum(row.value.size for row in rows))
    raw = result.raw_residual if result.raw_residual is not None else result.residual
    values = np.asarray(raw[:data_count], dtype=float)
    observability = dict(result.diagnostics.get("observability", {}))
    data_rank = int(observability.get("data_rank", 0))
    ambiguity = "locally_observable" if data_rank >= prior.size else "prior_dominated_or_ambiguous"
    return CislunarJointODResult(
        state=result.x_native,
        covariance=result.covariance_native,
        observations=rows,
        residuals=values,
        batch=result,
        parameter_names=names,
        observability=observability,
        ambiguity_status=ambiguity,
    )


def analyze_cislunar_observability(
    jacobian: Sequence[Sequence[float]] | np.ndarray,
    parameter_names: Sequence[str],
    *,
    scales: Sequence[float] | np.ndarray | None = None,
    rank_rtol: float = 1.0e-10,
    weak_count: int = 3,
) -> dict[str, Any]:
    """Return scaled data rank and weak directions without inventing certainty."""

    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or matrix.shape[1] != len(parameter_names):
        raise ValueError("jacobian must be finite and match parameter_names")
    scale = np.ones(matrix.shape[1]) if scales is None else np.asarray(scales, dtype=float).reshape(-1)
    if scale.size != matrix.shape[1] or np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("scales must contain one finite positive value per parameter")
    scaled = matrix * scale[None, :]
    # Reduced SVD omits exact right-null directions for a wide design.
    u, singular, vt = np.linalg.svd(scaled, full_matrices=scaled.shape[0] < scaled.shape[1])
    del u
    threshold = (
        0.0 if not singular.size else max(matrix.shape) * np.finfo(float).eps * singular[0] + rank_rtol * singular[0]
    )
    rank = int(np.count_nonzero(singular > threshold))
    weak = []
    for vector in vt[max(0, len(vt) - int(weak_count)) :]:
        # The design acts on scaled coordinates, dx = diag(scale) @ vector.
        native = vector * scale
        native /= max(np.linalg.norm(native), np.finfo(float).tiny)
        weak.append(
            {
                "direction": native.tolist(),
                "components": {name: float(value) for name, value in zip(parameter_names, native, strict=True)},
            }
        )
    return {
        "parameter_names": list(parameter_names),
        "data_rank": rank,
        "parameter_count": matrix.shape[1],
        "data_full_rank": rank == matrix.shape[1],
        "singular_values": singular.tolist(),
        "weak_directions": weak,
        "rank_rtol": rank_rtol,
    }


@dataclass(frozen=True, slots=True)
class CislunarAmbiguityReport:
    solutions: tuple[CislunarJointODResult, ...]
    cost_difference: float
    state_separation_km: float
    ambiguous: bool


def assess_cislunar_ambiguity(
    model: CislunarCR3BP,
    candidates: Sequence[Sequence[float] | np.ndarray],
    prior_covariance: Sequence[Sequence[float]] | np.ndarray,
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    estimate_clocks: bool = True,
    bias_names: Sequence[str] = (),
    cost_tolerance: float = 1.0,
    max_nfev: int = 40,
) -> CislunarAmbiguityReport:
    """Fit symmetry-related starts and retain a visible ambiguity control."""

    if len(candidates) < 2:
        raise ValueError("at least two candidate starts are required")
    solutions = tuple(
        fit_cislunar_joint_od(
            model,
            candidate,
            prior_covariance,
            observations,
            estimate_clocks=estimate_clocks,
            bias_names=bias_names,
            max_nfev=max_nfev,
        )
        for candidate in candidates
    )
    costs = np.array([solution.batch.cost for solution in solutions], dtype=float)
    separation = float(np.linalg.norm(solutions[0].state[:3] - solutions[1].state[:3]))
    return CislunarAmbiguityReport(
        solutions=solutions,
        cost_difference=float(np.max(costs) - np.min(costs)),
        state_separation_km=separation,
        ambiguous=bool(separation > 1.0 and np.max(costs) - np.min(costs) <= float(cost_tolerance)),
    )


@dataclass(frozen=True, slots=True)
class CislunarDistributedSolution:
    spacecraft: str
    state: np.ndarray
    covariance: np.ndarray | None
    batch: BatchLeastSquaresResult
    data_rank: int
    disposition: str


@dataclass(frozen=True, slots=True)
class CislunarPairStudy:
    joint: CislunarJointODResult
    distributed_a: CislunarDistributedSolution
    distributed_b: CislunarDistributedSolution
    train_observations: tuple[CislunarObservation, ...]
    holdout_observations: tuple[CislunarObservation, ...]
    holdout_metrics: dict[str, dict[str, float | None]]
    controls: dict[str, Any]
    disposition: str


def _distributed_indices(spacecraft: str, *, estimate_clocks: bool) -> np.ndarray:
    key = _normalise_spacecraft(spacecraft)
    base = list(range(0, 6) if key == "a" else range(6, 12))
    if estimate_clocks:
        base.extend((12, 13) if key == "a" else (14, 15))
    return np.asarray(base, dtype=int)


def _fit_distributed_block(
    model: CislunarCR3BP,
    spacecraft: str,
    shared_state: np.ndarray,
    shared_prior: np.ndarray,
    shared_covariance: np.ndarray,
    rows: Sequence[CislunarObservation],
    *,
    estimate_clocks: bool,
    bias_names: Sequence[str],
    max_nfev: int,
) -> CislunarDistributedSolution:
    indices = _distributed_indices(spacecraft, estimate_clocks=estimate_clocks)
    local_prior = shared_prior[indices]
    local_covariance = shared_covariance[np.ix_(indices, indices)]
    all_names = joint_state_parameter_names(estimate_clocks=estimate_clocks, bias_names=())
    names = tuple(all_names[int(index)] for index in indices)
    scales = _default_scales(
        len(indices),
        local_covariance,
        estimate_clocks=estimate_clocks,
        bias_count=0,
        spacecraft_count=1,
    )
    parameters = ParameterSet(
        [EstimatedParameter(name, value, scale) for name, value, scale in zip(names, local_prior, scales, strict=True)]
    )
    step = np.maximum(scales * 1.0e-5, np.array([0.01] * 6 + ([1.0e-8, 1.0e-11] if estimate_clocks else [])))

    def residual(local_state: np.ndarray) -> np.ndarray:
        full = shared_state.copy()
        full[indices] = local_state
        values = []
        for row in rows:
            predicted = predict_cislunar_observation(
                model,
                model.state_at(full, row.time_s),
                row,
                bias_names=bias_names,
                estimate_clocks=estimate_clocks,
            )
            values.append(_observation_residual(row.value, predicted, row.kind) / row.sigma)
        return np.concatenate(values)

    result = solve_batch_least_squares(
        parameters,
        residual,
        max_nfev=max_nfev,
        prior_mean_native=local_prior,
        prior_covariance_native=local_covariance,
        jacobian_step_native=step,
        covariance_scale_policy="absolute",
    )
    rank = int(result.diagnostics.get("observability", {}).get("data_rank", 0))
    disposition = "conditioned_on_shared_prior" if rank < len(indices) else "locally_observable_conditioned_solution"
    covariance = result.covariance_native
    return CislunarDistributedSolution(
        spacecraft=_normalise_spacecraft(spacecraft),
        state=result.x_native,
        covariance=covariance,
        batch=result,
        data_rank=rank,
        disposition=disposition,
    )


def evaluate_cislunar_solution(
    model: CislunarCR3BP,
    state: Sequence[float] | np.ndarray,
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    bias_names: Sequence[str] = (),
    estimate_clocks: bool | None = None,
) -> dict[str, float | None]:
    """Score a fixed solution on a disjoint observation packet."""

    x = _state(state)
    rows = tuple(observations.observations if isinstance(observations, CislunarObservationSet) else observations)
    if not rows:
        return {"count": 0.0, "weighted_rms": None, "max_abs_sigma": None}
    residuals = []
    for row in rows:
        predicted = predict_cislunar_observation(
            model,
            model.state_at(x, row.time_s),
            row,
            bias_names=bias_names,
            estimate_clocks=estimate_clocks,
        )
        residuals.extend((_observation_residual(row.value, predicted, row.kind) / row.sigma).tolist())
    values = np.asarray(residuals, dtype=float)
    return {
        "count": float(values.size),
        "weighted_rms": float(np.sqrt(np.mean(values**2))),
        "max_abs_sigma": float(np.max(np.abs(values))),
    }


def run_cislunar_pair_study(
    model: CislunarCR3BP,
    prior_state: Sequence[float] | np.ndarray,
    prior_covariance: Sequence[Sequence[float]] | np.ndarray,
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    holdout_observations: CislunarObservationSet | Sequence[CislunarObservation] | None = None,
    truth_state: Sequence[float] | np.ndarray | None = None,
    estimate_clocks: bool = True,
    bias_names: Sequence[str] = (),
    drop_indices: Iterable[int] = (),
    link_delay_s: float = 0.0,
    distributed_iterations: int = 2,
    max_nfev: int = 20,
) -> CislunarPairStudy:
    """Compare centralized joint OD with bounded distributed pair updates.

    The distributed path alternates local six-state (and, when enabled, local
    clock) fits while exchanging the latest state block.  Every local fit is
    conditioned on the same declared shared prior; the other spacecraft is
    never replaced by truth.  This is a bounded distributed control, not a
    claim of independent absolute navigation.
    """

    if distributed_iterations <= 0:
        raise ValueError("distributed_iterations must be positive")
    prior = _state(prior_state, "prior_state")
    expected = 12 + (4 if estimate_clocks else 0) + len(bias_names)
    if prior.size != expected:
        raise ValueError(f"prior_state has {prior.size} elements; expected {expected}")
    covariance = _covariance(prior_covariance, prior.size, "prior_covariance")
    requested_drops = tuple(int(index) for index in drop_indices)
    controlled = apply_cislunar_link_controls(observations, drop_indices=requested_drops, link_delay_s=link_delay_s)
    train = tuple(controlled.observations)
    if not train:
        raise ValueError("link controls removed every training observation")
    joint = fit_cislunar_joint_od(
        model,
        prior,
        covariance,
        train,
        estimate_clocks=estimate_clocks,
        bias_names=bias_names,
        max_nfev=max_nfev,
    )
    shared = prior.copy()
    distributed_a: CislunarDistributedSolution | None = None
    distributed_b: CislunarDistributedSolution | None = None
    for _ in range(int(distributed_iterations)):
        distributed_a = _fit_distributed_block(
            model,
            "a",
            shared,
            prior,
            covariance,
            train,
            estimate_clocks=estimate_clocks,
            bias_names=bias_names,
            max_nfev=max_nfev,
        )
        shared[_distributed_indices("a", estimate_clocks=estimate_clocks)] = distributed_a.state
        distributed_b = _fit_distributed_block(
            model,
            "b",
            shared,
            prior,
            covariance,
            train,
            estimate_clocks=estimate_clocks,
            bias_names=bias_names,
            max_nfev=max_nfev,
        )
        shared[_distributed_indices("b", estimate_clocks=estimate_clocks)] = distributed_b.state
    assert distributed_a is not None and distributed_b is not None
    if holdout_observations is None:
        holdout = ()
    else:
        holdout = tuple(
            holdout_observations.observations
            if isinstance(holdout_observations, CislunarObservationSet)
            else holdout_observations
        )
    holdout_metrics = {
        "joint": evaluate_cislunar_solution(
            model, joint.state, holdout, bias_names=bias_names, estimate_clocks=estimate_clocks
        ),
        "distributed_shared": evaluate_cislunar_solution(
            model, shared, holdout, bias_names=bias_names, estimate_clocks=estimate_clocks
        ),
    }
    truth_error: dict[str, float] = {}
    if truth_state is not None:
        truth = _state(truth_state, "truth_state")
        if truth.size != prior.size:
            raise ValueError("truth_state must match prior_state dimension")
        truth_error = {
            "joint_position_error_km": float(np.linalg.norm(joint.state[:3] - truth[:3])),
            "distributed_a_position_error_km": float(np.linalg.norm(distributed_a.state[:3] - truth[:3])),
            "distributed_b_position_error_km": float(np.linalg.norm(distributed_b.state[:3] - truth[6:9])),
        }
    controls = {
        "link_drop_count": len(set(requested_drops)),
        "link_delay_s": float(link_delay_s),
        "distributed_iterations": int(distributed_iterations),
        "shared_prior_used": True,
        "truth_used_for_scoring_only": truth_state is not None,
        "train_count": len(train),
        "holdout_count": len(holdout),
        "fresh_geometry_noise_holdout": bool(holdout),
        **truth_error,
    }
    disposition = (
        "absolute_solution_not_qualified_data_rank_deficient"
        if not joint.data_full_rank
        else "joint_data_locally_observable_distributed_conditioned_on_shared_prior"
    )
    return CislunarPairStudy(
        joint, distributed_a, distributed_b, train, holdout, holdout_metrics, controls, disposition
    )


@dataclass(frozen=True, slots=True)
class CislunarFilterRecord:
    time_s: float
    observation: CislunarObservation
    predicted_state: np.ndarray
    predicted_covariance: np.ndarray
    filtered_state: np.ndarray
    filtered_covariance: np.ndarray
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    transition_from_previous: np.ndarray


@dataclass(frozen=True, slots=True)
class CislunarFilterHistory:
    records: tuple[CislunarFilterRecord, ...]
    smoothed_states: tuple[np.ndarray, ...]
    smoothed_covariances: tuple[np.ndarray, ...]
    estimator: str


def _measurement_jacobian(
    model: CislunarCR3BP,
    state: np.ndarray,
    row: CislunarObservation,
    bias_names: Sequence[str],
    estimate_clocks: bool,
) -> tuple[np.ndarray, np.ndarray]:
    predicted = predict_cislunar_observation(model, state, row, bias_names=bias_names, estimate_clocks=estimate_clocks)
    steps = [0.05] * 12
    if estimate_clocks:
        steps += [1.0e-7, 1.0e-10, 1.0e-7, 1.0e-10]
    steps += [1.0e-3] * len(bias_names)
    jacobian = np.empty((predicted.size, state.size), dtype=float)
    for index, step in enumerate(steps):
        plus, minus = state.copy(), state.copy()
        plus[index] += step
        minus[index] -= step
        p = predict_cislunar_observation(model, plus, row, bias_names=bias_names, estimate_clocks=estimate_clocks)
        m = predict_cislunar_observation(model, minus, row, bias_names=bias_names, estimate_clocks=estimate_clocks)
        jacobian[:, index] = _observation_residual(p, m, row.kind) / (2.0 * step)
    return predicted, jacobian


def _stable_sigma_points(
    state: np.ndarray, covariance: np.ndarray, alpha: float, beta: float, kappa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dimension = state.size
    lam = alpha * alpha * (dimension + kappa) - dimension
    scale = dimension + lam
    if scale <= 0.0:
        raise ValueError("UKF sigma-point scaling must be positive")
    matrix = 0.5 * (covariance + covariance.T) * scale
    try:
        root = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(matrix)
        root = vectors @ np.diag(np.sqrt(np.maximum(values, 1.0e-15)))
    points = [state.copy()]
    for index in range(dimension):
        points.extend((state + root[:, index], state - root[:, index]))
    weights_mean = np.full(2 * dimension + 1, 1.0 / (2.0 * scale))
    weights_cov = weights_mean.copy()
    weights_mean[0] = lam / scale
    weights_cov[0] = weights_mean[0] + 1.0 - alpha * alpha + beta
    return np.asarray(points), weights_mean, weights_cov


def _predict_measurement_mean(values: np.ndarray, weights: np.ndarray, kind: str) -> np.ndarray:
    mean = np.sum(weights[:, None] * values, axis=0)
    if kind.endswith("bearing"):
        mean = mean.copy()
        mean[0] = atan2(float(np.sum(weights * np.sin(values[:, 0]))), float(np.sum(weights * np.cos(values[:, 0]))))
    return mean


def filter_cislunar_joint_od(
    model: CislunarCR3BP,
    prior_state: Sequence[float] | np.ndarray,
    prior_covariance: Sequence[Sequence[float]] | np.ndarray,
    observations: CislunarObservationSet | Sequence[CislunarObservation],
    *,
    estimator: str = "ekf",
    process_noise: Sequence[Sequence[float]] | np.ndarray | None = None,
    bias_names: Sequence[str] = (),
    estimate_clocks: bool | None = None,
    ukf_alpha: float = 0.2,
    ukf_beta: float = 2.0,
    ukf_kappa: float = 0.0,
) -> CislunarFilterHistory:
    """Run a centralized EKF or UKF and a fixed-interval RTS smoother."""

    x = _state(prior_state, "prior_state")
    clock_enabled = x.size >= 16 if estimate_clocks is None else bool(estimate_clocks)
    expected_size = 12 + (4 if clock_enabled else 0) + len(bias_names)
    if x.size != expected_size:
        raise ValueError(f"prior_state has {x.size} elements; expected {expected_size}")
    p = _covariance(prior_covariance, x.size, "prior_covariance")
    rows = tuple(observations.observations if isinstance(observations, CislunarObservationSet) else observations)
    if any(not isinstance(row, CislunarObservation) for row in rows):
        raise ValueError("observations must contain CislunarObservation rows")
    # A sequential filter consumes measurements when they arrive.  Sorting
    # only by acquisition epoch would silently let a late row influence an
    # earlier filter record whenever a link delay or an explicit arrival tag
    # is present.  Preserve the causal order and fail closed for genuinely
    # out-of-sequence epochs; handling those requires a dedicated OOS update,
    # not a retrospective reordering of the forward pass.
    rows = tuple(sorted(rows, key=lambda row: (row.arrival_time_s, row.time_s)))
    previous_measurement_time: float | None = None
    for row in rows:
        if previous_measurement_time is not None and row.time_s < previous_measurement_time:
            raise ValueError("out-of-sequence measurement epochs require a causal OOS update")
        previous_measurement_time = row.time_s
    if not rows:
        raise ValueError("at least one observation is required")
    method = str(estimator).strip().lower()
    if method not in {"ekf", "ukf"}:
        raise ValueError("estimator must be 'ekf' or 'ukf'")
    if process_noise is None:
        q = np.zeros_like(p)
    else:
        q = validate_covariance(np.asarray(process_noise, dtype=float), x.size, name="process_noise").copy()
    records: list[CislunarFilterRecord] = []
    previous_time = 0.0
    for row in rows:
        if row.time_s < previous_time:
            raise ValueError("observations must be chronological")
        if method == "ekf":
            predicted, transition = model.transition(x, previous_time, row.time_s)
            predicted_covariance = transition @ p @ transition.T + q
            predicted_measurement, jacobian = _measurement_jacobian(model, predicted, row, bias_names, clock_enabled)
            innovation = _observation_residual(row.value, predicted_measurement, row.kind)
            measurement_covariance = np.diag(row.sigma**2)
            innovation_covariance = jacobian @ predicted_covariance @ jacobian.T + measurement_covariance
            gain = np.linalg.solve(innovation_covariance, jacobian @ predicted_covariance).T
            updated = predicted + gain @ innovation
            identity = np.eye(x.size)
            filtered_covariance = (identity - gain @ jacobian) @ predicted_covariance @ (
                identity - gain @ jacobian
            ).T + gain @ measurement_covariance @ gain.T
        else:
            points, weights_mean, weights_cov = _stable_sigma_points(
                x, p, float(ukf_alpha), float(ukf_beta), float(ukf_kappa)
            )
            propagated = np.asarray([model.propagate(point, previous_time, row.time_s) for point in points])
            predicted = np.sum(weights_mean[:, None] * propagated, axis=0)
            predicted_covariance = q.copy()
            cross = np.zeros((x.size, x.size))
            for weight, point, item in zip(weights_cov, points, propagated, strict=True):
                predicted_covariance += weight * np.outer(item - predicted, item - predicted)
                cross += weight * np.outer(point - x, item - predicted)
            transition = np.linalg.solve(p, cross).T
            # Q enters the state observed at this epoch, not the lag
            # covariance used for the smoother transition above.
            if np.any(q):
                propagated, weights_mean, weights_cov = _stable_sigma_points(
                    predicted, predicted_covariance, float(ukf_alpha), float(ukf_beta), float(ukf_kappa)
                )
            predicted_measurements = np.asarray(
                [
                    predict_cislunar_observation(model, item, row, bias_names=bias_names, estimate_clocks=clock_enabled)
                    for item in propagated
                ]
            )
            predicted_measurement = _predict_measurement_mean(predicted_measurements, weights_mean, row.kind)
            innovation = _observation_residual(row.value, predicted_measurement, row.kind)
            measurement_covariance = np.diag(row.sigma**2)
            innovation_covariance = measurement_covariance.copy()
            cross_measurement = np.zeros((x.size, predicted_measurement.size))
            for weight, item, measurement in zip(weights_cov, propagated, predicted_measurements, strict=True):
                delta_measurement = _observation_residual(measurement, predicted_measurement, row.kind)
                innovation_covariance += weight * np.outer(delta_measurement, delta_measurement)
                cross_measurement += weight * np.outer(item - predicted, delta_measurement)
            gain = np.linalg.solve(innovation_covariance, cross_measurement.T).T
            updated = predicted + gain @ innovation
            filtered_covariance = predicted_covariance - gain @ innovation_covariance @ gain.T
        filtered_covariance = 0.5 * (filtered_covariance + filtered_covariance.T)
        records.append(
            CislunarFilterRecord(
                row.time_s,
                row,
                predicted.copy(),
                predicted_covariance.copy(),
                updated.copy(),
                filtered_covariance.copy(),
                innovation.copy(),
                innovation_covariance.copy(),
                transition.copy(),
            )
        )
        x, p, previous_time = updated, filtered_covariance, row.time_s

    smooth_x = [record.filtered_state.copy() for record in records]
    smooth_p = [record.filtered_covariance.copy() for record in records]
    for index in range(len(records) - 2, -1, -1):
        following = records[index + 1]
        cross = records[index].filtered_covariance @ following.transition_from_previous.T
        gain = np.linalg.solve(following.predicted_covariance, cross.T).T
        smooth_x[index] = records[index].filtered_state + gain @ (smooth_x[index + 1] - following.predicted_state)
        smooth_p[index] = (
            records[index].filtered_covariance + gain @ (smooth_p[index + 1] - following.predicted_covariance) @ gain.T
        )
        smooth_p[index] = 0.5 * (smooth_p[index] + smooth_p[index].T)
    return CislunarFilterHistory(tuple(records), tuple(smooth_x), tuple(smooth_p), method)


__all__ = [
    "CislunarAmbiguityReport",
    "CislunarCR3BP",
    "CislunarFilterHistory",
    "CislunarFilterRecord",
    "CislunarJointODResult",
    "CislunarObservation",
    "CislunarObservationSet",
    "CislunarSensor",
    "LIGHT_SPEED_KM_S",
    "analyze_cislunar_observability",
    "apply_cislunar_link_controls",
    "assess_cislunar_ambiguity",
    "evaluate_cislunar_solution",
    "filter_cislunar_joint_od",
    "fit_cislunar_joint_od",
    "generate_cislunar_observations",
    "joint_state_parameter_names",
    "measurement_dimension",
    "predict_cislunar_observation",
    "run_cislunar_pair_study",
    "CislunarDistributedSolution",
    "CislunarPairStudy",
]
