"""Geometry-aware tracking-network design and confirmation utilities.

This module is intentionally an analysis owner rather than a second OD solver.
It turns a caller-supplied OEL geometry history into typed pass candidates,
screens schedules with an explicitly declared information model, and provides
deterministic exhaustive/budgeted search.  The final decision must be checked
by a caller supplied nonlinear estimator through :func:`paired_confirmation`.

The screening covariance is useful for ranking and budget trade studies.  It
is not an orbit-accuracy claim: the confirmation helpers retain actual errors,
paired noise seeds, stress assumptions, and unresolved classifications.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.utils.geodesy import WGS84_A_KM, ecef_to_enu_rotation, geodetic_to_ecef_km

TRACKING_NETWORK_SCHEMA = "oel.tracking_network.v1"
TRACKING_NETWORK_SEARCH_SCHEMA = "oel.tracking_network_search.v1"
TRACKING_NETWORK_CONFIRMATION_SCHEMA = "oel.tracking_network_confirmation.v1"
MAX_EXHAUSTIVE_OPPORTUNITIES = 18
_EPS = 1.0e-12


class TrackingNetworkError(ValueError):
    """Raised when tracking-network inputs or evidence are invalid."""


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TrackingNetworkError(f"{field} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TrackingNetworkError(f"{field} must be finite.") from exc
    if not math.isfinite(result):
        raise TrackingNetworkError(f"{field} must be finite.")
    return result


def _positive(value: Any, field: str) -> float:
    result = _finite(value, field)
    if result <= 0.0:
        raise TrackingNetworkError(f"{field} must be positive.")
    return result


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrackingNetworkError(f"{field} must be non-empty text.")
    return value.strip()


def _finite_array(value: Any, shape: tuple[int, ...], field: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TrackingNetworkError(f"{field} must be finite numeric data.") from exc
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise TrackingNetworkError(f"{field} must have shape {shape} and contain finite values.")
    return array


def _canonical_sha256(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TrackingNetworkError("Value cannot be represented as canonical JSON.") from exc
    return hashlib.sha256(encoded).hexdigest()


def _as_station(raw: Any) -> tuple[str, float, float, float]:
    """Normalize an OEL TrackingStation or equivalent mapping."""

    if hasattr(raw, "station_id"):
        station_id = raw.station_id
        latitude = raw.latitude_deg
        longitude = raw.longitude_deg
        altitude = raw.altitude_km
    elif isinstance(raw, Mapping):
        station_id = raw.get("station_id", raw.get("id"))
        latitude = raw.get("latitude_deg", raw.get("lat_deg", raw.get("latitude")))
        longitude = raw.get("longitude_deg", raw.get("lon_deg", raw.get("longitude")))
        altitude = raw.get("altitude_km", raw.get("alt_km", raw.get("altitude", 0.0)))
    else:
        raise TrackingNetworkError("Each station must be an OEL TrackingStation or mapping.")
    station_id = _text(station_id, "station_id")
    latitude = _finite(latitude, f"{station_id}.latitude_deg")
    longitude = _finite(longitude, f"{station_id}.longitude_deg")
    altitude = _finite(altitude, f"{station_id}.altitude_km")
    if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
        raise TrackingNetworkError(f"Station {station_id!r} latitude/longitude is out of bounds.")
    if altitude < -WGS84_A_KM:
        raise TrackingNetworkError(f"Station {station_id!r} altitude is invalid.")
    return station_id, latitude, longitude, altitude


def _pass_observation_count(start_s: float, end_s: float, cadence_s: float) -> int:
    """Count epochs starting at pass acquisition, excluding the closing boundary."""
    intervals = _finite((end_s - start_s) / cadence_s, "pass duration / cadence")
    count = max(1, math.ceil(intervals - _EPS))
    # Subtracting large epochs can put an exact multiple just above an
    # integer. Allow one epoch rounding step at the closing boundary, but
    # never discard an entire cadence when the epochs are coarsely spaced.
    tolerance_s = min(max(math.ulp(start_s), math.ulp(end_s)), cadence_s / 2)
    last_s = start_s + (count - 1) * cadence_s
    if count > 1 and end_s - last_s <= tolerance_s:
        count -= 1
    return count


@dataclass(frozen=True)
class TrackingPass:
    """One forecast pass and its first-order measurement geometry.

    ``geometry_matrix`` rows are observation partials with respect to the
    declared six-component Cartesian state.  A generated range pass has one
    row; a generated range/range-rate pass has two rows.  Callers using a
    higher-fidelity OEL sensitivity may provide additional rows directly.
    """

    pass_id: str
    station_id: str
    start_s: float
    end_s: float
    cadence_s: float
    cost_station_minutes: float
    quality_sigma_km: float
    geometry_matrix: tuple[tuple[float, ...], ...]
    forecast_issue_s: float = 0.0
    setup_time_s: float = 0.0
    sensor: str = "range"
    available: bool = True
    geometry_score: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pass_id", _text(self.pass_id, "pass_id"))
        object.__setattr__(self, "station_id", _text(self.station_id, "station_id"))
        start = _finite(self.start_s, "start_s")
        end = _finite(self.end_s, "end_s")
        if end <= start:
            raise TrackingNetworkError("Pass end_s must be after start_s.")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        object.__setattr__(self, "cadence_s", _positive(self.cadence_s, "cadence_s"))
        cost = _finite(self.cost_station_minutes, "cost_station_minutes")
        if cost < 0.0:
            raise TrackingNetworkError("cost_station_minutes must be nonnegative.")
        object.__setattr__(self, "cost_station_minutes", cost)
        object.__setattr__(self, "quality_sigma_km", _positive(self.quality_sigma_km, "quality_sigma_km"))
        object.__setattr__(self, "forecast_issue_s", _finite(self.forecast_issue_s, "forecast_issue_s"))
        setup = _finite(self.setup_time_s, "setup_time_s")
        if setup < 0.0:
            raise TrackingNetworkError("setup_time_s must be nonnegative.")
        object.__setattr__(self, "setup_time_s", setup)
        sensor = _text(self.sensor, "sensor").lower()
        object.__setattr__(self, "sensor", sensor)
        if not isinstance(self.available, (bool, np.bool_)):
            raise TrackingNetworkError("available must be boolean.")
        object.__setattr__(self, "available", bool(self.available))
        score = _finite(self.geometry_score, "geometry_score")
        object.__setattr__(self, "geometry_score", score)
        try:
            matrix = np.asarray(self.geometry_matrix, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrackingNetworkError("geometry_matrix must be finite numeric data.") from exc
        if matrix.ndim != 2 or matrix.shape[1] != 6 or matrix.shape[0] < 1 or not np.all(np.isfinite(matrix)):
            raise TrackingNetworkError("geometry_matrix must have shape (rows, 6) and contain finite values.")
        object.__setattr__(self, "geometry_matrix", tuple(tuple(float(v) for v in row) for row in matrix))
        if not isinstance(self.metadata, Mapping):
            raise TrackingNetworkError("metadata must be a mapping.")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def observation_count(self) -> int:
        return _pass_observation_count(self.start_s, self.end_s, self.cadence_s)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["geometry_matrix"] = [list(row) for row in self.geometry_matrix]
        result["metadata"] = dict(self.metadata)
        result["duration_s"] = self.duration_s
        result["observation_count"] = self.observation_count
        return result


@dataclass(frozen=True)
class NetworkConstraints:
    """Forecast-time constraints and the declared covariance screen."""

    horizon_start_s: float
    horizon_end_s: float
    decision_time_s: float = 0.0
    station_minutes_budget: float | None = None
    minimum_pass_duration_s: float = 0.0
    maximum_cadence_s: float | None = None
    maximum_simultaneous_passes: int = 1
    setup_time_s: float = 0.0
    station_outages: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    minimum_passes: int = 0
    position_requirement_km: float = math.inf
    forecast_matrix: tuple[tuple[float, ...], ...] = field(
        default_factory=lambda: tuple(tuple(float(i == j) for j in range(6)) for i in range(6))
    )
    prior_covariance: tuple[tuple[float, ...], ...] = field(
        default_factory=lambda: tuple(tuple(float(i == j) for j in range(6)) for i in range(6))
    )
    station_bias_sigma_km: Mapping[str, float] = field(default_factory=dict)
    station_bias_correlation: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    exhaustive_limit: int = MAX_EXHAUSTIVE_OPPORTUNITIES
    max_evaluations: int = 10000

    def __post_init__(self) -> None:
        start = _finite(self.horizon_start_s, "horizon_start_s")
        end = _finite(self.horizon_end_s, "horizon_end_s")
        if end <= start:
            raise TrackingNetworkError("horizon_end_s must be after horizon_start_s.")
        object.__setattr__(self, "horizon_start_s", start)
        object.__setattr__(self, "horizon_end_s", end)
        decision = _finite(self.decision_time_s, "decision_time_s")
        object.__setattr__(self, "decision_time_s", decision)
        if self.station_minutes_budget is not None:
            budget = _finite(self.station_minutes_budget, "station_minutes_budget")
            if budget < 0.0:
                raise TrackingNetworkError("station_minutes_budget must be nonnegative.")
            object.__setattr__(self, "station_minutes_budget", budget)
        minimum = _finite(self.minimum_pass_duration_s, "minimum_pass_duration_s")
        if minimum < 0.0:
            raise TrackingNetworkError("minimum_pass_duration_s must be nonnegative.")
        object.__setattr__(self, "minimum_pass_duration_s", minimum)
        if self.maximum_cadence_s is not None:
            object.__setattr__(self, "maximum_cadence_s", _positive(self.maximum_cadence_s, "maximum_cadence_s"))
        if (
            isinstance(self.maximum_simultaneous_passes, bool)
            or not isinstance(self.maximum_simultaneous_passes, (int, np.integer))
            or int(self.maximum_simultaneous_passes) < 1
        ):
            raise TrackingNetworkError("maximum_simultaneous_passes must be a positive integer.")
        object.__setattr__(self, "maximum_simultaneous_passes", int(self.maximum_simultaneous_passes))
        setup = _finite(self.setup_time_s, "setup_time_s")
        if setup < 0.0:
            raise TrackingNetworkError("setup_time_s must be nonnegative.")
        object.__setattr__(self, "setup_time_s", setup)
        if (
            isinstance(self.minimum_passes, bool)
            or not isinstance(self.minimum_passes, (int, np.integer))
            or int(self.minimum_passes) < 0
        ):
            raise TrackingNetworkError("minimum_passes must be a nonnegative integer.")
        object.__setattr__(self, "minimum_passes", int(self.minimum_passes))
        try:
            requirement = float(self.position_requirement_km)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrackingNetworkError("position_requirement_km must be positive or infinity.") from exc
        if isinstance(self.position_requirement_km, (bool, np.bool_)) or not requirement > 0.0:
            raise TrackingNetworkError("position_requirement_km must be positive or infinity.")
        object.__setattr__(self, "position_requirement_km", requirement)
        matrix = _finite_array(self.forecast_matrix, (6, 6), "forecast_matrix")
        prior = _finite_array(self.prior_covariance, (6, 6), "prior_covariance")
        if not np.allclose(matrix, np.asarray(matrix).reshape(6, 6)):
            raise TrackingNetworkError("forecast_matrix is invalid.")
        if not np.allclose(prior, prior.T, rtol=0.0, atol=1.0e-12):
            raise TrackingNetworkError("prior_covariance must be symmetric.")
        eig = np.linalg.eigvalsh(prior)
        if float(np.min(eig)) <= 0.0:
            raise TrackingNetworkError("prior_covariance must be positive definite.")
        object.__setattr__(self, "forecast_matrix", tuple(tuple(float(v) for v in row) for row in matrix))
        object.__setattr__(self, "prior_covariance", tuple(tuple(float(v) for v in row) for row in prior))
        outages: dict[str, tuple[tuple[float, float], ...]] = {}
        for station, intervals in self.station_outages.items():
            station_id = _text(station, "station_outages station")
            if station_id in outages:
                raise TrackingNetworkError("Duplicate station_outages station.")
            normalized = []
            for interval in intervals:
                if (
                    not isinstance(interval, Sequence)
                    or isinstance(interval, (str, bytes, bytearray))
                    or len(interval) != 2
                ):
                    raise TrackingNetworkError("Each station outage must contain start and end.")
                left, right = (_finite(v, "station outage") for v in interval)
                if right <= left:
                    raise TrackingNetworkError("Station outage end must be after start.")
                normalized.append((left, right))
            outages[station_id] = tuple(sorted(normalized))
        object.__setattr__(self, "station_outages", outages)
        bias = {}
        for station, sigma in self.station_bias_sigma_km.items():
            station = _text(station, "station_bias_sigma_km station")
            if station in bias:
                raise TrackingNetworkError("Duplicate station_bias_sigma_km station.")
            bias[station] = _finite(sigma, "station_bias_sigma_km")
            if bias[station] < 0.0:
                raise TrackingNetworkError("station_bias_sigma_km values must be nonnegative.")
        object.__setattr__(self, "station_bias_sigma_km", bias)
        correlations = {}
        for left, row in self.station_bias_correlation.items():
            left = _text(left, "station_bias_correlation station")
            if not isinstance(row, Mapping):
                raise TrackingNetworkError("station_bias_correlation rows must be mappings.")
            normalized_row = {}
            for right, value in row.items():
                right = _text(right, "station_bias_correlation station")
                correlation = _finite(value, "correlation")
                if not -1.0 <= correlation <= 1.0:
                    raise TrackingNetworkError("station_bias_correlation entries must lie in [-1, 1].")
                normalized_row[right] = correlation
            if left in normalized_row and abs(normalized_row[left] - 1.0) > 1.0e-12:
                raise TrackingNetworkError("station_bias_correlation diagonal entries must equal one.")
            correlations[left] = normalized_row
        for left, row in correlations.items():
            for right, value in row.items():
                reverse = correlations.get(right, {}).get(left)
                if reverse is not None and abs(value - reverse) > 1.0e-12:
                    raise TrackingNetworkError(
                        "station_bias_correlation must be symmetric when both entries are supplied."
                    )
        object.__setattr__(self, "station_bias_correlation", correlations)
        # A nonphysical bias covariance can be hidden by independent
        # measurement noise. Validate its correlation before adding noise.
        if correlations:
            from sim.estimation.covariance import validate_covariance

            stations = sorted(s for s, sigma in bias.items() if sigma > 0.0)
            if stations:
                matrix = [[self._bias_correlation(a, b) for b in stations] for a in stations]
                try:
                    validate_covariance(np.asarray(matrix), len(stations), name="station_bias_correlation")
                except ValueError as exc:
                    raise TrackingNetworkError(str(exc)) from exc
        if (
            isinstance(self.exhaustive_limit, bool)
            or not isinstance(self.exhaustive_limit, (int, np.integer))
            or not 1 <= int(self.exhaustive_limit) <= MAX_EXHAUSTIVE_OPPORTUNITIES
        ):
            raise TrackingNetworkError(f"exhaustive_limit must lie in [1, {MAX_EXHAUSTIVE_OPPORTUNITIES}].")
        object.__setattr__(self, "exhaustive_limit", int(self.exhaustive_limit))
        if (
            isinstance(self.max_evaluations, bool)
            or not isinstance(self.max_evaluations, (int, np.integer))
            or int(self.max_evaluations) < 1
        ):
            raise TrackingNetworkError("max_evaluations must be positive.")
        object.__setattr__(self, "max_evaluations", int(self.max_evaluations))

    def _bias_correlation(self, left: str, right: str) -> float:
        if left == right:
            return 1.0
        table = self.station_bias_correlation
        return table.get(left, {}).get(right, table.get(right, {}).get(left, 0.0))

    @property
    def forecast_matrix_array(self) -> np.ndarray:
        return np.asarray(self.forecast_matrix, dtype=float)

    @property
    def prior_covariance_array(self) -> np.ndarray:
        return np.asarray(self.prior_covariance, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TRACKING_NETWORK_SCHEMA,
            "horizon_start_s": self.horizon_start_s,
            "horizon_end_s": self.horizon_end_s,
            "decision_time_s": self.decision_time_s,
            "station_minutes_budget": self.station_minutes_budget,
            "minimum_pass_duration_s": self.minimum_pass_duration_s,
            "maximum_cadence_s": self.maximum_cadence_s,
            "maximum_simultaneous_passes": self.maximum_simultaneous_passes,
            "setup_time_s": self.setup_time_s,
            "station_outages": {key: [list(pair) for pair in value] for key, value in self.station_outages.items()},
            "minimum_passes": self.minimum_passes,
            "position_requirement_km": self.position_requirement_km,
            "forecast_matrix": [list(row) for row in self.forecast_matrix],
            "prior_covariance": [list(row) for row in self.prior_covariance],
            "station_bias_sigma_km": dict(self.station_bias_sigma_km),
            "station_bias_correlation": {key: dict(value) for key, value in self.station_bias_correlation.items()},
            "exhaustive_limit": self.exhaustive_limit,
            "max_evaluations": self.max_evaluations,
        }


@dataclass(frozen=True)
class ScheduleEvaluation:
    schedule_ids: tuple[str, ...]
    feasible: bool
    qualifies: bool
    reasons: tuple[str, ...]
    station_minutes: float
    predicted_position_3sigma_km: float | None
    margin_km: float | None
    information_trace: float | None
    condition_number: float | None
    posterior_covariance: tuple[tuple[float, ...], ...] | None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["schedule_ids"] = list(self.schedule_ids)
        if self.posterior_covariance is not None:
            result["posterior_covariance"] = [list(row) for row in self.posterior_covariance]
        return result


@dataclass(frozen=True)
class SearchResult:
    status: str
    selected_schedule: ScheduleEvaluation
    candidate_count: int
    evaluated_schedule_count: int
    feasible_schedule_count: int
    qualifying_schedule_count: int
    search_mode: str
    stop_reason: str
    explored_scope: Mapping[str, Any]
    remaining_limitations: tuple[str, ...]
    all_feasible_schedules: tuple[ScheduleEvaluation, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TRACKING_NETWORK_SEARCH_SCHEMA,
            "status": self.status,
            "selected_schedule": self.selected_schedule.to_dict(),
            "candidate_count": self.candidate_count,
            "evaluated_schedule_count": self.evaluated_schedule_count,
            "feasible_schedule_count": self.feasible_schedule_count,
            "qualifying_schedule_count": self.qualifying_schedule_count,
            "search_mode": self.search_mode,
            "stop_reason": self.stop_reason,
            "explored_scope": dict(self.explored_scope),
            "remaining_limitations": list(self.remaining_limitations),
            "all_feasible_schedules": [row.to_dict() for row in self.all_feasible_schedules],
        }


@dataclass(frozen=True)
class ConfirmationResult:
    rows: tuple[Mapping[str, Any], ...]
    schedules: tuple[str, ...]
    seeds: tuple[int, ...]
    stress_cases: tuple[str, ...]
    preferred_schedule_by_case: Mapping[str, str | None]
    screening_errors: Mapping[str, Mapping[str, float | None]]
    frozen_design: str | None
    fresh_confirmation: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TRACKING_NETWORK_CONFIRMATION_SCHEMA,
            "rows": [dict(row) for row in self.rows],
            "schedules": list(self.schedules),
            "seeds": list(self.seeds),
            "stress_cases": list(self.stress_cases),
            "preferred_schedule_by_case": dict(self.preferred_schedule_by_case),
            "screening_errors": {key: dict(value) for key, value in self.screening_errors.items()},
            "frozen_design": self.frozen_design,
            "fresh_confirmation": self.fresh_confirmation,
        }


def station_position_eci_km(
    station: Any,
    time_s: float,
    *,
    earth_rotation_rate_rad_s: float = 7.29211514670698e-5,
    earth_rotation_angle_rad: float = 0.0,
    frame_context: FrameContext | None = None,
) -> np.ndarray:
    """Return a station position using OEL WGS84 geodesy and a simple GMST rotation.

    The angle origin is caller-declared.  This helper is geometry generation,
    not a replacement for the higher-fidelity frame owner used by OD.
    """

    _station_id, lat, lon, alt = _as_station(station)
    t = _finite(time_s, "time_s")
    ecef = geodetic_to_ecef_km(lat, lon, alt)
    if frame_context is not None:
        try:
            rotation = eci_to_ecef_rotation_context(t, frame_context)
        except (TypeError, ValueError, OSError) as exc:
            raise TrackingNetworkError("The supplied OEL frame context could not evaluate station rotation.") from exc
        return rotation.T @ ecef
    theta = earth_rotation_angle_rad + earth_rotation_rate_rad_s * t
    c, s = math.cos(theta), math.sin(theta)
    return np.array([c * ecef[0] - s * ecef[1], s * ecef[0] + c * ecef[1], ecef[2]], dtype=float)


def _rotate_z(vector: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]], dtype=float)


def _enu_from_ecef(delta: np.ndarray, station: Any) -> np.ndarray:
    _station_id, lat, lon, _alt = _as_station(station)
    return ecef_to_enu_rotation(lat, lon) @ np.asarray(delta, dtype=float)


def _pass_geometry_matrix(los_eci: np.ndarray, sensor: str) -> np.ndarray:
    los = los_eci / np.linalg.norm(los_eci)
    normalized = sensor.lower().replace(" ", "_")
    if normalized == "range":
        rows = [np.r_[los, np.zeros(3, dtype=float)]]
    elif normalized in {"range_rate", "range-rate"}:
        rows = [np.r_[np.zeros(3, dtype=float), los]]
    elif normalized in {"range_and_rate", "range/range-rate"}:
        rows = [np.r_[los, np.zeros(3, dtype=float)], np.r_[np.zeros(3, dtype=float), los]]
    else:
        raise TrackingNetworkError(
            "Generated candidates support sensor='range', 'range_rate', or 'range/range-rate'; "
            "supply a TrackingPass for another observable."
        )
    return np.vstack(rows)


def generate_candidate_passes(
    times_s: Sequence[float],
    spacecraft_states_eci_km_km_s: Sequence[Sequence[float]],
    stations: Sequence[Any],
    *,
    minimum_elevation_deg: float = 10.0,
    cadence_s: float | None = None,
    sensor: str = "range",
    sensor_sigma_km: float = 0.01,
    setup_time_s: float = 0.0,
    forecast_issue_s: float = 0.0,
    earth_rotation_rate_rad_s: float = 7.29211514670698e-5,
    earth_rotation_angle_rad: float = 0.0,
    frame_context: FrameContext | None = None,
    pass_id_prefix: str = "pass",
) -> tuple[TrackingPass, ...]:
    """Build candidates from sampled OEL-style station/spacecraft geometry.

    Input states are ECI ``[x,y,z,vx,vy,vz]`` rows.  Visibility is computed
    in the station's rotating ENU frame.  Contiguous visible samples become
    candidate passes; each candidate records its geometry source and elevation
    statistics so an audit can distinguish forecast access from a later OD
    confirmation.
    """

    try:
        times = np.asarray(times_s, dtype=float)
        states = np.asarray(spacecraft_states_eci_km_km_s, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TrackingNetworkError("times_s and spacecraft states must be finite numeric arrays.") from exc
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)):
        raise TrackingNetworkError("times_s must contain at least two finite samples.")
    if states.shape != (times.size, 6) or not np.all(np.isfinite(states)):
        raise TrackingNetworkError("spacecraft_states_eci_km_km_s must have shape (len(times_s), 6).")
    steps = np.diff(times)
    if np.any(steps <= 0.0) or not np.allclose(steps, steps[0], rtol=1.0e-10, atol=1.0e-9):
        raise TrackingNetworkError("times_s must be strictly increasing with a uniform sampling interval.")
    # Estimate the uniform interval over the entire arc so the first
    # subtraction's rounding error does not accumulate at every epoch.
    sample_step = float((times[-1] - times[0]) / (times.size - 1))
    cadence = sample_step if cadence_s is None else _positive(cadence_s, "cadence_s")
    min_elevation = _finite(minimum_elevation_deg, "minimum_elevation_deg")
    if not -90.0 <= min_elevation <= 90.0:
        raise TrackingNetworkError("minimum_elevation_deg must lie within [-90, 90].")
    sigma = _positive(sensor_sigma_km, "sensor_sigma_km")
    setup = _finite(setup_time_s, "setup_time_s")
    if setup < 0.0:
        raise TrackingNetworkError("setup_time_s must be nonnegative.")
    issue = _finite(forecast_issue_s, "forecast_issue_s")
    normalized_sensor = _text(sensor, "sensor").lower().replace(" ", "_")
    if normalized_sensor not in {"range", "range_rate", "range-rate", "range_and_rate", "range/range-rate"}:
        raise TrackingNetworkError(
            "Generated candidates support sensor='range', 'range_rate', or 'range/range-rate'; "
            "supply a TrackingPass for another observable."
        )
    station_rows = [_as_station(station) for station in stations]
    if len({row[0] for row in station_rows}) != len(station_rows):
        raise TrackingNetworkError("Station identifiers must be unique.")
    prefix = _text(pass_id_prefix, "pass_id_prefix")
    result: list[TrackingPass] = []
    for station_index, station in enumerate(stations):
        station_id = station_rows[station_index][0]
        visible = []
        elevations = []
        ranges = []
        los_rows: list[np.ndarray] = []
        for time, state in zip(times, states, strict=True):
            station_eci = station_position_eci_km(
                station,
                float(time),
                earth_rotation_rate_rad_s=earth_rotation_rate_rad_s,
                earth_rotation_angle_rad=earth_rotation_angle_rad,
                frame_context=frame_context,
            )
            los_eci = state[:3] - station_eci
            range_km = float(np.linalg.norm(los_eci))
            if frame_context is not None:
                rotation = eci_to_ecef_rotation_context(float(time), frame_context)
                delta_ecef = rotation @ los_eci
            else:
                theta = earth_rotation_angle_rad + earth_rotation_rate_rad_s * float(time)
                delta_ecef = _rotate_z(los_eci, -theta)
            enu = _enu_from_ecef(delta_ecef, station)
            elevation = math.degrees(math.atan2(float(enu[2]), float(np.hypot(enu[0], enu[1]))))
            visible.append(elevation >= min_elevation)
            elevations.append(elevation)
            ranges.append(range_km)
            los_rows.append(los_eci)
        index = 0
        pass_number = 0
        while index < len(times):
            if not visible[index]:
                index += 1
                continue
            begin = index
            while index + 1 < len(times) and visible[index + 1]:
                index += 1
            end = index
            representative = (begin + end) // 2
            start_s = float(times[begin])
            end_s = float(times[end + 1] if end + 1 < times.size else times[end] + sample_step)
            count = end - begin + 1
            duration = end_s - start_s
            # A longer, high-elevation pass is a better screening candidate;
            # the nonlinear estimator remains authoritative for final value.
            elevation_score = max(0.0, math.sin(math.radians(max(elevations[begin : end + 1]))))
            geometry_score = elevation_score * math.sqrt(float(count))
            # Sparse tracking buys fewer measurements than visible samples.
            # A finer cadence alone cannot supply extra sampled geometry.
            observations = min(count, _pass_observation_count(start_s, end_s, cadence))
            effective_sigma = sigma / math.sqrt(float(observations))
            matrix = _pass_geometry_matrix(los_rows[representative], normalized_sensor)
            result.append(
                TrackingPass(
                    pass_id=f"{prefix}-{station_id}-{pass_number:02d}",
                    station_id=station_id,
                    start_s=start_s,
                    end_s=end_s,
                    cadence_s=cadence,
                    cost_station_minutes=duration / 60.0 + setup / 60.0,
                    quality_sigma_km=effective_sigma,
                    geometry_matrix=tuple(tuple(float(v) for v in row) for row in matrix),
                    forecast_issue_s=issue,
                    setup_time_s=setup,
                    sensor=normalized_sensor,
                    geometry_score=geometry_score,
                    metadata={
                        "geometry_source": "oel.station_geodesy_enu",
                        "minimum_elevation_deg": min_elevation,
                        "elevation_min_deg": min(elevations[begin : end + 1]),
                        "elevation_max_deg": max(elevations[begin : end + 1]),
                        "range_min_km": min(ranges[begin : end + 1]),
                        "range_max_km": max(ranges[begin : end + 1]),
                        "sample_count": count,
                        "sample_step_s": sample_step,
                        "representative_time_s": float(times[representative]),
                        "station_position_model": "WGS84_plus_declared_z_rotation",
                        "frame_context": None
                        if frame_context is None
                        else frame_context.metadata(sample_t_s=float(times[representative])),
                    },
                )
            )
            pass_number += 1
            index += 1
    return tuple(sorted(result, key=lambda item: (item.start_s, item.station_id, item.pass_id)))


def _normalize_candidates(candidates: Iterable[TrackingPass]) -> tuple[TrackingPass, ...]:
    values = tuple(candidates)
    if any(not isinstance(item, TrackingPass) for item in values):
        raise TrackingNetworkError("candidates must contain TrackingPass values.")
    values = tuple(sorted(values, key=lambda item: item.pass_id))
    identifiers = [item.pass_id for item in values]
    if len(set(identifiers)) != len(identifiers):
        raise TrackingNetworkError("Pass identifiers must be unique.")
    return values


def _overlap(left: TrackingPass, right: TrackingPass) -> bool:
    return left.start_s < right.end_s - _EPS and right.start_s < left.end_s - _EPS


def _station_outage(pass_item: TrackingPass, constraints: NetworkConstraints) -> bool:
    return any(
        pass_item.start_s < right - _EPS and left < pass_item.end_s - _EPS
        for left, right in constraints.station_outages.get(pass_item.station_id, ())
    )


def schedule_feasibility(
    selected: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    candidates: Iterable[TrackingPass] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Check time, budget, forecast issue, outage and station constraints."""

    chosen = tuple(sorted(selected, key=lambda item: (item.start_s, item.end_s, item.pass_id)))
    reasons: list[str] = []
    if len(chosen) < constraints.minimum_passes:
        reasons.append("minimum_passes_not_met")
    if any(not item.available for item in chosen):
        reasons.append("candidate_unavailable")
    if any(
        item.start_s < constraints.horizon_start_s - _EPS or item.end_s > constraints.horizon_end_s + _EPS
        for item in chosen
    ):
        reasons.append("outside_horizon")
    if any(item.forecast_issue_s > constraints.decision_time_s + _EPS for item in chosen):
        reasons.append("forecast_not_available_at_decision")
    if any(item.duration_s + _EPS < constraints.minimum_pass_duration_s for item in chosen):
        reasons.append("minimum_pass_duration_not_met")
    if constraints.maximum_cadence_s is not None and any(
        item.cadence_s > constraints.maximum_cadence_s + _EPS for item in chosen
    ):
        reasons.append("cadence_requirement_not_met")
    if any(_station_outage(item, constraints) for item in chosen):
        reasons.append("station_outage")
    total_cost = math.fsum(item.cost_station_minutes for item in chosen)
    if constraints.station_minutes_budget is not None and total_cost > constraints.station_minutes_budget + _EPS:
        reasons.append("station_minutes_budget")
    # Filtering the global chronological order by station preserves the
    # same (start_s, end_s, pass_id) ordering for each adjacent-pair check.
    by_station: dict[str, list[TrackingPass]] = {}
    for item in chosen:
        by_station.setdefault(item.station_id, []).append(item)
    for station_id in sorted(by_station):
        station_items = by_station[station_id]
        for left, right in zip(station_items, station_items[1:]):
            if (
                _overlap(left, right)
                or right.start_s < left.end_s + constraints.setup_time_s + left.setup_time_s - _EPS
            ):
                reasons.append(f"station_setup_or_overlap:{station_id}")
                break
    # Sweep open/close events.  Close events sort before opens at an identical
    # epoch, so back-to-back passes do not consume a simultaneous slot.
    events = []
    for item in chosen:
        events.append((item.start_s, 1, item.pass_id))
        events.append((item.end_s, -1, item.pass_id))
    active = 0
    for _time, delta, _pass_id in sorted(events, key=lambda row: (row[0], 0 if row[1] < 0 else 1, row[2])):
        active += delta
        if active > constraints.maximum_simultaneous_passes:
            reasons.append("simultaneous_pass_limit")
            break
    # A caller may pass a larger inventory to detect duplicate identifiers;
    # selected-only checks remain the normal path.
    inventory = tuple(candidates)
    if inventory and len({item.pass_id for item in inventory}) != len(inventory):
        reasons.append("duplicate_candidate_id")
    return not reasons, tuple(dict.fromkeys(reasons))


def _measurement_covariance(selected: Sequence[TrackingPass], constraints: NetworkConstraints) -> np.ndarray:
    row_stations = [item.station_id for item in selected for _ in item.geometry_matrix]
    variances = [item.quality_sigma_km**2 for item in selected for _ in item.geometry_matrix]
    covariance = np.diag(np.asarray(variances, dtype=float))
    if not constraints.station_bias_sigma_km:
        return covariance
    for i, left in enumerate(row_stations):
        sigma_left = constraints.station_bias_sigma_km.get(left, 0.0)
        for j, right in enumerate(row_stations):
            sigma_right = constraints.station_bias_sigma_km.get(right, 0.0)
            if sigma_left == 0.0 or sigma_right == 0.0:
                continue
            rho = constraints._bias_correlation(left, right)
            covariance[i, j] += rho * sigma_left * sigma_right
    eig = np.linalg.eigvalsh(covariance)
    if float(np.min(eig)) <= 0.0:
        raise TrackingNetworkError("Declared measurement and station-bias covariance is not positive definite.")
    return covariance


def posterior_information(
    selected: Iterable[TrackingPass],
    constraints: NetworkConstraints,
) -> tuple[np.ndarray, np.ndarray]:
    """Return screened information and posterior covariance for a schedule."""

    chosen = tuple(sorted(selected, key=lambda item: item.pass_id))
    prior = np.linalg.inv(constraints.prior_covariance_array)
    if not chosen:
        return prior, constraints.prior_covariance_array.copy()
    design = np.vstack([np.asarray(item.geometry_matrix, dtype=float) for item in chosen])
    covariance = _measurement_covariance(chosen, constraints)
    information = prior + design.T @ np.linalg.solve(covariance, design)
    posterior = np.linalg.inv(information)
    return information, posterior


def evaluate_schedule(selected: Iterable[TrackingPass], constraints: NetworkConstraints) -> ScheduleEvaluation:
    """Evaluate feasibility and the declared 24-hour position screen."""

    chosen = tuple(sorted(selected, key=lambda item: item.pass_id))
    feasible, reasons = schedule_feasibility(chosen, constraints)
    cost = math.fsum(item.cost_station_minutes for item in chosen)
    if not feasible:
        return ScheduleEvaluation(
            tuple(item.pass_id for item in chosen), False, False, reasons, cost, None, None, None, None, None
        )
    try:
        information, posterior = posterior_information(chosen, constraints)
        forecast = constraints.forecast_matrix_array @ posterior @ constraints.forecast_matrix_array.T
        position_covariance = forecast[:3, :3]
        max_eigenvalue = max(0.0, float(np.max(np.linalg.eigvalsh(position_covariance))))
        sigma = 3.0 * math.sqrt(max_eigenvalue)
        requirement = constraints.position_requirement_km
        margin = None if math.isinf(requirement) else requirement - sigma
        qualifies = True if margin is None else margin >= -_EPS
        condition = float(np.linalg.cond(information))
        trace = float(np.trace(information))
        return ScheduleEvaluation(
            tuple(item.pass_id for item in chosen),
            True,
            qualifies,
            reasons,
            cost,
            sigma,
            margin,
            trace,
            condition,
            tuple(tuple(float(v) for v in row) for row in posterior),
        )
    except (np.linalg.LinAlgError, TrackingNetworkError) as exc:
        return ScheduleEvaluation(
            tuple(item.pass_id for item in chosen),
            False,
            False,
            (*reasons, f"information_failure:{type(exc).__name__}"),
            cost,
            None,
            None,
            None,
            None,
            None,
        )


def enumerate_feasible_schedules(
    candidates: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    exhaustive_limit: int | None = None,
) -> tuple[ScheduleEvaluation, ...]:
    """Enumerate every subset when the inventory is within the exact bound."""

    values = _normalize_candidates(candidates)
    limit = constraints.exhaustive_limit if exhaustive_limit is None else int(exhaustive_limit)
    if len(values) > limit or len(values) > MAX_EXHAUSTIVE_OPPORTUNITIES:
        raise TrackingNetworkError("Exact enumeration is bounded to the declared 18-opportunity public limit.")
    result: list[ScheduleEvaluation] = []
    for size in range(len(values) + 1):
        for subset in itertools.combinations(values, size):
            evaluation = evaluate_schedule(subset, constraints)
            if evaluation.feasible:
                result.append(evaluation)
    return tuple(sorted(result, key=lambda row: (len(row.schedule_ids), row.schedule_ids)))


def _ranking_key(row: ScheduleEvaluation) -> tuple[Any, ...]:
    # Qualifying schedules are always preferred; among them minimum cost and
    # then best margin/information with deterministic identifiers.  If no row
    # qualifies the largest margin is the transparent fallback incumbent.
    margin = -math.inf if row.margin_km is None else row.margin_km
    information = -math.inf if row.information_trace is None else row.information_trace
    return (
        0 if row.qualifies else 1,
        row.station_minutes if row.qualifies else 0.0,
        -margin,
        -information,
        len(row.schedule_ids),
        row.schedule_ids,
    )


def _greedy_incumbent(
    values: tuple[TrackingPass, ...],
    constraints: NetworkConstraints,
    *,
    max_evaluations: int,
) -> tuple[ScheduleEvaluation, set[tuple[str, ...]], list[ScheduleEvaluation]]:
    # Minimum-pass requirements are a final mission gate, not a reason to
    # prevent building a partial incumbent one observation at a time.
    construction_constraints = replace(constraints, minimum_passes=0)
    current: tuple[TrackingPass, ...] = ()
    seen: set[tuple[str, ...]] = set()
    evaluation = evaluate_schedule(current, construction_constraints)
    seen.add(())
    # Enumeration skips every seen subset. Retain its result whenever
    # it also satisfies the original minimum-pass requirement.
    feasible = [evaluation] if constraints.minimum_passes == 0 and evaluation.feasible else []
    while True:
        trials = []
        for candidate in values:
            # Reserve one slot for a strict final evaluation under the
            # original minimum-pass requirement.
            if len(seen) >= max(1, max_evaluations - 1):
                break
            if candidate in current:
                continue
            trial = evaluate_schedule((*current, candidate), construction_constraints)
            seen.add(trial.schedule_ids)
            if trial.feasible:
                trials.append(trial)
                if len(trial.schedule_ids) >= constraints.minimum_passes:
                    feasible.append(trial)
        if not trials:
            break
        best = min(trials, key=_ranking_key)
        if len(current) >= constraints.minimum_passes and _ranking_key(best) >= _ranking_key(evaluation):
            break
        current = tuple(values[index] for index in range(len(values)) if values[index].pass_id in best.schedule_ids)
        evaluation = best
        if len(current) >= constraints.minimum_passes and evaluation.qualifies:
            break
    final = evaluate_schedule(current, constraints)
    seen.add(final.schedule_ids)
    return final, seen, feasible


def search_tracking_network(
    candidates: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    max_evaluations: int | None = None,
    retain_all_feasible: bool = False,
) -> SearchResult:
    """Search exact schedules up to 18 passes, then use a bounded deterministic search.

    The larger-network path first builds a feasible incumbent greedily and then
    explores subsets in increasing cardinality and stable ID order.  If the
    evaluation budget stops before the complete power set, the result is
    explicitly non-optimal and records the unexamined scope.
    """

    values = _normalize_candidates(candidates)
    budget = constraints.max_evaluations if max_evaluations is None else int(max_evaluations)
    if budget < 1:
        raise TrackingNetworkError("max_evaluations must be positive.")
    exact = (
        len(values) <= constraints.exhaustive_limit
        and len(values) <= MAX_EXHAUSTIVE_OPPORTUNITIES
        and (1 << len(values)) <= budget
    )
    rows: list[ScheduleEvaluation] = []
    seen: set[tuple[str, ...]] = set()
    if exact:
        rows = list(enumerate_feasible_schedules(values, constraints))
        seen = {row.schedule_ids for row in rows}
        evaluated_count = 1 << len(values)
        complete = True
        mode = "exhaustive"
        stop = "complete"
    else:
        incumbent, seen, rows = _greedy_incumbent(values, constraints, max_evaluations=budget)
        evaluated_count = len(seen)
        complete = False
        mode = "budgeted"
        # Enumerate by cardinality and ID order; priority order is deterministic
        # and easy to audit in a retained packet.
        for size in range(len(values) + 1):
            for subset in itertools.combinations(values, size):
                ids = tuple(item.pass_id for item in subset)
                if ids in seen:
                    continue
                if len(seen) >= budget:
                    break
                evaluation = evaluate_schedule(subset, constraints)
                seen.add(ids)
                evaluated_count = len(seen)
                if evaluation.feasible:
                    rows.append(evaluation)
            if len(seen) >= budget:
                break
        complete = len(seen) >= (1 << len(values))
        if complete:
            stop = "complete"
        else:
            stop = "search_exhausted"
    # Include the no-tracking row even if it is infeasible under minimum_passes;
    # it is a required baseline in the study table.
    no_tracking = evaluate_schedule((), constraints)
    if no_tracking.feasible and no_tracking.schedule_ids not in seen:
        rows.append(no_tracking)
        seen.add(())
        evaluated_count = max(evaluated_count, len(seen))
    if rows:
        selected = min(rows, key=_ranking_key)
    else:
        selected = no_tracking
    feasible_count = len({row.schedule_ids for row in rows if row.feasible})
    qualifying_count = len({row.schedule_ids for row in rows if row.feasible and row.qualifies})
    total = 1 << len(values) if len(values) < 63 else None
    status = ("complete" if selected.qualifies else "infeasible") if complete else "bounded"
    limitations = []
    if not complete:
        limitations.append("Not all candidate subsets were evaluated; optimality is not proven.")
        limitations.append("Unexamined subsets may contain a lower-cost qualifying schedule.")
    if not selected.qualifies:
        limitations.append("No evaluated feasible schedule meets the declared position requirement.")
    return SearchResult(
        status=status,
        selected_schedule=selected,
        candidate_count=len(values),
        evaluated_schedule_count=evaluated_count,
        feasible_schedule_count=feasible_count,
        qualifying_schedule_count=qualifying_count,
        search_mode=mode,
        stop_reason=stop,
        explored_scope={
            "candidate_ids": [item.pass_id for item in values],
            "evaluated_subset_count": evaluated_count,
            "total_subset_count": total,
            "evaluation_budget": budget,
            "complete_power_set": complete,
            "deterministic_order": "cardinality_then_pass_id",
            "greedy_incumbent": [] if exact else list(incumbent.schedule_ids),
        },
        remaining_limitations=tuple(limitations),
        all_feasible_schedules=tuple(sorted(rows, key=_ranking_key)) if retain_all_feasible else (),
    )


def compare_network_strategies(
    candidates: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    search_result: SearchResult | None = None,
) -> dict[str, ScheduleEvaluation]:
    """Return required no/all/uniform/lowest-cost/geometry-aware baselines."""

    values = _normalize_candidates(candidates)
    result = search_result or search_tracking_network(values, constraints, retain_all_feasible=True)
    baselines: dict[str, ScheduleEvaluation] = {"no_tracking": evaluate_schedule((), constraints)}
    all_feasible = evaluate_schedule(values, constraints)
    baselines["all_feasible"] = (
        all_feasible
        if all_feasible.feasible
        else ScheduleEvaluation(
            tuple(item.pass_id for item in values),
            False,
            False,
            ("all_candidates_not_feasible",),
            math.fsum(item.cost_station_minutes for item in values),
            None,
            None,
            None,
            None,
            None,
        )
    )
    # Uniform cadence: stable time order, selecting the largest set that obeys
    # feasibility and the declared budget.  The first pass is deterministic.
    uniform: list[TrackingPass] = []
    for item in sorted(values, key=lambda row: (row.start_s, row.station_id, row.pass_id)):
        trial = evaluate_schedule((*uniform, item), constraints)
        if trial.feasible:
            uniform.append(item)
    baselines["uniform_cadence"] = evaluate_schedule(uniform, constraints)
    if len(values) <= constraints.exhaustive_limit and len(values) <= MAX_EXHAUSTIVE_OPPORTUNITIES:
        lowest_pool = enumerate_feasible_schedules(values, constraints)
    elif result.all_feasible_schedules:
        lowest_pool = result.all_feasible_schedules
    else:
        lowest_pool = (result.selected_schedule,) if result.selected_schedule.feasible else ()
    baselines["lowest_cost"] = min(
        lowest_pool,
        key=lambda row: (
            row.station_minutes,
            -float(row.margin_km if row.margin_km is not None else -math.inf),
            row.schedule_ids,
        ),
        default=baselines["no_tracking"],
    )
    geometry_order = sorted(values, key=lambda row: (-row.geometry_score, row.cost_station_minutes, row.pass_id))
    geometry: list[TrackingPass] = []
    for item in geometry_order:
        trial = evaluate_schedule((*geometry, item), constraints)
        if trial.feasible:
            geometry.append(item)
        if trial.qualifies:
            break
    baselines["geometry_aware"] = evaluate_schedule(geometry, constraints)
    baselines["search_selected"] = result.selected_schedule
    return baselines


def network_trade_rows(
    candidates: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    search_result: SearchResult | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return portable cost/margin rows for a study table or OEL plot.

    The rows intentionally contain no plotting policy.  A report owner can
    render cost versus margin, annotate requirement crossings, and preserve
    the exact schedule IDs and geometry digest alongside the figure.
    """

    values = _normalize_candidates(candidates)
    result = search_result or search_tracking_network(values, constraints, retain_all_feasible=True)
    strategies = compare_network_strategies(values, constraints, search_result=result)
    rows = []
    for label, evaluation in strategies.items():
        rows.append(
            {
                "strategy": label,
                "schedule_ids": list(evaluation.schedule_ids),
                "pass_count": len(evaluation.schedule_ids),
                "station_minutes": evaluation.station_minutes,
                "predicted_position_3sigma_km": evaluation.predicted_position_3sigma_km,
                "margin_km": evaluation.margin_km,
                "qualifies": evaluation.qualifies,
                "feasible": evaluation.feasible,
            }
        )
    if result.all_feasible_schedules:
        for index, evaluation in enumerate(result.all_feasible_schedules):
            rows.append(
                {
                    "strategy": f"feasible_{index:04d}",
                    "schedule_ids": list(evaluation.schedule_ids),
                    "pass_count": len(evaluation.schedule_ids),
                    "station_minutes": evaluation.station_minutes,
                    "predicted_position_3sigma_km": evaluation.predicted_position_3sigma_km,
                    "margin_km": evaluation.margin_km,
                    "qualifies": evaluation.qualifies,
                    "feasible": evaluation.feasible,
                }
            )
    return tuple(rows)


def geometry_timeline_rows(candidates: Iterable[TrackingPass]) -> tuple[dict[str, Any], ...]:
    """Return one deterministic geometry-timeline row per candidate pass."""

    return tuple(
        {
            "pass_id": item.pass_id,
            "station_id": item.station_id,
            "start_s": item.start_s,
            "end_s": item.end_s,
            "duration_s": item.duration_s,
            "cadence_s": item.cadence_s,
            "cost_station_minutes": item.cost_station_minutes,
            "geometry_score": item.geometry_score,
            "sensor": item.sensor,
            "forecast_issue_s": item.forecast_issue_s,
            "elevation_min_deg": item.metadata.get("elevation_min_deg"),
            "elevation_max_deg": item.metadata.get("elevation_max_deg"),
            "geometry_source": item.metadata.get("geometry_source"),
        }
        for item in sorted(
            _normalize_candidates(candidates), key=lambda row: (row.start_s, row.station_id, row.pass_id)
        )
    )


def marginal_values(
    candidates: Iterable[TrackingPass],
    constraints: NetworkConstraints,
    *,
    conditioned_on: Iterable[TrackingPass] = (),
) -> dict[str, float | None]:
    """Recompute each candidate's conditional information gain in km² units."""

    values = _normalize_candidates(candidates)
    base = evaluate_schedule(tuple(conditioned_on), constraints)
    baseline_trace = base.information_trace
    result: dict[str, float | None] = {}
    for item in values:
        if item.pass_id in base.schedule_ids:
            result[item.pass_id] = 0.0
            continue
        trial = evaluate_schedule((*tuple(conditioned_on), item), constraints)
        if trial.information_trace is None or baseline_trace is None:
            result[item.pass_id] = None
        else:
            result[item.pass_id] = trial.information_trace - baseline_trace
    return result


def stress_scenarios() -> tuple[dict[str, Any], ...]:
    """Canonical stress labels passed to a nonlinear evaluator.

    The helper does not mutate a schedule or invent physics.  It makes the
    required stress cases explicit and gives every evaluator the same contract.
    """

    return (
        {"id": "nominal", "kind": "nominal"},
        {"id": "missed_pass", "kind": "missed_pass", "fraction": 1.0},
        {"id": "station_removal", "kind": "station_removal"},
        {"id": "clock_degradation", "kind": "clock_degradation"},
        {"id": "maneuver", "kind": "maneuver"},
        {"id": "model_error", "kind": "model_error"},
    )


def paired_confirmation(
    schedules: Mapping[str, ScheduleEvaluation | Sequence[TrackingPass] | Sequence[str]],
    candidates: Iterable[TrackingPass],
    *,
    evaluator: Callable[[tuple[str, ...], int, Mapping[str, Any]], Mapping[str, Any]],
    seeds: Sequence[int],
    stress: Sequence[Mapping[str, Any]] | None = None,
    frozen_design: str | None = None,
    fresh_confirmation: bool = True,
) -> ConfirmationResult:
    """Run a caller-owned nonlinear estimator on paired common draws.

    ``evaluator(schedule_ids, seed, stress_case)`` must return a mapping with
    ``status`` and may return ``actual_error_km``, ``predicted_3sigma_km`` and
    ``requirement_km``.  The same seed is passed to every design for a case,
    avoiding an artificial advantage from independent noise realizations.
    """

    values = _normalize_candidates(candidates)
    by_id = {item.pass_id: item for item in values}
    normalized: dict[str, tuple[str, ...]] = {}
    screens: dict[str, ScheduleEvaluation] = {}
    for label, schedule in schedules.items():
        if isinstance(schedule, ScheduleEvaluation):
            ids = schedule.schedule_ids
            screens[label] = schedule
        else:
            raw = tuple(schedule)
            if raw and isinstance(raw[0], TrackingPass):
                ids = tuple(sorted(item.pass_id for item in raw))
            else:
                ids = tuple(sorted(_text(item, "schedule pass id") for item in raw))
            if any(item not in by_id for item in ids):
                raise TrackingNetworkError(f"Schedule {label!r} names an unknown pass.")
            screens[label] = evaluate_schedule(
                tuple(by_id[item] for item in ids),
                NetworkConstraints(
                    horizon_start_s=min(item.start_s for item in values),
                    horizon_end_s=max(item.end_s for item in values),
                ),
            )
        normalized[_text(label, "schedule label")] = tuple(ids)
    numeric_seeds = tuple(int(seed) for seed in seeds)
    if not numeric_seeds:
        raise TrackingNetworkError("At least one confirmation seed is required.")
    if any(seed < 0 for seed in numeric_seeds):
        raise TrackingNetworkError("Confirmation seeds must be nonnegative.")
    cases = tuple(stress or stress_scenarios())
    if not cases:
        raise TrackingNetworkError("At least one stress case is required.")
    case_ids = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise TrackingNetworkError("Each stress case must be a mapping.")
        case_id = _text(case.get("id"), "stress case id")
        if case_id in case_ids:
            raise TrackingNetworkError("Stress case identifiers must be unique.")
        case_ids.append(case_id)
    rows: list[dict[str, Any]] = []
    screening_errors: dict[str, dict[str, float | None]] = {}
    case_outcomes: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for case, seed in itertools.product(cases, numeric_seeds):
        case_id = str(case["id"])
        for label in normalized:
            result = evaluator(normalized[label], seed, dict(case))
            if not isinstance(result, Mapping):
                raise TrackingNetworkError("Nonlinear evaluator must return a mapping.")
            status = _text(result.get("status"), "nonlinear result status")
            row = {**dict(result), "schedule": label, "seed": seed, "stress_case": case_id, "status": status}
            rows.append(row)
            if (
                status in {"completed", "passed", "failed"}
                and result.get("actual_error_km") is not None
                and result.get("predicted_3sigma_km") is not None
            ):
                actual = _finite(result["actual_error_km"], "actual_error_km")
                predicted = _finite(result["predicted_3sigma_km"], "predicted_3sigma_km")
                screening_errors.setdefault(
                    label,
                    {"count": 0.0, "mean_actual_minus_predicted_km": 0.0, "max_abs_actual_minus_predicted_km": 0.0},
                )
                item = screening_errors[label]
                count = float(item["count"] or 0.0) + 1.0
                delta = actual - predicted
                item["count"] = count
                item["mean_actual_minus_predicted_km"] = (
                    float(item["mean_actual_minus_predicted_km"] or 0.0) * (count - 1.0) + delta
                ) / count
                item["max_abs_actual_minus_predicted_km"] = max(
                    float(item["max_abs_actual_minus_predicted_km"] or 0.0), abs(delta)
                )
                case_outcomes.setdefault(case_id, {}).setdefault(label, []).append(result)
    preferred: dict[str, str | None] = {}
    for case_id in case_ids:
        design_rows = case_outcomes.get(case_id, {})
        ranked = []
        for label, outcome_rows in design_rows.items():
            qualifying_errors = [
                float(row["actual_error_km"])
                for row in outcome_rows
                if row.get("qualifies", row.get("status") == "passed") and row.get("actual_error_km") is not None
            ]
            if len(qualifying_errors) == len(numeric_seeds):
                ranked.append((float(np.mean(qualifying_errors)), label))
        preferred[case_id] = min(ranked, default=(math.inf, None))[1]
    return ConfirmationResult(
        rows=tuple(rows),
        schedules=tuple(normalized),
        seeds=numeric_seeds,
        stress_cases=tuple(case_ids),
        preferred_schedule_by_case=preferred,
        screening_errors=screening_errors,
        frozen_design=frozen_design,
        fresh_confirmation=bool(fresh_confirmation),
    )


def network_digest(candidates: Iterable[TrackingPass], constraints: NetworkConstraints) -> str:
    """Return a portable identity for a geometry forecast and screen policy."""

    values = _normalize_candidates(candidates)
    return _canonical_sha256(
        {
            "schema_version": TRACKING_NETWORK_SCHEMA,
            "candidates": [item.to_dict() for item in values],
            "constraints": constraints.to_dict(),
        }
    )


__all__ = [
    "MAX_EXHAUSTIVE_OPPORTUNITIES",
    "TRACKING_NETWORK_CONFIRMATION_SCHEMA",
    "TRACKING_NETWORK_SCHEMA",
    "TRACKING_NETWORK_SEARCH_SCHEMA",
    "ConfirmationResult",
    "NetworkConstraints",
    "ScheduleEvaluation",
    "SearchResult",
    "TrackingNetworkError",
    "TrackingPass",
    "compare_network_strategies",
    "enumerate_feasible_schedules",
    "evaluate_schedule",
    "generate_candidate_passes",
    "marginal_values",
    "network_trade_rows",
    "geometry_timeline_rows",
    "network_digest",
    "paired_confirmation",
    "posterior_information",
    "schedule_feasibility",
    "search_tracking_network",
    "station_position_eci_km",
    "stress_scenarios",
]
