"""Deterministic orbit-coupled solar-array and battery feasibility analysis."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
from bisect import bisect_right, insort
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.analysis.mission_scheduling import verify_mission_scheduling_artifacts
from sim.analysis.rust_numeric import AnalyticSunEvaluator
from sim.analysis.rust_numeric import numeric_backend as validate_numeric_backend
from sim.dynamics.orbit.eclipse import resolve_srp_geometry, srp_shadow_factor
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM, SUN_RADIUS_KM
from sim.trajectory import (
    LEGACY_POWER_HISTORY_SCHEMA,
    trajectory_history_from_mapping,
    trajectory_history_to_mapping,
)
from sim.utils.io import SafeReadError, read_regular_file_nofollow
from sim.utils.quaternion import quaternion_to_dcm_bn

SPACECRAFT_POWER_PROBLEM_SCHEMA = "oel.spacecraft_power_problem.v1"
SPACECRAFT_POWER_HISTORY_SCHEMA = LEGACY_POWER_HISTORY_SCHEMA
SPACECRAFT_POWER_EVIDENCE_SCHEMA = "oel.spacecraft_power_evidence.v1"
SPACECRAFT_POWER_MANIFEST_SCHEMA = "oel.spacecraft_power_manifest.v1"

MAX_POWER_DURATION_S = 7.0 * 86400.0
MAX_POWER_SAMPLES = 200_000
MAX_POWER_ACTIVITIES = 1_000
MAX_INTEGRATION_STEP_S = 60.0
MAX_POWER_JSON_BYTES = 128 * 1024 * 1024
_EPS = 1.0e-12
_DIGEST_PATTERN = set("0123456789abcdef")
_ARTIFACT_FILES = {
    "normalized_problem.json",
    "normalized_history.json",
    "spacecraft_power_summary.json",
    "spacecraft_power_timeseries.csv",
    "spacecraft_power_intervals.csv",
    "spacecraft_power_events.csv",
}


class SpacecraftPowerError(ValueError):
    """Raised when power-analysis inputs or retained evidence are invalid."""


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpacecraftPowerError(f"{field} must be a non-empty string.")
    return value.strip()


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SpacecraftPowerError(f"{field} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpacecraftPowerError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise SpacecraftPowerError(f"{field} must be a finite number.")
    return result


def _exact_fields(value: Mapping[str, Any], expected: set[str], field: str) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise SpacecraftPowerError(f"{field} is missing required fields: {', '.join(missing)}.")
    if extra:
        raise SpacecraftPowerError(f"{field} contains unknown fields: {', '.join(extra)}.")


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SpacecraftPowerError(f"{field} must be a JSON object.")
    return dict(value)


def _digest(value: Any) -> str:
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _valid_digest(value: Any, field: str) -> str:
    digest = _required_text(value, field).lower()
    if len(digest) != 64 or any(character not in _DIGEST_PATTERN for character in digest):
        raise SpacecraftPowerError(f"{field} must be a lowercase SHA-256 digest.")
    return digest


def _unit_vector(value: Any, field: str) -> tuple[float, float, float]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or np.any(~np.isfinite(vector)):
        raise SpacecraftPowerError(f"{field} must contain three finite values.")
    norm = float(np.linalg.norm(vector))
    if abs(norm - 1.0) > 1.0e-10:
        raise SpacecraftPowerError(f"{field} must be normalized within 1e-10.")
    return tuple(float(item) for item in vector)


@dataclass(frozen=True)
class SolarArrayConfig:
    area_m2: float
    efficiency: float
    solar_flux_w_m2: float
    maximum_generation_w: float
    normal_body: tuple[float, float, float]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SolarArrayConfig:
        raw = _mapping(value, "solar_array")
        _exact_fields(
            raw,
            {"area_m2", "efficiency", "solar_flux_w_m2", "maximum_generation_w", "normal_body"},
            "solar_array",
        )
        return cls(
            area_m2=_finite(raw["area_m2"], "solar_array.area_m2"),
            efficiency=_finite(raw["efficiency"], "solar_array.efficiency"),
            solar_flux_w_m2=_finite(raw["solar_flux_w_m2"], "solar_array.solar_flux_w_m2"),
            maximum_generation_w=_finite(
                raw["maximum_generation_w"], "solar_array.maximum_generation_w"
            ),
            normal_body=_unit_vector(raw["normal_body"], "solar_array.normal_body"),
        )

    def __post_init__(self) -> None:
        for field in ("area_m2", "efficiency", "solar_flux_w_m2", "maximum_generation_w"):
            object.__setattr__(self, field, _finite(getattr(self, field), f"solar_array.{field}"))
        object.__setattr__(self, "normal_body", _unit_vector(self.normal_body, "solar_array.normal_body"))
        if self.area_m2 <= 0.0 or self.solar_flux_w_m2 <= 0.0 or self.maximum_generation_w <= 0.0:
            raise SpacecraftPowerError("Solar-array area, flux, and maximum generation must be positive.")
        if not 0.0 < self.efficiency <= 1.0:
            raise SpacecraftPowerError("solar_array.efficiency must lie in (0, 1].")


@dataclass(frozen=True)
class BatteryConfig:
    capacity_wh: float
    initial_soc_fraction: float
    minimum_soc_fraction: float
    maximum_soc_fraction: float
    maximum_charge_power_w: float
    maximum_discharge_power_w: float
    charge_efficiency: float
    discharge_efficiency: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> BatteryConfig:
        raw = _mapping(value, "battery")
        fields = {
            "capacity_wh",
            "initial_soc_fraction",
            "minimum_soc_fraction",
            "maximum_soc_fraction",
            "maximum_charge_power_w",
            "maximum_discharge_power_w",
            "charge_efficiency",
            "discharge_efficiency",
        }
        _exact_fields(raw, fields, "battery")
        return cls(**{field: _finite(raw[field], f"battery.{field}") for field in fields})

    def __post_init__(self) -> None:
        for field in (
            "capacity_wh",
            "initial_soc_fraction",
            "minimum_soc_fraction",
            "maximum_soc_fraction",
            "maximum_charge_power_w",
            "maximum_discharge_power_w",
            "charge_efficiency",
            "discharge_efficiency",
        ):
            object.__setattr__(self, field, _finite(getattr(self, field), f"battery.{field}"))
        if self.capacity_wh <= 0.0:
            raise SpacecraftPowerError("battery.capacity_wh must be positive.")
        if not 0.0 <= self.minimum_soc_fraction < self.maximum_soc_fraction <= 1.0:
            raise SpacecraftPowerError(
                "Battery minimum and maximum SOC must satisfy 0 <= minimum < maximum <= 1."
            )
        if not self.minimum_soc_fraction <= self.initial_soc_fraction <= self.maximum_soc_fraction:
            raise SpacecraftPowerError("Battery initial SOC must lie inside the declared operating range.")
        if self.maximum_charge_power_w <= 0.0 or self.maximum_discharge_power_w <= 0.0:
            raise SpacecraftPowerError("Battery charge and discharge power limits must be positive.")
        if not 0.0 < self.charge_efficiency <= 1.0 or not 0.0 < self.discharge_efficiency <= 1.0:
            raise SpacecraftPowerError("Battery charge and discharge efficiencies must lie in (0, 1].")


@dataclass(frozen=True)
class PowerActivity:
    activity_id: str
    category: str
    start_s: float
    end_s: float
    load_power_w: float
    source_product_sha256: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PowerActivity:
        raw = _mapping(value, "activity")
        _exact_fields(
            raw,
            {"activity_id", "category", "start_s", "end_s", "load_power_w", "source_product_sha256"},
            "activity",
        )
        digest = raw["source_product_sha256"]
        return cls(
            activity_id=_required_text(raw["activity_id"], "activity.activity_id"),
            category=_required_text(raw["category"], "activity.category").lower(),
            start_s=_finite(raw["start_s"], "activity.start_s"),
            end_s=_finite(raw["end_s"], "activity.end_s"),
            load_power_w=_finite(raw["load_power_w"], "activity.load_power_w"),
            source_product_sha256=(
                None if digest is None else _valid_digest(digest, "activity.source_product_sha256")
            ),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "activity_id", _required_text(self.activity_id, "activity.activity_id"))
        object.__setattr__(self, "category", _required_text(self.category, "activity.category").lower())
        for field in ("start_s", "end_s", "load_power_w"):
            object.__setattr__(self, field, _finite(getattr(self, field), f"activity.{field}"))
        if self.source_product_sha256 is not None:
            object.__setattr__(
                self,
                "source_product_sha256",
                _valid_digest(self.source_product_sha256, "activity.source_product_sha256"),
            )
        if self.end_s <= self.start_s:
            raise SpacecraftPowerError(f"Activity {self.activity_id!r} must have positive duration.")
        if self.load_power_w < 0.0:
            raise SpacecraftPowerError(f"Activity {self.activity_id!r} load power must be nonnegative.")


def _activity_sort_key(activity: PowerActivity) -> tuple[float, float, str]:
    return activity.start_s, activity.end_s, activity.activity_id


@dataclass(frozen=True)
class SpacecraftPowerProblem:
    analysis_id: str
    asset_id: str
    epoch_jd_utc: float
    horizon_start_s: float
    horizon_end_s: float
    integration_step_s: float
    transition_time_tolerance_s: float
    transition_max_iterations: int
    shadow_model: str
    ephemeris_model: str
    orientation_mode: str
    solar_array: SolarArrayConfig
    battery: BatteryConfig
    base_load_w: float
    activities: tuple[PowerActivity, ...]
    schema_version: str = SPACECRAFT_POWER_PROBLEM_SCHEMA

    numeric_backend: str = "rust"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SpacecraftPowerProblem:
        raw = _mapping(value, "spacecraft-power problem")
        fields = {
            "schema_version",
            "analysis_id",
            "asset_id",
            "epoch_jd_utc",
            "horizon_start_s",
            "horizon_end_s",
            "integration_step_s",
            "transition_time_tolerance_s",
            "transition_max_iterations",
            "shadow_model",
            "ephemeris_model",
            "orientation_mode",
            "solar_array",
            "battery",
            "base_load_w",
            "activities",
        }
        backend = raw.pop("numeric_backend", "rust")
        _exact_fields(raw, fields, "spacecraft-power problem")
        if raw["schema_version"] != SPACECRAFT_POWER_PROBLEM_SCHEMA:
            raise SpacecraftPowerError(f"Unsupported spacecraft-power schema {raw['schema_version']!r}.")
        activities_raw = raw["activities"]
        if not isinstance(activities_raw, list):
            raise SpacecraftPowerError("activities must be a JSON array.")
        if len(activities_raw) > MAX_POWER_ACTIVITIES:
            raise SpacecraftPowerError(f"At most {MAX_POWER_ACTIVITIES} activities are supported.")
        iterations = raw["transition_max_iterations"]
        if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, int):
            raise SpacecraftPowerError("transition_max_iterations must be an integer.")
        return cls(
            numeric_backend=backend,
            schema_version=raw["schema_version"],
            analysis_id=_required_text(raw["analysis_id"], "analysis_id"),
            asset_id=_required_text(raw["asset_id"], "asset_id"),
            epoch_jd_utc=_finite(raw["epoch_jd_utc"], "epoch_jd_utc"),
            horizon_start_s=_finite(raw["horizon_start_s"], "horizon_start_s"),
            horizon_end_s=_finite(raw["horizon_end_s"], "horizon_end_s"),
            integration_step_s=_finite(raw["integration_step_s"], "integration_step_s"),
            transition_time_tolerance_s=_finite(
                raw["transition_time_tolerance_s"], "transition_time_tolerance_s"
            ),
            transition_max_iterations=iterations,
            shadow_model=_required_text(raw["shadow_model"], "shadow_model").lower(),
            ephemeris_model=_required_text(raw["ephemeris_model"], "ephemeris_model").lower(),
            orientation_mode=_required_text(raw["orientation_mode"], "orientation_mode").lower(),
            solar_array=SolarArrayConfig.from_mapping(raw["solar_array"]),
            battery=BatteryConfig.from_mapping(raw["battery"]),
            base_load_w=_finite(raw["base_load_w"], "base_load_w"),
            activities=tuple(PowerActivity.from_mapping(item) for item in activities_raw),
        )

    def __post_init__(self) -> None:
        try:
            validate_numeric_backend(self.numeric_backend)
        except ValueError as exc:
            raise SpacecraftPowerError(str(exc)) from exc
        if self.schema_version != SPACECRAFT_POWER_PROBLEM_SCHEMA:
            raise SpacecraftPowerError(f"Unsupported spacecraft-power schema {self.schema_version!r}.")
        object.__setattr__(self, "analysis_id", _required_text(self.analysis_id, "analysis_id"))
        object.__setattr__(self, "asset_id", _required_text(self.asset_id, "asset_id"))
        for field in (
            "epoch_jd_utc",
            "horizon_start_s",
            "horizon_end_s",
            "integration_step_s",
            "transition_time_tolerance_s",
            "base_load_w",
        ):
            object.__setattr__(self, field, _finite(getattr(self, field), field))
        if (
            isinstance(self.transition_max_iterations, (bool, np.bool_))
            or not isinstance(self.transition_max_iterations, int)
        ):
            raise SpacecraftPowerError("transition_max_iterations must be an integer.")
        object.__setattr__(self, "shadow_model", _required_text(self.shadow_model, "shadow_model").lower())
        object.__setattr__(
            self,
            "ephemeris_model",
            _required_text(self.ephemeris_model, "ephemeris_model").lower(),
        )
        object.__setattr__(
            self,
            "orientation_mode",
            _required_text(self.orientation_mode, "orientation_mode").lower(),
        )
        if not isinstance(self.solar_array, SolarArrayConfig) or not isinstance(self.battery, BatteryConfig):
            raise SpacecraftPowerError("solar_array and battery must be validated configuration objects.")
        try:
            activities = tuple(self.activities)
        except TypeError as exc:
            raise SpacecraftPowerError("activities must be an iterable of PowerActivity values.") from exc
        if len(activities) > MAX_POWER_ACTIVITIES or any(
            not isinstance(item, PowerActivity) for item in activities
        ):
            raise SpacecraftPowerError("activities must contain validated PowerActivity values within the limit.")
        object.__setattr__(self, "activities", activities)
        duration = self.horizon_end_s - self.horizon_start_s
        if not 0.0 < duration <= MAX_POWER_DURATION_S:
            raise SpacecraftPowerError(f"Power horizon must be positive and at most {MAX_POWER_DURATION_S} seconds.")
        if not 0.0 < self.integration_step_s <= MAX_INTEGRATION_STEP_S:
            raise SpacecraftPowerError(
                f"integration_step_s must lie in (0, {MAX_INTEGRATION_STEP_S}]."
            )
        if duration / self.integration_step_s > MAX_POWER_SAMPLES - 1:
            raise SpacecraftPowerError(f"The integration grid may not exceed {MAX_POWER_SAMPLES} samples.")
        if not 0.0 < self.transition_time_tolerance_s < self.integration_step_s:
            raise SpacecraftPowerError(
                "transition_time_tolerance_s must be positive and smaller than integration_step_s."
            )
        if self.transition_max_iterations <= 0:
            raise SpacecraftPowerError("transition_max_iterations must be positive.")
        if self.shadow_model not in {"conical", "cylindrical", "none"}:
            raise SpacecraftPowerError("shadow_model must be conical, cylindrical, or none.")
        if self.ephemeris_model not in {"analytic_simple", "analytic_enhanced"}:
            raise SpacecraftPowerError("ephemeris_model must be analytic_simple or analytic_enhanced.")
        if self.orientation_mode not in {"sun_tracking_ideal", "history_body_fixed"}:
            raise SpacecraftPowerError(
                "orientation_mode must be sun_tracking_ideal or history_body_fixed."
            )
        if self.base_load_w < 0.0:
            raise SpacecraftPowerError("base_load_w must be nonnegative.")
        identifiers = [item.activity_id for item in self.activities]
        if len(identifiers) != len(set(identifiers)):
            raise SpacecraftPowerError("Activity IDs must be unique.")
        for activity in self.activities:
            if activity.start_s < self.horizon_start_s or activity.end_s > self.horizon_end_s:
                raise SpacecraftPowerError(
                    f"Activity {activity.activity_id!r} lies outside the power-analysis horizon."
                )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["solar_array"]["normal_body"] = list(self.solar_array.normal_body)
        value["activities"] = [
            asdict(item) for item in sorted(self.activities, key=_activity_sort_key)
        ]
        return value


@dataclass(frozen=True)
class PowerSample:
    time_s: float
    illumination_class: str
    shadow_factor: float
    incidence_cosine: float
    generation_power_w: float
    load_power_w: float
    battery_energy_wh: float
    battery_soc_fraction: float
    cumulative_generated_wh: float
    cumulative_load_wh: float
    cumulative_served_load_wh: float
    cumulative_unmet_load_wh: float
    cumulative_curtailed_wh: float


@dataclass(frozen=True)
class PowerInterval:
    interval_index: int
    start_s: float
    end_s: float
    duration_s: float
    illumination_class: str


@dataclass(frozen=True)
class PowerEvent:
    event_index: int
    time_s: float
    event_kind: str
    from_state: str
    to_state: str
    disposition: str
    bracket_start_s: float
    bracket_end_s: float
    original_bracket_start_s: float
    original_bracket_end_s: float
    iterations: int


@dataclass(frozen=True)
class _RefinedTransition:
    time_s: float
    bracket_start_s: float
    bracket_end_s: float
    original_bracket_start_s: float
    original_bracket_end_s: float
    iterations: int


@dataclass(frozen=True)
class SpacecraftPowerResult:
    problem: SpacecraftPowerProblem
    history_semantic_sha256: str
    samples: tuple[PowerSample, ...]
    intervals: tuple[PowerInterval, ...]
    events: tuple[PowerEvent, ...]
    summary: dict[str, Any]


@dataclass(frozen=True)
class SpacecraftPowerArtifacts:
    output_dir: Path
    manifest_json: Path
    problem_json: Path
    history_json: Path
    summary_json: Path
    timeseries_csv: Path
    intervals_csv: Path
    events_csv: Path


def _check_history_size(sample_count: int) -> None:
    if not 2 <= sample_count <= MAX_POWER_SAMPLES:
        raise SpacecraftPowerError(f"History samples must contain between 2 and {MAX_POWER_SAMPLES} rows.")


def power_history_to_dict(history: AnalysisHistory) -> dict[str, Any]:
    _check_history_size(len(history.times_s))
    return trajectory_history_to_mapping(history, schema_version=SPACECRAFT_POWER_HISTORY_SCHEMA)


def power_history_from_mapping(value: Mapping[str, Any]) -> AnalysisHistory:
    try:
        if not isinstance(value, Mapping):
            raise ValueError("spacecraft-power history must be an object")
        _check_history_size(len(value.get("samples", ())))
        return trajectory_history_from_mapping(value, error_type=SpacecraftPowerError)
    except (TypeError, ValueError) as exc:
        raise SpacecraftPowerError(f"Invalid spacecraft-power history: {exc}") from exc


def _illumination_class(shadow_factor: float) -> str:
    if shadow_factor <= _EPS:
        return "umbra"
    if shadow_factor >= 1.0 - _EPS:
        return "sunlight"
    return "penumbra"


def validate_spacecraft_power_inputs(
    problem: SpacecraftPowerProblem | Mapping[str, Any],
    history: AnalysisHistory | Mapping[str, Any],
) -> tuple[SpacecraftPowerProblem, AnalysisHistory]:
    """Normalize and validate one mutually compatible problem/history pair."""

    parsed = problem if isinstance(problem, SpacecraftPowerProblem) else SpacecraftPowerProblem.from_mapping(problem)
    normalized_history = history if isinstance(history, AnalysisHistory) else power_history_from_mapping(history)
    _check_history_size(len(normalized_history.times_s))
    if normalized_history.object_id != parsed.asset_id:
        raise SpacecraftPowerError("Power problem asset_id does not match the supplied history.")
    if abs(normalized_history.initial_jd_utc - parsed.epoch_jd_utc) > 1.0e-12:
        raise SpacecraftPowerError("Power problem epoch_jd_utc does not match the supplied history.")
    if parsed.horizon_start_s < normalized_history.times_s[0] or parsed.horizon_end_s > normalized_history.times_s[-1]:
        raise SpacecraftPowerError("Power-analysis horizon lies outside the retained history.")
    if parsed.orientation_mode == "history_body_fixed" and normalized_history.attitude_quat_bn is None:
        raise SpacecraftPowerError("history_body_fixed orientation requires retained attitude evidence.")
    return parsed, normalized_history


def _regular_times(problem: SpacecraftPowerProblem, history: AnalysisHistory) -> list[float]:
    values = {problem.horizon_start_s, problem.horizon_end_s}
    count = int(math.ceil((problem.horizon_end_s - problem.horizon_start_s) / problem.integration_step_s))
    values.update(
        min(problem.horizon_start_s + index * problem.integration_step_s, problem.horizon_end_s)
        for index in range(count + 1)
    )
    values.update(
        float(value)
        for value in history.times_s
        if problem.horizon_start_s <= float(value) <= problem.horizon_end_s
    )
    for activity in problem.activities:
        values.update((activity.start_s, activity.end_s))
    result = sorted(values)
    if len(result) > MAX_POWER_SAMPLES:
        raise SpacecraftPowerError(f"The combined power-analysis grid exceeds {MAX_POWER_SAMPLES} samples.")
    return result


class _PowerGeometryEvaluator:
    def __init__(self, problem: SpacecraftPowerProblem, history: AnalysisHistory) -> None:
        self.sun = AnalyticSunEvaluator(problem.numeric_backend, problem.ephemeris_model)
        self.epoch = problem.epoch_jd_utc
        self.cache = {} if type(history) is AnalysisHistory and history.evaluator_at_time is None else None
        # Transition refinement evaluates the same epochs through its metric and
        # membership paths. Keep the complete deterministic power tuple beside
        # the geometry cache so those repeated evaluations do not redo history
        # interpolation, attitude conversion, or activity summation.
        self.instantaneous_cache = {} if self.cache is not None else None
        self.state_cache = {} if self.cache is not None else None
        self.activity_times = None
        self.activity_loads = None
        # The sweep uses signed updates between event boundaries. IEEE-754
        # subtraction can otherwise erase a small active load when a much
        # larger overlapping activity ends. Restrict it to integer-valued
        # wattages whose complete running range is exactly representable. All
        # other schedules retain the original activity-order summation.
        activity_loads = [activity.load_power_w for activity in problem.activities]
        total_load_range = abs(problem.base_load_w) + sum(abs(value) for value in activity_loads)
        sweep_safe = (
            problem.base_load_w.is_integer()
            and all(value.is_integer() for value in activity_loads)
            and total_load_range < 2.0**53
        )
        if len(problem.activities) > 32 and sweep_safe:
            events: dict[float, float] = {}
            for activity in problem.activities:
                events[activity.start_s] = events.get(activity.start_s, 0.0) + activity.load_power_w
                events[activity.end_s] = events.get(activity.end_s, 0.0) - activity.load_power_w
            running = 0.0
            times = []
            loads = []
            for time_s, delta in sorted(events.items()):
                running += delta
                times.append(time_s)
                loads.append(running)
            self.activity_times = tuple(times)
            self.activity_loads = tuple(loads)
        elif (
            len(problem.activities) > 32
            and self.cache is not None
            and type(problem) is SpacecraftPowerProblem
            and all(type(item) is PowerActivity for item in problem.activities)
        ):
            # Fractional or wide-range loads cannot use signed updates.
            # Re-sum only at boundaries, in the exact original index order.
            # Include starts and exclude ends before storing the new load.
            changes: dict[float, list[int]] = {}
            for index, activity in enumerate(problem.activities):
                changes.setdefault(activity.start_s, []).append(index)
                changes.setdefault(activity.end_s, []).append(index)
            active: list[int] = []
            times = sorted(changes)
            loads = []
            for time_s in times:
                for index in changes[time_s]:
                    if problem.activities[index].start_s == time_s:
                        insort(active, index)
                    else:
                        active.remove(index)
                loads.append(sum(activity_loads[index] for index in active))
            self.activity_times = tuple(times)
            self.activity_loads = tuple(loads)

    def state_at(self, history: AnalysisHistory, time_s: float):
        if self.state_cache is None:
            return history.state_at(time_s)
        state = self.state_cache.get(time_s)
        if state is None:
            state = history.state_at(time_s)
            self.state_cache[time_s] = state
            if len(self.state_cache) > 4096:
                self.state_cache.pop(next(iter(self.state_cache)))
        return state

    def geometry(self, state, time_s: float):
        if self.cache is not None and time_s in self.cache:
            return self.cache[time_s]
        geometry = resolve_srp_geometry(state.position_eci_km, time_s, {
            "sun_pos_eci_km": self.sun.at_jd(self.epoch + time_s / 86400.0),
        })
        if self.cache is not None:
            self.cache[time_s] = geometry
            if len(self.cache) > 4096:
                self.cache.pop(next(iter(self.cache)))
        return geometry

    def load_at(self, problem: SpacecraftPowerProblem, time_s: float) -> float | None:
        if self.activity_times is None:
            return None
        index = bisect_right(self.activity_times, time_s) - 1
        activity_load = self.activity_loads[index] if index >= 0 else 0.0
        return problem.base_load_w + activity_load


def _instantaneous(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    time_s: float,
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> tuple[float, float, float, float, str, float]:
    if geometry_evaluator is not None and geometry_evaluator.instantaneous_cache is not None:
        cached = geometry_evaluator.instantaneous_cache.get(time_s)
        if cached is not None:
            return cached
    state = (
        geometry_evaluator.state_at(history, time_s)
        if geometry_evaluator is not None
        else history.state_at(time_s)
    )
    env = {
        "jd_utc_start": problem.epoch_jd_utc,
        "ephemeris_mode": problem.ephemeris_model,
        "srp_shadow_model": problem.shadow_model,
    }
    geometry = (resolve_srp_geometry(state.position_eci_km, time_s, env) if geometry_evaluator is None
                else geometry_evaluator.geometry(state, time_s))
    shadow = float(
        srp_shadow_factor(
            state.position_eci_km,
            time_s,
            env,
            srp_geometry=geometry,
        )
    )
    if problem.orientation_mode == "sun_tracking_ideal":
        incidence = 1.0
    else:
        if state.attitude_quat_bn is None:
            raise SpacecraftPowerError(
                "history_body_fixed orientation requires achieved, replay, or analytic-ideal attitude history."
            )
        body_from_eci = quaternion_to_dcm_bn(state.attitude_quat_bn)
        normal_eci = body_from_eci.T @ np.asarray(problem.solar_array.normal_body, dtype=float)
        sun_direction = np.asarray(geometry["sun_dir_sc_eci"], dtype=float)
        incidence = max(0.0, float(np.dot(normal_eci, sun_direction)))
    incident_power = (
        problem.solar_array.area_m2
        * problem.solar_array.efficiency
        * problem.solar_array.solar_flux_w_m2
        * float(geometry["distance_scale"])
    )
    generation = min(problem.solar_array.maximum_generation_w, incident_power * shadow * incidence)
    sunlit_generation = (
        min(problem.solar_array.maximum_generation_w, incident_power * incidence)
        if problem.shadow_model == "cylindrical" and shadow == 0.0 else generation
    )
    load = (
        geometry_evaluator.load_at(problem, time_s)
        if geometry_evaluator is not None
        else None
    )
    if load is None:
        load = problem.base_load_w + sum(
            item.load_power_w for item in problem.activities if item.start_s <= time_s < item.end_s
        )
    result = shadow, incidence, generation, load, _illumination_class(shadow), sunlit_generation
    if geometry_evaluator is not None and geometry_evaluator.instantaneous_cache is not None:
        geometry_evaluator.instantaneous_cache[time_s] = result
        if len(geometry_evaluator.instantaneous_cache) > 4096:
            geometry_evaluator.instantaneous_cache.pop(next(iter(geometry_evaluator.instantaneous_cache)))
    return result


def _refine_membership_change(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    left: float,
    right: float,
    predicate: Any,
    *,
    original_left: float,
    original_right: float,
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> _RefinedTransition:
    left_value = predicate(_instantaneous(problem, history, left, geometry_evaluator)[0])
    right_value = predicate(_instantaneous(problem, history, right, geometry_evaluator)[0])
    if left_value == right_value:
        raise RuntimeError("Transition refinement requires a bracketed membership change.")
    iterations = 0
    while right - left > problem.transition_time_tolerance_s and iterations < problem.transition_max_iterations:
        midpoint = 0.5 * (left + right)
        middle_value = predicate(_instantaneous(problem, history, midpoint, geometry_evaluator)[0])
        if middle_value == left_value:
            left = midpoint
        else:
            right = midpoint
        iterations += 1
    if right - left > problem.transition_time_tolerance_s:
        raise SpacecraftPowerError(
            "Illumination transition refinement exhausted transition_max_iterations "
            f"with a {right - left:.12g}-second bracket, larger than the declared "
            f"{problem.transition_time_tolerance_s:.12g}-second tolerance."
        )
    return _RefinedTransition(
        time_s=0.5 * (left + right),
        bracket_start_s=left,
        bracket_end_s=right,
        original_bracket_start_s=original_left,
        original_bracket_end_s=original_right,
        iterations=iterations,
    )


def _transition_metric(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    time_s: float,
    boundary: str,
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> float:
    """Continuous signed metric; negative means membership in the named shadow phase."""

    state = (
        geometry_evaluator.state_at(history, time_s)
        if geometry_evaluator is not None
        else history.state_at(time_s)
    )
    env = {
        "jd_utc_start": problem.epoch_jd_utc,
        "ephemeris_mode": problem.ephemeris_model,
        "srp_shadow_model": problem.shadow_model,
    }
    geometry = (resolve_srp_geometry(state.position_eci_km, time_s, env) if geometry_evaluator is None
                else geometry_evaluator.geometry(state, time_s))
    r_sc = np.asarray(geometry["r_sc_eci_km"], dtype=float)
    r_norm = float(geometry["r_sc_norm_km"])
    if r_norm <= EARTH_RADIUS_KM:
        return -1.0
    if problem.shadow_model == "cylindrical":
        r_sun = np.asarray(geometry["sun_pos_eci_km"], dtype=float)
        sun_norm = float(geometry["sun_pos_norm_km"])
        if sun_norm <= 0.0:
            return 1.0
        s_hat = r_sun / sun_norm
        along = float(np.dot(r_sc, s_hat))
        cross_track2 = max(0.0, float(np.dot(r_sc, r_sc)) - along * along)
        return max(
            along / EARTH_RADIUS_KM,
            (cross_track2 - EARTH_RADIUS_KM**2) / EARTH_RADIUS_KM**2,
        )
    if problem.shadow_model == "none":
        return 1.0
    rho_norm = float(geometry["rho_norm_km"])
    if rho_norm <= 0.0:
        return 1.0
    alpha = math.asin(_clip_unit(EARTH_RADIUS_KM / r_norm))
    beta = math.asin(_clip_unit(SUN_RADIUS_KM / rho_norm))
    u_earth = -r_sc / r_norm
    u_sun = np.asarray(geometry["sun_dir_sc_eci"], dtype=float)
    gamma = math.acos(_clip_unit(float(np.dot(u_earth, u_sun))))
    if boundary == "partial_shadow":
        return gamma - (alpha + beta)
    if alpha <= beta:
        return gamma + beta - alpha
    return gamma - (alpha - beta)


def _clip_unit(value: float) -> float:
    """Bound one scalar cosine before an inverse trigonometric function."""

    if value < -1.0:
        return -1.0
    if value > 1.0:
        return 1.0
    return value


def _bounded_extreme(
    function: Any,
    left: float,
    right: float,
    *,
    maximize: bool,
) -> float:
    """Deterministically locate one smooth local extreme inside a bounded bracket."""

    sign = -1.0 if maximize else 1.0
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1 = sign * float(function(x1))
    f2 = sign * float(function(x2))
    for _ in range(64):
        if right - left <= 1.0e-9:
            break
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = sign * float(function(x1))
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = sign * float(function(x2))
    return 0.5 * (left + right)


def _transition_probes(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    left: float,
    right: float,
    boundary: str,
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> list[float]:
    """Find sampled and interior-extremum probes that expose whole sub-step shadow phases."""

    # Reconstructing the right endpoint can round outside the retained history.
    probes = [left, *(left + (right - left) * index / 4.0 for index in (1, 2, 3)), right]

    def metric(time_s: float) -> float:
        return _transition_metric(problem, history, time_s, boundary, geometry_evaluator)

    values = [metric(time_s) for time_s in probes]
    extrema: list[float] = []
    scale = max(1.0, *(abs(value) for value in values))
    equality_tolerance = 1.0e-12 * scale
    for target, maximize in ((min(values), False), (max(values), True)):
        indices = [
            index for index, value in enumerate(values)
            if abs(value - target) <= equality_tolerance
        ]
        first, last = indices[0], indices[-1]
        if first == 0 and last == len(probes) - 1:
            continue
        if first == 0 or last == len(probes) - 1:
            if first == 0:
                edge, next_value, third = values[:3]
                bracket_left, bracket_right = probes[:2]
            else:
                third, next_value, edge = values[-3:]
                bracket_left, bracket_right = probes[-2:]
            # A one-sided slope pointing toward the extreme indicates a turn
            # may lie between the edge and the next probe.
            inward_slope = 3.0 * (next_value - edge) - (third - next_value)
            if (maximize and inward_slope <= 0.0) or (not maximize and inward_slope >= 0.0):
                continue
        else:
            bracket_left, bracket_right = probes[first - 1], probes[last + 1]
        extrema.append(_bounded_extreme(metric, bracket_left, bracket_right, maximize=maximize))
    return sorted({*probes, *extrema})


def _grid_with_refined_transitions(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> tuple[list[float], list[_RefinedTransition]]:
    base = _regular_times(problem, history)
    if problem.shadow_model == "none":
        return base, []
    refined: list[_RefinedTransition] = []
    boundaries = (("partial_shadow", lambda shadow: shadow < 1.0 - _EPS),)
    if problem.shadow_model == "conical":
        boundaries += (("umbra", lambda shadow: shadow <= _EPS),)
    for left, right in zip(base, base[1:]):
        for boundary, predicate in boundaries:
            probes = _transition_probes(problem, history, left, right, boundary, geometry_evaluator)
            memberships = [predicate(_instantaneous(problem, history, time_s, geometry_evaluator)[0]) for time_s in probes]
            for bracket_left, bracket_right, left_value, right_value in zip(
                probes, probes[1:], memberships, memberships[1:]
            ):
                if left_value != right_value:
                    refined.append(
                        _refine_membership_change(
                            problem,
                            history,
                            bracket_left,
                            bracket_right,
                            predicate,
                            geometry_evaluator=geometry_evaluator,
                            original_left=left,
                            original_right=right,
                        )
                    )
    times = sorted({*base, *(item.time_s for item in refined)})
    if len(times) > MAX_POWER_SAMPLES:
        raise SpacecraftPowerError(f"The refined power-analysis grid exceeds {MAX_POWER_SAMPLES} samples.")
    return times, sorted(refined, key=lambda item: item.time_s)


def _illumination_intervals(
    problem: SpacecraftPowerProblem,
    history: AnalysisHistory,
    times: Sequence[float],
    geometry_evaluator: _PowerGeometryEvaluator | None = None,
) -> tuple[PowerInterval, ...]:
    raw: list[tuple[float, float, str]] = []
    for left, right in zip(times, times[1:]):
        midpoint = 0.5 * (left + right)
        raw.append((left, right, _instantaneous(problem, history, midpoint, geometry_evaluator)[4]))
    grouped: list[tuple[float, float, str]] = []
    for left, right, kind in raw:
        if grouped and grouped[-1][2] == kind and abs(grouped[-1][1] - left) <= 1.0e-9:
            grouped[-1] = (grouped[-1][0], right, kind)
        else:
            grouped.append((left, right, kind))
    return tuple(
        PowerInterval(index, left, right, right - left, kind)
        for index, (left, right, kind) in enumerate(grouped)
    )


@dataclass
class _EnergySum:
    """Sum in joules with Kahan compensation. Convert only the totals to Wh."""

    joules: float = 0.0
    correction_j: float = 0.0

    def add(self, delta_j: float) -> None:
        adjusted = delta_j - self.correction_j
        updated = self.joules + adjusted
        self.correction_j = (updated - self.joules) - adjusted
        self.joules = updated

    @property
    def wh(self) -> float:
        return self.joules / 3600.0


def assess_spacecraft_power(
    problem: SpacecraftPowerProblem | Mapping[str, Any],
    history: AnalysisHistory | Mapping[str, Any],
) -> SpacecraftPowerResult:
    """Assess deterministic solar generation, loads, and battery feasibility."""

    parsed, normalized_history = validate_spacecraft_power_inputs(problem, history)
    # Match retained problem order so floating-point load sums replay exactly.
    activities = tuple(sorted(parsed.activities, key=_activity_sort_key))
    if activities != parsed.activities:
        parsed = replace(parsed, activities=activities)

    if type(normalized_history) is AnalysisHistory and normalized_history.evaluator_at_time is None:
        arrays = {}
        for field in ("times_s", "position_eci_km", "velocity_eci_km_s", "attitude_quat_bn"):
            value = getattr(normalized_history, field)
            if value is not None:
                value = value.copy()
                value.flags.writeable = False
            arrays[field] = value
        normalized_history = replace(normalized_history, **arrays)
    geometry_evaluator = _PowerGeometryEvaluator(parsed, normalized_history)
    times, refined = _grid_with_refined_transitions(parsed, normalized_history, geometry_evaluator)
    intervals = _illumination_intervals(parsed, normalized_history, times, geometry_evaluator)
    battery = parsed.battery
    minimum_energy = battery.minimum_soc_fraction * battery.capacity_wh
    maximum_energy = battery.maximum_soc_fraction * battery.capacity_wh
    stored = battery.initial_soc_fraction * battery.capacity_wh
    initial_energy = stored
    # Keep joules until reporting. Per-step hour conversion can shift an
    # exactly sized battery across the absolute unmet-energy threshold.
    maximum_j = maximum_energy * 3600.0
    minimum_j = minimum_energy * 3600.0
    storage = _EnergySum(stored * 3600.0)
    cumulative_generated = _EnergySum()
    cumulative_load = _EnergySum()
    cumulative_served = _EnergySum()
    cumulative_unmet = _EnergySum()
    shortfall: tuple[PowerEvent, _EnergySum] | None = None
    cumulative_curtailed = _EnergySum()
    charged_stored = _EnergySum()
    discharged_stored = _EnergySum()
    minimum_soc = stored / battery.capacity_wh
    maximum_soc = minimum_soc
    events: list[PowerEvent] = []

    initial = _instantaneous(parsed, normalized_history, times[0], geometry_evaluator)
    samples = [
        PowerSample(
            time_s=times[0],
            illumination_class=initial[4],
            shadow_factor=initial[0],
            incidence_cosine=initial[1],
            generation_power_w=initial[2],
            load_power_w=initial[3],
            battery_energy_wh=stored,
            battery_soc_fraction=stored / battery.capacity_wh,
            cumulative_generated_wh=0.0,
            cumulative_load_wh=0.0,
            cumulative_served_load_wh=0.0,
            cumulative_unmet_load_wh=0.0,
            cumulative_curtailed_wh=0.0,
        )
    ]
    for left, right in zip(times, times[1:]):
        midpoint = 0.5 * (left + right)
        dt_s = right - left
        left_values = _instantaneous(parsed, normalized_history, left, geometry_evaluator)
        middle_values = _instantaneous(parsed, normalized_history, midpoint, geometry_evaluator)
        right_values = _instantaneous(parsed, normalized_history, right, geometry_evaluator)
        if parsed.shadow_model == "cylindrical":
            # A cylindrical eclipse is a step at the refined boundary.
            # Use the interval's one-sided illumination at both Simpson
            # endpoints, retaining each endpoint's own distance and attitude.
            generation_w = middle_values[0] * (left_values[5] + 4.0 * middle_values[5] + right_values[5]) / 6.0
        else:
            generation_w = (left_values[2] + 4.0 * middle_values[2] + right_values[2]) / 6.0
        load_w = middle_values[3]
        cumulative_generated.add(generation_w * dt_s)
        cumulative_load.add(load_w * dt_s)
        before = stored
        served_j = min(generation_w, load_w) * dt_s
        curtailed_j = 0.0
        unmet_j = 0.0
        if generation_w >= load_w:
            surplus_w = generation_w - load_w
            charge_power_w = min(surplus_w, battery.maximum_charge_power_w)
            possible_stored_j = charge_power_w * battery.charge_efficiency * dt_s
            room_j = max(0.0, (maximum_j - storage.joules) + storage.correction_j)
            actual_stored_j = min(possible_stored_j, room_j)
            storage.add(actual_stored_j)
            if actual_stored_j == room_j or storage.joules > maximum_j:
                # A physical limit fixes the exact state and clears pending roundoff.
                storage = _EnergySum(maximum_j)
                stored = maximum_energy
            else:
                stored = max(before, min(maximum_energy, storage.wh))
            charged_stored.add(actual_stored_j)
            charge_input_j = actual_stored_j / battery.charge_efficiency
            curtailed_j = max(0.0, surplus_w * dt_s - charge_input_j)
            if before < maximum_energy - 1.0e-12 and stored >= maximum_energy - 1.0e-12:
                rate = charge_power_w * battery.charge_efficiency
                event_time = right if rate <= 0.0 else min(right, left + 3600.0 * (maximum_energy - before) / rate)
                events.append(
                    PowerEvent(
                        -1, event_time, "battery_maximum_soc", "charging", "saturated",
                        "integrated", left, right, left, right, 0,
                    )
                )
        else:
            deficit_w = load_w - generation_w
            discharge_bus_power_w = min(deficit_w, battery.maximum_discharge_power_w)
            available_j = max(0.0, (storage.joules - minimum_j) - storage.correction_j)
            available_bus_j = available_j * battery.discharge_efficiency
            delivered_j = min(discharge_bus_power_w * dt_s, available_bus_j)
            removed_j = delivered_j / battery.discharge_efficiency
            storage.add(-removed_j)
            if delivered_j == available_bus_j or storage.joules < minimum_j:
                storage = _EnergySum(minimum_j)
                stored = minimum_energy
            else:
                stored = min(before, max(minimum_energy, storage.wh))
            discharged_stored.add(removed_j)
            served_j += delivered_j
            unmet_j = max(0.0, deficit_w * dt_s - delivered_j)
            if before > minimum_energy + 1.0e-12 and stored <= minimum_energy + 1.0e-12:
                rate = discharge_bus_power_w / battery.discharge_efficiency
                event_time = right if rate <= 0.0 else min(right, left + 3600.0 * (before - minimum_energy) / rate)
                events.append(
                    PowerEvent(
                        -1, event_time, "battery_minimum_soc", "discharging",
                        "reserve_reached", "integrated", left, right, left, right, 0,
                    )
                )
            if unmet_j > 0.0:
                immediate_shortfall = deficit_w > discharge_bus_power_w
                if immediate_shortfall or before <= minimum_energy + 1.0e-12:
                    unmet_start_s = left
                else:
                    stored_rate_wh_per_hour = discharge_bus_power_w / battery.discharge_efficiency
                    unmet_start_s = min(
                        right,
                        left + 3600.0 * (before - minimum_energy) / stored_rate_wh_per_hour,
                    )
                # A lower demand can restore service at the left boundary
                # even if the battery reaches reserve later in this interval.
                if shortfall is None or unmet_start_s > left:
                    onset = PowerEvent(
                        -1, unmet_start_s, "unmet_load_start", "served", "unmet",
                        "integrated", left, right, left, right, 0,
                    )
                    shortfall = (onset, _EnergySum())
                # Apply the event threshold once per uninterrupted outage.
                # Retain its original onset bracket even on very fine grids.
                onset, energy = shortfall
                if energy.wh <= 1.0e-12:
                    energy.add(unmet_j)
                    if energy.wh > 1.0e-12:
                        events.append(onset)
        if unmet_j == 0.0:
            shortfall = None
        cumulative_served.add(served_j)
        cumulative_unmet.add(unmet_j)
        cumulative_curtailed.add(curtailed_j)
        soc = stored / battery.capacity_wh
        minimum_soc = min(minimum_soc, soc)
        maximum_soc = max(maximum_soc, soc)
        end_values = _instantaneous(parsed, normalized_history, right, geometry_evaluator)
        samples.append(
            PowerSample(
                time_s=right,
                illumination_class=end_values[4],
                shadow_factor=end_values[0],
                incidence_cosine=end_values[1],
                generation_power_w=end_values[2],
                load_power_w=end_values[3],
                battery_energy_wh=stored,
                battery_soc_fraction=soc,
                cumulative_generated_wh=cumulative_generated.wh,
                cumulative_load_wh=cumulative_load.wh,
                cumulative_served_load_wh=cumulative_served.wh,
                cumulative_unmet_load_wh=cumulative_unmet.wh,
                cumulative_curtailed_wh=cumulative_curtailed.wh,
            )
        )

    for previous, following in zip(intervals, intervals[1:]):
        boundary = previous.end_s
        match = min(refined, key=lambda item: abs(item.time_s - boundary), default=None)
        matched = match is not None and abs(match.time_s - boundary) <= parsed.transition_time_tolerance_s
        events.append(
            PowerEvent(
                -1,
                boundary,
                "illumination_transition",
                previous.illumination_class,
                following.illumination_class,
                "provider_refined" if matched else "sample_bounded",
                match.bracket_start_s if matched else boundary,
                match.bracket_end_s if matched else boundary,
                match.original_bracket_start_s if matched else boundary,
                match.original_bracket_end_s if matched else boundary,
                match.iterations if matched else 0,
            )
        )
    ordered_events = tuple(
        replace(item, event_index=index)
        for index, item in enumerate(sorted(events, key=lambda item: (item.time_s, item.event_kind, item.to_state)))
    )
    history_payload = power_history_to_dict(normalized_history)
    history_hash = _digest(history_payload)
    problem_hash = _digest(parsed.to_dict())
    battery_residual = initial_energy + charged_stored.wh - discharged_stored.wh - stored
    bus_residual = cumulative_generated.wh + discharged_stored.wh * battery.discharge_efficiency - cumulative_served.wh
    bus_residual -= charged_stored.wh / battery.charge_efficiency + cumulative_curtailed.wh
    load_residual = cumulative_load.wh - cumulative_served.wh - cumulative_unmet.wh
    feasible = cumulative_unmet.wh <= 1.0e-9
    result_hash = _digest(
        {
            "problem_sha256": problem_hash,
            "history_sha256": history_hash,
            "samples": [asdict(item) for item in samples],
            "intervals": [asdict(item) for item in intervals],
            "events": [asdict(item) for item in ordered_events],
        }
    )
    summary = {
        "schema_version": SPACECRAFT_POWER_EVIDENCE_SCHEMA,
        "analysis_id": parsed.analysis_id,
        "asset_id": parsed.asset_id,
        "status": "completed",
        "feasibility": "feasible" if feasible else "infeasible",
        "model": "deterministic_sampled_solar_array_battery_v1",
        "problem_semantic_sha256": problem_hash,
        "history_semantic_sha256": history_hash,
        "result_semantic_sha256": result_hash,
        "sample_count": len(samples),
        "illumination_interval_count": len(intervals),
        "event_count": len(ordered_events),
        "totals": {
            "generated_energy_wh": cumulative_generated.wh,
            "load_energy_wh": cumulative_load.wh,
            "served_load_energy_wh": cumulative_served.wh,
            "unmet_load_energy_wh": cumulative_unmet.wh,
            "curtailed_energy_wh": cumulative_curtailed.wh,
            "charged_battery_energy_wh": charged_stored.wh,
            "discharged_battery_energy_wh": discharged_stored.wh,
        },
        "battery": {
            "initial_energy_wh": initial_energy,
            "final_energy_wh": stored,
            "initial_soc_fraction": battery.initial_soc_fraction,
            "final_soc_fraction": stored / battery.capacity_wh,
            "minimum_soc_fraction": minimum_soc,
            "maximum_soc_fraction": maximum_soc,
            "minimum_soc_margin_fraction": minimum_soc - battery.minimum_soc_fraction,
        },
        "conservation_residuals_wh": {
            "battery_storage": battery_residual,
            "power_bus": bus_residual,
            "load_service": load_residual,
        },
        "source_product_sha256s": sorted(
            {item.source_product_sha256 for item in parsed.activities if item.source_product_sha256}
        ),
        "claim_limits": [
            "This is deterministic engineering evidence for one supplied state history and declared load timeline.",
            "Ideal Sun tracking is an explicit assumption when selected; body-fixed mode requires retained attitude evidence.",
            "The v1 model excludes thermal state, degradation, self-shadowing, regulator detail, uncertainty, and hardware qualification.",
            "A feasible result is not operational authorization or flight qualification.",
        ],
    }
    return SpacecraftPowerResult(parsed, history_hash, tuple(samples), intervals, ordered_events, summary)


def problem_with_mission_schedule(
    problem: SpacecraftPowerProblem | Mapping[str, Any],
    schedule_dir: str | Path,
    *,
    activity_power_w: Mapping[str, float],
) -> SpacecraftPowerProblem:
    """Add loads from one verified exact mission schedule without changing the schedule."""

    parsed = problem if isinstance(problem, SpacecraftPowerProblem) else SpacecraftPowerProblem.from_mapping(problem)
    root = Path(schedule_dir).expanduser()
    if root.is_symlink():
        raise SpacecraftPowerError("Mission-schedule evidence directory must not be a symbolic link.")
    root = root.resolve()
    try:
        verified = verify_mission_scheduling_artifacts(root)
    except ValueError as exc:
        raise SpacecraftPowerError(f"Mission-schedule evidence did not verify: {exc}") from exc
    rows = verified.get("activities")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise SpacecraftPowerError(
            "Mission-schedule verification did not return authoritative activity records."
        )
    powers = {key: _finite(value, f"activity_power_w.{key}") for key, value in activity_power_w.items()}
    if set(powers) != {"observation", "downlink"} or any(value < 0.0 for value in powers.values()):
        raise SpacecraftPowerError("activity_power_w must define nonnegative observation and downlink loads.")
    additions = []
    source_hash = _valid_digest(verified["schedule_semantic_sha256"], "schedule_semantic_sha256")
    for row in rows:
        if row.get("asset_id") != parsed.asset_id:
            continue
        category = _required_text(row.get("kind"), "schedule kind").lower()
        if category not in powers:
            raise SpacecraftPowerError(f"Verified schedule contains unsupported activity kind {category!r}.")
        additions.append(
            PowerActivity(
                activity_id=f"schedule-{_required_text(row.get('opportunity_id'), 'opportunity_id')}",
                category=category,
                start_s=_finite(row.get("start_s"), "schedule start_s"),
                end_s=_finite(row.get("end_s"), "schedule end_s"),
                load_power_w=powers[category],
                source_product_sha256=source_hash,
            )
        )
    if not additions:
        raise SpacecraftPowerError(f"Verified schedule contains no selected activities for {parsed.asset_id!r}.")
    return SpacecraftPowerProblem.from_mapping(
        {**parsed.to_dict(), "activities": [asdict(item) for item in (*parsed.activities, *additions)]}
    )


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _csv_bytes(values: Sequence[Any], fields: Sequence[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for value in values:
        writer.writerow(asdict(value))
    return stream.getvalue().encode("utf-8")


def _receipt(path: Path, root: Path) -> dict[str, Any]:
    content = read_regular_file_nofollow(path, min_bytes=1, max_bytes=MAX_POWER_JSON_BYTES)
    return {"path": path.relative_to(root).as_posix(), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def write_spacecraft_power_artifacts(
    result: SpacecraftPowerResult,
    history: AnalysisHistory,
    output_dir: str | Path,
) -> SpacecraftPowerArtifacts:
    """Atomically write one exact, replayable spacecraft-power evidence directory."""

    history_payload = power_history_to_dict(history)
    supplied_history_hash = _digest(history_payload)
    if supplied_history_hash != result.history_semantic_sha256:
        raise SpacecraftPowerError("Artifact history does not match the assessed spacecraft-power result.")

    # A custom evaluator can supply states between retained samples that
    # the portable Hermite/SLERP history cannot reproduce. Preserve custom
    # in-memory assessments, but never promote such a result as replayable.
    if type(history) is not AnalysisHistory or history.evaluator_at_time is not None:
        replay = assess_spacecraft_power(result.problem, power_history_from_mapping(history_payload))
        if replay != result:
            raise SpacecraftPowerError("Custom history result cannot be replayed from retained samples.")

    destination_input = Path(output_dir).expanduser()
    if destination_input.is_symlink():
        raise SpacecraftPowerError("output_dir must not be a symbolic link.")
    destination = destination_input.resolve()
    if destination.exists():
        raise SpacecraftPowerError(f"output_dir must not already exist: {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent))
    try:
        files = {
            "normalized_problem.json": _json_bytes(result.problem.to_dict()),
            "normalized_history.json": _json_bytes(history_payload),
            "spacecraft_power_summary.json": _json_bytes(result.summary),
            "spacecraft_power_timeseries.csv": _csv_bytes(
                result.samples, tuple(PowerSample.__dataclass_fields__)
            ),
            "spacecraft_power_intervals.csv": _csv_bytes(
                result.intervals, tuple(PowerInterval.__dataclass_fields__)
            ),
            "spacecraft_power_events.csv": _csv_bytes(
                result.events, tuple(PowerEvent.__dataclass_fields__)
            ),
        }
        for name, content in files.items():
            (temporary / name).write_bytes(content)
        receipts = [_receipt(temporary / name, temporary) for name in sorted(files)]
        manifest = {
            "schema_version": SPACECRAFT_POWER_MANIFEST_SCHEMA,
            "analysis_id": result.problem.analysis_id,
            "asset_id": result.problem.asset_id,
            "status": result.summary["status"],
            "feasibility": result.summary["feasibility"],
            "problem_semantic_sha256": result.summary["problem_semantic_sha256"],
            "history_semantic_sha256": result.summary["history_semantic_sha256"],
            "result_semantic_sha256": result.summary["result_semantic_sha256"],
            "artifacts": receipts,
            "claim_limits": result.summary["claim_limits"],
        }
        (temporary / "spacecraft_power_manifest.json").write_bytes(_json_bytes(manifest))
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return SpacecraftPowerArtifacts(
        output_dir=destination,
        manifest_json=destination / "spacecraft_power_manifest.json",
        problem_json=destination / "normalized_problem.json",
        history_json=destination / "normalized_history.json",
        summary_json=destination / "spacecraft_power_summary.json",
        timeseries_csv=destination / "spacecraft_power_timeseries.csv",
        intervals_csv=destination / "spacecraft_power_intervals.csv",
        events_csv=destination / "spacecraft_power_events.csv",
    )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _read_json(path: Path, field: str) -> dict[str, Any]:
    try:
        content = read_regular_file_nofollow(path, min_bytes=1, max_bytes=MAX_POWER_JSON_BYTES)
        value = json.loads(content.decode("utf-8"), parse_constant=_reject_json_constant)
    except (SafeReadError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SpacecraftPowerError(f"Could not read {field}: {exc}") from exc
    if not isinstance(value, dict):
        raise SpacecraftPowerError(f"{field} must be a JSON object.")
    return value


def verify_spacecraft_power_artifacts(evidence_dir: str | Path) -> dict[str, Any]:
    """Verify receipts and authoritatively recompute one spacecraft-power result."""

    root_input = Path(evidence_dir).expanduser()
    if root_input.is_symlink():
        raise SpacecraftPowerError("Spacecraft-power evidence directory must not be a symbolic link.")
    root = root_input.resolve()
    if not root.is_dir():
        raise SpacecraftPowerError(f"Spacecraft-power evidence directory does not exist: {root}.")
    expected = {*_ARTIFACT_FILES, "spacecraft_power_manifest.json"}
    actual = {item.name for item in root.iterdir()}
    if actual != expected:
        raise SpacecraftPowerError("Spacecraft-power evidence contains an unexpected artifact set.")
    manifest = _read_json(root / "spacecraft_power_manifest.json", "spacecraft-power manifest")
    _exact_fields(
        manifest,
        {
            "schema_version",
            "analysis_id",
            "asset_id",
            "status",
            "feasibility",
            "problem_semantic_sha256",
            "history_semantic_sha256",
            "result_semantic_sha256",
            "artifacts",
            "claim_limits",
        },
        "spacecraft-power manifest",
    )
    if manifest.get("schema_version") != SPACECRAFT_POWER_MANIFEST_SCHEMA:
        raise SpacecraftPowerError("Spacecraft-power manifest has an unsupported schema version.")
    receipts = manifest.get("artifacts")
    if not isinstance(receipts, list) or len(receipts) != len(_ARTIFACT_FILES):
        raise SpacecraftPowerError("Spacecraft-power manifest has an invalid receipt set.")
    received: dict[str, str] = {}
    for receipt_value in receipts:
        receipt = _mapping(receipt_value, "artifact receipt")
        _exact_fields(receipt, {"path", "bytes", "sha256"}, "artifact receipt")
        name = _required_text(receipt["path"], "artifact receipt path")
        if name not in _ARTIFACT_FILES or name in received or Path(name).name != name:
            raise SpacecraftPowerError("Spacecraft-power manifest has an invalid artifact path.")
        path = root / name
        try:
            content = read_regular_file_nofollow(path, min_bytes=1, max_bytes=MAX_POWER_JSON_BYTES)
        except SafeReadError as exc:
            raise SpacecraftPowerError(f"Could not safely read retained artifact {name}: {exc}") from exc
        received[name] = hashlib.sha256(content).hexdigest()
        if type(receipt["bytes"]) is not int or len(content) != receipt["bytes"] or received[name] != receipt["sha256"]:
            raise SpacecraftPowerError(f"Artifact receipt mismatch for {name}.")
    if received.keys() != _ARTIFACT_FILES:
        raise SpacecraftPowerError("Spacecraft-power manifest does not bind the exact artifact set.")
    retained_problem = _read_json(root / "normalized_problem.json", "problem")
    problem = SpacecraftPowerProblem.from_mapping(retained_problem)
    if received["normalized_problem.json"] != hashlib.sha256(_json_bytes(problem.to_dict())).hexdigest():
        raise SpacecraftPowerError("Retained spacecraft-power problem is not canonically normalized.")
    retained_history = _read_json(root / "normalized_history.json", "history")
    history = power_history_from_mapping(retained_history)
    if received["normalized_history.json"] != hashlib.sha256(_json_bytes(power_history_to_dict(history))).hexdigest():
        raise SpacecraftPowerError("Retained spacecraft-power history is not canonically normalized.")
    result = assess_spacecraft_power(problem, history)
    # Python mapping comparison equates False with 0.0. Replay requires
    # the exact canonical bytes, including the JSON types of every metric.
    if received["spacecraft_power_summary.json"] != hashlib.sha256(_json_bytes(result.summary)).hexdigest():
        raise SpacecraftPowerError("Retained spacecraft-power summary differs from authoritative replay.")
    expected_csv = {
        "spacecraft_power_timeseries.csv": _csv_bytes(
            result.samples, tuple(PowerSample.__dataclass_fields__)
        ),
        "spacecraft_power_intervals.csv": _csv_bytes(
            result.intervals, tuple(PowerInterval.__dataclass_fields__)
        ),
        "spacecraft_power_events.csv": _csv_bytes(
            result.events, tuple(PowerEvent.__dataclass_fields__)
        ),
    }
    for name, expected_content in expected_csv.items():
        if received[name] != hashlib.sha256(expected_content).hexdigest():
            raise SpacecraftPowerError(f"Retained {name} differs from authoritative replay.")
    for field in (
        "analysis_id",
        "asset_id",
        "status",
        "feasibility",
        "problem_semantic_sha256",
        "history_semantic_sha256",
        "result_semantic_sha256",
        "claim_limits",
    ):
        if manifest.get(field) != result.summary.get(field):
            raise SpacecraftPowerError(f"Spacecraft-power manifest field {field!r} differs from replay.")
    return {
        "schema_version": SPACECRAFT_POWER_EVIDENCE_SCHEMA,
        "status": "verified",
        "analysis_id": problem.analysis_id,
        "asset_id": problem.asset_id,
        "feasibility": result.summary["feasibility"],
        "problem_semantic_sha256": result.summary["problem_semantic_sha256"],
        "history_semantic_sha256": result.summary["history_semantic_sha256"],
        "result_semantic_sha256": result.summary["result_semantic_sha256"],
    }


__all__ = [
    "MAX_INTEGRATION_STEP_S",
    "MAX_POWER_ACTIVITIES",
    "MAX_POWER_DURATION_S",
    "MAX_POWER_JSON_BYTES",
    "MAX_POWER_SAMPLES",
    "SPACECRAFT_POWER_EVIDENCE_SCHEMA",
    "SPACECRAFT_POWER_HISTORY_SCHEMA",
    "SPACECRAFT_POWER_MANIFEST_SCHEMA",
    "SPACECRAFT_POWER_PROBLEM_SCHEMA",
    "BatteryConfig",
    "PowerActivity",
    "PowerEvent",
    "PowerInterval",
    "PowerSample",
    "SolarArrayConfig",
    "SpacecraftPowerArtifacts",
    "SpacecraftPowerError",
    "SpacecraftPowerProblem",
    "SpacecraftPowerResult",
    "assess_spacecraft_power",
    "power_history_from_mapping",
    "power_history_to_dict",
    "problem_with_mission_schedule",
    "validate_spacecraft_power_inputs",
    "verify_spacecraft_power_artifacts",
    "write_spacecraft_power_artifacts",
]
