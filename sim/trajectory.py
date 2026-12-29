"""Shared trajectory history values and interpolation semantics.

The numeric kernel and event contracts import no analysis or simulation code.
Only decoding a complete history resolves the historical AnalysisHistory class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

TRAJECTORY_HISTORY_SCHEMA = "oel.trajectory_history.v1"
LEGACY_POWER_HISTORY_SCHEMA = "oel.spacecraft_power_history.v1"


_STATE_COLUMNS = ("pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km", "vel_x_eci_km_s", "vel_y_eci_km_s", "vel_z_eci_km_s")
_DV_COLUMNS = ("dv_x_eci_m_s", "dv_y_eci_m_s", "dv_z_eci_m_s")
REVIEW_IMPULSE_COLUMNS = (
    "maneuver_id", "object_id", "sample_index", "time_s", "frame",
    *_DV_COLUMNS,
    *(f"pre_{key}" for key in _STATE_COLUMNS),
    *(f"post_{key}" for key in _STATE_COLUMNS),
)


def review_uses_ogp(config: Mapping[str, Any], object_id: str) -> bool:
    """Resolve the saved object's method before interpreting its attitude columns."""
    obj = (config.get("objects") or {}).get(object_id) or {}
    dynamics = (config.get("simulator") or {}).get("dynamics") or {}
    orbit = dynamics.get("orbit") or {}
    # Raw scenario mappings may still have whitespace around an empty override.
    override = str(obj.get("propagation_method") or "").strip()
    method = override or orbit.get("propagation_method") or "special"
    return str(method).strip().lower() == "general"


class TrajectoryHistoryError(ValueError):
    """Raised when a trajectory product cannot be interpreted safely."""


@dataclass(frozen=True)
class TrajectoryEvent:
    """A state discontinuity retained with one sampled trajectory.

    The saved state at ``sample_index`` is the post-event state. The pre-event
    state is retained explicitly so interpolation before the event never uses
    a future post-event velocity.
    """

    event_id: str
    object_id: str
    sample_index: int
    time_s: float
    kind: str
    frame: str
    pre_state_eci: tuple[float, float, float, float, float, float]
    post_state_eci: tuple[float, float, float, float, float, float]
    delta_v_eci_m_s: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("event_id", "object_id", "kind", "frame"):
            if not isinstance(getattr(self, name), str):
                raise TrajectoryHistoryError(f"trajectory event {name} must be a string")
            value = getattr(self, name).strip()
            if not value:
                raise TrajectoryHistoryError(f"trajectory event {name} must be non-empty")
            object.__setattr__(self, name, value)
        try:
            sample_index = int(self.sample_index)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrajectoryHistoryError("trajectory event sample_index must be a nonnegative integer") from exc
        if isinstance(self.sample_index, bool) or sample_index != self.sample_index or sample_index < 0:
            raise TrajectoryHistoryError("trajectory event sample_index must be a nonnegative integer")
        object.__setattr__(self, "sample_index", sample_index)
        try:
            time_s = float(self.time_s)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrajectoryHistoryError("trajectory event time_s must be finite") from exc
        if not math.isfinite(time_s):
            raise TrajectoryHistoryError("trajectory event time_s must be finite")
        object.__setattr__(self, "time_s", time_s)
        for name in ("pre_state_eci", "post_state_eci"):
            try:
                value = tuple(float(item) for item in getattr(self, name))
            except (TypeError, ValueError, OverflowError) as exc:
                raise TrajectoryHistoryError(f"trajectory event {name} must be six finite values") from exc
            if len(value) != 6 or not all(math.isfinite(item) for item in value):
                raise TrajectoryHistoryError(f"trajectory event {name} must be six finite values")
            object.__setattr__(self, name, value)
        if self.kind == "impulsive_maneuver" and self.delta_v_eci_m_s is None:
            raise TrajectoryHistoryError("An impulse requires delta_v_eci_m_s.")
        if self.delta_v_eci_m_s is not None:
            try:
                value = tuple(float(item) for item in self.delta_v_eci_m_s)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TrajectoryHistoryError("trajectory event delta_v_eci_m_s must be three finite values") from exc
            if len(value) != 3 or not all(math.isfinite(item) for item in value):
                raise TrajectoryHistoryError("trajectory event delta_v_eci_m_s must be three finite values")
            object.__setattr__(self, "delta_v_eci_m_s", value)
            pre_velocity = np.asarray(self.pre_state_eci[3:], dtype=float)
            post_velocity = np.asarray(self.post_state_eci[3:], dtype=float)
            expected_jump = np.asarray(value, dtype=float) / 1000.0
            if not np.allclose(post_velocity - pre_velocity, expected_jump, rtol=0.0, atol=1.0e-9):
                raise TrajectoryHistoryError(
                    "trajectory event velocity jump does not match delta_v_eci_m_s (km/s versus m/s)"
                )
            if self.kind == "impulsive_maneuver" and not np.allclose(
                self.pre_state_eci[:3], self.post_state_eci[:3], rtol=0.0, atol=1.0e-9
            ):
                raise TrajectoryHistoryError("impulsive maneuver position must be continuous across the event")

    @classmethod
    def from_run_row(cls, row: Mapping[str, Any]) -> TrajectoryEvent:
        """Decode a vector-valued run impulse or its SQLite component projection."""
        if "delta_v_eci_m_s" not in row:
            return cls.from_review_row(row)
        event = dict(row)
        event["event_id"] = event.pop("maneuver_id", None)
        event["kind"] = "impulsive_maneuver"
        return cls.from_mapping(event)

    @classmethod
    def from_review_row(cls, row: Mapping[str, Any] | Sequence[Any]) -> TrajectoryEvent:
        """Decode a named row or the exact REVIEW_IMPULSE_COLUMNS projection."""
        try:
            if not isinstance(row, Mapping):
                row = dict(zip(REVIEW_IMPULSE_COLUMNS, row, strict=True))
            return cls(
                event_id=row["maneuver_id"], object_id=row["object_id"],
                sample_index=row["sample_index"], time_s=row["time_s"],
                kind="impulsive_maneuver", frame=row["frame"],
                delta_v_eci_m_s=tuple(row[key] for key in _DV_COLUMNS),
                pre_state_eci=tuple(row[f"pre_{key}"] for key in _STATE_COLUMNS),
                post_state_eci=tuple(row[f"post_{key}"] for key in _STATE_COLUMNS),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TrajectoryHistoryError(f"Invalid review impulse: {exc}") from exc

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, field: str = "trajectory event") -> TrajectoryEvent:
        required = {
            "event_id",
            "object_id",
            "sample_index",
            "time_s",
            "kind",
            "frame",
            "pre_state_eci",
            "post_state_eci",
            "delta_v_eci_m_s",
        }
        if not isinstance(value, Mapping) or set(value) != required:
            raise TrajectoryHistoryError(f"{field} has an unsupported field set")
        try:
            return cls(
                event_id=value["event_id"],
                object_id=value["object_id"],
                sample_index=value["sample_index"],
                time_s=value["time_s"],
                kind=value["kind"],
                frame=value["frame"],
                pre_state_eci=tuple(value["pre_state_eci"]),
                post_state_eci=tuple(value["post_state_eci"]),
                delta_v_eci_m_s=(None if value["delta_v_eci_m_s"] is None else tuple(value["delta_v_eci_m_s"])),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrajectoryHistoryError(f"Invalid {field}: {exc}") from exc

    def to_mapping(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "object_id": self.object_id,
            "sample_index": self.sample_index,
            "time_s": self.time_s,
            "kind": self.kind,
            "frame": self.frame,
            "pre_state_eci": list(self.pre_state_eci),
            "post_state_eci": list(self.post_state_eci),
            "delta_v_eci_m_s": None if self.delta_v_eci_m_s is None else list(self.delta_v_eci_m_s),
        }


def hermite_state(
    left_position: Sequence[float],
    left_velocity: Sequence[float],
    right_position: Sequence[float],
    right_velocity: Sequence[float],
    duration_s: float,
    fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a cubic Hermite PV arc using continuous endpoint states."""
    dt = float(duration_s)
    u = float(fraction)
    if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(u) or not 0.0 <= u <= 1.0:
        raise TrajectoryHistoryError("Hermite interpolation requires a finite arc and fraction in [0, 1]")
    p0, v0, p1, v1 = (
        np.asarray(value, dtype=float) for value in (left_position, left_velocity, right_position, right_velocity)
    )
    if any(value.shape != (3,) or not np.all(np.isfinite(value)) for value in (p0, v0, p1, v1)):
        raise TrajectoryHistoryError("Hermite interpolation requires finite three-vector states")
    u2, u3 = u * u, u * u * u
    h00, h10, h01, h11 = 2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2
    position = h00 * p0 + h10 * dt * v0 + h01 * p1 + h11 * dt * v1
    # Separate products can round an exactly constant coordinate down by
    # an ulp, changing which of two equal closest approaches wins.
    for axis in range(3):
        if p0[axis] == p1[axis] and v0[axis] == v1[axis] == 0.0:
            position[axis] = p0[axis]
    dh00, dh10, dh01, dh11 = 6.0 * u2 - 6.0 * u, 3.0 * u2 - 4.0 * u + 1.0, -6.0 * u2 + 6.0 * u, 3.0 * u2 - 2.0 * u
    # Keep the position-derivative numerator grouped before dividing by dt.
    # This is the established conjunction kernel arithmetic and keeps the
    # Python/Rust vectorized paths bitwise-compatible for regression evidence.
    velocity = (dh00 * p0 + dh01 * p1) / dt + dh10 * v0 + dh11 * v1
    return position, velocity


def trajectory_history_to_mapping(history: Any, *, schema_version: str = TRAJECTORY_HISTORY_SCHEMA) -> dict[str, Any]:
    """Serialize an AnalysisHistory-compatible object without importing it."""
    if schema_version not in {TRAJECTORY_HISTORY_SCHEMA, LEGACY_POWER_HISTORY_SCHEMA}:
        raise TrajectoryHistoryError(f"Unsupported trajectory history schema {schema_version!r}")
    if history.frame != "eci":
        raise TrajectoryHistoryError("Trajectory export requires canonical ECI state vectors.")
    samples = []
    for index, time_s in enumerate(history.times_s):
        samples.append(
            {
                "time_s": float(time_s),
                "position_eci_km": [float(item) for item in history.position_eci_km[index]],
                "velocity_eci_km_s": [float(item) for item in history.velocity_eci_km_s[index]],
                "attitude_quat_bn": None
                if history.attitude_quat_bn is None
                else [float(item) for item in history.attitude_quat_bn[index]],
            }
        )
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "asset_id": history.object_id,
        "epoch_jd_utc": float(history.initial_jd_utc),
        "frame": "eci",
        "product_kind": history.product_kind,
        "state_provider_id": history.state_provider_id,
        "attitude_source_kind": history.attitude_source_kind,
        "attitude_provider_id": history.attitude_provider_id,
        "refinement_source": history.refinement_source,
        "samples": samples,
    }
    events = tuple(getattr(history, "events", ()) or ())
    if events:
        payload["events"] = [event.to_mapping() for event in events]
    for field in ("frame_model", "time_scale_model", "max_gap_s"):
        if getattr(history, field, None) is not None:
            payload[field] = getattr(history, field)
    return payload


def trajectory_history_from_mapping(
    value: Mapping[str, Any], *, error_type: type[Exception] = TrajectoryHistoryError
) -> Any:
    """Deserialize a trajectory history, preserving the legacy power contract."""
    if not isinstance(value, Mapping):
        raise error_type("trajectory history must be an object")
    required = {
        "schema_version",
        "asset_id",
        "epoch_jd_utc",
        "frame",
        "product_kind",
        "state_provider_id",
        "attitude_source_kind",
        "attitude_provider_id",
        "refinement_source",
        "samples",
    }
    if set(value) - required - {"events", "frame_model", "time_scale_model", "max_gap_s"} or not required <= set(value):
        raise error_type("trajectory history has an unsupported field set")
    if value["schema_version"] not in {TRAJECTORY_HISTORY_SCHEMA, LEGACY_POWER_HISTORY_SCHEMA}:
        raise error_type(f"Unsupported trajectory history schema {value['schema_version']!r}")
    for field in (
        "asset_id",
        "frame",
        "product_kind",
        "state_provider_id",
        "attitude_source_kind",
        "attitude_provider_id",
        "refinement_source",
        "frame_model",
        "time_scale_model",
    ):
        if field not in value or (field == "attitude_provider_id" and value[field] is None):
            continue
        if not isinstance(value[field], str) or not value[field].strip():
            raise error_type(f"history.{field} must be a non-empty string.")
    if isinstance(value["epoch_jd_utc"], bool):
        raise error_type("history.epoch_jd_utc must be a finite number.")
    if not isinstance(value.get("events", []), list):
        raise error_type("history.events must be an array.")
    samples = value["samples"]
    if not isinstance(samples, list) or len(samples) < 1:
        raise error_type("trajectory history samples must be a non-empty array")
    times, positions, velocities, attitudes = [], [], [], []
    attitude_present: bool | None = None
    for index, item in enumerate(samples):
        if not isinstance(item, Mapping) or set(item) != {
            "time_s",
            "position_eci_km",
            "velocity_eci_km_s",
            "attitude_quat_bn",
        }:
            raise error_type(f"samples[{index}] has an unsupported field set")
        try:
            if isinstance(item["time_s"], bool):
                raise ValueError("time_s must be a finite number")
            times.append(float(item["time_s"]))
            positions.append(tuple(item["position_eci_km"]))
            velocities.append(tuple(item["velocity_eci_km_s"]))
            present = item["attitude_quat_bn"] is not None
            if attitude_present is None:
                attitude_present = present
            elif present != attitude_present:
                raise ValueError("every history sample must use the same attitude presence")
            if present:
                attitudes.append(tuple(item["attitude_quat_bn"]))
        except (TypeError, ValueError, OverflowError) as exc:
            raise error_type(f"Invalid trajectory history sample {index}: {exc}") from exc
    try:
        events = tuple(
            TrajectoryEvent.from_mapping(item, field=f"events[{index}]")
            for index, item in enumerate(value.get("events", ()))
        )
        from sim.analysis.history_adapters import AnalysisHistory

        return AnalysisHistory(
            object_id=str(value["asset_id"]),
            product_kind=str(value["product_kind"]),
            state_provider_id=str(value["state_provider_id"]),
            frame=str(value["frame"]),
            initial_jd_utc=float(value["epoch_jd_utc"]),
            times_s=np.asarray(times, dtype=float),
            position_eci_km=np.asarray(positions, dtype=float),
            velocity_eci_km_s=np.asarray(velocities, dtype=float),
            attitude_quat_bn=np.asarray(attitudes, dtype=float) if attitude_present else None,
            attitude_source_kind=str(value["attitude_source_kind"]),
            attitude_provider_id=None if value["attitude_provider_id"] is None else str(value["attitude_provider_id"]),
            refinement_source=value["refinement_source"],
            events=events,
            frame_model=value.get("frame_model"),
            time_scale_model=value.get("time_scale_model"),
            max_gap_s=value.get("max_gap_s"),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise error_type(f"Invalid trajectory history: {exc}") from exc


__all__ = [
    "LEGACY_POWER_HISTORY_SCHEMA",
    "TRAJECTORY_HISTORY_SCHEMA",
    "TrajectoryEvent",
    "TrajectoryHistoryError",
    "hermite_state",
    "trajectory_history_from_mapping",
    "trajectory_history_to_mapping",
]
