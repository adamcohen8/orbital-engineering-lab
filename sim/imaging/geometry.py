"""Shared WGS84 geometry for post-processed Earth-imaging products.

The imaging evaluators consume a completed :class:`AnalysisHistory`.  This
module intentionally contains no propagator and never invents samples between
history segments.  It supplies one convention for sensor pointing, target
geometry, signed squint, and continuous point-specific collection intervals so
EO and SAR products can share the same post-processing evidence.

Vectors use kilometres and seconds.  Quaternions are scalar-first and follow
OEL's ``q_body_from_eci`` convention.  A DCM named ``sensor_from_ecef`` maps
an ECEF vector into sensor coordinates.  Sensor ``+Z`` is the boresight,
``+X`` is cross-track, and ``+Y`` is along-track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from sim.analysis.history_adapters import _slerp
from sim.dynamics.orbit.frames import (
    FrameContext,
    eci_to_ecef_rotation_context,
    transform_state,
)
from sim.imaging.sar_ground_response import wgs84_geodetic_normal_ecef
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend
from sim.utils.geodesy import (
    WGS84_B_KM,
    ecef_to_geodetic_deg_km,
    geodetic_to_ecef_km,
)
from sim.utils.quaternion import quaternion_to_dcm_bn

if TYPE_CHECKING:
    from sim.analysis.history_adapters import AnalysisHistory, AnalysisState


IMAGING_GEOMETRY_MODEL = "oel.earth-imaging-geometry.v1"
_DAYSEC = 86400.0
_IDENTITY_3 = np.eye(3)
_IDENTITY_3.setflags(write=False)


@dataclass(frozen=True)
class InstrumentPointingReplay:
    """A bounded, time-varying sensor-to-body mounting replay.

    Quaternions use OEL's scalar-first ``q_body_from_sensor`` convention.  The
    replay is interpolated with the same shortest-arc SLERP used by retained
    spacecraft attitude, and it is never extrapolated beyond its declared
    epochs.  Its provider identity is carried into the point geometry result
    so a derived product can distinguish a gimbal replay from a fixed mount.
    """

    provider_id: str
    times_s: Sequence[float]
    quaternions_body_from_sensor: Sequence[Sequence[float]]
    maximum_interpolation_gap_s: float | None = None
    segments_s: Sequence[Sequence[float]] | None = None

    def __post_init__(self) -> None:
        provider = str(self.provider_id or "").strip()
        if not provider:
            raise ValueError("instrument replay provider_id must be non-empty.")
        times = np.asarray(self.times_s, dtype=float).reshape(-1)
        quaternions = np.asarray(self.quaternions_body_from_sensor, dtype=float)
        if times.size < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            raise ValueError("instrument replay times_s must contain at least two strictly increasing finite epochs.")
        if quaternions.shape != (times.size, 4) or np.any(~np.isfinite(quaternions)):
            raise ValueError("instrument replay quaternions must have shape (epochs, 4) and be finite.")
        norms = np.linalg.norm(quaternions, axis=1)
        if np.any(norms <= 0.0) or np.any(np.abs(norms - 1.0) > 1.0e-10):
            raise ValueError("instrument replay quaternions must be normalized within 1e-10.")
        maximum_gap = self.maximum_interpolation_gap_s
        if maximum_gap is not None:
            maximum_gap = _finite(maximum_gap, "instrument replay maximum_interpolation_gap_s")
            if maximum_gap <= 0.0:
                raise ValueError("instrument replay maximum_interpolation_gap_s must be positive.")
        if self.segments_s is None:
            segments = ((float(times[0]), float(times[-1])),)
        else:
            raw_segments = np.asarray(self.segments_s, dtype=float)
            if raw_segments.ndim != 2 or raw_segments.shape[1] != 2 or raw_segments.shape[0] == 0:
                raise ValueError("instrument replay segments_s must have shape (segments, 2).")
            if np.any(~np.isfinite(raw_segments)) or np.any(raw_segments[:, 1] <= raw_segments[:, 0]):
                raise ValueError("instrument replay segments_s must contain finite positive intervals.")
            if raw_segments[0, 0] < times[0] or raw_segments[-1, 1] > times[-1]:
                raise ValueError("instrument replay segments_s must lie within replay epoch bounds.")
            if raw_segments.shape[0] > 1 and np.any(raw_segments[1:, 0] < raw_segments[:-1, 1]):
                raise ValueError("instrument replay segments_s must be sorted and non-overlapping.")
            # Segment boundaries must be recorded epochs. This prevents a
            # declared boundary from silently borrowing an interpolation sample
            # from the unsupported side of the boundary.
            replay_times = set(float(item) for item in times)
            if any(float(boundary) not in replay_times for boundary in raw_segments.reshape(-1)):
                raise ValueError("instrument replay segment boundaries must match recorded times_s.")
            segments = tuple((float(row[0]), float(row[1])) for row in raw_segments)
        # Match the history adapter's sign-continuity convention without
        # changing the represented rotations.
        normalized = quaternions / norms[:, None]
        for index in range(1, normalized.shape[0]):
            if float(normalized[index - 1] @ normalized[index]) < 0.0:
                normalized[index] *= -1.0
        object.__setattr__(self, "provider_id", provider)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "quaternions_body_from_sensor", normalized)
        object.__setattr__(self, "maximum_interpolation_gap_s", maximum_gap)
        object.__setattr__(self, "segments_s", segments)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> InstrumentPointingReplay:
        if not isinstance(value, Mapping):
            raise ValueError("instrument replay must be a mapping.")
        allowed = {
            "provider_id", "times_s", "quaternions_body_from_sensor",
            "maximum_interpolation_gap_s", "segments_s",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"Unknown instrument replay fields: {unknown}")
        missing = sorted({"provider_id", "times_s", "quaternions_body_from_sensor"} - set(value))
        if missing:
            raise ValueError(f"Instrument replay requires fields: {missing}")
        return cls(
            value["provider_id"], value["times_s"], value["quaternions_body_from_sensor"],
            value.get("maximum_interpolation_gap_s"), value.get("segments_s"),
        )

    def _segment_for_time(self, time: float) -> tuple[float, float] | None:
        for start, end in self.segments_s:
            if start <= time <= end:
                return start, end
        return None

    def supports_interval(self, start_s: float, end_s: float) -> bool:
        """Return whether a closed exposure/aperture is covered by evidence."""
        start = _finite(start_s, "instrument replay interval start_s")
        end = _finite(end_s, "instrument replay interval end_s")
        if end <= start:
            raise ValueError("instrument replay interval end_s must exceed start_s.")
        segment = next(
            ((left, right) for left, right in self.segments_s
             if start >= left - 1.0e-12 and end <= right + 1.0e-12),
            None,
        )
        if segment is None:
            return False
        if self.maximum_interpolation_gap_s is None:
            return True
        # Only reject gaps that overlap the exposure. Compare each gap
        # against its own right and left epochs with the same strict bounds.
        unsupported = np.diff(self.times_s) > self.maximum_interpolation_gap_s + 1.0e-12
        unsupported &= self.times_s[1:] > start + 1.0e-12
        unsupported &= self.times_s[:-1] < end - 1.0e-12
        return not np.any(unsupported)

    def quaternion_at(self, time_s: float) -> np.ndarray:
        """Return the interpolated mount quaternion inside the replay bounds."""
        time = _finite(time_s, "instrument replay time_s")
        if time < float(self.times_s[0]) or time > float(self.times_s[-1]):
            raise ValueError(
                f"Instrument pointing replay {self.provider_id!r} has no evidence at time_s={time:g}."
            )
        if self._segment_for_time(time) is None:
            raise ValueError(
                f"Instrument pointing replay {self.provider_id!r} has no supported segment at time_s={time:g}."
            )
        index = int(np.searchsorted(self.times_s, time, side="right") - 1)
        index = min(max(index, 0), self.times_s.size - 1)
        if index == self.times_s.size - 1 or time == float(self.times_s[index]):
            return self.quaternions_body_from_sensor[index].copy()
        left_time = float(self.times_s[index])
        right_time = float(self.times_s[index + 1])
        segment = self._segment_for_time(time)
        if segment is None or left_time < segment[0] or right_time > segment[1]:
            raise ValueError(
                f"Instrument pointing replay {self.provider_id!r} crosses an unsupported segment at time_s={time:g}."
            )
        if self.maximum_interpolation_gap_s is not None and right_time - left_time > self.maximum_interpolation_gap_s + 1.0e-12:
            raise ValueError(
                f"Instrument pointing replay {self.provider_id!r} has an unsupported interpolation gap at time_s={time:g}."
            )
        fraction = (time - left_time) / (right_time - left_time)
        return _slerp(
            self.quaternions_body_from_sensor[index],
            self.quaternions_body_from_sensor[index + 1],
            fraction,
        )

    @property
    def bounds_s(self) -> tuple[float, float]:
        return float(self.times_s[0]), float(self.times_s[-1])


def _finite(value: float, field: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{field} must be finite.")
    return result


def _unit(vector: Sequence[float], field: str) -> np.ndarray:
    value = np.asarray(vector, dtype=float).reshape(-1)
    if value.size != 3 or np.any(~np.isfinite(value)):
        raise ValueError(f"{field} must contain three finite values.")
    norm = float(np.linalg.norm(value))
    if norm <= 0.0:
        raise ValueError(f"{field} must have nonzero magnitude.")
    return value / norm


def _proper_rotation(value: Sequence[Sequence[float]], field: str) -> np.ndarray:
    rotation = np.asarray(value, dtype=float)
    if rotation.shape != (3, 3) or np.any(~np.isfinite(rotation)):
        raise ValueError(f"{field} must be a finite 3x3 matrix.")
    if not np.all(np.abs(rotation @ rotation.T - _IDENTITY_3) <= 1.0e-10):
        raise ValueError(f"{field} must be orthonormal within 1e-10.")
    if float(np.linalg.det(rotation)) <= 0.0:
        raise ValueError(f"{field} must be a proper rotation.")
    return rotation


def _normal_ecef(point_ecef_km: np.ndarray) -> np.ndarray:
    """Return the geodetic up direction at an ECEF observer position.

    ``point_ecef_km`` is normally a spacecraft position, so it is not on the
    reference ellipsoid.  Evaluating the ellipsoid gradient directly at that
    off-surface position would make the apparent normal vary with altitude.
    Instead, recover the observer's WGS-84 geodetic latitude and longitude and
    use the same analytic normal as an :class:`EarthPoint`.  For the geodetic
    parameterization ``r(lat, lon, h)``, the derivative with respect to height
    is exactly ``[cos(lat) cos(lon), cos(lat) sin(lon), sin(lat)]``; the
    outward direction is therefore independent of height.
    """

    point = np.asarray(point_ecef_km, dtype=float).reshape(-1)
    if point.size != 3 or np.any(~np.isfinite(point)):
        raise ValueError("WGS84 observer position must contain three finite values.")
    try:
        latitude_deg, longitude_deg, _ = ecef_to_geodetic_deg_km(point)
        return wgs84_geodetic_normal_ecef(latitude_deg, longitude_deg)
    except (TypeError, ValueError, FloatingPointError) as exc:
        raise ValueError("WGS84 observer position does not define a geodetic normal.") from exc


@dataclass(frozen=True)
class EarthPoint:
    """A geodetic point in OEL's WGS84 ellipsoid-height model.

    Zero height is the ordinary global-coverage surface.  Nonzero height is
    retained for surveyed calibration targets such as corner reflectors.  The
    returned normal follows the declared geodetic latitude and longitude, and
    the caller should retain that height as part of geolocation provenance.
    """

    latitude_deg: float
    longitude_deg: float
    altitude_km: float = 0.0
    point_id: str | None = None

    def __post_init__(self) -> None:
        latitude = _finite(self.latitude_deg, "latitude_deg")
        longitude = _finite(self.longitude_deg, "longitude_deg")
        altitude = _finite(self.altitude_km, "altitude_km")
        if not -90.0 <= latitude <= 90.0:
            raise ValueError("latitude_deg must lie within [-90, 90].")
        if not -180.0 <= longitude <= 180.0:
            raise ValueError("longitude_deg must lie within [-180, 180].")
        if altitude < -WGS84_B_KM:
            raise ValueError("altitude_km places the point inside the WGS84 ellipsoid.")
        point_id = None if self.point_id is None else str(self.point_id).strip() or None
        object.__setattr__(self, "latitude_deg", latitude)
        object.__setattr__(self, "longitude_deg", longitude)
        object.__setattr__(self, "altitude_km", altitude)
        object.__setattr__(self, "point_id", point_id)

    @property
    def ecef_km(self) -> np.ndarray:
        return geodetic_to_ecef_km(self.latitude_deg, self.longitude_deg, self.altitude_km)

    @property
    def outward_normal_ecef(self) -> np.ndarray:
        # EarthPoint latitude/longitude are geodetic coordinates.  Reusing
        # the shared analytic source avoids treating those angles as
        # geocentric coordinates or applying ellipsoid scale factors twice.
        return wgs84_geodetic_normal_ecef(self.latitude_deg, self.longitude_deg)

    @classmethod
    def from_lat_lon(
        cls, latitude_deg: float, longitude_deg: float, *, point_id: str | None = None,
    ) -> EarthPoint:
        return cls(latitude_deg, longitude_deg, 0.0, point_id)


_POINTING_ALIASES = {
    "achieved": "attitude",
    "replay": "attitude",
    "attitude": "attitude",
    "nadir": "nadir",
    "nadir_fixed": "nadir",
    "fixed_off_nadir": "fixed_off_nadir",
    "declared_fixed_off_nadir": "fixed_off_nadir",
    "target_track": "target_track",
    "target_track_gimbal": "target_track",
    "spotlight_center": "spotlight_center",
    "spotlight_center_tracking": "spotlight_center",
}


@dataclass(frozen=True)
class ImagingPointing:
    """Pointing source used when evaluating one completed trajectory.

    ``attitude`` consumes the retained achieved or replay quaternion.  The
    ``nadir`` and ``fixed_off_nadir`` forms are analytic ideal reference
    pointing based on the local orbital frame.  ``target_track`` and
    ``spotlight_center`` are ideal target-track histories and require a target
    point.  The latter name is kept distinct in evidence so spotlight scenes
    can bind their center to the request.
    """

    mode: str = "attitude"
    fixed_off_nadir_rad: float = 0.0
    fixed_azimuth_rad: float = 0.0
    target: EarthPoint | None = None
    quat_body_from_sensor: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    attitude_source_kind: str | None = None
    instrument_replay: InstrumentPointingReplay | None = None

    def __post_init__(self) -> None:
        mode_key = str(self.mode or "").strip().lower().replace("-", "_")
        if mode_key not in _POINTING_ALIASES:
            raise ValueError(f"Unsupported imaging pointing mode {self.mode!r}.")
        mode = _POINTING_ALIASES[mode_key]
        off_nadir = _finite(self.fixed_off_nadir_rad, "fixed_off_nadir_rad")
        azimuth = _finite(self.fixed_azimuth_rad, "fixed_azimuth_rad")
        if mode != "fixed_off_nadir" and abs(off_nadir) > 1.0e-14:
            raise ValueError("fixed_off_nadir_rad is only valid for fixed_off_nadir pointing.")
        if mode == "fixed_off_nadir" and not 0.0 <= off_nadir < 0.5 * math.pi:
            raise ValueError("fixed_off_nadir_rad must lie within [0, pi/2).")
        if mode in {"target_track", "spotlight_center"} and self.target is None:
            raise ValueError(f"{mode} pointing requires a target EarthPoint.")
        if mode not in {"target_track", "spotlight_center"} and self.target is not None:
            raise ValueError(f"{mode} pointing must not declare a target EarthPoint.")
        quaternion = np.asarray(self.quat_body_from_sensor, dtype=float).reshape(-1)
        if quaternion.size != 4 or np.any(~np.isfinite(quaternion)):
            raise ValueError("quat_body_from_sensor must contain four finite values.")
        norm = float(np.linalg.norm(quaternion))
        if norm <= 0.0 or abs(norm - 1.0) > 1.0e-10:
            raise ValueError("quat_body_from_sensor must be normalized within 1e-10.")
        source = None if self.attitude_source_kind is None else str(self.attitude_source_kind).strip().lower()
        if source not in {None, "achieved", "replay", "analytic_ideal"}:
            raise ValueError("attitude_source_kind must be achieved, replay, analytic_ideal, or omitted.")
        replay = self.instrument_replay
        if replay is not None:
            if not isinstance(replay, InstrumentPointingReplay):
                raise ValueError("instrument_replay must be an InstrumentPointingReplay.")
            if mode != "attitude":
                raise ValueError("instrument_replay composes with retained spacecraft attitude only.")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "fixed_off_nadir_rad", off_nadir)
        object.__setattr__(self, "fixed_azimuth_rad", azimuth)
        object.__setattr__(self, "quat_body_from_sensor", tuple(float(item) for item in quaternion))
        object.__setattr__(self, "attitude_source_kind", source)
        object.__setattr__(self, "instrument_replay", replay)

    @classmethod
    def achieved(
        cls,
        *,
        quat_body_from_sensor: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        instrument_replay: InstrumentPointingReplay | None = None,
    ) -> ImagingPointing:
        return cls(
            mode="attitude",
            quat_body_from_sensor=tuple(quat_body_from_sensor),
            instrument_replay=instrument_replay,
        )

    @classmethod
    def instrument_replayed(cls, replay: InstrumentPointingReplay) -> ImagingPointing:
        return cls(mode="attitude", instrument_replay=replay)

    @classmethod
    def nadir(cls) -> ImagingPointing:
        return cls(mode="nadir")

    @classmethod
    def fixed_off_nadir(cls, off_nadir_rad: float, azimuth_rad: float = 0.0) -> ImagingPointing:
        return cls(mode="fixed_off_nadir", fixed_off_nadir_rad=off_nadir_rad, fixed_azimuth_rad=azimuth_rad)

    @classmethod
    def target_track(cls, target: EarthPoint) -> ImagingPointing:
        return cls(mode="target_track", target=target)

    @classmethod
    def spotlight_center(cls, target: EarthPoint) -> ImagingPointing:
        return cls(mode="spotlight_center", target=target)


@dataclass(frozen=True)
class PointingResult:
    time_s: float
    mode: str
    source_kind: str
    sensor_from_ecef: np.ndarray
    boresight_ecef: np.ndarray
    local_nadir_sensor_from_eci: np.ndarray
    local_nadir_sensor_from_ecef: np.ndarray
    earth_relative_velocity_ecef_km_s: np.ndarray
    gimbal_off_nadir_rad: float
    target_track_point_id: str | None
    instrument_replay_provider_id: str | None = None
    instrument_replay_bounds_s: tuple[float, float] | None = None


def _frame_with_boresight(
    boresight_eci: np.ndarray,
    reference_x_eci: np.ndarray,
    fallback_reference_eci: np.ndarray | None = None,
) -> np.ndarray:
    z_axis = _unit(boresight_eci, "boresight_eci")
    # The double cross projects the reference without subtracting nearly
    # parallel vectors, preserving orthogonality for grazing mount angles.
    normal = _cross3(z_axis, np.asarray(reference_x_eci, dtype=float))
    if float(np.linalg.norm(normal)) <= 1.0e-12:
        if fallback_reference_eci is None:
            raise ValueError("Reference axis is parallel to the declared boresight.")
        normal = _cross3(z_axis, np.asarray(fallback_reference_eci, dtype=float))
        if float(np.linalg.norm(normal)) <= 1.0e-12:
            raise ValueError("Both pointing reference axes are parallel to the declared boresight.")
    x_axis = _unit(_cross3(normal, z_axis), "pointing cross-track axis")
    y_axis = _unit(_cross3(z_axis, x_axis), "pointing along-track axis")
    # Rows map ECI vectors to sensor axes. x cross y equals z by construction.
    return np.vstack((x_axis, y_axis, z_axis))


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two validated three-vectors without axis dispatch."""
    return np.array((
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ))


def _separation_rad(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two nonzero directions, including near-parallel rays."""
    return math.atan2(np.linalg.norm(_cross3(a, b)), a @ b)


def _doppler_axis_ecef(velocity_ecef_km_s: Sequence[float]) -> np.ndarray:
    """Unit normal to the zero-Doppler plane for a stationary Earth target.

    Range rate depends on the full Earth-relative velocity. Its horizontal
    projection defines the local along-track bearing only.
    """
    return _unit(velocity_ecef_km_s, "Earth-relative velocity")


def _local_nadir_frame_sensor_from_ecef(
    position_ecef_km: Sequence[float], velocity_ecef_km_s: Sequence[float],
) -> np.ndarray:
    """Build the sensor-axis convention from Earth-relative ECEF motion."""

    position = np.asarray(position_ecef_km, dtype=float).reshape(3)
    velocity = np.asarray(velocity_ecef_km_s, dtype=float).reshape(3)
    z_axis = -_unit(position, "spacecraft ECEF position")
    along_track = velocity - float(velocity @ z_axis) * z_axis
    along_track = _unit(along_track, "Earth-relative along-track velocity")
    x_axis = _unit(_cross3(along_track, z_axis), "Earth-relative cross-track axis")
    y_axis = _unit(_cross3(z_axis, x_axis), "Earth-relative along-track axis")
    result = np.vstack((x_axis, y_axis, z_axis))
    if float(np.linalg.det(result)) <= 0.0:
        raise RuntimeError("Earth-relative local-nadir frame is not a proper rotation.")
    return result


def compute_pointing(
    history: AnalysisHistory,
    frame_context: FrameContext,
    time_s: float,
    pointing: ImagingPointing,
) -> PointingResult:
    """Evaluate one pointing convention against a retained trajectory sample."""

    state = history.state_at(float(time_s))
    position, velocity = _earth_relative_state(state, frame_context)
    return _pointing_from_state(history, frame_context, state, pointing, position, velocity)


def _earth_relative_state(state: AnalysisState, frame_context: FrameContext) -> tuple[np.ndarray, np.ndarray]:
    return transform_state(
        state.position_eci_km, state.velocity_eci_km_s, "eci", "ecef",
        t_s=state.time_s, context=frame_context,
    )


def _pointing_from_state(
    history: AnalysisHistory,
    frame_context: FrameContext,
    state: AnalysisState,
    pointing: ImagingPointing,
    position_ecef: np.ndarray,
    velocity_ecef: np.ndarray,
    *,
    observer_normal: np.ndarray | None = None,
    tracked_position: np.ndarray | None = None,
) -> PointingResult:
    time = float(state.time_s)
    rotation_eci_to_ecef = eci_to_ecef_rotation_context(time, frame_context)
    local_sensor_from_ecef = _local_nadir_frame_sensor_from_ecef(position_ecef, velocity_ecef)
    local_sensor_from_eci = local_sensor_from_ecef @ rotation_eci_to_ecef
    if pointing.mode == "attitude":
        if state.attitude_quat_bn is None:
            raise ValueError("Attitude pointing requires retained achieved or replay attitude evidence.")
        source_kind = str(history.attitude_source_kind).lower()
        if source_kind not in {"achieved", "replay"}:
            raise ValueError("Attitude pointing requires achieved or replay attitude evidence.")
        if pointing.attitude_source_kind is not None and pointing.attitude_source_kind != source_kind:
            raise ValueError("Requested attitude_source_kind does not match retained history evidence.")
        body_from_eci = quaternion_to_dcm_bn(state.attitude_quat_bn)
        mount_quaternion = (
            pointing.instrument_replay.quaternion_at(time)
            if pointing.instrument_replay is not None
            else np.asarray(pointing.quat_body_from_sensor, dtype=float)
        )
        body_from_sensor = quaternion_to_dcm_bn(mount_quaternion)
        sensor_from_eci = body_from_sensor.T @ body_from_eci
        boresight_eci = sensor_from_eci.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        if observer_normal is None:
            observer_normal = _normal_ecef(position_ecef)
        boresight_ecef = rotation_eci_to_ecef @ boresight_eci
        sensor_from_ecef = sensor_from_eci @ rotation_eci_to_ecef.T
        gimbal = _separation_rad(-observer_normal, boresight_ecef)
        target_id = None
    elif pointing.mode == "nadir":
        sensor_from_ecef = local_sensor_from_ecef
        boresight_ecef = sensor_from_ecef.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        gimbal = 0.0
        source_kind = "analytic_ideal"
        target_id = None
    elif pointing.mode == "fixed_off_nadir":
        local_boresight_sensor = np.array(
            [
                math.sin(pointing.fixed_off_nadir_rad) * math.cos(pointing.fixed_azimuth_rad),
                math.sin(pointing.fixed_off_nadir_rad) * math.sin(pointing.fixed_azimuth_rad),
                math.cos(pointing.fixed_off_nadir_rad),
            ],
            dtype=float,
        )
        boresight_ecef = local_sensor_from_ecef.T @ local_boresight_sensor
        sensor_from_ecef = _frame_with_boresight(
            boresight_ecef, local_sensor_from_ecef[0], local_sensor_from_ecef[1]
        )
        gimbal = pointing.fixed_off_nadir_rad
        source_kind = "analytic_ideal"
        target_id = None
    else:
        target_ecef = pointing.target.ecef_km if tracked_position is None else tracked_position
        boresight_ecef = _unit(target_ecef - position_ecef, "target-track line of sight")
        sensor_from_ecef = _frame_with_boresight(
            boresight_ecef, local_sensor_from_ecef[0], local_sensor_from_ecef[1]
        )
        if observer_normal is None:
            observer_normal = _normal_ecef(position_ecef)
        gimbal = _separation_rad(-observer_normal, boresight_ecef)
        source_kind = "analytic_ideal"
        target_id = pointing.target.point_id
    sensor_from_ecef = _proper_rotation(sensor_from_ecef, "sensor_from_ecef")
    return PointingResult(
        time_s=time,
        mode=pointing.mode,
        source_kind=source_kind,
        sensor_from_ecef=sensor_from_ecef,
        boresight_ecef=_unit(boresight_ecef, "boresight_ecef"),
        local_nadir_sensor_from_eci=local_sensor_from_eci,
        local_nadir_sensor_from_ecef=local_sensor_from_ecef,
        earth_relative_velocity_ecef_km_s=velocity_ecef,
        gimbal_off_nadir_rad=gimbal,
        target_track_point_id=target_id,
        instrument_replay_provider_id=(
            None if pointing.instrument_replay is None else pointing.instrument_replay.provider_id
        ),
        instrument_replay_bounds_s=(
            None if pointing.instrument_replay is None else pointing.instrument_replay.bounds_s
        ),
    )


@dataclass(frozen=True)
class PointGeometry:
    time_s: float
    point: EarthPoint
    observer_ecef_km: np.ndarray
    target_ecef_km: np.ndarray
    line_of_sight_ecef: np.ndarray
    range_km: float
    target_off_nadir_rad: float
    incidence_rad: float
    sensor_horizontal_rad: float
    sensor_vertical_rad: float
    sensor_off_axis_rad: float
    signed_squint_rad: float
    look_side: str
    visible: bool
    pointing: PointingResult

    @property
    def broadside_bearing_rad(self) -> float:
        """Cross/along bearing in the Earth-relative local-nadir frame.

        This is retained as a diagnostic for callers that need a map bearing;
        it is not the SAR squint angle.  SAR squint is the LOS departure from
        the zero-Doppler broadside plane and is exposed by
        :attr:`signed_squint_rad`.
        """

        local = self.pointing.local_nadir_sensor_from_ecef @ self.line_of_sight_ecef
        return float(np.arctan2(local[1], abs(local[0])))


def evaluate_point_geometry(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    time_s: float,
    pointing: ImagingPointing,
    *,
    horizon_tolerance_km: float = 1.0e-9,
    numeric_backend: str = DEFAULT_RUST,
) -> PointGeometry:
    """Evaluate one literal WGS84 point using the shared imaging conventions."""

    if not isinstance(point, EarthPoint):
        raise TypeError("point must be an EarthPoint.")
    tolerance = _finite(horizon_tolerance_km, "horizon_tolerance_km")
    if tolerance < 0.0:
        raise ValueError("horizon_tolerance_km must be nonnegative.")
    backend = normalize_numeric_backend(numeric_backend)
    state = history.state_at(float(time_s))
    time = float(state.time_s)
    observer, velocity_ecef = _earth_relative_state(state, frame_context)
    target = point.ecef_km
    delta_ecef = target - observer
    distance = float(np.linalg.norm(delta_ecef))
    if distance <= 0.0 or not np.isfinite(distance):
        raise ValueError("Observer and imaging point must have positive finite separation.")
    los_ecef = delta_ecef / distance
    normal = point.outward_normal_ecef
    observer_normal = _normal_ecef(observer)
    target_off_nadir = _separation_rad(los_ecef, -observer_normal)
    incidence = _separation_rad(normal, -los_ecef)
    result = _pointing_from_state(
        history, frame_context, state, pointing, observer, velocity_ecef,
        observer_normal=observer_normal, tracked_position=target if pointing.target is point else None,
    )
    if backend == "rust":
        # The native surface kernel is the authoritative range/horizon gate.
        # A nearly hemispherical cone keeps the pointing boresight out of the
        # visibility decision while still exercising the same validated Rust
        # target contract.  FOV/pointing gates remain the caller's policy.
        # ``surface_targets_ecef`` deliberately rejects nonzero-height
        # calibration targets at its Python policy boundary.  EarthPoint also
        # supports positive-height surveyed targets, however, and the Rust
        # numeric kernel itself computes the same range/horizon arithmetic for
        # those targets.  Keep that arithmetic native while retaining the
        # surface-only admission check for ordinary coverage points.
        if point.altitude_km > tolerance:
            from importlib import import_module

            native_function = getattr(
                import_module("oel_rust_orbit"), "coverage_surface_targets_ecef", None
            )
            if native_function is None:
                raise RuntimeError(
                    "Rust coverage surface kernel is unavailable; install a wheel "
                    "that includes coverage geometry"
                )
            native_values = native_function(
                observer.tolist(),
                target.tolist(),
                normal.tolist(),
                result.boresight_ecef.tolist(),
                math.nextafter(0.5 * math.pi, 0.0),
                None,
                0.0,
                tolerance,
            )
            distance = float(native_values[0][0])
            visible = bool(native_values[3][0])
        else:
            from sim.rust_coverage_backend import surface_targets_ecef

            native = surface_targets_ecef(
                observer,
                target[None, :],
                normal[None, :],
                result.boresight_ecef,
                math.nextafter(0.5 * math.pi, 0.0),
                None,
                angular_tolerance_rad=0.0,
                range_tolerance_km=tolerance,
            )
            distance = float(native.range_km[0])
            visible = bool(native.visible[0])
        los_ecef = delta_ecef / distance
    else:
        visible = bool(float(normal @ (observer - target)) > tolerance)
    target_sensor = result.sensor_from_ecef @ los_ecef
    horizontal = float(np.arctan2(target_sensor[0], target_sensor[2]))
    vertical = float(np.arctan2(target_sensor[1], target_sensor[2]))
    off_axis = float(np.arctan2(np.hypot(target_sensor[0], target_sensor[1]), target_sensor[2]))
    local_coordinates = result.local_nadir_sensor_from_ecef @ los_ecef
    cross_track = float(local_coordinates[0])
    sign_tolerance = 1.0e-12
    if abs(cross_track) <= sign_tolerance:
        look_side = "nadir"
    elif cross_track > 0.0:
        look_side = "left"
    else:
        look_side = "right"
    # Positive squint points ahead along the Earth-relative velocity.
    doppler_cosine = float(_doppler_axis_ecef(velocity_ecef) @ los_ecef)
    signed_squint = float(np.arcsin(np.clip(doppler_cosine, -1.0, 1.0)))
    return PointGeometry(
        time_s=time,
        point=point,
        observer_ecef_km=observer,
        target_ecef_km=target,
        line_of_sight_ecef=los_ecef,
        range_km=distance,
        target_off_nadir_rad=target_off_nadir,
        incidence_rad=incidence,
        sensor_horizontal_rad=horizontal,
        sensor_vertical_rad=vertical,
        sensor_off_axis_rad=off_axis,
        signed_squint_rad=signed_squint,
        look_side=look_side,
        visible=visible,
        pointing=result,
    )


@dataclass(frozen=True)
class CollectionInterval:
    """One continuous point-specific interval from a sampled history."""

    start_s: float
    end_s: float
    duration_s: float
    start_censored: bool
    end_censored: bool
    sample_count: int
    refinement_tolerance_s: float
    disposition: str = "observed"


def _bisect_transition(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    predicate: Callable[[PointGeometry], bool],
    left_s: float,
    right_s: float,
    *,
    left_value: bool,
    tolerance_s: float,
    numeric_backend: str = DEFAULT_RUST,
) -> float:
    """Refine a false/true or true/false transition and return true boundary."""

    left = float(left_s)
    right = float(right_s)
    left_is_true = bool(left_value)
    while right - left > tolerance_s:
        middle = 0.5 * (left + right)
        if not left < middle < right:
            break  # No representable epoch remains strictly inside the bracket.
        middle_is_true = bool(
            predicate(
                evaluate_point_geometry(
                    history, frame_context, point, middle, pointing,
                    numeric_backend=numeric_backend,
                )
            )
        )
        if middle_is_true == left_is_true:
            left = middle
        else:
            right = middle
    return left if left_is_true else right


def find_continuous_intervals(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    *,
    sample_times_s: Sequence[float] | None = None,
    predicate: Callable[[PointGeometry], bool] | None = None,
    minimum_duration_s: float = 0.0,
    transition_tolerance_s: float = 1.0e-3,
    maximum_sample_gap_s: float | None = None,
    discovery_cadence_s: float | None = None,
    time_bounds_s: tuple[float, float] | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> tuple[CollectionInterval, ...]:
    """Find continuous qualifying intervals for one literal Earth point.

    The supplied times are the evidence cadence. ``discovery_cadence_s`` can
    add bounded interior samples to every trusted history segment before
    transition refinement. Transitions are refined only inside adjacent samples
    with no declared gap. A run-boundary or requested-window boundary is
    censored because the retained history cannot establish its true entry or
    loss outside that boundary. Set ``maximum_sample_gap_s`` to split histories
    that contain a gap larger than the trusted interpolation span.
    """

    backend = normalize_numeric_backend(numeric_backend)
    predicate = predicate or (lambda geometry: geometry.visible)
    minimum_duration = _finite(minimum_duration_s, "minimum_duration_s")
    tolerance = _finite(transition_tolerance_s, "transition_tolerance_s")
    if minimum_duration < 0.0 or tolerance <= 0.0:
        raise ValueError("minimum_duration_s must be nonnegative and transition_tolerance_s positive.")
    maximum_gap = None if maximum_sample_gap_s is None else _finite(maximum_sample_gap_s, "maximum_sample_gap_s")
    if maximum_gap is not None and maximum_gap <= 0.0:
        raise ValueError("maximum_sample_gap_s must be positive when supplied.")
    cadence = None if discovery_cadence_s is None else _finite(discovery_cadence_s, "discovery_cadence_s")
    if cadence is not None and cadence <= 0.0:
        raise ValueError("discovery_cadence_s must be positive when supplied.")
    if time_bounds_s is None:
        requested_start, requested_end = float(history.times_s[0]), float(history.times_s[-1])
    else:
        if len(time_bounds_s) != 2:
            raise ValueError("time_bounds_s must contain start and end seconds.")
        requested_start = _finite(time_bounds_s[0], "time_bounds_s[0]")
        requested_end = _finite(time_bounds_s[1], "time_bounds_s[1]")
        if requested_end <= requested_start:
            raise ValueError("time_bounds_s end must exceed its start.")
        if requested_start < history.times_s[0] or requested_end > history.times_s[-1]:
            raise ValueError("time_bounds_s must lie inside the retained history.")
    if sample_times_s is None:
        base_times = np.asarray(history.times_s, dtype=float).copy()
    else:
        base_times = np.asarray(sample_times_s, dtype=float).reshape(-1)
        if base_times.size == 0 or np.any(~np.isfinite(base_times)) or np.any(np.diff(base_times) <= 0.0):
            raise ValueError("sample_times_s must be finite and strictly increasing.")
        if base_times[0] < history.times_s[0] or base_times[-1] > history.times_s[-1]:
            raise ValueError("sample_times_s must lie inside the retained history.")
    # Restrict the discovery source to the requested interval while retaining
    # each requested boundary as a sample.  The interval result marks such
    # boundaries censored because a point may have been valid immediately
    # before/after the post-processing window.
    base_times = base_times[(base_times >= requested_start) & (base_times <= requested_end)]
    boundaries = [requested_start, requested_end]
    discovery_base = np.unique(np.concatenate((base_times, np.asarray(boundaries, dtype=float))))
    if maximum_gap is not None:
        # Synthetic epochs cannot create support inside a missing trajectory
        # span, even if they are mutually closer than the maximum gap.
        retained = history.times_s
        right = np.searchsorted(retained, discovery_base)
        exact = retained[right] == discovery_base
        trusted = retained[right] - retained[np.maximum(right - 1, 0)] <= maximum_gap
        discovery_base = discovery_base[exact | trusted]
        if not discovery_base.size:
            return ()
    if cadence is None:
        times = discovery_base
    else:
        generated: list[np.ndarray] = []
        for left, right in zip(discovery_base[:-1], discovery_base[1:]):
            gap = float(right - left)
            if maximum_gap is not None and gap > maximum_gap:
                generated.append(np.array([left], dtype=float))
                continue
            count = max(1, int(math.ceil(gap / cadence)))
            generated.append(np.linspace(left, right, count + 1, dtype=float)[:-1])
        generated.append(np.array([discovery_base[-1]], dtype=float))
        times = np.unique(np.concatenate(generated))
    times = times[(times >= requested_start) & (times <= requested_end)]
    if times.size == 0:
        return tuple()
    geometries = [
        evaluate_point_geometry(
            history, frame_context, point, float(time), pointing,
            numeric_backend=backend,
        )
        for time in times
    ]
    values = np.asarray([bool(predicate(item)) for item in geometries], dtype=bool)
    intervals: list[CollectionInterval] = []
    index = 0
    while index < times.size:
        if not values[index]:
            index += 1
            continue
        start_index = index
        while index + 1 < times.size and values[index + 1] and (
            maximum_gap is None or float(times[index + 1] - times[index]) <= maximum_gap
        ):
            index += 1
        end_index = index
        start_censored = start_index == 0 or (
            maximum_gap is not None and float(times[start_index] - times[start_index - 1]) > maximum_gap
        )
        end_censored = end_index == times.size - 1 or (
            maximum_gap is not None and float(times[end_index + 1] - times[end_index]) > maximum_gap
        )
        if start_censored:
            start = float(times[start_index])
        else:
            start = _bisect_transition(
                history, frame_context, point, pointing, predicate,
                float(times[start_index - 1]), float(times[start_index]),
                left_value=False, tolerance_s=tolerance, numeric_backend=backend,
            )
        if end_censored:
            end = float(times[end_index])
        else:
            end = _bisect_transition(
                history, frame_context, point, pointing, predicate,
                float(times[end_index]), float(times[end_index + 1]),
                left_value=True, tolerance_s=tolerance, numeric_backend=backend,
            )
        duration = max(0.0, end - start)
        if duration >= minimum_duration:
            intervals.append(
                CollectionInterval(
                    start_s=start,
                    end_s=end,
                    duration_s=duration,
                    start_censored=start_censored,
                    end_censored=end_censored,
                    sample_count=end_index - start_index + 1,
                    refinement_tolerance_s=tolerance,
                    disposition="observed",
                )
            )
        index += 1
    return tuple(intervals)


__all__ = [
    "IMAGING_GEOMETRY_MODEL",
    "EarthPoint",
    "InstrumentPointingReplay",
    "ImagingPointing",
    "PointingResult",
    "PointGeometry",
    "CollectionInterval",
    "compute_pointing",
    "evaluate_point_geometry",
    "find_continuous_intervals",
]
