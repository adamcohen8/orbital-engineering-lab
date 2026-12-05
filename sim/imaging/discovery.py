"""Conservative candidate discovery for completed-trajectory imaging.

Candidate discovery is a post-processing optimization.  It is allowed to
return false positives, but it must never discard a point that the scientific
imaging evaluator could qualify.  When a payload, pointing source, or frame
history cannot support a proven bound, the corresponding acquisition falls
back to a world bound and the evaluator remains authoritative.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.environment import EARTH_ROT_RATE_RAD_S
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.utils.geodesy import WGS84_B_KM, WGS84_F, ecef_to_geodetic_deg_km

try:
    from .geometry import ImagingPointing
except ImportError:  # pragma: no cover - allows source inspection without imaging extras
    ImagingPointing = Any  # type: ignore[misc,assignment]


DISCOVERY_CONTRACT = "oel.imaging-candidate-discovery.v1"
_EPS = 1.0e-12
# A geodetic normal and a geocentric direction differ by no more than this
# analytic flattening bound for WGS84.  We apply it to both the observer
# nadir direction and the surface center coordinate.  It is intentionally
# derived from the ellipsoid flattening instead of a tuned empirical margin.
_WGS84_DIRECTION_MARGIN_RAD = 4.0 * WGS84_F / (1.0 - WGS84_F)
_EARTH_ROTATION_RATE_RAD_S = EARTH_ROT_RATE_RAD_S


class DiscoveryInputError(ValueError):
    """Raised when a discovery request is malformed."""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise DiscoveryInputError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiscoveryInputError(f"{name} must be finite.") from exc
    if not np.isfinite(result):
        raise DiscoveryInputError(f"{name} must be finite.")
    return result


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DiscoveryInputError(f"{name} must be a mapping.")
    return value


def _nested_number(values: Sequence[Mapping[str, Any]], names: Sequence[str]) -> float | None:
    """Find a finite numeric setting in an acquisition and its payload maps."""

    for value in values:
        for name in names:
            if name in value and value[name] is not None:
                return _finite(value[name], name)
    return None


def _angle_radians(values: Sequence[Mapping[str, Any]], names: Sequence[str], degree_names: Sequence[str] = ()) -> float | None:
    value = _nested_number(values, names)
    if value is not None:
        return value
    degree = _nested_number(values, degree_names)
    return None if degree is None else math.radians(degree)


def _acquisition_maps(acquisition: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    maps: list[Mapping[str, Any]] = [acquisition]
    for key in ("payload", "sensor", "pattern", "fov", "mode"):
        value = acquisition.get(key)
        if isinstance(value, Mapping):
            maps.append(value)
    return tuple(maps)


def _acquisition_id(acquisition: Mapping[str, Any], index: int) -> str:
    value = acquisition.get("acquisition_id", acquisition.get("collection_id", acquisition.get("id")))
    if value is None:
        value = f"acquisition_{index:04d}"
    text = str(value).strip()
    if not text:
        raise DiscoveryInputError(f"acquisitions[{index}] has an empty ID.")
    return text


def _time_interval(acquisition: Mapping[str, Any], index: int, history: Any) -> tuple[str, float, float]:
    identifier = _acquisition_id(acquisition, index)
    try:
        start = _finite(acquisition["start_s"], f"acquisitions[{index}].start_s")
        end = _finite(acquisition["end_s"], f"acquisitions[{index}].end_s")
    except KeyError as exc:
        raise DiscoveryInputError(f"acquisitions[{index}] requires start_s and end_s.") from exc
    if end <= start:
        raise DiscoveryInputError(f"acquisition {identifier!r} must have positive duration.")
    return identifier, start, end


def _look_radius_rad(acquisition: Mapping[str, Any], observer_radius_km: float) -> float | None:
    """Return a conservative Earth central-angle bound for a look.

    The WGS84 minor radius is used in the spherical construction.  A missing
    outer look/FOV limit is intentionally unsupported and causes world
    fallback, which preserves recall.  The separately-derived WGS84
    geodetic/geocentric direction margin is applied by ``_bound_one`` after
    the trajectory-motion bound is known.
    """

    values = _acquisition_maps(acquisition)
    max_off = _angle_radians(
        values,
        ("maximum_off_nadir_rad", "max_off_nadir_rad", "outer_off_nadir_rad"),
        ("maximum_off_nadir_deg", "max_off_nadir_deg", "outer_off_nadir_deg"),
    )
    if max_off is None:
        return None
    if max_off < 0.0 or max_off >= 0.5 * math.pi:
        return None
    if not np.isfinite(observer_radius_km) or observer_radius_km <= WGS84_B_KM:
        return None
    # A declared field of view can expand the admissible target angle.  The
    # max-off-nadir gate alone is already sufficient for SAR mode records.
    fov = _angle_radians(
        values,
        (
            "half_angle_rad", "fov_half_angle_rad", "horizontal_half_angle_rad",
            "vertical_half_angle_rad", "cross_track_half_angle_rad", "along_track_half_angle_rad",
        ),
        (
            "half_angle_deg", "fov_half_angle_deg", "horizontal_half_angle_deg",
            "vertical_half_angle_deg", "cross_track_half_angle_deg", "along_track_half_angle_deg",
        ),
    )
    if fov is None:
        fov = 0.0
    if fov < 0.0 or max_off + fov >= 0.5 * math.pi:
        return None
    ratio = observer_radius_km / WGS84_B_KM
    ray_angle = max_off + fov
    horizon = math.acos(min(1.0, WGS84_B_KM / observer_radius_km))
    argument = ratio * math.sin(ray_angle)
    if argument >= 1.0:
        central = horizon
    else:
        central = math.asin(max(-1.0, min(1.0, argument))) - ray_angle
        central = max(0.0, central)
    return min(math.pi, central)


def _explicit_track_rate(acquisition: Mapping[str, Any]) -> float | None:
    values = _acquisition_maps(acquisition)
    return _angle_radians(
        values,
        (
            "maximum_ground_track_rate_rad_s", "max_ground_track_rate_rad_s",
            "maximum_track_rate_rad_s", "max_ground_track_rate_rad_per_s",
        ),
        (
            "maximum_ground_track_rate_deg_s", "max_ground_track_rate_deg_s",
            "maximum_track_rate_deg_s", "maximum_ground_track_rate_deg_per_s",
        ),
    )


def _hermite_motion_bound(
    history: Any,
    frame_context: FrameContext,
    start_s: float,
    end_s: float,
    acquisition: Mapping[str, Any],
) -> tuple[float, float] | None:
    """Bound angular motion and radius for OEL's retained Hermite history.

    ``AnalysisHistory.state_at`` uses cubic Hermite position interpolation.
    For each source segment the derivative is a quadratic.  The sum of the
    norms of its three polynomial coefficients is therefore a rigorous upper
    bound over the segment.  The WGS84 radius lower bound uses the exact
    nonnegative Hermite position basis and the 4/27 maximum of each velocity
    basis coefficient; this avoids assuming that a sparse endpoint chord is
    the trajectory.  Simple GMST adds the exact Earth rotation rate.  The
    return value is ``(ground_track_rate_rad_s, maximum_observer_radius_km)``.

    A custom evaluator or an unrecognized refinement source is not certified
    here.  The caller must use the whole-Earth fallback in that case.
    """

    explicit = _explicit_track_rate(acquisition)
    if getattr(history, "evaluator_at_time", None) is not None:
        return None
    if str(getattr(history, "refinement_source", "")).strip() not in {"history_hermite_slerp", ""}:
        return None
    positions = np.asarray(history.position_eci_km, dtype=float)
    velocities = np.asarray(history.velocity_eci_km_s, dtype=float)
    times = np.asarray(history.times_s, dtype=float).reshape(-1)
    if times.size < 2 or positions.shape != (times.size, 3) or velocities.shape != positions.shape:
        return None
    if np.any(~np.isfinite(positions)) or np.any(~np.isfinite(velocities)):
        return None
    maximum_gap = _nested_number(_acquisition_maps(acquisition), ("maximum_sample_gap_s", "max_sample_gap_s"))
    inertial_rate_bound = 0.0
    maximum_radius = 0.0
    has_segment = False
    for index, (left, right) in enumerate(zip(times[:-1], times[1:])):
        if right < start_s or left > end_s:
            continue
        has_segment = True
        dt = float(right - left)
        if dt <= 0.0 or (maximum_gap is not None and dt > maximum_gap):
            return None
        p0, p1 = positions[index], positions[index + 1]
        v0, v1 = velocities[index], velocities[index + 1]
        # p'(u) = q0 + q1*u + q2*u^2 for the exact Hermite interpolant.
        q0 = v0
        q1 = -6.0 * p0 / dt - 4.0 * v0 + 6.0 * p1 / dt - 2.0 * v1
        q2 = 6.0 * p0 / dt + 3.0 * v0 - 6.0 * p1 / dt + 3.0 * v1
        speed_bound = float(np.linalg.norm(q0) + np.linalg.norm(q1) + np.linalg.norm(q2))
        if not np.isfinite(speed_bound):
            return None
        # h00/h01 are nonnegative and sum to one.  Thus the position part
        # has squared norm >= min(||p0||,||p1||)^2 - ||p1-p0||^2/4.
        endpoint_radius = np.linalg.norm(np.asarray((p0, p1), dtype=float), axis=1)
        chord = float(np.linalg.norm(p1 - p0))
        convex_lower_sq = float(np.min(endpoint_radius) ** 2 - 0.25 * chord**2)
        if convex_lower_sq <= 0.0:
            return None
        velocity_excursion = (4.0 / 27.0) * dt * float(np.linalg.norm(v0) + np.linalg.norm(v1))
        lower_radius = math.sqrt(convex_lower_sq) - velocity_excursion
        upper_radius = float(np.max(endpoint_radius)) + velocity_excursion
        if not np.isfinite(lower_radius) or not np.isfinite(upper_radius) or lower_radius <= WGS84_B_KM:
            return None
        maximum_radius = max(maximum_radius, upper_radius)
        inertial_rate_bound = max(inertial_rate_bound, speed_bound / lower_radius)
    if not has_segment or maximum_radius <= WGS84_B_KM:
        return None
    # The checked-in simple-GMST transform has a known constant angular rate.
    # EOP/custom transforms may have additional time-varying rotations, so an
    # acquisition declaration alone is not accepted as a proof for those
    # frames; they take the whole-Earth fallback instead.
    if str(frame_context.model).strip().lower() != "simple_gmst":
        return None
    rate = inertial_rate_bound + _EARTH_ROTATION_RATE_RAD_S
    if explicit is not None:
        if explicit < 0.0:
            return None
        # Preserve recall even if an optional declaration is smaller than the
        # derivative bound established from the retained trajectory.
        rate = max(rate, explicit)
    if not np.isfinite(rate) or rate < 0.0:
        return None
    return float(rate), float(maximum_radius)


def _pointing_supported(pointing: Any) -> bool:
    if pointing is None:
        return True
    if isinstance(pointing, Mapping):
        mode = str(pointing.get("mode", pointing.get("kind", "nadir"))).strip().lower().replace("-", "_")
    else:
        mode = str(getattr(pointing, "mode", "nadir")).strip().lower().replace("-", "_")
    return mode in {"nadir", "nadir_fixed", "fixed_off_nadir", "declared_fixed_off_nadir"}


def _history_samples(history: Any, start_s: float, end_s: float, max_samples: int) -> tuple[np.ndarray, bool]:
    try:
        source_times = np.asarray(history.times_s, dtype=float).reshape(-1)
        source_start, source_end = float(source_times[0]), float(source_times[-1])
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise DiscoveryInputError("History does not expose a finite times_s sequence.") from exc
    if source_times.size < 2 or np.any(~np.isfinite(source_times)) or np.any(np.diff(source_times) <= 0.0):
        raise DiscoveryInputError("History times must be finite and strictly increasing.")
    if start_s < source_start - _EPS or end_s > source_end + _EPS:
        return np.empty(0), False
    selected = source_times[(source_times >= start_s - _EPS) & (source_times <= end_s + _EPS)]
    values = np.unique(np.concatenate((selected, np.array([start_s, end_s], dtype=float))))
    if values.size > max_samples:
        # Downsampling would invalidate a conservative guarantee around a
        # sharply turning footprint. The caller receives a world fallback.
        return np.empty(0), False
    return values, True


@dataclass(frozen=True)
class CollectionBound:
    collection_id: str
    start_s: float
    end_s: float
    center_latitude_deg: np.ndarray
    center_longitude_deg: np.ndarray
    radius_deg: np.ndarray
    world_fallback: bool
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        lat = np.asarray(self.center_latitude_deg, dtype=float).reshape(-1)
        lon = np.asarray(self.center_longitude_deg, dtype=float).reshape(-1)
        radius = np.asarray(self.radius_deg, dtype=float).reshape(-1)
        if lat.size != lon.size or lat.size != radius.size:
            raise DiscoveryInputError("Collection bound center and radius arrays must have equal length.")
        if not self.world_fallback and lat.size == 0:
            raise DiscoveryInputError("A bounded collection requires at least one center sample.")
        if np.any(~np.isfinite(lat)) or np.any(~np.isfinite(lon)) or np.any(~np.isfinite(radius)):
            raise DiscoveryInputError("Collection bound arrays must be finite.")
        if np.any(np.abs(lat) > 90.0) or np.any(np.abs(lon) > 180.0) or np.any(radius < 0.0):
            raise DiscoveryInputError("Collection bound coordinates or radii are invalid.")
        if float(self.end_s) <= float(self.start_s):
            raise DiscoveryInputError("Collection bound end_s must exceed start_s.")
        object.__setattr__(self, "center_latitude_deg", lat)
        object.__setattr__(self, "center_longitude_deg", ((lon + 180.0) % 360.0) - 180.0)
        object.__setattr__(self, "radius_deg", radius)
        object.__setattr__(self, "collection_id", str(self.collection_id))

    @property
    def sample_count(self) -> int:
        return int(self.center_latitude_deg.size)

    def contains(self, latitude_deg: float, longitude_deg: float) -> bool:
        if self.world_fallback:
            return True
        latitude = _finite(latitude_deg, "latitude_deg")
        longitude = _finite(longitude_deg, "longitude_deg")
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise DiscoveryInputError("Query point is outside WGS84 coordinate bounds.")
        lat0 = np.deg2rad(self.center_latitude_deg)
        lon0 = np.deg2rad(self.center_longitude_deg)
        lat = math.radians(latitude)
        lon = math.radians(longitude)
        hav = np.sin((lat0 - lat) / 2.0) ** 2 + np.cos(lat0) * math.cos(lat) * np.sin((lon0 - lon) / 2.0) ** 2
        distance_deg = np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))
        return bool(np.any(distance_deg <= self.radius_deg + 1.0e-10))

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_id": self.collection_id, "start_s": float(self.start_s), "end_s": float(self.end_s),
            "sample_count": self.sample_count, "world_fallback": bool(self.world_fallback),
            "fallback_reason": self.fallback_reason,
            "center_latitude_deg": self.center_latitude_deg.tolist(),
            "center_longitude_deg": self.center_longitude_deg.tolist(),
            "radius_deg": self.radius_deg.tolist(),
        }


@dataclass(frozen=True)
class CollectionIndex:
    bounds: tuple[CollectionBound, ...]
    provenance: Mapping[str, Any]

    @property
    def world_fallback(self) -> bool:
        return any(item.world_fallback for item in self.bounds)

    def pick_ids(
        self,
        latitude_deg: float,
        longitude_deg: float,
        *,
        at_time_s: float | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> tuple[str, ...]:
        if at_time_s is not None and (start_s is not None or end_s is not None):
            raise DiscoveryInputError("at_time_s cannot be combined with start_s/end_s.")
        if start_s is not None and end_s is not None and _finite(end_s, "end_s") <= _finite(start_s, "start_s"):
            raise DiscoveryInputError("end_s must exceed start_s.")
        result = []
        for item in self.bounds:
            if at_time_s is not None:
                time = _finite(at_time_s, "at_time_s")
                if not item.start_s <= time < item.end_s:
                    continue
            elif start_s is not None or end_s is not None:
                query_start = -math.inf if start_s is None else _finite(start_s, "start_s")
                query_end = math.inf if end_s is None else _finite(end_s, "end_s")
                if item.end_s <= query_start or item.start_s >= query_end:
                    continue
            if item.contains(latitude_deg, longitude_deg):
                result.append(item.collection_id)
        return tuple(result)

    def to_dict(self) -> dict[str, Any]:
        return {"contract": DISCOVERY_CONTRACT, "provenance": dict(self.provenance), "bounds": [item.to_dict() for item in self.bounds]}


def _world_bound(identifier: str, start_s: float, end_s: float, reason: str) -> CollectionBound:
    return CollectionBound(identifier, start_s, end_s, np.empty(0), np.empty(0), np.empty(0), True, reason)


def _bound_one(history: Any, frame_context: FrameContext, acquisition: Mapping[str, Any], index: int, *, pointing: Any, max_samples: int) -> CollectionBound:
    identifier, start, end = _time_interval(acquisition, index, history)
    effective_pointing = acquisition.get("pointing", pointing)
    if not _pointing_supported(effective_pointing):
        return _world_bound(identifier, start, end, "pointing_source_not_proven_for_bound")
    try:
        times, supported = _history_samples(history, start, end, max_samples)
        if not supported:
            return _world_bound(identifier, start, end, "history_interval_or_sample_bound_unsupported")
        motion = _hermite_motion_bound(history, frame_context, start, end, acquisition)
        if motion is None:
            return _world_bound(identifier, start, end, "trajectory_motion_bound_unsupported")
        track_rate_rad_s, maximum_observer_radius_km = motion
        maximum_gap_s = float(np.max(np.diff(times)))
        # The same conservative outer look radius is used at every retained
        # center.  It is evaluated at a certified upper bound on observer
        # radius, so an altitude excursion between sparse samples cannot
        # enlarge the footprint beyond the stored cap.
        footprint_radius = _look_radius_rad(acquisition, maximum_observer_radius_km)
        if footprint_radius is None:
            return _world_bound(identifier, start, end, "missing_or_unsupported_outer_look_bound")
        total_radius = min(
            math.pi,
            footprint_radius
            + _WGS84_DIRECTION_MARGIN_RAD
            + track_rate_rad_s * maximum_gap_s,
        )
        centers_lat, centers_lon, radii = [], [], []
        for time in times:
            state = history.state_at(float(time))
            observer_eci = np.asarray(state.position_eci_km, dtype=float).reshape(3)
            observer_ecef = eci_to_ecef_rotation_context(float(time), frame_context) @ observer_eci
            latitude, longitude, _altitude = ecef_to_geodetic_deg_km(observer_ecef)
            centers_lat.append(latitude)
            centers_lon.append(longitude)
            radii.append(math.degrees(total_radius))
        return CollectionBound(identifier, start, end, np.asarray(centers_lat), np.asarray(centers_lon), np.asarray(radii), False)
    except Exception as exc:
        # Discovery is an optimization. Source or frame errors cannot be
        # converted into scientific evidence, so preserve recall by searching
        # the entire Earth and retain the diagnostic reason.
        return _world_bound(identifier, start, end, f"bound_evaluation_failed:{type(exc).__name__}")


def collection_index(
    history: Any,
    frame_context: FrameContext,
    acquisitions: Iterable[Mapping[str, Any]],
    *,
    pointing: Any = None,
    max_samples_per_acquisition: int = 100_000,
) -> CollectionIndex:
    """Build a conservative collection filter over a completed trajectory.

    ``pick_ids`` returns a superset of IDs that a complete point evaluator may
    qualify.  The evaluator must still run for each returned ID.  Unsupported
    payload or trajectory evidence causes only that acquisition to become a
    world fallback, preserving exhaustive-search parity.
    """

    if isinstance(acquisitions, (str, bytes)):
        raise DiscoveryInputError("acquisitions must be a sequence of mappings.")
    max_samples = int(max_samples_per_acquisition)
    if max_samples < 2:
        raise DiscoveryInputError("max_samples_per_acquisition must be at least 2.")
    if not isinstance(frame_context, FrameContext):
        raise DiscoveryInputError("frame_context must be a FrameContext.")
    rows = []
    for index, acquisition in enumerate(acquisitions):
        rows.append(_bound_one(history, frame_context, _mapping(acquisition, f"acquisitions[{index}]"), index, pointing=pointing, max_samples=max_samples))
    digest = hashlib.sha256(json.dumps([item.to_dict() for item in rows], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    provenance = {
        "contract": DISCOVERY_CONTRACT, "model_version": DISCOVERY_CONTRACT,
        "record_count": len(rows), "bounds_sha256": digest,
        "pointing_supported": _pointing_supported(pointing),
        "max_samples_per_acquisition": max_samples,
        "fallback_count": sum(item.world_fallback for item in rows),
        "certified_bound_count": sum(not item.world_fallback for item in rows),
        "bound_method": "wgs84_minor_radius_plus_analytic_flattening_margin_plus_hermite_motion_bound",
        "geodetic_direction_margin_rad": _WGS84_DIRECTION_MARGIN_RAD,
        "safe_for_pruning": True,
        "guarantee": "candidate_superset_of_evaluator_under_declared_history_and_look_bounds",
    }
    return CollectionIndex(tuple(rows), provenance)


__all__ = ["DISCOVERY_CONTRACT", "CollectionBound", "CollectionIndex", "DiscoveryInputError", "collection_index"]
