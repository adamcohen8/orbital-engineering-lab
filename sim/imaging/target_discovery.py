"""Conservative target-side discovery for independent imaging searches.

This module is deliberately smaller than a sensor evaluator.  It answers one
question that is safe to answer before an EO or SAR evaluator runs: can the
line from the spacecraft to an Earth target reach the target without entering
the WGS84 ellipsoid?  A negative answer is a proof of no opportunity at that
instant.  A positive answer only means that the ordinary FOV, illumination,
aperture, resolution, and link-budget evaluators still need to run.

The exact-epoch path is useful for large global grids.  Whole-run requests
remain exhaustive unless a caller supplies a separately certified interval
bound.  In particular, this module never bridges a retained-history gap.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.utils.geodesy import (
    WGS84_A_KM,
    WGS84_B_KM,
    WGS84_F,
    ecef_to_geodetic_deg_km,
    geodetic_to_ecef_km,
)

TARGET_DISCOVERY_CONTRACT = "oel.independent-target-discovery.v1"
_EPS = 1.0e-10
_DIRECTION_MARGIN_RAD = 4.0 * WGS84_F / (1.0 - WGS84_F)


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _point_ecef(point: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(point, Mapping):
        raise ValueError("target point must be a mapping.")
    latitude = _number(point.get("latitude_deg"), "point.latitude_deg")
    longitude = _number(point.get("longitude_deg"), "point.longitude_deg")
    altitude = _number(point.get("altitude_km", 0.0), "point.altitude_km")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("point.latitude_deg must be within [-90, 90].")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("point.longitude_deg must be within [-180, 180].")
    return np.asarray(geodetic_to_ecef_km(latitude, longitude, altitude), dtype=float)


def _point_altitude(point: Mapping[str, Any]) -> float:
    return _number(point.get("altitude_km", 0.0), "point.altitude_km")


def _point_key(point: Mapping[str, Any]) -> tuple[float, float, float]:
    return (
        round(_number(point.get("latitude_deg"), "point.latitude_deg"), 12),
        round(_number(point.get("longitude_deg"), "point.longitude_deg"), 12),
        round(_point_altitude(point), 12),
    )


def _ray_clear_of_ellipsoid(observer_ecef_km: np.ndarray, target_ecef_km: np.ndarray) -> bool:
    """Return whether the closed observer-target ray avoids the Earth interior.

    The quadratic is evaluated in normalized ellipsoid coordinates.  A target
    on the surface contributes the endpoint root at ``s=1``.  We only reject a
    target when the segment has a strict interior minimum, which makes the
    tangent case and floating-point surface round-off conservative.
    """

    observer = np.asarray(observer_ecef_km, dtype=float).reshape(3)
    target = np.asarray(target_ecef_km, dtype=float).reshape(3)
    if np.any(~np.isfinite(observer)) or np.any(~np.isfinite(target)):
        raise ValueError("observer and target ECEF vectors must be finite.")
    scale = np.asarray((WGS84_A_KM, WGS84_A_KM, WGS84_B_KM), dtype=float)
    p = observer / scale
    d = (target - observer) / scale
    qa = float(d @ d)
    if qa <= 0.0:
        return False
    qb = 2.0 * float(p @ d)
    # At the closest point on the segment, q(s) is the squared normalized
    # distance to Earth center.  q<1 means the segment enters the ellipsoid.
    s = float(np.clip(-qb / (2.0 * qa), 0.0, 1.0))
    minimum = float(np.sum((p + s * d) ** 2))
    return minimum >= 1.0 - _EPS


def observer_ecef_at(history: Any, frame_context: FrameContext, time_s: float) -> np.ndarray:
    """Return the retained spacecraft position in the Earth-fixed frame."""

    if not isinstance(frame_context, FrameContext):
        raise TypeError("frame_context must be a FrameContext.")
    time = _number(time_s, "time_s")
    times = np.asarray(history.times_s, dtype=float).reshape(-1)
    if times.size == 0 or time < float(times[0]) - _EPS or time > float(times[-1]) + _EPS:
        raise ValueError("time_s lies outside the retained trajectory.")
    state = history.state_at(time)
    position = np.asarray(state.position_eci_km, dtype=float).reshape(3)
    return np.asarray(eci_to_ecef_rotation_context(time, frame_context) @ position, dtype=float)


def target_visible_at(
    history: Any,
    frame_context: FrameContext,
    point: Mapping[str, Any],
    time_s: float,
    *,
    observer_ecef_km: np.ndarray | None = None,
) -> bool:
    """Return a conservative Earth-line-of-sight result at one epoch."""

    # EarthPoint permits negative altitude for subsurface/depressed datums.
    # The normal imaging geometry owns the interpretation of those targets.
    # Discovery cannot safely prove an exclusion against an ellipsoid they
    # intentionally lie within, so it preserves them for the authoritative
    # evaluator.
    if _point_altitude(point) < 0.0:
        return True
    target = _point_ecef(point)
    observer = (
        observer_ecef_km
        if observer_ecef_km is not None
        else observer_ecef_at(history, frame_context, time_s)
    )
    return _ray_clear_of_ellipsoid(observer, target)


def target_visibility_mask(
    history: Any,
    frame_context: FrameContext,
    points: Iterable[Mapping[str, Any]],
    time_s: float,
) -> np.ndarray:
    """Vectorized exact-epoch target visibility for a global point grid."""

    point_values = list(points)
    target_rows = np.asarray([_point_ecef(point) for point in point_values], dtype=float)
    if target_rows.ndim != 2 or target_rows.shape[1] != 3:
        raise ValueError("points must contain target mappings.")
    observer = observer_ecef_at(history, frame_context, time_s)
    scale = np.asarray((WGS84_A_KM, WGS84_A_KM, WGS84_B_KM), dtype=float)
    p = observer / scale
    d = (target_rows - observer[None, :]) / scale
    qa = np.einsum("ij,ij->i", d, d)
    if np.any(qa <= 0.0):
        raise ValueError("target points must not coincide with the observer.")
    qb = 2.0 * np.einsum("j,ij->i", p, d)
    s = np.clip(-qb / (2.0 * qa), 0.0, 1.0)
    closest = p[None, :] + s[:, None] * d
    minimum = np.einsum("ij,ij->i", closest, closest)
    visible = np.asarray(minimum >= 1.0 - _EPS, dtype=bool)
    for index, point in enumerate(point_values):
        if _point_altitude(point) < 0.0:
            visible[index] = True
    return visible


@dataclass(frozen=True)
class TargetVisibilitySpan:
    """A conservative ground footprint for one trusted history span."""

    start_s: float
    end_s: float
    center_latitude_deg: np.ndarray
    center_longitude_deg: np.ndarray
    radius_deg: float
    world_fallback: bool = False

    def __post_init__(self) -> None:
        lat = np.asarray(self.center_latitude_deg, dtype=float).reshape(-1)
        lon = np.asarray(self.center_longitude_deg, dtype=float).reshape(-1)
        radius = _number(self.radius_deg, "radius_deg")
        if float(self.end_s) <= float(self.start_s):
            raise ValueError("target visibility span end_s must exceed start_s.")
        if lat.size != lon.size or np.any(~np.isfinite(lat)) or np.any(~np.isfinite(lon)):
            raise ValueError("target visibility span centers must be finite and aligned.")
        if np.any(np.abs(lat) > 90.0) or np.any(np.abs(lon) > 180.0):
            raise ValueError("target visibility span centers are outside WGS84 bounds.")
        if radius < 0.0 or radius > 180.0:
            raise ValueError("target visibility span radius_deg is invalid.")
        object.__setattr__(self, "center_latitude_deg", lat)
        object.__setattr__(self, "center_longitude_deg", ((lon + 180.0) % 360.0) - 180.0)
        object.__setattr__(self, "radius_deg", radius)

    def contains(self, point: Mapping[str, Any]) -> bool:
        if self.world_fallback:
            return True
        # The trajectory cap bounds visibility to the ellipsoid surface.
        # An elevated target can be seen beyond that surface horizon.
        if _point_altitude(point) != 0.0:
            return True
        latitude = _number(point.get("latitude_deg"), "point.latitude_deg")
        longitude = _number(point.get("longitude_deg"), "point.longitude_deg")
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise ValueError("point coordinates are outside WGS84 bounds.")
        lat0 = np.deg2rad(self.center_latitude_deg)
        lon0 = np.deg2rad(self.center_longitude_deg)
        lat = math.radians(latitude)
        lon = math.radians(longitude)
        hav = np.sin((lat0 - lat) / 2.0) ** 2
        hav += np.cos(lat0) * math.cos(lat) * np.sin((lon0 - lon) / 2.0) ** 2
        distance_deg = np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))
        return bool(np.any(distance_deg <= self.radius_deg + 1.0e-9))


def _trajectory_span(
    history: Any,
    frame_context: FrameContext,
    start_s: float,
    end_s: float,
    maximum_sample_gap_s: float,
    *,
    max_samples: int,
) -> TargetVisibilitySpan:
    """Build a conservative horizon footprint for one retained-history span."""

    start = _number(start_s, "start_s")
    end = _number(end_s, "end_s")
    gap = _number(maximum_sample_gap_s, "maximum_sample_gap_s")
    if end <= start or gap <= 0.0:
        raise ValueError("target visibility span bounds are invalid.")
    times = np.asarray(history.times_s, dtype=float).reshape(-1)
    if times.size < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("history times must be finite and increasing.")
    if start < float(times[0]) - _EPS or end > float(times[-1]) + _EPS:
        raise ValueError("target visibility span lies outside the retained history.")
    selected = times[(times >= start - _EPS) & (times <= end + _EPS)]
    samples = np.unique(np.concatenate((selected, np.asarray((start, end), dtype=float))))
    if samples.size > max_samples or np.any(np.diff(samples) > gap + _EPS):
        # The caller should treat this as a world fallback.  A large gap could
        # hide a visibility pass between retained states.
        return TargetVisibilitySpan(start, end, np.empty(0), np.empty(0), 180.0, True)
    # Use the existing Hermite certification.  It returns None for custom
    # frame transforms, custom state providers, malformed history, and gaps.
    from .discovery import _hermite_motion_bound

    motion = _hermite_motion_bound(
        history,
        frame_context,
        start,
        end,
        {"maximum_sample_gap_s": gap},
    )
    if motion is None:
        return TargetVisibilitySpan(start, end, np.empty(0), np.empty(0), 180.0, True)
    track_rate, maximum_radius_km = motion
    if maximum_radius_km <= WGS84_B_KM or not np.isfinite(track_rate):
        return TargetVisibilitySpan(start, end, np.empty(0), np.empty(0), 180.0, True)
    # The WGS84 minor radius makes this spherical horizon conservative for all
    # ground targets.  The analytic direction margin covers geodetic versus
    # geocentric center differences, and the motion term covers every point
    # between retained samples under the certified Hermite rate bound.
    horizon = math.acos(min(1.0, WGS84_B_KM / maximum_radius_km))
    radius = min(math.pi, horizon + _DIRECTION_MARGIN_RAD + track_rate * gap)
    centers_lat: list[float] = []
    centers_lon: list[float] = []
    for time in samples:
        observer = observer_ecef_at(history, frame_context, float(time))
        latitude, longitude, _altitude = ecef_to_geodetic_deg_km(observer)
        centers_lat.append(latitude)
        centers_lon.append(longitude)
    return TargetVisibilitySpan(
        start,
        end,
        np.asarray(centers_lat),
        np.asarray(centers_lon),
        math.degrees(radius),
        False,
    )


@dataclass(frozen=True)
class TargetDiscoveryIndex:
    """Reusable exact-epoch discovery index for one completed trajectory."""

    epoch_s: float | None
    visible: np.ndarray | None
    point_count: int
    provenance: Mapping[str, Any]
    spans: tuple[TargetVisibilitySpan, ...] = ()
    point_keys: tuple[tuple[float, float, float], ...] = ()
    point_lookup: Mapping[tuple[float, float, float], int] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.visible is None:
            if self.epoch_s is not None:
                raise ValueError("an exact-epoch index requires a visible mask.")
            if self.point_count != 0:
                raise ValueError("a trajectory index cannot report point_count without a mask.")
        else:
            values = np.asarray(self.visible, dtype=bool).reshape(-1)
            if values.size != int(self.point_count):
                raise ValueError("visible mask size must match point_count.")
            object.__setattr__(self, "visible", values)
        if self.point_keys and len(self.point_keys) != int(self.point_count):
            raise ValueError("point_keys size must match point_count.")
        if not self.point_lookup and self.point_keys:
            object.__setattr__(self, "point_lookup", {key: index for index, key in enumerate(self.point_keys)})

    @classmethod
    def at_epoch(
        cls,
        history: Any,
        frame_context: FrameContext,
        points: Sequence[Mapping[str, Any]],
        epoch_s: float,
    ) -> TargetDiscoveryIndex:
        epoch = _number(epoch_s, "epoch_s")
        values = target_visibility_mask(history, frame_context, points, epoch)
        provenance = {
            "contract": TARGET_DISCOVERY_CONTRACT,
            "source": "completed_trajectory",
            "epoch_s": epoch,
            "point_count": int(values.size),
            "visible_count": int(np.count_nonzero(values)),
            "hidden_count": int(values.size - np.count_nonzero(values)),
            "method": "exact_wgs84_segment_clearance",
            "safe_for_pruning": True,
            "guarantee": "hidden_points_cannot_have_a_clear_line_of_sight_at_epoch",
        }
        digest = hashlib.sha256(values.tobytes()).hexdigest()
        provenance["mask_sha256"] = digest
        keys = tuple(_point_key(point) for point in points)
        return cls(epoch, values, int(values.size), provenance, (), keys, {key: index for index, key in enumerate(keys)})

    @classmethod
    def for_trajectory(
        cls,
        history: Any,
        frame_context: FrameContext,
        start_s: float,
        end_s: float,
        maximum_sample_gap_s: float,
        *,
        max_samples: int = 100_000,
    ) -> TargetDiscoveryIndex:
        """Build reusable conservative visibility spans for one time window."""

        span = _trajectory_span(
            history,
            frame_context,
            start_s,
            end_s,
            maximum_sample_gap_s,
            max_samples=max_samples,
        )
        return cls(
            None,
            None,
            0,
            {
                "contract": TARGET_DISCOVERY_CONTRACT,
                "source": "completed_trajectory",
                "method": "wgs84_horizon_plus_hermite_motion_bound",
                "safe_for_pruning": not span.world_fallback,
                "world_fallback": span.world_fallback,
                "guarantee": "candidate_superset_over_each_certified_retained_span",
            },
            (span,),
        )

    def accepts(self, index: int) -> bool:
        if self.visible is None:
            raise ValueError("accepts(index) is only available for an exact-epoch mask.")
        return bool(self.visible[int(index)])

    def may_contain(self, point: Mapping[str, Any], *, start_s: float | None = None, end_s: float | None = None) -> bool:
        """Return a conservative candidate result for a trajectory interval."""

        if self.visible is not None:
            query_start = -math.inf if start_s is None else _number(start_s, "start_s")
            query_end = math.inf if end_s is None else _number(end_s, "end_s")
            if not query_start <= float(self.epoch_s) <= query_end:
                return True
            key = _point_key(point)
            index = self.point_lookup.get(key)
            if index is None:
                # An index built for a grid cannot prove anything about a
                # literal coordinate outside that grid. Preserve recall.
                return True
            return bool(self.visible[index])
        query_start = -math.inf if start_s is None else _number(start_s, "start_s")
        query_end = math.inf if end_s is None else _number(end_s, "end_s")
        if query_end <= query_start:
            raise ValueError("end_s must exceed start_s.")
        return any(
            span.end_s > query_start and span.start_s < query_end and span.contains(point)
            for span in self.spans
        )

    def to_dict(self, *, compact: bool = False) -> dict[str, Any]:
        value = {
            "contract": TARGET_DISCOVERY_CONTRACT,
            "epoch_s": None if self.epoch_s is None else float(self.epoch_s),
            "point_count": int(self.point_count),
            "visible_count": None if self.visible is None else int(np.count_nonzero(self.visible)),
            "hidden_count": None if self.visible is None else int(self.point_count - np.count_nonzero(self.visible)),
            "span_count": len(self.spans),
            "spans": [
                {
                    "start_s": float(span.start_s),
                    "end_s": float(span.end_s),
                    "sample_count": int(span.center_latitude_deg.size),
                    "radius_deg": float(span.radius_deg),
                    "world_fallback": bool(span.world_fallback),
                }
                for span in self.spans
            ],
            "indexed_point_count": len(self.point_keys),
            "provenance": dict(self.provenance),
        }
        if compact:
            return {
                "contract": value["contract"],
                "epoch_s": value["epoch_s"],
                "span_count": value["span_count"],
                "indexed_point_count": value["indexed_point_count"],
                "provenance": {
                    "safe_for_pruning": value["provenance"].get("safe_for_pruning"),
                    "world_fallback": value["provenance"].get("world_fallback"),
                    "method": value["provenance"].get("method"),
                },
            }
        return value


__all__ = [
    "TARGET_DISCOVERY_CONTRACT",
    "TargetDiscoveryIndex",
    "TargetVisibilitySpan",
    "observer_ecef_at",
    "target_visible_at",
    "target_visibility_mask",
]
