from __future__ import annotations

import hashlib
from bisect import bisect_left
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from sim.config import GroundStationSection
from sim.dynamics.orbit.frames import (
    FrameContext,
    eci_to_ecef_rotation_context,
    eci_to_ecef_rotation_derivative_context,
    frame_context_from_mapping,
    transform_position,
    transform_state,
)
from sim.observations import ObservationPacket, ingest_observations
from sim.sensors.access import _cadence_due
from sim.utils.geodesy import (
    WGS84_A_KM,
    WGS84_B_KM,
    ecef_to_enu_rotation,
    enu_to_ecef_rotation,
    geodetic_to_ecef_km,
)


def _ground_frame_context(
    context: FrameContext | None, jd_utc_start: float | None, *, source: str = "ground_station"
) -> FrameContext:
    if context is None:
        return frame_context_from_mapping({}, jd_utc_start=jd_utc_start, source=source)
    if jd_utc_start is None:
        return context
    if context.jd_utc_start is None:
        return replace(context, jd_utc_start=jd_utc_start)
    if context.jd_utc_start != float(jd_utc_start):
        raise ValueError("ground-station frame context and jd_utc_start disagree.")
    return context


def _access_metric_history(values: np.ndarray) -> tuple[list[float | None], np.ndarray]:
    """Share one finite mask between the JSON history and summary extrema."""
    finite = np.isfinite(values)
    if finite.all():
        return values.tolist(), values
    valid = values[finite]
    if not valid.size:
        return [None] * values.size, valid
    history = values.tolist()
    for index in np.flatnonzero(~finite):
        history[index] = None
    return history, valid


def _validated_time_vector(t_s: np.ndarray) -> np.ndarray:
    try:
        values = np.asarray(t_s, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ground-station times must be a finite, strictly increasing vector.") from exc
    if not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0.0):
        raise ValueError("ground-station times must be a finite, strictly increasing vector.")
    return values


def _first_last_time(t_s: np.ndarray, mask: np.ndarray) -> tuple[float | None, float | None]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None, None
    return float(t_s[int(idx[0])]), float(t_s[int(idx[-1])])


def _line_of_sight_from_ground(station_ecef_km: np.ndarray, target_ecef_km: np.ndarray) -> bool:
    """Return whether the segment stays outside the WGS-84 reference ellipsoid.

    Inputs are ECEF coordinates, where the WGS-84 ellipsoid axes are aligned.
    Keeping this test in ECEF also preserves correctness when a high-fidelity
    ECI/ECEF transform includes polar-motion tilts.
    """

    station = np.array(station_ecef_km, dtype=float).reshape(3)
    target = np.array(target_ecef_km, dtype=float).reshape(3)
    scale = np.array([WGS84_A_KM, WGS84_A_KM, WGS84_B_KM], dtype=float)
    axes_squared = scale * scale
    station_level = float(np.dot(station * station, 1.0 / axes_squared))
    target_level = float(np.dot(target * target, 1.0 / axes_squared))
    # Geodetic surface construction can round a boundary level by a few ulps;
    # retain a small dimensionless tolerance while still rejecting physical
    # penetration well beyond floating-point noise.
    ellipsoid_level_tolerance = 1.0e-12
    if (
        station_level < 1.0 - ellipsoid_level_tolerance
        or target_level < 1.0 - ellipsoid_level_tolerance
    ):
        return False
    station_scaled = station / scale
    segment = (target - station) / scale
    denom = float(np.dot(segment, segment))
    if denom <= 0.0:
        return bool(station_level >= 1.0 - ellipsoid_level_tolerance)
    tau = float(np.clip(-np.dot(station_scaled, segment) / denom, 0.0, 1.0))
    closest = station_scaled + tau * segment
    return bool(np.dot(closest, closest) >= 1.0 - ellipsoid_level_tolerance)


def _line_of_sight_from_ground_batch(
    station_ecef_km: np.ndarray,
    target_ecef_km: np.ndarray,
) -> np.ndarray:
    """Vectorized counterpart to :func:`_line_of_sight_from_ground`.

    The scalar predicate is retained for callers that evaluate one target. The
    access-history path evaluates the same ellipsoid segment test for every
    sample, so doing that work as one array operation avoids Python dispatch
    per sample while preserving the scalar branch for coincident points.
    """
    station = np.asarray(station_ecef_km, dtype=float).reshape(3)
    targets = np.asarray(target_ecef_km, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("target_ecef_km must have shape (samples, 3).")
    scale = np.array([WGS84_A_KM, WGS84_A_KM, WGS84_B_KM], dtype=float)
    inv_axes_squared = 1.0 / (scale * scale)
    tolerance = 1.0e-12
    station_scaled = station / scale
    station_level = float(np.dot(station * station, inv_axes_squared))
    finite = np.all(np.isfinite(targets), axis=1)
    target_scaled = targets / scale
    target_level = np.sum(target_scaled * target_scaled, axis=1)
    segment = target_scaled - station_scaled
    denom = np.sum(segment * segment, axis=1)
    tau = np.zeros(targets.shape[0], dtype=float)
    noncoincident = denom > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        tau[noncoincident] = np.clip(
            -np.sum(station_scaled * segment[noncoincident], axis=1)
            / denom[noncoincident],
            0.0,
            1.0,
        )
    closest = station_scaled + tau[:, None] * segment
    closest_level = np.sum(closest * closest, axis=1)
    threshold = 1.0 - tolerance
    outside_endpoints = (station_level >= threshold) & (target_level >= threshold)
    outside_segment = closest_level >= threshold
    result = finite & outside_endpoints & np.where(noncoincident, outside_segment, station_level >= threshold)

    # Matrix reductions can differ by an ulp from the scalar dot products at
    # the ellipsoid boundary. Recheck only those samples close enough to the
    # inclusive threshold for that rounding to change a discrete classification.
    boundary = finite & (
        np.isclose(target_level, threshold, rtol=0.0, atol=1.0e-13)
        | np.isclose(closest_level, threshold, rtol=0.0, atol=1.0e-13)
        | np.isclose(denom, 0.0, rtol=0.0, atol=np.finfo(float).eps)
    )
    for index in np.flatnonzero(boundary):
        result[int(index)] = _line_of_sight_from_ground(station, targets[int(index)])
    return result


def _uses_eci_history(object_state_frames: dict[str, str] | None, object_id: str) -> bool:
    # The run payload supplies a plain string-keyed catalog. Avoid copying it
    # for every station/target pair. Preserve normalization for custom inputs.
    if object_state_frames is None and type(object_id) is str:
        return True
    frames = object_state_frames
    if type(frames) is not dict or type(object_id) is not str:
        frames = dict(frames or {})
    return str(frames.get(str(object_id), "eci") or "eci").lower() == "eci"


def evaluate_ground_station_access(
    *,
    ground_stations: list[GroundStationSection],
    t_s: np.ndarray,
    truth_hist: dict[str, np.ndarray],
    jd_utc_start: float | None = None,
    frame_context: FrameContext | None = None,
    object_state_frames: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    """
    Evaluate passive ground-station access to each simulated object.

    Access is true when the target has geometric line of sight from the station,
    elevation is at least the station minimum, and range is no greater than the
    configured maximum range when one is supplied.
    """
    stations = [station for station in ground_stations if station.enabled]
    tt = _validated_time_vector(t_s)
    if not stations or tt.size == 0:
        return {}, {}
    frame_ctx = _ground_frame_context(frame_context, jd_utc_start)

    histories: dict[str, dict[str, dict[str, Any]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    dt = np.diff(tt)
    total_duration_s = float(tt[-1] - tt[0]) if tt.size > 1 else 0.0
    rotations_by_index: dict[int, np.ndarray] = {}
    target_ecef_by_object: dict[str, np.ndarray] = {}

    for station in stations:
        station_ecef = geodetic_to_ecef_km(station.lat_deg, station.lon_deg, station.alt_km)
        enu_rot = ecef_to_enu_rotation(station.lat_deg, station.lon_deg)
        min_elev = float(station.min_elevation_deg)
        max_range = station.max_range_km
        station_hist: dict[str, dict[str, Any]] = {}
        station_summary: dict[str, dict[str, Any]] = {}
        for object_id, hist in sorted(truth_hist.items()):
            if not _uses_eci_history(object_state_frames, object_id):
                continue
            arr = np.asarray(hist, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 3:
                raise ValueError(f"truth_hist[{object_id!r}] must have shape (samples, >=3).")
            if arr.shape[0] != tt.size:
                raise ValueError(
                    f"truth_hist[{object_id!r}] must contain exactly {tt.size} samples "
                    f"to match t_s; got {arr.shape[0]}."
                )
            n = tt.size
            target_ecef = target_ecef_by_object.get(str(object_id))
            if target_ecef is None:
                target_ecef = np.full((n, 3), np.nan, dtype=float)
                finite_state = np.all(np.isfinite(arr[:, :3]), axis=1)
                for k in np.flatnonzero(finite_state):
                    rotation = rotations_by_index.get(int(k))
                    if rotation is None:
                        rotation = eci_to_ecef_rotation_context(float(tt[k]), frame_ctx)
                        rotations_by_index[int(k)] = rotation
                    target_ecef[int(k)] = rotation @ arr[int(k), :3]
                target_ecef_by_object[str(object_id)] = target_ecef
            finite_state = np.all(np.isfinite(arr[:, :3]), axis=1)
            rho_ecef = target_ecef - station_ecef
            range_km = np.linalg.norm(rho_ecef, axis=1)
            zero_range = finite_state & (range_km <= 0.0)
            nonzero_range = finite_state & ~zero_range
            elevation_deg = np.full(n, np.nan, dtype=float)
            elevation_deg[zero_range] = 90.0
            if np.any(nonzero_range):
                # Match the per-epoch measurement matvec. A matrix-matrix
                # reduction can flip the inclusive mask when more rows arrive.
                enu = (enu_rot @ rho_ecef[nonzero_range, :, None])[:, :, 0]
                elevation_deg[nonzero_range] = np.rad2deg(
                    np.arctan2(enu[:, 2], np.hypot(enu[:, 0], enu[:, 1]))
                )
            los_ok = np.zeros(n, dtype=bool)
            if np.any(finite_state):
                los_ok[finite_state] = _line_of_sight_from_ground_batch(
                    station_ecef, target_ecef[finite_state]
                )
            above_elevation = finite_state & los_ok & (elevation_deg >= min_elev)
            access = above_elevation.copy()
            if max_range is not None:
                access &= range_km <= float(max_range)
            reason: list[str] = ["inactive"] * n
            reason_indices = finite_state & ~los_ok
            for index in np.flatnonzero(reason_indices):
                reason[int(index)] = "line_of_sight"
            reason_indices = above_elevation & ~access
            for index in np.flatnonzero(reason_indices):
                reason[int(index)] = "range"
            for index in np.flatnonzero(finite_state & los_ok & ~above_elevation):
                reason[int(index)] = "elevation"
            for index in np.flatnonzero(access):
                reason[int(index)] = "ok"

            first_t, last_t = _first_last_time(tt, access)
            access_duration_s = 0.0
            if tt.size > 1:
                access_duration_s = float(np.sum(dt * access[:-1].astype(float)))
            range_history, finite_range = _access_metric_history(range_km)
            elevation_history, finite_elev = _access_metric_history(elevation_deg)
            station_hist[str(object_id)] = {
                "access": access.tolist(),
                "line_of_sight": los_ok.tolist(),
                "range_km": range_history,
                "elevation_deg": elevation_history,
                "reason": reason,
            }
            station_summary[str(object_id)] = {
                "samples": int(tt.size),
                "access_samples": int(np.count_nonzero(access)),
                "access_window_count": int(access[0]) + int(np.count_nonzero(access[1:] & ~access[:-1])),
                "no_access_samples": int(tt.size - np.count_nonzero(access)),
                "access_fraction": float(np.mean(access)) if access.size else 0.0,
                "access_duration_s": access_duration_s,
                "total_duration_s": total_duration_s,
                "minimum_elevation_deg": min_elev,
                "maximum_range_km": None if max_range is None else float(max_range),
                "reason_sample_count": {
                    name: int(reason.count(name)) for name in sorted(set(reason))
                },
                "first_access_time_s": first_t,
                "last_access_time_s": last_t,
                "min_range_km": float(np.min(finite_range)) if finite_range.size else None,
                "max_elevation_deg": float(np.max(finite_elev)) if finite_elev.size else None,
            }

        histories[station.id] = {
            "station": asdict(station),
            "targets": station_hist,
        }
        summaries[station.id] = station_summary

    return histories, summaries


def _after_cadence_miss(times: np.ndarray, k: int, last_emit_t: float, cadence_s: float) -> int:
    """Skip a run of samples known to precede the next possible emission."""
    # At nonnegative times both elapsed time and the clock ulp are
    # nondecreasing. Thus _cadence_due can only switch from False to True
    # for fixed last_emit_t and cadence_s. Keep negative times sequential.
    if times[k] < 0.0:
        return k + 1

    def due(t: float) -> bool:
        return _cadence_due(float(t), last_emit_t, cadence_s)

    # Only search long spans. Bound the work by the gap, not the history size.
    step = 8
    lo = k + 1
    while k + step < len(times) and not due(times[k + step]):
        lo = k + step + 1
        step *= 2
    if lo == k + 1:
        return lo
    return bisect_left(times, True, lo, min(k + step, len(times)), key=due)


def evaluate_ground_station_measurements(
    *,
    ground_stations: list[GroundStationSection],
    t_s: np.ndarray,
    truth_hist: dict[str, np.ndarray],
    jd_utc_start: float | None = None,
    frame_context: FrameContext | None = None,
    object_state_frames: dict[str, str] | None = None,
    stream_state: dict | None = None,
) -> dict[str, dict[str, Any]]:
    """Emit opt-in ground-station sensor measurements for visible targets.

    Measurements are generated only for stations with `measurements.enabled`
    configured. The first supported sensor model emits azimuth, elevation,
    slant range, and optionally range rate. The geometry is deterministic; noise
    is optional and seeded per station/target.
    """

    stations = [station for station in ground_stations if station.enabled and _measurements_enabled(station)]
    tt = _validated_time_vector(t_s)
    if not stations or tt.size == 0:
        return {}
    frame_ctx = _ground_frame_context(frame_context, jd_utc_start)
    start_jd = frame_ctx.jd_utc_start

    output: dict[str, dict[str, Any]] = {}
    rotations_by_index: dict[int, np.ndarray] = {}
    rotation_derivatives_by_index: dict[int, np.ndarray] = {}
    target_ecef_by_object_index: dict[tuple[str, int], np.ndarray] = {}
    for station in stations:
        station_ecef = geodetic_to_ecef_km(station.lat_deg, station.lon_deg, station.alt_km)
        ecef_to_enu = ecef_to_enu_rotation(station.lat_deg, station.lon_deg)
        cfg = _measurement_config(station)
        station_payload: dict[str, Any] = {
            "station": asdict(station),
            "measurement_type": cfg["measurement_type"],
            "noise": {
                "range_sigma_km": cfg["range_sigma_km"],
                "range_rate_sigma_km_s": cfg["range_rate_sigma_km_s"],
                "angle_sigma_deg": cfg["angle_sigma_deg"],
            },
            "targets": {},
        }
        station_state_by_index: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for object_id, hist in sorted(truth_hist.items()):
            if not _uses_eci_history(object_state_frames, object_id):
                continue
            arr = np.asarray(hist, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 6:
                raise ValueError(f"truth_hist[{object_id!r}] must have shape (samples, >=6).")
            if arr.shape[0] != tt.size:
                raise ValueError(
                    f"truth_hist[{object_id!r}] must contain exactly {tt.size} samples "
                    f"to match t_s; got {arr.shape[0]}."
                )
            n = tt.size
            rows: list[dict[str, Any]] = []
            skipped = {"cadence": 0, "line_of_sight": 0, "elevation": 0, "range": 0, "invalid_state": 0}
            # Derive the seed even for a resumed stream to keep ID validation
            # in order, but only construct a generator for a fresh stream.
            seed = _measurement_seed(cfg["seed"], station.id, str(object_id))
            stream_key = (station.id, str(object_id))
            if stream_state is not None and stream_key in stream_state:
                last_emit_t, rng = stream_state[stream_key]
            else:
                last_emit_t = -np.inf
                rng = np.random.default_rng(seed)
            finite = np.isfinite(arr[:, :6]).all(axis=1)
            skipped["invalid_state"] = n - int(np.count_nonzero(finite))
            next_index = 0
            while next_index < n:
                k = next_index
                next_index += 1
                if not finite[k]:
                    continue
                t = float(tt[k])
                if not _cadence_due(t, last_emit_t, cfg["update_cadence_s"]):
                    if next_index == n:
                        # The live ground adapter supplies just one epoch.
                        skipped["cadence"] += 1
                        continue
                    next_index = _after_cadence_miss(tt, k, last_emit_t, cfg["update_cadence_s"])
                    # Invalid rows have priority even inside a skipped span.
                    skipped["cadence"] += int(np.count_nonzero(finite[k:next_index]))
                    continue
                state = arr[k, :]
                rotation = rotations_by_index.get(k)
                if rotation is None:
                    rotation = eci_to_ecef_rotation_context(t, frame_ctx)
                    rotations_by_index[k] = rotation
                rotation_derivative = rotation_derivatives_by_index.get(k)
                if rotation_derivative is None:
                    rotation_derivative = eci_to_ecef_rotation_derivative_context(t, frame_ctx)
                    rotation_derivatives_by_index[k] = rotation_derivative
                station_state = station_state_by_index.get(k)
                if station_state is None:
                    station_position_eci = rotation.T @ station_ecef
                    station_velocity_eci = rotation.T @ (
                        np.zeros(3) - rotation_derivative @ station_position_eci
                    )
                    station_state = (station_position_eci, station_velocity_eci)
                    station_state_by_index[k] = station_state
                target_key = (str(object_id), k)
                target_ecef = target_ecef_by_object_index.get(target_key)
                if target_ecef is None:
                    target_ecef = rotation @ state[:3]
                    target_ecef_by_object_index[target_key] = target_ecef
                geometry = _ground_measurement_geometry(
                    station=station,
                    station_ecef_km=station_ecef,
                    ecef_to_enu=ecef_to_enu,
                    target_state_eci=state[:6],
                    t_s=t,
                    jd_utc_start=jd_utc_start,
                    frame_context=frame_ctx,
                    ecef_from_eci=rotation,
                    station_state_eci=station_state,
                    target_ecef_km=target_ecef,
                )
                reason = _access_reason(
                    station=station,
                    line_of_sight=bool(geometry["line_of_sight"]),
                    elevation_deg=float(geometry["elevation_deg"]),
                    range_km=float(geometry["range_km"]),
                )
                if reason != "ok":
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                measured_range = float(geometry["range_km"]) + _normal(rng, cfg["range_sigma_km"])
                measured_range_rate = float(geometry["range_rate_km_s"]) + _normal(rng, cfg["range_rate_sigma_km_s"])
                measured_az = (float(geometry["azimuth_deg"]) + _normal(rng, cfg["angle_sigma_deg"])) % 360.0
                measured_el = float(geometry["elevation_deg"]) + _normal(rng, cfg["angle_sigma_deg"])
                vector = [measured_az, measured_el, measured_range]
                components = ["azimuth_deg", "elevation_deg", "range_km"]
                sigmas = [cfg["angle_sigma_deg"], cfg["angle_sigma_deg"], cfg["range_sigma_km"]]
                if cfg["measurement_type"] == "az_el_range_rate":
                    vector.append(measured_range_rate)
                    components.append("range_rate_km_s")
                    sigmas.append(cfg["range_rate_sigma_km_s"])
                measurement_values = {
                    "azimuth_deg": measured_az,
                    "elevation_deg": measured_el,
                    "range_km": measured_range,
                    "range_rate_km_s": measured_range_rate,
                }
                physically_valid, validity_reason = _ground_measurement_physical_validity(
                    measurement_values
                )
                rows.append(
                    {
                        "time_s": t,
                        "jd_utc": None if start_jd is None else start_jd + t / 86400.0,
                        "station_id": station.id,
                        "object_id": str(object_id),
                        "measurement_type": cfg["measurement_type"],
                        "components": components,
                        "vector": vector,
                        "sigma": sigmas,
                        "azimuth_deg": measured_az,
                        "elevation_deg": measured_el,
                        "range_km": measured_range,
                        "range_rate_km_s": measured_range_rate,
                        "valid": physically_valid,
                        "validity_reason": validity_reason,
                        "truth_azimuth_deg": float(geometry["azimuth_deg"]),
                        "truth_elevation_deg": float(geometry["elevation_deg"]),
                        "truth_range_km": float(geometry["range_km"]),
                        "truth_range_rate_km_s": float(geometry["range_rate_km_s"]),
                    }
                )
                if frame_ctx.eop_rotation_available:
                    # A UTC sample alone cannot reproduce the selected EOP
                    # reduction. Store the applied rotation, without relying
                    # on a local resource path surviving packet interchange.
                    rows[-1]["ecef_from_eci"] = rotation.tolist()
                last_emit_t = t
            if stream_state is not None:
                stream_state[stream_key] = (last_emit_t, rng)
            station_payload["targets"][str(object_id)] = {
                "measurements": rows,
                "measurement_count": len(rows),
                "usable_measurement_count": sum(1 for row in rows if row.get("valid", True)),
                "invalid_measurement_count": sum(1 for row in rows if row.get("valid") is False),
                "skipped": skipped,
            }
        output[station.id] = station_payload
    return output


def _validated_ecef_from_eci(value: Any) -> np.ndarray:
    """Validate a saved proper rotation before using its transpose as inverse."""
    message = "ecef_from_eci must be a finite, proper orthonormal 3x3 rotation."
    try:
        rotation = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if (
        rotation.shape != (3, 3)
        or not np.all(np.isfinite(rotation))
        or np.any(np.abs(rotation) > 1.0 + 1e-12)
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-12)
        or np.linalg.det(rotation) <= 0.0
    ):
        raise ValueError(message)
    return rotation


def ground_station_measurements_to_observation_packet(
    *,
    ground_station_measurements: dict[str, Any],
    station_id: str,
    object_id: str,
    source_label: str = "ground_station_measurements",
    jd_utc_start: float | None = None,
    frame_context: FrameContext | None = None,
) -> ObservationPacket:
    """Convert az/el/range ground measurements into ECI position observations."""

    station_payload = dict(dict(ground_station_measurements or {}).get(station_id, {}) or {})
    if not station_payload:
        raise ValueError(f"ground station measurement payload does not contain station {station_id!r}.")
    station = dict(station_payload.get("station", {}) or {})
    target_payload = dict(dict(station_payload.get("targets", {}) or {}).get(object_id, {}) or {})
    rows = list(target_payload.get("measurements", []) or [])
    if len(rows) < 2:
        raise ValueError("at least two ground-station measurements are required for an observation packet.")
    station_ecef = geodetic_to_ecef_km(
        float(station["lat_deg"]),
        float(station["lon_deg"]),
        float(station.get("alt_km", 0.0) or 0.0),
    )
    enu_to_ecef = enu_to_ecef_rotation(float(station["lat_deg"]), float(station["lon_deg"]))
    frame_ctx = _ground_frame_context(frame_context, jd_utc_start, source="ground_station_observation_packet")
    obs_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        valid, reason = _ground_measurement_row_validity(row)
        if not valid:
            raise ValueError(
                f"ground-station measurement row {row_index} is physically invalid ({reason}); "
                "invalid raw measurements cannot be converted into observations."
            )
        t = float(row["time_s"])
        jd = row.get("jd_utc")
        row_frame_ctx = frame_ctx
        if frame_ctx.jd_utc_start is not None:
            expected_jd = frame_ctx.jd_utc_start + t / 86400.0
            # Allow the same Julian date rounding as observation normalization.
            if jd is not None and abs(float(jd) - expected_jd) * 86400.0 > 1.0e-4:
                raise ValueError(f"ground-station measurement row {row_index} epoch disagrees with jd_utc_start.")
            jd = expected_jd if jd is None else jd
        elif jd is not None:
            # Attach the absolute epoch without losing the supplied frame model.
            row_frame_ctx = replace(frame_ctx, jd_utc_start=float(jd) - t / 86400.0)
        az = np.deg2rad(float(row["azimuth_deg"]))
        el = np.deg2rad(float(row["elevation_deg"]))
        rng = float(row["range_km"])
        enu = rng * np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], dtype=float)
        target_ecef = station_ecef + enu_to_ecef @ enu
        if frame_context is None and "ecef_from_eci" in row:
            target_eci = _validated_ecef_from_eci(row["ecef_from_eci"]).T @ target_ecef
        else:
            target_eci = transform_position(target_ecef, "ecef", "eci", t_s=t, context=row_frame_ctx)
        sigma = _position_sigma_from_measurement(row)
        obs: dict[str, Any] = {
            "time_s": t,
            "position_eci_km": [float(x) for x in target_eci],
            "position_sigma_km": sigma,
        }
        if jd is not None:
            obs["jd_utc"] = float(jd)
        obs_rows.append(obs)
    return ingest_observations(
        object_id=object_id,
        observations=obs_rows,
        source_label=source_label,
        frame="eci",
        source_metadata={
            "type": "ground_station_az_el_range",
            "station_id": station_id,
            "measurement_type": station_payload.get("measurement_type"),
            "non_claims": [
                "Converted ECI positions are derived from measured azimuth, elevation, and range.",
                "Range-rate and angular-rate information are not converted into velocity observations in this bridge.",
            ],
        },
    )


def _ground_measurement_geometry(
    *,
    station: GroundStationSection,
    station_ecef_km: np.ndarray,
    ecef_to_enu: np.ndarray,
    target_state_eci: np.ndarray,
    t_s: float,
    jd_utc_start: float | None,
    frame_context: FrameContext | None = None,
    ecef_from_eci: np.ndarray | None = None,
    station_state_eci: tuple[np.ndarray, np.ndarray] | None = None,
    target_ecef_km: np.ndarray | None = None,
) -> dict[str, float | bool]:
    frame_ctx = frame_context or frame_context_from_mapping({}, jd_utc_start=jd_utc_start, source="ground_station")
    target_state = np.asarray(target_state_eci, dtype=float)
    target_eci = target_state[:3]
    target_vel_eci = target_state[3:6]
    if station_state_eci is None:
        station_eci, station_vel_eci = transform_state(
            station_ecef_km,
            np.zeros(3),
            "ecef",
            "eci",
            t_s=t_s,
            context=frame_ctx,
        )
    else:
        station_eci, station_vel_eci = station_state_eci
    target_ecef = (
        np.asarray(target_ecef_km, dtype=float)
        if target_ecef_km is not None
        else (
            transform_position(target_eci, "eci", "ecef", t_s=t_s, context=frame_ctx)
            if ecef_from_eci is None
            else ecef_from_eci @ target_eci
        )
    )
    rho_ecef = target_ecef - station_ecef_km
    rng = float(np.linalg.norm(rho_ecef))
    enu = ecef_to_enu @ rho_ecef
    if rng <= 0.0:
        azimuth_deg = 0.0
        elevation_deg = 90.0
        range_rate = 0.0
    else:
        azimuth_deg = float(np.rad2deg(np.arctan2(enu[0], enu[1])) % 360.0)
        elevation_deg = float(
            np.rad2deg(np.arctan2(float(enu[2]), float(np.hypot(enu[0], enu[1]))))
        )
        los_eci = (target_eci - station_eci) / max(float(np.linalg.norm(target_eci - station_eci)), 1.0e-12)
        range_rate = float(np.dot(target_vel_eci - station_vel_eci, los_eci))
    return {
        "range_km": rng,
        "range_rate_km_s": range_rate,
        "azimuth_deg": azimuth_deg,
        "elevation_deg": elevation_deg,
        "line_of_sight": _line_of_sight_from_ground(station_ecef_km, target_ecef),
        "min_elevation_deg": float(station.min_elevation_deg),
    }


def _measurement_config(station: GroundStationSection) -> dict[str, Any]:
    raw = dict(station.measurements or {})
    noise = dict(raw.get("noise", {}) or {})
    return {
        "enabled": bool(raw.get("enabled", False)),
        "measurement_type": str(raw.get("measurement_type", "az_el_range_rate") or "az_el_range_rate").lower(),
        "update_cadence_s": float(raw.get("update_cadence_s", 1.0) or 1.0),
        "seed": int(raw.get("seed", 0) or 0),
        "range_sigma_km": float(noise.get("range_sigma_km", raw.get("range_sigma_km", 0.0)) or 0.0),
        "range_rate_sigma_km_s": float(
            noise.get("range_rate_sigma_km_s", raw.get("range_rate_sigma_km_s", 0.0)) or 0.0
        ),
        "angle_sigma_deg": float(noise.get("angle_sigma_deg", raw.get("angle_sigma_deg", 0.0)) or 0.0),
    }


def _measurements_enabled(station: GroundStationSection) -> bool:
    return bool(dict(station.measurements or {}).get("enabled", False))


def _measurement_seed(base_seed: int, station_id: str, object_id: str) -> int:
    # Keep existing streams when the station delimiter is unambiguous.
    # A colon in the station ID otherwise aliases a prefix of the object ID.
    if ":" in station_id:
        payload = f"v2:{int(base_seed)}:{len(station_id)}:{station_id}:{object_id}".encode()
    else:
        payload = f"{int(base_seed)}:{station_id}:{object_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False) % (2**32)


def _normal(rng: np.random.Generator, sigma: float) -> float:
    s = float(sigma)
    if s <= 0.0:
        return 0.0
    return float(rng.normal(0.0, s))


def _ground_measurement_physical_validity(values: dict[str, Any]) -> tuple[bool, str]:
    """Return the physical-domain disposition for a ground measurement row.

    Gaussian measurement noise is intentionally left unbounded.  This helper
    therefore classifies impossible draws for evidence and conversion gates;
    it never clips, truncates, or resamples them.
    """

    for name in ("azimuth_deg", "elevation_deg", "range_km", "range_rate_km_s"):
        if name not in values:
            continue
        try:
            value = float(values[name])
        except (TypeError, ValueError, OverflowError):
            return False, f"{name}_not_numeric"
        if not np.isfinite(value):
            return False, f"{name}_nonfinite"
        if name == "azimuth_deg" and not 0.0 <= value < 360.0:
            return False, "azimuth_out_of_range"
        if name == "elevation_deg" and not -90.0 <= value <= 90.0:
            return False, "elevation_out_of_range"
        if name == "range_km" and value <= 0.0:
            return False, "range_nonpositive"
    return True, "valid"


def _ground_measurement_row_validity(row: dict[str, Any]) -> tuple[bool, str]:
    """Apply an explicit producer disposition, then validate numeric domains."""

    if "valid" in row and type(row["valid"]) is not bool:
        return False, "validity_flag_not_boolean"
    if row.get("valid", True) is False:
        reason = str(row.get("validity_reason", "flagged_invalid") or "flagged_invalid")
        return False, reason
    return _ground_measurement_physical_validity(
        {
            name: row[name]
            for name in ("azimuth_deg", "elevation_deg", "range_km", "range_rate_km_s")
            if name in row
        }
    )


def _access_reason(
    *,
    station: GroundStationSection,
    line_of_sight: bool,
    elevation_deg: float,
    range_km: float,
) -> str:
    if not line_of_sight:
        return "line_of_sight"
    if float(elevation_deg) < float(station.min_elevation_deg):
        return "elevation"
    if station.max_range_km is not None and float(range_km) > float(station.max_range_km):
        return "range"
    return "ok"


def _position_sigma_from_measurement(row: dict[str, Any]) -> float:
    sigma = list(row.get("sigma", []) or [])
    range_sigma = float(sigma[2]) if len(sigma) >= 3 else 1.0
    angle_sigma_rad = np.deg2rad(max(float(sigma[0]) if sigma else 0.0, float(sigma[1]) if len(sigma) > 1 else 0.0))
    angular_sigma_km = abs(float(row.get("range_km", 0.0) or 0.0)) * float(angle_sigma_rad)
    return max(range_sigma, angular_sigma_km, 1.0e-9)
