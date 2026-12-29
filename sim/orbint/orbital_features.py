"""Auditable orbital feature time series for ORBINT investigations.

The public entry point deliberately consumes a small, JSON-compatible request.
It does not propagate a trajectory or infer a state; callers provide the
state samples they want analysed.  All orbital elements are osculating Earth-
centred quantities computed by the canonical OEL element owner.
"""

from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from typing import Any

import numpy as np

from sim.data_io.time import parse_time
from sim.dynamics.orbit.elements import rv_to_coe_eci
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.epoch import sun_position_eci_km_enhanced
from sim.dynamics.orbit.frames import (
    apparent_sidereal_time_hpop_like,
    frame_context_from_mapping,
)
from sim.frame_time import epoch_julian_date
from sim.utils.ground_track import ground_track_from_eci_history

SCHEMA = "oel.orbint.orbital_features.v1"
_SECONDS_PER_DAY = 86400.0
_ANGLE_FEATURES = {
    "inclination_deg",
    "raan_deg",
    "argument_of_periapsis_deg",
    "true_anomaly_deg",
    "argument_of_latitude_deg",
    "true_longitude_deg",
    "longitude_of_periapsis_deg",
    "ground_latitude_deg",
    "ground_longitude_deg",
    "local_solar_time_h",
}
_UNCERTAINTY_FEATURES = (
    "semi_major_axis_km",
    "eccentricity",
    "inclination_deg",
    "period_s",
    "altitude_km",
)


def _as_float_array(value: Any, *, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    try:
        raw = np.asarray(value)
        if raw.dtype.kind in {"U", "S", "b"} or (
            raw.dtype.kind == "O"
            and any(not isinstance(item, Real) or isinstance(item, (bool, np.bool_)) for item in raw.reshape(-1))
        ):
            raise ValueError(f"{name} must contain only finite numeric values.")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only finite numeric values.") from exc
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only finite numeric values.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {array.shape}.")
    return array


def _number(value: Any, *, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite numeric value.")
    return result


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], *, name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unsupported field(s): {', '.join(unknown)}.")


def _wrap_angle_deg(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


def _angle_delta(actual: float | None, reference: float | None) -> float | None:
    if actual is None or reference is None:
        return None
    return _wrap_angle_deg(float(actual) - float(reference))


def _json_value(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _epoch_text(epoch: Any) -> str:
    # The canonical parser retains the source text, which is preferable to
    # formatting a leap-second epoch into a potentially ambiguous string.
    return str(epoch.source_text)


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _repeat_error(
    times: np.ndarray,
    longitudes: np.ndarray,
    period_s: np.ndarray,
    options: dict[str, Any],
    gaps: set[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimate signed ground-track repeat error only when a target is given.

    ``repeat_target`` is intentionally explicit: ``orbits`` is the phase
    separation to compare and ``longitude_shift_deg`` is the desired shift.
    Values are interpolated on the supplied samples; out-of-arc comparisons
    remain masked rather than extrapolated.
    """
    result = np.full(times.size, np.nan, dtype=float)
    available = np.zeros(times.size, dtype=bool)
    target = options.get("repeat_target")
    if target is None:
        return result, available, {"available": False, "reason": "repeat_target_not_supplied"}
    if not isinstance(target, dict):
        raise ValueError("options.repeat_target must be an object.")
    _reject_unknown(target, {"orbits", "longitude_shift_deg"}, name="options.repeat_target")
    if "orbits" not in target:
        raise ValueError("options.repeat_target.orbits is required.")
    orbit_count = _number(target["orbits"], name="options.repeat_target.orbits")
    if not math.isfinite(orbit_count) or orbit_count <= 0.0:
        raise ValueError("options.repeat_target.orbits must be finite and positive.")
    expected = _number(target.get("longitude_shift_deg", 0.0), name="options.repeat_target.longitude_shift_deg")
    unwrapped = np.unwrap(np.deg2rad(longitudes))
    for index, (t0, period) in enumerate(zip(times, period_s)):
        if not math.isfinite(float(period)) or period <= 0.0:
            continue
        target_time = float(t0) + orbit_count * float(period)
        if target_time < times[0] or target_time > times[-1]:
            continue
        j = int(np.searchsorted(times, target_time))
        if times[j] != target_time and (j - 1 in gaps or times[j] - times[j - 1] >= period / 2):
            continue
        phase = float(np.interp(target_time, times, unwrapped)) - float(unwrapped[index])
        observed = math.degrees(phase)
        result[index] = _wrap_angle_deg(observed - expected)
        available[index] = True
    return (
        result,
        available,
        {
            "available": bool(np.any(available)),
            "orbits": orbit_count,
            "target_longitude_shift_deg": expected,
            "definition": "interpolated unwrapped longitude shift over the requested orbital phase separation",
        },
    )


def _core_features(
    state: np.ndarray, mu: float, radius: float, circular_threshold: float, equatorial_threshold_deg: float
) -> tuple[dict[str, float | None], dict[str, bool]]:
    r = state[:3]
    v = state[3:]
    coe = rv_to_coe_eci(r, v, mu_km3_s2=mu)
    r_norm = float(np.linalg.norm(r))
    if not (coe.a_km > 0 and 0 <= coe.ecc < 1):
        raise ValueError("Orbital features require bound nondegenerate Earth orbits")
    period = 2.0 * math.pi * math.sqrt(float(coe.a_km) ** 3 / mu)
    inc = float(coe.inc_deg)
    near_circular = float(coe.ecc) <= circular_threshold
    near_equatorial = min(abs(inc), abs(180.0 - inc)) <= equatorial_threshold_deg
    raan: float | None = None if near_equatorial else float(coe.raan_deg)
    argp: float | None = None if near_circular or near_equatorial else float(coe.argp_deg)
    # Nonsingular angular replacements.  They use the state vectors directly
    # so they remain meaningful at the element singularities.
    h = np.cross(r, v)
    h_hat = h / np.linalg.norm(h)
    node = np.cross(np.array([0.0, 0.0, 1.0]), h)
    node_norm = float(np.linalg.norm(node))
    if near_circular and not near_equatorial and node_norm > 0.0:
        n_hat = node / node_norm
        q_hat = np.cross(h_hat, n_hat)
        arg_lat = math.degrees(math.atan2(float(np.dot(r, q_hat)), float(np.dot(r, n_hat)))) % 360.0
    else:
        arg_lat = None
    e_vec = ((float(np.dot(v, v)) - mu / r_norm) * r - float(np.dot(r, v)) * v) / mu
    e_norm = float(np.linalg.norm(e_vec))
    if near_circular and near_equatorial:
        true_long = math.degrees(math.atan2(float(r[1]), float(r[0]))) % 360.0
    else:
        true_long = None
    if near_equatorial and not near_circular:
        longitude_peri = math.degrees(math.atan2(float(e_vec[1]), float(e_vec[0]))) % 360.0 if e_norm > 0.0 else None
    else:
        longitude_peri = None
    return {
        "semi_major_axis_km": float(coe.a_km),
        "eccentricity": float(coe.ecc),
        "inclination_deg": inc,
        "raan_deg": raan,
        "argument_of_periapsis_deg": argp,
        "true_anomaly_deg": None if near_circular else float(coe.true_anomaly_deg),
        "argument_of_latitude_deg": arg_lat,
        "true_longitude_deg": true_long,
        "longitude_of_periapsis_deg": longitude_peri,
        "period_s": period,
        "altitude_km": r_norm - radius,
    }, {
        "near_circular": near_circular,
        "near_equatorial": near_equatorial,
    }


def _feature_vector(state: np.ndarray, mu: float, radius: float) -> np.ndarray:
    values, _ = _core_features(state, mu, radius, 1e-10, 1e-10)
    return np.array(
        [values[name] if values[name] is not None else np.nan for name in _UNCERTAINTY_FEATURES], dtype=float
    )


def _crossings(times, latitudes, longitudes, inclinations, threshold, gaps, periods):
    """Interpolate only bracketed ascending equator crossings on the sampled track."""
    longitude = [None] * len(times)
    epochs = [None] * len(times)
    for i in range(1, len(times)):
        j = i - 1
        if j in gaps or not latitudes[j] < 0 <= latitudes[i] or times[i] - times[j] >= periods[j] / 2:
            continue
        if any(min(inc, 180.0 - inc) <= threshold for inc in inclinations[j : i + 1]):
            continue
        fraction = -latitudes[j] / (latitudes[i] - latitudes[j])
        epochs[i] = float(times[j] + fraction * (times[i] - times[j]))
        longitude[i] = float(_wrap_angle_deg(longitudes[j] + fraction * _wrap_angle_deg(longitudes[i] - longitudes[j])))
    return epochs, longitude


def _uncertainty(states: np.ndarray, covariances: np.ndarray, mu: float, radius: float) -> dict[str, Any]:
    n, _, _ = covariances.shape
    k = len(_UNCERTAINTY_FEATURES)
    output = np.full((n, k, k), np.nan, dtype=float)
    sigma = np.full((n, k), np.nan, dtype=float)
    for row in range(n):
        covariance = covariances[row]
        if not np.all(np.isfinite(covariance)):
            continue
        jacobian = np.zeros((k, 6), dtype=float)
        for column in range(6):
            step = max(abs(float(states[row, column])) * 1e-7, 1e-6 if column < 3 else 1e-9)
            plus = states[row].copy()
            minus = states[row].copy()
            plus[column] += step
            minus[column] -= step
            try:
                jacobian[:, column] = (_feature_vector(plus, mu, radius) - _feature_vector(minus, mu, radius)) / (
                    2.0 * step
                )
            except ValueError:
                jacobian[:, column] = np.nan
        if np.all(np.isfinite(jacobian)):
            feature_cov = jacobian @ covariance @ jacobian.T
            feature_cov = 0.5 * (feature_cov + feature_cov.T)
            output[row] = feature_cov
            sigma[row] = np.sqrt(np.maximum(np.diag(feature_cov), 0.0))
    return {
        "feature_names": list(_UNCERTAINTY_FEATURES),
        "covariance": np.where(np.isfinite(output), output, None).tolist(),
        "sigma": np.where(np.isfinite(sigma), sigma, None).tolist(),
        "method": "finite_difference_state_jacobian",
        "state_units": ["km", "km", "km", "km/s", "km/s", "km/s"],
    }


def orbital_features(request: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-compatible orbital feature time series.

    Required request keys are ``epoch_utc``, ``times_s`` and ``states``.  The
    states are Earth-centred EME2000 Cartesian rows ``[x,y,z,vx,vy,vz]`` in
    km and km/s.  Optional ``covariances`` and ``reference_states`` use the
    same row ordering.  No extrapolation is performed across gaps.
    """
    if not isinstance(request, dict):
        raise ValueError("orbital_features request must be an object.")
    _reject_unknown(
        request,
        {
            "epoch_utc",
            "times_s",
            "states",
            "frame",
            "mu_km3_s2",
            "earth_radius_km",
            "options",
            "frame_context",
            "covariances",
            "reference_states",
        },
        name="request",
    )
    for key in ("epoch_utc", "times_s", "states"):
        if key not in request:
            raise ValueError(f"orbital_features request requires {key!r}.")
    frame = str(request.get("frame", "EME2000")).strip().upper()
    if frame != "EME2000":
        raise ValueError("orbital_features currently requires frame='EME2000'.")
    epoch = parse_time(str(request["epoch_utc"]), "UTC")
    times = _as_float_array(request["times_s"], name="times_s").reshape(-1)
    states = _as_float_array(request["states"], name="states")
    if times.size == 0:
        raise ValueError("times_s must contain at least one sample.")
    if states.shape != (times.size, 6):
        raise ValueError(f"states must have shape ({times.size}, 6); got {states.shape}.")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must be strictly increasing.")
    if np.any(np.linalg.norm(states[:, :3], axis=1) <= 0.0):
        raise ValueError("states position norms must be positive.")
    options = request.get("options", {})
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object.")
    _reject_unknown(
        options,
        {
            "circular_eccentricity_threshold",
            "equatorial_inclination_threshold_deg",
            "gap_factor",
            "repeat_target",
            "solar_convention",
            "smoothing_window_s",
        },
        name="options",
    )
    mu = _number(request.get("mu_km3_s2", EARTH_MU_KM3_S2), name="mu_km3_s2")
    radius = _number(request.get("earth_radius_km", EARTH_RADIUS_KM), name="earth_radius_km")
    if not math.isfinite(mu) or mu <= 0.0 or not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("mu_km3_s2 and earth_radius_km must be finite and positive.")
    circular_threshold = _number(
        options.get("circular_eccentricity_threshold", 1e-6), name="circular_eccentricity_threshold"
    )
    equatorial_threshold_deg = _number(
        options.get("equatorial_inclination_threshold_deg", 1e-4), name="equatorial_inclination_threshold_deg"
    )
    if circular_threshold < 0.0 or equatorial_threshold_deg < 0.0:
        raise ValueError("singularity thresholds must be non-negative.")
    if "smoothing_window_s" in options and options["smoothing_window_s"] is not None:
        if _number(options["smoothing_window_s"], name="smoothing_window_s") < 0.0:
            raise ValueError("smoothing_window_s must be non-negative.")

    frames = request.get("frame_context", {})
    if not isinstance(frames, dict):
        raise ValueError("frame_context must be an object.")
    _reject_unknown(
        frames,
        {
            "model",
            "frame_model",
            "eop_path",
            "eop_extrapolation",
            "time_scale_model",
            "tt_minus_utc_s",
            "dat_s",
            "dut1_s",
            "xp_arcsec",
            "yp_arcsec",
            "ddpsi_rad",
            "ddeps_rad",
            "jd_utc_start",
        },
        name="frame_context",
    )
    for numeric_key in (
        "tt_minus_utc_s",
        "dat_s",
        "dut1_s",
        "xp_arcsec",
        "yp_arcsec",
        "ddpsi_rad",
        "ddeps_rad",
        "jd_utc_start",
    ):
        if numeric_key in frames and frames[numeric_key] is not None:
            _number(frames[numeric_key], name=f"frame_context.{numeric_key}")
    jd_start = epoch_julian_date(epoch, "UTC")
    frame_context = frame_context_from_mapping(frames, jd_utc_start=jd_start, source="orbint.orbital_features")
    lat, lon, ground_alt = ground_track_from_eci_history(states[:, :3], times, frame_context=frame_context)
    jd_rows = jd_start + times / _SECONDS_PER_DAY
    solar = np.empty(times.size, dtype=float)
    solar_convention = str(options.get("solar_convention", "apparent_sidereal_enhanced_sun"))
    if solar_convention != "apparent_sidereal_enhanced_sun":
        raise ValueError("options.solar_convention must be 'apparent_sidereal_enhanced_sun'.")
    for i, jd in enumerate(jd_rows):
        sidereal = apparent_sidereal_time_hpop_like(
            float(jd),
            frame_context.eop_path,
            dut1_s=frame_context.dut1_s,
            dat_s=frame_context.dat_s,
            tt_minus_utc_s=frame_context.tt_minus_utc_s,
            ddpsi_rad=frame_context.ddpsi_rad,
            ddeps_rad=frame_context.ddeps_rad,
            eop_extrapolation=frame_context.eop_extrapolation,
        )
        sun_ra = math.atan2(*reversed(sun_position_eci_km_enhanced(float(jd))[:2]))
        hour_angle = (float(sidereal) + math.radians(float(lon[i])) - sun_ra + math.pi) % (2.0 * math.pi) - math.pi
        solar[i] = (12.0 + hour_angle * 12.0 / math.pi) % 24.0

    rows: list[dict[str, float | None]] = []
    singularities: list[dict[str, bool]] = []
    for state in states:
        feature_row, flags = _core_features(state, mu, radius, circular_threshold, equatorial_threshold_deg)
        rows.append(feature_row)
        singularities.append(flags)
    features: dict[str, list[float | None]] = {name: [_json_value(row.get(name)) for row in rows] for name in rows[0]}
    dt = np.diff(times)
    median_dt = float(np.median(dt)) if dt.size else None
    gap_factor = _number(options.get("gap_factor", 3.0), name="gap_factor")
    if not math.isfinite(gap_factor) or gap_factor <= 1.0:
        raise ValueError("options.gap_factor must be finite and greater than 1.")
    gap_indices = [int(i) for i, delta in enumerate(dt) if median_dt is not None and delta > gap_factor * median_dt]
    gaps = set(gap_indices)
    crossing_times, node_lon = _crossings(
        times, lat, lon, features["inclination_deg"], equatorial_threshold_deg, gaps, features["period_s"]
    )
    features.update(
        {
            "ground_latitude_deg": [_json_value(x) for x in lat],
            "ground_longitude_deg": [_json_value(x) for x in lon],
            "ground_altitude_km": [_json_value(x) for x in ground_alt],
            "local_solar_time_h": [_json_value(x) for x in solar],
            "node_crossing_longitude_deg": node_lon,
        }
    )
    repeat, repeat_mask, repeat_meta = _repeat_error(
        times, lon, np.asarray(features["period_s"], dtype=float), options, gaps
    )
    features["ground_track_repeat_error_deg"] = [_json_value(x) for x in repeat]
    reference = request.get("reference_states")
    reference_departures: dict[str, list[float | None]] | None = None
    if reference is not None:
        ref_states = _as_float_array(reference, name="reference_states")
        if ref_states.shape != states.shape:
            raise ValueError(f"reference_states must have shape {states.shape}; got {ref_states.shape}.")
        ref_lat, ref_lon, ref_ground_alt = ground_track_from_eci_history(
            ref_states[:, :3], times, frame_context=frame_context
        )
        ref_solar = np.empty(times.size, dtype=float)
        for i, (jd, ref_longitude) in enumerate(zip(jd_rows, ref_lon)):
            sidereal = apparent_sidereal_time_hpop_like(
                float(jd),
                frame_context.eop_path,
                dut1_s=frame_context.dut1_s,
                dat_s=frame_context.dat_s,
                tt_minus_utc_s=frame_context.tt_minus_utc_s,
                ddpsi_rad=frame_context.ddpsi_rad,
                ddeps_rad=frame_context.ddeps_rad,
                eop_extrapolation=frame_context.eop_extrapolation,
            )
            sun_ra = math.atan2(*reversed(sun_position_eci_km_enhanced(float(jd))[:2]))
            hour_angle = (float(sidereal) + math.radians(float(ref_longitude)) - sun_ra + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            ref_solar[i] = (12.0 + hour_angle * 12.0 / math.pi) % 24.0
        ref_rows = [
            _core_features(state, mu, radius, circular_threshold, equatorial_threshold_deg)[0] for state in ref_states
        ]
        _, ref_node_lon = _crossings(
            times,
            ref_lat,
            ref_lon,
            [r["inclination_deg"] for r in ref_rows],
            equatorial_threshold_deg,
            gaps,
            [r["period_s"] for r in ref_rows],
        )
        reference_departures = {}
        for name in features:
            if name == "ground_track_repeat_error_deg":
                continue
            if name == "ground_latitude_deg":
                reference_departures[name] = [_json_value(float(a) - float(b)) for a, b in zip(lat, ref_lat)]
            elif name == "ground_longitude_deg":
                reference_departures[name] = [
                    _json_value(_wrap_angle_deg(float(a) - float(b))) for a, b in zip(lon, ref_lon)
                ]
            elif name == "ground_altitude_km":
                reference_departures[name] = [
                    _json_value(float(a) - float(b)) for a, b in zip(ground_alt, ref_ground_alt)
                ]
            elif name == "local_solar_time_h":
                reference_departures[name] = [
                    _json_value((float(a) - float(b) + 12.0) % 24.0 - 12.0) for a, b in zip(solar, ref_solar)
                ]
            elif name == "node_crossing_longitude_deg":
                reference_departures[name] = [
                    _json_value(_angle_delta(features[name][i], ref_node_lon[i])) for i in range(times.size)
                ]
            elif name in rows[0]:
                reference_departures[name] = [
                    _json_value(
                        _angle_delta(features[name][i], ref_rows[i].get(name))
                        if name in _ANGLE_FEATURES
                        else (
                            None
                            if features[name][i] is None or ref_rows[i].get(name) is None
                            else float(features[name][i]) - float(ref_rows[i][name])
                        )
                    )
                    for i in range(times.size)
                ]
    covariances = request.get("covariances")
    uncertainty = None
    if covariances is not None:
        cov = _as_float_array(covariances, name="covariances")
        if cov.shape != (times.size, 6, 6):
            raise ValueError(f"covariances must have shape ({times.size}, 6, 6); got {cov.shape}.")
        if not np.allclose(cov, np.swapaxes(cov, 1, 2), atol=1e-12, rtol=0.0):
            raise ValueError("covariances must be symmetric.")
        if np.any(np.linalg.eigvalsh(cov) < -1e-10):
            raise ValueError("covariances must be positive semidefinite.")
        uncertainty = _uncertainty(states, cov, mu, radius)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "epoch_utc": _epoch_text(epoch),
        "times_s": times.tolist(),
        "states": states.tolist(),
        "frame": "EME2000",
        "center": "Earth",
        "state_units": {"position": "km", "velocity": "km/s"},
        "features": features,
        "ascending_crossing_times_s": crossing_times,
        "sample_altitude_km": dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                np.percentile(features["altitude_km"], [0, 5, 50, 95, 100]).tolist(),
                strict=True,
            )
        ),
        "validity": {
            "near_circular": [bool(item["near_circular"]) for item in singularities],
            "near_equatorial": [bool(item["near_equatorial"]) for item in singularities],
            "ground_track_repeat_error": repeat_mask.tolist(),
            "gaps": [{"after_index": index, "duration_s": float(dt[index])} for index in gap_indices],
        },
        "metadata": {
            "element_convention": "osculating Earth-centered two-body elements",
            "reference_surface": f"spherical Earth radius {radius:g} km",
            "solar_convention": solar_convention,
            "smoothing_window_s": options.get("smoothing_window_s"),
            "circular_eccentricity_threshold": circular_threshold,
            "equatorial_inclination_threshold_deg": equatorial_threshold_deg,
            "frame_context": frame_context.to_receipt()
            if hasattr(frame_context, "to_receipt")
            else {"model": frame_context.model},
            "repeat_error": repeat_meta,
            "median_sample_interval_s": median_dt,
        },
    }
    if uncertainty is not None:
        uncertainty["coverage"] = (
            "Core orbital features only. Ground-track, local-solar-time, node-longitude, "
            "repeat-error, and reference-departure uncertainty are not propagated."
        )
        result["uncertainty"] = uncertainty
        result["covariances"] = cov.tolist()
    if reference_departures is not None:
        result["reference_signed_departures"] = reference_departures
        result["reference_states"] = _as_float_array(reference, name="reference_states").tolist()
    result["digest_sha256"] = _canonical_digest({key: value for key, value in result.items() if key != "digest_sha256"})
    return result


__all__ = ["SCHEMA", "orbital_features"]
