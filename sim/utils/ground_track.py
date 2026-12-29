from __future__ import annotations

import warnings

import numpy as np

from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.orbit.frames import (
    FRAME_MODEL_SIMPLE_GMST,
    FrameContext,
    eci_to_ecef_rotation_context,
    frame_context_from_mapping,
)


def ground_track_from_eci_history(
    r_eci_hist_km: np.ndarray,
    t_s: np.ndarray,
    jd_utc_start: float | None = None,
    frame_context: FrameContext | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert ECI position history into geocentric latitude/longitude ground track.

    Returns:
    - lat_deg: geocentric latitude in degrees [-90, 90]
    - lon_deg: longitude in degrees [-180, 180]
    - alt_km: radial altitude above spherical Earth [km]
    """
    r_hist = np.array(r_eci_hist_km, dtype=float)
    tt = np.array(t_s, dtype=float).reshape(-1)
    if r_hist.ndim != 2 or r_hist.shape[1] != 3:
        raise ValueError("r_eci_hist_km must be shape (N, 3).")
    if r_hist.shape[0] != tt.size:
        raise ValueError("t_s length must match r_eci_hist_km length.")

    n = tt.size
    lat = np.zeros(n)
    lon = np.zeros(n)
    alt = np.zeros(n)
    frame_ctx = frame_context or frame_context_from_mapping({}, jd_utc_start=jd_utc_start, source="ground_track")
    if n and frame_ctx.model == FRAME_MODEL_SIMPLE_GMST:
        warnings.warn(
            "Ground track uses simple_gmst, which omits precession and nutation. For J2000 ECI "
            "histories, including OGP, this can displace the track by tens of kilometers. "
            "For an epoch-referenced track, set simulator.initial_jd_utc and configure "
            "iau76_80_eop with an EOP file or manual Earth-orientation values.",
            UserWarning,
            stacklevel=2,
        )
    for k in range(n):
        # This routine always consumes ECI samples and emits ECEF samples.
        # Resolve that fixed route directly instead of re-normalizing the two
        # frame names through the general transform dispatcher for every row.
        r_ecef = eci_to_ecef_rotation_context(float(tt[k]), frame_ctx) @ r_hist[k, :]
        r_norm = float(np.linalg.norm(r_ecef))
        if r_norm <= 0.0:
            lat[k] = 0.0
            lon[k] = 0.0
            alt[k] = -EARTH_RADIUS_KM
            continue
        x, y, z = r_ecef
        lat[k] = np.degrees(np.arctan2(z, np.hypot(x, y)))
        lon[k] = np.degrees(np.arctan2(y, x))
        alt[k] = r_norm - EARTH_RADIUS_KM

    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat, lon, alt


def split_ground_track_dateline(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    jump_threshold_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Insert NaNs at large longitude jumps to avoid map lines crossing the plot.
    """
    lon, lat, _ = _split_ground_track_dateline(lon_deg, lat_deg, jump_threshold_deg)
    return lon, lat


def _split_ground_track_dateline(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    jump_threshold_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the split line and the rendered index of each source sample."""

    lon = np.array(lon_deg, dtype=float).reshape(-1)
    lat = np.array(lat_deg, dtype=float).reshape(-1)
    if lon.size != lat.size:
        raise ValueError("lon_deg and lat_deg must have same length.")
    if lon.size == 0:
        return lon, lat, np.array([], dtype=int)
    thr = float(abs(jump_threshold_deg))
    try:
        with np.errstate(invalid="raise", over="raise"):
            jumps = np.abs(np.diff(lon)) > thr
    except FloatingPointError:
        # Replay exceptional inputs (e.g. inf - inf) with the caller's
        # original scalar warning and error policy.
        jumps = np.fromiter(
            (abs(float(lon[k] - lon[k - 1])) > thr for k in range(1, lon.size)),
            dtype=bool,
            count=lon.size - 1,
        )

    sample_indices = np.arange(lon.size, dtype=int)
    if not jumps.any():
        return lon.copy(), lat.copy(), sample_indices

    # Each preceding jump inserts one extra slot before the sample.
    sample_indices[1:] += np.cumsum(jumps, dtype=int)
    out_lon = np.full(sample_indices[-1] + 1, np.nan)
    out_lat = np.full_like(out_lon, np.nan)
    out_lon[sample_indices] = lon
    out_lat[sample_indices] = lat
    return out_lon, out_lat, sample_indices
