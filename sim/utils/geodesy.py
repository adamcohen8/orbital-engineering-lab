from __future__ import annotations

import math

import numpy as np

WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_B_KM = WGS84_A_KM * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef_km(lat_deg: float, lon_deg: float, alt_km: float) -> np.ndarray:
    return geodetic_to_fixed_km(lat_deg, lon_deg, alt_km, WGS84_A_KM, WGS84_E2)


def geodetic_to_fixed_km(lat_deg, lon_deg, alt_km, equatorial_radius_km, eccentricity_squared):
    lat = np.deg2rad(float(lat_deg))
    lon = np.deg2rad(float(lon_deg))
    alt = float(alt_km)
    s = float(np.sin(lat))
    c = float(np.cos(lat))
    n = equatorial_radius_km / np.sqrt(max(1.0 - eccentricity_squared * s * s, 1e-15))
    x = (n + alt) * c * np.cos(lon)
    y = (n + alt) * c * np.sin(lon)
    z = (n * (1.0 - eccentricity_squared) + alt) * s
    return np.array([x, y, z], dtype=float)


def _ecef_to_geodetic_lat_alt_rad_km(x: float, y: float, z: float) -> tuple[float, float]:
    return fixed_lat_alt_rad_km(x, y, z, WGS84_A_KM, WGS84_B_KM, WGS84_E2)


def fixed_lat_alt_rad_km(x, y, z, a_km, b_km, e2):
    p = float(np.hypot(x, y))
    if p <= 1e-12:
        lat = math.pi / 2.0 if z >= 0.0 else -math.pi / 2.0
        return lat, abs(z) - b_km

    lat = math.atan2(z, p * (1.0 - e2))
    for _ in range(8):
        s = math.sin(lat)
        n = a_km / math.sqrt(max(1.0 - e2 * s * s, 1e-15))
        lat_next = math.atan2(z + e2 * n * s, p)
        if abs(lat_next - lat) <= 1e-13:
            lat = lat_next
            break
        lat = lat_next
    s = math.sin(lat)
    # Project onto the ellipsoid normal to avoid dividing by cos(lat) at a pole.
    alt = p * math.cos(lat) + z * s - a_km * math.sqrt(1.0 - e2 * s * s)
    return lat, alt


def ecef_to_geodetic_altitude_km(r_ecef_km: np.ndarray) -> float:
    """Return only WGS-84 altitude, avoiding unused angle calculations."""
    x, y, z = np.asarray(r_ecef_km, dtype=float).reshape(3)
    _, alt = _ecef_to_geodetic_lat_alt_rad_km(float(x), float(y), float(z))
    return float(alt)


def ecef_to_geodetic_deg_km(r_ecef_km: np.ndarray) -> tuple[float, float, float]:
    x, y, z = np.asarray(r_ecef_km, dtype=float).reshape(3)
    lon = math.atan2(float(y), float(x))
    lat, alt = _ecef_to_geodetic_lat_alt_rad_km(float(x), float(y), float(z))
    return float(np.rad2deg(lat)), float(np.rad2deg(lon)), float(alt)


def ecef_to_enu_rotation(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = np.deg2rad(float(lat_deg))
    lon = np.deg2rad(float(lon_deg))
    slat = float(np.sin(lat))
    clat = float(np.cos(lat))
    slon = float(np.sin(lon))
    clon = float(np.cos(lon))
    return np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=float,
    )


def enu_to_ecef_rotation(lat_deg: float, lon_deg: float) -> np.ndarray:
    return ecef_to_enu_rotation(lat_deg, lon_deg).T
