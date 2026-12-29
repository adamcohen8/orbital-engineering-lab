from __future__ import annotations

import math

import numpy as np

from sim.dynamics.orbit.environment import EARTH_RADIUS_KM, SUN_RADIUS_KM
from sim.dynamics.orbit.epoch import AU_KM, resolve_sun_position_eci_km

_WGS84_FLATTENING = 1.0 / 298.257223563


def _is_finite_vector3(vector: np.ndarray) -> bool:
    x, y, z = vector
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)


def _clip_trig_argument(value: float) -> float:
    return min(max(value, -1.0), 1.0)


def ellipsoid_limb_angle(r_fixed_km, sun_fixed_km, equatorial_radius_km, flattening=_WGS84_FLATTENING):
    """Apparent limb in the observer/centre/Sun plane of an oblate Earth.

    Intersect the ellipsoid quadratic with that plane, then solve the tangent
    condition r.T Q limb = 1. The positive transverse root faces the Sun.
    The disc-overlap approximation remains the same as the conical model.
    """
    try:
        r = np.asarray(r_fixed_km, dtype=float)
        sun = np.asarray(sun_fixed_km, dtype=float)
        radius = float(equatorial_radius_km)
        flatten = float(flattening)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("limb geometry inputs must be numeric.") from exc
    if r.shape != (3,) or sun.shape != (3,) or not _is_finite_vector3(r) or not _is_finite_vector3(sun):
        raise ValueError("limb geometry vectors must contain exactly three finite values.")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("equatorial_radius_km must be finite and positive.")
    if not math.isfinite(flatten) or not 0.0 <= flatten < 1.0:
        raise ValueError("flattening must be finite and satisfy 0 <= flattening < 1.")
    distance = math.sqrt(float(r.dot(r)))
    if distance <= 0.0:
        raise ValueError("observer position norm must be positive.")
    sun_norm = math.sqrt(float(sun.dot(sun)))
    if sun_norm <= 0.0:
        raise ValueError("Sun position norm must be positive.")
    u = r / distance
    transverse = sun - float(sun.dot(u)) * u
    transverse_norm = math.sqrt(float(transverse.dot(transverse)))
    if transverse_norm <= 1e-12 * max(sun_norm, 1.0):
        axis = np.eye(3)[int(np.argmin(abs(u)))]
        transverse = axis - float(axis.dot(u)) * u
        transverse_norm = math.sqrt(float(transverse.dot(transverse)))
    v = transverse / transverse_norm
    q = np.array([1.0, 1.0, (1.0 - flatten) ** -2]) / radius**2
    weighted_u = u * q
    a, b, c = float(weighted_u.dot(u)), float(weighted_u.dot(v)), float((v * q).dot(v))
    radial_scale = a * distance**2
    if radial_scale <= 1.0:
        return float(np.pi / 2)
    y = float(np.sqrt((1.0 - 1.0 / radial_scale) / (c - b * b / a)))
    x = (1.0 / distance - b * y) / a
    return math.atan2(y, distance - x)


def _resolve_sun_position_eci_km(env: dict, t_s: float) -> np.ndarray:
    if "sun_pos_eci_km" in env and "sun_ephemeris_time_s" not in env and "sun_ephemeris_eci_km" not in env:
        sun = np.asarray(env["sun_pos_eci_km"], dtype=float)
        if sun.shape != (3,) or not _is_finite_vector3(sun):
            raise ValueError("sun_pos_eci_km must contain exactly three finite values.")
        return sun.copy()
    # An unrelated Moon history must not restrict sunlight coverage. Surface
    # provider errors instead of silently changing the direction of sunlight.
    sun = resolve_sun_position_eci_km(env, t_s)
    if np.linalg.norm(sun) > 0.0:
        return sun
    sun_dir = np.asarray(env.get("sun_dir_eci", (1.0, 0.0, 0.0)), dtype=float)
    if sun_dir.shape != (3,) or not _is_finite_vector3(sun_dir):
        raise ValueError("sun_dir_eci must contain exactly three finite values.")
    n = math.sqrt(float(sun_dir.dot(sun_dir)))
    if n <= 0.0:
        return np.array([AU_KM, 0.0, 0.0], dtype=float)
    return (sun_dir / n) * AU_KM


def resolve_srp_geometry(r_sc_eci_km: np.ndarray, t_s: float, env: dict) -> dict[str, object]:
    r_sc = np.asarray(r_sc_eci_km, dtype=float).reshape(3)
    if not _is_finite_vector3(r_sc):
        raise ValueError("r_sc_eci_km must contain exactly three finite values.")
    r_norm = math.sqrt(float(r_sc.dot(r_sc)))

    r_sun = _resolve_sun_position_eci_km(env, t_s)
    sun_norm = math.sqrt(float(r_sun.dot(r_sun)))

    rho = r_sun - r_sc
    rho_norm = math.sqrt(float(rho.dot(rho)))
    if rho_norm > 0.0:
        sun_dir_sc_eci = rho / rho_norm
        distance_scale = float((AU_KM / rho_norm) ** 2)
    else:
        sun_dir_sc_eci = np.zeros(3, dtype=float)
        distance_scale = 1.0

    return {
        "r_sc_eci_km": r_sc,
        "r_sc_norm_km": r_norm,
        "sun_pos_eci_km": r_sun,
        "sun_pos_norm_km": sun_norm,
        "rho_sc_to_sun_km": rho,
        "rho_norm_km": rho_norm,
        "sun_dir_sc_eci": sun_dir_sc_eci,
        "distance_scale": distance_scale,
    }


def _finite_disc_illumination(alpha: float, beta: float, gamma: float) -> float:
    """Return the visible fraction of the solar disc after circular overlap."""

    if beta <= 0.0:
        return 1.0
    if gamma >= alpha + beta:
        return 1.0
    if alpha > beta and gamma <= alpha - beta:
        return 0.0
    if beta > alpha and gamma <= beta - alpha:
        return float(max(0.0, 1.0 - (alpha * alpha) / (beta * beta)))
    if gamma <= 0.0:
        return 0.0 if alpha >= beta else float(max(0.0, 1.0 - (alpha * alpha) / (beta * beta)))

    # Four times the area of the triangle of centers and a limb intersection.
    # atan2 retains the small angles lost by acos near either contact. The
    # visible crescent is the solar segment minus the terrestrial segment.
    total = alpha + beta
    diff = alpha - beta
    area4 = math.sqrt((total - gamma) * (total + gamma) * (gamma - diff) * (gamma + diff))
    solar = math.atan2(area4, diff * total - gamma * gamma)
    earth = math.atan2(area4, diff * total + gamma * gamma)
    solar_segment = solar - 0.5 * math.sin(2.0 * solar)
    earth_segment = earth - 0.5 * math.sin(2.0 * earth)
    illumination = (solar_segment - (alpha / beta) ** 2 * earth_segment) / math.pi
    return min(max(illumination, 0.0), 1.0)


def _disc_separation(r: np.ndarray, sun_dir: np.ndarray) -> float:
    # At the umbra apex the normalized dot can round to one for distinct rays.
    x = r[1] * sun_dir[2] - r[2] * sun_dir[1]
    y = r[2] * sun_dir[0] - r[0] * sun_dir[2]
    z = r[0] * sun_dir[1] - r[1] * sun_dir[0]
    return math.atan2(math.sqrt(x * x + y * y + z * z), -float(np.dot(r, sun_dir)))


def _cylindrical_shadow(r: np.ndarray, sun: np.ndarray, sun_norm: float, radius: float) -> float:
    """Exterior observer. Use perpendicular distance directly to avoid cancellation."""
    if sun_norm <= 0.0 or np.dot(r, sun) >= 0.0:
        return 1.0
    cross = np.cross(r, sun / sun_norm)
    return 0.0 if np.dot(cross, cross) < radius * radius else 1.0


def srp_shadow_factor(
    r_sc_eci_km: np.ndarray,
    t_s: float,
    env: dict,
    earth_radius_km: float = EARTH_RADIUS_KM,
    sun_radius_km: float = SUN_RADIUS_KM,
    srp_geometry: dict[str, object] | None = None,
) -> float:
    """
    Returns illumination factor in [0, 1] for SRP.

    - 1.0: full sunlight
    - 0.0: full umbra
    - (0,1): penumbra transition
    """
    model = str(env.get("srp_shadow_model", "conical")).lower()
    if model in ("none", "off", "disabled"):
        return 1.0

    geometry = resolve_srp_geometry(r_sc_eci_km, t_s, env) if srp_geometry is None else srp_geometry
    r_sc = np.asarray(geometry["r_sc_eci_km"], dtype=float)
    r_norm = float(geometry["r_sc_norm_km"])
    oblate = model == "conical_ellipsoid"
    if r_norm <= earth_radius_km and (not oblate or r_norm == 0.0):
        return 0.0

    rho_norm = float(geometry["rho_norm_km"])
    r_sun = np.asarray(geometry["sun_pos_eci_km"], dtype=float)
    sun_norm = float(geometry["sun_pos_norm_km"])

    if model in ("cylindrical", "cylinder"):
        return _cylindrical_shadow(r_sc, r_sun, sun_norm, earth_radius_km)

    earth_ratio = earth_radius_km / r_norm
    r_fixed = None
    if oblate and r_norm <= earth_radius_km:
        r_fixed, r_sun_fixed = _shadow_geometry_fixed(r_sc, r_sun, t_s, env)
        polar_radius_km = earth_radius_km * (1.0 - _WGS84_FLATTENING)
        scaled = r_fixed / np.array([earth_radius_km, earth_radius_km, polar_radius_km])
        if float(np.dot(scaled, scaled)) <= 1.0:
            return 0.0
    if rho_norm <= 0.0 or rho_norm < r_norm:
        return 1.0

    u_sun = np.asarray(geometry["sun_dir_sc_eci"], dtype=float)
    sun_ratio = sun_radius_km / rho_norm
    cos_gamma = float(-np.dot(r_sc / r_norm, u_sun))
    # The enclosing sphere bounds the oblate limb. When both discs fit within
    # a right angle and their centers are at least that far apart, they cannot overlap.
    if cos_gamma <= 0.0 and earth_ratio**2 + sun_ratio**2 <= 1.0:
        return 1.0

    if oblate:
        if r_fixed is None:
            r_fixed, r_sun_fixed = _shadow_geometry_fixed(r_sc, r_sun, t_s, env)
        alpha = ellipsoid_limb_angle(r_fixed, r_sun_fixed, earth_radius_km)
    else:
        alpha = float(np.arcsin(_clip_trig_argument(earth_ratio)))
    beta = float(np.arcsin(_clip_trig_argument(sun_ratio)))
    gamma = _disc_separation(r_sc, u_sun)
    return _finite_disc_illumination(alpha, beta, gamma)


def _shadow_geometry_fixed(
    r_sc: np.ndarray, r_sun: np.ndarray, t_s: float, env: dict
) -> tuple[np.ndarray, np.ndarray]:
    from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context, frame_context_from_environment

    rotation = eci_to_ecef_rotation_context(t_s, frame_context_from_environment(env))
    return rotation @ r_sc, rotation @ r_sun
