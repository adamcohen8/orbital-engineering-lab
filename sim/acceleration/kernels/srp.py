"""Optional compiled cannonball solar-radiation-pressure kernel."""

from __future__ import annotations

import math

import numpy as np

from sim.acceleration.optional import njit_or_identity


@njit_or_identity(cache=True, fastmath=False)
def _finite_disc_illumination(alpha: float, beta: float, gamma: float) -> float:
    """Return solar-disc illumination from the apparent-disc overlap area."""

    if beta <= 0.0:
        return 1.0
    if gamma >= alpha + beta:
        return 1.0
    if alpha > beta and gamma <= alpha - beta:
        return 0.0
    if beta > alpha and gamma <= beta - alpha:
        return max(0.0, 1.0 - (alpha * alpha) / (beta * beta))
    if gamma <= 0.0:
        return 0.0 if alpha >= beta else max(0.0, 1.0 - (alpha * alpha) / (beta * beta))

    denominator_earth = 2.0 * gamma * alpha
    denominator_sun = 2.0 * gamma * beta
    earth_argument = (gamma * gamma + alpha * alpha - beta * beta) / denominator_earth
    sun_argument = (gamma * gamma + beta * beta - alpha * alpha) / denominator_sun
    earth_argument = max(-1.0, min(1.0, earth_argument))
    sun_argument = max(-1.0, min(1.0, sun_argument))
    earth_angle = math.acos(earth_argument)
    sun_angle = math.acos(sun_argument)
    radicand = (
        (-gamma + alpha + beta)
        * (gamma + alpha - beta)
        * (gamma - alpha + beta)
        * (gamma + alpha + beta)
    )
    radicand = max(0.0, radicand)
    overlap = (
        alpha * alpha * earth_angle
        + beta * beta * sun_angle
        - 0.5 * math.sqrt(radicand)
    )
    illumination = 1.0 - overlap / (math.pi * beta * beta)
    return max(0.0, min(1.0, illumination))


@njit_or_identity(cache=True, fastmath=False)
def srp_acceleration_kernel(
    r_sc_eci_km: np.ndarray,
    sun_pos_eci_km: np.ndarray,
    mass_kg: float,
    area_m2: float,
    cr: float,
    pressure_n_m2: float,
    au_km: float,
    earth_radius_km: float,
    sun_radius_km: float,
    shadow_model: int,
) -> np.ndarray:
    """Evaluate SRP geometry, eclipse fraction, and acceleration together.

    ``shadow_model`` is 0 for none, 1 for cylindrical, and 2 for conical.
    """

    r_norm2 = float(np.dot(r_sc_eci_km, r_sc_eci_km))
    r_norm = float(math.sqrt(r_norm2)) if r_norm2 > 0.0 else 0.0
    sun_norm2 = float(np.dot(sun_pos_eci_km, sun_pos_eci_km))
    sun_norm = float(math.sqrt(sun_norm2)) if sun_norm2 > 0.0 else 0.0

    rho = sun_pos_eci_km - r_sc_eci_km
    rho_norm2 = float(np.dot(rho, rho))
    rho_norm = float(math.sqrt(rho_norm2)) if rho_norm2 > 0.0 else 0.0
    if rho_norm > 0.0:
        sun_dir_sc_eci = rho / rho_norm
        distance_scale = float((au_km / rho_norm) ** 2)
    else:
        sun_dir_sc_eci = np.zeros(3, dtype=np.float64)
        distance_scale = 1.0

    shadow = 1.0
    if shadow_model != 0:
        if r_norm <= earth_radius_km:
            shadow = 0.0
        elif shadow_model == 1 and sun_norm > 0.0:
            along = float(np.dot(r_sc_eci_km, sun_pos_eci_km / sun_norm))
            if along < 0.0 and r_norm2 - along * along < earth_radius_km * earth_radius_km:
                shadow = 0.0
        elif shadow_model != 1 and rho_norm >= r_norm:
            earth_ratio = earth_radius_km / r_norm
            sun_ratio = sun_radius_km / rho_norm
            cosine = float(-np.dot(r_sc_eci_km / r_norm, sun_dir_sc_eci))
            if cosine > 0.0 or earth_ratio**2 + sun_ratio**2 > 1.0:
                alpha = math.asin(max(-1.0, min(1.0, earth_ratio)))
                beta = math.asin(max(-1.0, min(1.0, sun_ratio)))
                gamma = math.acos(max(-1.0, min(1.0, cosine)))
                shadow = _finite_disc_illumination(alpha, beta, gamma)

    if mass_kg <= 0.0 or area_m2 <= 0.0 or shadow <= 0.0:
        return np.zeros(3, dtype=np.float64)

    direction_norm2 = float(np.dot(sun_dir_sc_eci, sun_dir_sc_eci))
    if direction_norm2 <= 0.0:
        return np.zeros(3, dtype=np.float64)
    if abs(direction_norm2 - 1.0) > 1.0e-12:
        sun_dir_sc_eci = sun_dir_sc_eci / float(math.sqrt(direction_norm2))

    force_n = pressure_n_m2 * distance_scale * cr * area_m2
    acceleration_m_s2 = force_n / mass_kg
    return -(acceleration_m_s2 / 1.0e3) * shadow * sun_dir_sc_eci
