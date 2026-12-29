from __future__ import annotations

import math

from sim.earth_reference import EARTH_J2 as EARTH_J2
from sim.earth_reference import EARTH_MU_KM3_S2 as EARTH_MU_KM3_S2
from sim.earth_reference import EARTH_RADIUS_KM as EARTH_RADIUS_KM

EARTH_J3 = -2.53215306e-6
EARTH_J4 = -1.61098761e-6
EARTH_ROT_RATE_RAD_S = 7.2921159e-5
SUN_MU_KM3_S2 = 132712440041.279419
SPEED_OF_LIGHT_M_S = 299792458.0
SOLAR_IRRADIANCE_W_M2 = 1361.0
SOLAR_PRESSURE_N_M2 = SOLAR_IRRADIANCE_W_M2 / SPEED_OF_LIGHT_M_S
SUN_RADIUS_KM = 695700.0

# Planetary gravitational parameters (km^3/s^2), matched to HPOP SAT_Const.m.
MOON_MU_KM3_S2 = EARTH_MU_KM3_S2 / 81.3005682214972154
MERCURY_MU_KM3_S2 = 22031.868551
VENUS_MU_KM3_S2 = 324858.592
MARS_MU_KM3_S2 = 42828.375816
JUPITER_MU_KM3_S2 = 126712764.1
SATURN_MU_KM3_S2 = 37940584.8418
URANUS_MU_KM3_S2 = 5794556.4
NEPTUNE_MU_KM3_S2 = 6836527.10058
PLUTO_MU_KM3_S2 = 975.5


def srp_pressure_n_m2(env: dict | None = None) -> float:
    """Return SRP pressure at 1 AU, allowing validation-specific overrides."""

    env = env or {}
    if env.get("srp_pressure_n_m2") is not None:
        key = "srp_pressure_n_m2"
    elif env.get("solar_irradiance_w_m2") is not None:
        key = "solar_irradiance_w_m2"
    else:
        return SOLAR_PRESSURE_N_M2
    value = float(env[key])
    if not math.isfinite(value) or value < 0.0 or isinstance(env[key], bool):
        raise ValueError(f"{key} must be finite and nonnegative.")
    return value if key == "srp_pressure_n_m2" else value / SPEED_OF_LIGHT_M_S
