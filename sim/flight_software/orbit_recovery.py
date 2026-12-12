"""Near-equatorial guidance references for the Earth J2 force model.

Velocity units are km/s and radius units are km. ONP owns propagation.
"""

import math

from sim.earth_reference import EARTH_J2, EARTH_MU_KM3_S2, EARTH_RADIUS_KM


def circular_speed(radius_km, *, j2=EARTH_J2):
    return math.sqrt(EARTH_MU_KM3_S2 / radius_km * (1 + 1.5 * j2 * (EARTH_RADIUS_KM / radius_km) ** 2))


def transfer_speed(radius_km, goal_km, radial_km_s, *, j2=EARTH_J2):
    """Tangential speed for the desired outer turning point."""
    if not 0 < radius_km < goal_km:
        raise ValueError("Raise requires positive radius below target")
    r = radius_km
    k = 0.5 * j2 * EARTH_RADIUS_KM**2
    # Cancel the common (goal - r) factor analytically. Near circularization
    # both the potential difference and 1 - (r/goal)**2 lose precision.
    ratio = r / goal_km
    gravity_term = 2 * EARTH_MU_KM3_S2 / r * (1 + k / r**2 * (1 + ratio + ratio**2))
    radial_term = radial_km_s**2 * goal_km / (goal_km - r)
    return math.sqrt(max(0.0, (gravity_term - radial_term) / (1 + ratio)))
