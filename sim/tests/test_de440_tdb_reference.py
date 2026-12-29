"""Independent clock checks for DE440 evaluation at the geocenter."""

import erfa
import numpy as np
import pytest

from sim.dynamics.orbit.de440_hpop import _tdb_correction_s

# Direct evaluation of USNO Circular 179, p. 15, eq. (2.6), in microseconds.
# https://aa.usno.navy.mil/downloads/Circular_179.pdf#page=29
# At J2000 the seventh term must vanish. Later samples test its linear amplitude.
_CONTROLS = [
    (0.0, -95.757434861),
    (0.1, -89.693426205),
    (0.25, -91.826416339),
    (0.5, -79.700248342),
]


@pytest.mark.parametrize("centuries, expected_us", _CONTROLS)
def test_de440_periodic_terms(centuries, expected_us):
    assert _tdb_correction_s(centuries) * 1e6 == pytest.approx(expected_us, abs=1e-8)


def test_de440_clock_against_erfa_geocentric_series():
    # Sample daily at noon TT in 2000–2049. Zero observer offsets suppress
    # topocentric terms, so UT1 does not enter this independent comparison.
    days = np.arange(18263, dtype=float)
    expected_s = erfa.dtdb(2451545.0, days, 0.0, 0.0, 0.0, 0.0)
    actual_s = np.array([_tdb_correction_s(day / 36525.0) for day in days])
    # Circular 179 quotes about 10 us for this truncated approximation.
    np.testing.assert_allclose(actual_s, expected_s, rtol=0.0, atol=10e-6)


@pytest.mark.parametrize("centuries, expected_us", _CONTROLS)
def test_native_planetary_time_argument(centuries, expected_us):
    from oel_rust_orbit import ONPEarthPlanets

    # A linear Chebyshev basis over two days encodes elapsed TDB seconds
    # in x (1 km/s). The fixed y coordinate avoids a singular geometry.
    day = centuries * 36525.0
    zero = [day - 1, 2, 1, 0, 0, 0]
    body = [day - 1, 2, 2, 0, 86400, 1e8, 0, 0, 0]
    model = ONPEarthPlanets([day, 1.0], [zero, zero, body])
    position, _ = model.sample(0.0, [7000.0, 0.0, 0.0])[0]
    # One ULP at day 18262.5 is 0.315 us. Allow half for rounding to days.
    assert position[0] * 1e6 == pytest.approx(expected_us, abs=0.16)


def test_accelerated_sun_time_argument():
    from sim.acceleration.kernels.de440 import de440_sun_moon_from_utc_kernel

    # Same 1 km/s clock probe. This path rounds to a full Julian date.
    # At J2000 noon UTC, TT is 64.184 s ahead and eq. (2.6) gives the
    # correction below. Omitting T shifts the rounded epoch by one JD ULP.
    jd = 2451545.0
    expected_jd = jd + (64.184 - 95.736061219e-6) / 86400.0
    grid = (2, 1, 2.0, np.array([jd - 1]), np.array([jd + 1]))
    zero = np.zeros((1, 2))
    origin = (*grid, zero, zero, zero)
    ramp = (*grid, np.array([[0.0, 86400.0]]), zero, zero)
    sun, _, *_ = de440_sun_moon_from_utc_kernel(jd, 32.0, 81.3, *origin, *origin, *ramp)
    assert sun[0] == pytest.approx((expected_jd - jd) * 86400.0, abs=1e-9)
