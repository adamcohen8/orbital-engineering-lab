"""Independent ellipsoid checks in body-fixed coordinates, without frame rotation."""

from itertools import product

import erfa
import numpy as np
import pytest

from sim.acceleration.kernels.geodesy import ecef_to_geodetic_deg_km_kernel
from sim.dynamics.planetary.atmosphere import prepare_atmosphere
from sim.dynamics.planetary.definitions import body_definition
from sim.rust_environment_backend import try_geodetic, try_geodetic_batch
from sim.utils.geodesy import (
    ecef_to_geodetic_altitude_km,
    ecef_to_geodetic_deg_km,
    fixed_lat_alt_rad_km,
    geodetic_to_ecef_km,
    geodetic_to_fixed_km,
)


def test_wgs84_conversions_from_erfa_cartesian_grid():
    # ERFA supplies the Cartesian inputs independently. At orbital heights use
    # the original geodetic angles directly, avoiding any inverse approximation.
    geodetic = np.array(
        list(
            product(
                [-89.99999999, -83, -45, -3, 0, 12, 44, 65, 89.99999999],
                [-180, -127, 0, 89, 179.99999999, 180],
                [-0.439, 0, 1.23, 400, 3500, 20200, 35786, 384400],
            )
        )
    )
    lat, lon, height = geodetic.T
    xyz = erfa.gd2gc(erfa.WGS84, np.radians(lon), np.radians(lat), height * 1000) / 1000
    forward = [geodetic_to_ecef_km(*row) for row in geodetic]
    np.testing.assert_allclose(forward, xyz, rtol=0, atol=1e-9)
    native = try_geodetic_batch(xyz)
    assert native is not None
    for result in (
        native,
        np.array([ecef_to_geodetic_deg_km(r) for r in xyz]),
        np.array([ecef_to_geodetic_deg_km_kernel(r) for r in xyz]),
    ):
        np.testing.assert_allclose(result[:, :2], geodetic[:, :2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result[:, 2], height, rtol=0, atol=1e-9)
    np.testing.assert_allclose([ecef_to_geodetic_altitude_km(r) for r in xyz], height, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "xyz_km",
    [
        [2000.0, 3000.0, 5244.0],  # ERFA t_gc2gd test vector, converted to km.
        [0.0, 0.0, 6357.0],
        [0.0, 0.0, -6356.5],
    ],
)
def test_wgs84_surface_and_polar_axis_against_erfa_inverse(xyz_km):
    xyz = np.array(xyz_km)
    lon, lat, height_m = erfa.gc2gd(erfa.WGS84, xyz * 1000)
    for convert in (try_geodetic, ecef_to_geodetic_deg_km, ecef_to_geodetic_deg_km_kernel):
        result = convert(xyz)
        assert result is not None
        np.testing.assert_allclose(result[0], np.degrees(lat), rtol=0, atol=1e-12)
        if xyz[0] or xyz[1]:  # Longitude is undefined on the polar axis.
            np.testing.assert_allclose(result[1], np.degrees(lon), rtol=0, atol=1e-12)
        np.testing.assert_allclose(result[2], height_m / 1000, rtol=0, atol=1e-10)


def test_mars_reference_atmosphere_ellipsoid_against_erfa():
    atmosphere = prepare_atmosphere(body_definition("mars"), {"model": "mars_reference_table"}, "IAU2000_MARS")
    # The bundled table uses this oblate datum. Include both height limits.
    a, b = 3396.19, 3376.2
    e2 = 1 - (b / a) ** 2
    for lat, height in product([-89.9999999, -65, 30, 75, 90], [135.017, 147.358, 164.937]):
        xyz = erfa.gd2gce(a, (a - b) / a, np.radians(73), np.radians(lat), height)
        forward = geodetic_to_fixed_km(lat, 73, height, a, e2)
        np.testing.assert_allclose(forward, xyz, rtol=0, atol=1e-10)
        phi, altitude = fixed_lat_alt_rad_km(*xyz, a, b, e2)
        np.testing.assert_allclose(phi, np.radians(lat), rtol=0, atol=1e-13)
        np.testing.assert_allclose(altitude, height, rtol=0, atol=1e-10)
        sample = atmosphere.sample(xyz)
        assert sample.within_domain
        np.testing.assert_allclose(sample.altitude_km, height, rtol=0, atol=1e-10)
