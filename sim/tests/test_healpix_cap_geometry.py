"""Independent geometry checks on the WGS84 equal-area coverage grid."""

import numpy as np
import pytest

from sim.analysis.healpix import (
    healpix_nested_cell_indices,
    healpix_wgs84_centers,
    wgs84_points_to_healpix_nested,
)


@pytest.mark.parametrize("order", [0, 5, 29])
@pytest.mark.parametrize("sign", [1, -1])
def test_cap_vertices_follow_polar_face_and_nested_corner(order, sign):
    # Astropy HEALPix, cextern/astrometry.net/healpix.c, xyztohp and
    # healpixl_xy_to_nested. At |z|=2/3 each quarter-turn starts a cap
    # face at (x,y) = (0,nside-1). Interleaving sets only the odd bits.
    face_size = 4**order
    sectors = np.arange(-4, 5)
    longitude = sectors * (np.pi / 2)
    latitude = sign * np.arcsin(2 / 3)
    polar_face = sectors % 4 + (0 if sign > 0 else 8)
    polar_corner = polar_face * face_size + 2 * (face_size - 1) // 3
    np.testing.assert_array_equal(
        healpix_nested_cell_indices(order, latitude, longitude), polar_corner
    )
    np.testing.assert_array_equal(
        healpix_nested_cell_indices(order, np.nextafter(latitude, sign * np.pi / 2), longitude),
        polar_corner,
    )

    # Just inside the belt these meridians terminate at the N or S
    # vertex of the corresponding equatorial face, not the adjacent cap.
    equatorial_face = sectors % 4 + 4
    equatorial_corner = equatorial_face * face_size + (face_size - 1 if sign > 0 else 0)
    np.testing.assert_array_equal(
        healpix_nested_cell_indices(order, np.nextafter(latitude, 0.0), longitude),
        equatorial_corner,
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_junction_points_stay_on_the_correct_side_of_each_meridian(sign):
    # Order 5 cap faces start at the corner with odd bits set and end
    # at the corner with even bits set. The midpoint is (16, 16).
    sector = np.arange(4)
    start = sector * (np.pi / 2)
    longitude = start[:, None] + np.array([1e-15, np.pi / 4, np.pi / 2 - 1e-15])
    face = sector + (0 if sign > 0 else 8)
    np.testing.assert_array_equal(
        healpix_nested_cell_indices(5, sign * np.arcsin(2 / 3), longitude),
        face[:, None] * 1024 + np.array([682, 768, 341]),
    )


def test_wgs84_junction_does_not_alias_an_unrelated_cell():
    # Converting this degree value to authalic latitude can land exactly on
    # the junction or a few ulps either side depending on the math library.
    index = wgs84_points_to_healpix_nested(5, 41.93785391016019, 0.0)
    assert index.item() in (682, 5119)


def test_wgs84_coverage_areas_match_ellipsoid_of_revolution():
    # Integrate a rotated ellipse directly in parametric latitude u.
    # This uses neither Snyder's q nor OEL's inverse latitude algorithm.
    a = 6378.137
    b = a * (1 - 1 / 298.257223563)
    nodes, weights = np.polynomial.legendre.leggauss(24)

    def area_from_equator(u):
        t = np.asarray(u)[..., None] * (nodes + 1) / 2
        radius = a * np.cos(t)
        arc_rate = np.hypot(a * np.sin(t), b * np.cos(t))
        return np.pi * u * np.sum(weights * radius * arc_rate, axis=-1)

    hemisphere = area_from_equator(np.pi / 2)
    centers = healpix_wgs84_centers(3)
    x, y, z = centers.ecef_km.T
    u = np.arctan2(z / b, np.hypot(x, y) / a)
    np.testing.assert_allclose(
        area_from_equator(u) / hemisphere,
        np.sin(centers.authalic_latitude_rad),
        rtol=0,
        atol=1e-13,
    )
    assert centers.cell_area_km2 * (12 * 4**3) == pytest.approx(2 * hemisphere, rel=2e-15)
