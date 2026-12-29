"""Degree-one field checks only. OEL does not synthesize full IGRF or WMM fields."""

import numpy as np
import pytest

from sim.dynamics.attitude.disturbances import (
    DisturbanceTorqueConfig,
    DisturbanceTorqueModel,
    centered_dipole_field_t,
)

# Epoch 2025.0, g10, g11, h11 (nT), Schmidt semi-normalized.
# https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt
# https://www.ncei.noaa.gov/sites/default/files/2024-12/WMM2025COF.zip (WMM2025.COF)
_IGRF14 = (-29350.0, -1410.3, 4545.5)
_WMM2025 = (-29351.8, -1410.8, 4545.4)
_A_KM = 6371.2


def _degree_one(radius_km, latitude_deg, longitude_deg, coefficients_nt):
    """Differentiate IGRF-14 Eq. 1 in spherical coordinates, then rotate to Cartesian.

    https://doi.org/10.1186/s40623-025-02360-0
    Latitude is geocentric. The azimuthal term uses its analytic pole limit.
    """
    g10, g11, h11 = coefficients_nt
    lat, lon = np.deg2rad([latitude_deg, longitude_deg])
    s, c = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    up = np.array([c * cl, c * sl, s])
    north = np.array([-s * cl, -s * sl, c])
    east = np.array([-sl, cl, 0.0])
    sectoral = g11 * cl + h11 * sl
    field = (
        2 * (g10 * s + sectoral * c) * up
        + (sectoral * s - g10 * c) * north
        + (g11 * sl - h11 * cl) * east
    )
    return radius_km * up, 1e-9 * (_A_KM / radius_km) ** 3 * field


@pytest.mark.parametrize("coefficients_nt", [_IGRF14, _WMM2025], ids=["IGRF14", "WMM2025"])
@pytest.mark.parametrize("location", [(6400, 90, 0), (6700, -90, 89), (6800, 0, 121), (7100, -46, -70)])
def test_tilted_centered_dipole_matches_degree_one(coefficients_nt, location):
    position, expected = _degree_one(*location, coefficients_nt)
    g10, g11, h11 = coefficients_nt
    moment = np.array([g11, h11, g10]) * 1e-9 * (_A_KM * 1e3) ** 3
    np.testing.assert_allclose(centered_dipole_field_t(position, moment), expected, rtol=0, atol=1e-18)


def test_wmm2025_geomagnetic_north_pole_has_downward_field():
    # Geocentric pole from the WMM technical report, p. 20 (rounded to 0.01 degree).
    # https://www.ncei.noaa.gov/sites/default/files/2025-08/WWM_Report_2025.pdf
    lat, lon = np.deg2rad([80.79, -72.76])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    g10, g11, h11 = _WMM2025
    moment = np.array([g11, h11, g10]) * 1e-9 * (_A_KM * 1e3) ** 3
    field = centered_dipole_field_t(_A_KM * up, moment)
    tilt = np.arctan2(np.linalg.norm(np.cross(field, up)), np.dot(field, -up))
    assert tilt < np.deg2rad(0.005)


@pytest.mark.parametrize("location", [(6600, 90, 0), (6900, 0, 0), (7120, -39, 28)])
def test_native_earth_field_fallback_and_override(location):
    pytest.importorskip("oel_rust_orbit")
    # The Earth fallback is an axial moment with OEL's fixed strength. Align
    # inertial and reference axes at this instant for the imposed field case.
    axial = (-7.94e15 * 1e9 / (_A_KM * 1e3) ** 3, 0.0, 0.0)
    position, fallback = _degree_one(*location, axial)
    _, imposed = _degree_one(*location, _WMM2025)
    for residual in np.eye(3)[:2]:  # Two independent probes expose all three field components.
        config = DisturbanceTorqueConfig(
            use_gravity_gradient=False,
            use_magnetic=True,
            use_drag=False,
            use_srp=False,
            magnetic_dipole_body_a_m2=residual,
            numeric_backend="rust",
        )
        model = DisturbanceTorqueModel(398600.4418, np.eye(3), config)
        for supplied in (None, imposed, np.zeros(3)):
            result = model.try_propagate_compiled(
                quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
                omega_body_rad_s=np.zeros(3),
                command_torque_body_nm=np.zeros(3),
                position_eci_km=position,
                t_s=0.0,
                env={} if supplied is None else {"magnetic_field_eci_t": supplied},
                substeps_s=np.array([1.0]),
                acceleration_mode="off",
            )
            assert result is not None
            # A single held-torque step of one second with unit inertia.
            expected_rate = np.cross(residual, fallback if supplied is None else supplied)
            np.testing.assert_allclose(result[1], expected_rate, rtol=0, atol=1e-18)
