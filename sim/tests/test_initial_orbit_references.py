"""Triplet IOD comparisons with Orekit 13.1.7, in km and seconds.

The position methods use mu = 398600.4415 km^3/s^2. The Gauss example
uses Orekit's WGS84 mu. All inputs are inertial and dates are relative
to the second observation. These compare initial estimates only.
"""

import numpy as np
import pytest

from sim.estimation.initial_orbit import (
    generate_constrained_lambert_angle_hypotheses,
    solve_gauss_angles_only_iod,
    solve_gibbs_iod,
    solve_herrick_gibbs_iod,
)
from sim.optical_tracking import ra_dec_to_los

# Vallado, example 7-3, as used by Orekit IodGibbsTest.testGibbs2.
_GIBBS = [[0.0, 0.0, 6378.137], [0.0, -4464.696, -5102.509], [0.0, 5740.323, 3189.068]]

# B. L. Foster (2003), AFIT/GAI/ENY/03-2, Appendix E. Take the printed
# JD offsets from 2452734.5 as decimals to avoid subtracting large floats.
_HERRICK = [
    [1607.879850, -7026.697450, -15.031650],
    [1599.998580, -7028.257130, 14.877410],
    [1592.705670, -7030.083050, 44.770310],
]
_DT = 0.0000463 * 86400.0


def _sightings():
    # Vallado, example 7-2, with the observer vectors from Orekit
    # IodGaussTest.testGaussVallado. No station or EOP reconstruction.
    return [
        {
            "time_s": time_s,
            "measurement_id": str(time_s),
            "observer_eci_km": observer,
            "los_eci": ra_dec_to_los(ra_deg, dec_deg),
        }
        for time_s, observer, ra_deg, dec_deg in (
            (-480, [4054.8801594, 2748.1944767, 4074.2361653], 0.939913, 18.667717),
            (0, [3956.2235179, 2888.2320864, 4074.3634118], 45.025748, 35.664741),
            (240, [3905.0723452, 2956.9345902, 4074.4293009], 67.886655, 36.996583),
        )
    ]


def test_gibbs_vallado_against_orekit():
    result = solve_gibbs_iod(_GIBBS, mu_km3_s2=398600.4415)
    assert result.epoch_time_s == 0
    np.testing.assert_array_equal(result.state_eci_km_s[:3], _GIBBS[1])
    np.testing.assert_allclose(result.state_eci_km_s[3:], [0, 5.531147866382331, -5.191805776308839], rtol=0, atol=1e-12)


def test_herrick_gibbs_foster_against_orekit():
    result = solve_herrick_gibbs_iod(_HERRICK, [-_DT, 0, _DT], mu_km3_s2=398600.4415)
    assert result.epoch_time_s == 0
    np.testing.assert_array_equal(result.state_eci_km_s[:3], _HERRICK[1])
    np.testing.assert_allclose(
        result.state_eci_km_s[3:], [-1.896626166788512, -0.4231672900193371, 7.474668243855168], rtol=0, atol=1e-12
    )


def test_gauss_vallado_against_orekit():
    (result,) = solve_gauss_angles_only_iod(_sightings(), mu_km3_s2=398600.4418)
    assert result.epoch_time_s == 0
    assert result.source_observation_ids == ("-480", "0", "240")
    np.testing.assert_allclose(
        result.state_eci_km_s[:3], [6313.395577554361, 5247.523665414693, 6467.724780943682], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        result.state_eci_km_s[3:], [-4.101302835071514, 4.699692868088236, 1.6925478178378778], rtol=0, atol=1e-10
    )


def test_constrained_lambert_depends_on_sightline_direction_only():
    rows = _sightings()
    scaled = [{**row, "los_eci": row["los_eci"] * scale} for row, scale in zip(rows, (2, 0.5, 4))]
    baseline = generate_constrained_lambert_angle_hypotheses(rows, radius_grid_km=[10451.0])
    assert baseline
    assert generate_constrained_lambert_angle_hypotheses(scaled, radius_grid_km=[10451.0]) == baseline


@pytest.mark.parametrize("epoch", [np.nan, np.inf, -np.inf])
def test_gibbs_requires_finite_epoch(epoch):
    with pytest.raises(ValueError, match="epoch_time_s"):
        solve_gibbs_iod(_GIBBS, epoch_time_s=epoch)


@pytest.mark.parametrize("mu", [0.0, -1.0, np.nan, np.inf])
def test_initialization_requires_positive_finite_mu(mu):
    with pytest.raises(ValueError, match="mu_km3_s2"):
        solve_gibbs_iod(_GIBBS, mu_km3_s2=mu)
    with pytest.raises(ValueError, match="mu_km3_s2"):
        solve_herrick_gibbs_iod(_HERRICK, [-_DT, 0, _DT], mu_km3_s2=mu)
    with pytest.raises(ValueError, match="mu_km3_s2"):
        solve_gauss_angles_only_iod(_sightings(), mu_km3_s2=mu)
    with pytest.raises(ValueError, match="mu_km3_s2"):
        generate_constrained_lambert_angle_hypotheses(_sightings(), radius_grid_km=[10451.0], mu_km3_s2=mu)


@pytest.mark.parametrize(
    ("field", "value"),
    [("los_eci", [0, 0, 0]), ("los_eci", [np.nan, 1, 1]), ("observer_eci_km", [1, 2, np.inf])],
)
def test_angles_only_initialization_rejects_invalid_geometry(field, value):
    rows = _sightings()
    rows[1][field] = value
    with pytest.raises(ValueError, match=field):
        solve_gauss_angles_only_iod(rows)
    with pytest.raises(ValueError, match=field):
        generate_constrained_lambert_angle_hypotheses(rows, radius_grid_km=[10451.0])
