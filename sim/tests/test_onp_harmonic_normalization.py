"""High-order Earth gravity through the mixed/unnormalized ONP force callback."""

import math
from fractions import Fraction

import numpy as np
import pytest

from sim.dynamics.orbit.spherical_harmonics import SphericalHarmonicTerm, accel_spherical_harmonics_terms


@pytest.mark.parametrize("component,values", [("C", "1e-339 0"), ("S", "0 -1D-339")])
def test_icgem_rejects_coefficients_lost_before_normalization(tmp_path, component, values):
    from sim.dynamics.orbit.spherical_harmonics import load_icgem_gfc_terms

    path = tmp_path / "small.gfc"
    path.write_text(f"norm unnormalized\ngfc 160 160 {values}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{component} coefficient .*\(160, 160\).*underflows.*small.gfc"):
        load_icgem_gfc_terms(path, max_degree=160)


@pytest.mark.parametrize("n,m,c,s", [
    (150, 150, -2e-314, 4e-314),
    (151, 151, 5e-317, -7e-317),
    (152, 152, -3e-319, 6e-319),
    (158, 158, 5e-324, -1e-323),  # The normalization factor itself underflows.
    (200, 136, 8e-315, 3e-315),
])
def test_equatorial_gradient_with_subnormal_unnormalized_coefficients(n, m, c, s):
    # For n-m even, P_nm(0) = (-1)^((n-m)/2) (n+m-1)!!/(n-m)!!
    # without the Condon-Shortley phase, and the latitude derivative is
    # zero. Multiply exact rationals BEFORE converting to binary64.
    legendre = Fraction(
        (-1) ** ((n - m) // 2) * math.prod(range(n + m - 1, 0, -2)),
        math.prod(range(n - m, 0, -2)),
    )
    r, radius, mu = 6500.0, 6378.1363, 398600.4415
    expected = mu / r**2 * (radius / r)**n * np.array([
        -(n + 1) * float(Fraction(c) * legendre),
        m * float(Fraction(s) * legendre),
        0.0,
    ])
    actual = accel_spherical_harmonics_terms(
        np.array([r, 0.0, 0.0]), 0.0, [SphericalHarmonicTerm(n, m, c, s)], mu, radius
    )
    # The force callback uses a centered difference with a 1 m displacement.
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-20)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("first,second", [(-4.84e-4, -4.80e-4), (0.0, -0.0)])
def test_direct_harmonics_reject_duplicate_indices(mixed, first, second):
    terms = [
        SphericalHarmonicTerm(2, 0, first, normalized=True),
        SphericalHarmonicTerm(3, 0, 0.0, normalized=not mixed),
        SphericalHarmonicTerm(2, 0, second, normalized=True),
    ]
    with pytest.raises(ValueError, match=r"Duplicate spherical harmonic coefficient .*\(2, 0\) at term index 2"):
        accel_spherical_harmonics_terms(np.array([7000., 0., 0.]), 0.0, terms)


def test_zero_high_order_coefficient_does_not_poison_mixed_field():
    position = np.array([6500.0, -170.0, 235.0])
    terms = [SphericalHarmonicTerm(3, 1, -1e-6, 4e-7, normalized=True)]
    expected = accel_spherical_harmonics_terms(position, 0.0, terms)
    terms.append(SphericalHarmonicTerm(360, 360, 0.0))
    actual = accel_spherical_harmonics_terms(position, 0.0, terms)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("position", [[6700., 940., -890.], [0., 0., -6900.]])
def test_unsorted_harmonic_recurrence_preserves_scalar_gradient(monkeypatch, mixed, position):
    from sim.dynamics.orbit import spherical_harmonics as sh

    # Exercise gaps, a sectoral and subdiagonal, and a normalized term
    # sharing an order with unnormalized terms. Compare every output bit.
    terms = [
        SphericalHarmonicTerm(7, 2, 3e-9, -4e-10),
        SphericalHarmonicTerm(4, 1, -2e-8, 8e-10),
        SphericalHarmonicTerm(2, 2, 5e-7, -3e-8),
        SphericalHarmonicTerm(9, 2, -2e-9, 1e-9, normalized=mixed),
        SphericalHarmonicTerm(3, 2, -1e-8, 3e-10),
        SphericalHarmonicTerm(2, 0, -1e-3),
        SphericalHarmonicTerm(6, 0, 1e-8),
    ]
    state = np.array(position)
    compiled = sh.compile_spherical_harmonic_terms(terms)
    calls = []
    evaluate = sh._associated_legendre_unnormalized

    def record(n, m, *args, **kwargs):
        calls.append((n, m))
        return evaluate(n, m, *args, **kwargs)

    monkeypatch.setattr(sh, "_associated_legendre_unnormalized", record)
    actual = accel_spherical_harmonics_terms(state, 324.25, terms, compiled=compiled)
    assert calls == [(7 if mixed else 9, 2), (4, 1), (6, 0)] * 6

    scalar = sh._term_potential_ecef_km2_s2

    def independent_term(*args, **kwargs):
        kwargs.pop("point", None)
        return scalar(*args, **kwargs)

    monkeypatch.setattr(sh, "_term_potential_ecef_km2_s2", independent_term)
    expected = accel_spherical_harmonics_terms(state, 324.25, terms, compiled=compiled)
    assert actual.tobytes() == expected.tobytes()
