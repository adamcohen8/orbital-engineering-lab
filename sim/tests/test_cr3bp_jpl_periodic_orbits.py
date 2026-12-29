"""Ideal CR3BP cross-checks from JPL's published numerical examples.

https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html (v1.0, Data Output).
Only numerical facts from the documentation are used. These are not
provenance-qualified catalog imports or physically flyable trajectory claims.
The halo, in particular, passes inside the Moon's radius at half period.
"""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import propagate_cr3bp_reference_stm, propagate_cr3bp_state
from sim.dynamics.orbit.cr3bp_research import cr3bp_jacobi_constant
from sim.dynamics.orbit.cr3bp_verification import load_cr3bp_catalog_orbit
from sim.estimation.periodic_orbits import verify_catalog_orbit

# JPL API v1.0, "Data Output", first displayed data row in each example.
# Normalized barycentric synodic states. Length is km, time is seconds.
HALO = {
    "system": {
        "name": "Earth-Moon",
        "mass_ratio": 1.215058560962404e-02,
        "lunit": 389703.2648292776,
        "tunit": 382981.2891290545,
    },
    "family": "halo",
    "libration_point": "1",
    "branch": "N",
    "state_nd": (
        -4.1456184803140111e-01, 0.0, 9.0753120433295065e-01,
        -1.1555581216266303e-12, 1.4076145460136695, 3.9979936124406781e-13,
    ),
    "jacobi": 1.9516273085815472e-01,
    "period_nd": 3.1233143922761588,
    "stability": 2.4340572681337468e02,
}

BUTTERFLY = {
    "system": {
        "name": "Saturn-Titan",
        "mass_ratio": 2.366393158331484e-04,
        "lunit": 1195677.151917583,
        "tunit": 212238.2726842311,
    },
    "family": "butterfly",
    "branch": "N",
    "state_nd": (
        9.7753007347844856e-01, 0.0, 3.9522030056289147e-02,
        4.9658541968180441e-14, -1.1884747036685137e-02, 7.2136225765117000e-14,
    ),
    "jacobi": 3.0091858300914192,
    "period_nd": 3.6919029518069890,
    "stability": 1.0,
}


@pytest.mark.parametrize("record", [HALO, BUTTERFLY], ids=["earth_moon_halo", "saturn_titan_butterfly"])
@pytest.mark.parametrize("method", ["rkf78", "dopri5"])
def test_native_one_period_closure_and_stability(record, method):
    orbit = load_cr3bp_catalog_orbit(record)
    state = orbit.state_km_s()
    # A consistent but incorrect length/time scale could still close the orbit.
    length, time = record["system"]["lunit"], record["system"]["tunit"]
    scale = np.array([length] * 3 + [length / time] * 3)
    np.testing.assert_allclose(state / scale, record["state_nd"], rtol=1e-14, atol=0.0)
    assert orbit.period_s / time == pytest.approx(record["period_nd"], rel=1e-14, abs=0.0)
    assert cr3bp_jacobi_constant(state, system=orbit.system) == pytest.approx(record["jacobi"], abs=1e-13)

    options = dict(
        system=orbit.system, integrator=method, numeric_backend="rust", adaptive_atol=1e-14, adaptive_rtol=1e-13
    )
    end = propagate_cr3bp_state(state, orbit.period_s, 0.0, **options)
    augmented_end, phi = propagate_cr3bp_reference_stm(state, np.eye(6), orbit.period_s, 0.0, **options)

    # Require sub-meter closure and less than 0.01 mm/s velocity residual
    # even through the halo's close passage and large unstable amplification.
    for final in (end, augmented_end):
        assert np.linalg.norm(final[:3] - state[:3]) < 1e-3
        assert np.linalg.norm(final[3:] - state[3:]) < 1e-8
        assert cr3bp_jacobi_constant(final, system=orbit.system) == pytest.approx(record["jacobi"], abs=1e-10)

    # LaFarge (2023), Eq. 2.28. Use the spectral radius even for a complex pair.
    # https://engineering.purdue.edu/people/kathleen.howell.1/Publications/Dissertations/2023_LaFarge.pdf#page=48
    rho = np.max(np.abs(np.linalg.eigvals(phi)))
    stability = (rho + 1.0 / rho) / 2.0
    # Allow numerical splitting of the repeated unit multiplier near stability 1.
    assert stability == pytest.approx(record["stability"], abs=1e-6, rel=0.0)


def test_jacobi_conservation_alone_does_not_verify_catalog_period():
    orbit = load_cr3bp_catalog_orbit(BUTTERFLY)
    assert verify_catalog_orbit(orbit, samples=33)["all_checks_pass"]

    altered = load_cr3bp_catalog_orbit({**BUTTERFLY, "period_nd": 1.001 * orbit.period_nd})
    report = verify_catalog_orbit(altered, samples=33)
    checks = report["checks"]
    assert checks["catalog_jacobi"]["pass"]
    assert checks["jacobi_drift"]["pass"]
    assert not checks["closure"]["position_pass"]
    assert not checks["closure"]["velocity_pass"]
    assert not report["all_checks_pass"]
    assert report["status"] == "review_required"


@pytest.mark.parametrize("include_stability", [True, False])
def test_catalog_public_round_trip_preserves_system_and_optional_stability(include_stability):
    record = dict(BUTTERFLY)
    if not include_stability:
        del record["stability"]
    original = load_cr3bp_catalog_orbit(record)
    restored = load_cr3bp_catalog_orbit(original.to_public_dict())
    assert restored.system.name == "Saturn-Titan"
    assert restored.stability == original.stability
    np.testing.assert_allclose(restored.state_km_s(), original.state_km_s(), rtol=1e-14, atol=0.0)
