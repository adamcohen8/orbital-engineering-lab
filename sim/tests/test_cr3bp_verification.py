"""Public CR3BP seed fixtures and independent dynamics verification."""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import (
    EARTH_MOON_CR3BP,
    propagate_cr3bp_reference_stm,
    propagate_cr3bp_state,
)
from sim.dynamics.orbit.cr3bp_verification import (
    PUBLIC_CR3BP_SEEDS,
    canonical_earth_moon_constants,
    compare_system_constants,
    independent_variational_solution,
    load_cr3bp_catalog_orbit,
    public_cr3bp_seed,
    public_cr3bp_seed_metadata,
    verify_cr3bp_dynamics,
)


@pytest.mark.parametrize("name", sorted(PUBLIC_CR3BP_SEEDS))
def test_public_seed_fixture_is_immutable_and_round_trips_units(name):
    metadata = public_cr3bp_seed_metadata(name)
    state = public_cr3bp_seed(name)
    assert metadata["source"] == "OEL public synthetic control"
    assert state.shape == (6,)
    assert np.isfinite(state).all()
    assert public_cr3bp_seed(name)[0] == state[0]
    assert np.allclose(state, PUBLIC_CR3BP_SEEDS[name].state_km_s())


def test_constants_comparison_is_explicit_and_fails_closed():
    record = canonical_earth_moon_constants()
    assert compare_system_constants(record)["match"]
    missing = dict(record)
    missing.pop("mu")
    assert not compare_system_constants(missing)["match"]
    perturbed = dict(record, mu=record["mu"] + 1e-8)
    comparison = compare_system_constants(perturbed)
    assert not comparison["match"]
    assert not comparison["fields"]["mu"]["match"]


def _synthetic_catalog(rows):
    return {
        "signature": {"source": "public synthetic catalog"},
        "system": {
            "name": "synthetic_earth_moon",
            "mass_ratio": EARTH_MOON_CR3BP.mu,
            "lunit": EARTH_MOON_CR3BP.distance_km,
            "tunit": 1.0 / EARTH_MOON_CR3BP.mean_motion_rad_s,
        },
        "family": "halo",
        "branch": "N",
        "libration_point": "1",
        "fields": ["x", "y", "z", "vx", "vy", "vz", "jacobi", "period", "stability"],
        "data": rows,
    }


def test_catalog_loader_binds_selected_row_and_rejects_ambiguity_or_mismatch():
    row = [0.82, 0.0, 0.04, 0.0, 0.14, 0.0, 3.1, 2.7, 12.0]
    record = _synthetic_catalog([row, row.copy()])
    with pytest.raises(ValueError, match="ambiguous"):
        load_cr3bp_catalog_orbit(record)
    catalog = load_cr3bp_catalog_orbit(record, row_index=1)
    assert catalog.row_index == 1
    assert catalog.source == "public synthetic catalog"
    assert catalog.system.distance_km == EARTH_MOON_CR3BP.distance_km
    assert catalog.state_km_s()[0] == pytest.approx(row[0] * EARTH_MOON_CR3BP.distance_km)
    with pytest.raises(ValueError, match="expected_system"):
        load_cr3bp_catalog_orbit(
            {
                **record,
                "system": {**record["system"], "lunit": record["system"]["lunit"] + 1.0},
            },
            row_index=0,
            expected_system=EARTH_MOON_CR3BP,
        )
    with pytest.raises(ValueError, match="mismatched length"):
        load_cr3bp_catalog_orbit(
            {**record, "system": {**record["system"], "distance_km": record["system"]["lunit"] + 2.0}},
            row_index=0,
        )


def test_catalog_loader_accepts_explicit_normalized_period_alias():
    record = _synthetic_catalog(
        [[0.82, 0.0, 0.04, 0.0, 0.14, 0.0, 3.1, 2.7, 12.0]],
    )
    record["fields"] = record["fields"][:-1]
    record["data"][0] = record["data"][0][:-1]
    record["fields"][-1] = "period_nd"
    orbit = load_cr3bp_catalog_orbit(record, row_index=0)
    assert orbit.period_nd == pytest.approx(2.7)
    assert orbit.period_s == pytest.approx(2.7 / EARTH_MOON_CR3BP.mean_motion_rad_s)


def test_independent_variational_solution_matches_oel_stm_and_split_composition():
    state = public_cr3bp_seed("l2_nrho_southern")
    duration = 900.0
    options = dict(
        system=EARTH_MOON_CR3BP,
        integrator="dopri5",
        adaptive_atol=1e-11,
        adaptive_rtol=1e-10,
        numeric_backend="python",
    )
    oel_state, oel_phi = propagate_cr3bp_reference_stm(state, np.eye(6), duration, 0.0, **options)
    independent_state, independent_phi = independent_variational_solution(state, duration)
    np.testing.assert_allclose(oel_state, independent_state, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(oel_phi, independent_phi, rtol=0.0, atol=1e-6)

    first_state, first_phi = propagate_cr3bp_reference_stm(state, np.eye(6), 300.0, 0.0, **options)
    split_state, second_phi = propagate_cr3bp_reference_stm(first_state, np.eye(6), 600.0, 300.0, **options)
    np.testing.assert_allclose(split_state, oel_state, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(second_phi @ first_phi, oel_phi, rtol=0.0, atol=1e-5)


def test_public_controls_match_supported_rust_path_when_installed():
    pytest.importorskip("oel_rust_orbit")
    for name in ("l1_northern_large", "l2_nrho_southern"):
        state = public_cr3bp_seed(name)
        options = dict(integrator="dopri5", adaptive_atol=1e-11, adaptive_rtol=1e-10)
        python = propagate_cr3bp_state(state, 1800.0, 123.0, numeric_backend="python", **options)
        rust = propagate_cr3bp_state(state, 1800.0, 123.0, numeric_backend="rust", **options)
        np.testing.assert_allclose(rust, python, rtol=0.0, atol=2e-8)


@pytest.mark.parametrize("name", ["l1_northern_large", "l2_nrho_southern"])
def test_dynamics_verification_report_covers_closure_perilune_and_stability(name):
    report = verify_cr3bp_dynamics(name, variational_duration_s=600.0, stability_periods=0.1)
    assert report["all_checks_pass"]
    assert report["closure"]["checked"]
    assert report["stability"]["checked"]
    assert report["stability"]["state_finite"]
    assert report["stability"]["stm_finite"]
    assert report["measurements"]["close_lunar_distance_km"] > 0.0
    assert report["floquet"]["determinant_error"] < 1e-6


def test_nonperiodic_training_seed_reports_limits_without_false_closure():
    report = verify_cr3bp_dynamics("l1_northern", variational_duration_s=300.0, stability_periods=0.0)
    assert report["all_checks_pass"]
    assert report["closure"]["checked"] is False
    assert any("not a JPL" in item for item in report["limitations"])
