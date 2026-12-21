"""Verification and provenance tests for the v1.7 periodic-orbit library."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import EARTH_MOON_CR3BP
from sim.estimation.periodic_orbits import (
    BRANCHES,
    SYSTEM,
    build_catalog_index,
    build_periodic_index,
    catalog_trajectory,
    check_multiple_shooting,
    continue_family,
    correct_member,
    ingest_jpl_catalog,
    pseudo_arclength_continue,
    verify_member,
)


@pytest.fixture(scope="module")
def l1_member():
    return correct_member("L1_N")


def test_all_public_controls_remain_corrected():
    for branch in BRANCHES:
        member = correct_member(branch)
        data = member["data"]
        assert data["branch"] == branch
        assert data["schema"] == "oel.halo_member.v1"
        assert data["closure_km"] < 0.01
        assert data["closure_km_s"] < 1e-6
        assert data["jacobi_drift"] < 1e-8
        assert data["physical_checks"]["collision_free_at_samples"]


def test_independent_verification_checks_stm_and_phase(l1_member):
    report = verify_member(l1_member)
    assert report["all_checks_pass"]
    assert report["checks"]["stm"]["columns"] == list(range(6))
    assert report["checks"]["phase_wrap"]["pass"]
    assert report["checks"]["time_reversal"]["pass"]


def test_continuation_keeps_branch_and_retains_predictors():
    result = continue_family("L1_N", [0.0, 25.0, 50.0])
    assert result["data"]["status"] == "complete"
    assert result["data"]["accepted_count"] == 3
    assert result["data"]["entries"][2]["correction_method"] == "secant-predictor"
    assert [member["data"]["branch"] for member in result["data"]["members"]] == ["L1_N"] * 3


def test_reverse_continuation_and_pseudo_arclength_are_explicit():
    reverse = continue_family("L2_S", [0.0, -25.0, -50.0])
    assert reverse["data"]["accepted_count"] == 3
    pseudo = pseudo_arclength_continue("L2_S", step_km=20.0, steps=2, direction=-1)
    offsets = [m["data"]["z_offset_km"] for m in pseudo["data"]["members"]]
    assert len(offsets) == 3 and np.all(np.diff(offsets) < 0)
    assert "pseudo-arclength" in pseudo["data"]["method"]


def test_multiple_shooting_continuity_wraps_period(l1_member):
    result = check_multiple_shooting(l1_member, segments=4)
    assert result["all_checks_pass"]
    assert result["max_position_residual_km"] < 1e-3


def _jpl_record(member, *, complete=True, jacobi_delta=0.0):
    data = member["data"]
    state_nd = np.asarray(data["state_nd"], dtype=float)
    jacobi = float(data["jacobi_constant"]) + float(jacobi_delta)
    record = {
        "signature": {"source": "NASA/JPL Three-Body Periodic Orbits API", "version": "1.0"},
        "system": {
            "name": "earth_moon",
            "mass_ratio": SYSTEM.mu,
            "lunit": SYSTEM.distance_km,
            "tunit": 1.0 / SYSTEM.mean_motion_rad_s,
        },
        "family": "halo",
        "libr": "1",
        "branch": "N",
        "fields": ["x", "y", "z", "xdot", "ydot", "zdot", "jacobi", "period_nd"],
        "data": [[*state_nd.tolist(), jacobi, data["period_nd"]]],
    }
    if complete:
        record.update(
            source_sha256="a" * 64,
            request={"sys": "earth-moon", "family": "halo", "libr": 1, "branch": "N"},
            source_rights="JPL public API; retained by caller",
        )
    return record


def test_jpl_ingestion_preserves_row_branch_normalization_and_checks(l1_member):
    record = _jpl_record(l1_member)
    ingested = ingest_jpl_catalog(record, row_index=0, require_jpl_signature=True)
    data = ingested["data"]
    assert data["status"] == "accepted"
    assert data["branch_normalized"] == "L1_N"
    assert data["provenance"]["complete"]
    assert data["normalization"]["active_model_eligible"]
    assert data["verification"]["all_checks_pass"]
    np.testing.assert_allclose(
        catalog_trajectory(ingested)([0.0, data["catalog"]["period_s"]])[0],
        data["catalog"]["state_nd"]
        * np.array([SYSTEM.distance_km] * 3 + [SYSTEM.distance_km * SYSTEM.mean_motion_rad_s] * 3),
        atol=1e-9,
    )


def test_jpl_ingestion_stays_review_required_for_incomplete_or_bad_physics(l1_member):
    incomplete = ingest_jpl_catalog(_jpl_record(l1_member, complete=False), row_index=0)
    assert incomplete["data"]["status"] == "review_required"
    bad = ingest_jpl_catalog(_jpl_record(l1_member, jacobi_delta=1.0), row_index=0, require_jpl_signature=True)
    assert bad["data"]["status"] == "review_required"
    assert not bad["data"]["verification"]["all_checks_pass"]


def test_catalog_index_and_member_index_are_compact(l1_member):
    catalog_index = build_catalog_index([_jpl_record(l1_member)], verify=False)
    assert catalog_index["data"]["entries"][0]["status"] == "review_required"
    member_index = build_periodic_index([l1_member])
    assert member_index["data"]["rows"][0]["member_sha256"] == l1_member["sha256"]


def test_catalog_expected_system_mismatch_fails_closed(l1_member):
    record = _jpl_record(l1_member)
    record["system"]["lunit"] += 1.0
    with pytest.raises(ValueError, match="expected_system"):
        ingest_jpl_catalog(record, row_index=0, expected_system=EARTH_MOON_CR3BP)


def test_physical_stm_across_epochs_and_catalog_scales(l1_member):
    from dataclasses import replace

    from sim.dynamics.orbit.cr3bp_verification import independent_variational_solution
    from sim.estimation.periodic_orbits import propagate_states_with_stm

    system = replace(SYSTEM, distance_km=390000.0, mean_motion_rad_s=2.6e-6)
    state = np.asarray(l1_member["data"]["state_km_s"])
    times = [0.0, 10000.0, 240000.0]
    rows, derivatives = propagate_states_with_stm(state, times, system=system)
    assert derivatives.shape == (3, 6, 6)
    for t, pv, stm in zip(times, rows, derivatives, strict=True):
        expected, tangent = independent_variational_solution(state, t, system=system)
        np.testing.assert_allclose(pv, expected, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(stm, tangent, rtol=1e-8, atol=1e-8)
    with pytest.raises(ValueError, match="ordered"):
        propagate_states_with_stm(state, [100, 0])
