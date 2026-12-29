"""Focused contract tests for central-body estimate handoffs."""

from dataclasses import replace

import numpy as np
import pytest

from sim.interchange.estimate_handoff import (
    ContinuationRejected,
    EstimateHandoff,
    EstimateHandoffError,
    OriginMap,
    StateDistribution,
    account_for_trigger_time_uncertainty,
    compare_overlap,
    continue_handoff,
    map_distribution,
    map_estimate_handoff,
    map_transition,
    record_boundary_event,
)


def _base(*, memory=True, cross=True):
    covariance = np.diag([4.0, 9.0, 16.0, 1e-4, 2e-4, 3e-4])
    parameter_cross = np.full((6, 1), 0.01) if cross else None
    distribution = StateDistribution(
        [7000.0, 30.0, -10.0, -0.02, 7.5, 0.1],
        covariance,
        parameter_cross_covariance=parameter_cross,
        cross_time_covariance=np.eye(6) * 0.1,
        transition=np.eye(6) * 1.01,
        metadata={"kind": "filtered"},
    )
    return EstimateHandoff(
        object_id="probe",
        boundary_epoch_tai_s=1234.0,
        boundary_epoch_jd_utc=2460310.5,
        source_center_id="NAIF:399",
        target_center_id="NAIF:10",
        source_frame="J2000",
        target_frame="J2000",
        estimated_state=distribution.state,
        covariance=distribution.covariance,
        physical_state=distribution.state + 0.5,
        mass_kg=100.0,
        parameter_ids=("cr",),
        parameter_cross_covariance=parameter_cross,
        predicted=distribution,
        filtered=distribution,
        cross_time_covariance=np.eye(6) * 0.2,
        mapped_transition=np.eye(6) * 1.02,
        event_history=(
            {"event_id": "obs-1", "kind": "observation_before_boundary"},
            {"event_id": "burn-1", "kind": "burn_end"},
        ),
        clocks={"mission": "TAI", "last_observation_tai_s": 1200.0},
        process_model={"model": "earth-two-body"},
        measurement_ledger=({"record_id": "obs-1", "used": True},),
        filter_memory=(
            {
                "complete": True,
                "state": distribution.state.tolist(),
                "covariance": distribution.covariance.tolist(),
                "innovation_whitener": [1.0, 2.0],
            }
            if memory
            else None
        ),
        reference_digests={"ephemeris": "earth-eph", "force_plan": "earth-force"},
        as_issued_forecasts={"arrival": {"state": [1.0, 2.0]}},
    )


def _earth_sun_map():
    return OriginMap(
        "NAIF:399",
        "NAIF:10",
        "J2000",
        "J2000",
        position_offset_km=[1.0e8, -2.0e7, 3.0e6],
        velocity_offset_km_s=[0.1, -0.2, 0.03],
        source_ephemeris_digest="earth-eph",
        target_ephemeris_digest="sun-eph",
        source_force_plan_digest="earth-force",
        target_force_plan_digest="sun-force",
        event_id="earth-sun-switch",
    )


def test_supplied_covariance_is_checked_before_symmetrizing():
    bad = np.eye(6)
    bad[0, 1], bad[1, 0] = 8., -8.
    with pytest.raises(EstimateHandoffError, match="symmetric"):
        StateDistribution(np.zeros(6), bad)
    with pytest.raises(EstimateHandoffError, match="symmetric"):
        replace(_base(), covariance=bad)
    with pytest.raises(EstimateHandoffError, match="symmetric"):
        replace(_earth_sun_map(), mapping_covariance=bad)

    singular = np.diag([1., 0., 1., 1e-14, 0., 1e-14])
    dist = StateDistribution(np.zeros(6), singular, cross_time_covariance=bad)
    restored = StateDistribution.from_dict(dist.to_dict())
    np.testing.assert_array_equal(restored.covariance, singular)
    np.testing.assert_array_equal(restored.cross_time_covariance, bad)


def test_fixed_epoch_map_carries_covariance_cross_terms_and_memory():
    handoff = map_estimate_handoff(_base(), _earth_sun_map())
    assert handoff.representation_center_id == "NAIF:10"
    assert handoff.source_center_id == "NAIF:399"
    assert handoff.target_center_id == "NAIF:10"
    assert handoff.estimated_state[:3] == pytest.approx(np.array([7000.0, 30.0, -10.0]) + np.array([1e8, -2e7, 3e6]))
    assert handoff.parameter_cross_covariance.shape == (6, 1)
    assert handoff.parameter_cross_covariance[0, 0] == pytest.approx(0.01)
    assert handoff.filter_memory["innovation_whitener"] == [1.0, 2.0]
    assert handoff.reference_digests["ephemeris"] == "sun-eph"
    assert handoff.event_history[-1]["coordinate_only"] is True
    assert handoff.event_history[-1]["burn_applied"] is False
    assert handoff.filtered.cross_time_covariance.shape == (6, 6)


def test_epoch_bound_map_rejects_a_different_boundary():
    mapping = OriginMap("NAIF:399", "NAIF:10", "J2000", "J2000", epoch_tai_s=1235.0)
    with pytest.raises(EstimateHandoffError, match="epoch"):
        map_estimate_handoff(_base(), mapping)


def test_origin_map_rejects_reflected_axes():
    with pytest.raises(EstimateHandoffError, match="right-handed"):
        OriginMap("a", "b", "A", "B", rotation=np.diag([-1., 1., 1.]), rotation_rate_rad_s=[0., 0., 1e-5])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_rotating_origin_map_round_trip_with_offsets(backend):
    mapping = OriginMap(
        "a", "b", "A", "B",
        rotation=[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]],
        rotation_rate_rad_s=[1e-5, 2e-5, 3e-5],
        position_offset_km=[1., 2., 3.],
        velocity_offset_km_s=[.1, .2, .3],
    )
    source = StateDistribution([7000., 0., 0., 0., 7.5, 0.], np.eye(6))
    target = map_distribution(source, mapping, numeric_backend=backend)
    restored = map_distribution(target, mapping.inverse(numeric_backend=backend), numeric_backend=backend)
    np.testing.assert_allclose(restored.state, source.state, rtol=0, atol=1e-13)
    np.testing.assert_allclose(restored.covariance, source.covariance, rtol=0, atol=1e-13)


def test_rotating_map_includes_velocity_rate_and_maps_transition():
    map_ = OriginMap(
        "a",
        "b",
        "inertial",
        "rotating",
        rotation_rate_rad_s=[0.0, 0.0, 2.0],
    )
    state = np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    dist = StateDistribution(state, np.eye(6), transition=np.diag([2.0] * 6))
    mapped = map_estimate_handoff(
        EstimateHandoff("x", 0.0, "a", "b", "inertial", "rotating", state, np.eye(6), predicted=dist),
        map_,
    )
    assert mapped.estimated_state[3:5] == pytest.approx([-8.0, 6.0])
    assert np.allclose(mapped.mapped_transition, np.diag([2.0] * 6))
    assert np.allclose(map_transition(np.eye(6), map_), np.eye(6))


def test_round_trip_earth_sun_earth_restores_state_covariance_and_memory():
    original = _base()
    forward = map_estimate_handoff(original, _earth_sun_map())
    backward = map_estimate_handoff(forward, _earth_sun_map().inverse())
    assert backward.estimated_state == pytest.approx(original.estimated_state, abs=1e-10)
    assert backward.covariance == pytest.approx(original.covariance, abs=1e-10)
    assert backward.parameter_cross_covariance == pytest.approx(original.parameter_cross_covariance, abs=1e-10)
    assert backward.filter_memory["state"] == pytest.approx(original.filter_memory["state"], abs=1e-10)
    assert backward.reference_digests == original.reference_digests


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("correlated", [False, True])
def test_inverse_reuses_the_same_mapping_error(backend, correlated):
    original = EstimateHandoff("x", 0.0, "a", "b", "A", "B", np.ones(6), np.eye(6))
    mapping = OriginMap(
        "a", "b", "A", "B",
        rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        rotation_rate_rad_s=[0.1, 0.2, 0.0],
        mapping_covariance=np.diag([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]),
        mapping_cross_covariance=np.eye(6, k=1) * 0.05 if correlated else None,
        requires_cross_covariance=correlated,
    )
    forward = map_estimate_handoff(original, mapping, numeric_backend=backend)
    inverse = mapping.inverse(numeric_backend=backend)
    assert inverse.mapping_cross_covariance is not None
    restored = map_estimate_handoff(forward, inverse, numeric_backend=backend)
    np.testing.assert_allclose(restored.covariance, original.covariance, rtol=0, atol=1e-13)


def test_rust_handoff_transform_and_inverse_match_python_reference():
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "handoff_jacobian"):
        pytest.skip("handoff kernels are unavailable in the installed orbit wheel")
    original = _base()
    mapping = replace(
        _earth_sun_map(),
        rotation_rate_rad_s=[0.0, 0.0, 2.0e-5],
        mapping_covariance=np.eye(6) * 1.0e-8,
        mapping_cross_covariance=np.eye(6) * 2.0e-9,
        requires_cross_covariance=True,
    )
    reference = map_estimate_handoff(original, mapping, numeric_backend="python")
    selected = map_estimate_handoff(original, mapping, numeric_backend="rust")
    np.testing.assert_allclose(selected.estimated_state, reference.estimated_state, rtol=0.0, atol=2.0e-10)
    np.testing.assert_allclose(selected.covariance, reference.covariance, rtol=2.0e-15, atol=2.0e-15)
    np.testing.assert_allclose(
        selected.parameter_cross_covariance, reference.parameter_cross_covariance, rtol=0.0, atol=2.0e-15
    )
    np.testing.assert_allclose(selected.cross_time_covariance, reference.cross_time_covariance, rtol=0.0, atol=2.0e-15)
    np.testing.assert_allclose(selected.mapped_transition, reference.mapped_transition, rtol=2.0e-15, atol=2.0e-15)
    inverse_reference = mapping.inverse(numeric_backend="python")
    inverse_selected = mapping.inverse(numeric_backend="rust")
    np.testing.assert_allclose(inverse_selected.rotation, inverse_reference.rotation, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(inverse_selected.position_offset_km, inverse_reference.position_offset_km, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(inverse_selected.velocity_offset_km_s, inverse_reference.velocity_offset_km_s, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(inverse_selected.rotation_rate_rad_s, inverse_reference.rotation_rate_rad_s, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(inverse_selected.mapping_covariance, inverse_reference.mapping_covariance, rtol=2.0e-15, atol=2.0e-15)
    np.testing.assert_allclose(
        inverse_selected.mapping_cross_covariance,
        inverse_reference.mapping_cross_covariance,
        rtol=2.0e-15,
        atol=2.0e-15,
    )


def test_correlated_mapping_uncertainty_requires_cross_covariance():
    with pytest.raises(EstimateHandoffError, match="mapping_cross_covariance"):
        OriginMap(
            "a",
            "b",
            "J2000",
            "J2000",
            mapping_covariance=np.eye(6),
            requires_cross_covariance=True,
        )
    mapping = OriginMap(
        "a",
        "b",
        "J2000",
        "J2000",
        mapping_covariance=np.eye(6),
        mapping_cross_covariance=np.eye(6) * 0.1,
        requires_cross_covariance=True,
    )
    mapped = map_estimate_handoff(
        EstimateHandoff("x", 0.0, "a", "b", "J2000", "J2000", np.ones(6), np.eye(6)),
        mapping,
    )
    assert np.diag(mapped.covariance) == pytest.approx(np.full(6, 2.2))


def test_trigger_time_uncertainty_adds_state_rate_and_cross_time_terms():
    original = _base()
    rate = np.array([1.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    timed = account_for_trigger_time_uncertainty(
        original,
        sigma_s=2.0,
        state_rate=rate,
        state_time_cross_covariance=np.array([0.5, 0, 0, 0, 0, 0]),
    )
    expected = np.outer(rate, rate) * 4.0
    expected += np.outer(rate, [0.5, 0, 0, 0, 0, 0])
    expected += np.outer([0.5, 0, 0, 0, 0, 0], rate)
    assert timed.covariance == pytest.approx(original.covariance + expected)
    assert timed.trigger_timing["sigma_s"] == 2.0
    assert timed.filtered.metadata["trigger_time_sigma_s"] == 2.0


def test_event_order_keeps_observation_burn_and_coordinate_change_distinct():
    with pytest.raises(EstimateHandoffError, match="later boundary stage"):
        record_boundary_event(
            _base(),
            {"event_id": "burn-start", "kind": "burn_start", "coordinate_only": False},
        )


def test_exact_restart_requires_complete_memory_and_reference_digests():
    handoff = _base()
    decision = continue_handoff(
        handoff,
        required_memory=("innovation_whitener",),
        required_parameter_ids=("cr",),
        expected_ephemeris_digest="earth-eph",
        expected_force_plan_digest="earth-force",
        require_cross_terms=True,
    )
    assert decision.exact
    with pytest.raises(ContinuationRejected, match="force-plan digest"):
        continue_handoff(handoff, expected_force_plan_digest="changed")
    with pytest.raises(ContinuationRejected, match="cross-covariance"):
        continue_handoff(_base(cross=False), require_cross_terms=True)


def test_incomplete_restart_is_explicit_initialization_with_information_loss():
    decision = continue_handoff(
        _base(memory=False),
        initialize_if_incomplete=True,
    )
    assert decision.mode == "initialized"
    assert "filter memory is absent" in decision.information_loss[0]
    with pytest.raises(ContinuationRejected, match="filter memory"):
        continue_handoff(_base(memory=False))


def test_overlap_compares_state_observable_covariance_process_and_models():
    left = _base()
    right = replace(
        left,
        process_model={"model": "earth-two-body"},
        estimated_state=left.estimated_state + 1e-11,
    )
    result = compare_overlap(
        left,
        right,
        observables_left=[1.0, 2.0],
        observables_right=[1.0 + 1e-11, 2.0],
        process_increment_left=[0.2, 0.3],
        process_increment_right=[0.2, 0.3 + 1e-11],
    )
    assert result["equivalent"]
    changed = replace(right, process_model={"model": "different"})
    assert not compare_overlap(left, changed)["equivalent"]


def test_packet_round_trip_is_content_bound_and_preserves_forecasts():
    packet = _base().to_dict()
    restored = EstimateHandoff.from_dict(packet)
    assert restored.digest == _base().digest
    packet["as_issued_forecasts"]["arrival"]["state"][0] = 999.0
    with pytest.raises(EstimateHandoffError, match="sha256"):
        EstimateHandoff.from_dict(packet)


def test_smoothing_transition_requires_invertible_map():
    mapping = OriginMap("a", "b", "J2000", "J2000", invertible=False)
    with pytest.raises(EstimateHandoffError, match="invertible"):
        map_transition(np.eye(6), mapping)


def test_irreversible_change_is_a_declared_segment_break():
    mapping = OriginMap("NAIF:399", "NAIF:10", "J2000", "J2000", invertible=False)
    mapped = map_estimate_handoff(_base(), mapping)
    assert mapped.segment_status == "segment_break"
    assert "irreversible coordinate map" in mapped.information_loss[0]
    with pytest.raises(ContinuationRejected, match="segment break"):
        continue_handoff(mapped)
