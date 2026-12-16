"""Contract tests for the independent six-state reference comparator."""

import numpy as np
import pytest

from sim.estimation import (
    STATE_LABELS,
    STATE_UNITS,
    StateReferenceContract,
    compare_state_reference,
    reconstruct_state_reference,
    validate_state_reference_record,
)


def _contract(**changes):
    values = dict(
        frame="ECI",
        origin="Earth",
        epoch_scale="UTC",
        reference_source="independent-provider",
        reference_digest="a" * 64,
        epoch_anchor="forecast-epoch-utc",
        independence_basis="separate SLR-only solution and disjoint stations",
        independence="independent",
        cross_covariance="supplied",
    )
    values.update(changes)
    return StateReferenceContract(**values)


def _record(index=0, **changes):
    identity = np.eye(6)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    row = dict(
        member_id=f"arc-{index}",
        independent_unit_id=f"arc-{index}",
        arc_id=f"arc-{index}",
        epoch_s=1000.0 + index,
        horizon_s=3600.0,
        frame="ECI",
        origin="Earth",
        epoch_scale="UTC",
        state_labels=list(STATE_LABELS),
        state_units=list(STATE_UNITS),
        covariance_units="native_state_squared",
        reference_source="independent-provider",
        reference_digest="a" * 64,
        epoch_anchor="forecast-epoch-utc",
        independence_basis="separate SLR-only solution and disjoint stations",
        independence="independent",
        estimate=state.tolist(),
        reference=(state - np.array([0.001, 0.0, 0.0, 0.0, 0.000001, 0.0])).tolist(),
        estimate_covariance=identity.tolist(),
        reference_covariance=(0.1 * identity).tolist(),
        estimate_reference_cross_covariance=(0.01 * identity).tolist(),
    )
    row.update(changes)
    return row


def test_reference_contract_requires_canonical_state_convention():
    assert _contract().to_dict()["state_units"] == list(STATE_UNITS)
    with pytest.raises(ValueError, match="canonical"):
        StateReferenceContract(state_labels=("x", "y", "z", "vx", "vy", "bad"))
    with pytest.raises(ValueError, match="cross covariance"):
        _contract(cross_covariance="unknown")


def test_compare_includes_reference_and_cross_covariance_and_rtn():
    result = compare_state_reference([_record(i) for i in range(3)], _contract(), minimum_independent_members=2)
    assert result["member_count"] == 3
    assert result["horizon_s"] == 3600.0
    assert result["assessment"]["reference_uncertainty_included"] is True
    assert len(result["rtn_error_m"]) == 3
    assert np.asarray(result["rtn_covariance_m2"]).shape == (3, 3, 3)
    assert np.asarray(result["state_nees"]).shape == (3,)
    assert result["status"] in {"consistent_conditional_only", "inconsistent"}


def test_compare_fails_closed_on_missing_or_mismatched_reference_metadata():
    with pytest.raises(ValueError, match="cross covariance"):
        compare_state_reference(
            [_record(0, estimate_reference_cross_covariance=None)],
            _contract(),
            minimum_independent_members=2,
        )
    with pytest.raises(ValueError, match="frame"):
        compare_state_reference([_record(0, frame="ITRF")], _contract(), minimum_independent_members=2)
    with pytest.raises(ValueError, match="state units"):
        compare_state_reference(
            [_record(0, state_units=["m", "m", "m", "m/s", "m/s", "m/s"])],
            _contract(),
            minimum_independent_members=2,
        )
    with pytest.raises(ValueError, match="epoch_s"):
        compare_state_reference([_record(0, epoch_s="bad")], _contract(), minimum_independent_members=2)


def test_unknown_reference_dependence_is_unavailable():
    contract = _contract(independence="conditional", cross_covariance="supplied")
    result = compare_state_reference([_record(0, independence="conditional")], contract, minimum_independent_members=2)
    assert result["status"] == "unavailable_reference_dependence"


def test_zero_cross_block_requires_an_explicit_independence_basis():
    contract = _contract(cross_covariance="zero_justified")
    row = _record(0, estimate_reference_cross_covariance=None)
    result = compare_state_reference([row], contract, minimum_independent_members=2)
    assert result["status"] == "unavailable_insufficient_members"
    with pytest.raises(ValueError, match="independence basis"):
        compare_state_reference(
            [dict(row, independence_basis="")],
            _contract(cross_covariance="zero_justified"),
            minimum_independent_members=2,
        )


def test_reconstruction_binds_contract_and_saved_records():
    contract = _contract()
    packet = {
        "contract": contract.to_dict(),
        "contract_sha256": contract.digest,
        "records": [_record(0)],
        "minimum_independent_members": 2,
        "alpha": 0.01,
        "family_test_count": 1,
    }
    result = reconstruct_state_reference(packet)
    assert result["reconstructed_without_estimator"] is True
    assert len(result["packet_sha256"]) == 64
    packet["contract_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="contract digest"):
        reconstruct_state_reference(packet)


def test_duplicate_units_are_rejected_before_scoring():
    with pytest.raises(ValueError, match="unique"):
        compare_state_reference([_record(0), _record(0)], _contract(), minimum_independent_members=2)


def test_single_reference_section_can_bind_to_a_forecast_row_without_qualifying():
    row = _record(0)
    forecast = {
        "frame": "ECI",
        "origin": "Earth",
        "epoch_scale": "UTC",
        "epoch_s": row["epoch_s"],
        "epoch_anchor": row["epoch_anchor"],
        "horizon_s": row["horizon_s"],
        "state": row["estimate"],
        "covariance": row["estimate_covariance"],
    }
    result = validate_state_reference_record(row, _contract(), forecast_row=forecast)
    assert result["status"] == "validated_record"
    assert result["qualification_status"] == "unavailable_single_record"
    assert result["tie_in"]["status"] == "matched"
    forecast["epoch_s"] += 1.0
    with pytest.raises(ValueError, match="epoch_s"):
        validate_state_reference_record(row, _contract(), forecast_row=forecast)


def test_state_reference_directional_cross_covariance_and_strict_identity():
    r = _record()
    c = np.eye(6) * 0.05
    c[0, 3] = 0.025
    r["estimate_reference_cross_covariance"] = c.tolist()
    expected = 1.1 * np.eye(6) - c - c.T
    result = compare_state_reference([r], _contract())
    error = np.subtract(r["estimate"], r["reference"])
    assert result["state_nees"][0] == pytest.approx(error @ np.linalg.solve(expected, error))
    assert np.asarray(result["rtn_effective_covariance_si"]).shape == (1, 6, 6)
    with pytest.raises(ValueError, match="relabelled"):
        compare_state_reference(
            [r, dict(r, member_id="other", arc_id="other", independent_unit_id="other")], _contract()
        )
    with pytest.raises(ValueError, match="zero cross"):
        compare_state_reference([r], _contract(cross_covariance="zero_justified"))


def test_diagnostic_requires_matching_cartesian_estimate_and_time():
    from sim.estimation.covariance_diagnostics import SCHEMA, diagnose
    from sim.estimation.od_dynamics import CartesianEstimate, ODFrame

    frame = ODFrame("NAIF:399", "EME2000", "2451545.0", 3600.0, "UTC JD anchor + scenario seconds", "test")
    attrs = dict(frame=frame.axes, origin=frame.origin, epoch_scale=frame.time_scale, epoch_anchor=frame.epoch)
    r = _record(epoch_s=3600.0, **attrs)
    s = CartesianEstimate(frame, r["estimate"], r["estimate_covariance"]).to_dict()
    packet = dict(
        schema=SCHEMA,
        object_id="demo",
        forecast=[s],
        forecast_origin_s=0,
        reference=dict(contract=_contract(**attrs).to_dict(), record=r),
    )
    assert diagnose(packet)["reference"]["tie_in"]["status"] == "matched"
    # JSON serialization and independent products can differ by a few
    # floating-point ulps while denoting the same elapsed epoch.
    r["epoch_s"] += 5.0e-10
    assert diagnose(packet)["reference"]["tie_in"]["status"] == "matched"
    s["state"][0] += 1e-7
    with pytest.raises(ValueError, match="state"):
        diagnose(packet)


def test_joint_moments_detect_wrong_position_velocity_coupling_at_fixed_energy():
    from sim.estimation import state_error_diagnostics

    rng = np.random.default_rng(338)
    identity = np.broadcast_to(np.eye(6), (500, 6, 6))
    errors = rng.standard_normal((500, 6))
    assert state_error_diagnostics(errors, identity)["passed"]
    # A sign substitution leaves the 6D NEES and every marginal square unchanged.
    errors[:, 3] = np.copysign(errors[:, 3], errors[:, 0])
    report = state_error_diagnostics(errors, identity)
    assert not report["passed"]
    assert all(row["passed"] for row in report["marginal_energy"].values())
    assert [row["indices"] for row in report["whitened_pairs"] if not row["passed"]] == [[0, 3]]


def test_velocity_marginal_is_not_conditional_on_position():
    from sim.estimation import state_error_diagnostics

    covariance = np.eye(6)
    covariance[0, 3] = covariance[3, 0] = 0.75
    errors = np.array([[1.0, 0, 0, 0, 0, 0], [1.0, 0, 0, 1, 0, 0]])
    report = state_error_diagnostics(errors, [covariance] * 2)
    assert report["velocity_nees"] == [0.0, 1.0]
    assert report["state_nees"][0] > 1
    assert not report["passed"]
    assert any(pair["cosine"] is None for pair in report["whitened_pairs"])


def test_curved_diagnostic_does_not_replace_the_cartesian_gate():
    report = compare_state_reference([_record(0), _record(1)], _contract())
    assert report["status"] == "unavailable_insufficient_members"
    assert report["curvilinear_ric"]["status"] == "diagnostic_only"
    assert len(report["curvilinear_ric"]["state_nees"]) == 2
    row = _record()
    row["reference"][0] *= -1
    single = validate_state_reference_record(row, _contract())
    assert single["curvilinear_ric"]["status"] == "unavailable"
    assert single["state_nees"] > 1.0
