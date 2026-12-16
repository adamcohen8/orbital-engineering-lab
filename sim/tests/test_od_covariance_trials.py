"""Contract and small-run tests for independent OD covariance trials."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.estimation.od_covariance_trials import (
    _INTEGRATION_STEP_S,
    REGIMES,
    SCHEMA,
    _member,
    _transition_covariance,
    inspect_packet,
    read_trial_packet,
    run_trials,
)


def test_protocol_rejects_less_than_independent_member_floor(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least 100"):
        run_trials(output_dir=tmp_path / "too-small", member_count=99)


def test_small_physical_trial_packet_preserves_members_and_arrays(tmp_path) -> None:
    packet = run_trials(
        output_dir=tmp_path / "trial",
        member_count=100,
        arc_times_s=(0.0, 30.0, 60.0),
        horizons_s=(120.0, 180.0),
        regimes=REGIMES[:1],
    )
    assert packet["schema"] == SCHEMA
    assert packet["protocol"]["member_count"] == 100
    row = packet["regimes"][0]
    assert len(row["member_ids"]) == 100
    assert len(set(row["member_ids"])) == 100
    assert np.asarray(row["filtered_forecast_errors"]).shape == (100, 2, 6)
    assert np.asarray(row["filtered_forecast_covariances"]).shape == (100, 2, 6, 6)
    assert np.asarray(row["smoothed_forecast_errors"]).shape == (100, 2, 6)
    assert len(row["filtered_coverage"]) == 2
    assert len(row["smoothed_coverage"]) == 2
    inspected = inspect_packet(tmp_path / "trial" / "od_covariance_trials.json")
    assert inspected["member_count"] == 100
    assert inspected["regime_ids"] == ["leo_circular"]

    from sim.review.od_covariance import review_covariance_trials

    replay = review_covariance_trials(tmp_path / "trial" / "od_covariance_trials.json")
    assert len(replay["groups"]) == 8
    last = replay["groups"][-1]
    assert last["epoch_s"] == 240 and last["horizon_s"] == 180
    assert last["assessment"]["position"]["realized_rms"] > 0
    assert last["assessment"]["independent_member_count"] == 100
    np.testing.assert_allclose(
        np.array(row["observed_measurements"]) - row["truth_arc_states"], row["measurement_errors"]
    )
    raw = json.loads((tmp_path / "trial" / "od_covariance_trials.json").read_text(encoding="utf-8"))
    raw["regimes"][0]["member_ids"][0] = "corrupted"
    (tmp_path / "corrupt.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        read_trial_packet(tmp_path / "corrupt.json")


def test_transition_covariance_is_symmetric_and_finite() -> None:
    from sim.dynamics.orbit.propagator import OrbitPropagator

    propagator = OrbitPropagator(integrator="rk4")
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.4])
    covariance = np.diag([0.05**2] * 3 + [5e-5**2] * 3)
    _, propagated = _transition_covariance(
        propagator,
        state,
        covariance,
        0.0,
        120.0,
    )
    assert np.isfinite(propagated).all()
    np.testing.assert_allclose(propagated, propagated.T, atol=1e-14)


def test_forecast_horizons_are_elapsed_after_issue_and_substepped() -> None:
    row = _member(
        REGIMES[0],
        member_index=0,
        seed=161234,
        times_s=np.array([0.0, 30.0, 60.0]),
        horizons_s=np.array([120.0, 180.0]),
    )
    assert row["forecast_epochs_s"] == [180.0, 240.0]
    assert all(epoch > 60.0 for epoch in row["forecast_epochs_s"])
    assert _INTEGRATION_STEP_S <= 10.0
