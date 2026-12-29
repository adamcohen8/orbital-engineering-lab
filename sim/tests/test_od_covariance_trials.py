"""Contract and small-run tests for independent OD covariance trials."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.estimation.od_covariance_trials import (
    _INTEGRATION_STEP_S,
    REGIMES,
    SCHEMA,
    _json_sha256,
    _member,
    _transition_covariance,
    inspect_packet,
    read_trial_packet,
    run_trials,
)


def test_protocol_rejects_less_than_independent_member_floor(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least 100"):
        run_trials(output_dir=tmp_path / "too-small", member_count=99)


@pytest.fixture(scope="module")
def small_trial_path(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("trial")
    run_trials(
        output_dir=output_dir,
        member_count=100,
        arc_times_s=(0.0, 30.0, 60.0),
        horizons_s=(120.0, 180.0),
        regimes=REGIMES[:1],
    )
    return output_dir / "od_covariance_trials.json"


def test_small_physical_trial_packet_preserves_members_and_arrays(tmp_path, small_trial_path) -> None:
    packet = read_trial_packet(small_trial_path)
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
    inspected = inspect_packet(small_trial_path)
    assert inspected["member_count"] == 100
    assert inspected["regime_ids"] == ["leo_circular"]

    from sim.review.od_covariance import review_covariance_trials

    replay = review_covariance_trials(small_trial_path)
    assert len(replay["groups"]) == 8
    last = replay["groups"][-1]
    assert last["epoch_s"] == 240 and last["horizon_s"] == 180
    assert last["assessment"]["position"]["realized_rms"] > 0
    assert last["assessment"]["independent_member_count"] == 100
    np.testing.assert_allclose(
        np.array(row["observed_measurements"]) - row["truth_arc_states"], row["measurement_errors"]
    )
    packet["regimes"][0]["member_ids"][0] = "corrupted"
    (tmp_path / "corrupt.json").write_text(json.dumps(packet), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        read_trial_packet(tmp_path / "corrupt.json")


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("state_units", "state units"),
        ("state_components", "state components"),
        ("smoothed_arc_errors", "terminal"),
        ("smoothed_forecast_covariances", "forecast"),
    ],
)
def test_review_rejects_inconsistent_resealed_evidence(tmp_path, small_trial_path, field, message):
    from sim.review.od_covariance import review_covariance_trials

    packet = json.loads(small_trial_path.read_text(encoding="utf-8"))
    block = packet["regimes"][0]
    if field == "state_units":
        block[field][0] = "m"
    elif field == "state_components":
        block[field][0], block[field][3] = block[field][3], block[field][0]
    elif field == "smoothed_arc_errors":
        block[field][0][-1][0] += 1.0
    else:
        block[field][0][0][0][0] += 1.0
    for item in (block, packet):
        del item["packet_sha256"]
        item["packet_sha256"] = _json_sha256(item)
    path = tmp_path / "inconsistent.json"
    path.write_text(json.dumps(packet), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        review_covariance_trials(path)


def test_returned_regimes_do_not_share_state_declarations(tmp_path):
    from sim.review.od_covariance import review_covariance_trials

    packet = run_trials(
        output_dir=tmp_path,
        member_count=100,
        arc_times_s=(0.0, 10.0, 20.0),
        horizons_s=(10.0, 20.0),
        regimes=REGIMES[:2],
    )
    first, other = packet["regimes"]
    first["state_components"][0] = "vx"
    first["state_units"][0] = "m"
    assert other["state_components"][0] == "x"
    assert other["state_units"][0] == "km"
    # Editing the returned packet must not alter review of the saved original.
    review = review_covariance_trials(tmp_path / "od_covariance_trials.json")
    assert review["source_packet_sha256"] == packet["packet_sha256"]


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


@pytest.mark.parametrize("model", ["two_body", "j2"])
@pytest.mark.parametrize("duration_s", [0.0, 9.125, 30.0, 1799.9999999999998, 3600.25, 41000.5])
def test_trial_coasts_match_scalar_steps_bit_for_bit(monkeypatch, model, duration_s) -> None:
    from sim import rust_orbit_backend
    from sim.dynamics.orbit.propagator import OrbitPropagator
    from sim.estimation.od_covariance_trials import _propagate, _propagator

    class ScalarPropagator(OrbitPropagator):
        """Keep the original per-step dispatch as an independent schedule reference."""

    calls = []
    history = rust_orbit_backend.propagate_history_eci

    def record_history(state, step, count, mu, **kwargs):
        calls.append((count, kwargs["include_j2"]))
        return history(state, step, count, mu, **kwargs)

    monkeypatch.setattr(rust_orbit_backend, "propagate_history_eci", record_history)
    candidate = _propagator(model)
    reference = ScalarPropagator(plugins=candidate.plugins.copy())
    initial = np.asarray(REGIMES[1].initial_state_km_s)
    start = -13.125
    expected = _propagate(reference, initial, start, start + duration_s)
    assert not calls
    actual = _propagate(candidate, initial, start, start + duration_s)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    assert candidate.last_numeric_path == reference.last_numeric_path
    if duration_s >= 30.0:
        assert sum(count for count, _ in calls) == int(duration_s // _INTEGRATION_STEP_S) - 1
        assert all(count <= 4096 and j2 == (model == "j2") for count, j2 in calls)
    else:
        assert not calls


def test_trial_history_does_not_substitute_other_zonal_forces(monkeypatch) -> None:
    from sim import rust_orbit_backend
    from sim.dynamics.orbit.propagator import OrbitPropagator, j3_plugin
    from sim.estimation.od_covariance_trials import _propagate

    def unexpected_history(*args, **kwargs):
        pytest.fail("J3 cannot use the two-body/J2 history kernel")

    monkeypatch.setattr(rust_orbit_backend, "propagate_history_eci", unexpected_history)
    propagator = OrbitPropagator(plugins=[j3_plugin])
    initial = np.asarray(REGIMES[0].initial_state_km_s)
    assert np.isfinite(_propagate(propagator, initial, 0.0, 60.0)).all()
    with pytest.raises(ValueError, match="Orbit propagation state must be finite"):
        _propagate(OrbitPropagator(), np.full(6, np.nan), 0.0, 60.0)
