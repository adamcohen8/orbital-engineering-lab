"""Native cislunar range and range-rate O5 contract checks."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.delivery import _seal
from sim.orbint.periodic_observations import (
    RESULT,
    SCHEDULE,
    compare_periodic_observations,
    issue_periodic_observation_predictions,
    make_periodic_observations,
)


def _schedule():
    rows = [
        dict(
            measurement_id="r100",
            time_s=100.0,
            component="range_km",
            units="km",
            observer_state_km_s=[0.0] * 6,
        ),
        dict(
            measurement_id="rr100",
            time_s=100.0,
            component="range_rate_km_s",
            units="km/s",
            observer_state_km_s=[0.0] * 6,
        ),
        dict(
            measurement_id="r200",
            time_s=200.0,
            component="range_km",
            units="km",
            observer_state_km_s=[0.0] * 6,
        ),
        dict(
            measurement_id="rr200",
            time_s=200.0,
            component="range_rate_km_s",
            units="km/s",
            observer_state_km_s=[0.0] * 6,
        ),
    ]
    return dict(
        schema=SCHEDULE,
        arc_id="cislunar-native-test",
        frame="Earth-Moon barycentric rotating",
        time_system="relative_seconds",
        observer_id="barycenter",
        rows=rows,
        covariance=np.diag([0.01**2, 0.001**2, 0.01**2, 0.001**2]).tolist(),
        min_margin_nats=1.0,
        min_upper_tail=1e-6,
        fidelity=dict(
            dynamics="circular_restricted_three_body",
            ephemeris="analytic_public_earth_moon",
            frame_transform="barycentric_rotating_native",
            measurement_operator="instantaneous_range_and_range_rate",
        ),
    )


def _fit():
    truth = [[1000.0, 0.0, 0.0, 0.2, 0.0, 0.0], [1020.0, 0.0, 0.0, 0.2, 0.0, 0.0]]
    free = [[1002.0, 0.0, 0.0, 0.2, 0.0, 0.0], [1022.0, 0.0, 0.0, 0.2, 0.0, 0.0]]
    cov = (np.eye(12) * 1e-8).tolist()
    data = dict(
        schema="oel.orbint.structure_fit.v1",
        request=dict(
            schema="oel.orbint.structure_request.v1",
            domain="cislunar",
            future_s=[100.0, 200.0],
        ),
        models=[
            dict(id="free", status="fitted", predictions=free, prediction_covariance=cov),
            dict(id="L1_N", status="fitted", predictions=truth, prediction_covariance=cov),
        ],
    )
    return _seal(data)


def test_native_operator_issues_and_scores_range_and_rate():
    schedule = _schedule()
    fit = _fit()
    fit_sha = fit["sha256"]
    schedule_sha = canonical_digest(schedule)
    issue = issue_periodic_observation_predictions(fit, schedule, fit_sha, schedule_sha)
    assert issue["data"]["schema"] == "oel.orbint.periodic_observation_issue.v1"
    assert issue["data"]["status"] == "issued"
    candidate = next(row for row in issue["data"]["predictions"] if row["id"] == "L1_N")
    assert candidate["values"] == pytest.approx([1000.0, 0.2, 1020.0, 0.2])

    observations = make_periodic_observations(
        schedule,
        {row["measurement_id"]: value for row, value in zip(schedule["rows"], candidate["values"], strict=True)},
        schedule_sha,
    )
    result = compare_periodic_observations(issue, observations, issue["sha256"], observations["sha256"])
    assert result["data"]["schema"] == RESULT
    assert result["data"]["status"] == "complete"
    assert result["data"]["outcome"] == "supported_within_model_set"
    assert result["data"]["preferred"] == "L1_N"
    assert result["data"]["gain_over_free_nats"] > 0


def test_native_rows_preserve_schedule_identity_and_reject_mixed_observer():
    schedule = _schedule()
    changed = copy.deepcopy(schedule)
    changed["rows"][1]["observer_state_km_s"][0] = 1.0
    with pytest.raises(ValueError, match="one observer state"):
        make_periodic_observations(changed, {row["measurement_id"]: 1.0 for row in changed["rows"]}, canonical_digest(schedule))

    fit = _fit()
    with pytest.raises(ValueError, match="Changed native observation schedule"):
        issue_periodic_observation_predictions(fit, schedule, fit["sha256"], "0" * 64)


def test_native_control_can_prefer_free_cartesian_forecast():
    schedule = _schedule()
    fit = _fit()
    schedule_sha = canonical_digest(schedule)
    issue = issue_periodic_observation_predictions(fit, schedule, fit["sha256"], schedule_sha)
    free = next(item for item in issue["data"]["predictions"] if item["id"] == "free")
    observations = make_periodic_observations(
        schedule,
        {row["measurement_id"]: value for row, value in zip(schedule["rows"], free["values"], strict=True)},
        schedule_sha,
    )
    result = compare_periodic_observations(issue, observations, issue["sha256"], observations["sha256"])
    assert result["data"]["outcome"] == "free_state_preferred"
    assert result["data"]["preferred"] is None
    assert result["data"]["strongest_structure"] == "L1_N"
    assert result["data"]["gain_over_free_nats"] < 0


def test_native_observation_packet_rejects_extra_or_missing_values():
    schedule = _schedule()
    schedule_sha = canonical_digest(schedule)
    values = {row["measurement_id"]: 1.0 for row in schedule["rows"]}
    with pytest.raises(ValueError, match="exactly one value"):
        make_periodic_observations(schedule, {**values, "extra": 1.0}, schedule_sha)
    with pytest.raises(ValueError, match="exactly one value"):
        make_periodic_observations(schedule, {key: value for key, value in values.items() if key != "r200"}, schedule_sha)


def test_native_inadequate_best_is_retained_without_promotion():
    schedule = _schedule()
    schedule["covariance"] = (np.eye(4) * 1e-12).tolist()
    schedule_sha = canonical_digest(schedule)
    fit_data = copy.deepcopy(_fit()["data"])
    truth = np.asarray(fit_data["models"][1]["predictions"], dtype=float)
    # A broad exact structural forecast remains adequate but has a lower
    # normalized density than a narrowly wrong, inadequate candidate.
    fit_data["models"][1]["prediction_covariance"] = (np.eye(12) * 1e-6).tolist()
    wrong = truth.copy()
    wrong[:, 0] += 6e-6
    fit_data["models"].append(
        dict(
            id="inadequate_structure",
            status="fitted",
            predictions=wrong.tolist(),
            prediction_covariance=(np.eye(12) * 1e-12).tolist(),
        )
    )
    fit = _seal(fit_data)
    issue = issue_periodic_observation_predictions(fit, schedule, fit["sha256"], schedule_sha)
    adequate_model = next(item for item in issue["data"]["predictions"] if item["id"] == "L1_N")
    observations = make_periodic_observations(
        schedule,
        {
            row["measurement_id"]: value
            for row, value in zip(schedule["rows"], adequate_model["values"], strict=True)
        },
        schedule_sha,
    )
    result = compare_periodic_observations(issue, observations, issue["sha256"], observations["sha256"])
    data = result["data"]
    assert data["best_tested"] == "inadequate_structure"
    assert data["best_adequate"] == "L1_N"
    assert data["alternatives"] == ["L1_N"]
    assert data["outcome"] == "ambiguous"
    assert data["preferred"] is None


@pytest.mark.parametrize("change", ["reverse", "duplicate", "arc_id", "fidelity"])
def test_resealed_native_packet_must_match_issued_schedule(change):
    schedule, fit = _schedule(), _fit()
    pin = canonical_digest(schedule)
    issue = issue_periodic_observation_predictions(fit, schedule, fit["sha256"], pin)
    values = dict(r100=1000.0, rr100=0.2, r200=1020.0, rr200=0.2)
    changed = make_periodic_observations(schedule, values, pin)["data"]
    if change == "reverse":
        changed["order"].reverse()
    elif change == "duplicate":
        changed["order"].append("r100")
    elif change == "arc_id":
        changed["arc_id"] = "different-arc"
    else:
        changed["fidelity"]["ephemeris"] = "different-ephemeris"
    packet = _seal(changed)
    with pytest.raises(ValueError, match="schedule"):
        compare_periodic_observations(issue, packet, issue["sha256"], packet["sha256"])


def test_legacy_issue_uses_projected_rows_as_covariance_order():
    schedule, fit = _schedule(), _fit()
    pin = canonical_digest(schedule)
    data = issue_periodic_observation_predictions(fit, schedule, fit["sha256"], pin)["data"]
    del data["order"]
    issue = _seal(data)
    values = dict(rr200=0.2, r200=1020.0, rr100=0.2, r100=1000.0)
    packet = make_periodic_observations(schedule, values, pin)
    result = compare_periodic_observations(issue, packet, issue["sha256"], packet["sha256"])
    assert result["data"]["preferred"] == "L1_N"
    packet["data"]["order"].reverse()
    changed = _seal(packet["data"])
    with pytest.raises(ValueError, match="schedule"):
        compare_periodic_observations(issue, changed, issue["sha256"], changed["sha256"])
