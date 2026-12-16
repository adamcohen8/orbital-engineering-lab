"""Regress actual issue decisions separately from filter convergence."""

import json

import numpy as np
import pytest

from sim.od_operations.quality import assess_solution, validate_policy

POLICY = dict(max_age_s=100, max_position_sigma_m=50, max_rejected_fraction=0.3)


@pytest.fixture
def result():
    rows = [
        dict(
            time_s=t,
            filtered_state=[1.0] * 6,
            filtered_covariance=(np.eye(6) * 1e-6).tolist(),
            measurement_dimension=2,
            innovation=[1.0, 1.0],
            nis=2.0,
            measurement_accepted=True,
        )
        for t in (0.0, 4.0, 10.0, 30.0)
    ]
    return dict(
        identifiability=dict(dimension=6, data_rank=6, parameter_claim_gate_passed=True, weak_estimated_parameters=[]),
        accepted_count=4,
        records=rows,
        quality_gates=dict(covariance_symmetric_psd=True, evidence_status="ready_for_statistical_campaign"),
    )


def test_all_dispositions_and_unchanged_holdouts(result):
    def disposition(expected, **kwargs):
        quality = assess_solution(result, POLICY, issued_at_s=kwargs.pop("issued_at_s", 30), **kwargs)
        assert quality["status"] == expected
        assert quality["can_issue"] is (expected == "accepted")
        assert bool(quality["reasons"]) is (expected != "accepted")
        return json.loads(json.dumps(quality, allow_nan=False))

    clean = disposition("accepted")
    result["holdout"] = [dict(nis=1.0e10)]
    assert clean == disposition("accepted")
    disposition("degraded", issued_at_s=121)
    disposition("stale", issued_at_s=131)
    result["identifiability"]["data_rank"] = 5
    disposition("unobservable")
    result["identifiability"].update(data_rank=6, parameter_claim_gate_passed=False)
    disposition("review_required")
    result["quality_gates"]["slr_above_horizon"] = False
    disposition("rejected")


def test_uses_largest_forecast_and_joint_position_trace(result):
    def at(t, sigma):
        return dict(time_s=t, state=[0.0] * 6, covariance=(np.eye(6) * (sigma / 1000) ** 2).tolist())

    issue = assess_solution(result, POLICY, issued_at_s=30.0, ephemeris=[at(40, 30), at(60, 3)])
    assert issue["status"] == "rejected"
    assert issue["metrics"]["peak_position_sigma_m"] == pytest.approx(30 * np.sqrt(3))
    assert issue["metrics"]["peak_time_s"] == 40
    for invalid in ([at(10, 5)], [at(40, 3), at(40, 5)], [at(40, float("nan"))]):
        with pytest.raises(ValueError):
            assess_solution(result, POLICY, issued_at_s=30.0, ephemeris=invalid)


def test_rejections_contribute_to_nis_and_age(result):
    result["records"][-1].update(measurement_accepted=False, nis=50)
    result["accepted_count"] = 3
    issue = assess_solution(result, dict(POLICY, max_nis_per_dof=4), issued_at_s=30)
    assert issue["metrics"]["nis_per_dof"] == 7
    assert issue["metrics"]["age_s"] == 20
    assert issue["status"] == "review_required"
    assert assess_solution(result, POLICY, issued_at_s=120)["status"] == "stale"
    result["records"][-2]["measurement_accepted"] = False
    result["accepted_count"] = 2
    assert assess_solution(result, POLICY, issued_at_s=30)["status"] == "rejected"


@pytest.mark.parametrize(
    "patch",
    [
        {"min_accepted_epochs": 2},
        {"min_nis_per_dof": 3, "max_nis_per_dof": 1},
        {"max_rejected_fraction": 1.1},
        {"warning_fraction": False},
        {"max_age_s": float("nan")},
        {"max_position_sigma_m": 0},
        {"age": 20},
    ],
)
def test_invalid_policy(patch):
    with pytest.raises(ValueError):
        validate_policy(dict(POLICY, **patch))


def test_malformed_or_noncausal_evidence_never_accepts(result):
    for key, value in [
        ("nis", -1),
        ("time_s", 31.0),
        ("filtered_state", [1, 2, 3]),
        ("measurement_accepted", "true"),
        ("filtered_covariance", np.diag([1.0, 1.0, 1.0, -1e-20, 1.0, 1.0]).tolist()),
    ]:
        original = result["records"][-1][key]
        result["records"][-1][key] = value
        with pytest.raises(ValueError):
            assess_solution(result, POLICY, issued_at_s=30.0)
        result["records"][-1][key] = original
