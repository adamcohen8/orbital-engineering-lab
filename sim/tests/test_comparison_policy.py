"""Native-observable bridge checks for frozen F policy forecasts."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.comparison_policy import project_policy_predictions
from sim.orbint.delivery import _seal
from sim.pro_tracking_od.continuous import validate_problem
from sim.tests.test_continuous_tracking_od import problem


def _snapshot(raw_problem):
    trusted_problem = copy.deepcopy(raw_problem)
    trusted_problem["analysis_mode"] = "continuous"
    trusted_problem["measurements"] = [
        row for row in trusted_problem["measurements"] if row["time_s"] <= trusted_problem["fit_through_s"]
    ]
    trusted_problem["closed_through_s"] = trusted_problem["fit_through_s"]
    return _seal(
        {
            "schema": "oel.orbint.tracking_snapshot.v1",
            "cutoff_s": trusted_problem["fit_through_s"],
            "problem": trusted_problem,
            "available_s": {row["measurement_id"]: row["time_s"] for row in trusted_problem["measurements"]},
            "model_available_s": 0.0,
            "independent_epochs": True,
        }
    )


def _issue(raw_problem, *, mechanism="passive_drift", offset=False):
    _, _, dynamics, _, _ = validate_problem(copy.deepcopy(raw_problem))
    times = [300.0, 360.0]
    state = np.asarray(raw_problem["initial_state"], dtype=float)
    predictions = []
    current = 0.0
    for time in times:
        current_state = dynamics.propagate_mean(state, current, time - current)
        predictions.append(current_state.tolist())
        state, current = current_state, time
    measurement_covariance = np.asarray(raw_problem["measurements"][0]["covariance"], dtype=float)
    state_covariance = np.eye(6 * len(times)) * 1.0e-5
    state_covariance[0, 6] = state_covariance[6, 0] = 2.0e-6
    joint = state_covariance + np.kron(np.eye(len(times)), measurement_covariance)
    forecast = {
        "ids": ["policy-1"],
        "variant": {"kind": "bias" if offset else mechanism},
        "predictions": predictions,
        "joint_covariance": joint.tolist(),
    }
    snapshot = _snapshot(raw_problem)
    issued = {
        "schema": "oel.orbint.competition.v1",
        "discovery_sha256": snapshot["sha256"],
        "cutoff_s": 240.0,
        "object_id": raw_problem["object_id"],
        "frame": raw_problem["inertial_frame"],
        "epoch_jd_utc": raw_problem["epoch_jd_utc"],
        "fit_count": 5,
        "fit_end_s": 240.0,
        "measurement_covariance": measurement_covariance.tolist(),
        "design": {"times_s": times, "hypotheses": [{"id": "policy-1", "variants": [{"kind": mechanism}]}]},
        "forecasts": [forecast],
    }
    search_data = {"schema": "oel.orbint.policy_search.v1", "plan": {}, "issued": _seal(issued)}
    issue_data = {
        "schema": "oel.orbint.policy_issue.v1",
        "discovery_sha256": snapshot["sha256"],
        "status": "issued",
        "models": [{"id": "policy-1", "mechanism": mechanism}],
        "search": _seal(search_data),
    }
    return _seal(issue_data), snapshot


def _pv_requests(raw_problem):
    return [
        {
            "kind": "pv",
            "measurement_id": "future-300",
            "time_s": 300.0,
            "inertial_frame": raw_problem["inertial_frame"],
            "vector": [0.0] * 6,
            "covariance": np.eye(6).tolist(),
        },
        {
            "kind": "pv",
            "measurement_id": "future-360",
            "time_s": 360.0,
            "inertial_frame": raw_problem["inertial_frame"],
            "vector": [0.0] * 6,
            "covariance": np.eye(6).tolist(),
        },
    ]


def test_policy_states_are_projected_through_native_owner_with_cross_epoch_covariance():
    raw = problem()
    issue, snapshot = _issue(raw)
    result = project_policy_predictions(
        issue,
        snapshot,
        _pv_requests(raw),
        expected_issue_sha256=issue["sha256"],
        expected_discovery_sha256=snapshot["sha256"],
    )
    assert result["data"]["schema"] == "oel.orbint.native_policy_prediction.v1"
    item = result["data"]["hypotheses"]["policy-1"]
    assert item["status"] == "predicted"
    assert item["covariance_kind"] == "state_only"
    assert item["packet"]["summary"]["predicted"] == 2
    assert len(item["covariance"]) == 12
    assert item["covariance_order"][0] == ["future-300", "x_km"]
    assert item["covariance_order"][-1] == ["future-360", "vz_km_s"]
    # The state covariance was correlated across epochs and the projection
    # retains that off-diagonal block.
    assert item["covariance"][0][6] == pytest.approx(2.0e-6, abs=1.0e-12)


def test_issue_and_discovery_pins_and_problem_binding_are_required():
    raw = problem()
    issue, snapshot = _issue(raw)
    with pytest.raises(ValueError, match="Pin both"):
        project_policy_predictions(
            issue, snapshot, _pv_requests(raw), expected_issue_sha256="", expected_discovery_sha256=snapshot["sha256"]
        )
    with pytest.raises(ValueError, match="different discovery"):
        project_policy_predictions(
            issue,
            snapshot,
            _pv_requests(raw),
            expected_issue_sha256=issue["sha256"],
            expected_discovery_sha256="e" * 64,
        )
    altered = copy.deepcopy(snapshot)
    altered["data"]["problem"]["initial_state"][0] += 1.0
    with pytest.raises(ValueError, match="digest"):
        project_policy_predictions(
            issue,
            altered,
            _pv_requests(raw),
            expected_issue_sha256=issue["sha256"],
            expected_discovery_sha256=snapshot["sha256"],
        )


def test_reporting_offset_is_explicitly_withheld_from_physical_projection():
    raw = problem()
    issue, snapshot = _issue(raw, offset=True)
    result = project_policy_predictions(
        issue,
        snapshot,
        _pv_requests(raw),
        expected_issue_sha256=issue["sha256"],
        expected_discovery_sha256=snapshot["sha256"],
    )
    item = result["data"]["hypotheses"]["policy-1"]
    assert item["status"] == "failed"
    assert item["failure"]["code"] == "nonphysical_reporting_offset"


def test_request_times_must_be_frozen_and_native_rows_must_match_frame():
    raw = problem()
    issue, snapshot = _issue(raw)
    late = _pv_requests(raw)
    late[0]["time_s"] = 301.0
    with pytest.raises(ValueError, match="frozen policy epoch"):
        project_policy_predictions(
            issue, snapshot, late, expected_issue_sha256=issue["sha256"], expected_discovery_sha256=snapshot["sha256"]
        )
    wrong = _pv_requests(raw)
    wrong[0]["inertial_frame"] = "GCRF"
    with pytest.raises(ValueError, match="frame"):
        project_policy_predictions(
            issue, snapshot, wrong, expected_issue_sha256=issue["sha256"], expected_discovery_sha256=snapshot["sha256"]
        )


def test_full_policy_to_native_holdout_recovers_cartesian_score():
    from sim.orbint.comparison import compare_observations, issue_policy_comparison
    from sim.orbint.comparison_calibration import synthetic_calibration
    from sim.orbint.comparison_contract import calibration_domain, observation_packet
    from sim.orbint.hypotheses import issue_models, rank_models

    generate = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/policy_study.py"))[
        "generate"
    ]
    study, early, selection, _ = generate("altitude")
    policy = issue_models(early, study, expected_sha256=early["sha256"])
    physical = policy["data"]["search"]["data"]["issued"]["data"]
    times = study["plan"]["selection_s"]
    requests = [
        dict(
            kind="pv",
            measurement_id=f"holdout-{t}",
            time_s=t,
            available_s=0,
            partition="holdout",
            vector=[0.0] * 6,
            covariance=physical["measurement_covariance"],
        )
        for t in times
    ]
    native = project_policy_predictions(
        policy, early, requests, expected_issue_sha256=policy["sha256"], expected_discovery_sha256=early["sha256"]
    )
    names = {m["mechanism"]: m["id"] for m in policy["data"]["models"]}
    packet = native["data"]["hypotheses"][names["altitude"]]["packet"]
    rows = []
    for row in packet["rows"]:
        mid = row["measurement_id"]
        for component, unit in zip(row["components"], row["units"], strict=True):
            rows.append(
                dict(
                    row_id=f"{mid}/{component}",
                    measurement_id=mid,
                    source_id=mid,
                    mask=True,
                    reason=None,
                    frame=packet["frame"],
                    time_system="UTC",
                    units=unit,
                    component=component,
                    epoch_s=row["time_s"],
                    profile="pv",
                )
            )
    cov = np.kron(np.eye(len(times)), physical["measurement_covariance"]).tolist()
    plan = dict(
        arc_id="mapping",
        regime="synthetic",
        rows=rows,
        draws=[dict(id="nominal", weight=1, parameters={})],
        control=names["passive_drift"],
        method="finite",
        noise=[
            dict(
                source_id="sensor",
                order=[r["row_id"] for r in rows],
                units=[r["units"] for r in rows],
                covariance=cov,
                provenance="Independent PV samples",
            )
        ],
    )
    cal = synthetic_calibration(calibration_domain(rows, "synthetic"), cov, seed=314, count=32)
    forecast = issue_policy_comparison(
        native, plan, cal, projection_sha256=native["sha256"], calibration_sha256=cal["sha256"]
    )
    values = [v for r in selection["data"]["problem"]["measurements"] if r["time_s"] in times for v in r["vector"]]
    observed = observation_packet("mapping", rows, dict(zip([r["row_id"] for r in rows], values, strict=True)))
    result = compare_observations(
        forecast, observed, expected_sha256=forecast["sha256"], observations_sha256=observed["sha256"]
    )
    legacy = rank_models(policy, selection, expected_sha256=policy["sha256"], selection_sha256=selection["sha256"])
    reference = legacy["data"]["ranking"]["data"]["report"]["summary"]
    assert result["data"]["preferred"] == names["altitude"]
    assert result["data"]["margins"][0]["margin_nats"] == pytest.approx(reference["margin_nats"], rel=1e-8)
