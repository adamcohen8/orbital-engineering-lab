"""Integration checks for U4/U5 engineering clients and J8--J10."""

from __future__ import annotations

import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.comparison_contract import observation_packet
from sim.orbint.engineering_decisions import (
    assess_engineering_observation,
    compare_navigation_histories,
    generalization_matrix,
    inspect_engineering_knowledge,
    plan_engineering_objective,
    plan_engineering_observation,
    study_next_observation,
    study_unnecessary_maneuver,
)
from sim.orbint.hypotheses import issue_models

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = runpy.run_path(str(ROOT / "examples/tracking_od/engineering_decisions.py"))
POLICY = runpy.run_path(str(ROOT / "examples/tracking_od/policy_study.py"))


@pytest.fixture(scope="module")
def opportunity():
    return EXAMPLE["opportunity_case"]()


@pytest.fixture(scope="module")
def policy_issue():
    _question, discovery, _selection, _confirmation = POLICY["generate"]("altitude")
    return issue_models(discovery, POLICY["navigation_study"](), expected_sha256=discovery["sha256"])


def _alias_map(issue):
    return {model["aliases"][0]["id"]: model["id"] for model in issue["data"]["models"] if model.get("aliases")}


def test_u4_freezes_selection_and_preserves_no_observation_and_missing_counterfactual(opportunity):
    issue, request = opportunity
    plan = plan_engineering_observation(issue, request, expected_sha256=issue["sha256"])
    assert plan["status"] == "complete"
    assert plan["selected_id"] == "later"
    assert plan["no_observation"]["id"] == "no_observation"
    assert plan["future_values_used"] is False
    assert plan["no_scheduling"] is True

    observed = observation_packet("study", issue["data"]["plan"]["rows"], {"later": 3.0})
    result = assess_engineering_observation(
        plan["proposal"],
        issue,
        observed,
        expected_sha256=plan["proposal"]["sha256"],
        observations_sha256=observed["sha256"],
    )
    assert result["status"] == "complete"
    assert result["missing_counterfactuals"] == ["early"]
    assert result["future_values_used"] is True
    assert result["no_scheduling"] is True


def test_u4_impossible_budget_returns_no_solution(opportunity):
    issue, request = opportunity
    request = deepcopy(request)
    request["budget"]["max_cost"] = 0.0
    result = plan_engineering_observation(issue, request, expected_sha256=issue["sha256"])
    assert result["status"] == "no_feasible"
    assert result["selected_id"] is None
    assert result["no_observation"]["expected_gain_nats"] == 0


def test_state_accuracy_objective_uses_exact_owner_schedule_set():
    request = EXAMPLE["objective_request"]("state_accuracy")
    result = plan_engineering_objective(request)
    assert result["status"] == "selected"
    assert result["selected_id"] == "early+later"
    assert result["no_observation"]["id"] == "no_observation"
    assert result["exact_enumeration"]["evaluated_schedule_count"] == 4
    assert result["exact_enumeration"]["complete_power_set"] is True
    assert [row["id"] for row in result["alternatives"]] == ["no_observation", "early", "later", "early+later"]
    assert all(row["cost"] <= 2.0 for row in result["alternatives"])
    assert result["future_values_used"] is False
    assert result["no_scheduling"] is True


def test_parameter_information_objective_uses_u3_rank_controls_and_common_costs():
    request = EXAMPLE["objective_request"]("parameter_information")
    result = plan_engineering_objective(request)
    assert result["status"] == "selected"
    assert result["selected_id"] == "early+later"
    selected = result["selected"]
    assert selected["rank"] == 2
    assert selected["rank_ok"] is True
    assert selected["information_gain"] > 0
    assert result["rank_control"]["parameter_names"] == ["bias", "scale"]
    assert result["alternatives"][0]["id"] == "no_observation"
    assert result["alternatives"][0]["information_gain"] == 0.0
    assert "Shared station errors" in " ".join(result["evidence_limitations"])


def test_parameter_rank_control_can_leave_no_rank_sufficient_schedule():
    request = EXAMPLE["objective_request"]("parameter_information")
    request["budget"] = {"max_cost": 1.0, "max_count": 1}
    request["rank_control"]["require_full_rank"] = True
    result = plan_engineering_objective(request)
    assert result["status"] == "no_rank_sufficient"
    assert result["selected_id"] is None
    assert all(row["feasible"] for row in result["alternatives"][1:3])
    assert all(not row["rank_ok"] for row in result["alternatives"][1:3])
    assert result["alternatives"][3]["feasibility_reasons"] == ["cost_budget", "count_budget"]


def test_u5_exposes_packet_access_without_truth(policy_issue):
    aliases = _alias_map(policy_issue)
    delayed = inspect_engineering_knowledge(
        policy_issue,
        expected_sha256=policy_issue["sha256"],
        model_id=aliases["altitude_delayed"],
        decision_index=0,
    )
    outage = inspect_engineering_knowledge(
        policy_issue,
        expected_sha256=policy_issue["sha256"],
        model_id=aliases["altitude_outage"],
        decision_index=1,
    )
    assert delayed["access_status"] == "propagated"
    assert outage["access_status"] == "held"
    assert delayed["state_age_s"] == pytest.approx(0.0)
    assert outage["packet_age_s"] > 0
    assert delayed["truth_excluded"] is True
    assert "truth_state" not in repr(delayed)


def test_j8_groups_visible_histories_and_never_establishes_intent(policy_issue):
    cross = compare_navigation_histories(policy_issue, expected_sha256=policy_issue["sha256"])
    study = study_unnecessary_maneuver(policy_issue, expected_sha256=policy_issue["sha256"])
    assert cross["status"] == "complete"
    assert cross["intent_established"] is False
    assert cross["truth_excluded"] is True
    assert study["status"] == "complete"
    assert study["baseline"]["issue_sha256"] == policy_issue["sha256"]
    assert study["later_child"] is None
    assert study["unsupported_mechanisms_remain_unknown"] is True
    assert any("altitude" in group for group in cross["decision_trace_groups"])


def test_j9_freezes_then_reveals(opportunity):
    issue, request = opportunity
    proposal = plan_engineering_observation(issue, request, expected_sha256=issue["sha256"])["proposal"]
    frozen = study_next_observation(proposal, issue, expected_sha256=proposal["sha256"])
    assert frozen["status"] == "frozen"
    assert frozen["future_values_used"] is False
    observed = observation_packet("study", issue["data"]["plan"]["rows"], {"later": 3.0})
    assessed = study_next_observation(
        proposal,
        issue,
        expected_sha256=proposal["sha256"],
        observations=observed,
        observations_sha256=observed["sha256"],
    )
    assert assessed["status"] == "assessed"
    assert assessed["recommendation"] == frozen["recommendation"]
    assert assessed["assessment"]["missing_counterfactuals"] == ["early"]


def test_j10_runs_five_clients_without_search(policy_issue, opportunity):
    issue, request = opportunity
    forecasts = policy_issue["data"]["search"]["data"]["issued"]["data"]["forecasts"]
    forecast = next(item for item in forecasts if item.get("variant", {}).get("decisions"))
    sensor = EXAMPLE["sensor_request"]()
    prediction = EXAMPLE["predict"](sensor)
    cases = {
        "sensor_performance": sensor,
        "flight_software_navigation": {
            "issue": policy_issue,
            "expected_sha256": policy_issue["sha256"],
            "model_id": forecast["ids"][0],
            "decision_index": 0,
        },
        "mission_design": {
            "prediction": prediction,
            "uncertainty_request": {"common_station_sigma": {"range_km": 0.01}},
            "observability_request": {
                "schema": "oel.physical_observability.request.v1",
                "design": [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
                "row_ids": ["r0", "r1", "r2"],
                "parameter_names": ["bias", "scale"],
                "parameter_units": ["km", "1"],
                "nuisance_names": ["bias"],
                "physical_names": ["scale"],
                "measurement_covariance": [1.0, 1.0, 1.0],
                "model": {"family": "engineering-client", "revision": "test"},
            },
        },
        "tracking_network": {"issue": issue, "request": request, "expected_sha256": issue["sha256"]},
        "formation_flight": EXAMPLE["formation_request"](),
    }
    result = generalization_matrix(cases)
    assert result["status"] == "complete"
    assert result["client_count"] == 5
    assert result["all_direct"] is True
    assert {name: value["status"] for name, value in result["clients"].items()} == {name: "complete" for name in cases}


def test_engineering_boundary_rejects_executable_input(opportunity):
    issue, request = opportunity
    with pytest.raises(ValueError, match="executable"):
        plan_engineering_observation(issue, dict(request, module="not-allowed"), expected_sha256=issue["sha256"])


@pytest.mark.parametrize("objective", ["state_accuracy", "parameter_information"])
@pytest.mark.parametrize("requirement", [None, 10.0])
def test_objective_can_cross_the_json_boundary(objective, requirement):
    from sim.orbint.interface import execute

    request = EXAMPLE["objective_request"](objective)
    if requirement is not None:
        request["network"]["constraints"]["position_requirement_km"] = requirement
    response = execute("engineering_observation_plan", inputs={"request": request}, full=True)
    assert response["ok"], response
    report = response["result"]
    assert report["constraints"]["position_requirement_km"] == requirement
    assert report["selected"]["position_requirement_km"] == requirement
    assert report["selected_id"] == "early+later"
