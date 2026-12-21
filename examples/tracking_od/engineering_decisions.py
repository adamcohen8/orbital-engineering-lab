"""Small public engineering-decision replay.

The script uses only synthetic, hand-checkable inputs.  It demonstrates the
frozen opportunity proposal, spacecraft-knowledge projection, navigation
cross, reveal, and five direct engineering clients.  It never schedules an
observation and never imports a private investigation or model service.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

from sim.estimation.forecast_tools import predict
from sim.orbint.comparison_contract import ISSUE, observation_packet
from sim.orbint.delivery import _seal
from sim.orbint.engineering_decisions import (
    generalization_matrix,
    plan_engineering_objective,
    plan_engineering_observation,
    study_next_observation,
    study_unnecessary_maneuver,
)
from sim.orbint.forecast_opportunities import REQUEST
from sim.orbint.hypotheses import issue_models


def opportunity_case():
    rows = []
    candidates = []
    for key, t in (("early", 200.0), ("later", 300.0)):
        rows.append(
            dict(
                row_id=key,
                source_id=key,
                measurement_id=key,
                profile="ground",
                component="range_km",
                epoch_s=t,
                frame="EME2000",
                time_system="UTC",
                units="km",
                mask=True,
                reason=None,
            )
        )
        candidates.append(
            dict(
                id=key,
                row_ids=[key],
                tracking_pass=dict(
                    pass_id=key,
                    station_id=key,
                    start_s=t,
                    end_s=t + 5,
                    cadence_s=5.0,
                    cost_station_minutes=1.0,
                    quality_sigma_km=1.0,
                    geometry_matrix=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                    forecast_issue_s=100.0,
                    sensor="range",
                ),
            )
        )
    plan = dict(arc_id="study", rows=rows, draws=[dict(id="fixed", weight=1.0)])
    models = []
    for name, values in (("a", [0.0, 0.0]), ("b", [2.0, 6.0])):
        models.append(
            dict(
                id=name,
                attempts=[
                    dict(
                        prediction=values,
                        covariance=[[1.0, 0.0], [0.0, 1.0]],
                        components=[dict(provenance=dict(station_id=row["row_id"])) for row in rows],
                    )
                ],
            )
        )
    issue = _seal(dict(schema=ISSUE, plan=plan, candidates=models, status="issued"))
    request = dict(
        schema=REQUEST,
        arc_id="study",
        cutoff_s=100.0,
        objective="hypothesis_discrimination",
        budget=dict(max_count=1, max_cost=1.0),
        network=dict(constraints=dict(horizon_start_s=100.0, horizon_end_s=500.0), candidates=candidates),
        model_weights=dict(a=0.5, b=0.5),
        seed=93,
        samples=64,
    )
    return issue, request


def objective_request(objective):
    candidates = []
    for identifier, time_s, geometry, parameter_geometry in (
        ("early", 200.0, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0]),
        ("later", 300.0, [0.0, 3.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0]),
    ):
        tracking_pass = {
            "pass_id": identifier,
            "station_id": identifier,
            "start_s": time_s,
            "end_s": time_s + 5.0,
            "cadence_s": 5.0,
            "cost_station_minutes": 1.0,
            "quality_sigma_km": 1.0,
            "geometry_matrix": [geometry],
            "forecast_issue_s": 100.0,
            "sensor": "range",
        }
        candidates.append(
            {
                "id": identifier,
                "tracking_pass": tracking_pass,
                "parameter_geometry": [parameter_geometry],
            }
        )
    request = {
        "schema": "oel.orbint.engineering_objective_request.v1",
        "objective": objective,
        "cutoff_s": 100.0,
        "budget": {"max_cost": 2.0, "max_count": 2},
        "network": {
            "constraints": {
                "horizon_start_s": 100.0,
                "horizon_end_s": 500.0,
                "forecast_matrix": [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                "prior_covariance": [[float(i == j) for j in range(6)] for i in range(6)],
                "max_evaluations": 8,
            },
            "candidates": candidates,
        },
    }
    if objective == "parameter_information":
        request["rank_control"] = {
            "parameter_names": ["bias", "scale"],
            "parameter_units": ["km", "1"],
            "physical_names": ["bias", "scale"],
            "nuisance_names": [],
            "prior_covariance": [[1.0, 0.0], [0.0, 1.0]],
            "minimum_rank": 1,
        }
    return request


def sensor_request():
    return {
        "epoch_utc": "2000-01-01T12:00:00Z",
        "issue_cutoff_s": 900,
        "trajectory": {
            "object_id": "OEL-SAT",
            "frame": "EME2000",
            "times_s": [901, 902, 903],
            "states": [[6878.0, 0.0, 0.0, 0.0, 7.0, 0.0]] * 3,
        },
        "requests": [
            {
                "measurement_id": f"s{time_s}",
                "time_s": time_s,
                "kind": "ground",
                "available_s": 0,
                "station_id": "S",
                "station": {"id": "S", "lat_deg": 10.0, "lon_deg": 79.0, "alt_km": 0.0},
                "components": ["range_km"],
                "units": ["km"],
                "uncertainty": {"matrix": [[0.01]]},
                "mask": True,
                "measurement_semantics": "reduced_geometric",
            }
            for time_s in [901, 902, 903]
        ],
    }


def formation_request():
    covariance = [[0.0] * 12 for _ in range(12)]
    for index in range(12):
        covariance[index][index] = 1.0e-4
    return {
        "schema": "oel.joint_arcs.v1",
        "epoch_utc": "2000-01-01T12:00:00Z",
        "frame": "EME2000",
        "objects": ["chief", "deputy"],
        "cutoff_s": 0.0,
        "arcs": [
            {
                "id": "initial",
                "time_s": 0.0,
                "available_s": 0.0,
                "objects": ["chief", "deputy"],
                "sources": ["synthetic-initial"],
                "boundary": {"kind": "initial"},
                "joint_covariance": covariance,
                "chief": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "deputy": [7000.0, 1.0, 0.0, 0.0, 7.5, 0.0],
            }
        ],
    }


def run():
    issue, request = opportunity_case()
    plan = plan_engineering_observation(issue, request, expected_sha256=issue["sha256"])
    state_plan = plan_engineering_objective(objective_request("state_accuracy"))
    parameter_plan = plan_engineering_objective(objective_request("parameter_information"))
    revealed = observation_packet("study", issue["data"]["plan"]["rows"], {"later": 3.0})
    next_observation = study_next_observation(
        plan["proposal"], issue, expected_sha256=plan["proposal"]["sha256"], observations=revealed, observations_sha256=revealed["sha256"]
    )

    policy = runpy.run_path(str(Path(__file__).with_name("policy_study.py")))
    _question, discovery, _selection, _confirmation = policy["generate"]("altitude")
    f_issue = issue_models(discovery, policy["navigation_study"](), expected_sha256=discovery["sha256"])
    maneuver = study_unnecessary_maneuver(f_issue, expected_sha256=f_issue["sha256"])

    forecasts = f_issue["data"]["search"]["data"]["issued"]["data"]["forecasts"]
    observed_forecast = next(item for item in forecasts if item.get("variant", {}).get("decisions"))
    sensor = sensor_request()
    prediction = predict(sensor)
    observability = {
        "schema": "oel.physical_observability.request.v1",
        "design": [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
        "row_ids": ["sample-r0", "sample-r1", "sample-r2"],
        "parameter_names": ["bias", "scale"],
        "parameter_units": ["km", "1"],
        "nuisance_names": ["bias"],
        "physical_names": ["scale"],
        "measurement_covariance": [1.0, 1.0, 1.0],
        "model": {"family": "sample", "revision": "engineering-decisions-v1"},
    }
    cases = {
        "sensor_performance": sensor,
        "flight_software_navigation": {
            "issue": f_issue,
            "expected_sha256": f_issue["sha256"],
            "model_id": observed_forecast["ids"][0],
            "decision_index": 0,
        },
        "mission_design": {
            "prediction": prediction,
            "uncertainty_request": {"common_station_sigma": {"range_km": 0.01}},
            "observability_request": observability,
        },
        "tracking_network": {"issue": issue, "request": request, "expected_sha256": issue["sha256"]},
        "formation_flight": formation_request(),
    }
    matrix = generalization_matrix(cases)
    return {
        "u4_status": plan["status"],
        "u4_selected": plan["selected_id"],
        "u4_future_values_used": plan["future_values_used"],
        "state_objective": {"status": state_plan["status"], "selected": state_plan["selected_id"]},
        "parameter_objective": {"status": parameter_plan["status"], "selected": parameter_plan["selected_id"]},
        "j8_status": maneuver["status"],
        "j8_intent_established": maneuver["intent_established"],
        "j9_status": next_observation["status"],
        "j9_missing_counterfactuals": next_observation["assessment"]["missing_counterfactuals"],
        "j10_status": matrix["status"],
        "j10_client_count": matrix["client_count"],
        "j10_all_direct": matrix["all_direct"],
        "issue_sha256": f_issue["sha256"],
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
