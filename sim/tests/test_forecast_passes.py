"""Regression checks for the H forecast/confirmation pass fixture."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.comparison import compare_observations, verify_comparison
from sim.orbint.comparison_contract import observation_packet, schedule

owner = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/forecast_passes.py"))
generate, score = owner["generate"], owner["score"]
PHASES = ("selection", "confirmation", "fresh")
HORIZONS = ("pass", "cycle", "long")


@pytest.fixture(scope="module")
def fixture():
    return generate()


def test_generate_is_json_safe_and_exposes_sealed_phase_contract(fixture):
    json.dumps(fixture, allow_nan=False)
    assert fixture["schema"] == "oel.orbint.forecast_passes.v1"
    assert fixture["source_vintage"] == "synthetic-civilian-mapping-v1"
    assert (
        canonical_digest({k: v for k, v in fixture["state"].items() if k != "source_sha256"})
        == fixture["state"]["source_sha256"]
    )
    assert [item["id"] for item in fixture["candidate_set"]] == ["passive", "persistence", "active"]

    for phase in PHASES:
        case = fixture[phase]
        issue, observations = case["issue"], case["observations"]
        assert set(issue) == {"data", "sha256"}
        assert set(observations) == {"data", "sha256"}
        assert issue["data"]["schema"] == "oel.orbint.native_issue.v1"
        assert observations["data"]["schema"] == "oel.orbint.native_observations.v1"
        assert issue["data"]["status"] == "issued"
        assert issue["data"]["plan"]["control"] == "passive"
        assert {candidate["id"] for candidate in issue["data"]["candidates"]} == {
            "passive",
            "persistence",
            "active",
        }
        assert case["issue_context"]["future_observations_hidden"] is True
        assert case["issue_context"]["future_weather_hidden"] is True
        assert case["issue_context"]["issue_cutoff_s"] == 0.0
        request = case["issue_context"]["observation_request"]
        assert request["schema"] == "oel.orbint.observation_opportunity.v1"
        assert request["observable"] == "ground_range_km"
        assert request["candidate_set"] == ["passive", "persistence", "active"]
        assert request["horizon_ids"] == list(HORIZONS)


def test_horizons_are_disjoint_fixed_site_visible_native_ranges(fixture):
    for phase in PHASES:
        case = fixture[phase]
        rows = case["issue"]["data"]["plan"]["rows"]
        row_ids = [row["row_id"] for row in rows]
        horizons = case["horizons"]
        assert [item["id"] for item in horizons] == list(HORIZONS)
        flattened = [row_id for horizon in horizons for row_id in horizon["row_ids"]]
        assert flattened == row_ids
        assert len(set(flattened)) == len(flattened) == 8
        assert all(horizon["start_s"] <= horizon["end_s"] for horizon in horizons)
        assert horizons[0]["end_s"] < horizons[1]["start_s"]
        assert horizons[1]["end_s"] < horizons[2]["start_s"]

        # The G receipt retains native U1 provenance, including the fixed site
        # and actual range operator. Every candidate sees one site per pass.
        for candidate in case["issue"]["data"]["candidates"]:
            attempt = candidate["attempts"][0]
            assert len(attempt["prediction"]) == len(rows)
            component_by_row = {f"{item['measurement_id']}/{item['component']}": item for item in attempt["components"]}
            for horizon in horizons:
                sites = {component_by_row[row_id]["provenance"]["station_id"] for row_id in horizon["row_ids"]}
                assert len(sites) == 1
            assert all(value > 0.0 for value in attempt["prediction"])


def test_default_active_truth_is_selected_and_replayable(fixture):
    for phase in PHASES:
        case = fixture[phase]
        result = score(case)
        assert result["data"]["status"] == "complete"
        assert result["data"]["outcome"] == "resolved_within_model_set"
        assert result["data"]["preferred"] == "active"
        assert verify_comparison(
            case["issue"],
            case["observations"],
            result,
            expected_sha256=case["issue"]["sha256"],
            observations_sha256=case["observations"]["sha256"],
            result_sha256=result["sha256"],
        )["verified"]


def test_future_values_are_separate_from_the_issued_forecast(fixture):
    case = fixture["selection"]
    plan = case["issue"]["data"]["plan"]
    values = case["observations"]["data"]["values"]
    assert set(values) == {row["row_id"] for row in plan["rows"]}
    assert all("observed" not in row and "values" not in row for row in plan["rows"])
    for candidate in case["issue"]["data"]["candidates"]:
        encoded = json.dumps(candidate, sort_keys=True)
        assert "observed" not in encoded
        assert "simulated" not in encoded

    # Replacing only the sealed future packet leaves the issued G digest fixed.
    altered_values = copy.deepcopy(values)
    first_id = next(iter(altered_values))
    altered_values[first_id] += 0.05
    rows = schedule(plan["rows"])
    altered = observation_packet(plan["arc_id"], rows, altered_values)
    changed = compare_observations(
        case["issue"],
        altered,
        expected_sha256=case["issue"]["sha256"],
        observations_sha256=altered["sha256"],
    )
    assert case["issue"]["sha256"] == fixture["selection"]["issue"]["sha256"]
    assert altered["sha256"] != case["observations"]["sha256"]
    assert changed["data"]["issue_sha256"] == case["issue"]["sha256"]


def test_reversal_tie_and_unknown_controls_are_predictable():
    reversal = generate(truths=("passive", "active", "active"))
    assert score(reversal["selection"])["data"]["preferred"] == "passive"
    assert score(reversal["confirmation"])["data"]["preferred"] == "active"
    assert score(reversal["fresh"])["data"]["preferred"] == "active"

    controls = generate(truths=("tie", "unknown", "active"))
    tie = score(controls["selection"])["data"]
    unknown = score(controls["confirmation"])["data"]
    assert tie["outcome"] in {"ambiguous", "no_supported_hypothesis"}
    assert unknown["outcome"] in {"ambiguous", "no_supported_hypothesis"}
    assert score(controls["fresh"])["data"]["preferred"] == "active"
