"""E property estimates stay bound to U2, U3 and the same measured arc."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

from sim.orbint.force_properties import infer_forces, verify_forces

_EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/force_properties.py"))
generate = _EXAMPLE["generate"]


@pytest.fixture(scope="module")
def reports():
    return {
        case: (generate(case, seed=417), infer_forces(generate(case, seed=417)))
        for case in (
            "nominal",
            "weak_short_arc",
            "eclipse",
            "density_uncertain",
            "attitude_context",
            "attitude_supplied",
            "tight_prior",
        )
    }


def test_request_is_truth_free_and_has_a_reserved_arc(reports):
    request, receipt = reports["nominal"]
    assert set(request) == {
        "times_s",
        "states",
        "measurement_ids",
        "fit_through_s",
        "covariance",
        "models",
        "bounds",
        "profile_points",
        "delta_chi2",
    }
    assert len(request["times_s"]) == len(request["states"]) == len(request["measurement_ids"])
    assert request["fit_through_s"] == 450.0
    assert request["times_s"][-1] > request["fit_through_s"]
    assert len(request["covariance"]) == 6 * len(request["times_s"])
    assert "truth" not in json.dumps(request).lower()
    assert receipt["data"]["component_claims"]["status"] == "withheld"
    assert receipt["data"]["intent_established"] is False


def test_nominal_properties_are_conditional_and_replayable(reports):
    request, receipt = reports["nominal"]
    data = receipt["data"]
    assert all(item["status"] == "conditional" for item in data["properties"].values())
    assert all(item["value"] is not None and item["interval"] is not None for item in data["properties"].values())
    assert all(model["measurement_order"] for model in data["models"])
    assert verify_forces(request, receipt, expected_sha256=receipt["sha256"])


def test_weak_arc_and_eclipse_withhold_unsupported_terms(reports):
    weak = reports["weak_short_arc"][1]["data"]["properties"]
    eclipse = reports["eclipse"][1]["data"]["properties"]
    assert weak["srp_m2_kg"]["status"] == "withheld"
    assert "weak_geometry" in weak["srp_m2_kg"]["reasons"] or "regime_boundary_limited" in weak["srp_m2_kg"]["reasons"]
    assert eclipse["srp_m2_kg"]["status"] == "withheld"
    assert "rank_deficient" in eclipse["srp_m2_kg"]["reasons"]


def test_density_alternatives_are_compared_on_the_same_rows(reports):
    density = reports["density_uncertain"][1]["data"]
    request = reports["density_uncertain"][0]
    assert [model["id"] for model in request["models"]] == ["density-low", "density-high"]
    assert len(density["models"]) == 2
    assert all(model["measurement_order"] == density["models"][0]["measurement_order"] for model in density["models"])
    assert density["properties"]["drag_m2_kg"]["status"] == "withheld"
    assert density["properties"]["srp_m2_kg"]["status"] == "withheld"
    assert density["properties"]["drag_m2_kg"]["reasons"] == ["multiple_adequate_contexts"]
    low, high = density["models"]
    assert "density scale 1.0" in low["assumptions"]
    assert "density scale 1.25" in high["assumptions"]
    assert low["properties"]["drag_m2_kg"]["value"] > high["properties"]["drag_m2_kg"]["value"]


def test_attitude_alternatives_and_supplied_context_use_the_same_data(reports):
    context_request, context_receipt = reports["attitude_context"]
    supplied_request, supplied_receipt = reports["attitude_supplied"]
    assert context_request["times_s"] == supplied_request["times_s"]
    assert context_request["states"] == supplied_request["states"]
    assert context_request["covariance"] == supplied_request["covariance"]
    assert [model["id"] for model in context_request["models"]] == [
        "attitude-profile",
        "density-equivalent",
        "fixed-both",
    ]
    assert len(context_receipt["data"]["models"]) == 3
    assert all(
        context_receipt["data"]["properties"][key]["status"] == "withheld" for key in ("drag_m2_kg", "srp_m2_kg")
    )
    assert context_receipt["data"]["properties"]["drag_m2_kg"]["reasons"] == ["multiple_adequate_contexts"]
    assert context_receipt["data"]["models"][0]["profiles"]["drag_m2_kg"]
    assert context_receipt["data"]["models"][1]["profiles"]["drag_m2_kg"]
    profile_model, density_model, fixed_model = context_receipt["data"]["models"]
    assert profile_model["profiles"]["srp_m2_kg"]["interval"] != density_model["profiles"]["srp_m2_kg"]["interval"]
    assert (
        abs(profile_model["properties"]["srp_m2_kg"]["value"] - density_model["properties"]["srp_m2_kg"]["value"])
        > 1.0e-3
    )
    assert fixed_model["properties"]["drag_m2_kg"]["status"] == "withheld"
    assert context_receipt["data"]["models"][0]["dynamics"]["area_profile"] != context_receipt["data"]["models"][1][
        "dynamics"
    ].get("area_profile")
    supplied_data = supplied_receipt["data"]
    assert len(supplied_data["models"]) == 1
    assert all(supplied_data["properties"][key]["status"] == "conditional" for key in ("drag_m2_kg", "srp_m2_kg"))
    assert all(
        supplied_data["properties"][key]["interval"][0] <= value <= supplied_data["properties"][key]["interval"][1]
        for key, value in (("drag_m2_kg", 20.0 * 2.2 / 300.0), ("srp_m2_kg", 20.0 * 1.2 / 300.0))
    )
    assert context_receipt["data"]["component_claims"]["status"] == "withheld"
    assert supplied_data["component_claims"]["status"] == "withheld"


def test_tight_prior_does_not_change_data_only_observability(reports):
    ordinary = reports["nominal"][1]["data"]["models"][0]["observability"]
    tight_model = reports["tight_prior"][1]["data"]["models"][0]
    tight = tight_model["observability"]
    assert (
        ordinary["data_only"]["physical_rank_after_nuisance_projection"]
        == tight["data_only"]["physical_rank_after_nuisance_projection"]
    )
    assert tight_model["prior_fit"] is not None


def test_row_mask_and_covariance_mutations_fail_closed(reports):
    request, receipt = reports["nominal"]
    changed = copy.deepcopy(request)
    changed["measurement_ids"][0] = "tampered"
    with pytest.raises(ValueError):
        verify_forces(changed, receipt, expected_sha256=receipt["sha256"])
    changed = copy.deepcopy(request)
    changed["covariance"][0] *= 4.0
    with pytest.raises(ValueError):
        verify_forces(changed, receipt, expected_sha256=receipt["sha256"])
    changed = copy.deepcopy(request)
    changed["times_s"].pop(0)
    with pytest.raises(ValueError):
        infer_forces(changed)


@pytest.mark.parametrize(
    "case",
    [
        "nominal",
        "weak_short_arc",
        "eclipse",
        "density_uncertain",
        "attitude_context",
        "attitude_supplied",
        "tight_prior",
    ],
)
def test_generated_cases_are_json_ready(case):
    json.dumps(generate(case), allow_nan=False)
