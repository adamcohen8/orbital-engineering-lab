"""E recurring operating-constraint rules stay bound to OEL histories/U2/U3."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

from sim.orbint.resource_properties import infer_resources, verify_resources

_EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/resource_properties.py"))
generate = _EXAMPLE["generate"]


def test_threshold_rule_is_replayable_and_model_dependent() -> None:
    request = generate("threshold")
    receipt = infer_resources(request)

    assert receipt["preferred_rule_id"] == "thermal_limit"
    assert receipt["claim"] == {
        "status": "supported",
        "rule_id": "thermal_limit",
        "claim_parameter": "threshold_response",
        "model_dependent": True,
        "reason": None,
    }
    assert receipt["intent_established"] is False
    assert receipt["u2_binding"]["measurement_ids"] == receipt["operation_ids"]
    assert receipt["u3_binding"]["measurement_ids"] == receipt["operation_ids"]
    assert verify_resources(request, receipt, expected_sha256=receipt["sha256"])


def test_competing_schedule_model_is_withheld_when_preference_disappears() -> None:
    receipt = infer_resources(generate("ambiguous"))

    assert receipt["preferred_rule_id"] is None
    assert receipt["claim"]["status"] == "withheld"
    assert receipt["claim"]["reason"] == "U3 does not individually support the top rule parameter"
    assert receipt["margin_nats"] == 0.0
    assert all(value is None for value in receipt["leave_one_cycle_preference"].values())
    assert all(item["accuracy"] == 1.0 for item in receipt["comparisons"])


def test_u3_result_is_recomputed_in_full_including_rank() -> None:
    request = generate("threshold")
    request["u3_result"]["data_only"]["rank"] += 1

    with pytest.raises(ValueError, match="U3 result replay digest mismatch"):
        infer_resources(request)


def test_u3_design_row_mask_and_source_context_are_bound() -> None:
    request = generate("threshold")
    receipt = infer_resources(request)

    changed_rows = copy.deepcopy(request)
    changed_rows["u3_request"]["row_ids"][0] = "not-the-operation"
    with pytest.raises(ValueError):
        verify_resources(changed_rows, receipt, expected_sha256=receipt["sha256"])

    changed_context = copy.deepcopy(request)
    changed_context["dynamics"]["revision"] = "substitute-model"
    with pytest.raises(ValueError):
        verify_resources(changed_context, receipt, expected_sha256=receipt["sha256"])


def test_activity_history_and_u2_errors_are_required() -> None:
    request = generate("threshold")
    receipt = infer_resources(request)

    missing_activity = copy.deepcopy(request)
    missing_activity["histories"]["resource_activities"].pop()
    with pytest.raises(ValueError, match="does not bind one OEL activity"):
        infer_resources(missing_activity)

    changed_u2 = copy.deepcopy(request)
    changed_u2["u2_packet"]["forecast"]["covariance"][0][0] *= 2.0
    with pytest.raises(ValueError):
        verify_resources(changed_u2, receipt, expected_sha256=receipt["sha256"])

    with pytest.raises(ValueError, match="expected_sha256 is required"):
        verify_resources(request, receipt, expected_sha256="")


def test_substituted_design_cannot_claim_even_with_recomputed_rank():
    from sim.estimation.physical_observability import analyze_physical_observability

    request = generate("ambiguous")
    request["u3_request"]["design"][0][0] = 0.25
    request["u3_result"] = analyze_physical_observability(request["u3_request"])
    with pytest.raises(ValueError, match="design"):
        infer_resources(request)
    request = generate("threshold")
    request["rules"][0]["threshold"] = 350.0
    with pytest.raises(ValueError, match="digest"):
        infer_resources(request)
