"""Open U3 physical-parameter observability engineering exercise."""

import json
import runpy
from pathlib import Path

import pytest

_EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/physical_constraints.py"))
PHYSICAL_NAMES = _EXAMPLE["PHYSICAL_NAMES"]
generate = _EXAMPLE["generate"]


def _short_result(*, profiles=False, shadow=False):
    return generate(
        {
            "duration_s": 600.0,
            "step_s": 60.0,
            "include_profiles": profiles,
            "include_shadow": shadow,
        }
    )


def test_u3_example_is_json_ready_and_binds_maintained_force_owners():
    result = _short_result()
    json.dumps(result, allow_nan=False)
    assert result["schema"] == "oel.physical_constraints_example.v1"
    assert "drag_plugin" in result["owner"]["drag"]
    assert "srp_plugin" in result["owner"]["solar_pressure"]
    assert result["u3_data_only"]["status"] == "ok"
    assert result["request_for_u3"]["schema"] == "oel.physical_observability.request.v1"
    assert result["u3_data_only"]["result"]["covariance_binding"]["source"] == "u2_packet"
    assert len(result["request_for_u3"]["row_ids"]) == result["design_summary"]["rows"]


def test_data_only_combinations_are_not_released_until_constraints_are_present():
    result = _short_result()
    data_only = result["u3_data_only"]["result"]["data_only"]
    constrained = result["u3_with_independent_constraints"]["result"]["constrained_data"]
    assert data_only["physical_rank_after_nuisance_projection"] < len(PHYSICAL_NAMES)
    assert not data_only["physical_full_rank_after_nuisance_projection"]
    assert constrained["physical_full_rank_after_nuisance_projection"]
    assert not result["engineering_decision"]["data_only_component_estimates_released"]
    assert result["engineering_decision"]["constrained_component_estimates_released"]
    assert all(item["ambiguity_returns"] for item in result["constraint_withdrawal"])


def test_profiles_refinement_units_and_regime_boundary_are_explicit():
    result = _short_result(profiles=True, shadow=True)
    assert result["profiles"]["owner"] == "sim.estimation.physical_profiles.profile_parameter"
    assert result["profiles"]["data_only_flat"]
    assert result["profiles"]["constraint_resolves_trade"]
    assert result["augmented_partial_cross_check"]["pass"]
    assert result["step_refinement"]["pass"]
    assert result["unit_invariance"]["pass"]
    assert result["regime_boundary"]["status"] == "regime_boundary"
    assert result["regime_boundary"]["zero_column_detected"]


def test_misleading_prior_does_not_change_data_only_answer():
    result = _short_result()
    prior = result["misleading_tight_prior"]
    assert prior["data_only_rank_unchanged"]
    assert prior["posterior_full_rank"]
    assert "does not add data observability" in prior["warning"]


@pytest.mark.parametrize("payload", [{"orientation": "unknown"}, {"duration_s": 601.0, "step_s": 60.0}])
def test_u3_request_validation_is_fail_closed(payload):
    with pytest.raises(ValueError):
        generate(payload)
