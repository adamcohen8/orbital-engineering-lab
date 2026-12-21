"""Verification for bounded nonlinear physical-parameter profiles."""

import json

import numpy as np
import pytest

from sim.estimation.physical_profiles import check_step_refinement, profile_parameter


def _symmetric_model(parameters):
    value = parameters["drag_scale"]
    bias = parameters.get("bias", 0.0)
    return np.array([value * value + bias, 2.0 * value * value + bias])


def test_profile_refits_nuisance_and_preserves_disconnected_data_solutions():
    result = profile_parameter(
        [1.0, 2.0],
        "drag_scale",
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        _symmetric_model,
        nuisance_names=("bias",),
        nuisance_initial={"bias": 0.0},
        measurement_covariance=[1.0, 1.0],
        row_ids=("range", "range-rate"),
        row_units=("km", "km/s"),
        delta_objective_threshold=0.1,
        source_digest="synthetic-profile-input",
        issue_cutoff_s=123.0,
    )

    packet = result.to_dict()
    assert packet["schema"] == "oel.physical_profile.v1"
    assert packet["data_only"]["best_parameter_values"] == [-1.0, 1.0]
    assert packet["data_only"]["disconnected"]
    assert packet["data_only"]["disconnected_solution_count"] == 2
    assert packet["data_only"]["status"] == "disconnected_solutions"
    assert packet["profiles"][2]["nuisance_values"]["bias"] == pytest.approx(1.5)
    assert packet["input_binding"]["row_ids"] == ["range", "range-rate"]
    assert packet["input_binding"]["rows"][0]["unit"] == "km"
    assert packet["input_binding"]["source_digest"] == "synthetic-profile-input"
    json.dumps(packet, allow_nan=False)


def test_tight_prior_is_reported_separately_from_data_only_conclusion():
    result = profile_parameter(
        [1.0, 2.0],
        "drag_scale",
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        _symmetric_model,
        nuisance_names=("bias",),
        nuisance_initial={"bias": 0.0},
        delta_objective_threshold=0.1,
        prior={"mean": 0.0, "sigma": 0.01},
    )
    packet = result.to_dict()
    assert packet["data_only"]["best_parameter_values"] == [-1.0, 1.0]
    assert packet["with_prior"]["best_parameter_values"] == [0.0]
    assert packet["prior_influence"]["best_changed"]
    assert packet["prior_influence"]["data_only_preserved"]


def test_regime_boundary_is_explicit_when_the_best_grid_point_is_limited():
    result = profile_parameter(
        [1.0, 1.0],
        "area_scale",
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        lambda parameters: [parameters["area_scale"], parameters["area_scale"] ** 2],
        measurement_covariance=[1.0, 1.0],
        regime_bounds=(-1.0, 1.0),
        regime_labels=("low", "low", "nominal", "high", "high"),
        delta_objective_threshold=0.01,
    )
    boundary = result.to_dict()["regime_boundary"]
    summary = result.to_dict()["data_only"]
    assert summary["best_parameter_values"] == [1.0]
    assert summary["status"] == "regime_boundary_limited"
    assert boundary["touches_lower"] and boundary["touches_upper"]
    assert boundary["data_best_at_upper"]
    assert len(boundary["regime_label_transitions"]) == 2


def test_profile_is_invariant_to_a_consistent_change_of_measurement_units():
    values = [-1.0, -0.5, 0.0, 0.5, 1.0]

    def model(parameters):
        x = parameters["x"]
        bias = parameters.get("bias", 0.0)
        return np.array([x + bias, 2.0 * x - bias])

    nominal = profile_parameter(
        [0.5, 0.5],
        "x",
        values,
        model,
        nuisance_names=("bias",),
        nuisance_initial={"bias": 0.0},
        measurement_covariance=[1.0, 1.0],
        delta_objective_threshold=0.01,
    ).to_dict()

    def scaled_model(parameters):
        return 100.0 * model(parameters)

    scaled = profile_parameter(
        [50.0, 50.0],
        "x",
        values,
        scaled_model,
        nuisance_names=("bias",),
        nuisance_initial={"bias": 0.0},
        measurement_covariance=[10000.0, 10000.0],
        delta_objective_threshold=0.01,
    ).to_dict()
    assert nominal["data_only"]["best_parameter_values"] == scaled["data_only"]["best_parameter_values"]
    np.testing.assert_allclose(
        [row["objective_data"] for row in nominal["profiles"]],
        [row["objective_data"] for row in scaled["profiles"]],
    )


def test_step_refinement_requires_an_independent_path_for_qualification():
    def evaluator(parameters):
        return np.array([2.0 * parameters["x"], 3.0 * parameters["x"]])

    result = check_step_refinement(
        evaluator,
        {"x": 1.0},
        {"x": 0.1},
        independent_evaluator=evaluator,
        row_ids=("r0", "r1"),
        measurement_covariance=[4.0, 9.0],
        tolerance=1.0e-8,
    ).to_dict()
    assert result["status"] == "converged"
    assert result["qualified"]
    assert result["input_binding"]["row_ids"] == ["r0", "r1"]
    assert result["parameters"][0]["refinement_error"] < 1.0e-10

    unverified = check_step_refinement(evaluator, {"x": 1.0}, {"x": 0.1}).to_dict()
    assert unverified["status"] == "unverified_independent_path"
    assert not unverified["qualified"]


def test_step_refinement_rejects_a_boundary_crossing_without_calling_outside_model():
    def bounded(parameters):
        value = parameters["x"]
        if value < 0.0 or value > 1.0:
            raise AssertionError("outside model regime")
        return [value]

    result = check_step_refinement(
        bounded,
        {"x": 0.1},
        {"x": 0.3},
        independent_evaluator=bounded,
        parameter_bounds={"x": (0.0, 1.0)},
    ).to_dict()
    assert result["status"] == "regime_boundary_crossed"
    assert result["parameters"][0]["status"] == "regime_boundary_crossed"
    assert not result["qualified"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parameter_values": [0.0, 0.0]},
        {"row_ids": ("one",)},
        {"measurement_covariance": [0.0, 1.0]},
        {"nuisance_names": ("bias",), "nuisance_initial": {"bias": 0.0}, "nuisance_bounds": {"bias": (1.0, 0.0)}},
        {"regime_bounds": (0.0, 1.0), "parameter_values": [-1.0, 0.0, 1.0]},
    ],
)
def test_profile_inputs_fail_closed(kwargs):
    base = {
        "observed": [1.0, 2.0],
        "parameter_name": "x",
        "parameter_values": [-1.0, 0.0, 1.0],
        "evaluator": lambda parameters: [parameters["x"], parameters["x"]],
    }
    with pytest.raises(ValueError):
        profile_parameter(**{**base, **kwargs})
