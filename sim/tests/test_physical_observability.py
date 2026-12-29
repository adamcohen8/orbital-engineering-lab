"""Regression tests for the U3 local physical observability adapter."""

import copy

import numpy as np
import pytest

from sim.estimation.physical_observability import (
    REQUEST_SCHEMA,
    RESULT_SCHEMA,
    analyze_physical_observability,
)
from sim.estimation.uncertainty_propagation import (
    JointUncertaintyForecast,
    build_uncertainty_packet,
    uncertainty_packet_digest,
)


def _request(**overrides):
    request = {
        "schema": REQUEST_SCHEMA,
        "design": [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 2.0, 2.0, 1.0],
            [1.0, 3.0, 3.0, 0.0],
            [1.0, 4.0, 4.0, -1.0],
        ],
        "row_ids": ["m0", "m1", "m2", "m3"],
        "parameter_names": ["bias", "area", "density", "orientation"],
        "parameter_units": ["km", "m2", "kg/m3", "rad"],
        "nuisance_names": ["bias"],
        "physical_names": ["area", "density", "orientation"],
        "measurement_covariance": np.eye(4).tolist(),
        "model": {"family": "synthetic", "revision": "u3-test"},
    }
    request.update(overrides)
    return request


def test_data_only_reports_combinations_and_individual_withholding():
    result = analyze_physical_observability(_request())

    assert result["schema"] == RESULT_SCHEMA
    assert result["owner"] == "sim.estimation.arc_observability"
    assert result["data_only"]["physical_rank_after_nuisance_projection"] == 2
    assert result["data_only"]["conclusion"] == "only_combinations_identifiable_after_nuisance_projection"
    withholding = {row["parameter"]: row for row in result["data_only"]["individual_withholding"]}
    assert not withholding["area"]["individually_supported"]
    assert not withholding["density"]["individually_supported"]
    assert withholding["orientation"]["individually_supported"]
    assert result["data_only"]["observable_combinations"]
    assert result["data_only"]["singular_directions"]
    assert result["nuisance_projection"]["projected_out"]
    assert result["data_only"]["missing_constraint_or_observation"]


def test_direct_covariance_and_u2_packet_require_exact_joint_order():
    row_ids = [["arc-1", "range"], ["arc-1", "range_rate"]]
    packet = build_uncertainty_packet(
        forecast=JointUncertaintyForecast(
            np.asarray([[4.0, 1.0], [1.0, 2.0]]),
            "linear",
        ),
        metadata={"order": row_ids},
    )
    request = {
        "schema": REQUEST_SCHEMA,
        "design": [[1.0, 0.0], [0.0, 1.0]],
        "row_ids": row_ids,
        "parameter_names": ["x", "y"],
        "u2_packet": packet,
    }
    result = analyze_physical_observability(request)
    assert result["row_ids"] == ["arc-1:range", "arc-1:range_rate"]
    assert result["covariance_binding"]["source"] == "u2_packet"
    assert result["covariance_binding"]["exact_order_match"]
    assert result["data_only"]["full_parameter_rank"]

    wrong_order = copy.deepcopy(packet)
    wrong_order["metadata"]["order"] = list(reversed(row_ids))
    with pytest.raises(ValueError, match="digest mismatch"):
        analyze_physical_observability({**request, "u2_packet": wrong_order})
    altered = copy.deepcopy(packet)
    altered["forecast"]["covariance"][0][0] = 9.0
    with pytest.raises(ValueError, match="digest mismatch"):
        analyze_physical_observability({**request, "u2_packet": altered})
    wrong_order["digest"] = uncertainty_packet_digest(wrong_order)
    with pytest.raises(ValueError, match="u2_packet order does not exactly match"):
        analyze_physical_observability({**request, "u2_packet": wrong_order})

    conflicting = copy.deepcopy(packet)
    conflicting["forecast"]["metadata"] = {"order": list(reversed(row_ids))}
    conflicting["digest"] = uncertainty_packet_digest(conflicting)
    with pytest.raises(ValueError, match="u2_packet order does not exactly match"):
        analyze_physical_observability({**request, "u2_packet": conflicting})

    conflicting["forecast"]["metadata"] = {"order": result["row_ids"], "units": ["m", "m/s"]}
    conflicting["metadata"]["units"] = ["km", "km/s"]
    conflicting["digest"] = uncertainty_packet_digest(conflicting)
    with pytest.raises(ValueError, match="units disagree"):
        analyze_physical_observability({**request, "u2_packet": conflicting})

    conflicting["forecast"]["metadata"]["units"] = ["km", "km/s"]
    conflicting["digest"] = uncertainty_packet_digest(conflicting)
    assert analyze_physical_observability({**request, "u2_packet": conflicting})["row_ids"] == result["row_ids"]

    no_packet_order = copy.deepcopy(packet)
    no_packet_order["metadata"] = {}
    no_packet_order["digest"] = uncertainty_packet_digest(no_packet_order)
    with pytest.raises(ValueError, match="must declare metadata.order"):
        analyze_physical_observability({**request, "u2_packet": no_packet_order})


def test_scaled_unit_change_preserves_data_only_conclusion():
    base = analyze_physical_observability(
        {
            "schema": REQUEST_SCHEMA,
            "design": [[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]],
            "row_ids": ["r0", "r1", "r2"],
            "parameter_names": ["bias", "area"],
            "parameter_units": ["km", "m2"],
            "parameter_scales": [1.0, 1.0],
            "nuisance_names": ["bias"],
            "measurement_covariance": [1.0, 1.0, 1.0],
        }
    )
    converted = analyze_physical_observability(
        {
            "schema": REQUEST_SCHEMA,
            "design": [[1.0, 2.0e-4], [1.0, 3.0e-4], [1.0, 4.0e-4]],
            "row_ids": ["r0", "r1", "r2"],
            "parameter_names": ["bias", "area"],
            "parameter_units": ["km", "cm2"],
            "parameter_scales": [1.0, 1.0e4],
            "nuisance_names": ["bias"],
            "measurement_covariance": [1.0, 1.0, 1.0],
        }
    )
    assert base["data_only"]["conclusion"] == converted["data_only"]["conclusion"]
    assert (
        base["data_only"]["physical_rank_after_nuisance_projection"]
        == converted["data_only"]["physical_rank_after_nuisance_projection"]
    )
    np.testing.assert_allclose(
        base["data_only"]["physical_singular_values"],
        converted["data_only"]["physical_singular_values"],
    )


def test_tight_prior_is_reported_as_prior_influence_not_data_identifiability():
    result = analyze_physical_observability(
        {
            "schema": REQUEST_SCHEMA,
            "design": [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            "row_ids": ["r0", "r1", "r2"],
            "parameter_names": ["area", "density"],
            "prior_covariance": [[1.0e-12, 0.0], [0.0, 1.0e-12]],
        }
    )
    assert result["prior_influence"]["present"]
    assert result["prior_influence"]["posterior_available"]
    assert result["data_only"]["conclusion"] == "only_combinations_identifiable_after_nuisance_projection"
    assert set(result["prior_influence"]["prior_dominated_parameters"]) == {
        "area",
        "density",
    }


@pytest.mark.parametrize(
    "prior,full_rank",
    [
        ([[1.0, 0.0], [0.0, 0.0]], False),
        ([[1.0, 1.0], [1.0, 1.0]], False),
        ([[1.0, 0.0], [0.0, 1.0e-20]], True),
    ],
)
def test_posterior_availability_is_distinct_from_support_rank(prior, full_rank):
    result = analyze_physical_observability(
        dict(design=[[1.0, 0.0], [0.0, 1.0]], row_ids=["a", "b"], parameter_names=["x", "y"], prior_covariance=prior)
    )
    assert result["data_only"]["full_parameter_rank"]
    assert result["prior_influence"]["posterior_available"]
    assert result["prior_influence"]["posterior_full_rank"] is full_rank


def test_independent_constraints_are_bound_and_withholding_is_explicit():
    result = analyze_physical_observability(
        {
            "schema": REQUEST_SCHEMA,
            "design": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            "row_ids": ["r0", "r1", "r2"],
            "parameter_names": ["area", "density"],
            "constraints": [
                {
                    "id": "lab-density",
                    "kind": "independent",
                    "parameter_names": ["density"],
                    "design": [[1.0]],
                    "row_ids": ["c-density"],
                    "measurement_covariance": [[1.0e-6]],
                    "source": "lab",
                },
                {
                    "id": "prior-area",
                    "kind": "independent",
                    "parameter_names": ["area"],
                    "design": [[1.0]],
                    "row_ids": ["c-area"],
                    "covariance": [[1.0e-6]],
                },
            ],
        }
    )
    assert result["prior_influence"]["source"] == "none"
    assert [row["id"] for row in result["constraints"]] == [
        "lab-density",
        "prior-area",
    ]
    assert {row["id"] for row in result["constraint_withholding"]} == {
        "lab-density",
        "prior-area",
    }
    assert result["constrained_data"]["physical_rank_after_nuisance_projection"] == 2
    assert all(row["constraint_adds_physical_information"] for row in result["constraint_withholding"])


@pytest.mark.parametrize("base", [None, np.array([1.0, 4.0])])
def test_independent_constraint_variances_remain_compact(base):
    from sim.estimation.physical_observability import _augment_with_constraints

    blocks = [
        dict(design=[[1.0], [2.0]], parameter_names=["x"], row_ids=["c", "d"], covariance=[2.0, 3.0]),
        dict(design=[[1.0]], parameter_names=["y"], row_ids=["e"], covariance=[[5.0]]),
    ]
    _, variances, ids = _augment_with_constraints(np.eye(2), base, ["a", "b"], ["x", "y"], blocks)
    assert ids == ["a", "b", "c", "d", "e"]
    np.testing.assert_array_equal(variances, [1.0, 1.0 if base is None else 4.0, 2.0, 3.0, 5.0])
    blocks[0]["covariance"] = [[2.0, 0.2], [0.2, 3.0]]
    _, full, _ = _augment_with_constraints(np.eye(2), base, ["a", "b"], ["x", "y"], blocks)
    np.testing.assert_array_equal(full.diagonal(), variances)
    assert full[2, 3] == full[3, 2] == 0.2


def test_constraint_kind_and_independent_flag_cannot_be_used_as_a_prior_alias():
    base = {
        "schema": REQUEST_SCHEMA,
        "design": [[1.0, 0.0]],
        "row_ids": ["r0"],
        "parameter_names": ["area", "density"],
    }
    prior_alias = {
        **base,
        "constraints": [
            {
                "id": "bad-prior",
                "kind": "prior",
                "parameter_names": ["density"],
                "design": [[1.0]],
                "row_ids": ["c0"],
                "covariance": [[1.0]],
            }
        ],
    }
    with pytest.raises(ValueError, match="prior_covariance"):
        analyze_physical_observability(prior_alias)

    conflicting_flag = {
        **base,
        "constraints": [
            {
                "id": "bad-flag",
                "kind": "independent",
                "independent": False,
                "parameter_names": ["density"],
                "design": [[1.0]],
                "row_ids": ["c0"],
                "covariance": [[1.0]],
            }
        ],
    }
    with pytest.raises(ValueError, match="conflicting"):
        analyze_physical_observability(conflicting_flag)


@pytest.mark.parametrize(
    "case, message",
    [
        (_request(row_ids=["m0", "m0", "m2", "m3"]), "unique immutable row IDs"),
        (_request(model={"observed_truth": "secret"}), "unsupported fields"),
        (_request(u2_order=["m3", "m2", "m1", "m0"]), "exactly match row_ids"),
        (
            {
                "schema": REQUEST_SCHEMA,
                "design": np.zeros((3, 2)).tolist(),
                "row_ids": ["r0", "r1", "r2"],
                "parameter_names": ["x", "y"],
            },
            None,
        ),
    ],
)
def test_input_validation_and_rank_zero_edge_case(case, message):
    if message is None:
        result = analyze_physical_observability(case)
        assert result["data_only"]["physical_rank_after_nuisance_projection"] == 0
        assert result["data_only"]["conclusion"] == "no_data_information"
    else:
        with pytest.raises(ValueError, match=message):
            analyze_physical_observability(case)


def test_projection_cancellation_and_consistent_rank_threshold():
    base = dict(
        design=[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        row_ids=["a", "b", "c"],
        parameter_names=["offset", "signal"],
        nuisance_names=["offset"],
    )
    result = analyze_physical_observability(base)["data_only"]
    assert result["physical_rank_after_nuisance_projection"] == 0
    assert result["individually_supported_parameters"] == []
    result = analyze_physical_observability(
        dict(base, nuisance_names=[], design=[[1.0, 0.0], [0.0, 1e-14], [0.0, 0.0]])
    )["data_only"]
    assert result["individually_supported_parameters"] == ["offset"]
    for invalid in (True, "1", None):
        with pytest.raises(ValueError):
            analyze_physical_observability(dict(base, design=[[1.0, invalid], [2.0, 2.0], [3.0, 3.0]]))


def test_constraint_and_force_withholding_keep_the_augmented_rank_cutoff():
    result = analyze_physical_observability(
        dict(
            design=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            row_ids=["a", "b"],
            parameter_names=["x", "y", "z"],
            rank_rtol=0.01,
            constraints=[dict(id="lab", parameter_names=["x"], design=[[1.0]], row_ids=["c"], covariance=[1e-6])],
        )
    )
    # The augmented singular values are 1000, 1, 1. Only x clears the cutoff of 10.
    assert result["data_only"]["individually_supported_parameters"] == ["y", "z"]
    (row,) = result["constraint_withholding"]
    assert row["physical_rank_with_constraint"] == 1
    assert row["physical_rank_without_constraint"] == 0
    assert row["physical_rank_loss"] == 1
    assert row["individually_supported_without_constraint"] == []
    assert row["constraint_adds_physical_information"]
    force = result["constrained_data"]["arc_report"]["force_metrics"][0]
    assert (force["name"], force["rank_with_force"], force["rank_without_force"]) == ("x", 1, 0)
    assert force["separable"]


def test_constraint_withholding_keeps_the_projection_floor_when_nuisance_vanishes():
    result = analyze_physical_observability(
        dict(
            design=[[0.0, 1.0]],
            row_ids=["a"],
            parameter_names=["n", "s"],
            nuisance_names=["n"],
            rank_rtol=0.01,
            constraints=[dict(id="lab", parameter_names=["n", "s"], design=[[1000.0, 1000.0]], row_ids=["c"])],
        )
    )
    # The unit residual lies below the augmented cancellation floor in both comparisons.
    assert result["data_only"]["individually_supported_parameters"] == ["s"]
    (row,) = result["constraint_withholding"]
    assert row["physical_rank_with_constraint"] == row["physical_rank_without_constraint"] == 0
    assert row["physical_rank_loss"] == 0
    assert not row["constraint_adds_physical_information"]


def test_constraint_withholding_preserves_a_confounded_nuisance_direction():
    result = analyze_physical_observability(
        dict(
            design=[[1000.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.001]],
            parameter_names=["a", "b", "s", "t"],
            nuisance_names=["a", "b"],
            row_ids=["x", "y", "w"],
            rank_rtol=0.01,
            constraints=[dict(id="lab", parameter_names=["b", "s"], design=[[20.0, 20.0]], row_ids=["z"])],
        )
    )
    # b and s are identical with or without the constraint. Removing
    # the strong b+s row leaves the weaker b+s row and independent t.
    (row,) = result["constraint_withholding"]
    assert row["physical_rank_with_constraint"] == row["physical_rank_without_constraint"] == 1
    assert row["individually_supported_without_constraint"] == ["t"]
    assert row["physical_rank_loss"] == 0


def test_withholding_a_strong_nuisance_constraint_recovers_exact_alias():
    result = analyze_physical_observability(
        dict(
            design=[[1.0, 1.0], [2.0, 2.0]],
            parameter_names=["offset", "signal"],
            nuisance_names=["offset"],
            row_ids=["x", "y"],
            constraints=[dict(id="lab", parameter_names=["offset"], design=[[1e9]], row_ids=["z"])],
        )
    )
    (row,) = result["constraint_withholding"]
    assert row["physical_rank_with_constraint"] == 1
    assert row["physical_rank_without_constraint"] == 0
    assert row["individually_supported_without_constraint"] == []
    assert row["constraint_adds_physical_information"]
