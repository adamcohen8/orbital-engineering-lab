from __future__ import annotations

import pytest

from examples.engineering_confidence.budgets import _followup_summary
from sim.analysis.confidence_budget import budget_cases, evaluate_budget, make_budget_plan


def _plan(*, interaction: bool = False):
    return make_budget_plan(
        "Which declared input explains the margin?",
        [
            {"id": "x", "kind": "aleatory", "units": "unitless", "source": "fixture", "levels": [0, 1], "nominal": 0},
            {"id": "y", "kind": "aleatory", "units": "unitless", "source": "fixture", "levels": [0, 1], "nominal": 0},
            {"id": "model", "kind": "model", "units": "choice", "source": "fixture", "levels": [0, 1], "nominal": 0},
            {"id": "step", "kind": "numerical", "units": "s", "source": "fixture", "levels": [1, 2], "nominal": 1},
        ],
        [{"id": "metric", "units": "m", "threshold": 0, "operator": "greater_than_or_equal"}],
        baseline={"x": 0, "y": 0, "model": 0, "step": 1},
        resource_budget={"max_cases": 16},
    )


def _observations(plan, function):
    return [
        {"case_id": row["case_id"], "inputs": row["inputs"], "outputs": {"metric": function(row["inputs"])}}
        for row in budget_cases(plan)
    ]


def test_known_additive_effects_and_separate_uncertainty_classes():
    plan = _plan()
    report = evaluate_budget(
        plan, _observations(plan, lambda p: 2 * p["x"] + 3 * p["y"] + p["model"] + 0.5 * p["step"])
    )
    metric = report["outputs"]["metric"]
    assert metric["case_count"] == 16
    assert metric["factors"]["x"]["effect_range"] == pytest.approx(2)
    assert metric["factors"]["y"]["effect_range"] == pytest.approx(3)
    # The denominator includes the declared model and numerical factors too.
    assert metric["factors"]["x"]["variance_fraction"] == pytest.approx(16 / 57, rel=1e-9)
    assert metric["factors"]["y"]["variance_fraction"] == pytest.approx(36 / 57, rel=1e-9)
    assert metric["separate_uncertainty"]["model"]["kind"] == "model"
    assert metric["separate_uncertainty"]["step"]["kind"] == "numerical"
    assert report["outputs"]["metric"]["baseline"] == pytest.approx(0.5)


def test_interaction_contrast_is_retained():
    plan = _plan()
    report = evaluate_budget(plan, _observations(plan, lambda p: p["x"] * p["y"]))
    interaction = report["outputs"]["metric"]["interactions"]["x__y"]
    assert interaction["contrast"] == pytest.approx(1)
    assert interaction["absolute_contrast"] == pytest.approx(1)


def test_incomplete_case_is_explicit_and_missing_cases_are_reported():
    plan = _plan()
    observations = _observations(plan, lambda p: p["x"] + p["y"])
    observations[-1]["status"] = "unavailable"
    report = evaluate_budget(plan, observations[:-1] + [observations[-1]])
    assert report["complete_count"] == 15
    assert report["unresolved_count"] == 1
    assert report["missing_case_count"] == 1
    assert report["missing_case_ids"] == ["case-0015"]


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda p: p["factors"][0].update(levels=[0, 2]), "digest mismatch"),
        (lambda p: p["factors"].append({"id": "x", "kind": "aleatory"}), "duplicate factor"),
    ],
)
def test_invalid_plan_or_observation_is_rejected(mutator, message):
    plan = _plan()
    if "digest" in message:
        mutator(plan)
        with pytest.raises(ValueError, match=message):
            evaluate_budget(plan, [])
    else:
        with pytest.raises(ValueError, match=message):
            make_budget_plan(
                "q",
                [
                    {"id": "x", "kind": "aleatory", "units": "1", "source": "s", "levels": [0, 1]},
                    {"id": "x", "kind": "aleatory", "units": "1", "source": "s", "levels": [0, 1]},
                ],
                [{"id": "m", "units": "1"}],
            )


def test_observation_outside_declared_design_is_rejected():
    plan = _plan()
    observations = _observations(plan, lambda p: 0)
    observations[0]["inputs"]["x"] = 3
    with pytest.raises(ValueError, match="outside the declared design"):
        evaluate_budget(plan, observations)


def test_replicated_paired_effect_has_confidence_interval_and_convergence():
    plan = make_budget_plan(
        "replicated budget",
        [
            {"id": "x", "kind": "aleatory", "units": "1", "source": "fixture", "levels": [0, 1], "nominal": 0},
            {
                "id": "step",
                "kind": "numerical",
                "units": "s",
                "source": "fixture",
                "levels": [1, 2],
                "nominal": 1,
                "convergence_tolerance": 0.2,
            },
        ],
        [{"id": "metric", "units": "m"}],
        replicates=3,
    )
    observations = []
    for case in budget_cases(plan):
        value = 2 * case["inputs"]["x"] + 0.05 * case["inputs"]["step"] + (case["replicate"] - 1) * 0.01
        observations.append(
            {
                "case_id": case["case_id"],
                "replicate": case["replicate"],
                "inputs": case["inputs"],
                "outputs": {"metric": value},
            }
        )
    metric = evaluate_budget(plan, observations)["outputs"]["metric"]
    assert metric["replicate_count"] == 3
    assert metric["factors"]["x"]["paired_effect"]["status"] == "supported"
    assert metric["factors"]["x"]["paired_effect"]["n"] == 6
    assert len(metric["factors"]["x"]["paired_effect"]["ci95"]) == 2
    assert metric["convergence"]["step"]["status"] == "stable"
    sampled = metric["sampled_variance"]
    assert sampled["status"] == "supported"
    assert sampled["fixed_factors"] == {"step": 1}
    assert sampled["factors"]["x"]["first_order_ci95"] is not None
    assert sampled["factors"]["x"]["total_effect_ci95"] is not None


def test_interleaved_replicates_preserve_partial_and_constant_samples():
    plan = make_budget_plan(
        "replicates on a fixed model slice",
        [
            dict(id="x", units="1", source="fixture", levels=[0, 1]),
            dict(id="model", kind="model", units="1", source="fixture", levels=[0, 1]),
        ],
        [dict(id="metric", units="m")],
        replicates=5,
    )
    # Replicate 0 has only off-baseline evidence. Replicates 2 and 4
    # contribute to pooled variance but cannot supply effect estimates.
    samples = [
        (3, 1, 0, 6), (1, 0, 0, 1), (2, 0, 0, 4), (4, 1, 0, 7),
        (0, 0, 1, 100), (3, 0, 0, 3), (1, 1, 0, 3), (2, 1, 0, 4),
    ]
    rows = [
        dict(case_id=f"case-{i}", replicate=r, inputs=dict(x=x, model=m), outputs=dict(metric=v))
        for i, (r, x, m, v) in enumerate(samples)
    ]
    sampled = evaluate_budget(plan, rows)["outputs"]["metric"]["sampled_variance"]
    assert sampled["case_count"] == 7
    assert sampled["replicate_count"] == 4
    assert sampled["total_variance"] == 24 / 7
    assert sampled["factors"]["x"]["replicate_estimates"] == 2
    assert sampled["factors"]["x"]["first_order_ci95"] == [1.0, 1.0]
    assert sampled["factors"]["x"]["total_effect_ci95"] == [1.0, 1.0]


def test_declared_correlation_is_reported_and_not_pooled():
    plan = make_budget_plan(
        "correlated budget",
        [
            {"id": "x", "kind": "aleatory", "units": "1", "source": "fixture", "levels": [0, 1], "nominal": 0},
            {"id": "y", "kind": "aleatory", "units": "1", "source": "fixture", "levels": [0, 1], "nominal": 0},
        ],
        [{"id": "metric", "units": "m"}],
        correlation_groups=[{"name": "linked", "ids": ["x", "y"], "correlation": [[1, 1], [1, 1]]}],
    )
    report = evaluate_budget(plan, _observations(plan, lambda p: p["x"] + p["y"]))
    metric = report["outputs"]["metric"]
    assert metric["attribution_warning"]
    assert metric["correlations"][0]["pairs"][0]["status"] == "observed"
    assert "joint effects" in metric["correlations"][0]["interpretation"]
    assert metric["sampled_variance"]["status"] == "no_independent_factors"


def test_followup_summary_measures_narrowing_of_ambiguous_margin():
    coarse = {"observations": [{"outputs": {"battery_margin_wh": value}} for value in (0, 40, 80)]}
    narrow = {"observations": [{"outputs": {"battery_margin_wh": value}} for value in (32, 40, 48)]}
    summary = _followup_summary(coarse, narrow)
    assert summary["coarse_ambiguous_count"] == 2
    assert summary["narrow_ambiguous_count"] == 2
    assert summary["ambiguity_width_reduction"] == pytest.approx(0.8)
