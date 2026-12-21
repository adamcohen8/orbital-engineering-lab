"""Tests for weighted native-unit draw-mixture comparison scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.orbint.comparison_likelihood import paired_margin_error, score_draws


def test_scalar_mixture_matches_hand_calculation_and_reports_ess():
    result = score_draws(
        [0.0],
        [[0.0], [1.0]],
        [[[1.0]], [[1.0]]],
        [1.0, 1.0],
        [None],
        sample_ids=["range"],
        arc_id="scalar",
    )
    expected_draw = -0.5 * math.log(2.0 * math.pi)
    expected = expected_draw + math.log(0.5 * (1.0 + math.exp(-0.5)))
    assert result["log_score"] == pytest.approx(expected)
    assert [draw["mahalanobis_sq"] for draw in result["draws"]] == pytest.approx([0.0, 1.0])
    assert sum(draw["posterior_contribution"] for draw in result["draws"]) == pytest.approx(1.0)
    assert result["effective_sample_size"] == pytest.approx(
        1.0 / sum(draw["posterior_contribution"] ** 2 for draw in result["draws"])
    )


def test_correlated_block_uses_u2_joint_quadratic_form():
    result = score_draws(
        [1.0, 1.0],
        [[0.0, 0.0]],
        [[[2.0, 1.0], [1.0, 2.0]]],
        [1.0],
        [None, None],
        sample_ids=["x", "y"],
        arc_id="correlated",
    )
    covariance = np.asarray([[2.0, 1.0], [1.0, 2.0]])
    residual = np.ones(2)
    assert result["draws"][0]["mahalanobis_sq"] == pytest.approx(residual @ np.linalg.solve(covariance, residual))
    assert result["draws"][0]["log_score"] == pytest.approx(
        -0.5 * (result["draws"][0]["mahalanobis_sq"] + math.log(3.0) + 2.0 * math.log(2.0 * math.pi))
    )


def test_native_residual_wrapping_and_unit_scaling():
    wrapped = score_draws(
        [359.0],
        [[1.0]],
        [[[4.0]]],
        [1.0],
        [360.0],
        sample_ids=["azimuth"],
        arc_id="angle",
    )
    direct = score_draws(
        [-2.0],
        [[0.0]],
        [[[4.0]]],
        [1.0],
        [None],
        sample_ids=["azimuth"],
        arc_id="angle",
    )
    assert wrapped["draws"][0]["residuals"] == pytest.approx([-2.0])
    assert wrapped["log_score"] == pytest.approx(direct["log_score"])

    radians = score_draws(
        [math.radians(359.0)],
        [[math.radians(1.0)]],
        [[[math.radians(2.0) ** 2]]],
        [1.0],
        [2.0 * math.pi],
        sample_ids=["azimuth"],
        arc_id="radians",
    )
    degrees = score_draws(
        [359.0],
        [[1.0]],
        [[[(2.0) ** 2]]],
        [1.0],
        [360.0],
        sample_ids=["azimuth"],
        arc_id="degrees",
    )
    assert radians["draws"][0]["mahalanobis_sq"] == pytest.approx(degrees["draws"][0]["mahalanobis_sq"])


def test_variance_inflation_changes_normalized_density():
    narrow = score_draws([2.0], [[0.0]], [[[1.0]]], [1.0], [None], sample_ids=["x"], arc_id="narrow")
    wide = score_draws([2.0], [[0.0]], [[[4.0]]], [1.0], [None], sample_ids=["x"], arc_id="wide")
    assert narrow["draws"][0]["mahalanobis_sq"] > wide["draws"][0]["mahalanobis_sq"]
    assert narrow["log_score"] < wide["log_score"]


def test_paired_margin_error_uses_shared_draw_cancellation():
    first = score_draws(
        [0.0],
        [[0.0], [1.0], [2.0]],
        [[[1.0]], [[1.0]], [[1.0]]],
        [1.0, 1.0, 1.0],
        [None],
        sample_ids=["x"],
        arc_id="paired",
    )
    second = score_draws(
        [0.0],
        [[0.0], [1.0], [2.5]],
        [[[1.0]], [[1.0]], [[1.0]]],
        [1.0, 1.0, 1.0],
        [None],
        sample_ids=["x"],
        arc_id="paired",
    )
    error = paired_margin_error(first, second)
    assert math.isfinite(error) and error > 0.0
    assert paired_margin_error(first, first) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(observed=[0.0], predictions=[], covariances=[], weights=[], periods=[None]),
        dict(observed=[0.0], predictions=[[0.0]], covariances=[[[0.0]]], weights=[1.0], periods=[None]),
        dict(observed=[0.0], predictions=[[0.0]], covariances=[[[1.0]]], weights=[-1.0], periods=[None]),
        dict(observed=[0.0], predictions=[[0.0]], covariances=[[[1.0]]], weights=[1.0], periods=[0.0]),
    ],
)
def test_invalid_inputs_fail_closed(kwargs):
    with pytest.raises(ValueError):
        score_draws(**kwargs, sample_ids=["x"], arc_id="invalid")


def test_paired_margin_requires_shared_identity_and_weights():
    first = score_draws([0.0], [[0.0]], [[[1.0]]], [1.0], [None], sample_ids=["x"], arc_id="a")
    second = score_draws([0.0], [[0.0]], [[[1.0]]], [1.0], [None], sample_ids=["x"], arc_id="b")
    with pytest.raises(ValueError, match="arc"):
        paired_margin_error(first, second)
