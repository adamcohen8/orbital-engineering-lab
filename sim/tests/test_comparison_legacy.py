"""Regression controls for the legacy Cartesian comparison path.

The native-observable comparison work in G must preserve the original OEL
measurement contract.  These tests deliberately calculate the scalar oracle
outside the comparison implementation, then exercise the existing ground and
laser controls through ``TrackingMeasurementModel``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.orbint.comparison_likelihood import score_draws
from sim.pro_tracking_od.continuous import validate_problem
from sim.tests.test_tracking_measurement_evidence import migrated


def _gaussian_log_score(residual, covariance):
    residual = np.asarray(residual, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    sign, logdet = np.linalg.slogdet(covariance)
    assert sign > 0
    return -0.5 * (
        float(residual @ np.linalg.solve(covariance, residual))
        + float(logdet)
        + residual.size * math.log(2.0 * math.pi)
    )


def _single_draw(observed, predicted, covariance, *, sample_ids=None, periods=None):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if sample_ids is None:
        sample_ids = [f"m-{i}" for i in range(observed.size)]
    if periods is None:
        periods = [None] * observed.size
    return score_draws(
        observed,
        predicted[None, :],
        covariance[None, :, :],
        [1.0],
        periods,
        sample_ids=sample_ids,
        arc_id="legacy-control",
    )


def test_scalar_and_correlated_block_scores_match_independent_oracle():
    scalar = _single_draw([1.0], [0.0], [[4.0]])
    assert scalar["log_score"] == pytest.approx(_gaussian_log_score([1.0], [[4.0]]))
    assert scalar["effective_sample_size"] == pytest.approx(1.0)
    assert scalar["draws"][0]["residuals"] == pytest.approx([1.0])
    assert scalar["draws"][0]["mahalanobis_sq"] == pytest.approx(0.25)
    assert scalar["draws"][0]["normalized_posterior_contribution"] == pytest.approx(1.0)

    covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    correlated = _single_draw([1.0, 2.0], [0.0, 0.0], covariance)
    assert correlated["log_score"] == pytest.approx(_gaussian_log_score([1.0, 2.0], covariance))
    assert correlated["draws"][0]["residuals"] == pytest.approx([1.0, 2.0])
    assert correlated["draws"][0]["mahalanobis_sq"] == pytest.approx(
        np.asarray([1.0, 2.0]) @ np.linalg.solve(covariance, [1.0, 2.0])
    )


def test_mixture_uses_logsumexp_and_reports_draw_weights_and_ess():
    observed = np.array([0.0])
    predictions = np.array([[-1.0], [2.0]])
    covariance = np.array([[[1.0]], [[1.0]]])
    weights = np.array([0.25, 0.75])
    result = score_draws(
        observed,
        predictions,
        covariance,
        weights,
        [None],
        sample_ids=["range"],
        arc_id="mixture-control",
    )
    component = np.array([_gaussian_log_score([1.0], [[1.0]]), _gaussian_log_score([-2.0], [[1.0]])])
    expected = np.logaddexp(component[0] + math.log(0.25), component[1] + math.log(0.75))
    assert result["log_score"] == pytest.approx(expected)
    assert sum(row["normalized_posterior_contribution"] for row in result["draws"]) == pytest.approx(1.0)
    posterior = np.array([row["posterior_contribution"] for row in result["draws"]])
    assert result["effective_sample_size"] == pytest.approx(1.0 / np.sum(np.square(posterior)))
    assert result["prior_effective_sample_size"] == pytest.approx(1.0 / np.sum(np.square(weights)))
    assert (
        result["draws"][0]["normalized_posterior_contribution"]
        > result["draws"][1]["normalized_posterior_contribution"]
    )


def test_relative_score_is_invariant_to_consistent_unit_scaling():
    first = score_draws(
        [10.0, 20.0],
        [[9.0, 21.0]],
        [[[4.0, 0.5], [0.5, 9.0]]],
        [1.0],
        [None, None],
        sample_ids=["x", "y"],
        arc_id="units-a",
    )
    scale = 1000.0
    second = score_draws(
        np.asarray([10.0, 20.0]) * scale,
        np.asarray([[9.0, 21.0]]) * scale,
        np.asarray([[[4.0, 0.5], [0.5, 9.0]]]) * scale**2,
        [1.0],
        [None, None],
        sample_ids=["x", "y"],
        arc_id="units-b",
    )
    # The absolute normalized density changes with coordinate units. A model
    # margin on the same observable block must remain unchanged.
    assert second["log_score"] - first["log_score"] == pytest.approx(-2.0 * math.log(scale))
    assert second["draws"][0]["mahalanobis_sq"] == pytest.approx(first["draws"][0]["mahalanobis_sq"])


def test_angle_wrap_uses_shortest_periodic_residual():
    result = score_draws(
        [-math.pi + 0.01],
        [[math.pi - 0.01]],
        [[[0.01**2]]],
        [1.0],
        [2.0 * math.pi],
        sample_ids=["azimuth"],
        arc_id="angle-control",
    )
    assert result["draws"][0]["residuals"][0] == pytest.approx(0.02)
    assert result["draws"][0]["mahalanobis_sq"] == pytest.approx(4.0)


@pytest.mark.parametrize("kind", ["ground", "slr"])
def test_legacy_tracking_model_native_prediction_parity(kind):
    raw = migrated(kind)
    _, groups, _, model, _ = validate_problem(raw)
    state = np.asarray(raw["initial_state"], dtype=float)
    evidence = model.evaluate(groups[0], state)
    observed = np.asarray(evidence["native_observed"], dtype=float)
    predicted = np.asarray(evidence["native_predicted"], dtype=float)
    covariance = np.asarray(evidence["native_covariance"], dtype=float)
    result = _single_draw(
        observed,
        predicted,
        covariance,
        sample_ids=[f"{row[0]}:{row[1]}" for row in evidence["native_order"]],
    )
    # The comparison residual is exactly the owner's native innovation. This
    # catches accidental use of reduced/fitted values in the legacy path.
    np.testing.assert_allclose(result["draws"][0]["residuals"], evidence["native_innovation"], rtol=0, atol=1e-12)
    assert result["log_score"] == pytest.approx(
        _gaussian_log_score(evidence["native_innovation"], covariance), rel=1e-12, abs=1e-12
    )
    assert result["sample_ids"] == [f"{row[0]}:{row[1]}" for row in evidence["native_order"]]


def test_variance_inflation_is_normalized_and_duplicate_rows_fail_closed():
    tight = _single_draw([3.0], [0.0], [[1.0]])
    broad = _single_draw([3.0], [0.0], [[9.0]])
    assert broad["log_score"] > tight["log_score"]
    zero_tight = _single_draw([0.0], [0.0], [[1.0]])
    zero_broad = _single_draw([0.0], [0.0], [[9.0]])
    assert zero_tight["log_score"] > zero_broad["log_score"]

    with pytest.raises(ValueError, match="sample"):
        score_draws(
            [1.0, 2.0],
            [[0.0, 0.0]],
            [[[1.0, 0.0], [0.0, 1.0]]],
            [1.0],
            [None, None],
            sample_ids=["same", "same"],
            arc_id="duplicate-control",
        )
    with pytest.raises(ValueError, match="positive|definite|covariance"):
        score_draws(
            [1.0],
            [[0.0]],
            [[[0.0]]],
            [1.0],
            [None],
            sample_ids=["x"],
            arc_id="bad-covariance",
        )
