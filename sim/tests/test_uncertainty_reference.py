"""Independent numerical controls for the v1.7 U2 uncertainty contract.

These checks deliberately build their reference values outside the production
projection helper.  The analytical joint covariance is compared with two
independently seeded Monte Carlo draws, and a nonlinear threshold example
checks that a first-order decision can differ from an ensemble forecast.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.estimation.uncertainty_propagation import (
    forecast_nonlinear_uncertainty,
    propagate_linear_uncertainty,
    score_uncertainty_prediction,
)
from sim.estimation.uncertainty_verification import calibrate_uncertainty_profile, interval_widths


def _joint_clock_forecast():
    """Return a three-epoch scalar forecast with one shared clock term."""

    transitions = np.repeat(np.eye(1)[None, :, :], 3, axis=0)
    process = np.asarray([[[0.01]], [[0.02]], [[0.03]]])
    measurement = np.full((3, 3), 0.04)
    measurement[np.diag_indices(3)] += 0.01
    return propagate_linear_uncertainty(
        initial_covariance=[[0.09]],
        transitions=transitions,
        process_covariances=process,
        measurement_partials=[[[1.0]], [[1.0]], [[1.0]]],
        measurement_covariance=measurement,
    )


def _independent_clock_draws(seed: int, count: int) -> np.ndarray:
    """Generate the same physical terms by an independent implementation."""

    rng = np.random.default_rng(seed)
    initial = rng.normal(size=count) * math.sqrt(0.09)
    process = np.cumsum(rng.normal(size=(count, 3)) * np.sqrt([0.01, 0.02, 0.03]), axis=1)
    common_clock = rng.normal(size=count) * math.sqrt(0.04)
    independent_measurement = rng.normal(size=(count, 3)) * math.sqrt(0.01)
    return initial[:, None] + process + common_clock[:, None] + independent_measurement


def test_common_clock_matches_independent_monte_carlo_at_each_horizon():
    """A common clock term stays correlated as process noise accumulates."""

    expected = _joint_clock_forecast().covariance
    assert expected[0, 1] > 0.0
    assert expected[0, 1] == pytest.approx(0.14)
    for seed in (7301, 9917):
        sample_covariance = np.cov(_independent_clock_draws(seed, 50_000), rowvar=False, ddof=1)
        np.testing.assert_allclose(sample_covariance, expected, rtol=0.025, atol=0.0025)


def test_dropping_cross_time_correlation_changes_the_decision_score():
    """The diagonal-only control is overconfident for a common-mode residual."""

    full = score_uncertainty_prediction(
        [0.6, 0.6],
        [[0.10, 0.09], [0.09, 0.10]],
        sample_ids=["pass-1", "pass-2"],
        arc_id="clock-control",
    )
    diagonal_control = score_uncertainty_prediction(
        [0.6, 0.6],
        [[0.10, 0.0], [0.0, 0.10]],
        sample_ids=["pass-1", "pass-2"],
        arc_id="clock-control-diagonal",
    )
    assert full["joint_nis"] < 6.0
    assert diagonal_control["joint_nis"] > 6.0
    assert diagonal_control["joint_nis"] > 1.5 * full["joint_nis"]
    assert full["whitened_innovations"] != diagonal_control["whitened_innovations"]


class _QuadraticForecastModel:
    """Small nonlinear owner used to expose a threshold-crossing difference."""

    duration_s = 3.0

    def propagate(self, state, start_s, end_s):
        value = np.asarray(state, dtype=float).copy()
        elapsed = float(end_s) - float(start_s)
        value[0] = value[0] + 2.5 * elapsed * value[0] ** 2
        return value

    def transition(self, state, start_s, end_s):
        value = np.asarray(state, dtype=float)
        elapsed = float(end_s) - float(start_s)
        nominal = self.propagate(value, start_s, end_s)
        jacobian = np.eye(6)
        jacobian[0, 0] = 1.0 + 5.0 * elapsed * value[0]
        return nominal, jacobian

    def metadata(self, initial_state):
        return {"model": "independent_quadratic_threshold_control"}


def test_nonlinear_ensemble_catches_threshold_crossing_missed_by_stm():
    """The STM and ensemble must expose different threshold decisions."""

    model = _QuadraticForecastModel()
    state = np.zeros(6)
    covariance = np.eye(6) * 0.04
    stm = forecast_nonlinear_uncertainty(model, state, covariance, [1.0, 2.0, 3.0], method="stm")
    ensemble = forecast_nonlinear_uncertainty(
        model, state, covariance, [1.0, 2.0, 3.0], method="monte_carlo", sample_count=20_000, seed=441
    )
    assert stm.successful and ensemble.successful
    assert ensemble.mean_shifts[1, 0] > 0.15
    assert stm.mean_shifts[1, 0] == pytest.approx(0.0)
    threshold = 0.4
    ensemble_probability = float(np.mean(ensemble.samples[1][:, 0] > threshold))
    sigma = math.sqrt(float(stm.covariances[1, 0, 0]))
    stm_probability = 0.5 * math.erfc((threshold - float(stm.means[1, 0])) / (math.sqrt(2.0) * sigma))
    assert ensemble_probability > 0.10
    assert ensemble_probability - stm_probability > 0.10
    assert ensemble.valid_sample_counts[1] == 20_000


def test_design_sweep_keeps_margin_descriptive_without_confidence_claim():
    """A small parameter sweep cannot promote an uncertainty margin to coverage."""

    rng = np.random.default_rng(1607)
    errors = rng.normal(size=(28, 1))
    covariance = np.ones((28, 1, 1))
    ids = [f"sweep-{index:02d}" for index in range(28)]
    packet = calibrate_uncertainty_profile(
        errors,
        covariance,
        unit_ids=ids,
        development_ids=ids[:20],
        envelope={"regime": "design-sweep", "horizon_s": 900.0},
        minimum_verification_members=100,
        maximum_interval_width=10.0,
    )
    widths = interval_widths(np.asarray([[[1.0]]]))["widths"]
    assert widths["0.99"]["mean"][0] > widths["0.5"]["mean"][0]
    assert packet["status"] == "descriptive_insufficient_independent_units"
    assert packet["verification"]["qualification_performed"] is False
    assert packet["verification"]["coverage_claim"].startswith("empirical_only")


def test_joint_draw_identity_and_numerical_bounds():
    from sim.estimation.uncertainty_ensemble import compare_draws
    from sim.estimation.uncertainty_propagation import UncertaintyLedger, UncertaintySource

    ledger = UncertaintyLedger((UncertaintySource("clock", "bias", [[1.0]]),))
    sample = dict(
        ledger=ledger,
        sampled=["clock"],
        draws={"fast": [1, 2], "slow": [-1, -2]},
        order=["pass1", "pass2"],
        units=["s", "s"],
        limits=[3, 2],
        numerical_bounds=[0, 0.01],
    )
    assert compare_draws(**sample)["metadata"]["probability"] is None
    options = dict(weights={"slow": 0.25, "fast": 0.75}, weight_basis="assumed two-mode test law")
    result = compare_draws(**sample, **options)["metadata"]
    assert result["probability"]["lower"] == 0 and result["probability"]["upper"] == 0.75
    np.testing.assert_allclose(result["joint_covariance"], [[0.75, 1.5], [1.5, 3]])
    with pytest.raises(ValueError, match="double"):
        compare_draws(**sample, analytic=["clock"])
    with pytest.raises(ValueError, match="weights"):
        compare_draws(**sample, weights={"fast": 1}, weight_basis="only one draw")
    with pytest.raises(ValueError, match="weights"):
        compare_draws(
            **dict(
                sample,
                ledger=UncertaintyLedger((UncertaintySource("clock", "bias", [[1.0]], treatment="alternative"),)),
            ),
            **options,
        )
