"""Nonlinear covariance transport and failure-boundary controls."""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s, propagate_cr3bp_state
from sim.estimation.nonlinear_covariance import (
    OELCR3BPForecastModel,
    compare_nonlinear_covariance,
    forecast_monte_carlo,
    forecast_stm,
    forecast_unscented,
)


def _fixture(family="l1_large", duration=1800.0):
    model = OELCR3BPForecastModel(duration, adaptive_atol=1.0e-9, adaptive_rtol=1.0e-9)
    state = cr3bp_halo_seed_state_km_s(family=family)
    covariance = np.diag([2.0, 1.0, 3.0, 2.0e-5, 1.0e-5, 3.0e-5])
    covariance[0, 1] = covariance[1, 0] = 0.6
    covariance[3, 4] = covariance[4, 3] = 2.0e-6
    return model, state, covariance


def test_stm_uses_maintained_oel_state_and_preserves_full_covariance():
    model, state, covariance = _fixture()
    result = forecast_stm(model, state, covariance, [0.0, 300.0, 1200.0])
    expected = propagate_cr3bp_state(
        state,
        300.0,
        0.0,
        integrator="dopri5",
        adaptive_atol=1.0e-9,
        adaptive_rtol=1.0e-9,
        numeric_backend="python",
    )
    np.testing.assert_allclose(result.means[1], expected, rtol=0.0, atol=1.0e-8)
    assert result.covariances.shape == (3, 6, 6)
    assert result.correlations.shape == (3, 6, 6)
    assert result.correlations[0, 0, 1] > 0.3
    np.testing.assert_allclose(result.mean_shifts, 0.0, atol=1.0e-12)


def test_unscented_and_monte_carlo_report_mean_shifts_and_seeded_samples():
    model, state, covariance = _fixture("nrho")
    times = [0.0, 300.0, 1200.0]
    unscented = forecast_unscented(model, state, covariance, times)
    first = forecast_monte_carlo(model, state, covariance, times, sample_count=24, seed=11)
    second = forecast_monte_carlo(model, state, covariance, times, sample_count=24, seed=11)
    other = forecast_monte_carlo(model, state, covariance, times, sample_count=24, seed=12)
    assert unscented.sample_count == 13
    assert first.successful and np.all(first.valid_sample_counts == 24)
    np.testing.assert_array_equal(first.means, second.means)
    assert not np.array_equal(first.means[-1], other.means[-1])
    assert first.samples[-1] is not None
    assert np.linalg.norm(first.mean_shifts[-1]) >= 0.0


def test_comparison_has_independent_convergence_and_holdout_records():
    model, state, covariance = _fixture()
    comparison = compare_nonlinear_covariance(
        model,
        state,
        covariance,
        [0.0, 300.0, 1200.0],
        sample_counts=(16, 32),
        seed=20,
        holdout_sample_count=24,
        holdout_seed=21,
        convergence_covariance_relative_tolerance=2.0,
    )
    assert set(comparison.forecasts) == {"stm", "unscented", "monte_carlo_16", "monte_carlo_32"}
    assert comparison.holdout_forecast is not None
    assert comparison.metadata["holdout_evidence"] == "independent_seeded_monte_carlo"
    assert len(comparison.convergence) == 2
    assert "stm" in comparison.holdout_checks
    assert comparison.holdout_checks["stm"][-1]["reference_status"] == "ok"
    assert "covariance_relative_frobenius" in comparison.holdout_checks["unscented"][-1]


def test_halo_and_nrho_are_real_oel_cr3bp_cases():
    for family in ("l1_large", "nrho"):
        model, state, covariance = _fixture(family, duration=900.0)
        result = forecast_unscented(model, state, covariance, [0.0, 600.0, 900.0])
        assert result.successful
        assert np.all(np.isfinite(result.covariances))
        assert result.metadata["model"] == "oel_earth_moon_cr3bp"


class _FailingModel:
    duration_s = 100.0

    def propagate(self, state, start_s, end_s):
        if end_s > 50.0:
            raise RuntimeError("declared test coverage ended")
        return np.asarray(state, dtype=float)

    def transition(self, state, start_s, end_s):
        if end_s > 50.0:
            raise RuntimeError("declared test coverage ended")
        return np.asarray(state, dtype=float), np.eye(6)


def test_record_failure_policy_preserves_failure_evidence_and_raise_is_strict():
    state = np.ones(6)
    covariance = np.eye(6)
    recorded = forecast_stm(_FailingModel(), state, covariance, [0.0, 75.0], failure_policy="record")
    assert recorded.status == ("ok", "propagation_failed")
    assert recorded.failures[0]["time_s"] == 75.0
    with pytest.raises(ValueError, match="forecast failed"):
        forecast_stm(_FailingModel(), state, covariance, [0.0, 75.0], failure_policy="raise")


def test_invalid_holdout_seed_and_sample_count_fail_closed():
    model, state, covariance = _fixture()
    with pytest.raises(ValueError, match="sample_counts"):
        compare_nonlinear_covariance(model, state, covariance, [0.0, 100.0], sample_counts=(1,))
    with pytest.raises(ValueError, match="independent"):
        compare_nonlinear_covariance(
            model,
            state,
            covariance,
            [0.0, 100.0],
            sample_counts=(8,),
            seed=4,
            holdout_sample_count=8,
            holdout_seed=4,
        )
