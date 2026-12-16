"""Regression checks for the public deep-space Doppler example."""

from __future__ import annotations

import numpy as np

from examples.tracking_od.deep_space_doppler import run_example


def test_deep_space_example_fits_and_scores_a_frozen_holdout():
    result = run_example(total_minutes=8, fit_minutes=4)

    assert result["schema"] == "oel.deep_space_doppler_example.v1"
    assert result["synthetic"] is True
    assert result["observable"]["frequency_epoch"] == "transmit"
    sigma = np.array(result["holdout"]["prediction_sigma_whitened"])
    assert sigma.shape == (8,)
    assert np.all(sigma >= 1.0)
    assert not np.allclose(sigma[::2], sigma[1::2])
    assert result["fit"]["success"] is True
    assert result["fit"]["observations"] == 8
    assert result["holdout"]["observations"] == 8
    assert abs(result["fit"]["estimate_x_km"] - result["fit"]["truth_x_km"]) < 1.0e-2
    assert result["fit"]["covariance_x_km2"] > 0.0
    assert result["holdout"]["coverage_95_percent"] >= 0.75
    assert np.isfinite(result["holdout"]["mean_standardized_square"])
    assert result["corrections"]["plasma"]["status"] == "excluded"


def test_deep_space_example_is_repeatable():
    first = run_example(total_minutes=6, fit_minutes=3)
    second = run_example(total_minutes=6, fit_minutes=3)

    assert first["fit"]["estimate_x_km"] == second["fit"]["estimate_x_km"]
    assert first["holdout"]["standardized_innovation"] == second["holdout"]["standardized_innovation"]
