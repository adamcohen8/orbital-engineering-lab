"""Public forecast regression against the independent continuous holdout path."""

import numpy as np
import pytest

from sim.od_operations.forecast import forecast_samples
from sim.od_operations.quality import assess_solution
from sim.pro_tracking_od.continuous import run_continuous_tracking_od
from sim.tests.test_continuous_tracking_od import problem


def test_full_forecast_matches_holdout_and_ignores_future_measurements(tmp_path):
    p = problem()
    result = run_continuous_tracking_od(p, tmp_path / "original")
    expected = result.pop("holdout")
    for row in p["measurements"][-2:]:
        row["vector"][0] += 100.0
    rows = forecast_samples(p, result, [240.0, 300.0, 360.0])
    assert rows[0]["state"] == result["records"][-1]["filtered_state"]
    for actual, reference in zip(rows[1:], expected, strict=True):
        np.testing.assert_allclose(actual["state"], reference["state"], rtol=1e-12)
        np.testing.assert_allclose(actual["covariance"], reference["covariance"], rtol=1e-12)
    quality = assess_solution(
        result,
        dict(max_position_sigma_m=500, max_age_s=100, max_rejected_fraction=0),
        issued_at_s=240.0,
        ephemeris=rows,
    )
    assert quality["can_issue"], quality
    for invalid in ([230.0], [300.0, 300.0], [361.0], [True], [float("nan")]):
        with pytest.raises(ValueError, match="Forecast times"):
            forecast_samples(p, result, invalid)
