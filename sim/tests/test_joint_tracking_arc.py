"""Independent conditioning controls for a joint tracking history."""

import numpy as np
import pytest

from sim.estimation.joint_tracking_arc import TrackingErrorSource, forecast_tracking_arc


def _packet():
    # Two links sampled together, plus their relative measurement.
    return dict(
        innovation=[0.2, -0.1, 0.5, 0.4, -0.3],
        design=[[1, 0], [0, 1], [-1, 1], [1, 0], [0, 1]],
        prediction_partials=[[1, 0], [-1, 1]],
        prior_covariance=[[2, 1.5], [1.5, 2]],
        measurement_covariance=np.diag([0.1, 0.2, 0.1, 0.4, 0.2, 0.15, 0.3]),
        training_epochs_s=[0, 0, 10, 20, 20],
        prediction_epochs_s=[30, 40],
        fit_start_s=0,
        cutoff_s=30,
    )


def test_mixed_links_match_direct_conditioning_and_leave_one_out():
    p = _packet()
    bias = np.array([1, 1, 0, 1, 1, 1, 0])
    drift = np.array([0.2, 0, -0.2, 0.2, 0, 0.2, -0.2])
    extra = np.array([0, 1, 0, 0.05, 0])
    p.update(
        valid=[True, False, True, True, True],
        extra_sigma=extra,
        sources=[TrackingErrorSource(bias), TrackingErrorSource(drift, 15.0)],
    )
    raw = p["measurement_covariance"].copy()
    result = forecast_tracking_arc(**p)
    np.testing.assert_array_equal(raw, p["measurement_covariance"])
    fit = np.array([0, 2, 3, 4])
    np.testing.assert_array_equal(result.training_indices, fit)
    np.testing.assert_allclose(result.added_variance, extra[fit] ** 2)
    t = np.r_[p["training_epochs_s"], p["prediction_epochs_s"]]
    h = np.vstack([p["design"], p["prediction_partials"]])
    joint = h @ p["prior_covariance"] @ h.T + raw + np.diag(np.r_[extra**2, 0, 0])
    joint += np.outer(bias, bias) + np.outer(drift, drift) * np.exp(-abs(t[:, None] - t) / 15)
    cross = joint[-2:, fit]
    block = joint[np.ix_(fit, fit)]
    y = np.asarray(p["innovation"])[fit]
    forecast = result.forecast
    np.testing.assert_allclose(forecast.correction, cross @ np.linalg.solve(block, y))
    np.testing.assert_allclose(forecast.covariance, joint[-2:, -2:] - cross @ np.linalg.solve(block, cross.T))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        b = np.linalg.solve(block[np.ix_(keep, keep)], block[keep, i])
        variance = block[i, i] - b @ block[keep, i]
        expected = (y[i] - b @ y[keep]) / np.sqrt(variance)
        assert result.conditional_z[i] == pytest.approx(expected)


def test_conditional_residual_native_backend_matches_explicit_reference():
    p = _packet()
    native = forecast_tracking_arc(**p, numeric_backend="rust")
    reference = forecast_tracking_arc(**p, numeric_backend="python")
    np.testing.assert_allclose(native.conditional_z, reference.conditional_z, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(native.added_variance, reference.added_variance, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(native.forecast.correction, reference.forecast.correction, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(native.forecast.covariance, reference.forecast.covariance, rtol=1.0e-12, atol=1.0e-12)


def test_arc_length_recovers_common_mode_and_ignores_unavailable_rows():
    p = _packet()
    p["design"][3:] = [[-1, 1], [-1, 1]]
    full = forecast_tracking_arc(**p)
    assert sum(full.forecast.update.retained) == 2
    p["fit_start_s"] = 10
    p["valid"] = [True, True, True, True, False]
    short = forecast_tracking_arc(**p)
    assert sum(short.forecast.update.retained) == 1
    np.testing.assert_array_equal(short.training_indices, [2, 3])
    p["innovation"] = [np.nan, np.inf, 0.5, 0.4, np.nan]
    again = forecast_tracking_arc(**p)
    np.testing.assert_array_equal(short.forecast.correction, again.forecast.correction)
    np.testing.assert_array_equal(short.forecast.covariance, again.forecast.covariance)


def test_single_outlier_inflates_independent_noise_only():
    p = _packet()
    p.update(innovation=[0, 0, 10, 0, 0], design=np.zeros((5, 2)), measurement_covariance=np.eye(7))
    p["measurement_covariance"][2, 5] = p["measurement_covariance"][5, 2] = 0.5
    base = forecast_tracking_arc(**p)
    robust = forecast_tracking_arc(**p, conditional_limit=2)
    assert base.forecast.correction[0] == pytest.approx(5)
    assert robust.forecast.correction[0] == pytest.approx(0.2)
    np.testing.assert_array_equal(robust.added_variance, [0, 0, 24, 0, 0])
    assert robust.forecast.covariance[0, 0] > base.forecast.covariance[0, 0]
    for value in (robust.training_indices, robust.added_variance, robust.conditional_z):
        assert not value.flags.writeable


@pytest.mark.parametrize(
    "argument, value",
    [
        ("fit_start_s", 30),
        ("training_epochs_s", [0, 1, 2, 3, 30]),
        ("prediction_epochs_s", [29, 40]),
        ("innovation", [0] * 7),
        ("valid", [False] * 5),
        ("valid", [1] * 5),
        ("extra_sigma", [0, 0, -1, 0, 0]),
        ("extra_sigma", [1] * 7),
        ("conditional_limit", np.inf),
        ("conditional_limit", 0),
        ("sources", [TrackingErrorSource([1] * 5)]),
        ("sources", [TrackingErrorSource([1] * 7, -1)]),
        ("measurement_covariance", np.eye(5)),
        ("measurement_covariance", -np.eye(7)),
    ],
)
def test_rejects_bad_inputs(argument, value):
    p = _packet()
    p[argument] = value
    with pytest.raises(ValueError):
        forecast_tracking_arc(**p)
