import numpy as np
import pytest

from sim.dynamics.planetary.orbit_forces import OrbitForces
from sim.estimation.arc_fitting import fit_correlated_arc
from sim.estimation.planetary_arc import ArcHistory, ArcParameters


def _case(y, **options):
    layout = ArcParameters(OrbitForces(boundaries=(0.0, 5.0), period_s=5.0, coefficients=np.zeros((1, 3, 3))))
    times = np.arange(6.0)
    h = np.ones((len(y), 6))
    h[:, 1:] = 0
    prior = np.diag([1.0, 1, 0, 0, 0, 0])
    prior[0, 1] = prior[1, 0] = -0.5

    def propagate(active, trial):
        # Linear map with forecast leverage on one weakly observed coordinate.
        g = np.tile(np.eye(6), (6, 1, 1))
        g[-1, 1, 1] = 100.0
        return ArcHistory(active.names, times, g @ trial, g)

    def observe(history):
        return h @ history.states[0], h

    kw = dict(check_time_s=5.0, position_tolerance_km=1e-5)
    return fit_correlated_arc(layout, np.zeros(6), prior, y, 1.0, propagate, observe, **(kw | options))


def test_forecast_correction_prevents_premature_stop_and_prior_is_applied_once():
    fit = _case([0.04])
    assert fit.converged and len(fit.iterations) == 2
    assert fit.iterations[0].correction_rms_sigma < 0.05
    assert fit.iterations[0].position_correction_km > 1.0
    np.testing.assert_allclose(fit.values[:2], [0.02, -0.01])
    np.testing.assert_allclose(fit.history.states[0], fit.values)
    assert fit.covariance[0, 0] == pytest.approx(0.5)
    assert fit.covariance[1, 0] == pytest.approx(-0.25)


def test_reweighting_limits_bad_training_row_influence_and_reports_nonconvergence():
    y = [0.0] * 20 + [100.0]
    fit = _case(y, huber_scale=2.5)
    assert fit.converged and fit.values[0] == pytest.approx(2.5 / 21)
    assert _case(y).values[0] > 4
    unresolved = _case(y, huber_scale=2.5, max_reweights=1, max_updates=1)
    assert not unresolved.converged and not unresolved.iterations[-1].weights_converged
    np.testing.assert_allclose(unresolved.history.states[0], unresolved.values)


@pytest.mark.parametrize(
    "kwargs", [{"check_time_s": 6}, {"max_updates": 0}, {"position_tolerance_km": -1}, {"huber_scale": np.nan}]
)
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        _case([1.0], **kwargs)
