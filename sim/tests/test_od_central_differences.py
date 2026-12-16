"""Fit-epoch derivatives with explicit physical perturbation sizes."""
import numpy as np
import pytest

from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.parameters import EstimatedParameter, ParameterSet


@pytest.mark.parametrize("batched", [False, True])
def test_central_native_steps_remove_quadratic_error_and_honor_bounds(batched):
    params = ParameterSet([
        EstimatedParameter("x", 2., scale=.1),
        EstimatedParameter("y", 1., scale=10., upper=1.),
        EstimatedParameter("z", 0., scale=.5, lower=0.),
    ])
    seen = []

    def residual(x):
        assert x[1] <= 1 and x[2] >= 0
        seen.append(x.copy())
        return np.array([x[0]**2 - 4., x[1] - 1., x[2]])

    result = solve_batch_least_squares(
        params, residual, jacobian_scheme="central", jacobian_step_native=[.25, .1, .5],
        residual_batch_fn_native=(lambda a: np.array([residual(x) for x in a])) if batched else None,
        covariance_scale_policy="absolute",
    )
    assert result.success
    assert result.diagnostics["jacobian_scheme"] == "central"
    np.testing.assert_allclose(result.diagnostics["jacobian_step_native"], [.25, .1, .5])
    assert {1.75, 2.25} <= {x[0] for x in seen}
    np.testing.assert_allclose(result.covariance_native, np.diag([1 / 16, 1., 1.]), atol=1.e-8)


def test_central_difference_rejects_unsupported_step_requests():
    params = ParameterSet([EstimatedParameter("x", 0., lower=-1., upper=1.)])
    with pytest.raises(ValueError, match="jacobian_scheme"):
        solve_batch_least_squares(params, lambda x: x, jacobian_scheme="invalid")
    with pytest.raises(ValueError, match="require jacobian_step_native"):
        solve_batch_least_squares(params, lambda x: x, jacobian_scheme="central")
    with pytest.raises(ValueError, match="within parameter bounds"):
        solve_batch_least_squares(
            params, lambda x: x, jacobian_scheme="central", jacobian_step_native=[2.],
        )


def test_fallback_central_steps_count_only_feasible_trials():
    from sim.estimation.batch_least_squares import _solve_gauss_newton_fallback

    solution = _solve_gauss_newton_fallback(
        lambda x: np.array([x[0] ** 2 - 4., x[1]]),
        x0_scaled=np.array([2., 0.]), lower_scaled=np.array([0., 0.]),
        upper_scaled=np.array([4., 1.]), max_nfev=4, xtol=1.e-9,
        jacobian_step_scaled=np.array([.25, .1]), central=True,
    )
    assert solution.success
    assert solution.nfev == 4
    np.testing.assert_allclose(solution.jac, np.diag([4., 1.]))
