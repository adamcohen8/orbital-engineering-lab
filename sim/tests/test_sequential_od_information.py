"""Cartesian sequential OD measurement updates against Gaussian information fusion."""

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    _predict_ukf,
    _sigma_prediction,
    run_sequential_orbit_od,
)
from sim.observations import ingest_observations


@pytest.mark.parametrize("estimator", ["ekf", "ukf"])
@pytest.mark.parametrize("backend", ["rust", "python"])
def test_precise_cartesian_update_preserves_information_and_gate(estimator, backend):
    # The 200 km prior and 1 mm measurement differ by more than 2**53 in
    # variance. P + R rounds to P on the diagonal. The posterior is still
    # well resolved, including the signed covariance between axes.
    initial = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    prior = np.diag([200.0**2] * 3 + [0.1**2] * 3)
    noise = np.diag([1e-12] * 3 + [1e-14] * 3)
    noise[0, 1] = noise[1, 0] = 3e-13

    # Generate the nominal arc with OEL. The reference below conditions on
    # each reported prediction and does not validate the force model.
    prop = OrbitPropagator(integrator="rk4", numeric_backend=backend)
    context = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
    observations = []
    state = initial
    for t, offset in enumerate((0.0, 5e-6, 5e-5)):
        if t:
            state = prop.propagate(state, 1.0, float(t - 1), np.zeros(3), {}, context)
        observations.append({
            "time_s": float(t),
            "position_eci_km": (state[:3] + [offset, 0.0, 0.0]).tolist(),
            "velocity_eci_km_s": state[3:].tolist(),
            "covariance": noise.tolist(),
        })
    result = run_sequential_orbit_od(
        ingest_observations(object_id="target", observations=observations),
        initial_state_eci_km_s=initial,
        initial_covariance=prior,
        config=SequentialODConfig(estimator=estimator, numeric_backend=backend, reinitialize_after_maneuver=False),
    )
    first, second, outlier = result["records"]
    assert first["measurement_accepted"]
    for row in (first, second):
        # For H = I, completing the square adds prior and measurement
        # precision. Solve for the correction about the prior mean.
        p = np.asarray(row["predicted_covariance"])
        x = np.asarray(row["predicted_state"])
        innovation = np.asarray(row["observed_measurement"]) - x
        precision = np.linalg.inv(p) + np.linalg.inv(noise)
        expected_cov = np.linalg.inv(precision)
        expected_state = x + expected_cov @ np.linalg.solve(noise, innovation)
        # Scale by posterior sigmas so the test resolves tiny velocity
        # variances as well as near-zero off-diagonal terms.
        sigma = np.sqrt(np.diag(expected_cov))
        error = (np.asarray(row["filtered_covariance"]) - expected_cov) / np.outer(sigma, sigma)
        np.testing.assert_allclose(error, 0.0, atol=2e-12)
        np.testing.assert_allclose(row["filtered_state"], expected_state, rtol=2e-15, atol=2e-15)
    assert second["measurement_accepted"]
    assert not outlier["measurement_accepted"]
    np.testing.assert_array_equal(outlier["filtered_covariance"], outlier["predicted_covariance"])


def test_small_spread_ukf_transports_linear_moments_and_lag_covariance():
    # A signed permutation has an exact analytic pushforward. A large ECI
    # origin must not leak into the covariance through signed mean weights.
    x = np.array([42164.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    sigma = np.array([0.001, 0.002, 0.003, 1e-6, 2e-6, 3e-6])
    p = np.diag(sigma**2)
    rates = sigma**2 / 10.0
    dt = 2.0
    transform = np.eye(6)[[1, 0, 2, 4, 3, 5]]
    transform[[0, 3]] *= -1
    config = SequentialODConfig(
        estimator="ukf",
        ukf_alpha=1e-3,
        process_noise=SequentialProcessNoise("state_random_walk", tuple(rates)),
    )
    mean, predicted, bundle = _sigma_prediction(x, p, dt, config, lambda points: points @ transform.T)
    np.testing.assert_array_max_ulp(mean, transform @ x, maxulp=1)
    # Each rounded displacement can lose half an ulp of x. Allow twice
    # that relative error for squaring and margin for the matrix products.
    displacement = np.sqrt(6.0) * config.ukf_alpha * sigma
    tolerance = 3.0 * np.max(np.spacing(np.abs(x)) / displacement)
    np.testing.assert_allclose(predicted, transform @ p @ transform.T + np.diag(rates * dt), rtol=tolerance)
    np.testing.assert_allclose(bundle["cross_covariance"], p @ transform.T, rtol=tolerance)


@pytest.mark.parametrize("alpha", [1e-9, 1e200])
def test_unrepresentable_ukf_weights_rejected_before_advancing(alpha):
    config = SequentialODConfig(estimator="ukf", ukf_alpha=alpha)
    with pytest.raises(ValueError, match="sigma-point weights"):
        _sigma_prediction(np.zeros(6), np.eye(6), 1.0, config, lambda _: pytest.fail("advanced invalid sigma points"))


@pytest.mark.parametrize("dt", [0.0, 2.0])
@pytest.mark.parametrize("alpha", [1e-6, 4e153])
def test_ukf_identity_at_binary_boundary_and_extreme_weights(alpha, dt):
    # At 8192 the spacing above the mean is double the spacing below.
    # At the other extreme scale is finite but twice scale overflows.
    state = np.array([8192.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    prior = np.diag([1e-6] * 3 + [1e-12] * 3)
    config = SequentialODConfig(
        estimator="ukf",
        ukf_alpha=alpha,
        process_noise=SequentialProcessNoise("state_random_walk", (1e-14,) * 6),
    )
    mean, predicted, bundle = _sigma_prediction(state, prior, dt, config, lambda points: points)
    assert np.all(bundle["wm"][1:] > 0.0)
    np.testing.assert_array_equal(mean, state)
    np.testing.assert_allclose(predicted, prior + 1e-14 * dt * np.eye(6), rtol=2e-14)
    np.testing.assert_allclose(bundle["cross_covariance"], prior, rtol=2e-14)


@pytest.mark.parametrize("alpha", [1e-6, 0.1, 1.0])
def test_ukf_resolvable_quadratic_transform_retains_curvature(alpha):
    # For y = x0^2 only one pair contributes nonzero samples. Its second
    # raw moment is scale * P00^2, plus the central covariance adjustment.
    def square_first(points):
        output = points.copy()
        output[:, 0] **= 2
        return output

    p = np.diag([0.25] * 6)
    cfg = SequentialODConfig(
        estimator="ukf", ukf_alpha=alpha, ukf_kappa=1.0,
        process_noise=SequentialProcessNoise(spectral_density=(0.0,) * 3),
    )
    mean, predicted, bundle = _sigma_prediction(np.zeros(6), p, 2.0, cfg, square_first)
    expected = p.copy()
    expected[0, 0] = (cfg.ukf_beta + (5 + cfg.ukf_kappa) * alpha**2) * p[0, 0]**2
    np.testing.assert_allclose(mean, [p[0, 0], 0, 0, 0, 0, 0], rtol=2e-14)
    np.testing.assert_allclose(predicted, expected, rtol=2e-14)
    p[0, 0] = 0.0
    np.testing.assert_allclose(bundle["cross_covariance"], p, rtol=2e-14)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ukf_nonlinear_prediction_rejects_roundoff_larger_than_the_spread(backend):
    state = np.array([8192.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    prior = np.diag([1e-6] * 3 + [1e-12] * 3)
    prop = OrbitPropagator(integrator="rk4", numeric_backend=backend)
    context = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)

    def predict(alpha, dt=10.0, **options):
        config = SequentialODConfig(estimator="ukf", ukf_alpha=alpha, numeric_backend=backend, **options)
        return _predict_ukf(state, prior, 0.0, dt, prop, context, {}, config)

    with pytest.raises(ValueError, match="ukf_alpha"):
        predict(1e-6)
    with pytest.raises(ValueError, match="ukf_alpha"):
        predict(1e-5, process_noise=SequentialProcessNoise("state_random_walk", (0.0,) * 6))
    # Repeated RK4 steps accumulate rounding over a longer coast. The
    # same alpha is usable over one step but unresolved over sixty.
    no_noise = SequentialProcessNoise("state_random_walk", (0.0,) * 6)
    predict(1e-4, process_noise=no_noise)
    with pytest.raises(ValueError, match="ukf_alpha"):
        predict(1e-4, dt=600.0, process_noise=no_noise)
    predict(1e-3, dt=600.0, process_noise=no_noise)
    mean, predicted, bundle = predict(0.1)
    # This narrow prior produces negligible curvature over one 10 s step.
    nominal = prop.propagate(state, 10.0, 0.0, np.zeros(3), {}, context)
    sigma = np.sqrt(prior.diagonal())
    assert np.max(np.abs(mean - nominal) / sigma) < 1e-5
    assert np.min(np.linalg.eigvalsh(predicted)) > 0.0
    assert bundle["cross_covariance"][0, 0] > 0.0


def test_ukf_unresolved_input_axis_is_rejected_before_advancing():
    state = np.array([8192.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    # The 1e-9 km standard deviation is positive, but its scaled
    # displacement lies below one ulp on the first ECI axis.
    cfg = SequentialODConfig(estimator="ukf", ukf_alpha=1e-6)
    with pytest.raises(ValueError, match="cannot resolve this covariance"):
        _sigma_prediction(state, 1e-18 * np.eye(6), 1.0, cfg, lambda _: pytest.fail("advanced collapsed axes"))


@pytest.mark.parametrize("subtract_origin", [False, True])
def test_ukf_accounts_for_aligned_rounding_across_all_sigma_pairs(subtract_origin):
    state = np.array([8192.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    prior = np.diag([1e-6] * 3 + [1e-12] * 3)
    config = SequentialODConfig(estimator="ukf", ukf_alpha=2e-5)

    def rounded_translation(points):
        # Controlled perturbation of one input ulp on each positive trial.
        # A single pair contributes less than one sigma. Their errors add,
        # even when subtracting the origin makes the central output zero.
        values = points.copy()
        if subtract_origin:
            values[:, 0] -= state[0]
        values[1::2, 0] += np.spacing(state[0])
        return values

    with pytest.raises(ValueError, match="ukf_alpha"):
        _sigma_prediction(state, prior, 0.0, config, rounded_translation)


def test_ukf_rotation_resolves_linear_moments_or_rejects_unstable_spread():
    state = np.array([8192.0, -7134.0, 3820.0, -1.25, 3.125, 0.375])
    prior = np.diag([1e-6] * 3 + [1e-12] * 3)
    c, s = np.cos(1.0), np.sin(1.0)
    rotation = np.kron(np.eye(2), [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rotate(alpha):
        config = SequentialODConfig(estimator="ukf", ukf_alpha=alpha)
        return _sigma_prediction(state, prior, 0.0, config, lambda points: points @ rotation.T)

    # A BLAS implementation can happen to round all pairs symmetrically.
    # Then the stencil is usable and must preserve the linear mean.
    try:
        mean, _, _ = rotate(1.3e-5)
    except ValueError as exc:
        assert "ukf_alpha" in str(exc)
    else:
        np.testing.assert_allclose(mean, rotation @ state, rtol=1e-14, atol=1e-14)

    mean, predicted, bundle = rotate(0.1)
    sigma = np.sqrt(prior.diagonal())
    # One radian of rotation preserves each isotropic position and
    # velocity block. Normalize mixed units before testing the moments.
    np.testing.assert_allclose((mean - rotation @ state) / sigma, 0.0, atol=1e-6)
    np.testing.assert_allclose((predicted - prior) / np.outer(sigma, sigma), 0.0, atol=1e-7)
    lag_error = bundle["cross_covariance"] - prior @ rotation.T
    np.testing.assert_allclose(lag_error / np.outer(sigma, sigma), 0.0, atol=1e-7)


@pytest.mark.parametrize(("duration", "step"), [(600.0, 0.25), (3600.0, 1.0)])
def test_geo_default_ukf_resolves_small_spread_across_many_steps(duration, step):
    radius = 42164.0
    speed = np.sqrt(EARTH_MU_KM3_S2 / radius)
    x = np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
    p = np.diag([1e-12] * 3 + [1e-18] * 3)
    config = SequentialODConfig(estimator="ukf", integration_substep_s=step)
    mean, covariance, bundle = _predict_ukf(
        x, p, 0.0, duration, OrbitPropagator(integrator="rk4"),
        OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0), {}, config,
    )
    # At 1 mm and 1 micrometer/s the second-order shift is negligible
    # relative to 5% of one prior sigma. Test the circular solution and
    # the normal variational mode z'' = -n^2 z independently of OEL.
    n = speed / radius
    c, s = np.cos(n * duration), np.sin(n * duration)
    expected = np.array([radius * c, radius * s, 0.0, -speed * s, speed * c, 0.0])
    assert np.max(np.abs(mean - expected) / np.sqrt(np.diag(p))) < 0.05
    phi = np.array([[c, s / n], [-n * s, c]])
    normal = np.ix_([2, 5], [2, 5])
    np.testing.assert_allclose(bundle["cross_covariance"][normal], p[normal] @ phi.T, rtol=1e-8)
    assert np.min(np.linalg.eigvalsh(covariance)) > 0.0


def test_sequential_covariance_projection_is_identity_above_floor():
    from sim.estimation.sequential_od import _measurement, _project_covariance

    # The correlation matrix has eigenvalues 0.75 and 2.25. Thus even
    # 0.75 times the smallest variance is well above either policy floor.
    scales = np.array([10.0, 1e-7, 15.0, 1e-7, 1.2e-7, 2e-7])
    noise = (0.75 * np.eye(6) + 0.25) * np.outer(scales, scales)
    row = dict(position_eci_km=[7000., 0., 0.], velocity_eci_km_s=[0., 7.5, 0.],
               uncertainty={"matrix": noise.tolist()})
    _, _, actual = _measurement(row)
    np.testing.assert_array_equal(actual, noise)
    np.testing.assert_array_equal(_project_covariance(noise, 1e-18), noise)
    # A variance below the floor still needs the ordinary projection.
    projected = _project_covariance(np.diag([1.0, 1e-20]), 1e-18)
    np.testing.assert_array_equal(projected, np.diag([1.0, 1e-18]))
