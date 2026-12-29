"""Independent two-body tests for rectangular RIC STMs and relative EKF updates."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from sim.core.models import Measurement, StateBelief
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.estimation.relative_od import make_relative_od_arc, solve_batch_relative_od
from sim.estimation.relative_th_ekf import (
    THRelativeEKFEstimator,
    YARelativeEKFEstimator,
    th_propagate_relative_state,
    th_variational_propagate_relative_state_and_stm,
    ya_closed_form_propagate_relative_state_and_stm,
    ya_closed_form_transition_matrix,
)

# Use 7000 km as length unit and 1/n as time unit. This puts every STM
# block on the same scale, including velocity-to-position terms in seconds.
_RADIUS = 7000.0
_N = np.sqrt(EARTH_MU_KM3_S2 / _RADIUS**3)
_UNITS = np.array([1.0] * 3 + [_N] * 3)
_RELATIVE = np.array([0.12, -0.23, 0.08, -0.016, 0.03, 0.10])


def _circular_stm(seconds):
    # Linear radial gravity gradient and rotating-frame acceleration.
    generator = np.zeros((6, 6))
    generator[:3, 3:] = np.eye(3)
    generator[3, 0], generator[3, 4] = 3.0, 2.0
    generator[4, 3], generator[5, 2] = -2.0, -1.0
    return expm(generator * (_N * seconds))


def _ric_to_inertial(chief):
    r, v = chief[:3], chief[3:]
    normal = np.cross(r, v)
    radius = np.linalg.norm(r)
    momentum = np.linalg.norm(normal)
    radial, cross_track = r / radius, normal / momentum
    axes = np.column_stack((radial, np.cross(cross_track, radial), cross_track))
    axes_rate = np.cross(normal / radius**2, axes.T).T
    return np.block([[axes, np.zeros((3, 3))], [axes_rate, axes]])


def _inertial_reference(chief, seconds):
    """Differentiate the Newtonian point-mass force in inertial coordinates."""
    def derivative(_, y):
        r, v = y[:3], y[3:6]
        radius = np.linalg.norm(r)
        gravity_gradient = 3.0 * np.outer(r, r) / radius**5 - np.eye(3) / radius**3
        displacement, velocity = y[6:].reshape(2, 3, 6)
        return np.concatenate((v, -r / radius**3, velocity.ravel(), (gravity_gradient @ displacement).ravel()))

    initial = chief / (_RADIUS * _UNITS)
    result = solve_ivp(
        derivative, (0.0, _N * seconds), np.r_[initial, _ric_to_inertial(initial).ravel()],
        method="DOP853", rtol=1e-13, atol=1e-15,
    )
    assert result.success
    end = result.y[:, -1]
    return np.linalg.solve(_ric_to_inertial(end[:6]), end[6:].reshape(6, 6))


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("direction,seconds", [(1, 900.0), (-1, 10.0), (-1, -900.0)])
def test_ya_circular_default_step_preserves_signed_sweep(backend, direction, seconds):
    # With the default 10 s RK4 step a circular chief can cross the COE
    # circularity threshold during a 900 s coast. The origin must stay fixed.
    chief = np.array([_RADIUS, 0, 0, 0, direction * _RADIUS * _N, 0])
    state, phi = ya_closed_form_propagate_relative_state_and_stm(
        _RELATIVE * _UNITS, seconds, chief, numeric_backend=backend,
    )
    expected = _circular_stm(seconds)
    # Allow for O((n * 10 s)^4) global error from integrating the chief.
    np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(state / _UNITS, expected @ _RELATIVE, atol=5e-9, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("ecc,anomaly,seconds", [(8e-11, 1.4, -910.25), (2e-8, 0.7, 960.5), (0.42, -0.3, 1400.5)])
def test_th_and_ya_against_inertial_two_body_variations(backend, ecc, anomaly, seconds):
    # Inclined, retrograde chief with nonzero radial velocity.
    transverse = np.sqrt(1.0 + ecc * np.cos(anomaly))
    radial = ecc * np.sin(anomaly) / transverse
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, radial, -0.6 * transverse, 0.8 * transverse])
    expected = _inertial_reference(chief, seconds)
    for propagate in (th_variational_propagate_relative_state_and_stm, ya_closed_form_propagate_relative_state_and_stm):
        state, phi = propagate(_RELATIVE * _UNITS, seconds, chief, max_step_s=2.0, numeric_backend=backend)
        # Two-second RK4 steps make (n * step)^4 about 2e-11.
        np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(state / _UNITS, expected @ _RELATIVE, atol=5e-11, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("seconds", [1.0, -5.0, 110.0])
def test_ya_near_escape_periapsis_preserves_short_coast_couplings(backend, seconds):
    # The ordinary YA inverse basis contains 1/(1-e²), even at periapsis
    # where the anomaly rate is high. Check the physical velocity transport.
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, np.sqrt(2.0 - 1e-10), 0])
    expected = _inertial_reference(chief, seconds)
    _, phi = ya_closed_form_propagate_relative_state_and_stm(
        _RELATIVE * _UNITS, seconds, chief, max_step_s=0.5, numeric_backend=backend,
    )
    np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("anomaly", [0.0, 0.7])
@pytest.mark.parametrize("seconds", [-600.0, -120.0, 120.0, 600.0])
def test_ya_near_escape_multistep_coast(backend, anomaly, seconds):
    # Inclined retrograde chief. Negative time from 0.7 crosses periapsis
    # on the longer arc, so repeating the initial local rates cannot work.
    ecc = 1.0 - 1e-10
    transverse = np.sqrt(1.0 + ecc * np.cos(anomaly))
    radial = ecc * np.sin(anomaly) / transverse
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, radial, -0.6 * transverse, 0.8 * transverse])
    expected = _inertial_reference(chief, seconds)
    state, phi = ya_closed_form_propagate_relative_state_and_stm(
        _RELATIVE * _UNITS, seconds, chief, max_step_s=0.5, numeric_backend=backend,
    )
    np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(state / _UNITS, expected @ _RELATIVE, atol=1e-12, rtol=0)
    if backend == "rust" and seconds == 600.0:
        from sim.rust_relative_backend import try_direct_relative_stms

        batch = try_direct_relative_stms(
            "ya", np.array([120.0, 600.0]), chief, mu_km3_s2=EARTH_MU_KM3_S2, max_step_s=0.5,
        )
        if batch is not None:
            np.testing.assert_array_equal(batch[-1], phi)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ya_near_escape_first_series_boundary(backend):
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, np.sqrt(2.0 - 1e-10), 0])
    for sign in (-1.0, 1.0):
        for seconds in (1.0 + sign * 1e-9) / (8.0 * _N) * np.array([-1.0, 1.0]):
            _, phi = ya_closed_form_propagate_relative_state_and_stm(
                _RELATIVE * _UNITS, seconds, chief, max_step_s=0.5, numeric_backend=backend,
            )
            expected = _inertial_reference(chief, seconds)
            np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("turns", [-2, 3])
def test_ya_kepler_period_derivative_at_periapsis(backend, turns):
    ecc = 0.65
    speed = np.sqrt(1.0 + ecc)
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, speed, 0])
    duration = turns * 2 * np.pi / (1 - ecc)**1.5
    # Differentiate flow(x, k*T(x)) = x. With T = 2*pi*(-2*energy)^(-3/2),
    # d(k*T)/dE = 3*k*T/(1-e) here. Express the energy derivative and
    # flow tangent in rotating coordinates, including the velocity transport.
    energy_gradient = np.array([1 + speed**2, 0, 0, 0, speed, 0])
    tangent = np.array([0, speed, 0, speed**2 - 1, 0, 0])
    expected = np.eye(6) - 3 * duration / (1 - ecc) * np.outer(tangent, energy_gradient)
    phi = ya_closed_form_transition_matrix(duration / _N, chief, chief, numeric_backend=backend)
    np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], expected, atol=1e-11, rtol=2e-13)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("kind", [THRelativeEKFEstimator, YARelativeEKFEstimator])
def test_relative_ekf_delayed_full_state_matches_joint_gaussian(backend, kind):
    # Condition the final state directly on an earlier observation. This
    # uses a joint Gaussian instead of the estimator's predict/update cycle.
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, -1, 0])
    prior = np.diag([2, 3, 1, 4, 2, 5]) * 1e-5
    noise = np.eye(6) * 1e-5
    noise[0, 4] = noise[4, 0] = 4e-6
    scales = np.outer(_UNITS, _UNITS)
    estimator = kind(
        chief_state_eci_km_s=chief, chief_epoch_t_s=30.0, dt_s=10.0,
        process_noise_diag=np.zeros(6), meas_noise_diag=np.diag(noise * scales),
        meas_noise_covariance=noise * scales, numeric_backend=backend,
    )
    belief = StateBelief(state=_RELATIVE * _UNITS, covariance=prior * scales, last_update_t_s=30.0)
    observed, final = _circular_stm(900.0), _circular_stm(1120.0)
    residual = np.array([0.002, -0.001, 0.004, 0.001, 0.003, -0.002])
    measurement = Measurement(vector=(observed @ _RELATIVE + residual) * _UNITS, t_s=930.0)
    result = estimator.update(belief, measurement, 1150.0)
    innovation = observed @ prior @ observed.T + noise
    cross = final @ prior @ observed.T
    expected_state = final @ _RELATIVE + cross @ np.linalg.solve(innovation, residual)
    expected_covariance = final @ prior @ final.T - cross @ np.linalg.solve(innovation, cross.T)
    assert result.last_update_t_s == 1150.0
    np.testing.assert_allclose(result.state / _UNITS, expected_state, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.covariance / scales, expected_covariance, atol=1e-12, rtol=0)
    expected_nis = residual @ np.linalg.solve(innovation, residual)
    assert estimator.last_update_diagnostics.nis == pytest.approx(expected_nis, abs=1e-6, rel=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_sequential_ya_od_fits_and_predicts_independent_circular_arc(backend):
    # Noise-free observations, with 1 m and n * 1 m weights. Leave the
    # final four observations out of the fit to test actual extrapolation.
    times = np.arange(0.0, 1441.0, 120.0)
    arc = make_relative_od_arc(
        times_s=times,
        measurements=[_UNITS * (_circular_stm(t) @ _RELATIVE) for t in times],
        measurement_model="relative_state",
        noise_diag=1e-6 * _UNITS**2,
    )
    result = solve_batch_relative_od(
        arc,
        dynamics_model="ya",
        chief_initial_state_eci_km_s=_RADIUS * _UNITS * np.array([1, 0, 0, 0, -1, 0]),
        initial_guess_ric=(_RELATIVE + 0.01) * _UNITS,
        fit_duration_s=960.0,
        holdout_duration_s=480.0,
        integration_substep_s=5.0,
        transition_evaluation_method="sequential_composition",
        numeric_backend=backend,
    )
    assert result["solver"]["success"]
    assert result["numeric_stage"]["observed"] == [backend]
    provenance = result["epoch_evaluation"]["transition_provenance"]
    assert provenance["composition"] == "sequential_chief_steps_with_initial_epoch_ya_stm"
    assert result["holdout_observation_count"] == 4
    assert result["holdout_metrics"]["weighted_rms"] < 1e-6
    np.testing.assert_allclose(result["estimated_initial_state_ric"] / _UNITS, _RELATIVE, atol=1e-9, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ya_rejects_incompatible_endpoint_and_invalid_integration(backend):
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, 1, 0])
    end = chief.copy()
    end[4] *= 0.98
    with pytest.raises(ValueError, match="constant eccentricity"):
        ya_closed_form_transition_matrix(100.0, chief, end, numeric_backend=backend)
    with pytest.raises(ValueError, match="finite dt"):
        ya_closed_form_transition_matrix(float("nan"), chief, chief, numeric_backend=backend)
    with pytest.raises(ValueError, match="max_step_s"):
        ya_closed_form_propagate_relative_state_and_stm(
            np.zeros(6), 0.0, chief, max_step_s=0.0, numeric_backend=backend,
        )


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("offset", [0.0, 1e-10])
def test_ya_conic_tolerance_cannot_admit_unbound_endpoint(backend, offset):
    # The eccentricity and angular momentum differences fall inside the
    # conic tolerance, but the supplied end is at or above escape speed.
    start = _RADIUS * _UNITS * np.array([1, 0, 0, 0, np.sqrt(2.0 - 1e-10), 0])
    end = _RADIUS * _UNITS * np.array([1, 0, 0, 0, np.sqrt(2.0 + offset), 0])
    with pytest.raises(ValueError, match="elliptical|Parabolic"):
        ya_closed_form_transition_matrix(1.0, start, end, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "vt, initial_vr, terminal_vr, admissible",
    [
        (0.14, 1.05795009531911, 1.0579500953663703, False),
        (0.15, 1.0565786313312011, 1.0565786313785226, True),
    ],
)
def test_ya_nearly_radial_domain_matches_element_conversion(backend, vt, initial_vr, terminal_vr, admissible):
    # Synthetic conic-domain probes, not propagated end states. At this
    # boundary the expanded eccentricity rounds across one in both directions.
    start = np.array([700000., 0., 0., initial_vr, vt, 0.])
    end = np.array([700000., 0., 0., terminal_vr, vt, 0.])
    if admissible:
        phi = ya_closed_form_transition_matrix(1., start, end, numeric_backend=backend)
        assert np.isfinite(phi).all()
    else:
        with pytest.raises(ValueError, match="elliptical"):
            ya_closed_form_transition_matrix(1., start, end, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "endpoint",
    [
        [0, 0, 1, 0, 1, 0],  # radius normal to the initial plane
        [1, 0, 0, 0, 0, 1],  # plane change at a common node
        [1, 0, 0, 0, -1, 0],  # opposite sense in the initial plane
        [2, 0, 0, 0, 1 / np.sqrt(2), 0],  # another circular orbit
    ],
)
def test_ya_equal_eccentricity_requires_same_angular_momentum(backend, endpoint):
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, 1, 0])
    end = _RADIUS * _UNITS * endpoint
    with pytest.raises(ValueError, match="constant angular momentum vector"):
        ya_closed_form_transition_matrix(120.0, chief, end, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ya_half_period_endpoint_requires_same_periapsis(backend):
    ecc = 0.2
    speed = np.sqrt(1 + ecc)
    chief = _RADIUS * _UNITS * np.array([1, 0, 0, 0, speed, 0])
    seconds = np.pi / (_N * (1 - ecc)**1.5)
    # Rotating the entire ellipse by pi leaves both h and scalar e intact.
    with pytest.raises(ValueError, match="constant eccentricity vector"):
        ya_closed_form_transition_matrix(seconds, chief, -chief, numeric_backend=backend)
    # The actual opposite apsis has the same angular momentum but a
    # different radius and transverse speed. Its signed sweep may be +/-pi.
    ratio = (1 + ecc) / (1 - ecc)
    end = _RADIUS * _UNITS * np.array([-ratio, 0, 0, 0, -speed / ratio, 0])
    phi = ya_closed_form_transition_matrix(seconds, chief, end, numeric_backend=backend)
    np.testing.assert_allclose(phi * _UNITS / _UNITS[:, None], _inertial_reference(chief, seconds), atol=1e-10, rtol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("propagate", [th_propagate_relative_state, th_variational_propagate_relative_state_and_stm])
@pytest.mark.parametrize(
    "chief,mu,message",
    [
        (np.zeros(6), EARTH_MU_KM3_S2, "chief radius"),
        ([7000.0, 0, 0, 1, 0, 0], EARTH_MU_KM3_S2, "angular momentum"),
        ([7000.0, 0, 0, 0, 7.5, 0], -1.0, "positive mu"),
    ],
)
def test_th_requires_defined_chief_frame_and_positive_mu(backend, propagate, chief, mu, message):
    with pytest.raises(ValueError, match=message):
        propagate(_RELATIVE * _UNITS, 60.0, chief, mu_km3_s2=mu, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_th_od_rejects_frozen_trajectory_from_missing_chief(backend):
    state = _RELATIVE * _UNITS
    arc = make_relative_od_arc(
        times_s=[0.0, 60.0, 120.0], measurements=[state] * 3,
        measurement_model="relative_state", noise_diag=np.full(6, 1e-6),
    )
    with pytest.raises(ValueError, match="chief radius"):
        solve_batch_relative_od(
            arc, dynamics_model="th", chief_initial_state_eci_km_s=np.zeros(6),
            initial_guess_ric=state, fit_duration_s=60.0, holdout_duration_s=60.0, numeric_backend=backend,
        )
