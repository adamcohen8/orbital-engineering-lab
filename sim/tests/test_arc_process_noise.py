import numpy as np
import pytest

from sim.dynamics.planetary.force_models import DetailedSurfaceForceModel, SurfaceFacet
from sim.dynamics.planetary.orbit_forces import OrbitForces
from sim.estimation.arc_process_noise import (
    correlated_acceleration_state_covariance,
    integrated_acceleration_covariance,
    joint_innovation_covariance_with_correlated_acceleration,
    orbit_arc_prior,
)
from sim.estimation.planetary_arc import ArcParameters


def test_white_noise_limit_is_interval_local_and_psd():
    epochs = [0.0, 2.0, 5.0]
    density = np.diag([4.0, 9.0, 16.0])
    covariance = integrated_acceleration_covariance(epochs, density, 0.0)
    np.testing.assert_allclose(covariance[0, 0], density / 2.0)
    np.testing.assert_allclose(covariance[1, 1], density / 3.0)
    np.testing.assert_allclose(covariance[0, 1], 0.0)
    correlated = integrated_acceleration_covariance(epochs, density, 1.0)
    assert correlated[0, 1, 0, 0] > 0.0
    matrix = correlated[:, :, 0, 0]
    assert np.linalg.eigvalsh(matrix).min() >= -1.0e-14
    np.testing.assert_allclose(
        integrated_acceleration_covariance(epochs, density, 1.0e-9), covariance, rtol=1.0e-8, atol=2.0e-9
    )


def test_spectral_density_preserves_negative_cross_covariance_and_rejects_asymmetry():
    negative_cross = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    accepted = integrated_acceleration_covariance([0.0, 1.0], negative_cross, 0.0)
    np.testing.assert_allclose(accepted[0, 0], negative_cross)
    asymmetric = negative_cross.copy()
    asymmetric[0, 1] += 1.0e-4
    with pytest.raises(ValueError, match="symmetric"):
        integrated_acceleration_covariance([0.0, 1.0], asymmetric, 0.0)


def test_long_correlation_time_short_intervals_avoid_diagonal_cancellation():
    # The direct dt - tau*(1-exp(-dt/tau)) expression loses precision here.
    epochs = np.array([0.0, 1.0e-7, 2.0e-7])
    density = np.eye(3) * 3.0
    covariance = integrated_acceleration_covariance(epochs, density, 1.0e12)
    expected_diagonal = density / (2.0 * 1.0e12)
    np.testing.assert_allclose(covariance[0, 0], expected_diagonal, rtol=1.0e-12)
    assert np.isfinite(covariance).all()
    assert np.linalg.eigvalsh(covariance[:, :, 0, 0]).min() >= -1.0e-22


def test_state_transport_retains_cross_epoch_terms_and_independent_source():
    epochs = [0.0, 1.0, 2.0]
    transitions = np.repeat(np.eye(6)[None, :, :], 2, axis=0)
    sensitivities = np.zeros((2, 6, 3))
    sensitivities[:, 3:, :] = np.eye(3)
    density = np.eye(3) * 4.0
    independent = np.zeros((2, 6, 6))
    independent[0, 3:, 3:] = np.eye(3)
    independent[1, 3:, 3:] = np.eye(3) * 2.0
    result = correlated_acceleration_state_covariance(
        epochs, transitions, sensitivities, density, 10.0, independent_process_covariances=independent
    )
    assert result.shape == (2, 2, 6, 6)
    assert result[0, 1, 3, 3] > 0.0
    np.testing.assert_allclose(result[0, 1], result[1, 0].T)
    assert np.linalg.eigvalsh(result[1, 1]).min() >= -1.0e-12


def test_state_transport_vectorized_result_is_symmetric_for_nonuniform_intervals():
    epochs = [0.0, 1.0, 3.0, 4.0]
    transitions = np.repeat(np.eye(6)[None, :, :], 3, axis=0)
    sensitivities = np.zeros((3, 6, 3))
    sensitivities[:, 3:, :] = np.eye(3)
    density = np.array([[1.0, -0.2, 0.0], [-0.2, 2.0, 0.0], [0.0, 0.0, 3.0]])
    result = correlated_acceleration_state_covariance(epochs, transitions, sensitivities, density, 2.0)
    assert result.shape == (3, 3, 6, 6)
    np.testing.assert_allclose(result, np.swapaxes(result, 0, 1).swapaxes(2, 3))
    assert np.linalg.eigvalsh(result[2, 2]).min() >= -1.0e-12


def test_joint_covariance_projects_stacked_blocks_and_initial_state():
    epochs = [0.0, 1.0, 2.0]
    transitions = np.repeat(np.eye(6)[None, :, :], 2, axis=0)
    sensitivities = np.zeros((2, 6, 3))
    sensitivities[:, 3:, :] = np.eye(3)
    partials = [np.array([[1.0, 0, 0, 0, 0, 0]]), np.array([[1.0, 0, 0, 0, 0, 0]])]
    result = joint_innovation_covariance_with_correlated_acceleration(
        np.diag([2.0, 1, 1, 1, 1, 1]),
        epochs,
        transitions,
        partials,
        np.eye(2) * 0.25,
        sensitivities,
        np.eye(3),
        5.0,
    )
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result.diagonal(), 2.25)
    assert result[0, 1] == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(result, result.T)


def test_rejects_duplicate_or_mismatched_process_inputs():
    epochs = [0.0, 1.0]
    with pytest.raises(ValueError):
        integrated_acceleration_covariance(epochs, np.eye(3), -1.0)
    with pytest.raises(ValueError):
        correlated_acceleration_state_covariance(epochs, np.eye(6)[None, :, :], np.zeros((2, 6, 3)), np.eye(3))
    with pytest.raises(ValueError):
        joint_innovation_covariance_with_correlated_acceleration(
            np.eye(6), epochs, np.eye(6)[None, :, :], [np.ones((1, 6))], np.eye(2), np.zeros((1, 6, 3)), np.eye(3)
        )


def test_orbit_arc_prior_maps_unsorted_terms_and_preserves_units():
    surface = DetailedSurfaceForceModel(100.0, (SurfaceFacet((0.0, 1.0, 0.0), 5.0),), density_kg_m3=1.0e-10)
    forces = OrbitForces(
        surface=surface,
        scales=(("articulated_drag", 1.0),),
        boundaries=(5.0, 7.0, 10.0),
        period_s=5.0,
        coefficients=np.zeros((2, 3, 3)),
    )
    layout = ArcParameters(
        forces,
        ("articulated_drag",),
        (("N", "cos"), ("R", "constant"), ("T", "sin")),
    )
    leading = np.diag([1.0e-6] * 6 + [0.0])
    spectral = np.zeros((3, 3, 3))
    spectral[0] = [[4.0e-12, -1.0e-12, 0.0], [-1.0e-12, 9.0e-12, 0.0], [0.0, 0.0, 16.0e-12]]
    spectral[1] = np.eye(3) * 25.0e-12
    spectral[2] = np.eye(3) * 36.0e-12
    covariance = orbit_arc_prior(layout, leading, spectral)
    assert covariance.shape == (len(layout.names),) * 2
    assert covariance[7, 7] == pytest.approx(36.0e-12 / 2.0)
    assert covariance[8, 8] == pytest.approx(4.0e-12 / 2.0)
    assert covariance[9, 9] == pytest.approx(25.0e-12 / 2.0)
    # The second interval has a three-second duration, and the same-wave
    # coefficients retain the declared white-noise unit convention.
    assert covariance[10, 10] == pytest.approx(36.0e-12 / 3.0)
    assert covariance[7, 8] == 0.0
    assert covariance[7, 10] == 0.0
    assert covariance[6, 6] == 0.0
    assert covariance[12, 12] == pytest.approx(25.0e-12 / 3.0)


def test_orbit_arc_prior_retains_correlated_same_wave_intervals():
    surface = DetailedSurfaceForceModel(100.0, (SurfaceFacet((0.0, 1.0, 0.0), 5.0),), density_kg_m3=1.0e-10)
    forces = OrbitForces(
        surface=surface,
        boundaries=(0.0, 2.0, 5.0),
        period_s=5.0,
        coefficients=np.zeros((2, 3, 3)),
    )
    layout = ArcParameters(forces, terms=(("R", "constant"), ("T", "sin")))
    spectral = np.zeros((3, 3, 3))
    spectral[0] = np.eye(3) * 4.0e-12
    spectral[1] = np.eye(3) * 9.0e-12
    prior = orbit_arc_prior(layout, np.eye(6), spectral, correlation_time_s=10.0)
    assert prior[6, 8] > 0.0
    assert prior[7, 9] > 0.0
    assert prior[6, 9] == 0.0


def test_orbit_arc_prior_allows_no_empirical_terms_and_fixed_scale():
    surface = DetailedSurfaceForceModel(100.0, (SurfaceFacet((0.0, 1.0, 0.0), 5.0),), density_kg_m3=1.0e-10)
    layout = ArcParameters(OrbitForces(surface=surface, scales=(("articulated_drag", 1.0),)), ("articulated_drag",))
    leading = np.diag([1.0e-6] * 6 + [0.0])
    prior = orbit_arc_prior(layout, leading, np.zeros((3, 3, 3)))
    np.testing.assert_allclose(prior, leading)
