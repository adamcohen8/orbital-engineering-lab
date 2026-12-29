from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.integrate import dblquad, quad
from scipy.special import ndtr

from sim.analysis.conjunction_geometry import (
    ConjunctionGeometryError,
    StateHistory,
    encounter_frame,
    interpolate_history,
    refine_time_of_closest_approach,
)
from sim.analysis.conjunction_probability import (
    ConjunctionProbabilityError,
    collision_probability_2d,
    covariance_rtn_si_to_eci_km,
    project_combined_covariance,
    ric_basis,
    small_object_collision_probability,
    validate_covariance,
)
from sim.analysis.conjunction_workflow import (
    ConjunctionAssessmentError,
    ConjunctionObject,
    assess_conjunction,
    assess_histories,
    propagate_history,
)
from sim.analysis.trajectory_targeting import PropagationSettings


def test_tca_refinement_recovers_linear_analytic_solution() -> None:
    times = [0.0, 10.0]
    primary = StateHistory.from_arrays(times, [[-5.0, 2.0, 0.0, 1.0, 0.0, 0.0], [5.0, 2.0, 0.0, 1.0, 0.0, 0.0]])
    secondary = StateHistory.from_arrays(times, [[0.0] * 6, [0.0] * 6])
    result = refine_time_of_closest_approach(primary, secondary)
    assert result["time_s"] == pytest.approx(5.0, abs=1.0e-6)
    assert result["miss_distance_km"] == pytest.approx(2.0, abs=1.0e-12)
    assert result["relative_speed_km_s"] == pytest.approx(1.0)


def test_history_interpolation_rejects_nonfinite_epoch() -> None:
    history = StateHistory.from_arrays([0.0, 2.0], [[7000.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                                                   [7000.0, 2.0, 0.0, 0.0, 1.0, 0.0]])
    with pytest.raises(ConjunctionGeometryError, match="outside the supplied history"):
        interpolate_history(history, float("nan"))


@pytest.mark.parametrize("side", ["left", "right"])
def test_scalar_interpolation_converts_only_bracketing_rows(monkeypatch, side) -> None:
    from sim.analysis.conjunction_geometry import _interpolate_prepared

    times = [-1.0, 0.0, 0.3, 4.0, 4.125, 9.0]
    states = np.arange(36, dtype=float).reshape(-1, 6)
    states[2, 0] = -0.0
    history = StateHistory.from_arrays(times, states, incoming_velocities_eci_km_s=-states[:, 3:])
    full = history.arrays()
    original = StateHistory.arrays

    def bounded_arrays(self):
        assert len(self.times_s) == len(self.states_eci_km_km_s) == len(self.incoming_velocities_eci_km_s) <= 2
        return original(self)

    monkeypatch.setattr(StateHistory, "arrays", bounded_arrays)
    for query in [*times, -0.25, math.nextafter(0.3, 0), math.nextafter(0.3, 1), 4.05, 8.0]:
        expected = _interpolate_prepared(history, *full, query, side=side)
        actual = interpolate_history(history, query, side=side)
        assert actual.shape == (6,) and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
        actual[:] = 99
        assert interpolate_history(history, query, side=side).tobytes() == expected.tobytes()
    for invalid in [-2.0, 10.0, math.nan, math.inf, -math.inf]:
        with pytest.raises(ConjunctionGeometryError, match="outside the supplied history"):
            interpolate_history(history, invalid, side="invalid")
    with pytest.raises(ConjunctionGeometryError, match="Interpolation side"):
        interpolate_history(history, 4.0, side="invalid")


def test_scalar_interpolation_does_not_trust_unvalidated_histories() -> None:
    from dataclasses import replace

    states = ((1.0,) * 6,) * 4
    incoming = ((0.0,) * 3,) * 4
    backwards = StateHistory((0.0, 1.0, 2.0, -1.0), states, incoming)
    with pytest.raises(ConjunctionGeometryError, match="outside the supplied history"):
        interpolate_history(backwards, 0.5)

    ragged = (*states[:2], states[2][:5])
    direct = StateHistory((0.0, 1.0, 2.0), ragged, incoming[:3])
    valid = StateHistory.from_arrays(direct.times_s, states[:3])
    replaced = replace(valid, states_eci_km_km_s=ragged)
    # Even bypassing frozen assignment must invalidate the fast path.
    object.__setattr__(valid, "states_eci_km_km_s", ragged)
    for history in (direct, replaced, valid):
        with pytest.raises(ValueError, match="inhomogeneous"):
            interpolate_history(history, 0.5)


def test_scalar_interpolation_does_not_trust_mutated_factory_inputs() -> None:
    times = np.arange(4.0)

    class Incoming:
        def __array__(self, dtype=None, copy=None):
            times[-1] = -1.0
            return np.zeros((4, 3), dtype=dtype)

    history = StateHistory.from_arrays(times, np.zeros((4, 6)), incoming_velocities_eci_km_s=Incoming())
    with pytest.raises(ConjunctionGeometryError, match="outside the supplied history"):
        interpolate_history(history, 0.5)


def test_scalar_interpolation_custom_arguments_keep_snapshot_order() -> None:
    history = StateHistory.from_arrays([0, 1, 2], np.arange(18).reshape(3, 6))

    class Query:
        def __float__(self):
            object.__setattr__(history, "states_eci_km_km_s", ((99.0,) * 6,) * 3)
            return 1.0

    # State rows are copied before conversion of a custom time argument.
    assert interpolate_history(history, Query()).tolist() == list(range(6, 12))

    class Side(str):
        def __hash__(self):
            object.__setattr__(history, "incoming_velocities_eci_km_s", ((77.0,) * 3,) * 3)
            return super().__hash__()

    history = StateHistory.from_arrays([0, 1, 2], np.arange(18).reshape(3, 6))
    # Incoming velocities are read after validation of the side.
    assert interpolate_history(history, 1.0, side=Side("left")).tolist() == [6, 7, 8, 77, 77, 77]


def test_scalar_interpolation_factory_identity_and_lifetime(monkeypatch) -> None:
    import gc
    import pickle
    import weakref
    from dataclasses import replace

    from sim.analysis.conjunction_geometry import _FACTORY_HISTORIES

    history = StateHistory.from_arrays([0, 1, 2], np.arange(18).reshape(3, 6))
    key = id(history)
    reference = weakref.ref(history)
    direct = StateHistory(history.times_s, history.states_eci_km_km_s, history.incoming_velocities_eci_km_s)
    assert vars(history) == vars(direct)
    assert pickle.dumps(history) == pickle.dumps(direct)
    original = StateHistory.arrays
    lengths = []

    def observe(self):
        lengths.append(len(self.times_s))
        return original(self)

    monkeypatch.setattr(StateHistory, "arrays", observe)
    expected = interpolate_history(history, 0.5)
    restored = pickle.loads(pickle.dumps(history))
    for other in (direct, replace(history), copy.copy(history), copy.deepcopy(history), restored):
        assert other == history
        assert interpolate_history(other, 0.5).tobytes() == expected.tobytes()
    assert lengths == [2, 3, 3, 3, 3, 3]
    assert key in _FACTORY_HISTORIES
    del history
    gc.collect()
    assert reference() is None
    assert key not in _FACTORY_HISTORIES


def test_tca_refinement_agrees_with_independent_dense_sampling() -> None:
    times = [0.0, 4.0, 10.0]
    primary = StateHistory.from_arrays(
        times,
        [[-4.0, 1.5, 0.2, 1.0, -0.1, 0.0], [0.1, 1.2, 0.2, 1.05, -0.05, 0.0], [6.2, 1.1, 0.2, 0.95, 0.01, 0.0]],
    )
    secondary = StateHistory.from_arrays(times, [[0.0] * 6, [0.0] * 6, [0.0] * 6])
    refined = refine_time_of_closest_approach(primary, secondary)
    from sim.analysis.conjunction_geometry import interpolate_history

    dense_times = np.linspace(0.0, 10.0, 200_001)
    dense_distances = np.array([np.linalg.norm(interpolate_history(primary, value)[:3]) for value in dense_times])
    dense_index = int(np.argmin(dense_distances))
    assert refined["time_s"] == pytest.approx(float(dense_times[dense_index]), abs=5.1e-5)
    assert refined["miss_distance_km"] == pytest.approx(float(dense_distances[dense_index]), abs=1.0e-8)


def test_tca_refinement_evaluates_repeated_minima_in_one_interval() -> None:
    primary = StateHistory.from_arrays(
        [0.0, 10.0],
        [[-0.08, 1.0, 0.0, 0.066, 0.0, 0.0], [0.08, 1.0, 0.0, 0.066, 0.0, 0.0]],
    )
    secondary = StateHistory.from_arrays([0.0, 10.0], [[0.0] * 6, [0.0] * 6])
    refined = refine_time_of_closest_approach(primary, secondary)
    assert refined["time_s"] == pytest.approx(2.0, abs=1.0e-9)
    assert refined["miss_distance_km"] == pytest.approx(1.0, abs=1.0e-14)
    assert refined["resources"]["winning_interval_stationary_roots"] == 5


def test_impulsive_burn_does_not_change_preburn_interpolation() -> None:
    initial_state = [7000.0, 0.0, 0.0, 0.0, 7.546, 0.0]
    settings = PropagationSettings.from_mapping({"step_s": 10.0, "integrator": "rk4"})
    baseline = propagate_history(initial_state, 30.0, settings)
    maneuvered = propagate_history(
        initial_state,
        30.0,
        settings,
        burn_time_s=10.0,
        burn_frame="eci",
        delta_v_m_s=[100.0, 0.0, 0.0],
    )

    assert interpolate_history(maneuvered, 5.0) == pytest.approx(interpolate_history(baseline, 5.0), abs=1.0e-14)
    assert interpolate_history(maneuvered, 10.0, side="left") == pytest.approx(
        interpolate_history(baseline, 10.0), abs=1.0e-14
    )
    assert (
        interpolate_history(maneuvered, 10.0, side="right")[3]
        - interpolate_history(maneuvered, 10.0, side="left")[3]
    ) == pytest.approx(0.1, abs=1.0e-14)


def test_tca_boundary_result_uses_the_selected_preimpulse_state() -> None:
    times = [0.0, 10.0, 20.0]
    primary = StateHistory.from_arrays(
        times,
        [
            [20.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        incoming_velocities_eci_km_s=[[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    secondary = StateHistory.from_arrays(times, [[0.0] * 6] * 3)

    result = refine_time_of_closest_approach(primary, secondary, numeric_backend="python")

    assert result["time_s"] == pytest.approx(10.0)
    assert result["relative_position_eci_km"] == pytest.approx([10.0, 0.0, 0.0])
    assert result["relative_velocity_eci_km_s"] == pytest.approx([-1.0, 0.0, 0.0])
    assert result["relative_position_dot_velocity_km2_s"] == pytest.approx(-10.0)
    assert result["relative_range_rate_km_s"] == pytest.approx(-1.0)
    assert result["miss_distance_km"] == pytest.approx(np.linalg.norm(result["relative_position_eci_km"]))


def test_ric_burn_rejects_zero_angular_momentum() -> None:
    settings = PropagationSettings.from_mapping({"step_s": 10.0})
    with pytest.raises(ConjunctionAssessmentError, match="nonzero angular momentum"):
        propagate_history(
            [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            20.0,
            settings,
            burn_time_s=10.0,
            burn_frame="ric",
            delta_v_m_s=[1.0, 0.0, 0.0],
        )


def test_encounter_frame_is_orthonormal_and_places_miss_on_x() -> None:
    result = encounter_frame([1.0, 2.0, 3.0], [0.0, 10.0, 0.0])
    basis = np.asarray(result["basis_rows_eci"])
    assert basis @ basis.T == pytest.approx(np.eye(3), abs=1.0e-14)
    assert result["plane_miss_km"][1] == pytest.approx(0.0, abs=1.0e-14)


def test_2d_pc_matches_isotropic_zero_mean_closed_form() -> None:
    sigma_km = 0.1
    radius_km = 0.02
    result = collision_probability_2d([0.0, 0.0], np.eye(2) * sigma_km**2, radius_km)
    expected = 1.0 - math.exp(-(radius_km**2) / (2.0 * sigma_km**2))
    assert result["collision_probability"] == pytest.approx(expected, rel=1.0e-11, abs=1.0e-14)
    assert result["quadrature"]["absolute_convergence_estimate"] <= result["quadrature"]["acceptance_tolerance"]


def test_2d_pc_matches_independent_adaptive_integration() -> None:
    mean = np.array([0.025, -0.012])
    covariance = np.array([[0.0016, 0.00024], [0.00024, 0.0009]])
    radius = 0.015
    inverse = np.linalg.inv(covariance)
    normalization = 1.0 / (2.0 * math.pi * math.sqrt(float(np.linalg.det(covariance))))

    def density(y: float, x: float) -> float:
        offset = np.array([x, y]) - mean
        return normalization * math.exp(-0.5 * float(offset.T @ inverse @ offset))

    reference, reference_error = dblquad(
        density,
        -radius,
        radius,
        lambda x: -math.sqrt(max(radius**2 - x**2, 0.0)),
        lambda x: math.sqrt(max(radius**2 - x**2, 0.0)),
        epsabs=1.0e-12,
        epsrel=1.0e-11,
    )
    result = collision_probability_2d(mean, covariance, radius)
    assert reference_error < 1.0e-10
    assert result["collision_probability"] == pytest.approx(reference, rel=2.0e-10, abs=1.0e-12)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_2d_pc_resolves_sub_ulp_displacements_at_either_disk_edge(backend) -> None:
    radius = 0.01
    sigma = 1.0e-20
    # At this scale the disk curvature correction is O(sigma/radius).
    for mean in ([radius, 0.0], [-radius, 0.0], [0.0, radius]):
        result = collision_probability_2d(mean, np.eye(2) * sigma**2, radius, numeric_backend=backend)
        assert result["collision_probability"] == pytest.approx(0.5, rel=0.0, abs=1.0e-12)


def test_2d_pc_resolves_concentrated_probability_mass_inside_hard_body() -> None:
    result = collision_probability_2d([0.005, 0.0], np.eye(2) * 1.0e-10, 0.01)
    assert result["collision_probability"] == pytest.approx(1.0, abs=1.0e-12)
    assert result["quadrature"]["absolute_convergence_estimate"] <= result["quadrature"]["acceptance_tolerance"]


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("radius", [0.001, 1.0, 100.0])
@pytest.mark.parametrize(
    ("offset", "minor_variance", "distance"), [(0.0, 2.0e-12, 2.65), (0.0, 1.0e-14, 0.75), (1.0e-4, 2.0e-15, 2.65)]
)
def test_2d_pc_recovers_narrow_probability_mass_at_grazing_incidence(
    backend, radius, offset, minor_variance, distance
) -> None:
    scale = radius * radius
    diagonal = 0.5 * (1.0 + minor_variance) * scale
    cross = 0.5 * (1.0 - minor_variance) * scale
    covariance = np.array([[diagonal, cross], [cross, diagonal]])
    tangent = (1.0 - offset) * radius / math.sqrt(2.0)
    along = distance * radius / math.sqrt(2.0)
    mean = np.array([-tangent - along, tangent - along])

    # The chosen covariance is diagonal in the analytic 45-degree basis.
    # Integrate over its short axis and use the long axis's Gaussian CDF.
    minor = (mean[1] - mean[0]) / math.sqrt(2.0)
    major = (mean[0] + mean[1]) / math.sqrt(2.0)
    minor_sigma = math.sqrt(diagonal - cross)
    major_sigma = math.sqrt(diagonal + cross)

    def integrand(z: float) -> float:
        x = minor + minor_sigma * z
        if abs(x) >= radius:
            return 0.0
        half_chord = math.sqrt((radius - abs(x)) * (radius + abs(x)))
        chord_probability = ndtr((half_chord - major) / major_sigma) - ndtr((-half_chord - major) / major_sigma)
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * chord_probability

    limit = min(12.0, (radius - minor) / minor_sigma)
    reference, reference_error = quad(integrand, -12.0, limit, epsabs=1.0e-13, epsrel=1.0e-10)
    result = collision_probability_2d(mean, covariance, radius, numeric_backend=backend)

    assert reference_error < 1.0e-12
    assert reference > 1.0e-5
    assert result["collision_probability"] == pytest.approx(reference, rel=0.0, abs=2.0e-10)
    assert result["quadrature"]["seeded_breakpoint_count"] > 0


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_2d_pc_rejects_exactly_singular_covariance(backend) -> None:
    with pytest.raises(ConjunctionProbabilityError, match="positive definite"):
        collision_probability_2d([0.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], 1.0, numeric_backend=backend)


def test_2d_pc_rejects_ambiguous_narrow_axis() -> None:
    with pytest.raises(ConjunctionProbabilityError, match="exactly symmetric"):
        collision_probability_2d([0.0, 0.0], [[1.0, 1.0 - 2e-13], [1.0 - 3e-13, 1.0]], 1.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_2d_pc_preserves_normalized_covariance_rejection(backend) -> None:
    # The raw matrix is one binary64 step above singular. Its normalized
    # form fails admission before the high-correlation correction.
    covariance = [[1.0, 7.0], [7.0, math.nextafter(49.0, math.inf)]]
    with pytest.raises(ConjunctionProbabilityError, match="positive"):
        collision_probability_2d([0.0, 0.0], covariance, 1.0, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_2d_pc_requires_representable_disk_geometry(backend) -> None:
    # For an isotropic centered Gaussian, Pc depends only on radius / sigma.
    # An overflowing squared chord can silently inflate a converged Pc.
    covariance = np.eye(2) * 1.0e308
    result = collision_probability_2d([0.0, 0.0], covariance, 1.0e154, numeric_backend=backend)
    assert result["collision_probability"] == pytest.approx(-math.expm1(-0.5), abs=1.0e-12)
    for radius in (2.0e154, 1.0e306, 1.0e-162):
        with pytest.raises(ConjunctionProbabilityError, match="squared radius"):
            collision_probability_2d([0.0, 0.0], covariance, radius, numeric_backend=backend)


@pytest.mark.parametrize("invalid_pass", [0, 1])
def test_2d_pc_rejects_negative_quadrature_error(monkeypatch: pytest.MonkeyPatch, invalid_pass: int) -> None:
    results = [(0.5, 0.0, {}), (0.5, 0.0, {})]
    results[invalid_pass] = (0.5, -1.0, {})
    monkeypatch.setattr("sim.analysis.conjunction_probability.quad", lambda *args, **kwargs: results.pop(0))
    with pytest.raises(ConjunctionProbabilityError, match="negative error"):
        collision_probability_2d([0.0, 0.0], np.eye(2), 1.0)


def test_2d_pc_fails_closed_when_adaptive_error_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sim.analysis.conjunction_probability.quad",
        lambda *args, **kwargs: (0.5, 1.0, {}),
    )
    with pytest.raises(ConjunctionProbabilityError, match="failed closed"):
        collision_probability_2d([0.0, 0.0], np.eye(2) * 0.01, 0.02)


@pytest.mark.parametrize("radius", [0.0, -0.01, float("nan"), float("inf")])
def test_legacy_small_object_probability_rejects_invalid_hard_body_radius(radius: float) -> None:
    with pytest.raises(ConjunctionProbabilityError, match="Hard-body radius must be positive and finite"):
        small_object_collision_probability([0.0, 0.0], np.eye(2), radius)


@pytest.mark.parametrize("x,y", [(3, 4), (4, 3), (5, 12), (12, 5), (8, 15), (15, 8), (7, 24)])
def test_rtn_rotation_preserves_singular_covariance(x, y) -> None:
    state = [1000 * x, 1000 * y, 0, -y, x, 0]
    # The RTN direction (y, x, 0) lies along ECI y. Its x variance cancels.
    axis = [y, x, 0, 0, 0, 0]
    covariance = np.outer(axis, axis).astype(float)
    rotated = covariance_rtn_si_to_eci_km(covariance, state)
    validate_covariance(rotated, dimension=6)
    expected = np.diag([0, x**2 + y**2, 0, 0, 0, 0]) * 1e-6
    np.testing.assert_allclose(rotated, expected, rtol=1e-15, atol=1e-18)

    covariance[0, 1] = covariance[1, 0] = x * y + 1
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        covariance_rtn_si_to_eci_km(covariance, state)


def test_covariance_projection_rejects_non_psd_inputs() -> None:
    bad = np.eye(6)
    bad[0, 0] = -1.0
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        project_combined_covariance(bad, np.eye(6), np.eye(3))


@pytest.mark.parametrize("velocity_variance", [0.0, 1.0e-6, 1.0])
@pytest.mark.parametrize("correlation", [1.0 + 2.0**-19, 2.0])
def test_invalid_position_correlation_rejected_before_combination(velocity_variance, correlation) -> None:
    k = 2.0**-42
    first = np.diag([k, k, k, velocity_variance, 0.0, 0.0])
    first[0, 1] = first[1, 0] = correlation * k
    # The sum has a positive definite plane even though the first input is invalid.
    second = np.diag([2 * k, 2 * k, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        ConjunctionObject.from_mapping({
            "object_id": "A",
            "initial_state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
            "covariance_eci_km_at_tca": first.tolist(),
            "hard_body_radius_m": 1.0,
        })
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        project_combined_covariance(second, first, np.eye(3))


@pytest.mark.parametrize("correlation", [0.5, 1.0 - 2.0**-40, 1.0])
def test_valid_position_block_is_independent_of_velocity_scale(correlation) -> None:
    k = 2.0**-48
    first = np.diag([k, k, k, 0.0, 0.0, 0.0])
    first[0, 2] = first[2, 0] = correlation * k
    second = np.diag([k, k, k, 0.0, 0.0, 0.0])
    for variance in (0.0, 1.0, 2.0**32):
        first[5, 5] = variance
        result = project_combined_covariance(first, second, np.eye(3)[[2, 0, 1]])
        expected = [[2 * k, correlation * k], [correlation * k, 2 * k]]
        np.testing.assert_array_equal(result["encounter_plane_covariance_km2"], expected)


def test_cartesian_covariance_preserves_small_valid_variances() -> None:
    matrix = np.diag([1.0e-200] * 3 + [1.0e200] * 3)
    np.testing.assert_array_equal(validate_covariance(matrix, dimension=6), matrix)


def test_cartesian_covariance_checks_joint_modes_and_zero_variances() -> None:
    # Pairwise bounds alone miss a negative eigenvalue in this small block.
    matrix = np.diag([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    matrix[3:, 3:] = (1.75 * np.eye(3) - 0.75) * 1.0e-18
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        validate_covariance(matrix, dimension=6)
    matrix[3:, 3:] = 0.0
    matrix[0, 4] = matrix[4, 0] = 1.0e-20
    with pytest.raises(ConjunctionProbabilityError, match="positive semidefinite"):
        validate_covariance(matrix, dimension=6)
    matrix[4, 4] = 1.0e-40
    matrix[4, 0] = 0.0
    with pytest.raises(ConjunctionProbabilityError, match="symmetric"):
        validate_covariance(matrix, dimension=6)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e4])
@pytest.mark.parametrize("tilt", [0.0, 0.37])
def test_projection_withholds_unresolved_minor_variance(scale, tilt) -> None:
    c, s = math.cos(tilt), math.sin(tilt)
    basis = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    source = np.diag([1.0, 1.0e-14, 0.5, 1.0, 1.0, 1.0]) * scale
    with pytest.raises(ConjunctionProbabilityError, match="projection precision"):
        project_combined_covariance(source, np.zeros((6, 6)), basis)
    source[1, 1] = 1.0e-6 * scale
    plane = project_combined_covariance(source, np.zeros((6, 6)), basis)
    assert plane["sigma_minor_km"] == pytest.approx(math.sqrt(source[1, 1]))


def test_projection_checks_position_scale_even_for_isotropic_plane() -> None:
    source = np.diag([1.0e-12, 1.0e-12, 1.0, 0, 0, 0])
    with pytest.raises(ConjunctionProbabilityError, match="projection precision"):
        project_combined_covariance(source, np.zeros((6, 6)), np.eye(3))
    source[2, 2] = 1.0e-12
    source[3, 3] = 1.0e8
    plane = project_combined_covariance(source, np.zeros((6, 6)), np.eye(3))
    assert plane["sigma_minor_km"] == pytest.approx(1.0e-6)


def test_boundary_closest_approach_is_incomplete_and_withholds_pc() -> None:
    covariance = (np.eye(6) * 1.0e-4).tolist()
    primary = ConjunctionObject.from_mapping(
        {
            "object_id": "PRIMARY",
            "initial_state_eci_km_km_s": [7100.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            "covariance_eci_km_at_tca": covariance,
            "hard_body_radius_m": 5.0,
        }
    )
    secondary = ConjunctionObject.from_mapping(
        {
            "object_id": "SECONDARY",
            "initial_state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "covariance_eci_km_at_tca": covariance,
            "hard_body_radius_m": 5.0,
        }
    )
    primary_history = StateHistory.from_arrays(
        [0.0, 10.0],
        [[7100.0, 0.0, 0.0, -1.0, 0.0, 0.0], [7090.0, 0.0, 0.0, -1.0, 0.0, 0.0]],
    )
    secondary_history = StateHistory.from_arrays(
        [0.0, 10.0],
        [[7000.0, 0.0, 0.0, 0.0, 0.0, 0.0], [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )

    result = assess_histories(primary, secondary, primary_history, secondary_history)
    assert result["status"] == "incomplete_search_window"
    assert result["probability"] is None
    assert result["encounter_frame"] is None
    assert result["closest_approach"]["miss_distance_km"] == pytest.approx(90.0)
    assert result["closest_approach"]["relative_position_dot_velocity_km2_s"] == pytest.approx(-90.0)
    assert result["closest_approach"]["relative_range_rate_km_s"] == pytest.approx(-1.0)

    workflow = assess_conjunction(
        {
            "schema_version": "oel.conjunction_assessment_problem.v1",
            "name": "boundary_window",
            "duration_s": 20.0,
            "propagation": {"step_s": 10.0, "integrator": "rk4"},
            "primary": primary.to_dict(),
            "secondary": secondary.to_dict(),
            "avoidance_candidates": [],
        }
    )
    assert workflow["status"] == "incomplete_search_window"
    assert workflow["baseline"]["probability"] is None


def test_avoidance_candidate_is_targeted_repropagated_and_secondarily_rescreened() -> None:
    covariance = (np.eye(6) * 1.0e-4).tolist()
    common = {"covariance_eci_km_at_tca": covariance, "hard_body_radius_m": 5.0}
    problem = {
        "schema_version": "oel.conjunction_assessment_problem.v1",
        "name": "synthetic_crossing",
        "duration_s": 240.0,
        "propagation": {"step_s": 10.0, "integrator": "rk4"},
        "primary": {**common, "object_id": "PRIMARY", "initial_state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 7.546, 0.0]},
        "secondary": {
            **common,
            "object_id": "SECONDARY",
            "initial_state_eci_km_km_s": [7000.02, -1.0, 0.0, 0.0, 7.556, 0.0],
        },
        "screening_objects": [
            {**common, "object_id": "SCREEN-2", "initial_state_eci_km_km_s": [7000.5, -1.0, 0.0, 0.0, 7.556, 0.001]}
        ],
        "avoidance_candidates": [
            {
                "name": "radial_terminal_offset",
                "burn_time_s": 0.0,
                "frame": "ric",
                "burn_component": "r",
                "terminal_quantity": "position_x_km",
                "target_offset": 0.05,
                "tolerance": 1.0e-5,
                "initial_delta_v_m_s": 0.0,
                "perturbation_m_s": 1.0e-3,
                "max_abs_delta_v_m_s": 10.0,
            }
        ],
    }
    evidence = assess_conjunction(problem)
    candidate = evidence["avoidance_candidates"][0]
    assert evidence["baseline"]["closest_approach"]["miss_distance_km"] == pytest.approx(0.0199211, rel=1.0e-4)
    assert candidate["targeter"]["converged"] is True
    assert candidate["assessment_completed"] is True
    assert candidate["risk_disposition"] == "not_evaluated_no_acceptance_criteria"
    assert "accepted" not in candidate
    assert (
        candidate["assessment"]["closest_approach"]["miss_distance_km"]
        > evidence["baseline"]["closest_approach"]["miss_distance_km"]
    )
    assert len(candidate["secondary_rescreen"]) == 1
    assert candidate["authoritative_history_continuity"]["max_abs_state_difference"] < 1.0e-6

    rank_deficient = copy.deepcopy(problem)
    rank_deficient["avoidance_candidates"][0]["burn_component"] = "c"
    failed_candidate = assess_conjunction(rank_deficient)["avoidance_candidates"][0]
    assert failed_candidate["assessment_completed"] is False
    assert failed_candidate["disposition"] == "targeter_not_converged"
    assert failed_candidate["targeter"]["status"] == "rank_deficient"

    late = copy.deepcopy(problem)
    late["avoidance_candidates"][0]["burn_time_s"] = 150.0
    late_candidate = assess_conjunction(late)["avoidance_candidates"][0]
    assert late_candidate["assessment_completed"] is False
    assert late_candidate["disposition"] == "invalid_candidate"
    assert "must precede baseline TCA" in late_candidate["message"]

    adverse = copy.deepcopy(problem)
    adverse["screening_objects"] = []
    adverse["avoidance_candidates"][0]["target_offset"] = 0.02
    adverse_evidence = assess_conjunction(adverse)
    adverse_candidate = adverse_evidence["avoidance_candidates"][0]
    assert adverse_candidate["assessment_completed"] is True
    assert adverse_candidate["risk_disposition"] == "not_evaluated_no_acceptance_criteria"
    assert "accepted" not in adverse_candidate
    assert (
        adverse_candidate["assessment"]["closest_approach"]["miss_distance_km"]
        < adverse_evidence["baseline"]["closest_approach"]["miss_distance_km"]
    )


def test_initial_impulse_preserves_both_sides_of_state() -> None:
    initial = [7000.0, 0.0, 0.0, 0.0, 7.546, 0.0]
    history = propagate_history(
        initial, 10.0, PropagationSettings.from_mapping({"step_s": 10.0, "integrator": "rk4"}),
        burn_time_s=0.0, burn_frame="eci", delta_v_m_s=[100.0, 0.0, 0.0],
    )
    assert interpolate_history(history, 0.0, side="left") == pytest.approx(initial)
    assert interpolate_history(history, 0.0, side="right")[3] == pytest.approx(0.1)


@pytest.mark.parametrize("scale", [1.0, 1.0e-8])
def test_tca_stationary_roots_are_independent_of_distance_scale(scale: float) -> None:
    history = StateHistory.from_arrays([0.0, 1.0], scale * np.array([
        [1, 0, 0, -2, 0, 0], [-1, 0, 0, -2, 0, 0]
    ]))
    reference = StateHistory.from_arrays([0.0, 1.0], np.zeros((2, 6)))
    result = refine_time_of_closest_approach(history, reference, numeric_backend="python")
    assert result["time_s"] == pytest.approx(0.5)
    assert result["miss_distance_km"] == pytest.approx(0.0, abs=scale * 1e-14)


def test_tca_stationary_roots_do_not_overflow_for_finite_large_states() -> None:
    scale = 1.0e200
    history = StateHistory.from_arrays(
        [0.0, 1.0],
        scale * np.array([[1.0, 0.0, 0.0, -2.0, 0.0, 0.0], [-1.0, 0.0, 0.0, -2.0, 0.0, 0.0]]),
    )
    reference = StateHistory.from_arrays([0.0, 1.0], np.zeros((2, 6)))
    result = refine_time_of_closest_approach(history, reference, numeric_backend="python")
    assert result["time_s"] == pytest.approx(0.5)
    assert result["miss_distance_km"] == pytest.approx(0.0)
    assert result["relative_speed_km_s"] == pytest.approx(2.0e200)


@pytest.mark.parametrize("offset", [0.0, 1.0e-6])
def test_encounter_frame_handles_nearly_parallel_vectors(offset: float) -> None:
    geometry = encounter_frame([7000.0 + offset, 7000.0, 7000.0], [1.0, 1.0, 1.0])
    assert geometry["orthonormality_max_abs_error"] < 1e-14
    assert np.linalg.norm(geometry["plane_miss_km"]) == pytest.approx(offset * math.sqrt(2 / 3), abs=5e-12)


def test_encounter_frame_uses_stable_norms_for_finite_large_vectors() -> None:
    geometry = encounter_frame([1.0e308, 0.0, 0.0], [0.0, 1.0e308, 0.0])
    basis = np.asarray(geometry["basis_rows_eci"])
    assert np.all(np.isfinite(basis))
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1.0e-14)


def test_ric_basis_retains_physical_angular_momentum_threshold_for_mixed_scales() -> None:
    basis = ric_basis([7000.0, 0.0, 0.0, 0.0, 1.0e-9, 0.0])
    np.testing.assert_allclose(basis, np.eye(3), atol=1.0e-14)


def test_tca_preserves_zero_dot_product_when_component_products_overflow() -> None:
    state = [1.0e308, 1.0e308, 0.0, 1.0e308, -1.0e308, 0.0]
    primary = StateHistory.from_arrays([0.0, 1.0], [state, state])
    secondary = StateHistory.from_arrays([0.0, 1.0], np.zeros((2, 6)))
    result = refine_time_of_closest_approach(primary, secondary, numeric_backend="python")
    assert result["relative_position_dot_velocity_km2_s"] == pytest.approx(0.0)
    assert result["relative_range_rate_km_s"] == pytest.approx(0.0)


def test_tca_rejects_unrepresentable_dot_product() -> None:
    state = [1.0e308, 1.0e308, 0.0, 1.0, 1.0, 0.0]
    primary = StateHistory.from_arrays([0.0, 1.0], [state, state])
    secondary = StateHistory.from_arrays([0.0, 1.0], np.zeros((2, 6)))
    with pytest.raises(ConjunctionGeometryError, match="dot product is not representable"):
        refine_time_of_closest_approach(primary, secondary, numeric_backend="python")


def test_encounter_frame_rejects_unrepresentable_speed() -> None:
    with pytest.raises(ConjunctionGeometryError, match="norm is not representable"):
        encounter_frame([1.0, 0.0, 0.0], [1.3e308, 1.3e308, 0.0])


def test_projection_rejects_nonfinite_normal() -> None:
    basis = np.eye(3)
    basis[2, 2] = np.nan
    with pytest.raises(ConjunctionProbabilityError, match="orthonormal"):
        project_combined_covariance(np.eye(6), np.eye(6), basis)


def test_burn_just_after_sample_does_not_shift_orbit_before_its_epoch() -> None:
    settings = PropagationSettings.from_mapping({"step_s": 10.0, "integrator": "rk4"})
    burn_time = 10.0 + 5e-11
    history = propagate_history(
        [7000.0, 0.0, 0.0, 0.0, 7.546, 0.0], 30.0, settings,
        burn_time_s=burn_time, burn_frame="eci", delta_v_m_s=[100.0, 0.0, 0.0],
    )
    assert burn_time in history.times_s
    assert interpolate_history(history, 10.0, side="left") == pytest.approx(interpolate_history(history, 10.0))
    assert interpolate_history(history, burn_time)[3] - interpolate_history(history, burn_time, side="left")[3] == pytest.approx(0.1)


@pytest.mark.parametrize("time_s", [0.0, 5.0])
def test_propagate_history_honors_ric_and_rejects_unknown_impulse_frame(time_s):
    args = ([7000., 0., 0., 0., 0., 7.5], 10., PropagationSettings())
    burn = {"burn_time_s": time_s, "delta_v_m_s": [0., 1., 0.]}
    assert propagate_history(*args, burn_frame="RIC", **burn) == propagate_history(*args, burn_frame="ric", **burn)
    with pytest.raises(ConjunctionAssessmentError, match="burn_frame"):
        propagate_history(*args, burn_frame="LVLH", **burn)


def test_propagate_history_does_not_drop_an_unscheduled_impulse():
    with pytest.raises(ConjunctionAssessmentError, match="burn_time_s"):
        propagate_history([7000., 0., 0., 0., 0., 7.5], 10., PropagationSettings(), delta_v_m_s=[0., 1., 0.])


@pytest.mark.parametrize("time_s", ["Infinity", "NaN"])
def test_avoidance_rejects_nonfinite_burn_time_before_assessment(time_s):
    from sim.analysis.conjunction_workflow import AvoidanceCandidate

    with pytest.raises(ConjunctionAssessmentError, match="timing"):
        AvoidanceCandidate.from_mapping({"name": "burn", "burn_time_s": time_s})
