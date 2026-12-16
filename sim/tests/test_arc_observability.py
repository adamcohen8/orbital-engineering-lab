"""Synthetic checks for force-versus-nuisance information diagnostics."""

import numpy as np
import pytest

from sim.estimation.arc_observability import analyze_arc_observability, select_force_subset


def _design():
    t = np.linspace(-np.pi, np.pi, 96)
    nuisance = np.column_stack((np.ones_like(t), np.sin(t), np.cos(t)))
    physical = np.sin(3.0 * t)
    empirical = physical + 2.0e-3 * np.cos(5.0 * t)
    independent = np.cos(7.0 * t)
    return np.column_stack((nuisance, physical, empirical, independent))


def test_scaled_whitened_rank_and_force_degeneracy_are_explicit():
    names = ("bias", "state_x", "state_y", "drag_scale", "empirical_T", "srp_scale")
    design = _design()
    prior = np.diag([4.0, 4.0, 4.0, 1.0, 1.0, 1.0])
    report = analyze_arc_observability(
        design,
        names,
        measurement_covariance=np.linspace(0.5, 2.0, len(design)) ** 2,
        parameter_scales=[2.0, 3.0, 4.0, 0.5, 0.5, 0.25],
        nuisance_names=("bias", "state_x", "state_y"),
        force_names=("drag_scale", "empirical_T", "srp_scale"),
        prior_covariance=prior,
    )
    assert report.data_full_rank
    assert report.singular_values.size == len(names)
    assert report.condition_number is not None
    assert report.posterior_covariance is not None
    assert report.posterior_variance_reduction is not None
    assert report.posterior_std_reduction is not None
    assert np.all(report.posterior_variance_reduction > 0.0)
    assert np.all(report.posterior_std_reduction > 0.0)
    np.testing.assert_allclose(
        report.posterior_std_reduction,
        1.0 - np.sqrt(1.0 - report.posterior_variance_reduction),
    )
    metrics = {item.name: item for item in report.force_metrics}
    assert metrics["drag_scale"].maximum_abs_correlation > 0.99
    assert metrics["drag_scale"].separation_fraction < 0.01
    assert metrics["drag_scale"].rank_with_force > metrics["drag_scale"].rank_without_force
    assert metrics["empirical_T"].separation_fraction < 0.01
    assert metrics["srp_scale"].separation_fraction > 0.9
    assert metrics["srp_scale"].variance_reduction > 0.0


def test_force_subset_rejects_physical_empirical_degeneracy():
    report = analyze_arc_observability(
        _design(),
        ("bias", "state_x", "state_y", "drag_scale", "empirical_T", "srp_scale"),
        nuisance_names=("bias", "state_x", "state_y"),
        force_names=("drag_scale", "empirical_T", "srp_scale"),
        parameter_scales=[1.0] * 6,
    )
    subset = select_force_subset(report, minimum_separation=0.05, maximum_condition=1.0e5)
    assert subset["selected_force_names"][0] == "srp_scale"
    assert set(subset["selected_force_names"][1:]) in ({"drag_scale"}, {"empirical_T"})
    rejected = next(name for name in ("drag_scale", "empirical_T") if name in subset["rejected_force_names"])
    assert subset["rejected_force_names"][rejected] in {
        "insufficient_separation",
        "condition_limit",
    }
    assert subset["rank"] == 5
    assert subset["parameters"] == 5


def test_force_subset_preserves_separation_of_accepted_columns():
    # Three columns are jointly full rank, but the third would make one of
    # the accepted columns nearly dependent on the selected pair.
    design = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.08]])
    report = analyze_arc_observability(design, ("a", "b", "c"), force_names=("a", "b", "c"))
    subset = select_force_subset(report, minimum_separation=0.06)
    assert subset["selected_force_names"] == ["c", "a"]
    assert subset["rejected_force_names"] == {"b": "degrades_selected_separation"}


def test_full_measurement_covariance_is_whitened_and_native_prior_is_preserved():
    design = np.eye(3)
    measurement_covariance = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 9.0]])
    prior = np.diag([4.0, 9.0, 16.0])
    report = analyze_arc_observability(
        design,
        ("x", "y", "z"),
        measurement_covariance=measurement_covariance,
        parameter_scales=[2.0, 3.0, 4.0],
        prior_covariance=prior,
    )
    np.testing.assert_allclose(report.prior_covariance, prior)
    np.testing.assert_allclose(report.correlation, report.correlation.T, atol=1.0e-14)
    assert np.all(np.diag(report.posterior_covariance) < np.diag(prior))
    assert report.to_dict()["schema"] == "oel.arc_observability.v1"


def test_asymmetric_measurement_covariance_is_rejected_before_factorization():
    with pytest.raises(ValueError, match="symmetric"):
        analyze_arc_observability(
            [[1.0, 0.0], [0.0, 1.0]],
            ("x", "y"),
            measurement_covariance=[[1.0, 0.25], [0.0, 1.0]],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parameter_names": ("x",), "design": [[1.0, 2.0]]},
        {"parameter_names": ("x", "x"), "design": [[1.0, 2.0]]},
        {"parameter_names": ("x",), "design": [[1.0]], "parameter_scales": [0.0]},
        {"parameter_names": ("x",), "design": [[1.0]], "measurement_covariance": [0.0]},
    ],
)
def test_invalid_observability_inputs_fail_closed(kwargs):
    with pytest.raises(ValueError):
        analyze_arc_observability(**kwargs)


def test_rank_deficiency_keeps_data_covariance_unavailable():
    report = analyze_arc_observability(
        [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
        ("drag_scale", "empirical_T"),
        force_names=("drag_scale", "empirical_T"),
    )
    assert report.rank == 1
    assert not report.data_full_rank
    assert report.condition_number is None
    assert report.posterior_covariance is None
    assert report.posterior_variance_reduction is None
    assert report.posterior_std_reduction is None


def test_positive_semidefinite_prior_keeps_exact_parameter_fixed():
    report = analyze_arc_observability(
        [[1.0, 0.0], [0.0, 1.0]],
        ("state", "fixed_force"),
        prior_covariance=[[4.0, 0.0], [0.0, 0.0]],
    )
    np.testing.assert_allclose(report.prior_covariance, [[4.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(report.posterior_covariance, [[0.8, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(report.posterior_variance_reduction, [0.8, 0.0])
    np.testing.assert_allclose(report.posterior_std_reduction, [0.5527864, 0.0], rtol=1.0e-6)


def test_tiny_prior_variance_survives_prior_conditioning():
    prior = np.diag([1.0e-24, 4.0])
    report = analyze_arc_observability(
        np.zeros((3, 2)),
        ("weak_force", "state"),
        prior_covariance=prior,
    )
    np.testing.assert_allclose(report.posterior_covariance, prior, rtol=1.0e-12, atol=0.0)


def test_correlated_random_accelerations_marginalize_to_same_force_posterior():
    from sim.estimation.arc_calibration import calibrate_arc
    from sim.estimation.arc_process_noise import integrated_acceleration_covariance
    from sim.estimation.forecast_verification import joint_innovation_covariance_from_initial_partials

    # A physical column exactly aliases the sum of two along-track accelerations.
    blocks = integrated_acceleration_covariance([0, 5, 20], np.eye(3) * 1e-16, 10)
    q = blocks[:, :, 1, 1]
    b = np.array([[1, 0], [2, 0], [1, 1], [0, 1], [0, 2]], dtype=float)
    h = np.column_stack((np.ones(5), b.sum(axis=1), b * 1e9))
    prior = np.diag([1.0, 1.0, 0.0, 0.0])
    prior[2:, 2:] = q
    names = ("state", "drag", "a0", "a1")
    y = np.arange(5, dtype=float)
    fit = calibrate_arc(names, np.zeros(4), np.zeros(4), prior, y, np.zeros(5), h, sigma=0.1)
    noise = joint_innovation_covariance_from_initial_partials(q, h[:, 2:], np.eye(5) * 0.01)
    report = analyze_arc_observability(
        h[:, :2], names[:2], measurement_covariance=noise, prior_covariance=prior[:2, :2], force_names=("drag",)
    )
    assert report.data_full_rank and fit.data_rank == 3
    np.testing.assert_allclose(report.posterior_covariance, fit.covariance[:2, :2], atol=1e-12)
