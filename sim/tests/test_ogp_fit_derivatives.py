"""End-to-end checks of the scaled, whitened OGP fit and shared Jacobian callback."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_accelerated
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.estimation import ogp_od as od
from sim.estimation.batch_least_squares import solve_batch_least_squares as solve
from sim.estimation.parameters import EstimatedParameter, ParameterSet


def parameters():
    return ParameterSet([EstimatedParameter("x", 0.0, scale=0.5, upper=1.0), EstimatedParameter("y", 0.0, scale=3.0)])


def test_native_callback_scales_and_whitens_permuted_prior_once():
    design = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, 4.0]])
    prior = np.array([[4.0, 0.6], [0.6, 1.0]])
    result = solve(
        parameters(),
        lambda x: design @ x - 1.0,
        jacobian_fn_native=lambda x: design,
        prior_covariance_native=prior,
        prior_mean_native=np.zeros(2),
        prior_parameter_names=["y", "x"],
    )
    prior_j = np.linalg.solve(np.linalg.cholesky(prior), np.eye(2)[::-1])
    np.testing.assert_allclose(result.jacobian, np.vstack([design, prior_j]) * [0.5, 3.0])
    for matrix in (design.T, design * np.nan):
        with pytest.raises(ValueError, match="Native data Jacobian"):
            solve(parameters(), lambda x: design @ x, jacobian_fn_native=lambda x, matrix=matrix: matrix)
    with pytest.raises(ValueError, match="numerical derivative"):
        solve(parameters(), lambda x: design @ x, jacobian_fn_native=lambda x: design, jacobian_scheme="central")


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
@pytest.mark.parametrize("fallback", [False, True])
def test_robust_callback_clipping_and_scratch_ownership(loss, fallback, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    design = np.tile(np.eye(2), (10, 1))
    scratch = design.copy()
    y = design @ [0.2, -0.15]
    y[-1] += 8.0
    opts = dict(robust_loss=loss, sigma_clip_threshold=4.0)
    reference = solve(parameters(), lambda x: design @ x - y, **opts)
    result = solve(parameters(), lambda x: design @ x - y, jacobian_fn_native=lambda x: scratch, **opts)
    assert result.success and result.rejected_indices == reference.rejected_indices == (19,)
    np.testing.assert_allclose(result.x_native, reference.x_native, atol=1e-7)
    np.testing.assert_array_equal(result.jacobian[-1], 0.0)
    np.testing.assert_array_equal(scratch, design)


@pytest.mark.parametrize("policy", ["conservative", "residual"])
def test_strong_prior_does_not_resolve_data_correlation(policy):
    design = np.array([[1.0, 1.0], [1.0, 1.001], [1.0, 0.999]])
    result = solve(
        parameters(),
        lambda x: design @ x,
        jacobian_fn_native=lambda x: design,
        covariance_scale_policy=policy,
        prior_mean_native=np.zeros(1),
        prior_parameter_names=["y"],
        prior_covariance_native=[[1.0e-12]],
    )
    obs = result.diagnostics["observability"]
    assert obs["data_rank"] == obs["augmented_rank"] == 2
    if policy == "conservative":
        assert abs(result.diagnostics["correlation_matrix"][0][1]) < 0.01
    assert abs(obs["data_correlation_matrix"][0][1]) > 0.9999
    assert not any(row["identifiable"] for row in obs["parameters"])
    assert obs["parameters"][1]["prior_dominated"]


@pytest.fixture
def controls():
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(getattr(native, "OGPObservationBatch", None), "residual_jacobian_bytes"):
        pytest.skip("Requires full OGP observation Jacobian binding")
    path = Path(__file__).resolve().parents[2] / "rust/oel-orbit/benchmarks/ogp_differential_v1.json"
    return {key: parse_tle_lines(*lines) for key, lines in json.loads(path.read_text())["controls"].items()}


def ordinary(p, times):
    result = ogp_propagate_teme_batch_accelerated([p], (times - p.epoch_jd_utc) * 1440.0, backend="rust")
    assert result.success.all()
    return np.hstack([result.position_teme_km[0], result.velocity_teme_km_s[0]])


def observations(p):
    times = p.epoch_jd_utc + np.arange(0.0, 76.0, 3.0) / 24.0
    pv = ordinary(p, times)
    sig = np.repeat([0.01, 1.0e-5], 3)
    covariance = np.outer(sig, sig) * 0.3 ** np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    return dict(
        template_elements=p,
        times_jd_utc=times,
        positions_teme_km=pv[:, :3],
        velocities_teme_km_s=pv[:, 3:],
        covariance_blocks=covariance,
        fit_until_jd_utc=times[-2],
    )


def column_errors(residual, solution):
    x = solution.x_scaled
    for direction, column in zip(np.eye(x.size), solution.jacobian.T):
        errors = []
        for step in np.logspace(-2, -7, 6):
            h = direction * step
            estimate = (8 * (residual(x + h) - residual(x - h)) - (residual(x + 2 * h) - residual(x - 2 * h))) / (
                12 * step
            )
            delta = estimate - column
            errors.append((np.linalg.norm(delta) / np.linalg.norm(column), np.max(np.abs(delta))))
        yield np.array(errors)


@pytest.mark.parametrize("case", ["leo", "retrograde", "vanguard"])
def test_whitened_fit_jacobian(controls, case, monkeypatch):
    p = replace(controls["leo"], inclination_deg=171.0) if case == "retrograde" else controls[case]
    opts = observations(p)
    factor = np.linalg.cholesky(opts["covariance_blocks"])
    opts["positions_teme_km"][5] += 8 * factor[:3, 0]
    opts["velocities_teme_km_s"][5] += 8 * factor[3:, 0]
    opts["positions_teme_km"][-1] += 100.0  # Held out.
    observed = np.hstack([opts["positions_teme_km"], opts["velocities_teme_km_s"]])[:-1]
    captured = []

    def capture(params, residual, **kwargs):
        solution = solve(params, residual, **kwargs)
        captured.append((params, solution))
        return solution

    monkeypatch.setattr(od, "solve_batch_least_squares", capture)
    report = od.fit_ogp_mean_elements_to_observations(
        **opts, estimate_bstar=True, bstar_prior_sigma=0.001, sigma_clip_threshold=4.0, jacobian_mode="analytic"
    )
    params, solution = captured[0]
    chart = report["parameterization"]["name"]
    audit = report["fit_derivatives"][0]
    assert audit["used"] == "analytic" and audit["data_rank"] == 7
    assert audit["fused_evaluations"] == audit["residual_calls"]
    assert audit["fit_samples"] == len(observed)
    assert solution.rejected_indices == (30,)
    assert solution.jacobian.shape == (6 * len(observed) + 1, 7)

    def residual(z):
        candidate = od._elements_from_parameters(
            p, params, params.to_native(z), parameterization=chart, active_epoch=False
        )
        error = ordinary(candidate, opts["times_jd_utc"][:-1]) - observed
        whitened = np.linalg.solve(factor, error.T).T.ravel()
        whitened[30] = 0.0
        return np.append(whitened, (candidate.bstar - p.bstar) / 0.001)

    for name, errors in zip(params.names, column_errors(residual, solution)):
        good = errors[:, 0] <= 1.0e-5
        assert np.any(good[1:] & good[:-1]), (name, errors)


def test_optional_gates_and_declared_numerical_fallback(controls):
    fit = od.fit_ogp_mean_elements_to_observations
    opts = observations(controls["leo"])
    short = dict(opts, fit_until_jd_utc=opts["times_jd_utc"][8])
    report = fit(**short, estimate_bstar=True, bstar_prior_sigma=0.001, jacobian_mode="analytic")
    assert not report["optional_parameter_decisions"]["bstar"]["preflight_accepted"]
    assert len(report["fit_derivatives"][0]["parameters"]) == 6
    epoch = dict(opts, estimate_epoch_offset=True, epoch_offset_prior_sigma_s=60.0)
    with pytest.raises(ValueError, match="same solve"):
        fit(**epoch, estimate_bstar=True, jacobian_mode="analytic")
    geo = dict(observations(controls["geo"]), estimate_bstar=True, bstar_prior_sigma=0.001)
    with pytest.raises(ValueError, match="epoch_derivative_unverified"):
        fit(**epoch, jacobian_mode="analytic")
    fallback = fit(**epoch, jacobian_mode="auto")["fit_derivatives"][0]
    assert fallback["fallback_reason"] == "epoch_derivative_unverified" and fallback["used"] == "finite_difference"
    native = pytest.importorskip("oel_rust_orbit")
    result = fit(**geo, jacobian_mode="auto")
    attempts = result["fit_derivatives"]
    if getattr(native, "OGP_DEEP_SPACE_DERIVATIVES", False):
        assert all(a["used"] == "analytic" for a in attempts)
        decision = result["optional_parameter_decisions"]["bstar"]
        assert not decision["estimated"]
        assert decision["data_only_sigma"] is None or decision["data_only_sigma"] > decision["allowed_span"]
        assert attempts[0]["prior_dominated_parameters"] == ["bstar"]
    else:
        assert attempts[0]["fallback_reason"] == "deep_space_derivative_unsupported"
        with pytest.raises(ValueError, match="deep_space_derivative_unsupported"):
            fit(**geo, jacobian_mode="analytic")
        assert attempts[0]["data_rank"] < attempts[0]["augmented_rank"]
    assert [len(a["parameters"]) for a in attempts] == [7, 6]
    assert attempts[1]["data_rank"] == 6


@pytest.mark.parametrize("inclination", [0.01, 179.99])
def test_near_singular_nonsingular_fit(controls, inclination):
    p = replace(controls["leo"], eccentricity=0.00005, inclination_deg=inclination)
    opts = observations(p)
    opts["template_elements"] = replace(p, mean_anomaly_deg=p.mean_anomaly_deg + 0.01)
    report = od.fit_ogp_mean_elements_to_observations(**opts, jacobian_mode="analytic")
    assert report["parameterization"]["nonsingular"]
    assert report["fit_derivatives"][0]["data_rank"] == 6
    np.testing.assert_allclose(
        report["estimated_elements"]["mean_anomaly_deg"], p.mean_anomaly_deg, atol=1.0e-5, rtol=0.0
    )


@pytest.mark.parametrize("change", [dict(eccentricity=0.0), dict(inclination_deg=0.0), dict(eccentricity=0.0001)])
def test_unresolved_analytic_estimate_withheld(controls, change):
    opts = observations(replace(controls["leo"], **change))
    with pytest.raises(ValueError, match="Undefined|undefined|derivative|Jacobian"):
        od.fit_ogp_mean_elements_to_observations(**opts, jacobian_mode="analytic")


def test_prior_influence_and_parameter_bounds():
    result = solve(
        parameters(),
        lambda x: x - [2.0, 1.0],
        jacobian_fn_native=lambda x: np.eye(2),
        prior_mean_native=np.zeros(1),
        prior_parameter_names=["y"],
        prior_covariance_native=[[1.0e-6]],
    )
    np.testing.assert_allclose(result.x_native, [1.0, 1.0 / 1000001.0], atol=1.0e-7)
    assert result.diagnostics["bound_activity"][0]["parameter"] == "x"
    y = result.diagnostics["observability"]["parameters"][1]
    assert y["identifiable"] and y["prior_dominated"]


def test_unavailable_binding_and_nonconvergence(controls):
    opts = observations(controls["leo"])
    fit = od.fit_ogp_mean_elements_to_observations
    reference = fit(**opts, propagation_backend="scalar_reference")
    assert "fit_derivatives" not in reference
    report = fit(**opts, propagation_backend="scalar_reference", jacobian_mode="auto")
    assert report["estimated_elements"] == reference["estimated_elements"]
    assert report["fit_derivatives"][0]["fallback_reason"] == "full_rust_observation_jacobian_unavailable"
    with pytest.raises(ValueError, match="unavailable"):
        fit(**opts, propagation_backend="scalar_reference", jacobian_mode="analytic")
    opts["template_elements"] = replace(controls["leo"], mean_anomaly_deg=52.0)
    with pytest.raises(ValueError, match="converged"):
        fit(**opts, jacobian_mode="analytic", max_nfev=1)


@pytest.mark.parametrize("case", ["geo", "gso", "molniya", "nonresonant"])
def test_deep_space_fits_and_holdouts(controls, case):
    if not getattr(pytest.importorskip("oel_rust_orbit"), "OGP_DEEP_SPACE_DERIVATIVES", False):
        pytest.skip("Requires native deep-space derivatives")
    p = {
        "geo": controls["geo"],
        "gso": replace(controls["geo"], inclination_deg=15.0, eccentricity=0.002),
        "molniya": controls["molniya"],
        "nonresonant": replace(controls["molniya"], mean_motion_rev_per_day=3.2, eccentricity=0.55),
    }[case]
    opts = observations(p)
    opts["template_elements"] = replace(p, mean_anomaly_deg=p.mean_anomaly_deg + 0.1)
    opts["positions_teme_km"][5, 0] += 0.1
    opts["sigma_clip_threshold"] = 4.0
    fit = od.fit_ogp_mean_elements_to_observations
    numerical = fit(**opts)
    result = fit(**opts, jacobian_mode="analytic")
    ev = result["fit_derivatives"][0]
    assert ev["used"] == "analytic" and ev["data_rank"] == 6 and ev["fused_evaluations"] > 0
    assert result["solver"]["diagnostics"]["robust_processing"]["rejected_residual_count"] > 0
    assert result["holdout_sample_count"] == 1
    t = opts["times_jd_utc"][-1:]
    actual = ordinary(od.TLEElements(**result["estimated_elements"]), t)
    expected = ordinary(od.TLEElements(**numerical["estimated_elements"]), t)
    assert np.linalg.norm((actual - expected) / np.repeat([0.01, 1.0e-5], 3)) < 0.1
