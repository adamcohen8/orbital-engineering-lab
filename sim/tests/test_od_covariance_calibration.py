from copy import deepcopy

import numpy as np
import pytest

from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.covariance import covariance_from_jacobian
from sim.estimation.covariance_calibration import (
    apply_scale_profile,
    assess_covariance,
    fit_noise_profile,
    fit_scale_profile,
    innovation_diagnostics,
    noise_covariance,
)
from sim.estimation.orbit_od_covariance import consider_parameter_covariance, propagate_joint_covariance
from sim.estimation.parameters import EstimatedParameter, ParameterSet
from sim.estimation.residual_audit import build_residual_audit


def test_svd_preserves_weak_full_rank_direction_and_rejects_nullspace():
    p = covariance_from_jacobian(np.diag([1.0, 1e-8]), np.zeros(2), scale_policy="absolute")
    assert p[1, 1] == pytest.approx(1e16)
    with pytest.raises(ValueError, match="rank-deficient"):
        covariance_from_jacobian(np.ones((5, 2)), np.zeros(5))


def test_prior_regularization_never_masquerades_as_data_information():
    parameters = ParameterSet([EstimatedParameter("a", 0), EstimatedParameter("b", 0)])
    result = solve_batch_least_squares(
        parameters,
        lambda x: np.repeat(x.sum() - 2, 6),
        prior_mean_native=np.zeros(2),
        prior_covariance_native=np.eye(2),
        covariance_scale_policy="absolute",
    )
    assert result.covariance_native is not None
    assert result.data_covariance_native is None
    assert result.covariance_evidence["prior_information_included"]
    assert not result.covariance_evidence["empirically_calibrated"]


def test_degenerate_fit_has_no_finite_covariance():
    result = solve_batch_least_squares(
        ParameterSet([EstimatedParameter("a", 0), EstimatedParameter("b", 0)]), lambda x: np.repeat(x.sum() - 2, 6)
    )
    assert result.covariance_native is None
    assert result.covariance_evidence["status"] == "unavailable_rank_deficient"


def test_residual_scaled_covariance_requires_positive_data_degrees_of_freedom():
    parameters = ParameterSet([EstimatedParameter("a", 0), EstimatedParameter("b", 0)])
    target = np.array([1.0, 2.0])

    def residual(x):
        return x - target

    scaled = solve_batch_least_squares(parameters, residual, covariance_scale_policy="residual")
    absolute = solve_batch_least_squares(parameters, residual, covariance_scale_policy="absolute")

    assert scaled.success and absolute.success
    np.testing.assert_allclose(scaled.x_native, target)
    np.testing.assert_allclose(absolute.covariance_native, np.eye(2))
    assert scaled.covariance_native is None
    assert scaled.data_covariance_native is None
    assert scaled.covariance_evidence["status"] == "unavailable_insufficient_residual_dof"
    with pytest.raises(ValueError, match="positive residual degrees of freedom"):
        covariance_from_jacobian(np.eye(2), np.zeros(2), scale_policy="residual")


def test_underdetermined_fit_does_not_report_a_finite_condition_number():
    parameters = ParameterSet([EstimatedParameter("a", 0), EstimatedParameter("b", 0)])
    result = solve_batch_least_squares(parameters, lambda x: np.array([x[0] - 1.0]))
    observability = result.diagnostics["observability"]

    assert observability["data_rank"] == 1
    assert observability["data_condition_number"] is None
    assert observability["augmented_condition_number"] is None


def test_noise_multiplier_does_not_inflate_the_prior():
    # One data-sensitive direction with very large residual variance; the
    # independent prior-only direction retains variance 4, rather than 4*s².
    parameters = ParameterSet([EstimatedParameter("a", 0), EstimatedParameter("b", 0)])
    result = solve_batch_least_squares(
        parameters,
        lambda x: np.array([x[0] - 10, x[0] + 10, x[0]]),
        prior_parameter_names=["b"],
        prior_mean_native=np.array([0]),
        prior_covariance_native=np.array([[4.0]]),
    )
    assert result.covariance_native[1, 1] == pytest.approx(4.0)


@pytest.mark.parametrize("kind", ["bounds", "robust", "rejection"])
def test_non_gaussian_processing_is_explicitly_labeled(kind):
    p = ParameterSet([EstimatedParameter("a", 0, lower=-1, upper=1)])
    kwargs = (
        {"robust_loss": "huber"} if kind == "robust" else {"sigma_clip_threshold": 3} if kind == "rejection" else {}
    )
    target = np.r_[np.zeros(20), 100.0] if kind != "bounds" else np.repeat(10.0, 20)
    result = solve_batch_least_squares(p, lambda x: x - target, **kwargs)
    assert result.covariance_evidence["status"] != "formal_local_gaussian"


def test_joint_forecast_keeps_cross_terms_consider_response_and_process_noise():
    a = np.array([[2.0, 1.0], [1.0, 3.0], [4.0, -1.0]])
    b = np.array([[1.0], [2.0], [1.0]])
    nuisance = np.array([[0.3]])
    extra, cross = consider_parameter_covariance(a, b, nuisance)
    p = np.eye(2) + extra
    g = np.arange(12.0).reshape(6, 2) / 10
    h = np.arange(6.0).reshape(6, 1) / 10
    q = np.eye(6)[None] * 0.02
    result = propagate_joint_covariance(
        lambda x, c: (g @ x + h @ c)[None],
        parameter_values=[0, 0],
        parameter_covariance=p,
        parameter_steps=[0.01, 0.01],
        parameter_names=["x", "drag"],
        times_s=[10],
        consider_values=[0],
        consider_covariance=nuisance,
        consider_steps=[0.01],
        consider_names=["density"],
        parameter_consider_cross_covariance=cross,
        process_noise_covariances=q,
    )
    expected = g @ p @ g.T + h @ nuisance @ h.T + g @ cross @ h.T + h @ cross.T @ g.T + q[0]
    np.testing.assert_allclose(result["records"][0]["covariance_eci_km_km_s"], expected, atol=1e-13)
    assert not result["empirically_calibrated"]


def test_invalid_joint_consider_covariance_is_rejected():
    with pytest.raises(ValueError, match="positive semidefinite"):
        propagate_joint_covariance(
            lambda x, c: np.zeros((1, 6)),
            parameter_values=[0],
            parameter_covariance=np.eye(1),
            parameter_steps=[1],
            parameter_names=["x"],
            times_s=[1],
            consider_values=[0],
            consider_covariance=np.eye(1),
            consider_steps=[1],
            consider_names=["density"],
            parameter_consider_cross_covariance=np.array([[2.0]]),
        )


def _ensemble(seed=719, n=1000):
    return np.random.default_rng(seed).normal(size=(n, 3)), np.repeat(np.eye(3)[None], n, axis=0)


def test_coverage_accepts_nominal_and_detects_under_and_overconfidence_and_bias():
    e, p = _ensemble()
    ids = [f"qualification:{i}" for i in range(len(e))]
    assert assess_covariance(e, p, trial_ids=ids)["passed"]
    assert not assess_covariance(e, p / 4, trial_ids=ids)["passed"]
    assert not assess_covariance(e, p * 100, trial_ids=ids)["passed"]
    assert not assess_covariance(e + 1, p, trial_ids=ids)["checks"]["unbiased"]


def test_independent_reference_uncertainty_and_cross_covariance_are_accounted():
    e, p = _ensemble()
    ids = list(range(len(e)))
    report = assess_covariance(
        e * np.sqrt(1.5), p, reference_covariances=p, estimate_reference_cross_covariances=p * 0.25, trial_ids=ids
    )
    assert report["passed"]
    with pytest.raises(ValueError, match="positive semidefinite"):
        assess_covariance(e, p, reference_covariances=p, estimate_reference_cross_covariances=p * 2, trial_ids=ids)


def test_profiles_are_frozen_scoped_and_require_disjoint_units():
    e, p = _ensemble()
    profile = fit_scale_profile(e * 2, p, development_ids=range(len(e)), envelope={"regime": "GEO"})
    assert 3.8 < profile["scale"] < 4.2
    with pytest.raises(ValueError, match="development"):
        apply_scale_profile(profile, p, trial_ids=range(len(e)), envelope={"regime": "GEO"})
    with pytest.raises(ValueError, match="envelope"):
        apply_scale_profile(profile, p, trial_ids=range(1000, 2000), envelope={"regime": "LEO"})
    changed = deepcopy(profile)
    changed["scale"] = 8
    with pytest.raises(ValueError, match="checksum"):
        apply_scale_profile(changed, p, trial_ids=range(1000, 2000), envelope={"regime": "GEO"})
    with pytest.raises(ValueError, match="overlap"):
        assess_covariance(e, p, trial_ids=range(len(e)), development_ids=[0])


def test_correlated_noise_calibration_whitens_fresh_arcs():
    rng = np.random.default_rng(712)
    arcs = rng.normal(size=(100, 80, 1))
    for t in range(1, 80):
        arcs[:, t] = 0.7 * arcs[:, t - 1] + np.sqrt(1 - 0.7**2) * arcs[:, t]
    profile = fit_noise_profile(arcs[:40], development_ids=range(40), envelope={"station": "A", "cadence_s": 10})
    assert profile["rho"] == pytest.approx(0.7, abs=0.06)
    full = noise_covariance(profile, range(80), envelope=profile["envelope"], arc_id="fresh")
    white = np.stack([np.linalg.solve(np.linalg.cholesky(full), a.ravel()) for a in arcs[40:]])
    assert abs(np.corrcoef(white[:, :-1].ravel(), white[:, 1:].ravel())[0, 1]) < 0.08
    with pytest.raises(ValueError, match="disjoint"):
        noise_covariance(profile, range(80), envelope=profile["envelope"], arc_id=0)


def test_noise_covariance_uses_exact_signed_lags_independent_of_index_origin():
    profile = fit_noise_profile(
        np.random.default_rng(96).normal(size=(20, 8, 1)), development_ids=range(20), envelope={"test": 1}
    )

    def covariance(indices):
        return noise_covariance(profile, indices, envelope=profile["envelope"], arc_id="fresh")

    expected = covariance(range(2))
    assert expected[0, 1] == pytest.approx(profile["rho"] * profile["component_covariance"][0][0])
    for dtype in (np.uint32, np.uint64):
        np.testing.assert_array_equal(covariance(np.array([0, 1], dtype=dtype)), expected)
        maximum = int(np.iinfo(dtype).max)
        np.testing.assert_array_equal(covariance(np.array([maximum - 1, maximum], dtype=dtype)), expected)
        for pair in ([1, 0], [1, 1]):
            with pytest.raises(ValueError, match="strictly increasing"):
                covariance(np.array(pair, dtype=dtype))
    np.testing.assert_array_equal(covariance([2**63 - 1, 2**63]), expected)
    np.testing.assert_array_equal(covariance([-1.0, 0.0]), expected)
    np.testing.assert_array_equal(covariance(np.array([-128, 0], dtype=np.int8)), covariance([0, 128]))
    with pytest.raises(ValueError, match="span"):
        covariance(np.array([0, 2**63], dtype=np.uint64))
    with pytest.raises(ValueError, match="finite integers"):
        covariance([0.0, 1.5])


def test_negative_ar_correlation_keeps_odd_lag_sign_above_float_precision():
    from sim.estimation.covariance_calibration import _profile_sha

    profile = fit_noise_profile(
        np.random.default_rng(96).normal(size=(20, 8, 1)), development_ids=range(20), envelope={"test": 1}
    )
    # A near-unit stationary coefficient leaves a detectable correlation at this lag.
    profile["rho"] = float(np.nextafter(-1.0, 0.0))
    profile["sha256"] = _profile_sha(profile)
    indices = np.array([0, 2**53, 2**53 + 1], dtype=np.uint64)
    covariance = noise_covariance(profile, indices, envelope=profile["envelope"], arc_id="fresh")
    assert covariance[0, 1] > 0.0
    assert covariance[0, 2] == pytest.approx(covariance[0, 1] * profile["rho"])
    np.testing.assert_array_equal(covariance, covariance.T)


def _lag_reference(epochs, rho):
    # An exact finite design for the second moments, independent of the
    # diagnostic's centering and limits. No simulated filter is involved.
    members = 500
    x = np.random.default_rng(5941).normal(size=(members, epochs))
    q, _ = np.linalg.qr(x - x.mean(axis=0))
    covariance = rho ** np.abs(np.subtract.outer(np.arange(epochs), np.arange(epochs)))
    samples = np.sqrt(members) * q @ np.linalg.cholesky(covariance).T
    np.testing.assert_allclose(samples.T @ samples / members, covariance, atol=2e-14, rtol=0)
    return innovation_diagnostics(
        samples[..., None],
        np.ones((members, epochs, 1, 1)),
        trial_ids=range(members),
        alpha=0.001,
    )


@pytest.mark.parametrize("epochs", [3, 8, 11])
def test_short_white_arcs_have_nonzero_centered_lag_null(epochs):
    report = _lag_reference(epochs, 0.0)
    assert report["checks"]["innovation_whiteness"]
    assert report["pooled_lag1"][0] == pytest.approx(-1 / (epochs - 1), abs=1e-14)
    assert report["pooled_lag1_null"] == -1 / (epochs - 1)
    assert report["pooled_lag1_deviation"][0] == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("rho", [0.125, -0.125])
def test_short_colored_arcs_are_detected_in_both_directions(rho):
    report = _lag_reference(11, rho)
    if rho > 0:
        # Positive correlation cancels the centering bias and can look white.
        assert abs(report["pooled_lag1"][0]) < report["lag1_limit"]
    assert not report["checks"]["innovation_whiteness"]
    assert abs(report["pooled_lag1_deviation"][0]) > report["lag1_limit"]


def test_innovation_checks_detect_correlations_even_with_correct_terminal_nis():
    rng = np.random.default_rng(20)
    values = rng.normal(size=(300, 40, 1))
    for t in range(1, 40):
        values[:, t] = 0.8 * values[:, t - 1] + 0.6 * values[:, t]
    report = innovation_diagnostics(values, np.ones((300, 40, 1, 1)), trial_ids=range(300))
    assert not report["checks"]["innovation_whiteness"]


def test_innovation_whiteness_does_not_hide_one_colored_arc_in_pooled_summary():
    rng = np.random.default_rng(301)
    values = rng.normal(size=(100, 100, 1))
    innovations = rng.normal(size=100)
    values[0, 0, 0] = innovations[0]
    for index in range(1, 100):
        values[0, index, 0] = 0.95 * values[0, index - 1, 0] + np.sqrt(1.0 - 0.95**2) * innovations[index]

    report = innovation_diagnostics(
        values,
        np.broadcast_to(np.eye(1), (100, 100, 1, 1)),
        trial_ids=range(100),
        minimum_members=2,
    )

    # The pooled correlation is diluted by the 99 white arcs, but the
    # independent-member family gate must still expose the colored arc.
    assert report["pooled_lag1"][0] < report["lag1_limit"]
    assert report["per_member_lag1"][0][0] > report["per_member_lag1_limit"]
    assert not report["checks"]["innovation_whiteness"]


def test_residual_summary_surfaces_nonfinite_values_instead_of_dropping_them():
    audit = build_residual_audit(
        [
            {"whitened_residual": 1.0},
            {"whitened_residual": float("nan")},
            {"whitened_residual": 2.0},
        ]
    )

    overall = audit["overall"]
    assert overall["residual_count"] == 2
    assert overall["nonfinite_count"] == 1
    assert overall["whiteness_status"] == "nonfinite_values"
    assert overall["lag1_autocorrelation"] is None
    assert overall["durbin_watson"] is None


@pytest.mark.parametrize("constant_slice", [slice(None), slice(None, -1), slice(1, None)])
@pytest.mark.parametrize(("epochs", "dimension"), [(11, 6), (8, 1)])
def test_innovation_lag_detects_exact_constants_despite_roundoff(constant_slice, epochs, dimension):
    values = np.random.default_rng(312).normal(size=(500, epochs, dimension))
    # Summing repeated copies of 0.1 before dividing can shift the mean by one ulp.
    values[0, constant_slice, 0] = 0.1
    report = innovation_diagnostics(
        values,
        np.broadcast_to(np.eye(dimension), (500, epochs, dimension, dimension)),
        trial_ids=range(500),
        alpha=0.001,
    )
    assert report["per_member_lag1"][0][0] is None
    assert not report["checks"]["innovation_whiteness"]
    assert not report["passed"]
    import json

    json.dumps(report, allow_nan=False)


def test_innovation_whiteness_reports_degenerate_arc_as_json_null_and_fails():
    values = np.random.default_rng(302).normal(size=(2, 4, 1))
    values[0, :, 0] = 1.0
    report = innovation_diagnostics(
        values,
        np.broadcast_to(np.eye(1), (2, 4, 1, 1)),
        trial_ids=["constant", "random"],
        minimum_members=2,
    )

    assert report["per_member_lag1"][0][0] is None
    assert not report["checks"]["innovation_whiteness"]
    import json

    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("invalid_covariance", "message"),
    [
        ([[1.0, 4.0], [0.0, 1.0]], "innovation covariance must be symmetric"),
        ([[1.0, np.nan], [0.0, 1.0]], "innovation covariance must be a finite"),
        ([[1.0, 0.0], [0.0, 0.0]], "requires nonsingular covariance at each epoch"),
    ],
)
def test_innovation_diagnostics_rejects_invalid_nonterminal_covariance(invalid_covariance, message):
    values = np.random.default_rng(20).normal(size=(2, 4, 2))
    covariances = np.broadcast_to(np.eye(2), (2, 4, 2, 2)).copy()
    covariances[0, 0] = invalid_covariance

    with pytest.raises(ValueError, match=message):
        innovation_diagnostics(values, covariances, trial_ids=range(2), minimum_members=2)


def test_innovation_diagnostics_rejects_nonfinite_nonterminal_innovation():
    values = np.random.default_rng(20).normal(size=(2, 4, 2))
    values[0, 0, 0] = np.inf
    covariances = np.broadcast_to(np.eye(2), (2, 4, 2, 2))

    with pytest.raises(ValueError, match="innovations must be finite"):
        innovation_diagnostics(values, covariances, trial_ids=range(2), minimum_members=2)


@pytest.mark.parametrize(("use_process_noise", "max_nfev"), [(False, 24), (True, 24), (False, 1)])
def test_production_api_forecasts_joint_covariance_and_temporal_measurement_noise(tmp_path, use_process_noise, max_nfev):
    from sim.dynamics.orbit.accelerations import OrbitContext
    from sim.dynamics.orbit.propagator import OrbitPropagator
    from sim.estimation.orbit_determination import solve_dynamics_orbit_determination
    from sim.observations import ingest_observations

    times = np.arange(0, 601, 60.0)
    state = np.array([7000.0, 0, 0, 0, 7.546, 0])
    prop = OrbitPropagator(integrator="rk4", numeric_backend="rust")
    states = [state]
    for t in times[1:]:
        state = prop.propagate(state, 60, t - 60, np.zeros(3), {}, OrbitContext(mu_km3_s2=398600.4418, mass_kg=100.0))
        states.append(state)
    if max_nfev == 1:
        # Make the seed nonstationary while retaining full-rank observations.
        states[1] = states[1] + np.array([0.05, 0, 0, 0, 0, 0])
    packet = ingest_observations(
        object_id="s",
        observations=[
            {
                "time_s": t,
                "position_eci_km": x[:3].tolist(),
                "velocity_eci_km_s": x[3:].tolist(),
                "position_sigma_km": 0.005,
                "velocity_sigma_km_s": 0.000005,
            }
            for t, x in zip(times, states, strict=True)
        ],
    )
    covariance = np.kron(
        0.2 ** np.abs(np.arange(7)[:, None] - np.arange(7)[None]), np.diag([0.005**2] * 3 + [0.000005**2] * 3)
    )
    result = solve_dynamics_orbit_determination(
        packet,
        output_dir=tmp_path / "od",
        fit_duration_s=360,
        holdout_duration_s=240,
        dt_s=60,
        orbit_force_model={"orbit_substep_s": 1.0, "integrator": "rk4"},
        max_nfev=max_nfev,
        forecast_uncertainty=True,
        covariance_scale_policy="absolute",
        fit_observation_covariance=covariance,
        forecast_process_noise={"spectral_density": [1e-15 if use_process_noise else 0] * 3},
        forecast_consider={"names": ["position_bias_x_km"], "covariance": [[0.0001]], "steps": [0.001]},
    )
    forecast = result["forecast_uncertainty"]
    if max_nfev == 1:
        assert not result["solver"]["success"]
        evidence = result["solver"]["diagnostics"]["covariance"]
        assert evidence["status"] == "unconverged_local_approximation"
        assert forecast == {"status": "unavailable_solver_failure", "records": []}
        return
    assert forecast["parameter_cross_correlations_included"]
    assert forecast["consider_names"] == ["position_bias_x_km"]
    if use_process_noise:
        assert forecast["process_noise_policy"]["transport"] == "ONP_finite_difference_state_transition"
        assert forecast["process_noise_policy"]["start_time_s"] == 360
    assert len(forecast["records"]) == len(times)
    assert forecast["formal_covariance_policy"]["scale_policy"] == "absolute"
    assert result["estimation_policy"]["fit_temporal_covariance_supplied"]
    fit_audit = next(row for row in result["residual_audit"]["by_partition"] if row["partition"] == "fit")
    fit_rows = np.array([row["standardized_residual"] for row in result["solver"]["decision_records"]])
    assert fit_audit["residual_count"] == fit_rows.size == 42
    assert fit_audit["rms"] == pytest.approx(np.sqrt(np.mean(fit_rows**2)), rel=1e-10, abs=1e-14)
    assert np.linalg.eigvalsh(forecast["records"][-1]["covariance_eci_km_km_s"])[0] > 0


def test_passive_calendar_preserves_irregular_boundaries_and_refuses_external_inputs(tmp_path):
    from sim.api import SimulationSession
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.estimation.orbit_od_solver import _onp_capture_native_step_schedule
    from sim.ingestion import build_basic_propagation_scenario, ingest_state_vector

    packet = ingest_state_vector(
        object_id="target", role="target", position=[7000.0, 0.0, 0.0],
        velocity=[0.0, (EARTH_MU_KM3_S2 / 7000.0) ** 0.5, 0.0],
    )
    artifact = build_basic_propagation_scenario(
        packet, scenario_name="passive_calendar", output_dir=tmp_path / "artifact",
        duration_s=4.9, dt_s=0.7, dynamics_model="two_body", j2=False,
    )
    s = SimulationSession.from_config(artifact, history_mode="dynamic")
    s.reset()
    runtime = s._engine.agents["target"].flight_software_runtime
    before = runtime.stack.snapshot()
    boundaries = runtime.passive_prediction_boundaries_ns(start_time_ns=0, end_time_ns=4_005_000_000)
    assert boundaries[-1] == 4_005_000_000
    assert runtime.stack.snapshot() == before
    runtime.add_input_publisher(lambda *a, **k: ())
    assert runtime.passive_prediction_boundaries_ns(start_time_ns=0, end_time_ns=4_005_000_000) is None
    metadata = {}
    _onp_capture_native_step_schedule(
        artifact,
        object_id="target",
        epochs_s=[0, 0.23, 1.01, 4.005],
        fallback_step_s=0.1,
        metadata=metadata,
        allow_passive_calendar=True,
    )
    assert metadata["calendar_only"]


def test_process_noise_selection_penalizes_both_under_and_overdispersion():
    from sim.estimation.covariance_calibration import fit_process_noise_profile, process_noise_from_profile

    errors = np.random.default_rng(812).normal(size=(500, 3))

    def evaluate(policy):
        return errors, np.repeat(np.eye(3)[None] * policy.spectral_density[0], len(errors), axis=0)

    profile = fit_process_noise_profile(
        evaluate,
        [{"spectral_density": (x, x, x)} for x in (0.01, 1, 100)],
        development_ids=range(500),
        envelope={"regime": "test"},
    )
    assert profile["process_noise"]["spectral_density"] == [1, 1, 1]
    assert process_noise_from_profile(profile, trial_ids=["new"], envelope={"regime": "test"}).spectral_density == (
        1,
        1,
        1,
    )


@pytest.mark.parametrize("dimension", [1, 2, 6])
def test_innovation_stack_matches_ordered_scalar_checks(monkeypatch, dimension):
    import json

    from sim.estimation import covariance_calibration as calibration

    rng = np.random.default_rng(1051)
    values = rng.normal(size=(12, 17, dimension))
    factors = rng.normal(size=(12, 17, dimension, dimension))
    scales = np.geomspace(1e-5, 1e2, dimension)
    covariances = (factors @ factors.swapaxes(-1, -2) + np.eye(dimension)) * scales[:, None] * scales
    covariances = covariances[:, ::-1]
    assert calibration._valid_positive_stack(covariances[:, :-1], "innovation covariance")
    actual = innovation_diagnostics(values, covariances, trial_ids=range(12))
    monkeypatch.setattr(calibration, "_valid_positive_stack", lambda blocks, name: False)
    expected = innovation_diagnostics(values, covariances, trial_ids=range(12))
    assert json.dumps(actual, allow_nan=False) == json.dumps(expected, allow_nan=False)


def test_innovation_stack_preserves_first_error_across_members():
    values = np.ones((12, 7, 2))
    covariances = np.broadcast_to(np.eye(2), (12, 7, 2, 2)).copy()
    covariances[4, 3] = [[1e12, 2], [2, 1e-12]]
    with pytest.raises(ValueError, match="innovation covariance must be symmetric positive semidefinite"):
        innovation_diagnostics(values, covariances, trial_ids=range(12))
    covariances[5, 0] = [[1, 0], [0, np.nan]]
    with pytest.raises(ValueError, match="innovation covariance must be symmetric positive semidefinite"):
        innovation_diagnostics(values, covariances, trial_ids=range(12))
    # Terminal assessment comes first, with each member checked and factored in order.
    covariances[2, -1] = np.ones((2, 2))
    covariances[3, -1] = [[1, 2], [2, 1]]
    with pytest.raises(ValueError, match="calibration requires nonsingular covariance"):
        innovation_diagnostics(values, covariances, trial_ids=range(12))


@pytest.mark.parametrize("loss,clip", [("linear", None), ("soft_l1", None), ("linear", 4.0)])
def test_absolute_fit_without_prior_reuses_only_identical_decompositions(loss, clip):
    import pickle

    params = ParameterSet([EstimatedParameter("x", 0.5, 0.25), EstimatedParameter("y", 0.2, 1.5)])
    times = np.linspace(0, 1, 30)
    observed = np.exp(0.4 * times) + 0.7
    observed[-1] += 15.0

    def fit():
        calls = []

        def residual(x):
            calls.append(x.tobytes())
            return np.exp(x[0] * times) + x[1] - observed

        result = solve_batch_least_squares(
            params, residual, covariance_scale_policy="absolute",
            sigma_clip_threshold=clip, robust_loss=loss, jacobian_step_native=[1e-5, 1e-5],
        )
        return result, calls

    # Asking for explicit underflow reporting retains independent evaluations.
    with np.errstate(under="raise"):
        reference = fit()
    with np.errstate(under="ignore"):
        result, calls = fit()
    assert pickle.dumps((result, calls), protocol=5) == pickle.dumps(reference, protocol=5)
    assert result.success and bool(result.rejected_indices) == bool(clip)
    assert not np.shares_memory(result.covariance_native, result.data_covariance_native)
    metrics = result.diagnostics["observability"]
    assert metrics["augmented_singular_values"] is not metrics["data_singular_values"]
    assert metrics["data_condition_number"] is not metrics["augmented_condition_number"]
    assert all(a is not b for a, b in zip(
        metrics["data_singular_values"], metrics["augmented_singular_values"], strict=True
    ))


def _absolute_batch_fit():
    params = ParameterSet([EstimatedParameter("x", 0.0), EstimatedParameter("y", 0.0)])
    design = np.array([[1., 2.], [3., 0.], [0., 1.], [2., -1.]])
    return solve_batch_least_squares(
        params, lambda x: design @ x - 1.0, jacobian_fn_native=lambda _: design,
        covariance_scale_policy="absolute",
    )


@pytest.mark.parametrize("target", ["covariance_from_jacobian", "_svd_diagnostics"])
def test_absolute_batch_retains_replaced_callbacks(monkeypatch, target):
    from sim.estimation import batch_least_squares as batch

    original = getattr(batch, target)
    calls = []

    def callback(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError("second evaluation")
        return original(*args, **kwargs)

    monkeypatch.setattr(batch, target, callback)
    with pytest.raises(RuntimeError, match="second evaluation"):
        _absolute_batch_fit()


@pytest.mark.parametrize("mode", ["warn", "raise"])
def test_absolute_batch_preserves_second_svd_signals(monkeypatch, mode):
    original = np.linalg.svd
    calls = []

    def svd(*args, **kwargs):
        if kwargs.get("compute_uv") is False:
            calls.append(args)
            if len(calls) == 2:
                np.divide(1.0, 0.0)
        return original(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", svd)
    with np.errstate(divide=mode):
        if mode == "warn":
            with pytest.warns(RuntimeWarning, match="divide by zero"):
                _absolute_batch_fit()
        else:
            with pytest.raises(FloatingPointError, match="divide by zero"):
                _absolute_batch_fit()


def test_absolute_batch_repeats_both_evaluations_for_nonstandard_reporting():
    import cProfile

    from sim.estimation import batch_least_squares as batch

    for mode, expected in [("warn", 1), ("raise", 2)]:
        profiler = cProfile.Profile()
        with np.errstate(divide=mode, over="warn", invalid="warn", under="ignore"):
            profiler.runcall(_absolute_batch_fit)
        counts = {entry.code: entry.callcount for entry in profiler.getstats()}
        assert counts[batch._svd_diagnostics.__code__] == expected
        assert counts[batch.covariance_from_jacobian.__code__] == expected
