from dataclasses import replace

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.force_models import AU_KM, DetailedSurfaceForceModel, SurfaceFacet
from sim.dynamics.planetary.orbit_forces import AtmosphericProfiles, OrbitForces, SolidBodyTide
from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.derivative_checks import check_central_steps, compare_design_matrices
from sim.estimation.od_dynamics import PlanetaryONP
from sim.estimation.parameters import EstimatedParameter, ParameterSet
from sim.estimation.planetary_arc import ArcParameters, fit_planetary_arc, propagate_arc
from sim.tests.test_planetary_onp import scenario


def test_profiles_log_interpolation_and_coverage():
    profile = AtmosphericProfiles([0, 2], [100, 200], [[1.0, 0.01], [4.0, 0.04]], 3000.0, "synthetic")
    assert profile(1, [3150.0, 0, 0]) == pytest.approx(0.2)
    for t, r in [(-1, 3150), (0, 3250)]:
        with pytest.raises(ValueError):
            profile(t, [r, 0, 0])
    with pytest.raises(ValueError):
        replace(profile, density_kg_m3=np.zeros((2, 2)))


def test_solid_response_gradient_and_distance_scaling():
    tide = SolidBodyTide("test", 1.0e8, 3000.0, 0.2, lambda t: np.array([1.0e5, 0.0, 0.0]))
    r = np.array([4100.0, 200.0, -300.0])

    def potential(r):
        d = np.linalg.norm(r)
        return 0.2 * 1.0e8 * 3000.0**5 / (1.0e5 * d) ** 3 * (3 * (r[0] / d) ** 2 - 1) / 2

    h = np.eye(3) * 0.01
    expected = [(potential(r + v) - potential(r - v)) / 0.02 for v in h]
    np.testing.assert_allclose(tide.acceleration(0, r), expected, rtol=1e-8)
    assert tide.acceleration(0, [4000.0, 0, 0])[0] < 0
    with pytest.raises(ValueError):
        tide.acceleration(0, [1, 0, 0])


def test_optical_momentum_and_lift():
    n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    facet = SurfaceFacet(n, 2.0, optical_fractions=(1.0, 0.0), lift_coefficient=0.1)
    model = DetailedSurfaceForceModel(
        100.0, (facet,), density_kg_m3=1.0e-12, sun_position_at=lambda t: [AU_KM + 4000.0, 0, 0]
    )
    terms = model.evaluate(0, np.array([4000.0, 0, 0, 2.0, 0, 0]))
    assert terms["articulated_srp"][0] < 0
    assert terms["articulated_srp"][0] == pytest.approx(terms["articulated_srp"][1], abs=1.0e-22)
    assert terms["articulated_lift"][0] == pytest.approx(0.0)
    assert terms["articulated_lift"][1] < 0
    with pytest.raises(ValueError):
        replace(facet, optical_fractions=(0.8, 0.3))


def test_symmetric_stencils_and_weak_direction():
    check = check_central_steps(lambda v: np.array([v[0] ** 3]), [1], [0.001])
    assert check.stable and check.jacobian[0, 0] == pytest.approx(3.0)
    a = np.array([[1.0, 1.0], [0.0, 1.0e-5]])
    assert not compare_design_matrices(a, a * np.array([[1, 1], [1, 2]])).stable
    params = ParameterSet([EstimatedParameter("x", 0.0)])
    result = solve_batch_least_squares(
        params,
        lambda v: np.array([v[0] - 1]),
        jacobian_step_native=[0.1],
        jacobian_scheme="central",
        derivative_tolerance=0.01,
    )
    assert result.diagnostics["derivative_check"]["stable"]
    with pytest.raises(ValueError, match="Unstable"):
        solve_batch_least_squares(
            params, lambda v: v**3, jacobian_step_native=[0.1], jacobian_scheme="central", derivative_tolerance=0.01
        )


def make_layout():
    surface = DetailedSurfaceForceModel(100.0, (SurfaceFacet((0, 1, 0), 5.0),), density_kg_m3=1.0e-10)
    forces = OrbitForces(
        surface=surface,
        scales=(("articulated_drag", 1.0),),
        boundaries=(0.0, 90.0, 180.0),
        period_s=90.0,
        coefficients=np.zeros((2, 3, 3)),
    )
    return ArcParameters(forces, ("articulated_drag",), (("N", "constant"),))


def test_empirical_interval_forecast_and_component_order():
    layout = make_layout()
    v = layout.initial([4000.0, 0, 0, 0, 3.0, 0])
    v[-2:] = [2.0, -3.0]
    f = layout.at(v)
    assert f.evaluate(89.0, v[:6])["empirical_rtn"][2] == pytest.approx(0.002)
    assert f.evaluate(90.0, v[:6])["empirical_rtn"][2] == pytest.approx(-0.003)
    assert f.evaluate(180.0, v[:6])["empirical_rtn"][2] == 0.0
    assert replace(f, forecast="continue_last").evaluate(240.0, v[:6])["empirical_rtn"][2] == pytest.approx(-0.003)
    with pytest.raises(ValueError):
        replace(f, boundaries=(0.0, 0.0, 120.0))


def test_joint_onp_batch_recovers_forces_and_transports_cross_covariance():
    cfg = scenario_config_from_dict(scenario(duration=240.0))
    layout = make_layout()
    x = np.array([4000.0, 0, 0, 0, 3.0, 0])
    truth = layout.initial(x)
    truth[6:] = [1.2, 2.0e-5, -3.0e-5]

    def propagate(active, v):
        model = PlanetaryONP(cfg, "probe", detailed_forces=active.forces)
        return propagate_arc(model, active, v, np.arange(0.0, 241.0, 20.0), variational_step_s=10.0)

    def observe(h):
        keep = h.times_s <= 180.0
        return h.states[keep, :3].ravel(), h.sensitivities[keep, :3].reshape(-1, len(h.names))

    ref = propagate(replace(layout, forces=layout.at(truth)), truth)
    data, _ = observe(ref)
    result = fit_planetary_arc(
        layout,
        x + [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1] * 3 + [1e-3] * 3 + [1.0, 0.001, 0.001],
        data,
        1.0e-8,
        propagate,
        observe,
    )
    assert result.data_rank == len(truth)
    np.testing.assert_allclose(result.values[6:], truth[6:], rtol=1e-3)
    np.testing.assert_allclose(result.history.states[-1], ref.states[-1], rtol=0, atol=1e-7)
    p = result.history.covariance_at(240.0, result.covariance)
    H = result.history.sensitivities[-1]
    np.testing.assert_allclose(p, H @ result.covariance @ H.T, rtol=1e-8, atol=1e-26)
    with pytest.raises(ValueError):
        result.history.covariance_at(241.0, result.covariance)


def test_holdout_uses_count_edges_and_joint_fit_epoch_covariance():
    from sim.estimation.planetary_arc import ArcFit, issue_held_counts

    fit = ArcFit(np.zeros(7), None, np.eye(7), np.zeros(2), (), True, 7, 1.0)
    args = dict(
        fit=fit,
        training_stops_s={"a": 100, "b": 100},
        forecast_starts_s={"c": 120, "d": 120},
        cutoff_s=100,
        guard_s=20,
        predicted=[1, 2],
        prediction_partials=np.ones((2, 7)),
        measurement_covariance=np.eye(2),
    )
    issued = issue_held_counts(**args)
    assert issued.covariance[0, 1] == 7
    score = issued.score({"d": 3, "c": 2}, arc_id="arc")
    assert score["joint_nis"] == pytest.approx(2 / 15)
    with pytest.raises(ValueError):
        issued.score({"c": 1}, arc_id="arc")
    for bad in (dict(guard_s=21), dict(training_stops_s={"a": 100, "d": 100}), dict(cutoff_s=99)):
        with pytest.raises(ValueError):
            issue_held_counts(**{**args, **bad})


def test_mars_provider_observes_rotated_position_and_absolute_time():
    from sim.dynamics.planetary.orbit_forces import MarsThermosphere

    def density(h, lon, lat, epoch):
        np.testing.assert_allclose([h, lon, lat, epoch], [250000.0, np.pi / 2, 0.0, 1.0e8 + 50.0])
        return 1.0e-13

    a = MarsThermosphere(density, lambda t: [[0, -1, 0], [1, 0, 0], [0, 0, 1]], lambda t: t + 1.0e8, 3396.19, "test")
    assert a(50.0, [3646.19, 0.0, 0.0]) == 1.0e-13
    with pytest.raises(ValueError):
        replace(a, density=lambda *args: -1)(50.0, [3646.19, 0, 0])


def test_covariance_change_can_exceed_column_and_inverse_tolerance():
    check = compare_design_matrices(np.eye(2), np.diag([1.0, 1.008]))
    assert check.column_change.max() < 0.01 and check.inverse_change < 0.01
    assert check.covariance_change > 0.01
    assert not check.stable
    singular = compare_design_matrices(np.ones((3, 2)), np.ones((3, 2)))
    assert singular.covariance_change is None and singular.ranks == (1, 1)
