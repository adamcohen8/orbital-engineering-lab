"""Public, small deterministic comparisons to the standalone propagators."""

from dataclasses import replace

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import propagate_cr3bp_state
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.dynamics.planetary.runtime import create_runtime
from sim.estimation import (
    CartesianEstimate,
    CircularEarthMoon,
    EarthONP,
    ODLayout,
    PlanetaryONP,
    filter_cartesian,
    fit_cartesian,
)
from sim.estimation.sequential_od import SequentialProcessNoise
from sim.tests.test_planetary_onp import scenario, scenario_config_from_dict

UTC = "2015-01-01T00:00:00Z"
P = np.diag([0.01] * 3 + [1e-8] * 3)
EARTH = np.array([7000.0, 50.0, 20.0, -0.3, 7.5, 0.0])


@pytest.fixture(params=["earth", "mars", "sun", "moon", "earth_moon"])
def example(request):
    body = request.param
    if body == "earth":
        m = EarthONP(UTC, 120, step_s=60)
        prop = OrbitPropagator(model="two_body", numeric_backend="python", integrator="rk4")

        def standalone(x, t):
            return prop.propagate(x_eci=x, dt_s=t, t_s=0.0, command_accel_eci_km_s2=np.zeros(3), env={}, ctx=m.context)

        return m, EARTH, standalone, dict(axes="GCRF")
    if body == "earth_moon":
        m = CircularEarthMoon(120, phase_rad=0.3)

        def standalone(x, t):
            return propagate_cr3bp_state(x, t, 0.0, integrator="dopri5", adaptive_atol=1e-13, adaptive_rtol=1e-13)

        return m, np.array([320000.0, 100.0, 60000.0, 0.0, 0.27, 0.0]), standalone, dict(axes="inertial", origin="p1")
    x = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2] if body == "mars" else [1.5e8, 5e6, 400.0, -1.0, 29.0, 0.1])
    if body == "moon":
        x = np.array([1820.0, 15.0, 5.0, 0.01, -0.1, 1.63])
    raw = scenario(body, state=dict(position_inertial_km=x[:3].tolist(), velocity_inertial_km_s=x[3:].tolist()))
    cfg = scenario_config_from_dict(raw)
    m = PlanetaryONP(cfg, "probe")
    prop = create_runtime("probe", cfg.objects["probe"], cfg).dynamics.orbit_propagator
    return m, x, lambda x, t: prop.propagate(x, t, 0.0), dict(axes=prop.plan.environment.gravity_frame.frame_id)


def test_standalone_and_perturbed_state(example):
    m, x, engine, other = example
    step = m.transition(x, 0.0, 60.0)
    assert m.metadata()["valid_elapsed_s"] == [0.0, 120.0]
    initial = CartesianEstimate(m.frame(0), x, P)
    arc = m.arc(initial, [15, 60])
    assert arc[-1].start == initial.frame
    a, b = m.frame(0, **other), m.frame(60, **other)
    converted = m.transform_transition(arc[-1], a, b)
    propagated = m.convert(CartesianEstimate(step.end, step.state, step.stm @ P @ step.stm.T), b)
    np.testing.assert_allclose(converted.state, propagated.state)
    joint = converted.stm @ m.convert(initial, a).covariance @ converted.stm.T
    np.testing.assert_allclose(joint, propagated.covariance, atol=1e-14)
    with pytest.raises(ValueError):
        m.transform_transition(arc[0], a, b)
    np.testing.assert_allclose(step.state, engine(x, 60.0), rtol=0, atol=2e-9)
    for h in (0.2, 0.1):
        direction = np.array([1, -0.4, 0.7, 0.002, -0.002, 0.001])
        independent = (engine(x + h * direction, 60.0) - engine(x - h * direction, 60.0)) / (2 * h)
        np.testing.assert_allclose(step.stm @ direction, independent, rtol=0, atol=7e-6)
    row = CartesianEstimate(step.end, step.state, P)
    transformed = m.convert(row, m.frame(60.0, **other))
    restored = m.native(transformed)
    np.testing.assert_allclose(restored.state, row.state, rtol=0, atol=5e-8)
    np.testing.assert_allclose(restored.covariance, P, rtol=1e-12, atol=1e-17)
    assert restored.to_dict()["frame"]["origin"] == m.origin
    with pytest.raises(ValueError):
        m.convert(row, m.frame(61.0))
    for field in ("epoch", "origin", "axes", "time_scale", "provenance"):
        with pytest.raises(ValueError):
            m.native(replace(row, frame=replace(row.frame, **{field: "ECI"})))
    with pytest.raises(ValueError):
        m.propagate(x, 0.0, 121.0)
    with pytest.raises(ValueError):
        m.transition(x, 0.0, 60.0, parameters={"bogus": 1.0})


@pytest.mark.parametrize("method", ["batch", "ekf", "ukf"])
def test_fit_in_two_frames(example, method):
    m, x, engine, other = example
    initial = CartesianEstimate(m.frame(0), x + np.sqrt(P.diagonal()), P)
    rows = [CartesianEstimate(m.frame(t), engine(x, t), P / 100) for t in (15.0, 30.0, 60.0)]

    def solve(prior, data):
        if method == "batch":
            result, evidence = fit_cartesian(m, prior, data)
            assert evidence.cost < evidence.initial_cost
            return result
        history = filter_cartesian(m, prior, data, estimator=method)
        assert len(history.filtered) == 4 and len(history.innovations) == 3
        np.testing.assert_array_equal(history.filtered[-1].state, history.smoothed[-1].state)
        return history.smoothed[0]

    def transform(row):
        return m.convert(row, m.frame(row.frame.elapsed_s, **other))

    native = solve(initial, rows)
    converted = solve(transform(initial), list(map(transform, rows)))
    np.testing.assert_allclose(native.state, x, rtol=0, atol=6e-4)
    np.testing.assert_allclose(converted.state, native.state, rtol=0, atol=3e-7)
    np.testing.assert_allclose(converted.covariance, native.covariance, rtol=1e-4, atol=2e-10)
    assert np.all(np.diag(native.covariance) < P.diagonal())


def test_joint_consider_parameter_and_process_noise():
    model = EarthONP(UTC, 120)
    layout = ODLayout(("a", "b"), ("mu_km3_s2", "clock"))
    rows = {
        name: model.transition(EARTH, 0, 60, parameters={"mu_km3_s2": step})
        for name, step in zip(layout.spacecraft, (1.0, 0.1))
    }
    np.testing.assert_allclose(rows["a"].partials["mu_km3_s2"], rows["b"].partials["mu_km3_s2"], atol=2e-11)
    phi = layout.transition(rows)
    assert phi.shape == (14, 14) and phi[0, 12] != 0 and phi[-1, -1] == 1
    prior = np.eye(14)
    prior[0, 6] = prior[6, 0] = 0.98
    prior[3, 13] = prior[13, 3] = 0.8
    q = np.eye(14) * 0.01
    forecast = layout.predict_covariance(rows, prior, q)
    rng = np.random.default_rng(901)
    samples = rng.multivariate_normal(np.zeros(14), prior, 40000) @ phi.T + rng.normal(0, 0.1, (40000, 14))
    scale = np.sqrt(forecast.diagonal())
    assert np.max(abs(np.cov(samples.T) - forecast) / np.outer(scale, scale)) < 0.035
    with pytest.raises(ValueError):
        ODLayout(("a",), ("a",))
    initial = model.from_legacy_eci(EARTH, P, 0, confirmed_axes="EME2000", epoch_utc=UTC)
    with pytest.raises(ValueError):
        model.from_legacy_eci(EARTH, P, 0, confirmed_axes="ECI", epoch_utc=UTC)
    row = CartesianEstimate(model.frame(60), rows["a"].state, P)
    clean = filter_cartesian(model, initial, [row])
    noisy = filter_cartesian(model, initial, [row], process_noise=SequentialProcessNoise(spectral_density=(1e-8,) * 3))
    assert noisy.filtered[-1].covariance[0, 0] > clean.filtered[-1].covariance[0, 0]


def test_planetary_cuts_and_derivatives():
    from sim.tests.test_planetary_encounters import powered

    cfg = scenario_config_from_dict(powered())
    m = PlanetaryONP(cfg, "probe")
    x = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2])
    row = m.transition(x, 0.0, 60.0, parameters={"mass_kg": 0.05})
    assert row.boundaries_s == (3.4, 21.1, 46.2)
    assert np.linalg.norm(row.partials["mass_kg"]) > 0
    check = m.transition(x, 0.0, 60.0, parameters={"mass_kg": 0.01})
    np.testing.assert_allclose(row.partials["mass_kg"], check.partials["mass_kg"], atol=1e-9)
    with pytest.raises(ValueError):
        m.propagate(np.zeros(6), 0.0, 1.0)


def test_circular_scale_and_singularity_guard():
    m = CircularEarthMoon(100)
    initial = CartesianEstimate(m.frame(0), np.array([325000.0, 0, 0, 0, 0.2, 0]), P)
    other = CircularEarthMoon(100, system=replace(m.system, distance_km=390000.0))
    with pytest.raises(ValueError):
        other.native(initial)
    with pytest.raises(ValueError):
        m.propagate(np.array([-m.system.mu * m.system.distance_km, 0, 0, 0, 0, 0]), 0, 2)


def test_physical_ephemeris_origin_is_distinct_from_barycenter():
    from sim.estimation.od_geometry import SignalEndpoint, planetary_endpoint

    cfg = scenario_config_from_dict(scenario())
    model = PlanetaryONP(cfg, "probe")
    x = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2])
    initial = CartesianEstimate(model.frame(0.0), x, P)
    frame = model.engine.plan.environment.gravity_frame
    anchor = frame.elapsed_tdb_s(0.0)
    center = SignalEndpoint(
        "NAIF:499",
        "SSB/J2000/TDB",
        (anchor - 10, anchor + 140),
        lambda et: np.array([2e8, (et - anchor) * 20.0, 0.0, 0.0, 20.0, 0.0]),
        "NONE",
    )
    probe = planetary_endpoint("probe", model, initial, center)
    for t in (0.0, 37.25, 120.0):
        et = frame.elapsed_tdb_s(t)
        np.testing.assert_allclose(probe.at(et) - center.at(et), model.propagate(x, 0.0, t), rtol=0, atol=3e-7)
    with pytest.raises(ValueError):
        planetary_endpoint("probe", model, initial, replace(center, name="NAIF:4"))
