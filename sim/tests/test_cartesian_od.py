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


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_earth_transition_uses_represented_state_and_gm_spans(backend):
    model = EarthONP(UTC, 120, numeric_backend=backend)
    state = np.array([7000., 5000., 6000., -5., 4.5, 6.])
    nominal = np.r_[state, model.context.mu_km3_s2]
    spacing = np.spacing(np.abs(nominal))
    offsets = np.r_[np.ones(6), 1024.]
    # Both requested offsets round to the same endpoints in all seven coordinates.
    for sign in (-1, 1):
        np.testing.assert_array_equal(
            nominal + sign * offsets * spacing, nominal + sign * (offsets + 0.375) * spacing
        )

    def trial(delta):
        steps = (offsets + delta) * spacing
        return model.transition(
            state, 0, 60, steps=steps[:6],
            parameters={"mu_km3_s2": steps[6]},
        )

    exact, rounded = trial(0.), trial(0.375)
    np.testing.assert_array_equal(rounded.stm, exact.stm)
    assert np.any(exact.partials["mu_km3_s2"])
    np.testing.assert_array_equal(rounded.partials["mu_km3_s2"], exact.partials["mu_km3_s2"])
    with pytest.raises(ValueError, match="not representable"):
        model.transition(state, 0, 60, parameters={"mu_km3_s2": 1e-24})


def test_transition_checks_the_parameter_stored_by_each_perturbed_model(monkeypatch):
    model = EarthONP(UTC, 120)
    perturb = model._perturb

    def rounded_model(name, offset):
        return perturb(name, round(offset))

    monkeypatch.setattr(model, "_perturb", rounded_model)
    with pytest.raises(ValueError, match="not representable"):
        model.transition(EARTH, 0, 60, parameters={"mu_km3_s2": 0.25})


def test_earth_native_batch_fractional_epoch_and_gm_selection(monkeypatch):
    from sim import rust_relative_backend

    reference = EarthONP(UTC, 120, step_s=7, numeric_backend="python")
    expected = reference.transition(EARTH, 1.25, 103.625, parameters={"mu_km3_s2": 0.5})
    model = EarthONP(UTC, 120, step_s=7)
    assert model.metadata()["numeric_stage"]["kind"] == "unknown"
    actual = model.transition(EARTH, 1.25, 103.625, parameters={"mu_km3_s2": 0.5})
    stage = model.metadata()["numeric_stage"]
    assert stage["omitted"] and stage["observed"] == ["rust_native_orbit_trial_batch"]
    assert reference.metadata()["numeric_stage"]["observed"] == ["python"]
    assert reference._perturb("mu_km3_s2", 0.5).engine.numeric_backend == "python"
    np.testing.assert_allclose(actual.state, expected.state, rtol=0, atol=2e-9)
    np.testing.assert_allclose(actual.stm, expected.stm, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(actual.partials["mu_km3_s2"], expected.partials["mu_km3_s2"], rtol=0, atol=2e-9)
    monkeypatch.setattr(rust_relative_backend, "try_orbit_trial_batch", lambda *a: None)
    with pytest.raises(RuntimeError, match="orbit_trial_batch_bytes"):
        model.transition(EARTH, 0, 12)
    with pytest.raises(ValueError, match="numeric_backend"):
        EarthONP(UTC, 120, numeric_backend="auto")


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "start,step,offsets,sources",
    [
        (1.25, 2.5, (0, 5, 7.25, 10, 10, 15, 20), (0, 0, 0, 5, 10, 10, 15)),
        (0, 0.1, (0.4, 0.8, 1.6), (0, 0, 0)),
    ],
)
def test_batch_earth_reuses_only_exact_prefixes(monkeypatch, backend, start, step, offsets, sources):
    class IndependentEarth(EarthONP):
        """Custom dynamics retain the original independent propagation per row."""

    model = EarthONP(UTC, 120, step_s=step, numeric_backend=backend)
    reference = IndependentEarth(UTC, 120, step_s=step, numeric_backend=backend)
    prior = CartesianEstimate(model.frame(start), EARTH + np.sqrt(P.diagonal()), P)
    rows = [
        CartesianEstimate(model.frame(start + dt), model.propagate(EARTH, start, start + dt), P / 100)
        for dt in offsets
    ]
    calls = []
    propagate = EarthONP.propagate

    def counted(self, state, start_s, end_s):
        calls.append((start_s, end_s))
        return propagate(self, state, start_s, end_s)

    monkeypatch.setattr(EarthONP, "propagate", counted)
    expected, solution = fit_cartesian(reference, prior, rows)
    trials = len(calls) // len(rows)
    assert trials and calls == [(start, start + dt) for dt in offsets] * trials
    calls.clear()
    actual, evidence = fit_cartesian(model, prior, rows)
    assert calls == [(start + t, start + dt) for t, dt in zip(sources, offsets, strict=True)] * trials
    assert model.metadata() == reference.metadata()
    assert actual.frame == expected.frame
    for x, y in ((actual.state, expected.state), (actual.covariance, expected.covariance)):
        assert x.tobytes() == y.tobytes()
    for field, value in vars(solution).items():
        result = getattr(evidence, field)
        if isinstance(value, np.ndarray):
            assert result.shape == value.shape and result.dtype == value.dtype
            assert result.tobytes() == value.tobytes()
        else:
            assert result == value


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("step", [2.5, 0.1])
def test_fit_earth_fractional_prefix_trials(backend, step):
    import cProfile
    import pickle

    class IndependentEarth(EarthONP):
        pass

    start = 3.25
    model = EarthONP(UTC, 120, step_s=step, numeric_backend=backend)
    reference = IndependentEarth(UTC, 120, step_s=step, numeric_backend=backend)
    prior = CartesianEstimate(model.frame(start), EARTH + np.sqrt(P.diagonal()), P)
    offsets = (0, 5, 5.25, 5.25, 7.75, 10, 11.2, 15, 20.125)
    rows = [
        CartesianEstimate(model.frame(start + dt), model.propagate(EARTH, start, start + dt), P / 100)
        for dt in offsets
    ]
    # Count actual RK4 dispatches without installing a custom engine hook.
    def measured(dynamics):
        profiler = cProfile.Profile()
        result = profiler.runcall(fit_cartesian, dynamics, prior, rows)
        count = next(s.callcount for s in profiler.getstats() if s.code is OrbitPropagator.propagate.__code__)
        return result, count

    model = EarthONP(UTC, 120, step_s=step, numeric_backend=backend)
    assert not model.metadata()["numeric_stage"]["observed"]
    expected, independent = measured(reference)
    actual, shared = measured(model)
    assert 0 < shared < independent // 2
    assert model.metadata() == reference.metadata()
    assert pickle.dumps(actual, protocol=5) == pickle.dumps(expected, protocol=5)


@pytest.mark.parametrize("hook", ["propagate", "_advance", "_propagate"])
def test_fractional_earth_fit_preserves_hooks(monkeypatch, hook):
    from sim.estimation import od_dynamics

    model = EarthONP(UTC, 120, step_s=5)
    prior = CartesianEstimate(model.frame(0), EARTH, P)
    times = [13.5, 20.7]
    rows = [CartesianEstimate(model.frame(t), model.propagate(EARTH, 0, t), P) for t in times]
    owner = {"propagate": od_dynamics.CartesianDynamics, "_advance": EarthONP, "_propagate": od_dynamics}[hook]
    original = getattr(owner, hook)
    calls = []

    def wrapped(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(owner, hook, wrapped)
    fit_cartesian(model, prior, rows)
    assert calls and len(calls) % len(rows) == 0


@pytest.mark.parametrize("hook", ["propagate", "_propagate"])
def test_fractional_fit_retains_custom_engine_call_sequence(monkeypatch, hook):
    model = EarthONP(UTC, 120, step_s=5)
    prior = CartesianEstimate(model.frame(0), EARTH, P)
    times = (5, 13.5, 20.7)
    rows = [CartesianEstimate(model.frame(t), model.propagate(EARTH, 0, t), P) for t in times]
    original = getattr(OrbitPropagator, hook)
    calls = []

    def wrapped(self, *args, **kwargs):
        calls.append(kwargs["t_s"] if "t_s" in kwargs else args[2])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(OrbitPropagator, hook, wrapped)
    fit_cartesian(model, prior, rows)
    trial = [0, 0, 5, 10, 0, 5, 10, 15, 20]
    assert calls and calls == trial * (len(calls) // len(trial))


def test_fractional_earth_fit_checks_only_sampled_radius():
    model = EarthONP(UTC, 60, step_s=10)
    # The unsampled 10 s substep lies inside the radius. Both requested
    # endpoints are outside, so continuing from that step must be allowed.
    state = np.array([model.radius - 0.55, -100.0, 0.0, 0.098, 10.0, 0.0])
    predict = model._fit_predictor(state, 0)
    for t in (18.5, 28.5):
        assert predict(t).tobytes() == model.propagate(state, 0, t).tobytes()
    with pytest.raises(ValueError, match="at or inside central body"):
        model._fit_predictor(state, 0)(10)


def test_joint_layout_batched_columns_preserve_sparse_structure():
    from sim.estimation.od_dynamics import ODTransition

    class SlicedLayout(ODLayout):
        pass

    model = EarthONP(UTC, 120)
    layout = ODLayout(("c", "a", "b"), ("mu", "scale", "bias"))
    sliced = SlicedLayout(layout.spacecraft, layout.shared)
    columns = np.array([-0.0, 2.0, 0.0, -3.0, 7.0, 0.0])
    columns.flags.writeable = False
    row = ODTransition(model.frame(0), model.frame(60), EARTH, np.eye(6), (), {})
    rows = {
        "a": replace(row, partials={"bias": columns[::-1], "mu": columns}),
        "b": replace(row, partials={"mu": np.zeros(6)}),
        "c": row,
    }
    expected = sliced.transition(rows)
    actual = layout.transition(rows)
    assert type(actual) is type(expected) and actual.shape == expected.shape
    for field in ("indices", "indptr", "data"):
        left, right = getattr(actual, field), getattr(expected, field)
        assert left.dtype == right.dtype and left.tobytes() == right.tobytes()

    # A length-one column still broadcasts via the original sparse assignment.
    rows["c"] = replace(row, partials={"scale": np.array([4.0])})
    np.testing.assert_array_equal(layout.transition(rows).toarray(), sliced.transition(rows).toarray())
    rows["b"] = replace(row, partials={"unknown": columns})
    with pytest.raises(ValueError, match="Missing shared parameter"):
        layout.transition(rows)


def test_joint_layout_preserves_custom_block_hooks(monkeypatch):
    from sim.estimation.od_dynamics import ODTransition

    model = EarthONP(UTC, 120)
    layout = ODLayout(("a",), ("mu", "clock"))
    row = ODTransition(model.frame(0), model.frame(60), EARTH, np.eye(6), (), {"mu": np.ones(6)})
    original = ODLayout.block

    def redirect(self, name):
        return original(self, "clock" if name == "mu" else name)

    monkeypatch.setattr(ODLayout, "block", redirect)
    matrix = layout.transition({"a": row})
    assert matrix[0, 6] == 0 and matrix[0, 7] == 1
