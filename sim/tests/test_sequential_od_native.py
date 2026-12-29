"""Rust-first sequential OD algebra and explicit reference parity tests."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    _predict_ukf,
    joseph_update,
)


@pytest.mark.parametrize(
    ("model", "spectral", "dt"),
    [
        ("white_acceleration", (1.0e-14, 2.0e-14, 3.0e-14), 12.5),
        ("state_random_walk", (1.0e-8, 2.0e-8, 3.0e-8, 4.0e-8, 5.0e-8, 6.0e-8), 12.5),
    ],
)
def test_process_noise_native_matches_explicit_reference(model, spectral, dt):
    native = SequentialProcessNoise(model, spectral).covariance(dt)
    reference = SequentialProcessNoise(model, spectral).covariance(dt, numeric_backend="python")
    np.testing.assert_array_equal(native, reference)


def test_ekf_forward_update_matches_explicit_reference():
    from sim import rust_estimation_backend

    state = np.array([7000.0, 20.0, -4.0, 0.1, 7.4, 0.2])
    covariance = np.diag([0.2, 0.3, 0.4, 1.0e-4, 2.0e-4, 3.0e-4])
    innovation = np.array([0.1, -0.2, 0.3])
    h = np.zeros((3, 6))
    h[:, :3] = np.eye(3)
    measurement_covariance = np.diag([0.01, 0.02, 0.03])
    native = rust_estimation_backend.ekf_update_innovation(
        state, covariance, innovation, h, measurement_covariance
    )
    gain = np.linalg.solve(
        (h @ covariance @ h.T + measurement_covariance).T,
        (covariance @ h.T).T,
    ).T
    reference = joseph_update(
        state, covariance, innovation, h, measurement_covariance, gain=gain
    )
    np.testing.assert_allclose(native[0], reference[0], rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(native[1], reference[1], rtol=1.0e-12, atol=1.0e-12)
    expected_nis = float(innovation @ np.linalg.solve(h @ covariance @ h.T + measurement_covariance, innovation))
    assert native[4] == pytest.approx(expected_nis)


def test_masked_ekf_update_native_matches_joseph_reference():
    native_extension = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native_extension, "sequential_masked_ekf_update_bytes"):
        pytest.skip("masked sequential update kernel unavailable")
    from sim import rust_sequential_backend

    state = np.array([7000.0, 20.0, -4.0, 0.1, 7.4, 0.2])
    covariance = np.diag([0.2, 0.3, 0.4, 1.0e-4, 2.0e-4, 3.0e-4])
    innovation = np.array([0.1, -0.2, 0.3])
    h = np.zeros((3, 6))
    h[:, :3] = np.eye(3)
    measurement_covariance = np.diag([0.01, 0.02, 0.03])
    mask = np.array([True, False, True, False, True, False])
    gain = np.linalg.solve(
        (h @ covariance @ h.T + measurement_covariance).T,
        (covariance @ h.T).T,
    ).T
    reference = joseph_update(
        state,
        covariance,
        innovation,
        h,
        measurement_covariance,
        gain=gain * mask[:, None],
    )
    native = rust_sequential_backend.masked_ekf_update(
        state, covariance, innovation, h, measurement_covariance, mask
    )
    np.testing.assert_allclose(native[0], reference[0], rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(native[1], reference[1], rtol=1.0e-12, atol=1.0e-12)
    assert native[4] == pytest.approx(
        innovation @ np.linalg.solve(h @ covariance @ h.T + measurement_covariance, innovation)
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ekf_forecast_uses_represented_trial_displacements(backend):
    from sim.estimation.sequential_od import predict_sequential_state_covariance

    # All position components share a spacing, as do all velocity components.
    # The two requested step sizes thus generate identical forward trials.
    state = np.array([7000., 5000., 6000., -5., 4.5, 6.])
    steps = np.spacing(np.abs(state))
    np.testing.assert_array_equal(state + steps, state + 1.375 * steps)

    def forecast(factor):
        return predict_sequential_state_covariance(
            state, np.eye(6), initial_time_s=0.0, prediction_times_s=[1.0],
            config=SequentialODConfig(
                numeric_backend=backend,
                finite_difference_position_step_km=factor * steps[0],
                finite_difference_velocity_step_km_s=factor * steps[3],
            ),
        )

    assert forecast(1.375) == forecast(1.0)


def test_sequential_epochs_reject_overflow_before_prediction(monkeypatch):
    from sim.estimation import sequential_od as od
    from sim.observations import ingest_observations

    def unexpected(*args, **kwargs):
        pytest.fail("overflowing intervals must not enter propagation")

    monkeypatch.setattr(od, "_predict_ekf", unexpected)
    state = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    times = [-1.0e308, 1.0e308, 1.1e308]
    packet = ingest_observations(object_id="target", observations=[
        {"time_s": t, "position_eci_km": state[:3]} for t in times
    ])
    with pytest.raises(ValueError, match="sequential OD observations"):
        od.run_sequential_orbit_od(packet, initial_state_eci_km_s=state, initial_covariance=np.eye(6))
    with pytest.raises(ValueError, match="prediction_times_s"):
        od.predict_sequential_state_covariance(
            state, np.eye(6), initial_time_s=times[0], prediction_times_s=times[1:],
        )


@pytest.mark.parametrize("trial_count", [7, 13])
def test_sequential_batch_checks_native_work_limit_before_building_steps(monkeypatch, trial_count):
    from sim.estimation import sequential_od as od

    def unexpected(*args):
        pytest.fail("oversized trial schedules must not start building step lists")

    # Interrupt a regression at its first step rather than allocate the full list.
    monkeypatch.setattr(od, "min", unexpected, raising=False)
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    states = np.tile([7000., 0., 0., 0., 7.5, 0.], (trial_count, 1))
    config = SequentialODConfig()
    duration = (10_000_000 // trial_count + 0.25) * config.integration_substep_s
    with pytest.raises(ValueError, match="invalid bounded orbit trial batch"):
        od._trial_batch(states, duration, OrbitPropagator(), ctx, config)

    # A custom force does not use the native trial kernel or its width budget.
    custom = OrbitPropagator(plugins=[lambda *args: np.zeros(3)])
    assert od._trial_batch(states, duration, custom, ctx, config) is None


def test_ukf_prediction_keeps_reference_filter_selection(monkeypatch):
    from sim import rust_estimation_backend

    state = np.array([7000.0, 0.0, 40.0, 0.0, 7.5, 0.4])
    covariance = np.diag([0.1, 0.2, 0.3, 1.0e-4, 2.0e-4, 3.0e-4])
    context = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    propagator = OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="python")
    config = SequentialODConfig(estimator="ukf", numeric_backend="rust", integration_substep_s=10.0)
    monkeypatch.setattr(
        rust_estimation_backend,
        "ukf_sigma_points",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("sequential OD must retain the qualified Python UKF filter")
        ),
    )
    monkeypatch.setattr(
        rust_estimation_backend,
        "ukf_recombine",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("sequential OD must retain the qualified Python UKF filter")
        ),
    )
    result = _predict_ukf(state, covariance, 0.0, 20.0, propagator, context, {}, config)
    assert result[0].shape == (6,)
    assert result[1].shape == (6, 6)
    assert result[2]["cross_covariance"].shape == (6, 6)


@pytest.mark.parametrize("estimator", ["ekf", "ukf"])
@pytest.mark.parametrize("mode", ["reject", "update", "reset"])
def test_sequential_stage_records_only_executed_joseph_updates(tmp_path, estimator, mode):
    import json
    from unittest.mock import patch

    from sim.estimation import sequential_od as od
    from sim.observations import ingest_observations

    xs = {
        "reject": [-7000.0, -7000.0, -7000.0],
        "update": [7000.0, -7000.0, -7000.0],
        "reset": [-7000.0, -7000.0, 7000.0],
    }[mode]
    packet = ingest_observations(object_id="target", observations=[
        {"time_s": float(t), "position_eci_km": [x, 7.5 * t, 0.0], "position_sigma_km": 1e-3}
        for t, x in enumerate(xs)
    ])
    checkpoint = tmp_path / "checkpoint.json"
    options = dict(
        initial_state_eci_km_s=[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        initial_covariance=np.eye(6),
        config=SequentialODConfig(
            estimator=estimator, numeric_backend="python", reinitialize_after_maneuver=mode == "reset",
        ),
        checkpoint_path=checkpoint,
    )
    with patch.object(od, "joseph_update", wraps=od.joseph_update) as update:
        result = od.run_sequential_orbit_od(packet, **options)
    observed = result["filter_update_numeric_stage"]["observed"]
    assert update.call_count == int(mode == "update")
    assert any(row["reinitialized"] for row in result["records"]) == (mode == "reset")
    assert "python_innovation_solve" in observed
    assert ("python_joseph_update" in observed) == bool(update.call_count)

    replay = od.run_sequential_orbit_od(packet, resume=True, **options)
    assert replay["filter_update_numeric_stage"] == result["filter_update_numeric_stage"]

    # Replay a v2 checkpoint with the old, ambiguous pre-gate path.
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    paths = payload["state"]["filter_update_paths"]
    paths.remove("python_innovation_solve")
    if "python_joseph_update" not in paths:
        paths.append("python_joseph_update")
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    replay = od.run_sequential_orbit_od(packet, resume=True, **options)
    if estimator == "ukf" and mode == "update":
        # Legacy UKF evidence cannot distinguish the two covariance forms.
        expected = (set(observed) - {"python_joseph_update"}) | {"python_ukf_covariance_update"}
        assert set(replay["filter_update_numeric_stage"]["observed"]) == expected
    else:
        assert replay["filter_update_numeric_stage"] == result["filter_update_numeric_stage"]


@pytest.mark.parametrize("use_j2", [False, True])
@pytest.mark.parametrize("seconds", [9.75, 30.0, 119.99999999999999, 600.25, 41000.5])
def test_sequential_native_coast_matches_scalar_clock(monkeypatch, use_j2, seconds):
    from sim import rust_orbit_backend
    from sim.dynamics.orbit.propagator import j2_plugin
    from sim.estimation.sequential_od import _propagate

    class ScalarOrbit(OrbitPropagator):
        pass

    calls = []
    history = rust_orbit_backend.propagate_history_eci

    def track(state, step, count, mu, **kwargs):
        calls.append((count, kwargs["include_j2"]))
        return history(state, step, count, mu, **kwargs)

    monkeypatch.setattr(rust_orbit_backend, "propagate_history_eci", track)
    initial = np.array([7050.0, 4.5, -50.0, -0.2, 7.35, 1.4])
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    prop = OrbitPropagator(plugins=[j2_plugin] if use_j2 else [])
    scalar = ScalarOrbit(plugins=prop.plugins.copy())
    expected = _propagate(initial, -15.0, seconds, scalar, ctx, {}, 10.0)
    assert not calls
    actual = _propagate(initial, -15.0, seconds, prop, ctx, {}, 10.0)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert prop.last_numeric_path == scalar.last_numeric_path == "rust_native_zonal"
    assert sum(n for n, _ in calls) == max(0, int(seconds) // 10 - 1)
    assert all(n <= 4096 and include_j2 == use_j2 for n, include_j2 in calls)


def test_sequential_native_coast_preserves_overrides_and_prefix(monkeypatch):
    from sim import rust_orbit_backend
    from sim.dynamics.orbit.propagator import j3_plugin
    from sim.estimation.sequential_od import _propagate, _PropagationPrefix

    def unexpected(*args, **kwargs):
        pytest.fail("only unmodified autonomous two-body/J2 steps without checkpoints can batch")

    monkeypatch.setattr(rust_orbit_backend, "propagate_history_eci", unexpected)
    initial = np.array([7050.0, 4.5, -50.0, -0.2, 7.35, 1.4])
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    prop = OrbitPropagator()
    prefix = _PropagationPrefix()
    _propagate(initial, 0.0, 60.25, prop, ctx, {}, 10.0, prefix=prefix)
    assert prefix.elapsed == 60.0
    _propagate(initial, 0.0, 60.25, OrbitPropagator(plugins=[j3_plugin]), ctx, {}, 10.0)
    _propagate(initial, 0.0, 60.25, OrbitPropagator(numeric_backend="python"), ctx, {}, 10.0)
    _propagate(initial, 0.0, 60.25, prop, ctx, {}, 2.5)
    with pytest.raises(ValueError, match="Orbit propagation state must be finite"):
        _propagate(np.full(6, np.nan), 0.0, 60.25, prop, ctx, {}, 10.0)
    calls = []
    step = prop.propagate

    def logged(**kwargs):
        calls.append(kwargs["dt_s"])
        return step(**kwargs)

    monkeypatch.setattr(prop, "propagate", logged)
    _propagate(initial, 0.0, 60.25, prop, ctx, {}, 10.0)
    assert calls == [10.0] * 6 + [0.25]


@pytest.mark.parametrize("hook", ["propagate", "_propagate"])
@pytest.mark.parametrize("estimator, trials", [("ekf", 7), ("ukf", 13)])
def test_sequential_trials_honor_propagator_overrides(monkeypatch, hook, estimator, trials):
    from sim.estimation.sequential_od import _predict_ekf

    prop = OrbitPropagator()
    original = getattr(prop, hook)
    calls = []

    def logged(*args, **kwargs):
        calls.append(kwargs["dt_s"] if "dt_s" in kwargs else args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(prop, hook, logged)
    state = np.array([7050.0, 4.5, -50.0, -0.2, 7.35, 1.4])
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    args = (0.0, 30.25, prop, ctx, {}, SequentialODConfig(estimator=estimator))
    if estimator == "ekf":
        _predict_ekf(state, *args)
    else:
        _predict_ukf(state, np.eye(6), *args)
    assert calls == [10.0, 10.0, 10.0, 0.25] * trials
    assert prop.last_numeric_path == "rust_native_zonal"


def test_sequential_native_coast_honors_patched_rust_step(monkeypatch):
    from sim import rust_orbit_backend
    from sim.estimation.sequential_od import _propagate

    native = rust_orbit_backend._extension()
    step = native.rk4_step_eci
    widths = []

    def recorded(*args):
        widths.append(args[1])
        return step(*args)

    monkeypatch.setattr(native, "rk4_step_eci", recorded)
    ctx = OrbitContext(EARTH_MU_KM3_S2, 100.0)
    initial = np.array([7050.0, 4.5, -50.0, -0.2, 7.35, 1.4])
    _propagate(initial, 0.0, 60.25, OrbitPropagator(), ctx, {}, 10.0)
    assert widths == [10.0] * 6 + [0.25]
