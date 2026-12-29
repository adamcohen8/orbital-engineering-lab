"""Native scenario histories retain scalar steps and event boundaries."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from sim.config import scenario_config_from_dict
from sim.dynamics.orbit.propagator import OrbitContext, OrbitPropagator, j2_plugin, j3_plugin, j4_plugin
from sim.single_run import _SingleRunEngine

native = pytest.importorskip("oel_rust_orbit")
pytestmark = pytest.mark.skipif(
    not hasattr(native, "propagate_passive_sampled_eci_bytes"), reason="requires Rust wheel 0.8",
)


def _raw(tmp_path, *, j2=False, duration=None, dt=0.7, substep=0.1):
    return {
        "scenario_name": "rust_passive_history",
        "objects": {"satellite": {
            "kind": "satellite", "runtime_profile": "trajectory_only",
            "initial_state": {
                "position_eci_km": [7000.0, 0.0, 0.0],
                "velocity_eci_km_s": [0.0, 7.5, 1.0],
            },
        }},
        "simulator": {
            "duration_s": 12 * dt if duration is None else duration, "dt_s": dt,
            "dynamics": {
                "orbit": {"numeric_backend": "rust", "j2": j2, "orbit_substep_s": substep},
                "attitude": {"enabled": False},
            },
        },
        "outputs": {
            "output_dir": str(tmp_path), "plots": {"enabled": False},
            "stats": {"print_summary": False, "save_full_log": False},
        },
    }


def _engine(raw, *, batch=True, callback=None):
    engine = _SingleRunEngine(scenario_config_from_dict(deepcopy(raw)), step_callback=callback)
    if not batch:
        engine.satellite_stepper.passive_history.step = lambda **_kwargs: None
    return engine


def _finish(engine):
    while not engine.done:
        engine.step()
    return engine


@pytest.mark.parametrize("j2", [False, True])
@pytest.mark.parametrize("dt,substep", [(0.7, 0.1), (2.0, 0.25)])
def test_native_batch_matches_scalar_rust_history_and_progress(tmp_path, j2, dt, substep):
    raw = _raw(tmp_path, j2=j2, dt=dt, substep=substep)
    callback_steps = []
    batched = _finish(_engine(raw, callback=lambda step, _total: callback_steps.append(step)))
    scalar = _finish(_engine(raw, batch=False))
    np.testing.assert_array_equal(batched.t_s[:batched.current_index + 1], scalar.t_s[:scalar.current_index + 1])
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:batched.current_index + 1],
        scalar.truth_hist["satellite"][:scalar.current_index + 1],
    )
    cache = batched.satellite_stepper.passive_history
    assert cache.preparation_count == 1
    assert cache.consumed_samples == batched.current_index
    assert callback_steps == list(range(batched.current_index + 1))


@pytest.mark.parametrize("zonal", [False, True])
@pytest.mark.parametrize("integrator", ["rkf78", "adaptive", "dopri5"])
def test_adaptive_native_history_matches_scalar_truth_and_step_evidence(tmp_path, zonal, integrator):
    if not hasattr(native, "propagate_adaptive_sampled_eci_bytes"):
        pytest.skip("requires adaptive sampled history kernel")
    raw = _raw(tmp_path, j2=zonal, dt=0.6, substep=0.03, duration=8.4)
    orbit = raw["simulator"]["dynamics"]["orbit"]
    orbit.update({"integrator": integrator, "j3": zonal, "j4": zonal})
    batched, scalar = _finish(_engine(raw)), _finish(_engine(raw, batch=False))
    count = batched.current_index + 1
    np.testing.assert_array_equal(batched.t_s[:count], scalar.t_s[:count])
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:count], scalar.truth_hist["satellite"][:count],
    )
    batched_propagator = batched.agents["satellite"].dynamics.orbit_propagator
    scalar_propagator = scalar.agents["satellite"].dynamics.orbit_propagator
    assert batched_propagator.adaptive_step_info == scalar_propagator.adaptive_step_info
    assert batched_propagator.last_adaptive_step_info == scalar_propagator.last_adaptive_step_info
    assert batched.satellite_stepper.passive_history.preparation_count == 1


@pytest.mark.skipif(
    not hasattr(native, "propagate_adaptive_sampled_eci_bytes"), reason="requires adaptive sampled history kernel",
)
@pytest.mark.parametrize("kernel", ["zonal", "force_plan"])
@pytest.mark.parametrize(
    ("times", "widths", "ends", "atol", "error"),
    [
        ([], [], [], 1e-9, None),
        ([0.0], [1.0], [], 1e-9, "step sequence"),
        ([0.0], [0.0], [1], 1e-9, "step sequence"),
        ([float("nan")], [1.0], [1], 1e-9, "step sequence"),
        ([1.7e308], [1.7e308], [1], 1e-9, "step sequence"),
        ([], [], [], float("nan"), "tolerances"),
    ],
)
def test_native_adaptive_sampled_history_validates_schedule(kernel, times, widths, ends, atol, error):
    initial = [7000.0, 0.0, 0.0, 0.0, 7.5, 1.0]
    times_raw = np.asarray(times, dtype="<f8").tobytes()
    widths_raw = np.asarray(widths, dtype="<f8").tobytes()

    def unexpected_stage(*_args):
        pytest.fail("An invalid or empty schedule must never evaluate a force stage.")

    def run():
        if kernel == "zonal":
            return native.propagate_adaptive_sampled_eci_bytes(
                initial, times_raw, widths_raw, ends, 398600.4418, [], atol, 1e-7, None, 0,
            )
        if not hasattr(getattr(native, "ONPForceContext", object), "sampled_adaptive_history"):
            pytest.skip("requires a sampled adaptive force-plan wheel")
        context = native.ONPForceContext([], [398600.4418] + [0.0] * 14, 0, (0, 0), [])
        return context.sampled_adaptive_history(
            initial, times_raw, widths_raw, ends, [0.0] * 3, atol, 1e-7, None, "rkf78", unexpected_stage,
        )

    if error is None:
        states, diagnostics = run()
        np.testing.assert_array_equal(np.frombuffer(states, dtype="<f8"), initial)
        assert diagnostics == b""
    else:
        with pytest.raises(ValueError, match=error):
            run()


@pytest.mark.skipif(
    not hasattr(native, "propagate_adaptive_sampled_eci_bytes"), reason="requires adaptive sampled history kernel",
)
@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize(
    ("times", "widths", "ends", "mu", "codes", "error"),
    [
        ([0.0], [1.0], [1], -398600.4418, [], "mu_km3_s2"),
        ([], [], [], float("nan"), [], "mu_km3_s2"),
        ([], [], [], 398600.4418, [99], "zonal force plan"),
    ],
)
def test_native_adaptive_sampled_zonal_history_validates_force_inputs(method, times, widths, ends, mu, codes, error):
    with pytest.raises(ValueError, match=error):
        native.propagate_adaptive_sampled_eci_bytes(
            [7000.0, 0.0, 0.0, 0.0, 7.5, 1.0],
            np.asarray(times, dtype="<f8").tobytes(),
            np.asarray(widths, dtype="<f8").tobytes(),
            ends, mu, codes, 1e-9, 1e-7, None, method,
        )


@pytest.mark.parametrize("method", ["rkf78", "dopri5"])
@pytest.mark.parametrize("substeps", [1, 20, 1024])
def test_adaptive_telemetry_matches_scalar_at_each_sample(tmp_path, method, substeps):
    if not hasattr(native, "propagate_adaptive_sampled_eci_bytes"):
        pytest.skip("requires adaptive sampled history kernel")
    dt = 0.125 * substeps
    raw = _raw(tmp_path, j2=True, dt=dt, substep=0.125, duration=4 * dt)
    raw["simulator"]["dynamics"]["orbit"]["integrator"] = method
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for index in range(1, 5):
        batched.step()
        scalar.step()
        actual = batched.agents["satellite"].dynamics.orbit_propagator
        expected = scalar.agents["satellite"].dynamics.orbit_propagator
        assert actual.adaptive_step_info == expected.adaptive_step_info
        assert actual.last_adaptive_step_info == expected.last_adaptive_step_info
        assert actual._rkf78_h_next == expected._rkf78_h_next
        assert actual._rkf78_last_t_s == expected._rkf78_last_t_s
        assert batched.truth_hist["satellite"][index].tobytes() == scalar.truth_hist["satellite"][index].tobytes()
    assert batched.satellite_stepper.passive_history.consumed_samples == 4


def test_adaptive_history_invalidates_on_impulse_and_cadence_change(tmp_path):
    if not hasattr(native, "propagate_adaptive_sampled_eci_bytes"):
        pytest.skip("requires adaptive sampled history kernel")
    raw = _raw(tmp_path, j2=True, dt=0.7, substep=0.1, duration=8.4)
    raw["simulator"]["dynamics"]["orbit"]["integrator"] = "dopri5"
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        engine.step()
        engine.apply_impulse("satellite", [0.2, -0.1, 0.05], maneuver_id="adaptive_impulse")
        engine.step(dt_s=0.13)
        _finish(engine)
    count = batched.current_index + 1
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:count], scalar.truth_hist["satellite"][:count],
    )
    assert batched.impulsive_maneuvers == scalar.impulsive_maneuvers
    assert batched.satellite_stepper.passive_history.preparation_count >= 2


@pytest.mark.parametrize("integrator", ["rkf78", "dopri5"])
@pytest.mark.parametrize("perturb", [False, True])
def test_adaptive_full_force_history_preserves_truth_diagnostics_and_invalidation(tmp_path, integrator, perturb):
    raw = _raw(tmp_path, dt=0.6, substep=0.03, duration=8.4)
    raw["simulator"]["initial_jd_utc"] = 2459669.5
    raw["simulator"]["environment"] = {"atmosphere_model": "exponential", "srp_shadow_model": "conical"}
    raw["simulator"]["dynamics"]["orbit"].update({
        "integrator": integrator, "drag": True, "drag_frame_model": "simple",
        "srp": True, "third_body_sun": True, "third_body_moon": True,
    })
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        for _ in range(3):
            engine.step()
        if perturb:
            engine.apply_impulse("satellite", [.2, -.1, .05], maneuver_id="adaptive_full_force")
            engine.agents["satellite"].dynamics = replace(engine.agents["satellite"].dynamics, cd=2.3)
            engine.step(dt_s=0.13)
        _finish(engine)
    np.testing.assert_array_equal(batched.truth_hist["satellite"], scalar.truth_hist["satellite"])
    np.testing.assert_array_equal(batched.t_s, scalar.t_s)
    assert batched.impulsive_maneuvers == scalar.impulsive_maneuvers
    actual = batched.agents["satellite"].dynamics.orbit_propagator
    expected = scalar.agents["satellite"].dynamics.orbit_propagator
    assert actual.adaptive_step_info == expected.adaptive_step_info
    assert actual.last_adaptive_step_info == expected.last_adaptive_step_info
    assert actual._rkf78_h_next == expected._rkf78_h_next
    assert batched.satellite_stepper.passive_history.preparation_count >= (2 if perturb else 1)


@pytest.mark.parametrize("j2", [False, True])
@pytest.mark.parametrize("requested_dt", [0.1, 0.5, 2.0, 10.0])
def test_overridden_cadence_reuses_batches_and_matches_scalar_history(tmp_path, j2, requested_dt):
    steps = 32
    raw = _raw(tmp_path, j2=j2, duration=float(np.ceil(steps * requested_dt)), dt=1.0, substep=0.25)
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        for _ in range(steps):
            engine.step(dt_s=requested_dt)
    np.testing.assert_array_equal(
        batched.t_s[:batched.current_index + 1], scalar.t_s[:scalar.current_index + 1],
    )
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:batched.current_index + 1],
        scalar.truth_hist["satellite"][:scalar.current_index + 1],
    )
    cache = batched.satellite_stepper.passive_history
    assert cache.consumed_samples == steps
    assert cache.preparation_count <= 2
    assert batched.dt == scalar.dt == 1.0


def test_changing_override_cadence_reuses_each_segment_and_preserves_impulses(tmp_path):
    cadences = (0.1, 0.5, 2.0, 0.5)
    steps_per_segment = 20
    raw = _raw(tmp_path, j2=True, duration=sum(cadences) * steps_per_segment + 1.0, dt=1.0, substep=0.25)
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        for segment, dt in enumerate(cadences):
            if segment == 2:
                engine.apply_impulse("satellite", [2.0, -1.0, 0.5], maneuver_id="cadence_change")
            for _ in range(steps_per_segment):
                engine.step(dt_s=dt)
    np.testing.assert_array_equal(
        batched.t_s[:batched.current_index + 1], scalar.t_s[:scalar.current_index + 1],
    )
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:batched.current_index + 1],
        scalar.truth_hist["satellite"][:scalar.current_index + 1],
    )
    assert batched.impulsive_maneuvers == scalar.impulsive_maneuvers
    cache = batched.satellite_stepper.passive_history
    assert cache.consumed_samples == len(cadences) * steps_per_segment
    assert cache.preparation_count <= len(cadences) + 1


def test_impulse_and_custom_step_invalidate_future_rows(tmp_path):
    raw = _raw(tmp_path)
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        engine.step()
        engine.apply_impulse("satellite", [2.0, -1.0, 0.5], maneuver_id="impulse")
        engine.step(dt_s=0.13)
        _finish(engine)
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:batched.current_index + 1],
        scalar.truth_hist["satellite"][:scalar.current_index + 1],
    )
    assert batched.impulsive_maneuvers == scalar.impulsive_maneuvers
    assert batched.satellite_stepper.passive_history.preparation_count >= 2


def test_bounded_chunks_and_changed_gravity_preserve_scalar_history(tmp_path):
    raw = _raw(tmp_path, duration=51.3, dt=0.1, substep=0.1)
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        for _ in range(257):
            engine.step()
        agent = engine.agents["satellite"]
        agent.dynamics = replace(agent.dynamics, mu_km3_s2=agent.dynamics.mu_km3_s2 * 1.00001)
        _finish(engine)
    np.testing.assert_array_equal(
        batched.truth_hist["satellite"][:batched.current_index + 1],
        scalar.truth_hist["satellite"][:scalar.current_index + 1],
    )
    assert batched.satellite_stepper.passive_history.preparation_count >= 3


def test_native_batch_preserves_first_impact(tmp_path):
    raw = _raw(tmp_path, duration=10.5, dt=0.7)
    raw["objects"]["satellite"]["initial_state"] = {
        "position_eci_km": [6380.0, 0.0, 0.0], "velocity_eci_km_s": [-20.0, 0.0, 0.0],
    }
    batched, scalar = _finish(_engine(raw)), _finish(_engine(raw, batch=False))
    assert batched.terminated_early and scalar.terminated_early
    assert batched.termination_reason == scalar.termination_reason
    assert batched.termination_time_s == scalar.termination_time_s
    assert batched.current_index == scalar.current_index == 1
    np.testing.assert_array_equal(batched.truth_hist["satellite"][:2], scalar.truth_hist["satellite"][:2])


def test_custom_force_callbacks_are_not_precomputed(tmp_path):
    raw = _raw(tmp_path, duration=2.0, dt=1.0)
    engine = _engine(raw)
    calls = []

    def force(time_s, _state, _env, _context):
        calls.append(time_s)
        return np.zeros(3)

    engine.agents["satellite"].dynamics.orbit_propagator.plugins = [force]
    engine.step()
    assert calls
    assert max(calls) <= 1.0 + 1e-12
    assert engine.satellite_stepper.passive_history.preparation_count == 0


@pytest.mark.parametrize("force", ["zonal", "exponential_drag"])
def test_builtin_force_sampled_history_preserves_nested_decimal_clocks_and_invalidation(tmp_path, force):
    if not hasattr(getattr(native, "ONPForceContext", object), "sampled_history"):
        pytest.skip("requires sampled built-in force wheel")
    raw = _raw(tmp_path, dt=0.6, substep=0.03, duration=8.4)
    orbit = raw["simulator"]["dynamics"]["orbit"]
    if force == "zonal":
        orbit.update({"j2": True, "j3": True, "j4": True})
    else:
        orbit.update({"drag": True, "drag_frame_model": "simple"})
        raw["simulator"]["initial_jd_utc"] = 2459669.5
        raw["simulator"]["environment"] = {"atmosphere_model": "exponential"}
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        engine.sim_substep_s = 0.1
        for _ in range(3):
            engine.step()
        engine.apply_impulse("satellite", [0.2, -0.1, 0.05], maneuver_id="sampled_force")
        agent = engine.agents["satellite"]
        agent.dynamics = replace(agent.dynamics, cd=agent.dynamics.cd * 1.01)
        _finish(engine)
    np.testing.assert_array_equal(batched.truth_hist["satellite"], scalar.truth_hist["satellite"])
    np.testing.assert_array_equal(batched.t_s, scalar.t_s)
    assert batched.impulsive_maneuvers == scalar.impulsive_maneuvers
    assert 2 <= batched.satellite_stepper.passive_history.preparation_count <= 3
    assert batched.satellite_stepper.passive_history.consumed_samples == batched.current_index


def test_callable_environment_excludes_speculative_builtin_forces(tmp_path):
    raw = _raw(tmp_path)
    raw["simulator"]["dynamics"]["orbit"].update({"j3": True, "drag": True, "drag_frame_model": "simple"})
    raw["simulator"]["initial_jd_utc"] = 2459669.5
    raw["simulator"]["environment"] = {"density_kg_m3": 1e-12}
    engine = _engine(raw)
    engine.base_environment["custom_model"] = lambda: None
    engine.step()
    assert engine.satellite_stepper.passive_history.preparation_count == 0


def test_zonal_signature_binds_order_gravity_and_cadence_without_irrelevant_env(tmp_path):
    raw = _raw(tmp_path, dt=1.0, substep=0.25, duration=20.0)
    raw["simulator"]["dynamics"]["orbit"].update({"j2": True, "j3": True, "j4": True})
    batched, scalar = _engine(raw), _engine(raw, batch=False)
    for engine in (batched, scalar):
        engine.step()
        # Zonal forces never evaluate weather/ephemeris fields or callbacks.
        engine.base_environment["unused_density_callback"] = lambda: None
        engine.step()
        agent = engine.agents["satellite"]
        agent.dynamics = replace(agent.dynamics, mu_km3_s2=agent.dynamics.mu_km3_s2 * 1.00001)
        engine.step()
        agent.dynamics.orbit_propagator.plugins = [j4_plugin, j2_plugin, j3_plugin]
        engine.step()
        agent.dynamics.orbit_propagator.plugins = [j3_plugin, j2_plugin]
        for _ in range(3):
            engine.step(dt_s=0.5)
        _finish(engine)
    np.testing.assert_array_equal(batched.truth_hist["satellite"], scalar.truth_hist["satellite"])
    np.testing.assert_array_equal(batched.t_s, scalar.t_s)
    assert 5 <= batched.satellite_stepper.passive_history.preparation_count <= 6
    assert batched.satellite_stepper.passive_history.consumed_samples == batched.current_index


def test_callable_equality_cannot_impersonate_builtin_j2(tmp_path):
    engine = _engine(_raw(tmp_path, duration=2.0, dt=1.0))
    calls = []

    class Force:
        def __eq__(self, other):
            return True

        def __call__(self, time_s, state, env, context):
            calls.append(time_s)
            return np.zeros(3)

    engine.agents["satellite"].dynamics.orbit_propagator.plugins = [Force()]
    # Definition uses identity; do not run the unrelated scalar propagator's
    # own force dispatch with this deliberately unusual comparison behavior.
    cache = engine.satellite_stepper.passive_history
    truth = engine.agents["satellite"].truth
    assert cache._definition(engine.agents["satellite"], truth) is None
    assert calls == []


def test_nonuniform_native_kernel_matches_direct_configured_rk4():
    widths = np.array([0.3, 0.3, 0.1, 0.3, 0.05], dtype="<f8")
    initial = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])
    raw = native.propagate_passive_sampled_eci_bytes(initial.tolist(), widths.tobytes(), [3, 5], 398600.4418, False)
    rows = np.frombuffer(raw, dtype="<f8").reshape(3, 6)
    scalar = OrbitPropagator(numeric_backend="rust")
    state, time_s = initial, 0.0
    for index, h in enumerate(widths):
        state = scalar.propagate(
            x_eci=state, t_s=time_s, dt_s=float(h), env={},
            ctx=OrbitContext(398600.4418, 100.0, 1.0, 2.2, 1.2),
            command_accel_eci_km_s2=np.zeros(3),
        )
        time_s += float(h)
        if index == 2:
            np.testing.assert_array_equal(rows[1], state)
    np.testing.assert_array_equal(rows[2], state)


@pytest.mark.skipif(not hasattr(native, "cr3bp_sampled_history_bytes"), reason="requires sampled CR3BP wheel")
def test_cr3bp_batch_retains_scalar_history_cadence_and_callbacks(tmp_path):
    raw = _raw(tmp_path, duration=1200.0, dt=60.0, substep=12.0)
    raw["objects"]["satellite"]["initial_state"] = {"cr3bp_halo": {"family": "l1_northern"}}
    raw["simulator"]["termination"] = {"earth_impact_enabled": False}
    raw["simulator"]["dynamics"]["orbit"].update({"model": "cr3bp", "cr3bp_system": "earth_moon"})
    callbacks = []
    batched = _finish(_engine(raw, callback=lambda step, _: callbacks.append(step)))
    scalar = _finish(_engine(raw, batch=False))
    np.testing.assert_array_equal(batched.truth_hist["satellite"], scalar.truth_hist["satellite"])
    np.testing.assert_array_equal(batched.t_s, scalar.t_s)
    assert callbacks == list(range(batched.current_index + 1))
    assert batched.satellite_stepper.passive_history.preparation_count == 1
    assert batched.satellite_stepper.passive_history.consumed_samples == batched.current_index


@pytest.mark.parametrize("deep_space", [False, True])
def test_ogp_batch_retains_exact_history_and_sample_callbacks(tmp_path, deep_space):
    from sim.tests.test_tle_initialization import (
        DEEP_SPACE_LINE1,
        DEEP_SPACE_LINE2,
        _sgp4_config,
    )

    raw = _sgp4_config(output_frame="teme")
    raw["objects"] = {key: raw.pop(key) for key in ("rocket", "chaser", "target")}
    raw["outputs"]["output_dir"] = str(tmp_path)
    raw["objects"]["target"]["general"]["numeric_backend"] = "rust"
    raw["simulator"].update({"duration_s": 1800.0, "dt_s": 60.0})
    if deep_space:
        raw["objects"]["target"]["initial_state"]["tle"] = {"line1": DEEP_SPACE_LINE1, "line2": DEEP_SPACE_LINE2}
    callbacks = []
    batched = _finish(_engine(raw, callback=lambda step, _: callbacks.append(step)))
    scalar = _finish(_engine(raw, batch=False))
    np.testing.assert_array_equal(batched.truth_hist["target"], scalar.truth_hist["target"])
    np.testing.assert_array_equal(batched.t_s, scalar.t_s)
    assert callbacks == list(range(batched.current_index + 1))
    assert batched.satellite_stepper.passive_history.preparation_count == 1
    assert batched.satellite_stepper.passive_history.consumed_samples == batched.current_index


@pytest.mark.parametrize("kernel", ["zonal", "force_plan"])
@pytest.mark.parametrize("method", ["rkf78", "dopri5"])
def test_adaptive_history_matches_scalar_on_nested_epoch_rounding(kernel, method):
    from sim.dynamics.model import OrbitalAttitudeDynamics

    initial = [7000.0, 0.0, 0.0, 0.0, 7.5, 1.0]
    ctx = OrbitContext(398600.4418, 100.0)
    prop = OrbitPropagator(numeric_backend="rust", integrator=method)
    widths = OrbitalAttitudeDynamics._substep_sequence(600.0, 120.1)
    times, expected_info, expected_states = [], [], [initial]
    state = initial
    for start in (86400.0, 87000.0):
        clock = start
        for width in widths:
            times.append(clock)
            state = prop.propagate(state, width, clock, np.zeros(3), {}, ctx)
            info = prop.last_adaptive_step_info
            expected_info.append([
                info.accepted_steps, info.rejected_steps, info.attempted_steps,
                info.min_step_s, info.max_step_s, info.final_step_s,
                info.suggested_next_step_s, info.max_error_ratio,
            ])
            clock += width
        expected_states.append(state)
    # The last inner step ends at 87000.00000000003 on the first pass.
    assert times[len(widths) - 1] + widths[-1] > 87000.0 + 1e-12
    times_raw = np.asarray(times, dtype="<f8").tobytes()
    widths_raw = np.asarray(2 * widths, dtype="<f8").tobytes()
    ends = [len(widths), 2 * len(widths)]
    if kernel == "zonal":
        if not hasattr(native, "propagate_adaptive_sampled_eci_bytes"):
            pytest.skip("requires adaptive sampled history kernel")
        states, diagnostics = native.propagate_adaptive_sampled_eci_bytes(
            initial, times_raw, widths_raw, ends, ctx.mu_km3_s2, [],
            prop.adaptive_atol, prop.adaptive_rtol, None, int(method == "dopri5"),
        )
    else:
        if not hasattr(getattr(native, "ONPForceContext", object), "sampled_adaptive_history"):
            pytest.skip("requires a sampled adaptive force-plan wheel")
        context = native.ONPForceContext([], [ctx.mu_km3_s2] + [0.0] * 14, 0, (0, 0), [])
        states, diagnostics = context.sampled_adaptive_history(
            initial, times_raw, widths_raw, ends, [0.0] * 3,
            prop.adaptive_atol, prop.adaptive_rtol, None, method, lambda *_: [0.0] * 19,
        )
    np.testing.assert_array_equal(np.frombuffer(states, dtype="<f8").reshape(-1, 6), expected_states)
    np.testing.assert_array_equal(np.frombuffer(diagnostics, dtype="<f8").reshape(-1, 8), expected_info)


def test_adaptive_block_info_preserves_first_extrema_and_last_suggestions():
    from sim.execution.passive_history import _adaptive_block_info

    rows = np.tile([2., 1., 3., 1., 10., 2., 3., -0.], (23, 1))
    rows[3, 3] = -0.
    rows[6, 3] = 0.
    rows[7, 4] = 12.
    rows[10, 7] = 0.
    rows[-1, 5:7] = [0.125, 0.25]
    info = _adaptive_block_info("rkf78", rows)
    assert info.method == "rkf78"
    assert (info.accepted_steps, info.rejected_steps, info.attempted_steps) == (46, 23, 69)
    assert info.min_step_s == 0. and np.signbit(info.min_step_s)
    assert info.max_step_s == 12.
    assert info.max_error_ratio == 0. and np.signbit(info.max_error_ratio)
    assert (info.final_step_s, info.suggested_next_step_s) == (0.125, 0.25)


@pytest.mark.parametrize(("column", "value"), [(2, 0.), (3, np.nan), (7, np.inf), (0, 1e30)])
def test_adaptive_block_info_defers_irregular_rows_to_scalar_path(column, value):
    from sim.execution.passive_history import _adaptive_block_info

    rows = np.ones((23, 8))
    rows[11, column] = value
    assert _adaptive_block_info("dopri5", rows) is None


@pytest.mark.parametrize("helper", ["_trajectory_only_interval_widths", "_orbit_substep_schedule"])
def test_serial_schedule_reuse_keeps_lists_private_and_binds_clocks(monkeypatch, helper):
    from types import SimpleNamespace

    import sim.execution.passive_history as history
    from sim.core.models import StateTruth
    from sim.execution.passive_history import PassiveHistoryCache

    cache = PassiveHistoryCache(SimpleNamespace(agents={"first": None, "second": None}))
    definition = (None,) * 4 + (0.7, 0.1, 0.03, 21.0)

    def schedule(owner, clock=0., params=definition, stop=0.7):
        state = StateTruth(np.zeros(3), np.zeros(3), np.zeros(4), np.zeros(3), 100., clock)
        return owner._schedule(params, state, 0., stop)

    first = schedule(cache)
    saved = cache._last_schedule
    second = schedule(cache)
    assert saved is not None and saved is cache._last_schedule
    assert first == second
    for field in ("widths", "times", "ends", "intervals", "truth_times"):
        getattr(first, field).clear()
    assert schedule(cache) == second == schedule(PassiveHistoryCache(cache.engine))
    negative_zero = schedule(cache, -0.)
    assert np.signbit(negative_zero.truth_times[0]) and np.signbit(negative_zero.times[0])

    for params in (
        dict(clock=86400.),
        dict(params=definition[:5] + (0.2, 0.03, 21.0)),
        dict(params=definition[:6] + (0.05, 21.0)),
        dict(params=definition[:7] + (2.35,)),
        dict(stop=0.25),
    ):
        schedule(cache)
        assert schedule(cache, **params) == schedule(PassiveHistoryCache(cache.engine), **params)
    cache.max_steps = 60
    bounded = schedule(cache)
    assert bounded == schedule(cache) and 0 < len(bounded.ends) < len(second.ends)
    assert len(bounded.intervals) == len(bounded.ends)
    cache.max_steps = 1
    assert schedule(cache) is None

    def reject(*_args):
        raise RuntimeError("patched split")

    cache.max_steps = 60
    monkeypatch.setattr(history, helper, reject)
    with pytest.raises(RuntimeError, match="patched split"):
        schedule(cache)


@pytest.mark.parametrize("override", ["instance", "class"])
def test_custom_outer_intervals_can_mutate_and_reuse_rows(monkeypatch, override):
    from types import SimpleNamespace

    from sim.core.models import StateTruth
    from sim.execution.passive_history import PassiveHistoryCache

    cache = PassiveHistoryCache(SimpleNamespace(agents={"first": None, "second": None}))
    state = StateTruth(np.zeros(3), np.zeros(3), np.zeros(4), np.zeros(3), 100., 0.)
    definition = (None,) * 4 + (1., 1., 1., 1.)
    intervals = [[0., 1.]]
    target = cache if override == "instance" else PassiveHistoryCache
    monkeypatch.setattr(target, "_outer_intervals", lambda *_args: intervals)
    first = cache._schedule(definition, state, 0., 1.)
    intervals[0][1] = 0.5
    second = cache._schedule(definition, state, 0., 1.)
    assert first.widths == [1.] and second.widths == [0.5]
    assert second.truth_times == [0., 0.5]
    assert first.intervals is second.intervals is intervals


def test_shared_passive_splits_match_individual_histories_across_cadence_changes(tmp_path):
    if not hasattr(native, "propagate_adaptive_sampled_eci_bytes"):
        pytest.skip("requires adaptive sampled history kernel")
    raw = _raw(tmp_path, j2=True, dt=0.6, substep=0.03, duration=6.)
    raw["objects"]["other"] = deepcopy(raw["objects"]["satellite"])
    raw["objects"]["other"]["initial_state"]["position_eci_km"][0] += 12.
    fleet = _engine(raw)
    separate = {
        aid: _engine({**raw, "objects": {aid: obj}})
        for aid, obj in raw["objects"].items()
    }
    for engine in (fleet, *separate.values()):
        engine.sim_substep_s = 0.1
        if "other" in engine.agents:
            engine.agents["other"].dynamics.orbit_propagator.integrator = "dopri5"
    for cadence in (0.6, 0.6, 0.25, 0.25, 0.6):
        fleet.step(dt_s=cadence)
        for aid, engine in separate.items():
            engine.step(dt_s=cadence)
            assert (
                fleet.truth_hist[aid][fleet.current_index].tobytes()
                == engine.truth_hist[aid][engine.current_index].tobytes()
            )
            actual = fleet.agents[aid].dynamics.orbit_propagator
            expected = engine.agents[aid].dynamics.orbit_propagator
            # Speculative adaptive preparation can defer to ordinary stepping
            # at a cadence change. Match the independent dispatch at every step.
            assert actual.last_numeric_path == expected.last_numeric_path
            if fleet.current_index == 1:
                assert actual.last_numeric_path == "rust_native_passive_history"
            assert actual.adaptive_step_info == expected.adaptive_step_info
            assert actual._rkf78_h_next == expected._rkf78_h_next
