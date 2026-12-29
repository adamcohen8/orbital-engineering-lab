"""Ordered precision force fusion, callback parity, and compatibility policy."""
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.frames import FrameContext
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin, srp_plugin
from sim.dynamics.orbit.rust_force_plan import force_codes, immutable_builtin_plan_signature, make_plan
from sim.pro_perturbations.earth_radiation import EarthRadiationPressure
from sim.pro_perturbations.ocean_tides import OceanTides
from sim.pro_perturbations.schwarzschild import SchwarzschildAcceleration
from sim.pro_perturbations.solid_earth_tides import SolidEarthTides

ROOT = Path(__file__).resolve().parents[2]
X = np.array([7000., 100., 400., -0.2, 7.4, 0.8])
CTX = OrbitContext(398600.4418, 300., area_m2=4., cr=1.2)
ENV = dict(jd_utc_start=2459669.5, sun_pos_eci_km=np.array([1.49e8, 2.e6, -1.e6]), moon_pos_eci_km=np.array([3.7e5, -8.e4, 3.e4]))


@pytest.fixture(autouse=True)
def native():
    module = pytest.importorskip("oel_rust_orbit")
    if getattr(module, "ONP_PRECISION_FORCE_PLAN_VERSION", 0) != 1:
        pytest.skip("native extension predates precision force plan")
    return module


def models():
    frame = FrameContext(model="iau76_80_eop", jd_utc_start=2459669.5, dut1_s=-0.0992395, dat_s=37., xp_arcsec=.043546, yp_arcsec=.424847)
    return [EarthRadiationPressure(frame, quadrature_order=8), SchwarzschildAcceleration(),
            SolidEarthTides(frame, "tide_free"), OceanTides(frame, str(ROOT / "sim/dynamics/orbit/data/ocean_tide_synthetic.txt"), degree=2, order=2)]


@pytest.mark.parametrize("mask", range(1, 16))
def test_every_precision_subset_and_builtin_mix_preserves_callback_trajectory(mask):
    forces = [f for i, f in enumerate(models()) if mask & (1 << i)]
    forces = [j2_plugin, *forces, srp_plugin]
    fused = OrbitPropagator(numeric_backend="rust", plugins=forces)
    callback = OrbitPropagator(numeric_backend="rust", plugins=forces)
    x, y = X.copy(), X.copy()
    for time in [0., 10., 20.]:
        x = fused.propagate(x, 10., time, np.zeros(3), dict(ENV), CTX)
        y = callback.propagate(y, 10., time, np.zeros(3), dict(ENV, _rust_precision_force_plan_disabled=True), CTX)
        np.testing.assert_allclose(x, y, rtol=0., atol=2e-11)
        assert fused.last_numeric_path == "rust_native_force_plan"
        assert callback.last_numeric_path == "rust_python_force_callback"


@pytest.mark.parametrize("integrator", ["rk4", "rkf78", "dopri5"])
def test_reordered_duplicate_models_and_integrators(integrator):
    f = models()
    forces = [f[3], f[0], j2_plugin, f[2], f[1], f[0]]
    prop = OrbitPropagator(numeric_backend="rust", integrator=integrator, plugins=forces)
    reference = OrbitPropagator(numeric_backend="rust", integrator=integrator, plugins=forces)
    actual = prop.propagate(X, 60., 0., np.zeros(3), dict(ENV), CTX)
    expected = reference.propagate(X, 60., 0., np.zeros(3), dict(ENV, _rust_precision_force_plan_disabled=True), CTX)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-11)
    assert prop.last_numeric_path == "rust_native_force_plan"


def test_fused_history_calls_no_python_force_kernels():
    forces = models()
    prop = OrbitPropagator(numeric_backend="rust", plugins=forces)
    reference = OrbitPropagator(numeric_backend="rust", plugins=forces)
    history = [X.copy()]
    for i in range(6):
        history.append(reference.propagate(history[-1], 10., i * 10., np.zeros(3), dict(ENV, _rust_precision_force_plan_disabled=True), CTX))
    from contextlib import ExitStack
    with ExitStack() as stack:
        for cls in (EarthRadiationPressure, SchwarzschildAcceleration, SolidEarthTides, OceanTides):
            stack.enter_context(patch.object(cls, "__call__", side_effect=AssertionError("Python force was dispatched")))
        actual = prop.try_propagate_fixed_steps(X, 10., 6, 0., np.zeros(3), dict(ENV), CTX, sample_stride=1)
    assert prop.last_numeric_path == "rust_native_force_plan_history"
    np.testing.assert_allclose(actual, history, rtol=0., atol=2e-11)
    restored = pickle.loads(pickle.dumps(prop))
    assert restored._rust_force_context_cache is None
    np.testing.assert_array_equal(restored.try_propagate_fixed_steps(X, 10., 6, 0., np.zeros(3), dict(ENV), CTX, sample_stride=1), actual)


def test_older_extensions_custom_classes_and_python_backend_keep_callback():
    import sim.rust_environment_backend as adapter
    prop = OrbitPropagator(numeric_backend="rust", plugins=models())
    with patch.object(adapter, "supports_precision_force_plan", return_value=False):
        assert force_codes(prop, ENV) is None
        assert prop.try_propagate_fixed_steps(X, 10., 1, 0., np.zeros(3), dict(ENV), CTX) is None
        prop.propagate(X, 10., 0., np.zeros(3), dict(ENV), CTX)
        assert prop.last_numeric_path == "rust_python_force_callback"
    with patch.object(adapter, "supports_precision_force_plan", create=False):
        del adapter.supports_precision_force_plan
        assert force_codes(prop, ENV) is None
    class Custom(SchwarzschildAcceleration):
        def __call__(self, *args):
            return np.array([1e-8, 0., 0.])
    prop.plugins = [Custom()]
    assert force_codes(prop, ENV) is None
    python = OrbitPropagator(numeric_backend="python", plugins=models())
    assert python.try_propagate_fixed_steps(X, 10., 1, 0., np.zeros(3), dict(ENV), CTX) is None


def test_native_metadata_and_specification_errors_fail_closed(native):
    prop = OrbitPropagator(numeric_backend="rust", plugins=models())
    *_, stage, context = make_plan(prop, X, 0., dict(ENV), CTX)
    row = stage(0., X)
    for bad in [row[:19], row[:-1], [np.nan] + row[1:]]:
        with pytest.raises(ValueError):
            context.acceleration(X.tolist(), bad, [0., 0., 0.])
    with pytest.raises(ValueError, match="precision specifications"):
        native.ONPForceContext([10], [398600.4418] + [1.] * 14, 0, (0, 0), [])
    with pytest.raises(ValueError):
        native.ONPForceContext([10], [398600.4418] + [1.] * 14, 0, (0, 0), [], [(10, [1.], [])])


def test_zero_radiation_skips_missing_frame_and_ephemeris_resources():
    frame = FrameContext(model="iau76_80_eop", jd_utc_start=2459669.5, eop_path="missing-eop-file")
    prop = OrbitPropagator(numeric_backend="rust", plugins=[EarthRadiationPressure(frame, area_m2=0., quadrature_order=8)])
    result = prop.propagate(X, 10., 0., np.zeros(3), {}, CTX)
    reference = OrbitPropagator(numeric_backend="rust")
    np.testing.assert_array_equal(result, reference.propagate(X, 10., 0., np.zeros(3), {}, CTX))


def test_precision_source_checks_only_gate_immutable_tables():
    from sim.dynamics.orbit import rust_precision_force_plan as precision

    def base(time, state):
        return [0.0] * 19

    forces = [SchwarzschildAcceleration()]
    with patch.object(precision, "Path", side_effect=AssertionError("unexpected source lookup")):
        ordinary = precision.wrap_stages(base, forces, ENV, CTX)
    assert not hasattr(ordinary, "_oel_time_only_key")
    sampled = precision.wrap_stages(base, forces, ENV, CTX, immutable_resources=())
    assert sampled._oel_time_only_resources == ()
    assert sampled._oel_time_only_key[0] is base
    assert ordinary(1.0, X) == sampled(1.0, X)
    with patch.object(precision, "resolve_sun_moon_positions"):
        hooked = precision.wrap_stages(base, forces, ENV, CTX, immutable_resources=())
    assert not hasattr(hooked, "_oel_time_only_key")
    assert ordinary(1.0, X) == hooked(1.0, X)


def test_sun_only_precision_rows_ignore_unneeded_moon_history():
    from sim.dynamics.orbit import rust_precision_force_plan as precision
    from sim.pro_perturbations.ecom import ECOM2Radiation

    frame = FrameContext(jd_utc_start=2459669.5)
    env = {
        "sun_pos_eci_km": np.array([1.49e8, 2.e6, -1.e6]),
        "moon_ephemeris_time_s": np.array([0.0, 1.0]),
        "moon_ephemeris_eci_km": np.array([[3.7e5, -8.e4, 3.e4], [3.7e5, -8.e4, 3.e4]]),
    }

    def base(_time, _state):
        return [0.0] * 19

    plugins = [
        EarthRadiationPressure(frame, quadrature_order=8),
        ECOM2Radiation((-1.2e-10, 2e-12, -3e-12, 4e-12, 5e-12, -6e-12, 7e-12)),
    ]
    for plugin in plugins:
        row = precision.wrap_stages(base, [plugin], env, CTX)(10.0, X)
        assert np.all(np.isfinite(row))


@pytest.mark.parametrize("model", ["ecom2", "albedo"])
def test_precision_radiation_uses_sampled_sun_with_live_stage_adapter(model):
    from sim.pro_perturbations.ecom import ECOM2Radiation

    def unused_provider(*args):
        raise AssertionError("sampled vectors take precedence over the live provider")

    # The callable keeps stage preparation on the general adapter. Only the
    # precision force needs the Sun, and the sampled history puts it on -X.
    env = dict(ENV, ephemeris_callable=unused_provider, sun_ephemeris_time_s=[0., 60.],
               sun_ephemeris_eci_km=[[-1.4e8, 0., 0.], [-1.4e8, 0., 0.]])
    frame = FrameContext(jd_utc_start=ENV["jd_utc_start"])
    plugin = (ECOM2Radiation((-1.e-10, 0., 0., 0., 0., 0., 0.)) if model == "ecom2"
              else EarthRadiationPressure(frame, infrared=False, quadrature_order=8))
    prop = OrbitPropagator(numeric_backend="rust", plugins=[plugin])
    *_, stage, context = make_plan(prop, X, 0., env, CTX)
    sampled = {k: v for k, v in env.items() if k != "sun_pos_eci_km"}
    *_, reference, other = make_plan(prop, X, 0., sampled, CTX)
    np.testing.assert_array_equal(
        context.acceleration(X.tolist(), stage(30., X), [0.] * 3),
        other.acceleration(X.tolist(), reference(30., X), [0.] * 3),
    )
    with pytest.raises(ValueError, match="outside supplied coverage"):
        stage(61., X)


@pytest.mark.parametrize("force, body", [
    ("solid", "moon"), ("solid", "sun"), ("radiation", "sun"), ("ecom", "sun"),
])
def test_precision_adapter_prefers_sampled_bodies_over_fixed_positions(native, force, body):
    from sim.pro_perturbations.ecom import ECOM2Radiation

    if force == "ecom" and getattr(native, "ONP_ECOM2_VERSION", 0) != 1:
        pytest.skip("installed wheel predates ECOM2")
    plugin = {
        "solid": models()[2],
        "radiation": models()[0],
        "ecom": ECOM2Radiation((-1.2e-10, 2e-12, -3e-12, 4e-12, 5e-12, -6e-12, 7e-12)),
    }[force]
    prop = OrbitPropagator(numeric_backend="rust", plugins=[plugin])
    # A provider keeps stage preparation on the Python adapter. Explicit
    # positions and sampled histories have precedence over this provider.
    env = dict(ENV, ephemeris_callable=lambda *_: pytest.fail("unexpected provider call"))
    fixed = env[f"{body}_pos_eci_km"]
    env[f"{body}_ephemeris_time_s"] = [0., 10.]
    env[f"{body}_ephemeris_eci_km"] = [fixed, np.roll(fixed, 1)]
    *_, stage, plan = make_plan(prop, X, 0., env, CTX)
    expected = prop.acceleration_at(x_eci=X, t_s=10., command_accel_eci_km_s2=np.zeros(3), env=env, ctx=CTX)
    actual = plan.acceleration(X, stage(10., X), [0.] * 3)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-17)
    with pytest.raises(ValueError, match=f"{body} ephemeris time .*outside supplied coverage"):
        stage(11., X)


def test_context_refresh_and_speculative_signature_bind_model_settings():
    forces = models()
    prop = OrbitPropagator(numeric_backend="rust", plugins=forces)
    a = make_plan(prop, X, 0., dict(ENV), CTX)[-1]
    assert make_plan(prop, X, 0., dict(ENV), CTX)[-1] is a
    changed = OrbitContext(398600.4418, 300., area_m2=8., cr=1.2)
    assert make_plan(prop, X, 0., dict(ENV), changed)[-1] is not a
    first = immutable_builtin_plan_signature(prop, ENV, CTX)
    assert first is not None
    prop.plugins = list(reversed(forces))
    assert immutable_builtin_plan_signature(prop, ENV, CTX) != first


@pytest.mark.parametrize("integrator", ["rk4", "rkf78", "dopri5"])
def test_nonuniform_sampled_histories_match_callback_states(integrator):
    prop = OrbitPropagator(numeric_backend="rust", integrator=integrator, plugins=models())
    reference = OrbitPropagator(numeric_backend="rust", integrator=integrator, plugins=models())
    widths = [.3, .7, 1.1]
    times = [0., .3, 1.]
    rows = [X.copy()]
    current = X.copy()
    for i, (time, width) in enumerate(zip(times, widths, strict=True)):
        current = reference.propagate(current, width, time, np.zeros(3), dict(ENV, _rust_precision_force_plan_disabled=True), CTX)
        if i in (0, 2):
            rows.append(current)
    if integrator == "rk4":
        actual = prop.try_propagate_sampled_steps(X, widths, [1, 3], 0., np.zeros(3), dict(ENV), CTX, step_times=times)
    else:
        actual, infos = prop.try_propagate_adaptive_sampled_steps(X, widths, [1, 3], 0., np.zeros(3), dict(ENV), CTX, step_times=times)
        assert len(infos) == 3
    np.testing.assert_allclose(actual, rows, rtol=0., atol=2e-11)


def test_model_specific_frames_and_tide_options_match_callback():
    from dataclasses import replace
    forces = models()
    older = replace(forces[0].frames, jd_utc_start=2455197.5, dut1_s=.1, xp_arcsec=.09, yp_arcsec=-.02)
    forces[0] = replace(forces[0], frames=older, albedo=False, area_m2=12.)
    forces[2] = replace(forces[2], frames=older, tide_system="zero_tide", pole_tide=False)
    forces[3] = replace(forces[3], order=0, pole_tide=False)
    prop = OrbitPropagator(numeric_backend="rust", plugins=forces)
    reference = OrbitPropagator(numeric_backend="rust", plugins=forces)
    actual = prop.propagate(X, 60., 20., np.zeros(3), dict(ENV), CTX)
    expected = reference.propagate(X, 60., 20., np.zeros(3), dict(ENV, _rust_precision_force_plan_disabled=True), CTX)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-11)


def test_exact_frame_cache_refreshes_on_atomic_replacement_and_deletion(tmp_path):
    import os
    from dataclasses import replace
    eop = tmp_path / "eop.txt"
    text = "VERSION test\nNUM_OBSERVED_POINTS 2\n2024 01 01 60310.0 0.10 0.20 0.30 0 0 0 0 0 37\n2024 01 02 60311.0 0.11 0.21 0.31 0 0 0 0 0 37\n"
    eop.write_text(text)
    frame = FrameContext(model="iau76_80_eop", jd_utc_start=2460310.5, eop_path=str(eop))
    forces = [replace(f, frames=frame) if hasattr(f, "frames") else f for f in models()]
    prop = OrbitPropagator(numeric_backend="rust", plugins=forces)
    *_, stage, context = make_plan(prop, X, 0., dict(ENV), CTX)
    original = stage(0., X)
    metadata = eop.stat()
    replacement = tmp_path / "new.txt"
    replacement.write_text(text.replace("0.30", "0.80"))
    os.utime(replacement, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    os.replace(replacement, eop)
    changed = stage(0., X)
    assert original != changed
    fresh = make_plan(OrbitPropagator(numeric_backend="rust", plugins=forces), X, 0., dict(ENV), CTX)
    np.testing.assert_array_equal(changed, fresh[5](0., X))
    eop.unlink()
    with pytest.raises(FileNotFoundError):
        stage(0., X)


@pytest.mark.parametrize("integrator", ["rk4", "rkf78", "dopri5"])
def test_stage_callback_errors_are_preserved(integrator):
    prop = OrbitPropagator(numeric_backend="rust", integrator=integrator, plugins=[models()[0]])
    def broken(*args):
        raise LookupError("ephemeris unavailable")
    with pytest.raises(LookupError, match="ephemeris unavailable"):
        prop.propagate(X, 10., 0., np.zeros(3), {"ephemeris_callable": broken}, CTX)


def test_ocean_history_refuses_stale_plugin_coefficients(tmp_path):
    import os
    from dataclasses import replace

    if os.name != "posix":
        pytest.skip("requires native POSIX resource snapshots")
    plugin = models()[3]
    path = tmp_path / "ocean.txt"
    path.write_bytes(Path(plugin.coeff_path).read_bytes())
    ocean = replace(plugin, coeff_path=str(path))
    prop = OrbitPropagator(numeric_backend="rust", plugins=[ocean])
    args = (X, 10., 3, 0., np.zeros(3), dict(ENV), CTX)
    prop.try_propagate_fixed_steps(*args, sample_stride=1)
    assert dict(prop.last_history_resource_sha256)[str(path)] == ocean.coefficient_sha256
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="Ocean tide coefficients changed"):
        prop.try_propagate_fixed_steps(*args, sample_stride=1)


@pytest.mark.parametrize("order", [(1, 3, 2), (2, 3), (3, 3), (2, 1, 3)])
@pytest.mark.parametrize("batched", [False, True, None], ids=["history", "batch", "live"])
def test_native_tide_stages_match_original_assembly_for_each_state(native, order, tmp_path, batched):
    import os

    from sim.dynamics.orbit import rust_precision_force_plan as precision
    from sim.dynamics.orbit.rust_force_plan import HistoryResources
    from sim.tests.test_de440_hpop import _constant_body, _light_payload_from_row

    if os.name != "posix" or not hasattr(native.ONPStageContext, "_with_tides"):
        pytest.skip("requires native tide preparation and guarded histories")
    plugins = models()
    if batched:
        from dataclasses import replace
        eop = tmp_path / "eop.txt"
        eop.write_text(
            "NUM_OBSERVED_POINTS 2\n"
            "2022 03 31 59669 0.04 0.42 -0.09 0 0.002 0.001 0 0 37\n"
            "2022 04 01 59670 0.05 0.43 -0.10 0 0.001 0.002 0 0 37\n"
        )
        frame = FrameContext(model="iau76_80_eop", jd_utc_start=2459669.5, eop_path=str(eop),
                             ddpsi_rad=1.e-9, ddeps_rad=-3.e-9)
        plugins[2:] = [replace(p, frames=frame) for p in plugins[2:]]
    prop = OrbitPropagator(numeric_backend="rust", plugins=[srp_plugin, *(plugins[i] for i in order)])
    row = np.zeros(900)
    row[:2] = [2459669., 2459701.]
    _constant_body(row, "earthmoon", (100., 200., 300.))
    _constant_body(row, "moon", (380000., 370000., 360000.))
    _constant_body(row, "sun", (1.49e8, 1.50e8, 1.51e8))
    path = tmp_path / "test_ephemeris.npz"
    np.savez_compressed(path, **_light_payload_from_row(row))
    env = dict(jd_utc_start=2459669.5, ephemeris_mode="de440", de440_coeff_path=str(path))
    history = HistoryResources() if batched is not None else None
    if batched:
        env["eop_path"] = str(eop)
        history.fixed_grid = (0., .5, 1026)
    active_env = dict(env)
    *_, packed, force = make_plan(prop, X, 0., active_env, CTX, history=history)
    if history is None:
        *_, guarded, _ = make_plan(prop, X, 0., dict(env), CTX, history=HistoryResources())
        if not hasattr(guarded, "_use_live_geometry"):
            pytest.skip("native extension predates live tide geometry")
    assert type(packed).__name__ == "TideStages"
    if batched and not hasattr(packed, "_set_tide_batch"):
        pytest.skip("native extension predates batched tides")
    if batched:
        before = precision._tide_frames.cache_info()
    # Disable admission through a live hook while keeping the same native base.
    with patch.object(precision, "eci_to_ecef_rotation_context", wraps=precision.eci_to_ecef_rotation_context):
        *_, reference, _ = make_plan(
            prop, X, 0., active_env, CTX, history=HistoryResources() if history is not None else None
        )
        assert type(reference).__name__ != "TideStages"
        probes = [(0., X), (5., X), (5., X * 1.001), (5.25, X), (5., X), (0., X)]
        if batched:
            probes.extend([(np.nextafter(5., 6.), X), (511.5, X), (512., X), (512.5, X), (513., X)])
        for t, x in probes:
            actual = packed(t, x)
            expected = reference(t, x)
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
            assert force.acceleration(x, actual, [0.] * 3) == force.acceleration(x, expected, [0.] * 3)
        if history is None:
            # The two RK4 midpoint evaluations share time but may see different live inputs.
            first = np.asarray(packed(5., X))
            active_env["spherical_harmonics_reference_radius_km"] = 6350.
            second = np.asarray(packed(5., X))
            assert first.tobytes() != second.tobytes()
            assert second.tobytes() == np.asarray(reference(5., X)).tobytes()
    if history is not None:
        history.verify()
    if batched:
        # Only the two blocks are needed. The off-grid probe and the
        # nextafter probe must go through the original scalar callback.
        after = precision._tide_frames.cache_info()
        assert after.hits + after.misses - before.hits - before.misses == 2


def test_exact_tide_block_versions_and_coverage(tmp_path):
    from dataclasses import replace

    from sim.dynamics.orbit import rust_precision_force_plan as precision

    path = tmp_path / "eop.txt"
    text = ("NUM_OBSERVED_POINTS 2\n"
            "2022 03 31 59669 0.04 0.42 -0.09 0 0.002 0.001 0 0 37\n"
            "2022 04 01 59670 0.05 0.43 -0.10 0 0.001 0.002 0 0 37\n")
    path.write_text(text)
    frame = FrameContext(model="iau76_80_eop", jd_utc_start=2459669.5, eop_path=str(path))
    inputs = np.zeros((3, 7))
    inputs[:, 0] = [0., .5, 86400.]

    def block(context=frame):
        return precision._tide_block(inputs.tobytes(), context, 6378., True)

    original = block()
    assert original is not None
    hits = precision._tide_frames.cache_info().hits
    inputs[:, 1] = 1.5e8
    assert block() != original
    assert precision._tide_frames.cache_info().hits == hits + 1
    inputs[:, 1] = 0.
    path.write_text(text.replace("0.04", "0.14"))
    assert block() != original
    inputs[-1, 0] += 1.
    assert block() is None
    assert block(replace(frame, eop_extrapolation="hold")) is not None
    path.write_text(text.rstrip()[:-2] + "38\n")
    assert block(replace(frame, eop_extrapolation="hold")) is None


def test_radiation_only_sampled_table_tracks_de440_replacement(native, tmp_path):
    from sim.tests.test_de440_hpop import _constant_body, _light_payload_from_row

    if not hasattr(native, "ONPImmutableStageTable"):
        pytest.skip("native extension predates immutable stages")
    path = tmp_path / "ephemeris.npz"
    row = np.zeros(900)
    row[:2] = [2459669., 2459701.]
    _constant_body(row, "earthmoon", (100., 200., 300.))
    _constant_body(row, "moon", (380000., 370000., 360000.))
    _constant_body(row, "sun", (1.49e8, 1.50e8, 1.51e8))
    np.savez_compressed(path, **_light_payload_from_row(row))
    env = dict(jd_utc_start=2459669.5, ephemeris_mode="de440", de440_coeff_path=str(path),
               _precision_immutable_sampled=True)
    force = models()[0]

    def sample(prop):
        return prop.try_propagate_sampled_steps(X, [30.], [1], 0., np.zeros(3), env, CTX)

    prop = OrbitPropagator(numeric_backend="rust", plugins=[force])
    original = sample(prop)
    _constant_body(row, "sun", (-1.49e8, -1.50e8, -1.51e8))
    np.savez_compressed(path, **_light_payload_from_row(row))
    updated = sample(prop)
    fresh = sample(OrbitPropagator(numeric_backend="rust", plugins=[force]))
    assert not np.array_equal(original, fresh)
    np.testing.assert_array_equal(updated, fresh)
