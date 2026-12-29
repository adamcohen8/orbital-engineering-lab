from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

from sim.acceleration.benchmarks import benchmark_attitude_kernel, benchmark_estimation_kernel, benchmark_orbit_kernel
from sim.acceleration.kernels.frames import (
    eci_relative_to_ric_rect_rva_kernel,
    ric_angular_rate_eci_from_rva_kernel,
    ric_curv_to_rect_kernel,
    ric_dcm_ir_from_rv_kernel,
    ric_rect_state_to_eci_rva_kernel,
    ric_rect_to_curv_kernel,
)
from sim.acceleration.kernels.geodesy import ecef_to_geodetic_deg_km_kernel
from sim.acceleration.kernels.orbit import (
    j2_accel_eci,
    j3_accel_eci,
    j4_accel_eci,
    rk4_zonal_step_state,
    two_body_accel_eci,
    zonal_accel_eci,
)
from sim.acceleration.kernels.reentry import (
    atmosphere_relative_velocity_eci_km_s_kernel,
    radial_altitude_km_kernel,
    reentry_scalar_metrics_kernel,
)
from sim.acceleration.settings import (
    ACCELERATION_ENV,
    acceleration_context_from_config,
    acceleration_settings_from_config,
    acceleration_settings_from_mode,
)
from sim.acceleration.warmup import warmup_acceleration
from sim.config import scenario_config_from_dict
from sim.core.models import Measurement, StateBelief
from sim.dynamics.attitude.rigid_body import (
    activate_attitude_guardrail_stats,
    get_attitude_guardrail_stats,
    new_attitude_guardrail_stats,
    propagate_attitude_exponential_map,
    reset_attitude_guardrail_stats,
)
from sim.dynamics.orbit.accelerations import OrbitContext, accel_j2, accel_two_body
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.dynamics.reentry import (
    ReentryConfig,
    ReentryObjectProperties,
    atmosphere_relative_velocity_eci_km_s,
    radial_altitude_km,
    reentry_metrics_for_state,
)
from sim.estimation.attitude_ekf import AttitudeEKFEstimator
from sim.estimation.orbit_ekf import OrbitEKFEstimator
from sim.utils.frames import (
    eci_relative_to_ric_rect,
    ric_angular_rate_eci_from_rv,
    ric_curv_to_rect,
    ric_dcm_ir_from_rv,
    ric_rect_state_to_eci,
    ric_rect_to_curv,
)
from sim.utils.geodesy import ecef_to_geodetic_deg_km, geodetic_to_ecef_km
from sim.utils.quaternion import normalize_quaternion


class TestAcceleration(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {ACCELERATION_ENV: ""}, clear=False)
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_acceleration_settings_from_config(self):
        cfg = scenario_config_from_dict({"simulator": {"acceleration": {"mode": "auto", "warmup": True}}})

        settings = acceleration_settings_from_config(cfg)

        self.assertEqual(settings.requested_mode, "auto")
        self.assertIn(settings.effective_backend, {"python", "numba"})

    def test_acceleration_config_can_lock_out_env_override(self):
        cfg = scenario_config_from_dict({"simulator": {"acceleration": {"mode": "off", "env_override": False}}})

        with patch.dict(os.environ, {ACCELERATION_ENV: "auto"}, clear=False):
            settings = acceleration_settings_from_config(cfg)

        self.assertEqual(settings.requested_mode, "off")
        self.assertFalse(settings.enabled)

    def test_selected_numba_backend_requires_a_successful_runtime_import(self):
        with (
            patch("sim.acceleration.settings.NUMBA_AVAILABLE", True),
            patch("sim.acceleration.settings._runtime_numba_available", return_value=False),
        ):
            settings = acceleration_settings_from_mode("numba", allow_env_override=False)

        self.assertEqual(settings.effective_backend, "python")
        self.assertFalse(settings.enabled)
        self.assertEqual(settings.reason, "numba requested but unavailable")

    def test_disabled_jit_does_not_advertise_numba_as_the_running_backend(self):
        from runpy import run_path
        from types import SimpleNamespace

        from sim.acceleration import optional

        disabled = SimpleNamespace(config=SimpleNamespace(DISABLE_JIT=1), njit=lambda **kwargs: lambda fn: fn)
        with patch.dict("sys.modules", {"numba": disabled}):
            module = run_path(optional.__file__)

        self.assertFalse(module["NUMBA_AVAILABLE"])
        self.assertEqual(module["acceleration_backend_name"](), "python")

    def test_orbit_kernels_match_baseline_accelerations(self):
        r = np.array([7000.0, -20.0, 30.0], dtype=float)

        np.testing.assert_allclose(two_body_accel_eci(r, EARTH_MU_KM3_S2), accel_two_body(r, EARTH_MU_KM3_S2))
        np.testing.assert_allclose(j2_accel_eci(r, EARTH_MU_KM3_S2), accel_j2(r, EARTH_MU_KM3_S2))

    def test_zonal_rk4_kernel_matches_python_propagator(self):
        x = np.array([7000.0, -20.0, 30.0, 0.0, 7.5, 0.01], dtype=float)
        command = np.array([0.0, 1.0e-9, 0.0], dtype=float)
        ctx = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
        baseline = OrbitPropagator(plugins=[j2_plugin], acceleration_mode="off", numeric_backend="python")
        accelerated = OrbitPropagator(plugins=[j2_plugin], acceleration_mode="auto", numeric_backend="python")
        native = OrbitPropagator(plugins=[j2_plugin], numeric_backend="rust")
        args = (x, 1.0, 0.0, command, {}, ctx)
        expected = baseline.propagate(*args)
        with patch("sim.dynamics.orbit.propagator.rk4_zonal_step_state", wraps=rk4_zonal_step_state) as step:
            actual = accelerated.propagate(*args)
        self.assertEqual(step.call_count, int(acceleration_settings_from_mode("auto").enabled))
        self.assertEqual(baseline.last_numeric_path, "python")
        self.assertEqual(accelerated.last_numeric_path, "python")
        np.testing.assert_allclose(native.propagate(*args), expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(native.last_numeric_path, "rust_native_zonal")
        direct = rk4_zonal_step_state(x, 1.0, command, EARTH_MU_KM3_S2, True, False, False)

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(direct, expected, rtol=1e-12, atol=1e-12)

    def test_fused_zonal_kernel_preserves_component_sum_exactly(self):
        r = np.array([7000.0, -1200.0, 900.0], dtype=float)
        expected = two_body_accel_eci(r, EARTH_MU_KM3_S2)
        expected += j2_accel_eci(r, EARTH_MU_KM3_S2)
        expected += j3_accel_eci(r, EARTH_MU_KM3_S2)
        expected += j4_accel_eci(r, EARTH_MU_KM3_S2)

        actual = zonal_accel_eci(r, EARTH_MU_KM3_S2, True, True, True)

        np.testing.assert_array_equal(actual, expected)

    def test_fused_zonal_rk4_preserves_legacy_step_exactly(self):
        x = np.array([7000.0, -1200.0, 900.0, 0.0, 7.4, 1.0], dtype=float)
        command = np.array([1.0e-9, -2.0e-9, 3.0e-9], dtype=float)

        def legacy_derivative(state: np.ndarray) -> np.ndarray:
            derivative = np.empty(6, dtype=float)
            derivative[:3] = state[3:]
            acceleration = two_body_accel_eci(state[:3], EARTH_MU_KM3_S2)
            acceleration += j2_accel_eci(state[:3], EARTH_MU_KM3_S2)
            acceleration += j3_accel_eci(state[:3], EARTH_MU_KM3_S2)
            acceleration += j4_accel_eci(state[:3], EARTH_MU_KM3_S2)
            derivative[3] = acceleration[0] + command[0]
            derivative[4] = acceleration[1] + command[1]
            derivative[5] = acceleration[2] + command[2]
            return derivative

        k1 = legacy_derivative(x)
        k2 = legacy_derivative(x + 0.5 * k1)
        k3 = legacy_derivative(x + 0.5 * k2)
        k4 = legacy_derivative(x + k3)
        expected = x + (1.0 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        actual = rk4_zonal_step_state(x, 1.0, command, EARTH_MU_KM3_S2, True, True, True)

        np.testing.assert_array_equal(actual, expected)

    def test_frame_kernels_match_baseline(self):
        r = np.array([7000.0, -20.0, 30.0], dtype=float)
        v = np.array([0.0, 7.5, 0.01], dtype=float)
        rel = np.array([0.1, -1.0, 0.05, 0.0, 0.0001, -0.00002], dtype=float)
        r0 = float(np.linalg.norm(r))

        np.testing.assert_allclose(ric_dcm_ir_from_rv_kernel(r, v), ric_dcm_ir_from_rv(r, v))
        np.testing.assert_allclose(ric_curv_to_rect_kernel(rel, r0), ric_curv_to_rect(rel, r0))
        np.testing.assert_allclose(ric_rect_to_curv_kernel(rel, r0), ric_rect_to_curv(rel, r0))

    def test_frame_wrappers_use_acceleration_without_changing_results(self):
        r = np.array([7000.0, -20.0, 30.0], dtype=float)
        v = np.array([0.0, 7.5, 0.01], dtype=float)
        chief = np.hstack((r, v))
        rel = np.array([0.1, -1.0, 0.05, 0.0, 0.0001, -0.00002], dtype=float)
        dep = ric_rect_state_to_eci(rel, r, v)
        r0 = float(np.linalg.norm(r))

        baseline = {
            "dcm": ric_dcm_ir_from_rv(r, v),
            "curv_to_rect": ric_curv_to_rect(rel, r0),
            "rect_to_curv": ric_rect_to_curv(rel, r0),
            "rect_state_to_eci": dep,
            "eci_relative": eci_relative_to_ric_rect(dep, chief),
        }

        with patch.dict(os.environ, {ACCELERATION_ENV: "auto"}, clear=False):
            np.testing.assert_allclose(ric_dcm_ir_from_rv(r, v), baseline["dcm"], atol=1.0e-12)
            np.testing.assert_allclose(ric_curv_to_rect(rel, r0), baseline["curv_to_rect"], atol=1.0e-12)
            np.testing.assert_allclose(ric_rect_to_curv(rel, r0), baseline["rect_to_curv"], atol=1.0e-12)
            np.testing.assert_allclose(ric_rect_state_to_eci(rel, r, v), baseline["rect_state_to_eci"], atol=1.0e-12)
            np.testing.assert_allclose(eci_relative_to_ric_rect(dep, chief), baseline["eci_relative"], atol=1.0e-12)

    def test_acceleration_aware_ric_wrappers_match_kernel_and_preserve_default_path(self):
        r = np.array([7000.0, -20.0, 30.0], dtype=float)
        v = np.array([0.0, 7.5, 0.01], dtype=float)
        a = np.array([1.0e-7, -2.0e-7, 1.0e-6], dtype=float)
        chief = np.hstack((r, v))
        rel = np.array([0.1, -1.0, 0.05, 0.0, 0.0001, -0.00002], dtype=float)

        with patch.dict(os.environ, {ACCELERATION_ENV: "off"}, clear=False):
            python_rate = ric_angular_rate_eci_from_rv(r, v, chief_accel_eci_km_s2=a)
            python_dep = ric_rect_state_to_eci(rel, r, v, chief_accel_eci_km_s2=a)
            python_relative = eci_relative_to_ric_rect(python_dep, chief, chief_accel_eci_km_s2=a)
            default_dep = ric_rect_state_to_eci(rel, r, v)
            zero_dep = ric_rect_state_to_eci(rel, r, v, chief_accel_eci_km_s2=np.zeros(3))

        with patch.dict(os.environ, {ACCELERATION_ENV: "auto"}, clear=False):
            accelerated_rate = ric_angular_rate_eci_from_rv(r, v, chief_accel_eci_km_s2=a)
            accelerated_dep = ric_rect_state_to_eci(rel, r, v, chief_accel_eci_km_s2=a)
            accelerated_relative = eci_relative_to_ric_rect(
                accelerated_dep,
                chief,
                chief_accel_eci_km_s2=a,
            )

        np.testing.assert_allclose(accelerated_rate, python_rate, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(accelerated_dep, python_dep, rtol=0.0, atol=1.0e-13)
        np.testing.assert_allclose(accelerated_relative, python_relative, rtol=0.0, atol=1.0e-13)
        np.testing.assert_allclose(ric_angular_rate_eci_from_rva_kernel(r, v, a), python_rate, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(ric_rect_state_to_eci_rva_kernel(rel, r, v, a), python_dep, rtol=0.0, atol=1.0e-13)
        np.testing.assert_allclose(eci_relative_to_ric_rect_rva_kernel(python_dep, chief, a), python_relative, rtol=0.0, atol=1.0e-13)
        np.testing.assert_allclose(zero_dep, default_dep, rtol=0.0, atol=1.0e-13)

    def test_frame_wrappers_follow_config_context(self):
        cfg = scenario_config_from_dict({"simulator": {"acceleration": {"mode": "auto"}}})
        settings = acceleration_settings_from_config(cfg)
        r = np.array([7000.0, -20.0, 30.0], dtype=float)
        v = np.array([0.0, 7.5, 0.01], dtype=float)
        sentinel = np.eye(3) * 2.0

        with acceleration_context_from_config(cfg):
            with patch("sim.utils.frames.ric_dcm_ir_from_rv_kernel", return_value=sentinel) as kernel:
                actual = ric_dcm_ir_from_rv(r, v)

        if settings.enabled:
            kernel.assert_called_once()
            np.testing.assert_allclose(actual, sentinel)
        else:
            kernel.assert_not_called()

    def test_reentry_kernels_match_baseline(self):
        r = np.array([6478.137, 0.0, 0.0], dtype=float)
        v = np.array([0.0, 7.7, 0.0], dtype=float)
        cfg = ReentryConfig(enabled=True, atmosphere_model="exponential")
        props = ReentryObjectProperties(mass_kg=100.0, drag_area_m2=1.0, cd=2.2, nose_radius_m=0.5)
        rho = 1.0e-7

        np.testing.assert_allclose(radial_altitude_km_kernel(r), radial_altitude_km(r))
        np.testing.assert_allclose(
            atmosphere_relative_velocity_eci_km_s_kernel(r, v),
            atmosphere_relative_velocity_eci_km_s(r, v),
        )
        metrics = reentry_metrics_for_state(
            r_eci_km=r,
            v_eci_km_s=v,
            t_s=0.0,
            dt_s=1.0,
            cfg=cfg,
            props=props,
            env={"density_kg_m3": rho, "atmosphere_model": "exponential"},
            active=True,
            previous_heat_load_j_m2=0.0,
        )
        kernel_values = reentry_scalar_metrics_kernel(
            r,
            v,
            float(metrics["density_kg_m3"]),
            props.mass_kg,
            props.drag_area_m2,
            props.cd,
            props.nose_radius_m,
            cfg.heat_rate_coefficient,
            1.0,
            0.0,
        )

        np.testing.assert_allclose(kernel_values[0], metrics["relative_speed_m_s"])
        np.testing.assert_allclose(kernel_values[1], metrics["dynamic_pressure_pa"])
        np.testing.assert_allclose(kernel_values[2], metrics["drag_decel_m_s2"])
        np.testing.assert_allclose(kernel_values[3], metrics["g_load"])
        np.testing.assert_allclose(kernel_values[4], metrics["heat_rate_w_m2"])
        np.testing.assert_allclose(kernel_values[5], metrics["heat_load_j_m2"])
        previous_rate = 0.25 * metrics["heat_rate_w_m2"]
        changing = reentry_scalar_metrics_kernel(
            r, v, rho, props.mass_kg, props.drag_area_m2, props.cd, props.nose_radius_m,
            cfg.heat_rate_coefficient, 2.0, 50.0, previous_heat_rate_w_m2=previous_rate,
        )
        np.testing.assert_allclose(changing[5], 50.0 + previous_rate + changing[4])

    def test_warmup_runs_without_numba_requirement(self):
        result = warmup_acceleration(profile="validation")

        self.assertEqual(result["profile"], "validation")
        self.assertGreaterEqual(int(result["kernel_count"]), 1)
        self.assertIn("normalized_spherical_harmonic_accel_eci_kernel", result["kernels"])
        self.assertIn("msis86_denss_kernel", result["kernels"])
        self.assertIn("nrlmsise00_densu_kernel", result["kernels"])
        self.assertIn("de440_light_core_kernel", result["kernels"])
        self.assertIn("de440_sun_moon_from_utc_kernel", result["kernels"])
        self.assertIn("srp_acceleration_kernel", result["kernels"])
        self.assertIn("builtin_force_components_kernel", result["kernels"])
        self.assertIn("rk4_builtin_force_plan_step_kernel", result["kernels"])
        self.assertIn("nrlmsise00_quiet_thermosphere_density_kernel", result["kernels"])
        self.assertIn("ecef_to_geodetic_deg_km_kernel", result["kernels"])
        self.assertIn("eci_to_ecef_iau76_80_kernel", result["kernels"])
        self.assertIn("apparent_sidereal_time_iau76_80_kernel", result["kernels"])

    def test_accelerated_wgs84_conversion_is_exact_across_poles_and_altitudes(self):
        for latitude_deg in (-90.0, -89.0, -45.0, 0.0, 45.0, 89.0, 90.0):
            for longitude_deg in (-180.0, -37.0, 0.0, 123.0, 180.0):
                for altitude_km in (-1.0, 0.0, 300.0, 1000.0):
                    position = geodetic_to_ecef_km(latitude_deg, longitude_deg, altitude_km)
                    expected = ecef_to_geodetic_deg_km(position)
                    actual = ecef_to_geodetic_deg_km_kernel(position)
                    with self.subTest(
                        latitude_deg=latitude_deg,
                        longitude_deg=longitude_deg,
                        altitude_km=altitude_km,
                    ):
                        self.assertEqual(actual, expected)

    def test_wgs84_round_trip_resolves_near_pole_altitude(self):
        for latitude_deg, altitude_km in ((89.99999999, 400.0), (-90.0, 35786.0)):
            position = geodetic_to_ecef_km(latitude_deg, 10.0, altitude_km)
            expected = (latitude_deg, 10.0, altitude_km)
            for convert in (ecef_to_geodetic_deg_km, ecef_to_geodetic_deg_km_kernel):
                with self.subTest(latitude_deg=latitude_deg, convert=convert.__name__):
                    np.testing.assert_allclose(convert(position), expected, rtol=0.0, atol=1.0e-9)

    def test_benchmarks_compare_python_and_auto_even_under_environment_override(self):
        calls = {}

        def observe(owner):
            def invoke(*args, **kwargs):
                settings = acceleration_settings_from_mode(kwargs.get("acceleration_mode"))
                calls.setdefault(owner, set()).add((kwargs.get("numeric_backend"), settings.requested_mode))
                return owner(*args, **kwargs)

            return invoke

        owners = (OrbitPropagator, propagate_attitude_exponential_map, OrbitEKFEstimator, AttitudeEKFEstimator)
        with (
            patch.dict(os.environ, {ACCELERATION_ENV: "off"}),
            patch("sim.acceleration.benchmarks.OrbitPropagator", observe(OrbitPropagator)),
            patch("sim.dynamics.attitude.rigid_body.propagate_attitude_exponential_map",
                  observe(propagate_attitude_exponential_map)),
            patch("sim.acceleration.benchmarks.OrbitEKFEstimator", observe(OrbitEKFEstimator)),
            patch("sim.acceleration.benchmarks.AttitudeEKFEstimator", observe(AttitudeEKFEstimator)),
        ):
            benchmark_orbit_kernel(iterations=1, warmup=False)
            benchmark_attitude_kernel(iterations=1, warmup=False)
            benchmark_estimation_kernel(iterations=1, warmup=False)
            self.assertEqual(acceleration_settings_from_mode("auto").requested_mode, "off")

        for owner in owners:
            self.assertEqual(calls[owner], {("python", "off"), ("python", "auto")}, owner.__name__)

    def test_orbit_benchmark_returns_valid_result(self):
        result = benchmark_orbit_kernel(iterations=2, warmup=False)

        self.assertEqual(result.iterations, 2)
        self.assertGreater(result.python_propagator_s, 0.0)
        self.assertGreater(result.accelerated_propagator_s, 0.0)
        self.assertGreater(result.speedup, 0.0)
        self.assertLess(result.state_delta_norm, 1e-6)

    def test_attitude_accelerated_path_matches_baseline(self):
        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w0 = np.array([0.01, -0.02, 0.03], dtype=float)
        inertia = np.diag([100.0, 90.0, 80.0])
        torque = np.array([0.001, -0.002, 0.003], dtype=float)

        reset_attitude_guardrail_stats()
        q_expected, w_expected = propagate_attitude_exponential_map(
            q0, w0, inertia, torque, 0.1, acceleration_mode="off"
        )
        stats_expected = get_attitude_guardrail_stats()
        reset_attitude_guardrail_stats()
        q_actual, w_actual = propagate_attitude_exponential_map(q0, w0, inertia, torque, 0.1, acceleration_mode="auto")
        stats_actual = get_attitude_guardrail_stats()

        np.testing.assert_allclose(q_actual, q_expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w_actual, w_expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(stats_actual, stats_expected)

    def test_attitude_accelerated_guardrails_match_baseline(self):
        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w0 = np.array([np.nan, 2.0e6, -np.inf], dtype=float)
        inertia = np.zeros((3, 3), dtype=float)
        torque = np.array([np.inf, np.nan, 2.0e12], dtype=float)

        reset_attitude_guardrail_stats()
        q_expected, w_expected = propagate_attitude_exponential_map(
            q0, w0, inertia, torque, 0.1, acceleration_mode="off"
        )
        stats_expected = get_attitude_guardrail_stats()
        reset_attitude_guardrail_stats()
        q_actual, w_actual = propagate_attitude_exponential_map(q0, w0, inertia, torque, 0.1, acceleration_mode="auto")
        stats_actual = get_attitude_guardrail_stats()

        np.testing.assert_allclose(q_actual, q_expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w_actual, w_expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(stats_actual, stats_expected)

    def test_attitude_accelerated_invalid_quaternion_guardrail_matches_baseline(self):
        q0 = np.zeros(4, dtype=float)
        w0 = np.array([0.01, -0.02, 0.03], dtype=float)
        inertia = np.diag([100.0, 90.0, 80.0])
        torque = np.zeros(3, dtype=float)

        reset_attitude_guardrail_stats()
        q_expected, w_expected = propagate_attitude_exponential_map(
            q0, w0, inertia, torque, 0.1, acceleration_mode="off"
        )
        stats_expected = get_attitude_guardrail_stats()
        reset_attitude_guardrail_stats()
        q_actual, w_actual = propagate_attitude_exponential_map(
            q0, w0, inertia, torque, 0.1, acceleration_mode="auto"
        )
        stats_actual = get_attitude_guardrail_stats()

        np.testing.assert_allclose(q_actual, q_expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w_actual, w_expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(stats_actual, stats_expected)
        self.assertGreater(stats_actual["non_finite_input_events"], 0)

        strict = new_attitude_guardrail_stats(policy="error")
        activate_attitude_guardrail_stats(strict)
        with self.assertRaises(FloatingPointError):
            propagate_attitude_exponential_map(q0, w0, inertia, torque, 0.1, acceleration_mode="auto")
        reset_attitude_guardrail_stats()

    def test_attitude_benchmark_returns_valid_result(self):
        result = benchmark_attitude_kernel(iterations=2, warmup=False)

        self.assertEqual(result.iterations, 2)
        self.assertGreater(result.python_propagator_s, 0.0)
        self.assertGreater(result.accelerated_propagator_s, 0.0)
        self.assertGreater(result.speedup, 0.0)
        self.assertLess(result.quaternion_delta_norm, 1e-6)
        self.assertLess(result.rate_delta_norm, 1e-6)

    def test_estimator_accelerated_paths_match_baseline(self):
        orbit_state = np.array([7000.0, 1.0, -0.5, -0.001, 7.5460, 0.002], dtype=float)
        orbit_belief = StateBelief(state=orbit_state, covariance=np.eye(6) * 1e-3, last_update_t_s=0.0)
        orbit_measurement = Measurement(
            vector=orbit_state + np.array([1e-3, -2e-3, 1e-3, 1e-6, -1e-6, 2e-6]),
            t_s=1.0,
        )
        orbit_kwargs = {
            "mu_km3_s2": EARTH_MU_KM3_S2,
            "dt_s": 1.0,
            "process_noise_diag": np.ones(6) * 1e-10,
            "meas_noise_diag": np.ones(6) * 1e-6,
        }
        orbit_base = OrbitEKFEstimator(**orbit_kwargs, acceleration_mode="off")
        orbit_acc = OrbitEKFEstimator(**orbit_kwargs, acceleration_mode="auto")

        np.testing.assert_allclose(
            orbit_acc._numerical_jacobian(orbit_state, dt_s=1.0),
            orbit_base._numerical_jacobian(orbit_state, dt_s=1.0),
            rtol=1e-11,
            atol=1e-11,
        )
        orbit_expected = orbit_base.update(orbit_belief, orbit_measurement, 1.0)
        orbit_actual = orbit_acc.update(orbit_belief, orbit_measurement, 1.0)
        np.testing.assert_allclose(orbit_actual.state, orbit_expected.state, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(orbit_actual.covariance, orbit_expected.covariance, rtol=1e-11, atol=1e-11)

        attitude_state = np.hstack(
            (normalize_quaternion(np.array([1.0, 0.01, -0.02, 0.0])), np.array([0.01, -0.02, 0.03]))
        )
        attitude_belief = StateBelief(state=attitude_state, covariance=np.eye(7) * 1e-3, last_update_t_s=0.0)
        attitude_measurement = Measurement(
            vector=np.hstack(
                (
                    normalize_quaternion(np.array([1.0, 0.012, -0.018, 0.002])),
                    np.array([0.011, -0.019, 0.029]),
                )
            ),
            t_s=1.0,
        )
        attitude_kwargs = {
            "dt_s": 1.0,
            "inertia_kg_m2": np.diag([10.0, 12.0, 8.0]),
            "process_noise_diag": np.ones(7) * 1e-8,
            "meas_noise_diag": np.ones(7) * 1e-6,
        }
        attitude_base = AttitudeEKFEstimator(**attitude_kwargs, acceleration_mode="off")
        attitude_acc = AttitudeEKFEstimator(**attitude_kwargs, acceleration_mode="auto")

        np.testing.assert_allclose(
            attitude_acc._numerical_jacobian(attitude_state, dt_s=1.0),
            attitude_base._numerical_jacobian(attitude_state, dt_s=1.0),
            rtol=1e-9,
            atol=1e-9,
        )
        attitude_expected = attitude_base.update(attitude_belief, attitude_measurement, 1.0)
        attitude_actual = attitude_acc.update(attitude_belief, attitude_measurement, 1.0)
        np.testing.assert_allclose(attitude_actual.state, attitude_expected.state, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(attitude_actual.covariance, attitude_expected.covariance, rtol=1e-11, atol=1e-11)

    def test_estimation_benchmark_returns_valid_result(self):
        result = benchmark_estimation_kernel(iterations=2, warmup=False)

        self.assertEqual(result.iterations, 2)
        self.assertGreater(result.orbit_jacobian_python_s, 0.0)
        self.assertGreater(result.orbit_jacobian_accelerated_s, 0.0)
        self.assertGreater(result.attitude_jacobian_python_s, 0.0)
        self.assertGreater(result.attitude_jacobian_accelerated_s, 0.0)
        self.assertGreater(result.joint_update_python_s, 0.0)
        self.assertGreater(result.joint_update_accelerated_s, 0.0)
        self.assertLess(result.orbit_jacobian_delta_norm, 1e-6)
        self.assertLess(result.attitude_jacobian_delta_norm, 1e-6)
        self.assertLess(result.joint_state_delta_norm, 1e-6)
