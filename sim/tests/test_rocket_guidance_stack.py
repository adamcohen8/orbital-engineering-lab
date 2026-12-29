from __future__ import annotations

import unittest

from sim import SimulationConfig
from sim.config import validate_scenario_plugins
from sim.rocket.guidance import MaxQThrottleLimiterGuidance, OpenLoopPitchProgramGuidance, OrbitInsertionCutoffGuidance
from sim.runtime_support import _create_rocket_runtime


def scenario_config_from_dict(data: dict):
    return SimulationConfig.from_dict(data).to_scenario_config()


class TestRocketGuidanceStack(unittest.TestCase):
    def test_hold_uses_launch_clock_and_samples_actual_release_state(self):
        from types import SimpleNamespace

        from sim.rocket.guidance import SampledGuidance
        from sim.rocket.models import GuidanceCommand, RocketSimConfig

        calls = []

        class Base:
            def command(self, state, sim_cfg, vehicle_cfg):
                calls.append(state.t_s)
                return GuidanceCommand(throttle=state.throttle)

        # The absolute release epoch is off the periodic grid.
        for dt in (0.5, 0.25, 0.1):
            sampled = SampledGuidance(Base(), period_s=1.0)
            cfg = RocketSimConfig(dt_s=dt)
            calls.clear()
            state = SimpleNamespace(t_s=4.25, launch_time_s=4.25)
            for i in range(round(2 / dt) + 1):
                state.t_s = 4.25 + i * dt
                state.throttle = i * dt / 2
                command = sampled.command(state, cfg, None)
                self.assertEqual(command.throttle, (i // round(1 / dt)) / 2)
                self.assertIs(sampled.command(state, cfg, None), command)
            self.assertEqual(calls, [4.25, 5.25, 6.25])
            state.t_s += dt / 2
            with self.assertRaisesRegex(ValueError, "launch-aligned"):
                sampled.command(state, cfg, None)
            state.t_s = 6.25 + 2 * dt
            with self.assertRaisesRegex(ValueError, "consecutive"):
                sampled.command(state, cfg, None)

    def test_sampled_guidance_rejects_unresolved_clock_during_safe_and_importing_validation(self):
        for period in (0, 0.25, 0.75, True, "1", 10**400):
            cfg = scenario_config_from_dict(
                {
                    "rocket": {
                        "enabled": True,
                        "guidance_modifiers": [
                            dict(module="sim.rocket.guidance", class_name="SampledGuidance", params=dict(period_s=period))
                        ],
                    },
                    "target": {"enabled": False},
                    "chaser": {"enabled": False},
                    "simulator": {"duration_s": 10.0, "dt_s": 0.5},
                }
            )
            for importing in (False, True):
                errors = validate_scenario_plugins(cfg, import_plugins=importing)
                self.assertTrue(any("guidance_modifiers[0]" in e and "period_s" in e for e in errors), errors)

    def test_sampled_guidance_checks_timed_deployment_before_launch(self):
        hold = dict(module="sim.rocket.guidance", class_name="SampledGuidance", params=dict(period_s=1.0))
        for time, enabled, modifiers, invalid in (
            (0.25, True, [hold], True),
            (0.3, True, [hold], False),
            (0.3 + 1e-14, True, [hold], True),
            (0.0, True, [hold], False),
            (2.25, True, [hold], False),
            (0.25, False, [hold], False),
            (0.25, True, [], False),
        ):
            cfg = scenario_config_from_dict({
                "objects": {
                    "payload": {"enabled": enabled, "kind": "satellite", "initial_state": {
                        "source": "rocket_deployment", "deploy_time_s": time,
                    }},
                    "booster": {"enabled": True, "kind": "rocket", "guidance_modifiers": modifiers},
                },
                "simulator": {"duration_s": 2.0, "dt_s": 0.1},
            })
            for importing in (False, True):
                errors = validate_scenario_plugins(cfg, import_plugins=importing)
                if invalid:
                    self.assertTrue(
                        any("payload.initial_state.deploy_time_s" in e and "SampledGuidance" in e for e in errors),
                        errors,
                    )
                else:
                    self.assertEqual(errors, [])

    def test_sampled_guidance_cannot_skip_a_tick_with_a_step_override(self):
        from sim.execution.timeline import SimulationTimeline, TimelineInputError

        timeline = SimulationTimeline(duration_s=2.25, dt_s=0.5, sampled_guidance=True)
        for dt in (0.25, 1.0, 2.25):
            with self.assertRaisesRegex(TimelineInputError, "SampledGuidance"):
                timeline.plan_step(sample_index=0, start_s=0.0, requested_dt_s=dt)
        first = timeline.plan_step(sample_index=0, start_s=0.0, requested_dt_s=0.5)
        self.assertEqual(first.end_s, 0.5)
        final = timeline.plan_step(sample_index=4, start_s=2.0, requested_dt_s=0.25)
        self.assertEqual(final.end_s, 2.25)

    def test_nested_guidance_holds_cannot_suppress_propagation_ticks(self):
        hold = dict(module="sim.rocket.guidance", class_name="SampledGuidance", params=dict(period_s=1.0))
        cfg = scenario_config_from_dict(
            {
                "rocket": {"enabled": True, "guidance_modifiers": [hold, hold]},
                "target": {"enabled": False},
                "chaser": {"enabled": False},
                "simulator": {"duration_s": 10.0, "dt_s": 0.5},
            }
        )
        for importing in (False, True):
            errors = validate_scenario_plugins(cfg, import_plugins=importing)
            self.assertTrue(any("guidance_modifiers[1]" in e and "SampledGuidance" in e for e in errors), errors)

    def test_open_loop_pitch_follows_azimuth_clockwise_from_north(self):
        import numpy as np

        from sim.presets.rockets import BASIC_TWO_STAGE_STACK
        from sim.rocket import RocketAscentSimulator, RocketSimConfig, RocketVehicleConfig
        from sim.utils.quaternion import quaternion_to_dcm_bn

        guidance = OpenLoopPitchProgramGuidance(pitch_final_deg=90.0)
        vehicle = RocketVehicleConfig(BASIC_TWO_STAGE_STACK, payload_mass_kg=150.0)
        for azimuth, expected in ((0, [0, 0, 1]), (90, [0, 1, 0]), (270, [0, -1, 0])):
            cfg = RocketSimConfig(numeric_backend="python", launch_azimuth_deg=azimuth)
            state = RocketAscentSimulator(cfg, vehicle, guidance).initial_state()
            state.position_eci_km = np.array([6500.0, 0.0, 0.0])
            state.t_s = guidance.pitch_end_s
            cmd = guidance.command(state, cfg, vehicle)
            np.testing.assert_allclose(quaternion_to_dcm_bn(cmd.attitude_quat_bn_cmd)[0], expected, atol=1e-12)

    def test_runtime_builds_guidance_stack_from_base_and_modifiers(self):
        cfg = scenario_config_from_dict(
            {
                "rocket": {
                    "enabled": True,
                    "base_guidance": {
                        "module": "sim.rocket.guidance",
                        "class_name": "OpenLoopPitchProgramGuidance",
                        "params": {},
                    },
                    "guidance_modifiers": [
                        {
                            "module": "sim.rocket.guidance",
                            "class_name": "OrbitInsertionCutoffGuidance",
                            "params": {},
                        },
                        {
                            "module": "sim.rocket.guidance",
                            "class_name": "MaxQThrottleLimiterGuidance",
                            "params": {},
                        },
                    ],
                },
                "target": {"enabled": False},
                "chaser": {"enabled": False},
                "simulator": {"duration_s": 10.0, "dt_s": 1.0},
            }
        )
        runtime = _create_rocket_runtime(cfg, agent_cfg=cfg.objects["rocket"])
        self.assertIsInstance(runtime.rocket_guidance, MaxQThrottleLimiterGuidance)
        self.assertIsInstance(runtime.rocket_guidance.base_guidance, OrbitInsertionCutoffGuidance)
        self.assertIsInstance(runtime.rocket_guidance.base_guidance.base_guidance, OpenLoopPitchProgramGuidance)


if __name__ == "__main__":
    unittest.main()
