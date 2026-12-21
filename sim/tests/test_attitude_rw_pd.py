import unittest

import numpy as np

from sim.actuators.attitude import AttitudeActuator, ReactionWheelLimits
from sim.control.attitude import ReactionWheelPDController, ReactionWheelPIDController
from sim.core.models import StateBelief


class TestReactionWheelPDController(unittest.TestCase):
    def test_zero_error_commands_zero_torque(self):
        ctrl = ReactionWheelPDController(
            wheel_axes_body=np.eye(3),
            wheel_torque_limits_nm=np.array([0.05, 0.05, 0.05]),
            kp=np.array([0.2, 0.2, 0.2]),
            kd=np.array([1.0, 1.0, 1.0]),
        )
        state = np.zeros(13)
        state[6:10] = np.array([1.0, 0.0, 0.0, 0.0])
        belief = StateBelief(state=state, covariance=np.eye(13), last_update_t_s=0.0)
        cmd = ctrl.act(belief, t_s=0.0, budget_ms=1.0)
        self.assertTrue(np.allclose(cmd.torque_body_nm, np.zeros(3), atol=1e-12))
        self.assertTrue(
            np.allclose(np.array(cmd.mode_flags["wheel_torque_cmd_nm"], dtype=float), np.zeros(3), atol=1e-12)
        )
        self.assertEqual(cmd.mode_flags["mode"], "rw_pd")

    def test_saturates_per_wheel_and_supports_general_mounting(self):
        wheel_axes = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
            ]
        )
        limits = np.array([0.01, 0.02, 0.015])
        ctrl = ReactionWheelPDController(
            wheel_axes_body=wheel_axes,
            wheel_torque_limits_nm=limits,
            kp=np.array([3.0, 3.0, 3.0]),
            kd=np.array([8.0, 8.0, 8.0]),
        )
        state = np.zeros(13)
        state[6:10] = np.array([0.9238795, 0.0, 0.3826834, 0.0])  # ~45 deg about +Y
        state[10:13] = np.array([0.4, -0.3, 0.2])
        belief = StateBelief(state=state, covariance=np.eye(13), last_update_t_s=0.0)
        cmd = ctrl.act(belief, t_s=0.0, budget_ms=1.0)
        wheel_cmd = np.array(cmd.mode_flags["wheel_torque_cmd_nm"], dtype=float)
        self.assertEqual(wheel_cmd.shape, (3,))
        self.assertTrue(np.all(np.abs(wheel_cmd) <= limits + 1e-12))
        self.assertEqual(cmd.torque_body_nm.shape, (3,))
        self.assertTrue(np.all(np.isfinite(cmd.torque_body_nm)))

    def test_wheel_mode_flag_applies_body_torque_with_controller_sign(self):
        ctrl = ReactionWheelPDController(
            wheel_axes_body=np.eye(3),
            wheel_torque_limits_nm=np.array([0.1, 0.1, 0.1]),
            kp=np.array([0.2, 0.2, 0.2]),
            kd=np.array([0.0, 0.0, 0.0]),
        )
        state = np.zeros(13)
        state[6:10] = np.array([0.999, 0.05, 0.0, 0.0])
        belief = StateBelief(state=state, covariance=np.eye(13), last_update_t_s=0.0)
        cmd = ctrl.act(belief, t_s=0.0, budget_ms=1.0)
        actuator = AttitudeActuator(
            reaction_wheels=ReactionWheelLimits(
                max_torque_nm=np.array([0.1, 0.1, 0.1]),
                max_momentum_nms=np.array([10.0, 10.0, 10.0]),
                wheel_axes_body=np.eye(3),
            )
        )

        applied = actuator.apply(cmd, limits={}, dt_s=1.0)

        self.assertGreater(float(np.dot(cmd.torque_body_nm, applied.torque_body_nm)), 0.0)
        self.assertTrue(np.allclose(applied.torque_body_nm, cmd.torque_body_nm, atol=1e-12))

    def test_pid_anti_windup_includes_body_torque_limit(self):
        ctrl = ReactionWheelPIDController(
            wheel_axes_body=np.eye(3),
            wheel_torque_limits_nm=np.ones(3),
            kp=np.zeros(3),
            kd=np.zeros(3),
            ki=np.ones(3),
            max_body_torque_nm=0.01,
            numeric_backend="python",
        )
        state = np.zeros(13)
        state[6:10] = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])
        belief = StateBelief(state=state, covariance=np.eye(13), last_update_t_s=0.0)

        ctrl.act(belief, t_s=0.0, budget_ms=1.0)
        limited = ctrl.act(belief, t_s=1.0, budget_ms=1.0)

        # The body cap, rather than an individual wheel limit, must also
        # prevent the integral state from accumulating while saturated.
        self.assertTrue(np.allclose(limited.mode_flags["integral_error_body"], np.zeros(3), atol=1e-15))
        self.assertTrue(np.allclose(limited.torque_body_nm, np.zeros(3), atol=1e-15))


if __name__ == "__main__":
    unittest.main()
