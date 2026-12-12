import unittest

import numpy as np

from sim.dynamics.attitude.rigid_body import (
    activate_attitude_guardrail_stats,
    get_attitude_guardrail_stats,
    new_attitude_guardrail_stats,
    propagate_attitude_exponential_map,
    reset_attitude_guardrail_stats,
    rigid_body_derivatives,
)


class TestAttitudeGuardrailStats(unittest.TestCase):
    def test_python_bounded_inputs_keep_layout_and_output_rate_limits(self) -> None:
        self.addCleanup(reset_attitude_guardrail_stats)
        reset_attitude_guardrail_stats(new_attitude_guardrail_stats(policy="error"))
        q = np.array([1.0, 0.0, 0.0, 0.0])
        w = np.array([1e6, 9.0, -0.0, 9.0, 0.0])[::2]
        torque = np.array([1e12, 9.0, -1e12, 9.0, 0.0])[::2]
        w.setflags(write=False)
        torque.setflags(write=False)
        args = q, w, np.eye(3), torque
        _, derivative = rigid_body_derivatives(*args, numeric_backend="python")
        np.testing.assert_array_equal(derivative, torque)
        _, rate = propagate_attitude_exponential_map(*args, 0.1, numeric_backend="python")
        np.testing.assert_array_equal(rate, [1e6, -1e6, 0.0])
        self.assertFalse(np.shares_memory(w, rate))
        self.assertTrue(np.signbit(w[1]))
        self.assertFalse(any(get_attitude_guardrail_stats().values()))

    def test_python_clamp_order_and_nonfinite_counts(self) -> None:
        self.addCleanup(reset_attitude_guardrail_stats)
        q = np.array([1.0, 0.0, 0.0, 0.0])
        w = np.array([np.nextafter(1e6, np.inf), -np.inf, -0.0])
        torque = np.array([np.nan, np.nextafter(-1e12, -np.inf), np.inf])
        reset_attitude_guardrail_stats()
        _, derivative = rigid_body_derivatives(q, w, np.eye(3), torque, numeric_backend="python")
        np.testing.assert_array_equal(derivative, [0.0, -1e12, 1e12])
        stats = get_attitude_guardrail_stats()
        self.assertEqual(stats["non_finite_input_events"], 1)
        self.assertEqual(stats["rate_clamp_events"], 2)
        self.assertEqual(stats["torque_clamp_events"], 3)

        reset_attitude_guardrail_stats(new_attitude_guardrail_stats(policy="error"))
        with self.assertRaisesRegex(FloatingPointError, "non_finite_input_events"):
            rigid_body_derivatives(q, w, np.eye(3), torque, numeric_backend="python")
        self.assertEqual(get_attitude_guardrail_stats()["rate_clamp_events"], 0)
        with self.assertRaisesRegex(FloatingPointError, "rate_clamp_events"):
            rigid_body_derivatives(q, np.nan_to_num(w), np.eye(3), np.zeros(3), numeric_backend="python")
        with self.assertRaisesRegex(FloatingPointError, "non_finite_input_events"):
            rigid_body_derivatives(q, np.zeros(3), np.full((3, 3), np.nan), np.zeros(3), numeric_backend="python")

    def test_guardrail_collectors_are_isolated_and_fail_fast_when_requested(self) -> None:
        sanitize = new_attitude_guardrail_stats(policy="sanitize")
        strict = new_attitude_guardrail_stats(policy="error")
        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        inertia = np.diag([120.0, 100.0, 80.0])

        activate_attitude_guardrail_stats(sanitize)
        propagate_attitude_exponential_map(q0, np.array([np.inf, 0.0, 0.0]), inertia, np.zeros(3), 0.1)
        self.assertGreater(get_attitude_guardrail_stats(sanitize)["non_finite_input_events"], 0)
        self.assertEqual(get_attitude_guardrail_stats(strict)["non_finite_input_events"], 0)

        activate_attitude_guardrail_stats(strict)
        with self.assertRaises(FloatingPointError):
            propagate_attitude_exponential_map(q0, np.array([np.inf, 0.0, 0.0]), inertia, np.zeros(3), 0.1)

    def test_guardrail_stats_increment_on_nonfinite_inputs(self) -> None:
        reset_attitude_guardrail_stats()
        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        w0 = np.array([np.inf, 0.0, 0.0], dtype=float)
        inertia = np.diag([120.0, 100.0, 80.0])
        torque = np.array([np.nan, 0.0, 0.0], dtype=float)

        q1, w1 = propagate_attitude_exponential_map(
            quat_bn=q0,
            omega_body_rad_s=w0,
            inertia_kg_m2=inertia,
            torque_body_nm=torque,
            dt_s=0.1,
        )

        stats = get_attitude_guardrail_stats()
        self.assertGreater(stats["non_finite_input_events"], 0)
        self.assertGreater(stats["rate_clamp_events"], 0)
        self.assertGreater(stats["torque_clamp_events"], 0)
        self.assertTrue(np.all(np.isfinite(q1)))
        self.assertTrue(np.all(np.isfinite(w1)))


if __name__ == "__main__":
    unittest.main()
