from __future__ import annotations

import numpy as np


def _two_body_accel(r: np.ndarray, mu_km3_s2: float, accel_cmd_eci_km_s2: np.ndarray) -> np.ndarray:
    # Keep the fixed three-term reduction local to this hot stage evaluator.
    # It has the same scalar conversion and operation order as ``dot3`` while
    # avoiding a Python helper call and the second pass over the vector.
    rx, ry, rz = map(float, r)
    r2 = rx * rx + ry * ry + rz * rz
    if r2 == 0.0:
        return np.array(accel_cmd_eci_km_s2, dtype=float)
    r_norm = float(np.sqrt(r2))
    return (-mu_km3_s2 / (r_norm * r2)) * r + accel_cmd_eci_km_s2


def two_body_derivative(x: np.ndarray, mu_km3_s2: float, accel_cmd_eci_km_s2: np.ndarray) -> np.ndarray:
    dx = np.empty(6, dtype=float)
    dx[:3] = x[3:]
    dx[3:] = _two_body_accel(x[:3], mu_km3_s2, accel_cmd_eci_km_s2)
    return dx


def propagate_two_body_rk4(
    x_eci: np.ndarray,
    dt_s: float,
    mu_km3_s2: float,
    accel_cmd_eci_km_s2: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x_eci, dtype=float)
    accel_cmd = np.asarray(accel_cmd_eci_km_s2, dtype=float)

    # As in the accelerated RK4 kernel, preserve the EKF's zero-position
    # placeholder and free drift, but never coast into a singular stage.
    check_radius = mu_km3_s2 > 0.0 and (x[0] != 0.0 or x[1] != 0.0 or x[2] != 0.0)

    def derivative(stage: np.ndarray) -> np.ndarray:
        if check_radius and stage[0] == stage[1] == stage[2] == 0.0:
            raise ValueError("two-body gravity is undefined at zero radius")
        return two_body_derivative(stage, mu_km3_s2, accel_cmd)

    k1 = derivative(x)
    k2 = derivative(x + 0.5 * dt_s * k1)
    k3 = derivative(x + 0.5 * dt_s * k2)
    k4 = derivative(x + dt_s * k3)
    return x + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
