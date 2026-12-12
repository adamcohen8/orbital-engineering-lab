from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim.core.interfaces import Actuator
from sim.core.models import Command


def _limited(vector: np.ndarray, maximum: float) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm > maximum and norm > 0.0:
        return vector * (max(maximum, 0.0) / norm)
    return vector


@dataclass(frozen=True)
class ActuatorLimits:
    max_accel_km_s2: float
    max_torque_nm: float


@dataclass
class SimpleActuator(Actuator):
    lag_tau_s: float = 0.0
    _last_applied: Command = field(default_factory=Command.zero)

    def apply(self, command: Command, limits: dict, dt_s: float) -> Command:
        dt_s = float(dt_s)
        if not np.isfinite(dt_s) or dt_s < 0.0:
            raise ValueError("dt_s must be finite and nonnegative")
        lim: ActuatorLimits = limits["actuator"]

        thrust = _limited(np.array(command.thrust_eci_km_s2, dtype=float), lim.max_accel_km_s2)
        torque = _limited(np.array(command.torque_body_nm, dtype=float), lim.max_torque_nm)

        if self.lag_tau_s > 0.0:
            alpha = min(1.0, dt_s / self.lag_tau_s)
            thrust = self._last_applied.thrust_eci_km_s2 + alpha * (thrust - self._last_applied.thrust_eci_km_s2)
            torque = self._last_applied.torque_body_nm + alpha * (torque - self._last_applied.torque_body_nm)
            thrust = _limited(thrust, lim.max_accel_km_s2)
            torque = _limited(torque, lim.max_torque_nm)

        applied = Command(thrust_eci_km_s2=thrust, torque_body_nm=torque, mode_flags=dict(command.mode_flags))
        self._last_applied = applied
        return applied
