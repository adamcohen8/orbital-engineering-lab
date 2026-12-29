from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim.core.interfaces import Actuator
from sim.core.models import Command


@dataclass(frozen=True)
class ActuatorFaultConfig:
    stuck_off: bool = False
    thrust_scale: float = 1.0
    torque_scale: float = 1.0
    thrust_bias_eci_km_s2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    torque_bias_body_nm: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class FaultedActuator(Actuator):
    base: Actuator
    faults: ActuatorFaultConfig = field(default_factory=ActuatorFaultConfig)

    def apply(self, command: Command, limits: dict, dt_s: float) -> Command:
        applied = self.base.apply(command, limits, dt_s)
        return apply_actuator_faults(applied, self.faults)


def apply_actuator_faults(command: Command, faults: ActuatorFaultConfig) -> Command:
    mode_flags = dict(command.mode_flags)
    if bool(faults.stuck_off) or mode_flags.get("actuator_fault_stuck_off"):
        mode_flags["actuator_fault_stuck_off"] = True
        mode_flags.pop("actuator_fault_thrust_bias_eci_km_s2", None)
        # Physical forces take precedence over acceleration in dynamics.
        # Suppress both command conventions and their propellant charges.
        for key in ("physical_force_eci_n", "physical_force_body_n"):
            if key in mode_flags:
                mode_flags[key] = (0.0, 0.0, 0.0)
        for key in ("delta_mass_kg", "mass_flow_kg_s", "electric_propulsion_delta_mass_kg",
                    "electric_propulsion_thrust_n"):
            if key in mode_flags:
                mode_flags[key] = 0.0
        for key in ("thruster_torque_body_nm", "rcs_torque_body_nm", "rcs_force_body_n", "rcs_thruster_forces_n"):
            if key in mode_flags:
                mode_flags[key] = [0.0] * len(mode_flags[key])
        return Command(
            thrust_eci_km_s2=np.zeros(3, dtype=float),
            torque_body_nm=np.zeros(3, dtype=float),
            mode_flags=mode_flags,
        )
    thrust = np.array(command.thrust_eci_km_s2, dtype=float).reshape(3)
    torque = np.array(command.torque_body_nm, dtype=float).reshape(3)
    thrust_scale = float(faults.thrust_scale)
    bias = np.asarray(faults.thrust_bias_eci_km_s2, dtype=float).reshape(3)
    if not np.isfinite(bias).all():
        raise ValueError("thrust_bias_eci_km_s2 must contain only finite numbers")
    thrust = thrust * thrust_scale + bias
    # Physical forces override the acceleration field in dynamics. Scale
    # each in its own frame, preserving the base actuator's propellant use.
    if thrust_scale != 1.0:
        for key in ("physical_force_eci_n", "physical_force_body_n"):
            if mode_flags.get(key) is not None:
                force = np.asarray(mode_flags[key], dtype=float).reshape(3)
                mode_flags[key] = tuple(float(value) for value in force * thrust_scale)
    # Keep just the additive acceleration separate from the redundant
    # thrust field. Nested faults scale the prior bias along with the force.
    previous_bias = mode_flags.pop("actuator_fault_thrust_bias_eci_km_s2", None)
    if mode_flags.get("physical_force_eci_n") is not None or mode_flags.get("physical_force_body_n") is not None:
        if previous_bias is not None:
            bias = thrust_scale * np.asarray(previous_bias, dtype=float).reshape(3) + bias
        if np.any(bias):
            mode_flags["actuator_fault_thrust_bias_eci_km_s2"] = tuple(float(value) for value in bias)
    torque_scale = float(faults.torque_scale)
    torque = torque * torque_scale + np.array(faults.torque_bias_body_nm, dtype=float).reshape(3)
    # The mount and RCS diagnostics retain their original jet moment.
    # Cutoff removes that moment with the gain of the entire fault stack.
    mode_flags["actuator_fault_thrust_scale"] = float(mode_flags.get("actuator_fault_thrust_scale", 1.0)) * thrust_scale
    mode_flags["actuator_fault_torque_scale"] = float(mode_flags.get("actuator_fault_torque_scale", 1.0)) * torque_scale
    return Command(thrust_eci_km_s2=thrust, torque_body_nm=torque, mode_flags=mode_flags)
