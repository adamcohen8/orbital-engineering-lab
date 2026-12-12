from __future__ import annotations

from dataclasses import dataclass, replace

from sim.actuators.attitude import AttitudeActuator
from sim.actuators.orbital import OrbitalActuator
from sim.core.models import Command


@dataclass
class CombinedActuator:
    orbital: object
    attitude: object

    def apply(self, command: Command, limits: dict, dt_s: float) -> Command:
        if (
            type(self.attitude) is AttitudeActuator
            and type(self.orbital) is OrbitalActuator
            and getattr(limits.get("orbital"), "rcs_cluster", None) is not None
        ):
            # RCS realizes a requested torque, unlike a fixed mount that
            # adds a disturbance to a torque already produced by the wheels.
            c_att, allocated = self.attitude._apply_with_allocation(command, dt_s)
            if allocated is None:
                return self.orbital.apply(c_att, limits, dt_s)
            residual = replace(c_att, torque_body_nm=command.torque_body_nm - allocated)
            rcs = self.orbital.apply(residual, limits, dt_s)
            return replace(rcs, torque_body_nm=c_att.torque_body_nm + rcs.torque_body_nm)
        c_att = self.attitude.apply(command, limits, dt_s)
        return self.orbital.apply(c_att, limits, dt_s)
