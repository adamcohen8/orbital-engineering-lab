"""Feedback law for near-equatorial J2 recovery. Propagation remains entirely in ONP."""

import math
from dataclasses import dataclass

import numpy as np

from sim.earth_reference import EARTH_RADIUS_KM
from sim.flight_software.orbit_recovery import circular_speed, transfer_speed


@dataclass(frozen=True)
class TransferObservation:
    """Kinematic inputs to the prescribed recovery law."""

    position_eci_km: np.ndarray
    velocity_eci_km_s: np.ndarray
    mass_kg: float


class EquatorialTransfer:
    """Track the energy needed at the requested turning radius, then trim speed."""

    def __init__(self, max_thrust_n, dry_mass_kg, reserve_mass_kg, target_altitude_km=500.0, *, ve_m_s=320 * 9.80665):
        if not math.isfinite(ve_m_s) or ve_m_s <= 0:
            raise ValueError("Positive finite exhaust velocity required")
        if not math.isfinite(max_thrust_n) or max_thrust_n < 0:
            raise ValueError("Nonnegative finite thrust required")
        if any(not math.isfinite(m) or m < 0 for m in (dry_mass_kg, reserve_mass_kg)):
            raise ValueError("Nonnegative finite dry and reserve masses required")
        self.ve_m_s = ve_m_s
        self.force = max_thrust_n
        self.minimum = dry_mass_kg + reserve_mass_kg
        self.target = EARTH_RADIUS_KM + target_altitude_km
        if not math.isfinite(self.target) or self.target <= 0:
            raise ValueError("Positive finite target radius required")
        self.phase = "coast"
        self.correction = False

    def _burn_force(self, dv_m_s, mass, dt):
        propellant = -mass * math.expm1(-dv_m_s / self.ve_m_s)
        return min(self.force, min(propellant, mass - self.minimum) * self.ve_m_s / dt)

    def step(self, state, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Positive finite timestep required")
        zero = np.zeros(3)
        if self.phase == "verify":
            return self.phase, zero
        r = np.linalg.norm(state.position_eci_km)
        m = state.mass_kg
        goal = self.target
        if not math.isfinite(m) or m <= self.minimum or not 0 < r <= goal + 2 or self.force == 0:
            return "failed", zero
        axis = state.position_eci_km / r
        vr = axis @ state.velocity_eci_km_s
        tangent = state.velocity_eci_km_s - vr * axis
        vt = np.linalg.norm(tangent)
        if not math.isfinite(vt) or vt <= 1.0e-12:
            return "failed", zero
        direction = tangent / vt
        vc = circular_speed(goal)
        if self.phase == "coast" and vr <= 0:
            self.phase = "raise"
        gap = goal - r
        if self.phase == "transfer":
            if gap > 60 and gap < 100 and not self.correction:
                self.phase = "trim"
            elif gap < 2 or vr <= 0 and gap < 50:
                burn_time = max(0.0, (vc - vt) * 1000) * m / self.force
                decel = vc**2 / goal - vt**2 / r
                if vr <= decel * (burn_time + dt) * 0.5:
                    self.phase = "circularize"
        if self.phase in ("raise", "trim"):
            # Effective potential at the target apogee includes the angular
            # momentum after the commanded tangential velocity increment.
            if gap <= 0:
                return "failed", zero
            desired = transfer_speed(r, goal, vr)
            dv = (desired - vt) * 1000
            if dv <= 0.0001:
                self.correction = self.phase == "trim"
                self.phase = "transfer"
            else:
                return "raise", direction * self._burn_force(dv, m, dt)
        if self.phase == "circularize":
            # Match local circular speed at the observed radius.
            dv = (circular_speed(r) - vt) * 1000
            if dv <= 0.0001:
                self.phase = "verify"
            else:
                return self.phase, direction * self._burn_force(dv, m, dt)
        return self.phase, zero
