"""Editable ascent law for the two-stage circular delivery study."""

import math
from dataclasses import dataclass, field

import numpy as np

from sim.config.scenario.primitives import _rocket_guidance_stride
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.orbital_calculator import rv_to_robust_elements
from sim.rocket.engine import RocketAscentSimulator
from sim.rocket.guidance import _horizontal_azimuth_dir, _quat_from_body_x_and_hint, _unit
from sim.rocket.models import GuidanceCommand
from sim.utils.quaternion import quaternion_to_dcm_bn


def circular_energy(altitude_km):
    return -EARTH_MU_KM3_S2 / (2 * (EARTH_RADIUS_KM + altitude_km))


@dataclass
class EnergyPerigeeGuidance:
    """Full-thrust pitch program with two terminal corrections from OEL flight predictions.

    Specific to this study's ideal attitude, eastward launch and two-stage
    stack. The outer SampledGuidance controls command release. The pressure
    limiter remains active at every propagation step.
    """

    period_s: float
    minimum_perigee_km: float
    deploy_dv_body_m_s: list[float]
    _offset_deg: float = field(default=0.0, init=False)
    _corrections: int = field(default=0, init=False)

    def __post_init__(self):
        if not math.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("Guidance period must be positive and finite")
        if not math.isfinite(self.minimum_perigee_km) or self.minimum_perigee_km < 0:
            raise ValueError("Minimum perigee must be nonnegative and finite")
        impulse = np.asarray(self.deploy_dv_body_m_s, dtype=float)
        if impulse.shape != (3,) or not np.isfinite(impulse).all():
            raise ValueError("Expected a finite three-axis deployment impulse")

    def _steer(self, state, cfg, offset):
        # Evaluate the time program at the midpoint of the upcoming hold.
        # Direction and local horizontal come from the current sample only.
        t = state.t_s - (state.launch_time_s or 0.0) + 0.5 * self.period_s
        r = _unit(state.position_eci_km)
        v = state.velocity_eci_km_s
        if state.active_stage_index >= 2:
            return GuidanceCommand(throttle=0.0, attitude_quat_bn_cmd=_quat_from_body_x_and_hint(v, r))
        # Degrees from vertical, fitted once on nominal development flights.
        pitch = np.interp(t, (8, 70, 140, 220, 340, 465), (0, 35.86, 47.89, 67.95, 88.73, 98.61))
        angle = math.radians(pitch + offset)
        tangent = _horizontal_azimuth_dir(r, cfg.launch_azimuth_deg) if t <= 220 else _unit(v - r * (r @ v))
        axis = math.cos(angle) * r + math.sin(angle) * tangent
        return GuidanceCommand(throttle=1.0, attitude_quat_bn_cmd=_quat_from_body_x_and_hint(axis, r))

    def _score(self, orbit, altitude):
        # A floor violation takes precedence over the continuous objective.
        # The two scales make 0.01 km²/s² and 1 km comparable steering errors.
        energy_error = orbit.specific_energy_km2_s2 - circular_energy(altitude)
        perigee = orbit.perigee_altitude_km
        return max(0.0, self.minimum_perigee_km - perigee), (energy_error / 0.01) ** 2 + (perigee - altitude) ** 2

    def _forecast(self, engine, state, offset):
        """Propagate a candidate through burnout and the nominal separation hold."""
        cfg = engine.sim_cfg
        stride = _rocket_guidance_stride(self.period_s, cfg.dt_s)
        trial = state.copy()
        burnout = None
        # The two corrections start within 16 s of nominal burnout. Bound
        # prediction work if the study vehicle or propulsion changes.
        for k in range(math.ceil((30 + cfg.insertion_hold_time_s) / cfg.dt_s)):
            if k % stride == 0:
                command = self._steer(trial, cfg, offset)
            trial = engine.step(trial, command)
            if trial.active_stage_index == 2:
                if burnout is None:
                    burnout = trial.t_s
                if trial.t_s - burnout >= cfg.insertion_hold_time_s:
                    dv = quaternion_to_dcm_bn(trial.attitude_quat_bn).T @ np.asarray(self.deploy_dv_body_m_s)
                    return rv_to_robust_elements(*trial.position_eci_km, *(trial.velocity_eci_km_s + dv / 1000))
        raise ValueError("Study burnout outside the guidance prediction horizon")

    def _correct(self, state, cfg, vehicle):
        # step consumes explicit commands, so these forward trials never
        # call this guidance recursively. Real insertion is scored separately.
        engine = RocketAscentSimulator(cfg, vehicle, self)
        offset = self._offset_deg
        best = self._score(self._forecast(engine, state, offset), cfg.target_altitude_km)
        for span in (2.0, 0.5, 0.125, 0.03125):
            for candidate in (offset - span, offset + span):
                score = self._score(self._forecast(engine, state, candidate), cfg.target_altitude_km)
                if score < best:
                    best, offset = score, candidate
        self._offset_deg = offset

    def command(self, state, sim_cfg, vehicle_cfg):
        if len(vehicle_cfg.stack.stages) != 2 or sim_cfg.attitude_mode != "cheater":
            raise ValueError("Circular study guidance requires the ideal two-stage setup")
        elapsed = state.t_s - (state.launch_time_s or 0.0)
        if state.active_stage_index == 1 and self._corrections < 2 and elapsed >= (450, 460)[self._corrections]:
            self._correct(state, sim_cfg, vehicle_cfg)
            self._corrections += 1
        return self._steer(state, sim_cfg, self._offset_deg)
