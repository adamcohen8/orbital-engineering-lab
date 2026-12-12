"""Bounded attitude, aerodynamic-effector, and propulsion control for entry studies.

This module is deliberately small and deterministic.  It is an engineering-study
controller, rather than a replacement for a flight-qualified guidance stack.  It
allocates attitude torque to aerodynamic effectors first and reaction-control
thrusters second, while applying rate and magnitude limits to the effectors and
main-engine gimbal.  The caller owns the navigation state and chooses the
desired body attitude and inertial thrust vector.

The body convention is the one used by :mod:`sim.utils.quaternion`: ``q_bn``
and ``target_bn`` are body-from-navigation direction cosine matrices.  A target
matrix has body +X along the nose and body +Z along the roof/lift reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from sim.utils.quaternion import quaternion_to_dcm_bn

G0_M_S2 = 9.80665


def _vector(value: Any, size: int, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=float).reshape(-1)
    if out.size != size or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a finite vector of length {size}.")
    return out.copy()


def _inertia_diagonal(value: Any) -> np.ndarray:
    raw = np.asarray(value, dtype=float)
    if raw.shape == (3,):
        out = raw.copy()
    elif raw.shape == (3, 3):
        if not np.all(np.isfinite(raw)) or not np.allclose(raw, np.diag(np.diag(raw)), atol=1.0e-12, rtol=0.0):
            raise ValueError("inertia_kg_m2 must be a finite diagonal 3x3 matrix or length-3 vector.")
        out = np.diag(raw).copy()
    else:
        raise ValueError("inertia_kg_m2 must be a finite diagonal 3x3 matrix or length-3 vector.")
    if not np.all(np.isfinite(out)) or np.any(out <= 0.0):
        raise ValueError("inertia_kg_m2 must be positive.")
    return out


@dataclass(frozen=True)
class EntryObservation:
    """Inputs available to the engineering study controller."""

    attitude_quat_bn: np.ndarray
    angular_rate_body_rad_s: np.ndarray
    mass_kg: float


@dataclass(frozen=True)
class EntryDemand:
    """Requested actions. The simulation adapter constructs the engine command."""

    thrust_eci_km_s2: np.ndarray
    torque_body_nm: np.ndarray
    mode_flags: dict[str, Any]


def _state_value(state: EntryObservation | dict[str, Any], name: str) -> Any:
    if isinstance(state, dict):
        if name not in state:
            raise ValueError(f"state is missing {name}.")
        return state[name]
    if not hasattr(state, name):
        raise ValueError(f"state is missing {name}.")
    return getattr(state, name)


def _rotation_error_body(current_bn: np.ndarray, target_bn: np.ndarray) -> np.ndarray:
    """Return the short-arc target rotation expressed in current body axes."""

    # Both matrices map navigation vectors to body vectors.  ``current @
    # target.T`` maps target-body vectors into current-body coordinates.
    # The skew part alone measures sin(angle), which vanishes at a half turn.
    return Rotation.from_matrix(current_bn @ target_bn.T).as_rotvec()


def _validate_dcm(matrix: Any, name: str) -> np.ndarray:
    out = np.asarray(matrix, dtype=float)
    if out.shape != (3, 3) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a finite 3x3 matrix.")
    if not np.allclose(out @ out.T, np.eye(3), atol=2e-8, rtol=0.0) or not np.isclose(
        np.linalg.det(out), 1.0, atol=2e-8, rtol=0.0
    ):
        raise ValueError(f"{name} must be a proper orthonormal rotation matrix.")
    return out.copy()


@dataclass(frozen=True)
class AeroLoads:
    """Aerodynamic loads supplied by the vehicle model.

    ``control_jacobian_nm`` maps the three normalized aerodynamic-effector
    commands ``(roll, pitch, yaw)`` in radians to body torque in N m.  A zero
    matrix means that the effectors are unavailable.  The optional force and
    heating fields are telemetry only and do not alter allocation.
    """

    torque_body_nm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    control_jacobian_nm: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    force_body_n: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dynamic_pressure_pa: float = 0.0
    heating_w_m2: float = 0.0

    def __post_init__(self) -> None:
        torque = _vector(self.torque_body_nm, 3, "loads.torque_body_nm")
        jac = np.asarray(self.control_jacobian_nm, dtype=float)
        if jac.shape != (3, 3) or not np.all(np.isfinite(jac)):
            raise ValueError("loads.control_jacobian_nm must be a finite 3x3 matrix.")
        force = _vector(self.force_body_n, 3, "loads.force_body_n")
        q = float(self.dynamic_pressure_pa)
        heat = float(self.heating_w_m2)
        if not np.isfinite(q) or q < 0.0 or not np.isfinite(heat) or heat < 0.0:
            raise ValueError("aerodynamic load scalars must be finite and nonnegative.")
        object.__setattr__(self, "torque_body_nm", torque)
        object.__setattr__(self, "control_jacobian_nm", jac.copy())
        object.__setattr__(self, "force_body_n", force)
        object.__setattr__(self, "dynamic_pressure_pa", q)
        object.__setattr__(self, "heating_w_m2", heat)


@dataclass(frozen=True)
class EntryControlConfig:
    """Limits and gains for :class:`EntryControl`.

    Values describe a generic lifting-body study vehicle.  They are explicit
    assumptions and are not a claim about any operational spacecraft.
    """

    attitude_kp_n_m_per_rad: tuple[float, float, float] = (12.0, 10.0, 8.0)
    attitude_kd_n_m_s_per_rad: tuple[float, float, float] = (8.0, 7.0, 6.0)
    max_control_torque_n_m: float = 0.4
    surface_limit_rad: float = math.radians(25.0)
    surface_rate_rad_s: float = math.radians(5.0)
    main_max_thrust_n: float = 800.0
    main_isp_s: float = 320.0
    main_engine_position_body_m: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    gimbal_limit_rad: float = math.radians(5.0)
    gimbal_rate_rad_s: float = math.radians(5.0)
    pointing_gate_rad: float = math.radians(5.0)
    rcs_max_torque_n_m: float = 0.20
    rcs_arm_m: float = 0.50
    rcs_isp_s: float = 220.0
    rcs_enabled: bool = True

    def __post_init__(self) -> None:
        kp = _vector(self.attitude_kp_n_m_per_rad, 3, "attitude_kp_n_m_per_rad")
        kd = _vector(self.attitude_kd_n_m_s_per_rad, 3, "attitude_kd_n_m_s_per_rad")
        if np.any(kp < 0.0) or np.any(kd < 0.0):
            raise ValueError("attitude gains must be nonnegative.")
        for name in (
            "max_control_torque_n_m",
            "surface_limit_rad",
            "surface_rate_rad_s",
            "main_max_thrust_n",
            "main_isp_s",
            "gimbal_limit_rad",
            "gimbal_rate_rad_s",
            "pointing_gate_rad",
            "rcs_max_torque_n_m",
            "rcs_arm_m",
            "rcs_isp_s",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or (name.endswith("_isp_s") and value <= 0.0):
                raise ValueError(f"{name} must be finite and positive where applicable.")
        arm = _vector(self.main_engine_position_body_m, 3, "main_engine_position_body_m")
        if np.linalg.norm(arm) <= 0.0:
            raise ValueError("main_engine_position_body_m must be nonzero.")
        object.__setattr__(self, "attitude_kp_n_m_per_rad", tuple(kp))
        object.__setattr__(self, "attitude_kd_n_m_s_per_rad", tuple(kd))


class EntryControl:
    """Deterministic bounded control allocator for a lifting-body entry study."""

    def __init__(self, config: EntryControlConfig | None = None) -> None:
        self.config = config or EntryControlConfig()
        self.surface_rad = np.zeros(3, dtype=float)
        self.gimbal_rad = np.zeros(2, dtype=float)
        self.rcs_propellant_kg = 0.0
        self.last_telemetry: dict[str, Any] = {}

    def reset(self) -> None:
        self.surface_rad.fill(0.0)
        self.gimbal_rad.fill(0.0)
        self.rcs_propellant_kg = 0.0
        self.last_telemetry = {}

    def step(
        self,
        state: EntryObservation | dict[str, Any],
        target_bn: np.ndarray,
        target_rate_body: np.ndarray,
        loads: AeroLoads,
        thrust_eci_n: np.ndarray,
        dt_s: float,
        dry_mass_kg: float,
        inertia_kg_m2: np.ndarray,
    ) -> tuple[EntryDemand, dict[str, Any]]:
        """Allocate a bounded control command and return telemetry.

        Main thrust is specified in ECI newtons.  The returned command carries
        its realized inertial force in ``physical_force_eci_n`` and total mass
        flow in ``mass_flow_kg_s``.  Surface commands are retained in
        ``mode_flags['surface_rad']`` for the aerodynamic model.  The torque
        in :class:`EntryDemand` includes the realized engine moment and RCS.  Aerodynamic surface
        torque is reported separately so the vehicle model can apply it once.
        """

        cfg = self.config
        dt = float(dt_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s must be finite and positive.")
        dry = float(dry_mass_kg)
        if not np.isfinite(dry) or dry < 0.0:
            raise ValueError("dry_mass_kg must be finite and nonnegative.")
        _inertia_diagonal(inertia_kg_m2)
        target = _validate_dcm(target_bn, "target_bn")
        target_rate = _vector(target_rate_body, 3, "target_rate_body")
        requested_force = _vector(thrust_eci_n, 3, "thrust_eci_n")
        quat = _vector(_state_value(state, "attitude_quat_bn"), 4, "state.attitude_quat_bn")
        norm = float(np.linalg.norm(quat))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("state.attitude_quat_bn must have finite nonzero norm.")
        current = quaternion_to_dcm_bn(quat)
        omega = _vector(_state_value(state, "angular_rate_body_rad_s"), 3, "state.angular_rate_body_rad_s")
        mass = float(_state_value(state, "mass_kg"))
        if not np.isfinite(mass) or mass < dry:
            raise ValueError("state.mass_kg must be finite and at least dry_mass_kg.")

        # Bound the main engine and realize the gimbal rate/angle limits.  The
        # gimbal command is represented by transverse body angles (Y, Z).
        requested_norm = float(np.linalg.norm(requested_force))
        main_force_n = min(requested_norm, cfg.main_max_thrust_n) if mass > dry + 1.0e-12 else 0.0
        desired_gimbal = np.zeros(2)
        if main_force_n > 0.0:
            body_dir = current @ (requested_force / requested_norm)
            # Invert the same cone-angle and transverse azimuth used below.
            lateral = float(np.linalg.norm(body_dir[1:]))
            if lateral > 0.0:
                angle = min(math.atan2(lateral, body_dir[0]), cfg.gimbal_limit_rad)
                desired_gimbal = angle * (body_dir[1:] / lateral)
        gimbal_delta = cfg.gimbal_rate_rad_s * dt
        gimbal_step = desired_gimbal - self.gimbal_rad
        gimbal_step_norm = float(np.linalg.norm(gimbal_step))
        if gimbal_step_norm > gimbal_delta:
            gimbal_step *= gimbal_delta / gimbal_step_norm
        self.gimbal_rad += gimbal_step
        gimbal_norm = float(np.linalg.norm(self.gimbal_rad))
        if gimbal_norm > cfg.gimbal_limit_rad:
            self.gimbal_rad *= cfg.gimbal_limit_rad / gimbal_norm
        # Generate the force that the limited gimbal can actually deliver.
        if main_force_n > 0.0:
            transverse = float(np.linalg.norm(self.gimbal_rad))
            gimbal_dir = np.array(
                [
                    math.cos(transverse),
                    math.sin(transverse) * self.gimbal_rad[0] / max(transverse, 1.0e-15),
                    math.sin(transverse) * self.gimbal_rad[1] / max(transverse, 1.0e-15),
                ]
            )
            delivered_force = current.T @ (main_force_n * gimbal_dir)
        else:
            delivered_force = np.zeros(3)

        if main_force_n > 0.0:
            pointing_error_rad = math.atan2(float(np.linalg.norm(np.cross(body_dir, gimbal_dir))), body_dir @ gimbal_dir)
        else:
            pointing_error_rad = 0.0 if requested_norm == 0.0 else math.pi
        pointing_gate_ok = pointing_error_rad <= cfg.pointing_gate_rad + 1.0e-12
        if not pointing_gate_ok:
            # A commanded burn is inhibited until the gimbal catches the
            # requested inertial direction.  This keeps a large pointing error
            # from being mistaken for useful translational control.
            delivered_force = np.zeros(3)

        orientation_error = _rotation_error_body(current, target)
        attitude_torque = np.asarray(cfg.attitude_kp_n_m_per_rad) * orientation_error + np.asarray(
            cfg.attitude_kd_n_m_s_per_rad
        ) * (target_rate - omega)
        attitude_torque = np.clip(attitude_torque, -cfg.max_control_torque_n_m, cfg.max_control_torque_n_m)
        thrust_body = current @ delivered_force
        engine_torque_body = np.cross(np.asarray(cfg.main_engine_position_body_m, dtype=float), thrust_body)
        torque_needed = attitude_torque - loads.torque_body_nm - engine_torque_body

        # Aerodynamic effectors receive the first allocation.  Pinv handles
        # under-actuated or rank-deficient control surfaces deterministically.
        requested_surface = np.linalg.pinv(loads.control_jacobian_nm, rcond=1.0e-10) @ torque_needed
        requested_surface = np.clip(requested_surface, -cfg.surface_limit_rad, cfg.surface_limit_rad)
        max_delta = cfg.surface_rate_rad_s * dt
        delivered_surface = self.surface_rad + np.clip(requested_surface - self.surface_rad, -max_delta, max_delta)
        delivered_surface = np.clip(delivered_surface, -cfg.surface_limit_rad, cfg.surface_limit_rad)
        self.surface_rad = delivered_surface
        surface_torque = loads.control_jacobian_nm @ delivered_surface
        residual_torque = torque_needed - surface_torque

        if cfg.rcs_enabled and cfg.rcs_arm_m > 0.0:
            rcs_torque = np.clip(residual_torque, -cfg.rcs_max_torque_n_m, cfg.rcs_max_torque_n_m)
        else:
            rcs_torque = np.zeros(3)
        engine_flow = float(np.linalg.norm(delivered_force)) / (cfg.main_isp_s * G0_M_S2)
        rcs_flow = (
            float(np.linalg.norm(rcs_torque)) / (cfg.rcs_arm_m * cfg.rcs_isp_s * G0_M_S2)
            if cfg.rcs_arm_m > 0.0
            else 0.0
        )
        available_flow = max((mass - dry) / dt, 0.0)
        requested_flow = engine_flow + rcs_flow
        mass_flow = min(requested_flow, available_flow)
        if requested_flow > available_flow:
            scale = mass_flow / requested_flow
            delivered_force *= scale
            rcs_torque *= scale
            engine_flow *= scale
            rcs_flow *= scale
        if mass <= dry + 1.0e-12:
            delivered_force = np.zeros(3)
            rcs_torque = np.zeros(3)
            mass_flow = engine_flow = rcs_flow = 0.0

        self.rcs_propellant_kg += rcs_flow * dt
        engine_torque_body = np.cross(np.asarray(cfg.main_engine_position_body_m), current @ delivered_force)
        residual_after_rcs = attitude_torque - loads.torque_body_nm - surface_torque - engine_torque_body - rcs_torque
        telemetry: dict[str, Any] = {
            "orientation_error_body_rad": orientation_error.copy(),
            "attitude_torque_n_m": attitude_torque.copy(),
            "aerodynamic_torque_n_m": loads.torque_body_nm.copy(),
            "engine_torque_body_n_m": engine_torque_body.copy(),
            "surface_rad": delivered_surface.copy(),
            "surface_torque_n_m": surface_torque.copy(),
            "rcs_torque_n_m": rcs_torque.copy(),
            "residual_torque_n_m": residual_after_rcs.copy(),
            "requested_thrust_eci_n": requested_force.copy(),
            "delivered_thrust_eci_n": delivered_force.copy(),
            "gimbal_rad": self.gimbal_rad.copy(),
            "gimbal_angle_rad": float(np.linalg.norm(self.gimbal_rad)),
            "pointing_error_rad": pointing_error_rad,
            "pointing_error_deg": math.degrees(pointing_error_rad),
            "pointing_gate_rad": cfg.pointing_gate_rad,
            "pointing_gate_ok": pointing_gate_ok,
            "burn_inhibited_pointing": bool(not pointing_gate_ok),
            "main_mass_flow_kg_s": engine_flow,
            "rcs_mass_flow_kg_s": rcs_flow,
            "mass_flow_kg_s": mass_flow,
            "rcs_propellant_kg": self.rcs_propellant_kg,
            "fuel_limited": mass <= dry + 1.0e-12 or requested_flow > available_flow,
            "control_saturated": bool(np.linalg.norm(residual_after_rcs) > 1.0e-8),
        }
        self.last_telemetry = telemetry
        command = EntryDemand(
            thrust_eci_km_s2=np.zeros(3),
            torque_body_nm=rcs_torque + engine_torque_body,
            mode_flags={
                "physical_force_eci_n": delivered_force.copy(),
                "mass_flow_kg_s": mass_flow,
                "surface_rad": delivered_surface.copy(),
                "gimbal_rad": self.gimbal_rad.copy(),
                "rcs_torque_n_m": rcs_torque.copy(),
                "control_telemetry": telemetry,
            },
        )
        return command, telemetry


__all__ = ["EntryDemand", "EntryObservation", "AeroLoads", "EntryControl", "EntryControlConfig", "G0_M_S2", "TrimSolution", "solve_trim"]


@dataclass(frozen=True)
class TrimSolution:
    deflection_rad: np.ndarray
    residual_nm: np.ndarray
    attainable: bool
    minimum_margin_rad: float


def solve_trim(loads, limits_rad, *, tolerance_nm=1e-7):
    """Find a bounded static balance without spending attitude propellant."""
    from scipy.optimize import lsq_linear

    limits = np.broadcast_to(np.asarray(limits_rad, dtype=float), (3,))
    if np.any(limits <= 0) or not np.all(np.isfinite(limits)) or not math.isfinite(tolerance_nm) or tolerance_nm < 0:
        raise ValueError("Invalid trim limits")
    result = lsq_linear(
        loads.control_jacobian_nm, -loads.torque_body_nm, bounds=(-limits, limits), method="bvls", tol=1e-12
    )
    residual = loads.torque_body_nm + loads.control_jacobian_nm @ result.x
    return TrimSolution(
        result.x,
        residual,
        bool(result.success and np.linalg.norm(residual) <= tolerance_nm),
        float(np.min(limits - np.abs(result.x))),
    )
