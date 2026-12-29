from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, expm1, log1p

import numpy as np

from sim.core.interfaces import Actuator
from sim.core.models import Command
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.quaternion import quaternion_to_dcm_bn


def _validate_config_values(
    value: object,
    name: str,
    *,
    allow_none: bool = False,
    allow_positive_inf: bool = False,
) -> None:
    if value is None and allow_none:
        return
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if allow_positive_inf:
        valid = np.all(np.isfinite(array) | np.isposinf(array))
    else:
        valid = np.all(np.isfinite(array))
    if not valid:
        if allow_positive_inf:
            raise ValueError(f"{name} must contain finite values or positive infinity.")
        raise ValueError(f"{name} must contain finite values.")


def _validate_nonnegative_config_values(
    value: object,
    name: str,
    *,
    allow_none: bool = False,
    allow_positive_inf: bool = False,
) -> None:
    _validate_config_values(
        value,
        name,
        allow_none=allow_none,
        allow_positive_inf=allow_positive_inf,
    )
    if value is None and allow_none:
        return
    if np.any(np.asarray(value, dtype=float) < 0.0):
        raise ValueError(f"{name} must contain non-negative values.")


def _wheel_speed_after_drag(
    speed: float, motor: float, dry: float, viscous: float, inertia: float, dt: float
) -> float:
    """Reference solution for a held motor torque, splitting at a dry-friction stop."""
    drive = motor - dry
    if dry != 0.0 and speed * drive < 0.0:
        stop = -inertia * speed / drive if viscous == 0.0 else log1p(-viscous * speed / drive) / viscous * inertia
        if stop <= dt:
            dt -= stop
            speed = 0.0
            drive = motor - min(max(motor, -abs(dry)), abs(dry))
    if viscous == 0.0:
        return speed + dt * (drive / inertia)
    exponent = -viscous * dt / inertia
    return speed * exp(exponent) - drive * (expm1(exponent) / viscous)


@dataclass(frozen=True)
class ReactionWheelLimits:
    max_torque_nm: np.ndarray
    max_momentum_nms: np.ndarray
    wheel_axes_body: np.ndarray | None = None  # shape (3,N) or (N,3)
    wheel_inertia_kg_m2: np.ndarray | float | None = None
    max_speed_rad_s: np.ndarray | float | None = None
    torque_time_constant_s: float = 0.0
    viscous_friction_nms: np.ndarray | float = 0.0
    coulomb_friction_nm: np.ndarray | float = 0.0
    numeric_backend: str = "rust"

    def __post_init__(self) -> None:
        _validate_nonnegative_config_values(self.max_torque_nm, "max_torque_nm", allow_positive_inf=True)
        _validate_nonnegative_config_values(self.max_momentum_nms, "max_momentum_nms", allow_positive_inf=True)
        _validate_nonnegative_config_values(self.wheel_inertia_kg_m2, "wheel_inertia_kg_m2", allow_none=True)
        _validate_nonnegative_config_values(
            self.max_speed_rad_s,
            "max_speed_rad_s",
            allow_none=True,
            allow_positive_inf=True,
        )
        _validate_nonnegative_config_values(self.torque_time_constant_s, "torque_time_constant_s")
        _validate_nonnegative_config_values(self.viscous_friction_nms, "viscous_friction_nms")
        _validate_nonnegative_config_values(self.coulomb_friction_nm, "coulomb_friction_nm")


@dataclass(frozen=True)
class MagnetorquerLimits:
    max_dipole_a_m2: np.ndarray

    def __post_init__(self) -> None:
        _validate_config_values(self.max_dipole_a_m2, "max_dipole_a_m2", allow_positive_inf=True)


@dataclass(frozen=True)
class ThrusterPulseLimits:
    max_torque_nm: np.ndarray
    pulse_quantum_s: float = 0.02

    def __post_init__(self) -> None:
        _validate_nonnegative_config_values(self.max_torque_nm, "max_torque_nm", allow_positive_inf=True)
        _validate_nonnegative_config_values(self.pulse_quantum_s, "pulse_quantum_s")


@dataclass(frozen=True)
class ControlMomentGyroLimits:
    max_torque_nm: np.ndarray | float
    momentum_nms: np.ndarray | float
    gimbal_rate_limit_rad_s: np.ndarray | float = np.inf
    torque_time_constant_s: float = 0.0

    def __post_init__(self) -> None:
        _validate_config_values(self.max_torque_nm, "max_torque_nm", allow_positive_inf=True)
        _validate_config_values(self.momentum_nms, "momentum_nms", allow_positive_inf=True)
        # Positive infinity is the documented unlimited gimbal-rate default.
        _validate_config_values(self.gimbal_rate_limit_rad_s, "gimbal_rate_limit_rad_s", allow_positive_inf=True)
        _validate_config_values(self.torque_time_constant_s, "torque_time_constant_s")


@dataclass(frozen=True)
class WheelDesaturationLimits:
    momentum_fraction_threshold: float = 0.8
    unload_gain_s_inv: float = 0.02
    max_unload_torque_nm: float = 0.01

    def __post_init__(self) -> None:
        _validate_config_values(self.momentum_fraction_threshold, "momentum_fraction_threshold")
        _validate_config_values(self.unload_gain_s_inv, "unload_gain_s_inv")
        _validate_config_values(self.max_unload_torque_nm, "max_unload_torque_nm")


@dataclass
class AttitudeActuator(Actuator):
    reaction_wheels: ReactionWheelLimits | None = None
    magnetorquers: MagnetorquerLimits | None = None
    thruster_pulse: ThrusterPulseLimits | None = None
    control_moment_gyros: ControlMomentGyroLimits | None = None
    wheel_desaturation: WheelDesaturationLimits | None = None
    # Body-equivalent wheel momentum vector (N*m*s) for telemetry/compatibility.
    wheel_momentum_nms: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Per-wheel internal states (allocated lazily from wheel config).
    wheel_momentum_wheels_nms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wheel_speed_rad_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wheel_motor_torque_nm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cmg_torque_nm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _wheel_allocator_signature: tuple[tuple[int, int], tuple[float, ...]] | None = field(
        default=None, init=False, repr=False
    )
    _wheel_allocator_pinv: np.ndarray | None = field(default=None, init=False, repr=False)
    _wheel_staging_cache: tuple | None = field(default=None, init=False, repr=False)
    _wheel_native_prepared: bytes | None = field(default=None, init=False, repr=False)

    def apply(self, command: Command, limits: dict, dt_s: float) -> Command:
        applied, _ = self._apply_with_allocation(command, dt_s)
        return applied

    def _apply_with_allocation(self, command: Command, dt_s: float) -> tuple[Command, np.ndarray | None]:
        """Return the output and the primary devices' share of requested torque."""
        dt_s = float(dt_s)
        if not np.isfinite(dt_s):
            raise ValueError("dt_s must be finite")
        # Match the attitude propagator's guardrail: a stale timestamp cannot
        # integrate wheel momentum backward in time, so it becomes a zero step.
        dt_s = max(dt_s, 0.0)
        requested_torque = np.array(command.torque_body_nm, dtype=float)
        if requested_torque.shape != (3,) or not np.all(np.isfinite(requested_torque)):
            raise ValueError("command.torque_body_nm must be a finite three-vector")
        allocated_torque = np.zeros(3, dtype=float)
        auxiliary_torque = np.zeros(3, dtype=float)
        has_primary_device = False
        mode_flags = dict(command.mode_flags)
        pre_step_wheel_momentum_nms = np.array(self.wheel_momentum_nms, dtype=float).reshape(3)

        if self.reaction_wheels is not None:
            wheel_torque, rw_diag = self._apply_reaction_wheels(
                torque_body_cmd_nm=requested_torque - allocated_torque,
                dt_s=dt_s,
                mode_flags=mode_flags,
            )
            allocated_torque += wheel_torque
            has_primary_device = True
            mode_flags.update(rw_diag)

        if self.wheel_desaturation is not None and self.reaction_wheels is not None:
            h_now = np.array(self.wheel_momentum_nms, dtype=float).reshape(3)
            if np.linalg.norm(pre_step_wheel_momentum_nms) > np.linalg.norm(h_now):
                h_now = pre_step_wheel_momentum_nms
            unload_torque, desat_diag = self._desaturation_torque(h_now)
            auxiliary_torque += unload_torque
            mode_flags.update(desat_diag)

        if self.control_moment_gyros is not None:
            cmg_torque, cmg_diag = self._apply_control_moment_gyros(
                requested_torque - allocated_torque,
                dt_s=dt_s,
            )
            allocated_torque += cmg_torque
            has_primary_device = True
            mode_flags.update(cmg_diag)

        if self.thruster_pulse is not None:
            tp = self.thruster_pulse
            pulse_torque = np.clip(
                requested_torque - allocated_torque,
                -tp.max_torque_nm,
                tp.max_torque_nm,
            )
            if tp.pulse_quantum_s > 0.0:
                pulses = np.round(dt_s / tp.pulse_quantum_s)
                scale = 0.0 if pulses <= 0 else pulses * tp.pulse_quantum_s / dt_s
                pulse_torque *= min(float(scale), 1.0)
            allocated_torque += pulse_torque
            has_primary_device = True

        if self.magnetorquers is not None:
            mt_torque, mt_diag = self._apply_magnetorquers(
                requested_torque - allocated_torque,
                mode_flags,
            )
            allocated_torque += mt_torque
            has_primary_device = True
            mode_flags.update(mt_diag)

        torque = (allocated_torque if has_primary_device else requested_torque) + auxiliary_torque

        applied = Command(
            thrust_eci_km_s2=np.array(command.thrust_eci_km_s2, dtype=float),
            torque_body_nm=torque,
            mode_flags=mode_flags,
        )
        return applied, allocated_torque if has_primary_device else None

    @staticmethod
    def _as_vector(value: np.ndarray | float | None, n: int, default: float = 0.0) -> np.ndarray:
        if value is None:
            return np.full(n, float(default), dtype=float)
        arr = np.array(value, dtype=float).reshape(-1)
        if arr.size == 1:
            return np.full(n, float(arr[0]), dtype=float)
        if arr.size != n:
            raise ValueError(f"Expected scalar or length-{n} vector, got length {arr.size}.")
        return arr

    @staticmethod
    def _resolve_wheel_axes(wheel_axes_body: np.ndarray | None, n: int) -> np.ndarray:
        if wheel_axes_body is None:
            if n == 3:
                return np.eye(3, dtype=float)
            raise ValueError("wheel_axes_body is required when number of wheels is not 3.")
        axes = np.array(wheel_axes_body, dtype=float)
        if axes.ndim != 2:
            raise ValueError("wheel_axes_body must be a 2D array.")
        if axes.shape[0] == 3:
            g = axes.copy()
        elif axes.shape[1] == 3:
            g = axes.T.copy()
        else:
            raise ValueError("wheel_axes_body must have shape (3,N) or (N,3).")
        if g.shape[1] != n:
            raise ValueError(f"wheel_axes_body must contain {n} wheel axes.")
        if not np.all(np.isfinite(g)):
            raise ValueError("wheel_axes_body must contain finite values.")
        for k in range(n):
            norm = float(np.linalg.norm(g[:, k]))
            if not np.isfinite(norm) or norm <= 0.0:
                raise ValueError("wheel_axes_body contains a zero vector.")
            g[:, k] /= norm
        return g

    def _apply_reaction_wheels(
        self,
        torque_body_cmd_nm: np.ndarray,
        dt_s: float,
        mode_flags: dict,
    ) -> tuple[np.ndarray, dict[str, object]]:
        rw = self.reaction_wheels
        if rw is None:
            return torque_body_cmd_nm, {}
        backend = normalize_numeric_backend(rw.numeric_backend, error_message="reaction-wheel numeric_backend must be python or rust")

        n_wheels = int(np.asarray(rw.max_torque_nm, dtype=float).size)
        if n_wheels <= 0:
            return np.zeros(3, dtype=float), {}

        signature = tuple(
            None if value is None else ((array := np.asarray(value, dtype=float)).shape, array.tobytes())
            for value in (rw.wheel_axes_body, rw.max_torque_nm, rw.max_momentum_nms,
                          rw.max_speed_rad_s, rw.viscous_friction_nms,
                          rw.coulomb_friction_nm, rw.wheel_inertia_kg_m2)
        )
        cached = self._wheel_staging_cache
        if cached is None or cached[0] != signature:
            g = self._resolve_wheel_axes(rw.wheel_axes_body, n=n_wheels)
            max_torque_nm = np.abs(self._as_vector(rw.max_torque_nm, n=n_wheels, default=0.0))
            max_momentum_nms = np.abs(self._as_vector(rw.max_momentum_nms, n=n_wheels, default=np.inf))
            max_speed_rad_s = np.abs(self._as_vector(rw.max_speed_rad_s, n=n_wheels, default=np.inf))
            viscous_nms = np.abs(self._as_vector(rw.viscous_friction_nms, n=n_wheels, default=0.0))
            coulomb_nm = np.abs(self._as_vector(rw.coulomb_friction_nm, n=n_wheels, default=0.0))

            # Derive wheel inertia from explicit input or from h_max / w_max when available.
            j_kg_m2 = self._as_vector(rw.wheel_inertia_kg_m2, n=n_wheels, default=np.nan)
            inferred_mask = ~np.isfinite(j_kg_m2)
            if np.any(inferred_mask):
                infer_ok = np.isfinite(max_momentum_nms) & np.isfinite(max_speed_rad_s) & (max_speed_rad_s > 0.0)
                j_kg_m2[inferred_mask & infer_ok] = (
                    max_momentum_nms[inferred_mask & infer_ok] / max_speed_rad_s[inferred_mask & infer_ok]
                )
                j_kg_m2[~np.isfinite(j_kg_m2)] = 5e-4
            j_kg_m2 = np.clip(j_kg_m2, 1e-9, np.inf)
            cached = (signature, g, max_torque_nm, max_momentum_nms, max_speed_rad_s,
                      viscous_nms, coulomb_nm, j_kg_m2)
            # Geometry is covered by the value-based cache key above, including
            # in-place changes to the configured axes.
            axes_key = (g.shape, tuple(float(value) for value in g.reshape(-1)))
            if axes_key != self._wheel_allocator_signature or self._wheel_allocator_pinv is None:
                self._wheel_allocator_pinv = np.linalg.pinv(g)
                self._wheel_allocator_signature = axes_key
            self._wheel_staging_cache = cached
            prepared_values = (g, max_torque_nm, max_momentum_nms, max_speed_rad_s,
                               viscous_nms, coulomb_nm, j_kg_m2)
            # Only an omitted speed bound is allowed to use the native +inf sentinel.
            finite_required = (g, max_torque_nm, max_momentum_nms, viscous_nms, coulomb_nm, j_kg_m2)
            if rw.max_speed_rad_s is not None:
                finite_required = prepared_values
            self._wheel_native_prepared = (
                b"".join(np.asarray(value, dtype="<f8").tobytes() for value in prepared_values)
                if all(np.all(np.isfinite(value)) for value in finite_required)
                else None
            )
        _, g, max_torque_nm, max_momentum_nms, max_speed_rad_s, viscous_nms, coulomb_nm, j_kg_m2 = cached
        torque_tau_s = float(max(rw.torque_time_constant_s, 0.0))

        if self.wheel_speed_rad_s.size != n_wheels:
            self.wheel_speed_rad_s = np.zeros(n_wheels, dtype=float)
        if self.wheel_motor_torque_nm.size != n_wheels:
            self.wheel_motor_torque_nm = np.zeros(n_wheels, dtype=float)
        if self.wheel_momentum_wheels_nms.size != n_wheels:
            self.wheel_momentum_wheels_nms = np.zeros(n_wheels, dtype=float)

        wheel_torque_mode_flag = mode_flags.get("wheel_torque_cmd_nm", None)
        if wheel_torque_mode_flag is not None:
            tau_cmd = np.array(wheel_torque_mode_flag, dtype=float).reshape(-1)
            if tau_cmd.size != n_wheels:
                tau_cmd = -self._wheel_allocator_pinv @ np.array(torque_body_cmd_nm, dtype=float).reshape(3)
            elif not np.all(np.isfinite(tau_cmd)):
                raise ValueError("wheel_torque_cmd_nm must contain finite values.")
        else:
            tau_cmd = -self._wheel_allocator_pinv @ np.array(torque_body_cmd_nm, dtype=float).reshape(3)
        tau_cmd = np.clip(tau_cmd, -max_torque_nm, max_torque_nm)

        native_result = None
        if backend == "rust" and self._wheel_native_prepared is not None and np.isfinite(dt_s) and np.isfinite(torque_tau_s):
            from sim.rust_control_backend import reaction_wheel_step

            native_result = reaction_wheel_step(
                self._wheel_native_prepared, self.wheel_motor_torque_nm,
                self.wheel_speed_rad_s, tau_cmd, dt_s, torque_tau_s,
                allow_open_speed=rw.max_speed_rad_s is None,
            )
        if native_result is not None:
            tau_motor_eff = native_result[:n_wheels]
            omega_next = native_result[n_wheels:2*n_wheels]
            h_next = native_result[2*n_wheels:3*n_wheels]
            realized_tau_net = native_result[3*n_wheels:4*n_wheels]
            self.wheel_momentum_nms = native_result[4*n_wheels:4*n_wheels+3]
            torque_body_nm = native_result[4*n_wheels+3:]
            self.wheel_motor_torque_nm = tau_motor_eff
            self.wheel_speed_rad_s = omega_next
            self.wheel_momentum_wheels_nms = h_next
        else:
            # First-order wheel motor torque lag.
            if torque_tau_s <= 0.0:
                tau_motor = tau_cmd
            else:
                alpha = float(np.clip(dt_s / torque_tau_s, 0.0, 1.0))
                tau_motor = self.wheel_motor_torque_nm + alpha * (tau_cmd - self.wheel_motor_torque_nm)
            tau_motor = np.clip(tau_motor, -max_torque_nm, max_torque_nm)
            tau_motor_eff = tau_motor.copy()

            # Friction torque opposes wheel spin and reduces achievable wheel acceleration.
            omega = np.array(self.wheel_speed_rad_s, dtype=float)
            dry = np.where(omega == 0.0, np.clip(tau_motor_eff, -coulomb_nm, coulomb_nm), coulomb_nm * np.sign(omega))
            tau_fric = viscous_nms * omega + dry
            tau_net = tau_motor_eff - tau_fric

            # Block outward torque only at an existing limit. An unsaturated
            # wheel can still accept part of the impulse before reaching it.
            h_now = j_kg_m2 * omega
            sat_hi = ((h_now >= max_momentum_nms) | (omega >= max_speed_rad_s)) & (tau_net > 0.0)
            sat_lo = ((h_now <= -max_momentum_nms) | (omega <= -max_speed_rad_s)) & (tau_net < 0.0)
            saturated = sat_hi | sat_lo
            tau_net[saturated] = 0.0
            tau_motor_eff[saturated] = tau_fric[saturated]
            omega_next = omega.copy()
            if dt_s > 0.0:
                for i in np.flatnonzero(tau_net):
                    omega_next[i] = _wheel_speed_after_drag(
                        omega[i], tau_motor_eff[i], dry[i], viscous_nms[i], j_kg_m2[i], dt_s
                    )
            omega_next = np.clip(omega_next, -max_speed_rad_s, max_speed_rad_s)
            h_next = np.clip(j_kg_m2 * omega_next, -max_momentum_nms, max_momentum_nms)
            omega_next = h_next / j_kg_m2

            # Clipping can reduce the actual momentum change below the requested
            # net wheel torque.  Couple body torque to the realized momentum delta
            # so saturation cannot create angular impulse from nowhere.
            realized_tau_net = (
                (h_next - h_now) / dt_s if dt_s > 0.0 else tau_net.copy()
            )

            self.wheel_motor_torque_nm = tau_motor_eff
            self.wheel_speed_rad_s = omega_next
            self.wheel_momentum_wheels_nms = h_next
            self.wheel_momentum_nms = g @ h_next

            torque_body_nm = -(g @ realized_tau_net)
        diag = {
            "rw_num_wheels": int(n_wheels),
            "rw_torque_cmd_nm": tau_cmd.tolist(),
            "rw_motor_torque_nm": tau_motor_eff.tolist(),
            "rw_torque_applied_nm": tau_motor_eff.tolist(),
            "rw_net_wheel_torque_nm": realized_tau_net.tolist(),
            "rw_body_torque_applied_nm": torque_body_nm.tolist(),
            "rw_speed_rad_s": omega_next.tolist(),
            "rw_momentum_wheels_nms": h_next.tolist(),
            "rw_momentum_body_nms": self.wheel_momentum_nms.tolist(),
        }
        if backend == "rust":
            diag["rw_numeric_backend"] = "rust" if native_result is not None else "python"
        return torque_body_nm, diag

    def _apply_magnetorquers(self, torque_body_cmd_nm: np.ndarray, mode_flags: dict) -> tuple[np.ndarray, dict]:
        mt = self.magnetorquers
        if mt is None:
            return torque_body_cmd_nm, {}
        max_dipole = np.abs(np.array(mt.max_dipole_a_m2, dtype=float).reshape(-1))
        if max_dipole.size == 1:
            max_dipole = np.full(3, float(max_dipole[0]), dtype=float)
        if max_dipole.size != 3:
            raise ValueError("max_dipole_a_m2 must be scalar or length-3.")

        b_body = mode_flags.get("magnetic_field_body_t")
        if b_body is None and mode_flags.get("magnetic_field_eci_t") is not None:
            q = mode_flags.get("current_attitude_quat_bn")
            if q is not None:
                attitude = np.asarray(q, dtype=float).reshape(4)
                # The quaternion helper's identity fallback cannot establish
                # a body-frame field when the supplied attitude is unusable.
                with np.errstate(over="ignore", under="ignore"):
                    norm_squared = np.dot(attitude, attitude)
                if np.isfinite(norm_squared) and np.any(attitude):
                    c_bn = quaternion_to_dcm_bn(attitude)
                    b_body = c_bn @ np.array(mode_flags["magnetic_field_eci_t"], dtype=float).reshape(3)
        if b_body is None:
            return np.zeros(3, dtype=float), {
                "magnetorquer_mode": "no_b_field_zero_torque",
                "magnetorquer_dipole_cmd_a_m2": np.zeros(3, dtype=float).tolist(),
                "magnetorquer_torque_body_nm": np.zeros(3, dtype=float).tolist(),
            }

        b = np.array(b_body, dtype=float).reshape(3)
        if not np.all(np.isfinite(b)):
            raise ValueError("magnetic field must contain finite values.")
        b2 = float(np.dot(b, b))
        if b2 <= 1e-24:
            dipole = np.zeros(3, dtype=float)
            torque = np.zeros(3, dtype=float)
        else:
            desired = np.array(torque_body_cmd_nm, dtype=float).reshape(3)
            dipole = np.cross(b, desired) / b2
            dipole = np.clip(dipole, -max_dipole, max_dipole)
            torque = np.cross(dipole, b)
        return torque, {
            "magnetorquer_mode": "physical_b_cross_m",
            "magnetic_field_body_t": b.tolist(),
            "magnetorquer_dipole_cmd_a_m2": dipole.tolist(),
            "magnetorquer_torque_body_nm": torque.tolist(),
        }

    def _apply_control_moment_gyros(self, torque_body_cmd_nm: np.ndarray, *, dt_s: float) -> tuple[np.ndarray, dict]:
        cmg = self.control_moment_gyros
        if cmg is None:
            return torque_body_cmd_nm, {}
        max_torque = self._as_vector(cmg.max_torque_nm, 3, default=0.0)
        momentum = self._as_vector(cmg.momentum_nms, 3, default=0.0)
        rate_limit = self._as_vector(cmg.gimbal_rate_limit_rad_s, 3, default=np.inf)
        gimbal_torque_cap = np.zeros(3, dtype=float)
        # A locked axis or stationary rotor has zero authority, even when
        # the other parameter uses the unlimited (+inf) setting.
        active = (momentum != 0.0) & (rate_limit != 0.0)
        gimbal_torque_cap[active] = np.abs(momentum[active] * rate_limit[active])
        cap = np.minimum(np.abs(max_torque), gimbal_torque_cap)
        target = np.clip(np.array(torque_body_cmd_nm, dtype=float).reshape(3), -cap, cap)
        tau_s = float(max(cmg.torque_time_constant_s, 0.0))
        if tau_s > 0.0:
            alpha = float(np.clip(dt_s / tau_s, 0.0, 1.0))
            target = self.cmg_torque_nm + alpha * (target - self.cmg_torque_nm)
            target = np.clip(target, -cap, cap)
        self.cmg_torque_nm = target.copy()
        return target, {
            "cmg_torque_body_nm": target.tolist(),
            "cmg_torque_cap_nm": cap.tolist(),
        }

    def _desaturation_torque(self, h_body_nms: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        desat = self.wheel_desaturation
        if desat is None or self.reaction_wheels is None:
            return np.zeros(3, dtype=float), {}
        h_body = (
            np.array(self.wheel_momentum_nms, dtype=float).reshape(3)
            if h_body_nms is None
            else np.array(h_body_nms, dtype=float).reshape(3)
        )
        h_norm = float(np.linalg.norm(h_body))
        max_h = self._as_vector(self.reaction_wheels.max_momentum_nms, self.wheel_momentum_wheels_nms.size)
        fraction = float(np.clip(desat.momentum_fraction_threshold, 0.0, 1.0))
        threshold = fraction * float(np.linalg.norm(max_h)) if fraction > 0.0 else 0.0
        if h_norm <= threshold or h_norm <= 0.0:
            return np.zeros(3, dtype=float), {
                "wheel_desaturation_active": False,
                "wheel_desaturation_torque_body_nm": [0.0, 0.0, 0.0],
            }
        unload = -float(max(desat.unload_gain_s_inv, 0.0)) * h_body
        unload_norm = float(np.linalg.norm(unload))
        max_unload = float(max(desat.max_unload_torque_nm, 0.0))
        if max_unload <= 0.0:
            unload = np.zeros(3, dtype=float)
        if unload_norm > max_unload > 0.0:
            unload *= max_unload / unload_norm
        return unload, {
            "wheel_desaturation_active": True,
            "wheel_desaturation_torque_body_nm": unload.tolist(),
            "wheel_desaturation_momentum_norm_nms": h_norm,
        }
