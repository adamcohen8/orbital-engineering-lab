from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

import sim.aero.core as aero_core
from sim.acceleration.settings import acceleration_enabled_from_mode
from sim.core.interfaces import DynamicsModel
from sim.core.models import Command, StateTruth
from sim.dynamics.attitude.disturbances import DisturbanceTorqueConfig, DisturbanceTorqueModel
from sim.dynamics.attitude.rigid_body import (
    guard_attitude_state_output,
    propagate_attitude_exponential_map,
    rigid_body_derivatives,
)
from sim.dynamics.coupled_satellite import (
    CoupledDerivative,
    CoupledIntegratorConfig,
    CoupledSatelliteIntegrator,
    CoupledSatelliteState,
)
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.atmosphere import density_from_model
from sim.dynamics.orbit.eclipse import resolve_srp_geometry, srp_shadow_factor
from sim.dynamics.orbit.environment import EARTH_ROT_RATE_RAD_S
from sim.dynamics.orbit.epoch import resolve_time_dependent_env
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.dynamics.spacecraft_geometry import GeometryAreaProfile, RectangularPrismGeometry
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.quaternion import quaternion_to_dcm_bn


def _direct_command_acceleration(command: Command) -> np.ndarray | None:
    """Realized forces replace nominal acceleration but retain explicit fault bias."""
    flags = command.mode_flags
    if flags.get("physical_force_eci_n") is not None or flags.get("physical_force_body_n") is not None:
        bias = flags.get("actuator_fault_thrust_bias_eci_km_s2")
        return None if bias is None else np.asarray(bias, dtype=float).reshape(3)
    return np.asarray(command.thrust_eci_km_s2, dtype=float)


def _orbit_substep_schedule(
    start_s: float, duration_s: float, widths: Sequence[float],
) -> Iterator[tuple[float, float]]:
    """Preserve integration widths while bounding force epochs by the owner's interval."""
    clock = float(start_s)
    end = clock + float(duration_s)
    last = len(widths) - 1
    for index, h in enumerate(widths):
        # Summing decimal widths can drift past a closed ephemeris boundary.
        # Anchor the last stage to the owner's end, keeping the actual steps
        # identical to the time-independent native kernels.
        stop = clock + h
        if stop > end or (index == last and stop != end):
            clock = max(float(start_s), end - h)
            if clock + h > end:  # subtraction and addition can round differently
                clock = math.nextafter(clock, -math.inf)
            stop = clock + h
        yield clock, h
        clock = stop


def _profile_owners():
    return (
        GeometryAreaProfile.lookup,
        GeometryAreaProfile.projected_area_for_direction_m2,
        DisturbanceTorqueModel.total_torque_body_nm,
        DisturbanceTorqueModel.try_propagate_compiled,
        DisturbanceTorqueModel._drag_torque,
        DisturbanceTorqueModel._srp_torque,
        resolve_srp_geometry,
        aero_core.atmosphere_relative_velocity_eci_km_s,
    )


_PROFILE_OWNERS = _profile_owners()


def _uses_profile_torque_geometry(model, profile, env):
    """Built-in pressure torques look up both area and pressure center themselves."""
    return (
        type(profile) is GeometryAreaProfile
        and type(model) is DisturbanceTorqueModel
        and type(model.config) is DisturbanceTorqueConfig
        and model.config.geometry_area_profile is profile
        and not any(callable(value) for value in env.values())
        and _profile_owners() == _PROFILE_OWNERS
        and not vars(profile).keys() & {"lookup", "projected_area_for_direction_m2"}
        and not vars(model).keys() & {"total_torque_body_nm", "try_propagate_compiled", "_drag_torque", "_srp_torque"}
    )


_SRP_DIRECTION_ENV_KEYS = (
    "sun_dir_eci_unit",
    "sun_dir_eci",
    "sun_pos_eci_km",
    "sun_ephemeris_time_s",
    "sun_ephemeris_eci_km",
    "jd_utc",
    "jd_utc_start",
)


def _seed_srp_direction_from_config(stage_env: dict, disturbance_model: object | None) -> None:
    """Expose a config Sun direction when no absolute Sun geometry is present."""
    config = getattr(disturbance_model, "config", None)
    if config is None or not bool(getattr(config, "use_srp", False)):
        return
    if any(key in stage_env for key in _SRP_DIRECTION_ENV_KEYS):
        return
    stage_env["sun_dir_eci"] = np.array(config.sun_dir_eci, dtype=float, copy=True)


def _owned_default_orbit_propagator() -> OrbitPropagator:
    propagator = OrbitPropagator(integrator="rk4")
    propagator._pending_orbital_attitude_default_configuration = True
    return propagator


def _coupled_epoch(env, t_s, prop, model):
    """Keep paired ephemerides for Moon forces and unknown consumers."""
    from sim.dynamics.orbit.propagator import (
        drag_plugin,
        j3_plugin,
        j4_plugin,
        lift_plugin,
        spherical_harmonics_plugin,
        srp_plugin,
        third_body_sun_plugin,
    )

    required = None
    if type(prop) is OrbitPropagator and (model is None or type(model) is DisturbanceTorqueModel):
        needs_sun = model is not None and model.config.use_srp
        for plugin in prop.plugins:
            if plugin is srp_plugin or plugin is third_body_sun_plugin:
                needs_sun = True
            elif not any(plugin is known for known in (
                drag_plugin, lift_plugin, j2_plugin, j3_plugin, j4_plugin, spherical_harmonics_plugin,
            )):
                from sim.pro_perturbations.earth_radiation import EarthRadiationPressure
                from sim.pro_perturbations.ecom import ECOM2Radiation

                # Subclasses may consume additional ephemerides.
                if type(plugin) is EarthRadiationPressure or type(plugin) is ECOM2Radiation:
                    needs_sun = True
                else:
                    break
        else:
            if needs_sun:
                required = "sun"
    return resolve_time_dependent_env(env, t_s, required_bodies=required)


def _prepare_coupled_srp(position_eci_km, t_s, stage_env, geometry=None):
    """Supply SRP torque with the same stage Sun geometry as translation."""
    if "sun_pos_eci_km" not in stage_env:
        # Without an ephemeris the disturbance model owns its Sun direction.
        return
    if geometry is None:
        geometry = resolve_srp_geometry(position_eci_km, t_s, stage_env)
    if "sun_dir_eci" not in stage_env:
        stage_env.setdefault("sun_dir_eci_unit", geometry["sun_dir_sc_eci"])
    stage_env.setdefault("srp_distance_scale", geometry["distance_scale"])
    if "srp_shadow_factor" not in stage_env:
        stage_env["srp_shadow_factor"] = srp_shadow_factor(
            position_eci_km, t_s, stage_env, srp_geometry=geometry,
        )


class _ResourceRecordBatch:
    """Collect sparse subinterval records once per enclosing step.

    The cumulative resource_events ledger belongs to the controller and
    must remain on the live state for continuation.
    """

    fields = ("resource_loads", "resource_limits", "resource_activities", "resource_link_flows")

    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {}

    def collect(self, state: StateTruth, *, detach: bool = False) -> None:
        if state.resource_state is None:
            return
        for name in self.fields:
            rows = state.resource_state.pop(name, None)
            if isinstance(rows, list) and rows:
                # Resource models may reuse mutable staging rows. Once the
                # dynamics owner detaches them, the scheduler can move them.
                collected = self.rows.setdefault(name, [])
                if detach:
                    collected.extend(dict(row) for row in rows if isinstance(row, dict))
                else:
                    collected.extend(rows)

    def publish(self, state: StateTruth) -> None:
        if state.resource_state is not None:
            state.resource_state.update(self.rows)


@dataclass(frozen=True)
class OrbitalAttitudeDynamics(DynamicsModel):
    mu_km3_s2: float
    inertia_kg_m2: np.ndarray
    disturbance_model: DisturbanceTorqueModel | None = None
    area_m2: float = 1.0
    cd: float = 2.2
    cr: float = 1.2
    drag_area_m2: float | None = None
    lift_area_m2: float | None = None
    lift_coefficient: float = 0.0
    lift_axis_body: np.ndarray | None = None
    srp_area_m2: float | None = None
    use_rectangular_prism_for_aero_srp: bool = False
    rectangular_prism_dims_m: tuple[float, float, float] | None = None
    geometry_area_profile: GeometryAreaProfile | None = None
    orbit_substep_s: float | None = None
    attitude_substep_s: float | None = None
    propagate_attitude: bool = True
    orbit_propagator: OrbitPropagator = field(default_factory=_owned_default_orbit_propagator)
    acceleration_mode: str = "off"
    resource_model: object | None = None
    attitude_numeric_backend: str = "rust"
    coefficient_table: object | None = None
    aero_center_body_m: tuple[float, float, float] = (0., 0., 0.)
    _acceleration_enabled: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        backend = normalize_numeric_backend(self.attitude_numeric_backend, error_message="attitude_numeric_backend must be python or rust")
        object.__setattr__(self, "attitude_numeric_backend", backend)
        if self.coefficient_table is not None:
            from sim.dynamics.orbit.propagator import drag_plugin, lift_plugin
            if (not self.propagate_attitude or self.orbit_propagator.state_frame != "eci"
                    or self.orbit_propagator.integrator != "rk4"
                    or any(p in (drag_plugin, lift_plugin) for p in self.orbit_propagator.plugins)
                    or getattr(getattr(self.disturbance_model, "config", None), "use_drag", False)
                    or self.lift_axis_body is not None):
                raise ValueError("Coefficient tables require coupled ECI RK4 and exclusive aerodynamic ownership.")
        if self.geometry_area_profile is not None and self.use_rectangular_prism_for_aero_srp:
            raise ValueError("Use either geometry_area_profile or rectangular prism aero/SRP mode, not both.")
        if self.use_rectangular_prism_for_aero_srp:
            if self.rectangular_prism_dims_m is None:
                raise ValueError(
                    "rectangular_prism_dims_m must be provided when use_rectangular_prism_for_aero_srp=True."
                )
            if self.disturbance_model is None:
                raise ValueError(
                    "Rectangular prism aero/SRP mode requires coupled orbit+attitude disturbance simulation "
                    "(disturbance_model must be set)."
                )
        acceleration_enabled = acceleration_enabled_from_mode(self.acceleration_mode)
        object.__setattr__(self, "_acceleration_enabled", bool(acceleration_enabled))
        if bool(getattr(self.orbit_propagator, "_pending_orbital_attitude_default_configuration", False)):
            self.orbit_propagator.acceleration_mode = self.acceleration_mode
            delattr(self.orbit_propagator, "_pending_orbital_attitude_default_configuration")

    def step(self, state: StateTruth, command: Command, env: dict, dt_s: float) -> StateTruth:
        try:
            dt_s = float(dt_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("dynamics timestep must be finite and positive") from exc
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dynamics timestep must be finite and positive")
        if self.resource_model is None:
            end_s = float(state.t_s) + dt_s
            if not np.isfinite(end_s) or end_s <= state.t_s:
                raise ValueError("dynamics timestep must advance simulation time to a finite endpoint")
            return self._step_mechanical(state, command, env, dt_s)
        if self.orbit_propagator.state_frame != "eci":
            raise ValueError("spacecraft resources currently require Earth-centered ECI dynamics")
        substep_ratio = dt_s / self.resource_model.max_step_s
        if not np.isfinite(substep_ratio):
            raise ValueError("resource max_step_s is too small to subdivide the dynamics interval")
        count = max(1, int(np.ceil(substep_ratio)))
        h = dt_s / count
        start_s = float(state.t_s)
        end_s = start_s + dt_s
        clock_error = "resource timestep is too small to advance simulation time at the current epoch"
        if not np.isfinite(end_s) or start_s + (count - 1) * h >= end_s:
            raise ValueError(clock_error)
        # Resource evidence is accepted at each physical substep, while the
        # dynamics owner publishes one endpoint per outer interval.  Preserve
        # the current control-event ledger for continuation, but start a fresh
        # batch for per-load, limit, activity, and thermal-link rows so the
        # next substep cannot overwrite the previous one (and old batches do
        # not accumulate across output steps).
        record_batch = _ResourceRecordBatch()
        current = state.copy()
        if current.resource_state is not None:
            for name in record_batch.fields:
                current.resource_state.pop(name, None)
        flags = dict(command.mode_flags)
        if "delta_mass_kg" in flags:
            flags["delta_mass_kg"] = float(flags["delta_mass_kg"]) / count
        subcommand = Command(command.thrust_eci_km_s2, command.torque_body_nm, flags)
        for index in range(1, count + 1):
            # Derive each endpoint from the step start so repeated additions
            # cannot move load changes or the saved state off the owner clock.
            endpoint_s = end_s if index == count else start_s + index * h
            if endpoint_s <= current.t_s:
                raise ValueError(clock_error)
            following = self._step_mechanical(current, subcommand, env, h)
            following.t_s = endpoint_s
            following.resource_state = self.resource_model.advance(current, following, env, h)
            if following.resource_state is not None:
                following.resource_state = dict(following.resource_state)
                record_batch.collect(following, detach=True)
            current = following
        record_batch.publish(current)
        return current

    def _step_mechanical(self, state: StateTruth, command: Command, env: dict, dt_s: float) -> StateTruth:
        flags = command.mode_flags
        if not flags:
            return self._integrate_mechanical_interval(state, command, env, dt_s)
        flow = float(flags.get("mass_flow_kg_s", 0.0) or 0.0)
        floor = float(flags.get("min_mass_kg", 0.0))
        # The orbital actuator reports either a fixed/gimbaled mount moment
        # or the RCS contribution to a combined wheel and jet command.
        jet_torque = flags.get("rcs_torque_body_nm", flags.get("thruster_torque_body_nm"))
        if "mass_flow_kg_s" not in flags and "delta_mass_kg" in flags:
            # Interval totals determine cutoff even for prescribed acceleration.
            # Only physical loads need the inferred flow at each force evaluation.
            stage_mass = (
                self.coefficient_table is not None
                or np.any(flags.get("physical_force_body_n", ()))
                or np.any(flags.get("physical_force_eci_n", ()))
                or "actuator_fault_thrust_bias_eci_km_s2" in flags
            )
            # Opposed jets can expend propellant with zero net force.
            if stage_mass or (floor > 0.0 and (jet_torque is not None or np.any(command.thrust_eci_km_s2))):
                flow = float(flags["delta_mass_kg"]) / dt_s
            if stage_mass:
                flags = {**flags, "mass_flow_kg_s": flow}
                command = Command(command.thrust_eci_km_s2, command.torque_body_nm, flags)
        available = state.mass_kg - floor
        if not (flow > 0.0 and floor > 0.0 and available <= flow * dt_s + 1.0e-12):
            return self._integrate_mechanical_interval(state, command, env, dt_s)

        # Both fixed and dynamic attitude must stop thrust at exhaustion.
        # The last RK stage of a burn uses the left-hand force and flow.
        # Checking the dry mass there would drop 1/6 of the last microstep.
        end_s = state.t_s + dt_s
        cutoff = state
        coast_s = dt_s
        if available > 0.0:
            burn_s = min(dt_s, available / flow)
            burn_flags = {**flags, "min_mass_kg": 0.0, "delta_mass_kg": flow * burn_s}
            if state.t_s + burn_s < end_s:
                burn_flags.pop("attitude_state_override", None)
            burn = Command(command.thrust_eci_km_s2, command.torque_body_nm, burn_flags)
            cutoff = self._integrate_mechanical_interval(state, burn, env, burn_s)
            cutoff.mass_kg = max(floor, state.mass_kg - flow * burn_s)
            if cutoff.t_s >= end_s:
                return cutoff
            cutoff.mass_kg = floor
            coast_s = end_s - cutoff.t_s
        # Remove only the jet moment. The total can include independent
        # wheel torque and bias, and fault scaling follows jet allocation.
        if jet_torque is not None and not flags.get("actuator_fault_stuck_off"):
            scale = float(flags.get("actuator_fault_torque_scale", 1.0))
            coast_torque = command.torque_body_nm - scale * np.asarray(jet_torque, dtype=float)
            command = Command(command.thrust_eci_km_s2, coast_torque, flags)
        # Retain the same coupled stage sampling for force and torque
        # callbacks. The coupled owner gates thrust at dry mass only when
        # given a flow rate. Interval-only acceleration needs an explicit coast.
        if self.coefficient_table is not None or (
            "mass_flow_kg_s" in flags and self.propagate_attitude and not env.get("attitude_disabled")
            and self.orbit_propagator.state_frame == "eci"
        ):
            return self._integrate_mechanical_interval(cutoff, command, env, coast_s)
        coast_flags = {**flags, "mass_flow_kg_s": 0.0, "delta_mass_kg": 0.0}
        coast_flags.pop("physical_force_body_n", None)
        coast_flags.pop("physical_force_eci_n", None)
        coast_flags.pop("actuator_fault_thrust_bias_eci_km_s2", None)
        coast = Command(np.zeros(3), command.torque_body_nm, coast_flags)
        return self._integrate_mechanical_interval(cutoff, coast, env, coast_s)

    def _integrate_mechanical_interval(self, state: StateTruth, command: Command, env: dict, dt_s: float) -> StateTruth:
        if self.coefficient_table is not None:
            if env.get("attitude_disabled") or env.get("physical_aerodynamics"):
                raise ValueError("Incompatible table aerodynamic mode")
            return self._step_coupled_v2(state, command, env, dt_s)
        native_context = self._native_mechanical_context(command, env) if dt_s > 0.0 else None
        if native_context is not None:
            from sim.dynamics.attitude.rigid_body import _add_guardrail_counts

            raw_state = np.concatenate((state.position_eci_km, state.velocity_eci_km_s,
                                        state.attitude_quat_bn, state.angular_rate_body_rad_s))
            acceleration = _direct_command_acceleration(command)
            if acceleration is None:
                acceleration = np.zeros(3, dtype=float)
            zonal = bool(self.orbit_propagator.plugins)
            advance = native_context.step_with_j2 if zonal else native_context.step
            values, counts = advance(
                raw_state.tolist(), float(dt_s), self.orbit_substep_s, self.attitude_substep_s,
                acceleration.tolist(),
                np.asarray(command.torque_body_nm, dtype=float).tolist(),
            )
            _add_guardrail_counts(counts)
            vector = np.asarray(values, dtype=float)
            # Preserve the orbit diagnostic for the same native RK4 J2 kernel.
            self.orbit_propagator.last_numeric_path = "rust_native_zonal" if zonal else "rust_native_mechanical"
            if zonal:
                self.orbit_propagator.last_adaptive_step_info = None
            min_mass_kg = float(command.mode_flags.get("min_mass_kg", 0.0))
            if not np.isfinite(min_mass_kg):
                min_mass_kg = 0.0
            min_mass_kg = max(min_mass_kg, 0.0)
            mass_next = max(min_mass_kg, state.mass_kg - float(command.mode_flags.get("delta_mass_kg", 0.0)))
            return StateTruth(vector[:3].copy(), vector[3:6].copy(), vector[6:10].copy(),
                              vector[10:13].copy(), mass_next, state.t_s + dt_s)
        propagate_attitude = self.propagate_attitude and not bool(env.get("attitude_disabled", False))
        force_eci_n = np.asarray(command.mode_flags.get("physical_force_eci_n", (0.0, 0.0, 0.0)), dtype=float)
        force_body_n = np.asarray(command.mode_flags.get("physical_force_body_n", (0.0, 0.0, 0.0)), dtype=float)
        mass_flow_kg_s = float(command.mode_flags.get("mass_flow_kg_s", 0.0) or 0.0)
        if (
            propagate_attitude
            and self.orbit_propagator.state_frame == "eci"
            and (np.any(force_eci_n) or np.any(force_body_n) or mass_flow_kg_s > 0.0)
        ):
            return self._step_coupled_v2(state, command, env, dt_s)
        env_local = dict(env)
        q_force_evaluation = np.asarray(state.attitude_quat_bn, dtype=float)
        if propagate_attitude and dt_s > 0.0:
            q_force_evaluation, _ = propagate_attitude_exponential_map(
                quat_bn=q_force_evaluation,
                omega_body_rad_s=np.asarray(state.angular_rate_body_rad_s, dtype=float),
                inertia_kg_m2=self.inertia_kg_m2,
                torque_body_nm=np.asarray(command.torque_body_nm, dtype=float),
                dt_s=0.5 * float(dt_s),
                acceleration_mode=self.acceleration_mode,
                numeric_backend=self.attitude_numeric_backend,
            )
        if self.drag_area_m2 is not None and "drag_area_m2" not in env_local:
            env_local["drag_area_m2"] = float(self.drag_area_m2)
        if self.lift_area_m2 is not None and "lift_area_m2" not in env_local:
            env_local["lift_area_m2"] = float(self.lift_area_m2)
        if self.srp_area_m2 is not None:
            env_local["srp_area_m2"] = float(self.srp_area_m2)
        _seed_srp_direction_from_config(env_local, self.disturbance_model)
        area_profile = self.geometry_area_profile
        geom = self._rectangular_prism_geometry()
        base_env = dict(env_local)

        def stage_environment(
            position_eci_km: np.ndarray,
            velocity_eci_km_s: np.ndarray,
            t_s: float,
            quat_bn: np.ndarray,
        ) -> dict:
            """Build force inputs at the attitude and translational stage time.

            Directional projected areas must follow the attitude used by each
            orbit stage.  Reusing a full-step midpoint area for every orbit
            substep can apply the wrong force after a large attitude change.
            """

            stage_env = dict(base_env)
            if (
                self.lift_axis_body is not None
                and float(self.lift_coefficient) != 0.0
                and not bool(stage_env.get("physical_aerodynamics", False))
            ):
                c_bn = quaternion_to_dcm_bn(quat_bn)
                lift_axis_body = np.array(self.lift_axis_body, dtype=float).reshape(3)
                axis_norm = float(np.linalg.norm(lift_axis_body))
                if axis_norm > 0.0:
                    stage_env["lift_coefficient"] = float(self.lift_coefficient)
                    stage_env["lift_direction_eci"] = c_bn.T @ (lift_axis_body / axis_norm)

            if area_profile is None and not (
                self.use_rectangular_prism_for_aero_srp
                and geom is not None
                and self.disturbance_model is not None
            ):
                return stage_env

            c_bn = quaternion_to_dcm_bn(quat_bn)
            omega_raw = stage_env.get("drag_earth_rotation_rad_s", EARTH_ROT_RATE_RAD_S)
            v_rel_eci_km_s = aero_core.atmosphere_relative_velocity_eci_km_s(
                position_eci_km,
                velocity_eci_km_s,
                t_s=float(t_s),
                earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
                frame_model=str(stage_env.get("drag_frame_model", "inertial_z")),
                jd_utc_start=stage_env.get("jd_utc_start"),
                eop_path=stage_env.get("drag_eop_path"),
                dut1_s=stage_env.get("dut1_s"),
                xp_arcsec=stage_env.get("xp_arcsec"),
                yp_arcsec=stage_env.get("yp_arcsec"),
                dat_s=stage_env.get("dat_s"),
                tt_minus_utc_s=stage_env.get("tt_minus_utc_s"),
                ddpsi_rad=float(stage_env.get("ddpsi_rad", 0.0) or 0.0),
                ddeps_rad=float(stage_env.get("ddeps_rad", 0.0) or 0.0),
                eop_extrapolation=str(stage_env.get("eop_extrapolation", "error") or "error"),
            )
            v_rel_body = c_bn @ v_rel_eci_km_s
            if area_profile is not None:
                stage_env["drag_area_m2"] = area_profile.projected_area_for_direction_m2(-v_rel_body)
                area_for_direction = area_profile.projected_area_for_direction_m2
            else:
                stage_env["drag_area_m2"] = geom.projected_area_m2(-v_rel_body)
                area_for_direction = geom.projected_area_m2

            srp_geometry = resolve_srp_geometry(position_eci_km, t_s, stage_env)
            sun_dir_eci = np.array(srp_geometry["sun_dir_sc_eci"], dtype=float)
            if float(np.linalg.norm(sun_dir_eci)) > 0.0:
                sun_dir_body = c_bn @ sun_dir_eci
                stage_env["srp_area_m2"] = area_for_direction(-sun_dir_body)
            return stage_env

        x_orbit = np.empty(6, dtype=float)
        x_orbit[:3] = state.position_eci_km
        x_orbit[3:] = state.velocity_eci_km_s
        orbit_ctx = OrbitContext(
            mu_km3_s2=self.mu_km3_s2,
            mass_kg=state.mass_kg,
            area_m2=self.area_m2,
            cd=self.cd,
            cr=self.cr,
        )
        orbit_dt = self._effective_substep(self.orbit_substep_s, dt_s)
        direct_acceleration = _direct_command_acceleration(command)
        command_acceleration_eci_km_s2 = direct_acceleration
        total_force_eci_n = None
        if command.mode_flags.get("physical_force_eci_n") is not None or command.mode_flags.get("physical_force_body_n") is not None:
            c_bn_force = quaternion_to_dcm_bn(q_force_evaluation)
            total_force_eci_n = force_eci_n.reshape(3) + c_bn_force.T @ force_body_n.reshape(3)
            command_acceleration_eci_km_s2 = total_force_eci_n / max(float(state.mass_kg), 1.0e-12) / 1.0e3
            if direct_acceleration is not None:
                command_acceleration_eci_km_s2 += direct_acceleration

        # With attitude held fixed, force direction stays constant while
        # propellant consumption changes the acceleration.
        # The burn is already split at dry mass. Use the absolute stage
        # epoch so adaptive retries never consume propellant twice.
        varying_mass = mass_flow_kg_s > 0.0 and self.orbit_propagator.state_frame == "eci"

        def fixed_attitude_acceleration(stage_t: float, stage_x: np.ndarray) -> np.ndarray:
            mass = state.mass_kg - mass_flow_kg_s * (stage_t - state.t_s)
            if not np.isfinite(mass) or mass <= 0.0:
                raise ValueError("fixed-attitude burn requires a finite positive stage mass")
            acceleration = command_acceleration_eci_km_s2
            if total_force_eci_n is not None:
                acceleration = total_force_eci_n / mass / 1.0e3
                if direct_acceleration is not None:
                    acceleration += direct_acceleration
            return self.orbit_propagator.acceleration_at(
                t_s=stage_t,
                x_eci=stage_x,
                command_accel_eci_km_s2=acceleration,
                env=stage_environment(stage_x[:3], stage_x[3:], stage_t, q_force_evaluation),
                ctx=OrbitContext(self.mu_km3_s2, mass, self.area_m2, self.cd, self.cr),
            )

        q_command = np.asarray(state.attitude_quat_bn, dtype=float).copy()
        w_command = np.asarray(state.angular_rate_body_rad_s, dtype=float).copy()
        x_orbit_next = x_orbit.copy()
        widths = self._substep_sequence(dt_s, orbit_dt)
        for t_local, h in _orbit_substep_schedule(state.t_s, dt_s, widths):
            if varying_mass:
                x_orbit_next = self.orbit_propagator._propagate(
                    x_orbit_next, h, t_local, command_acceleration_eci_km_s2, base_env, orbit_ctx,
                    stage_acceleration=fixed_attitude_acceleration,
                )
                continue
            q_stage = q_command
            if propagate_attitude:
                q_stage, _ = propagate_attitude_exponential_map(
                    quat_bn=q_command,
                    omega_body_rad_s=w_command,
                    inertia_kg_m2=self.inertia_kg_m2,
                    torque_body_nm=np.asarray(command.torque_body_nm, dtype=float),
                    dt_s=0.5 * float(h),
                    acceleration_mode=self.acceleration_mode,
                    numeric_backend=self.attitude_numeric_backend,
                )
            stage_env = stage_environment(
                x_orbit_next[:3],
                x_orbit_next[3:],
                t_local + 0.5 * float(h),
                q_stage,
            )
            x_orbit_next = self.orbit_propagator.propagate(
                x_eci=x_orbit_next,
                dt_s=h,
                t_s=t_local,
                command_accel_eci_km_s2=command_acceleration_eci_km_s2,
                env=stage_env,
                ctx=orbit_ctx,
            )
            if propagate_attitude:
                q_command, w_command = propagate_attitude_exponential_map(
                    quat_bn=q_command,
                    omega_body_rad_s=w_command,
                    inertia_kg_m2=self.inertia_kg_m2,
                    torque_body_nm=np.asarray(command.torque_body_nm, dtype=float),
                    dt_s=float(h),
                    acceleration_mode=self.acceleration_mode,
                    numeric_backend=self.attitude_numeric_backend,
                )

        q_next = state.attitude_quat_bn.copy()
        w_next = state.angular_rate_body_rad_s.copy()
        if propagate_attitude:
            midpoint_truth = self._midpoint_translational_truth(
                state=state,
                x_orbit_next=x_orbit_next,
                dt_s=dt_s,
            )
            # Translation has already sampled its own areas. Only omit the
            # unused scalar areas for the built-in profile torque owner.
            if self.lift_axis_body is not None or not _uses_profile_torque_geometry(
                self.disturbance_model, area_profile, base_env
            ):
                env_local = stage_environment(
                    midpoint_truth.position_eci_km,
                    midpoint_truth.velocity_eci_km_s,
                    midpoint_truth.t_s,
                    q_force_evaluation,
                )
            disturbance_cfg = getattr(self.disturbance_model, "config", None)
            if self.disturbance_model is not None and bool(getattr(disturbance_cfg, "use_drag", False)):
                if "density_kg_m3" not in env_local:
                    env_local["density_kg_m3"] = density_from_model(
                        str(env_local.get("atmosphere_model", "exponential")).lower(),
                        midpoint_truth.position_eci_km,
                        midpoint_truth.t_s,
                        env=env_local,
                    )
                omega_raw = env_local.get("drag_earth_rotation_rad_s", EARTH_ROT_RATE_RAD_S)
                v_rel_eci_km_s = aero_core.atmosphere_relative_velocity_eci_km_s(
                    midpoint_truth.position_eci_km,
                    midpoint_truth.velocity_eci_km_s,
                    t_s=float(midpoint_truth.t_s),
                    earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
                    frame_model=str(env_local.get("drag_frame_model", "inertial_z")),
                    jd_utc_start=env_local.get("jd_utc_start"),
                    eop_path=env_local.get("drag_eop_path"),
                    dut1_s=env_local.get("dut1_s"),
                    xp_arcsec=env_local.get("xp_arcsec"),
                    yp_arcsec=env_local.get("yp_arcsec"),
                    dat_s=env_local.get("dat_s"),
                    tt_minus_utc_s=env_local.get("tt_minus_utc_s"),
                    ddpsi_rad=float(env_local.get("ddpsi_rad", 0.0) or 0.0),
                    ddeps_rad=float(env_local.get("ddeps_rad", 0.0) or 0.0),
                    eop_extrapolation=str(env_local.get("eop_extrapolation", "error") or "error"),
                )
                v_rel_eci_m_s = v_rel_eci_km_s * 1e3
                env_local["drag_v_rel_eci_m_s"] = v_rel_eci_m_s
                env_local["drag_v_rel_norm_m_s"] = float(np.linalg.norm(v_rel_eci_m_s))

            if self.disturbance_model is not None and bool(getattr(disturbance_cfg, "use_srp", False)):
                srp_geometry = resolve_srp_geometry(midpoint_truth.position_eci_km, midpoint_truth.t_s, env_local)
                env_local["sun_dir_eci_unit"] = np.asarray(srp_geometry["sun_dir_sc_eci"], dtype=float)
                env_local["srp_distance_scale"] = float(srp_geometry["distance_scale"])
                if "srp_shadow_factor" not in env_local:
                    env_local["srp_shadow_factor"] = srp_shadow_factor(
                        r_sc_eci_km=midpoint_truth.position_eci_km,
                        t_s=midpoint_truth.t_s,
                        env=env_local,
                        srp_geometry=srp_geometry,
                    )
            att_dt = self._effective_substep(self.attitude_substep_s, dt_s)
            attitude_substeps = np.asarray(self._substep_sequence(dt_s, att_dt), dtype=float)
            compiled_propagator = getattr(self.disturbance_model, "try_propagate_compiled", None)
            if type(self.disturbance_model) is DisturbanceTorqueModel:
                compiled_result = self.disturbance_model.try_propagate_compiled(
                    quat_bn=q_next,
                    omega_body_rad_s=w_next,
                    command_torque_body_nm=command.torque_body_nm,
                    position_eci_km=midpoint_truth.position_eci_km,
                    t_s=midpoint_truth.t_s,
                    env=env_local,
                    substeps_s=attitude_substeps,
                    acceleration_mode=self.acceleration_mode,
                    acceleration_enabled=self._acceleration_enabled,
                )
            elif callable(compiled_propagator):
                compiled_result = compiled_propagator(
                    quat_bn=q_next,
                    omega_body_rad_s=w_next,
                    command_torque_body_nm=command.torque_body_nm,
                    position_eci_km=midpoint_truth.position_eci_km,
                    t_s=midpoint_truth.t_s,
                    env=env_local,
                    substeps_s=attitude_substeps,
                    acceleration_mode=self.acceleration_mode,
                )
            else:
                compiled_result = None
            if compiled_result is not None:
                q_next, w_next = compiled_result
            else:
                att_state = StateTruth(
                    position_eci_km=np.array(midpoint_truth.position_eci_km, dtype=float),
                    velocity_eci_km_s=np.array(midpoint_truth.velocity_eci_km_s, dtype=float),
                    attitude_quat_bn=np.array(q_next, dtype=float),
                    angular_rate_body_rad_s=np.array(w_next, dtype=float),
                    mass_kg=float(state.mass_kg),
                    t_s=float(midpoint_truth.t_s),
                )
                for h in attitude_substeps:
                    att_state.attitude_quat_bn = q_next
                    att_state.angular_rate_body_rad_s = w_next
                    disturbance_torque = (
                        np.zeros(3)
                        if self.disturbance_model is None
                        else self.disturbance_model.total_torque_body_nm(att_state, env_local)
                    )
                    total_torque = command.torque_body_nm + disturbance_torque
                    q_next, w_next = propagate_attitude_exponential_map(
                        quat_bn=q_next,
                        omega_body_rad_s=w_next,
                        inertia_kg_m2=self.inertia_kg_m2,
                        torque_body_nm=total_torque,
                        dt_s=float(h),
                        acceleration_mode=self.acceleration_mode,
                        numeric_backend=self.attitude_numeric_backend,
                    )

        # Optional direct attitude state override for surrogate controller testing.
        if propagate_attitude:
            att_override = dict(command.mode_flags.get("attitude_state_override", {}) or {})
            if att_override:
                q_cmd = np.array(att_override.get("q_next_bn", q_next), dtype=float).reshape(-1)
                w_cmd = np.array(att_override.get("w_next_body_rad_s", w_next), dtype=float).reshape(-1)
                q_next, w_next = guard_attitude_state_output(q_cmd, w_cmd)
        delta_mass_kg = float(command.mode_flags.get("delta_mass_kg", max(0.0, mass_flow_kg_s) * dt_s))
        min_mass_kg = float(command.mode_flags.get("min_mass_kg", 0.0))
        if not np.isfinite(min_mass_kg):
            min_mass_kg = 0.0
        min_mass_kg = max(min_mass_kg, 0.0)
        mass_next = max(min_mass_kg, state.mass_kg - delta_mass_kg)

        return StateTruth(
            position_eci_km=x_orbit_next[:3],
            velocity_eci_km_s=x_orbit_next[3:],
            attitude_quat_bn=q_next,
            angular_rate_body_rad_s=w_next,
            mass_kg=mass_next,
            t_s=state.t_s + dt_s,
        )

    def _native_mechanical_context(self, command: Command, env: dict):
        """Select the fused point-mass or J2 split step with compatible torques."""
        prop = self.orbit_propagator
        if (
            type(self) is not OrbitalAttitudeDynamics or type(prop) is not OrbitPropagator
            or self.attitude_numeric_backend != "rust" or prop.numeric_backend != "rust"
            or prop.model != "two_body" or prop.integrator != "rk4"
            or (prop.plugins and (len(prop.plugins) != 1 or prop.plugins[0] is not j2_plugin
                                  or prop.state_frame != "eci" or "propagate" in vars(prop)
                                  or "_propagate" in vars(prop)))
            or not self.propagate_attitude or bool(env.get("attitude_disabled", False))
            or self.geometry_area_profile is not None or self.use_rectangular_prism_for_aero_srp
            or self.lift_axis_body is not None or self.coefficient_table is not None
        ):
            return None
        if command.mode_flags:
            # Metadata does not change point-mass mechanics. Physical wrench
            # inputs and overrides retain the existing coupled/Python owners.
            flags = command.mode_flags
            if dict(flags.get("attitude_state_override", {}) or {}):
                return None
            force_eci = np.asarray(flags.get("physical_force_eci_n", (0.0, 0.0, 0.0)), dtype=float)
            force_body = np.asarray(flags.get("physical_force_body_n", (0.0, 0.0, 0.0)), dtype=float)
            if np.any(force_eci) or np.any(force_body) or float(flags.get("mass_flow_kg_s", 0.0) or 0.0) > 0.0:
                return None
        model = self.disturbance_model
        gravity_gradient = False
        magnetic = False
        if model is not None:
            if type(model) is not DisturbanceTorqueModel:
                return None
            cfg = model.config
            if (
                not model._compiled_plan_supported
                or cfg.numeric_backend != "rust"
                or cfg.use_drag or cfg.use_srp
                or float(model.mu_km3_s2) != float(self.mu_km3_s2)
                or not np.array_equal(model.inertia_kg_m2, self.inertia_kg_m2)
            ):
                return None
            gravity_gradient = bool(model._compiled_enabled[0])
            magnetic = bool(model._compiled_enabled[1])
        from sim.rust_orbit_backend import _extension

        constructor = getattr(_extension(), "MechanicalContext", None)
        if constructor is None or (prop.plugins and not hasattr(constructor, "step_with_j2")):
            return None
        inertia = np.asarray(self.inertia_kg_m2, dtype=float).reshape(3, 3)
        key = (float(self.mu_km3_s2), inertia.tobytes(), gravity_gradient)
        if magnetic:
            constructor = getattr(constructor, "with_magnetic", None)
            if constructor is None:
                return None
            dipole = np.asarray(model.config.magnetic_dipole_body_a_m2, dtype=float).reshape(3)
            field = np.asarray(env.get("magnetic_field_eci_t", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
            if not np.all(np.isfinite(dipole)) or not np.all(np.isfinite(field)):
                return None
            provided = "magnetic_field_eci_t" in env
            key += (dipole.tobytes(), field.tobytes(), provided)
        cached = getattr(prop, "_rust_mechanical_context_cache", None)
        if cached is None or cached[0] != key:
            native = (constructor(float(self.mu_km3_s2), inertia.ravel().tolist(), gravity_gradient,
                                  dipole.tolist(), field.tolist(), provided)
                      if magnetic else constructor(float(self.mu_km3_s2), inertia.ravel().tolist(), gravity_gradient))
            cached = (key, native)
            prop._rust_mechanical_context_cache = cached
        return cached[1]

    def try_native_mechanical_history(
        self, state: StateTruth, command: Command, env: dict, widths_s: np.ndarray,
    ) -> np.ndarray | None:
        """Pure numerical history for a caller-owned constant-command interval.

        This API executes no scenario lifecycle, controller or event boundaries.
        The ordinary step method uses the same native numerical owner.
        """
        if self.orbit_propagator.plugins:
            # The history ABI only propagates an unperturbed point mass.
            return None
        if self.resource_model is not None:
            # Resource evolution belongs to step's outer interval owner.
            return None
        if command.mode_flags:
            # This numerical history does not carry mass or override telemetry.
            return None
        native = self._native_mechanical_context(command, env)
        if native is None:
            return None
        from sim.dynamics.attitude.rigid_body import _add_guardrail_counts

        vector = np.concatenate((state.position_eci_km, state.velocity_eci_km_s,
                                 state.attitude_quat_bn, state.angular_rate_body_rad_s))
        raw, counts = native.history(
            vector.tolist(), np.asarray(widths_s, dtype="<f8").tobytes(),
            self.orbit_substep_s, self.attitude_substep_s,
            np.asarray(command.thrust_eci_km_s2, dtype=float).tolist(),
            np.asarray(command.torque_body_nm, dtype=float).tolist(),
        )
        _add_guardrail_counts(np.asarray(counts, dtype=np.int64))
        self.orbit_propagator.last_numeric_path = "rust_native_mechanical_history"
        return np.frombuffer(raw, dtype="<f8").copy().reshape(-1, 13)

    def try_native_coupled_history(
        self, state: StateTruth, command: Command, env: dict, widths_s: np.ndarray,
    ) -> np.ndarray | None:
        """Propagate constant-command coupled RK4 intervals in one native call.

        This is deliberately narrower than the ordinary event-aware coupled
        owner. It is valid only for a caller-owned history with no resources,
        overrides, plugins, or actuator transitions. Every output interval is
        still integrated by the same native stage-consistent coupled owner used
        by :meth:`_try_native_coupled_step`.
        """
        if (self.resource_model is not None or command.mode_flags or self.coefficient_table is not None
                or self.orbit_propagator.plugins or np.any(command.thrust_eci_km_s2)):
            # A direct acceleration is not a fixed force in newtons.
            return None
        widths = np.asarray(widths_s, dtype="<f8").reshape(-1)
        if not widths.size or widths.size > 1_000_000:
            return None
        if not np.isfinite(widths).all() or np.any(widths <= 0.0):
            raise ValueError("coupled history widths must be finite and positive")
        return self._native_coupled_interval(state, command, env, float(widths.max()), widths)

    def _try_native_coupled_step(self, state: StateTruth, command: Command, env: dict, dt_s: float) -> StateTruth | None:
        """Exact native owner for point-mass physical wrench and GG/magnetic torques."""
        return self._native_coupled_interval(state, command, env, dt_s)

    def _native_coupled_interval(
        self, state: StateTruth, command: Command, env: dict, dt_s: float, widths: np.ndarray | None = None,
    ) -> StateTruth | np.ndarray | None:
        """Share eligibility, state preparation and integration limits between scalar and history calls."""
        prop = self.orbit_propagator
        if (type(self) is not OrbitalAttitudeDynamics or type(prop) is not OrbitPropagator
                or self.attitude_numeric_backend != "rust" or prop.numeric_backend != "rust"
                or prop.model != "two_body" or prop.integrator != "rk4" or prop.state_frame != "eci"
                or self.geometry_area_profile is not None
                or self.use_rectangular_prism_for_aero_srp or self.lift_axis_body is not None
                or not self.propagate_attitude or bool(env.get("attitude_disabled", False))
                or dt_s <= 0.0 or not np.isfinite(dt_s)
                or not np.isfinite(self.mu_km3_s2) or self.mu_km3_s2 <= 0.0
                or not np.isfinite(state.t_s + dt_s)
                or dict(command.mode_flags.get("attitude_state_override", {}) or {})):
            return None
        model = self.disturbance_model
        enabled = np.zeros(4, dtype=np.int64)
        dipole = np.zeros(3, dtype=float)
        if model is not None:
            if type(model) is not DisturbanceTorqueModel:
                return None
            cfg = model.config
            if (not model._compiled_plan_supported or cfg.numeric_backend != "rust"
                    or (not prop.plugins and (cfg.use_drag or cfg.use_srp)) or float(model.mu_km3_s2) != float(self.mu_km3_s2)
                    or not np.array_equal(model.inertia_kg_m2, self.inertia_kg_m2)):
                return None
            enabled[:] = model._compiled_enabled
            dipole = np.asarray(cfg.magnetic_dipole_body_a_m2, dtype=float).reshape(3)
        inertia = np.asarray(self.inertia_kg_m2, dtype=float).reshape(3, 3)
        force_eci = np.asarray(command.mode_flags.get("physical_force_eci_n", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
        force_body = np.asarray(command.mode_flags.get("physical_force_body_n", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
        torque = np.asarray(command.torque_body_nm, dtype=float).reshape(3)
        field = np.asarray(env.get("magnetic_field_eci_t", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
        mass_flow = max(float(command.mode_flags.get("mass_flow_kg_s", 0.0)), 0.0)
        minimum_mass = max(float(command.mode_flags.get("min_mass_kg", 0.0)), 0.0)
        vector = np.concatenate((state.position_eci_km, state.velocity_eci_km_s,
                                 state.attitude_quat_bn, state.angular_rate_body_rad_s,
                                 np.asarray([state.mass_kg], dtype=float)))
        if (not all(np.all(np.isfinite(value)) for value in (vector, inertia, force_eci, force_body, torque, dipole, field))
                or not np.isfinite(mass_flow) or not np.isfinite(minimum_mass) or not np.isfinite(state.t_s)
                or state.mass_kg <= 0.0 or abs(float(np.linalg.norm(state.attitude_quat_bn)) - 1.0) > 1e-10
                or np.any(np.abs(state.angular_rate_body_rad_s) > 1e6) or np.any(np.abs(torque) > 1e12)):
            return None
        orbit_step = self._effective_substep(self.orbit_substep_s, dt_s)
        attitude_step = self._effective_substep(self.attitude_substep_s, dt_s)
        if not np.any(torque) and not np.any(state.angular_rate_body_rad_s) and not np.any(enabled):
            attitude_step = orbit_step
        maximum = min(orbit_step, attitude_step)
        # Older native wheels do not check for a stalled microstep clock.
        # Retain the callback owner's explicit advance check in this case.
        if maximum < np.spacing(max(abs(state.t_s), abs(state.t_s + dt_s))):
            return None
        from sim.rust_orbit_backend import _extension

        constructor = getattr(_extension(), "MechanicalContext", None)
        if constructor is None or not hasattr(constructor, "coupled_step"):
            return None
        key = (float(self.mu_km3_s2), inertia.tobytes(), False)
        cached = getattr(prop, "_rust_mechanical_context_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, constructor(float(self.mu_km3_s2), inertia.ravel().tolist(), False))
            prop._rust_mechanical_context_cache = cached
        from sim.dynamics.attitude.rigid_body import _add_guardrail_counts

        if widths is not None:
            function = getattr(cached[1], "coupled_history", None)
            # Each scalar call caps its substep at the interval width. A
            # shorter final interval may need a different cap even for the
            # same configured step, owing to roundoff in (t + dt) - t.
            if (function is None or not np.isfinite(maximum) or maximum <= 0.0
                    or widths.min() < maximum or dt_s / maximum > 1_000_000.0):
                return None
            with np.errstate(over="ignore", invalid="ignore"):
                end = float(state.t_s) + float(widths.sum())
            if not np.isfinite(end) or maximum < np.spacing(abs(end)):
                return None
            raw, counts = function(
                vector.tolist(), float(state.t_s), widths.tobytes(), float(maximum),
                force_eci.tolist(), force_body.tolist(), mass_flow, minimum_mass,
                torque.tolist(), enabled.tolist(), dipole.tolist(), field.tolist(), "magnetic_field_eci_t" in env,
            )
            rows = np.frombuffer(raw, dtype="<f8").reshape(widths.size + 1, 14)
            _add_guardrail_counts(counts)
            prop.last_numeric_path = "rust_native_coupled_mechanical_history"
            return rows.copy()
        if prop.plugins:
            function = getattr(cached[1], "coupled_force_step", None)
            if function is None or model is None:
                return None
            inputs = self._native_coupled_force_inputs(state, env, model)
            if inputs is None:
                return None
            force_context, disturbance_context, stage_callback = inputs
            values, counts = function(
                vector.tolist(), float(state.t_s), float(dt_s), float(maximum), force_eci.tolist(), force_body.tolist(),
                mass_flow, minimum_mass, torque.tolist(), force_context, disturbance_context, stage_callback,
            )
        else:
            values, counts = cached[1].coupled_step(
                vector.tolist(), float(state.t_s), float(dt_s), float(maximum), force_eci.tolist(), force_body.tolist(),
                mass_flow, minimum_mass, torque.tolist(), enabled.tolist(), dipole.tolist(), field.tolist(),
                "magnetic_field_eci_t" in env,
            )
        _add_guardrail_counts(counts)
        result = np.asarray(values, dtype=float)
        prop.last_numeric_path = "rust_native_coupled_force_plan" if prop.plugins else "rust_native_coupled_mechanical"
        return StateTruth(result[:3].copy(), result[3:6].copy(), result[6:10].copy(), result[10:13].copy(),
                          float(result[13]), float(state.t_s + dt_s))

    def _native_coupled_force_inputs(self, state: StateTruth, env: dict, model: DisturbanceTorqueModel):
        """Retain native coefficients while visiting each authoritative stage environment."""
        if self.rectangular_prism_dims_m is not None:
            return None
        from sim.dynamics.orbit.environment import srp_pressure_n_m2
        from sim.dynamics.orbit.rust_force_plan import _CODES, make_plan, native_force_plan_codes
        from sim.rust_orbit_backend import native_harmonic_degree_limit

        prop = self.orbit_propagator
        if any(plugin not in _CODES for plugin in prop.plugins) or not model._refresh_mutable_facet_staging():
            return None
        config = model.config
        static_vectors = (model._compiled_magnetic_dipole, model._compiled_drag_cp_offset,
                          model._compiled_drag_facet_normals, model._compiled_drag_facet_areas,
                          model._compiled_drag_facet_cd, model._compiled_drag_facet_cp_offsets,
                          model._compiled_srp_cp_offset, model._compiled_srp_facet_normals,
                          model._compiled_srp_facet_areas, model._compiled_srp_facet_cp_offsets,
                          config.sun_dir_eci, env.get("sun_dir_eci_unit", env.get("sun_dir_eci", config.sun_dir_eci)))
        if (not all(np.all(np.isfinite(value)) for value in static_vectors)
                or not all(np.isfinite(value) and value >= 0.0 for value in (
                    config.drag_area_m2, config.drag_cd, config.srp_area_m2, config.srp_cr))):
            return None
        base_env = dict(env)
        _seed_srp_direction_from_config(base_env, model)
        if self.drag_area_m2 is not None:
            base_env.setdefault("drag_area_m2", float(self.drag_area_m2))
        if self.lift_area_m2 is not None:
            base_env.setdefault("lift_area_m2", float(self.lift_area_m2))
        if self.srp_area_m2 is not None:
            base_env["srp_area_m2"] = float(self.srp_area_m2)
        initial6 = np.concatenate((state.position_eci_km, state.velocity_eci_km_s))
        context = OrbitContext(self.mu_km3_s2, state.mass_kg, self.area_m2, self.cd, self.cr)
        if native_force_plan_codes(prop, base_env) is None:
            return None
        if any(_CODES[plugin] == 1 for plugin in prop.plugins):
            from sim.dynamics.orbit.propagator import _current_harmonic_table, spherical_harmonics_plugin

            if _current_harmonic_table(base_env) is None:
                spherical_harmonics_plugin(state.t_s, initial6, base_env, context)
            harmonic = base_env.get("_compiled_spherical_harmonics_terms")
            if (harmonic is None or not harmonic.all_normalized
                    or harmonic.n_max > native_harmonic_degree_limit()):
                return None
        codes, _, _, dimensions, _, force_stage, force_context = make_plan(prop, initial6, state.t_s, base_env, context)
        if (force_context is None or (1 in codes and dimensions[0] > native_harmonic_degree_limit())):
            return None
        disturbance_context = model._native_disturbance_context(base_env)
        if disturbance_context is None:
            return None
        field = np.asarray(env.get("magnetic_field_eci_t", (0.0, 0.0, 0.0)), dtype=float).reshape(3).tolist()
        provided = float("magnetic_field_eci_t" in env)
        shared_drag_frame = str(base_env.get("drag_frame_model", "inertial_z")) == str(base_env.get("drag_frame_model", "simple"))

        def stage_callback(t_s, raw_state):
            x = np.asarray(raw_state, dtype=float).reshape(6)
            result = list(force_stage(t_s, raw_state))
            stage_env = dict(base_env)
            epoch = _coupled_epoch(base_env, t_s, prop, model)
            for key in ("sun_pos_eci_km", "moon_pos_eci_km"):
                if key not in stage_env and key in epoch:
                    stage_env[key] = epoch[key]
            density = 0.0
            wind = np.zeros(3)
            wind_norm = 0.0
            if config.use_drag:
                if "density_kg_m3" in stage_env:
                    density = float(stage_env["density_kg_m3"])
                elif 2 in codes:
                    density = float(result[9])
                else:
                    density = density_from_model(str(stage_env.get("atmosphere_model", "exponential")).lower(), x[:3], t_s, env=stage_env)
                if "drag_v_rel_eci_m_s" in stage_env:
                    wind = np.asarray(stage_env["drag_v_rel_eci_m_s"], dtype=float).reshape(3)
                elif 2 in codes and shared_drag_frame:
                    wind = np.asarray(result[10:13], dtype=float) * 1e3
                else:
                    omega_raw = stage_env.get("drag_earth_rotation_rad_s", EARTH_ROT_RATE_RAD_S)
                    wind = aero_core.atmosphere_relative_velocity_eci_km_s(
                        x[:3], x[3:], t_s=t_s,
                        earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
                        frame_model=str(stage_env.get("drag_frame_model", "inertial_z")),
                        jd_utc_start=stage_env.get("jd_utc_start"), eop_path=stage_env.get("drag_eop_path"),
                        dut1_s=stage_env.get("dut1_s"), xp_arcsec=stage_env.get("xp_arcsec"), yp_arcsec=stage_env.get("yp_arcsec"),
                        dat_s=stage_env.get("dat_s"), tt_minus_utc_s=stage_env.get("tt_minus_utc_s"),
                        ddpsi_rad=float(stage_env.get("ddpsi_rad", 0.0) or 0.0), ddeps_rad=float(stage_env.get("ddeps_rad", 0.0) or 0.0),
                        eop_extrapolation=str(stage_env.get("eop_extrapolation", "error") or "error"),
                    ) * 1e3
                wind_norm = float(stage_env["drag_v_rel_norm_m_s"]) if "drag_v_rel_eci_m_s" in stage_env and "drag_v_rel_norm_m_s" in stage_env else float(np.sqrt(np.dot(wind, wind)))
            sun = np.zeros(3)
            pressure = 0.0
            if config.use_srp:
                _prepare_coupled_srp(x[:3], t_s, stage_env)
                sun = np.asarray(stage_env.get("sun_dir_eci_unit", stage_env.get("sun_dir_eci", config.sun_dir_eci)), dtype=float).reshape(3)
                norm = float(np.sqrt(np.dot(sun, sun)))
                if norm > 0.0:
                    if "sun_dir_eci_unit" not in stage_env:
                        sun = sun / norm
                    shadow = float(stage_env["srp_shadow_factor"]) if "srp_shadow_factor" in stage_env else float(srp_shadow_factor(x[:3], t_s, stage_env))
                    if shadow > 0.0:
                        pressure = srp_pressure_n_m2(stage_env) * float(stage_env.get("srp_distance_scale", 1.0)) * config.srp_cr * shadow
            return result + field + [provided, float(density)] + wind.tolist() + [wind_norm] + sun.tolist() + [float(pressure)]

        return force_context, disturbance_context, stage_callback

    def _step_coupled_v2(self, state: StateTruth, command: Command, env: dict, dt_s: float) -> StateTruth:
        """Run the production v2 stage-consistent coupled physics path."""

        # Both prescribed acceleration and additive bias require a force
        # proportional to stage mass. The fused kernel accepts only fixed forces.
        direct_acceleration = _direct_command_acceleration(command)
        if direct_acceleration is not None and not np.any(direct_acceleration):
            direct_acceleration = None
        if self.coefficient_table is None and direct_acceleration is None:
            native = self._try_native_coupled_step(state, command, env, dt_s)
            if native is not None:
                return native

        force_eci_n = np.asarray(command.mode_flags.get("physical_force_eci_n", (0.0, 0.0, 0.0)), dtype=float)
        force_body_n = np.asarray(command.mode_flags.get("physical_force_body_n", (0.0, 0.0, 0.0)), dtype=float)
        commanded_torque = np.asarray(command.torque_body_nm, dtype=float)
        mass_flow_kg_s = max(float(command.mode_flags.get("mass_flow_kg_s", 0.0)), 0.0)
        minimum_mass_kg = max(float(command.mode_flags.get("min_mass_kg", 0.0)), 0.0)
        environment = dict(env)

        def derivative(t_s: float, stage: CoupledSatelliteState, _control: object) -> CoupledDerivative:
            propellant_available = stage.mass_kg > minimum_mass_kg + 1.0e-12
            active_force_eci = force_eci_n if propellant_available or mass_flow_kg_s == 0.0 else np.zeros(3)
            active_force_body = force_body_n if propellant_available or mass_flow_kg_s == 0.0 else np.zeros(3)
            active_mass_flow = mass_flow_kg_s if propellant_available else 0.0
            c_bn = quaternion_to_dcm_bn(stage.attitude_quat_bn)
            total_force_eci_n = active_force_eci + c_bn.T @ active_force_body
            stage_truth = StateTruth(
                position_eci_km=stage.position_eci_km,
                velocity_eci_km_s=stage.velocity_eci_km_s,
                attitude_quat_bn=stage.attitude_quat_bn,
                angular_rate_body_rad_s=stage.angular_rate_body_rad_s,
                mass_kg=stage.mass_kg,
                t_s=t_s,
            )
            stage_env = self._coupled_stage_environment(
                stage_truth,
                environment,
                attitude_dcm_bn=c_bn,
            )
            orbit_ctx = OrbitContext(
                mu_km3_s2=self.mu_km3_s2,
                mass_kg=stage.mass_kg,
                area_m2=self.area_m2,
                cd=self.cd,
                cr=self.cr,
            )
            state6 = np.hstack((stage.position_eci_km, stage.velocity_eci_km_s))
            aero_torque = np.zeros(3)
            if self.coefficient_table is not None:
                loads = self.coefficient_table.evaluate(
                    stage_truth, stage_env, command.mode_flags.get("surface_rad", (0., 0., 0.)),
                    self.aero_center_body_m,
                )
                total_force_eci_n += loads.force_eci_n
                aero_torque = loads.torque_body_nm
            if direct_acceleration is not None and (propellant_available or mass_flow_kg_s == 0.0):
                total_force_eci_n += direct_acceleration * 1000 * stage.mass_kg
            acceleration = self.orbit_propagator.acceleration_at(
                t_s=t_s,
                x_eci=state6,
                command_accel_eci_km_s2=total_force_eci_n / stage.mass_kg / 1.0e3,
                env=stage_env,
                ctx=orbit_ctx,
            )
            disturbance = (
                np.zeros(3)
                if self.disturbance_model is None
                else self.disturbance_model.total_torque_body_nm(stage_truth, stage_env)
            )
            total_torque = commanded_torque + disturbance + aero_torque
            omega = stage.angular_rate_body_rad_s
            _, angular_acceleration = rigid_body_derivatives(
                stage.attitude_quat_bn, omega, self.inertia_kg_m2, total_torque,
                numeric_backend=self.attitude_numeric_backend,
            )
            return CoupledDerivative(
                position_rate_km_s=stage.velocity_eci_km_s,
                velocity_rate_km_s2=acceleration,
                angular_acceleration_body_rad_s2=angular_acceleration,
                mass_rate_kg_s=-active_mass_flow,
                actuator_state_rate=np.empty(0, dtype=float),
            )

        orbit_step = self._effective_substep(self.orbit_substep_s, dt_s)
        attitude_step = self._effective_substep(self.attitude_substep_s, dt_s)
        if (
            self.coefficient_table is None
            and not np.any(commanded_torque)
            and not np.any(state.angular_rate_body_rad_s)
            and (
                self.disturbance_model is None
                or (
                    type(self.disturbance_model) is DisturbanceTorqueModel
                    and not self.disturbance_model._compiled_has_disturbances
                )
            )
        ):
            # A static attitude makes the body-to-inertial force transform
            # constant. Preserve the exact coupled equations while avoiding
            # needless attitude microsteps during long coasts/steady burns.
            attitude_step = orbit_step
        integrator = CoupledSatelliteIntegrator(
            CoupledIntegratorConfig(orbit_step, attitude_step),
            derivative,
            numeric_backend=self.orbit_propagator.numeric_backend,
        )
        initial = CoupledSatelliteState(
            position_eci_km=state.position_eci_km,
            velocity_eci_km_s=state.velocity_eci_km_s,
            attitude_quat_bn=state.attitude_quat_bn,
            angular_rate_body_rad_s=state.angular_rate_body_rad_s,
            mass_kg=state.mass_kg,
            actuator_state=np.empty(0, dtype=float),
            t_s=state.t_s,
        )
        final = integrator.propagate(initial, end_time_s=state.t_s + dt_s).final_state
        q_next = final.attitude_quat_bn
        w_next = final.angular_rate_body_rad_s
        attitude_override = dict(command.mode_flags.get("attitude_state_override", {}) or {})
        if attitude_override:
            q_next, w_next = guard_attitude_state_output(
                np.asarray(attitude_override.get("q_next_bn", q_next), dtype=float),
                np.asarray(attitude_override.get("w_next_body_rad_s", w_next), dtype=float),
            )
        return StateTruth(
            position_eci_km=final.position_eci_km,
            velocity_eci_km_s=final.velocity_eci_km_s,
            attitude_quat_bn=q_next,
            angular_rate_body_rad_s=w_next,
            mass_kg=max(float(final.mass_kg), minimum_mass_kg),
            t_s=final.t_s,
        )

    def _coupled_stage_environment(
        self,
        state: StateTruth,
        env: dict,
        *,
        attitude_dcm_bn: np.ndarray | None = None,
    ) -> dict:
        stage_env = dict(env)
        resolved_epoch = _coupled_epoch(env, state.t_s, self.orbit_propagator, self.disturbance_model)
        for key in ("sun_pos_eci_km", "moon_pos_eci_km"):
            if key not in stage_env and key in resolved_epoch:
                stage_env[key] = resolved_epoch[key]
        _seed_srp_direction_from_config(stage_env, self.disturbance_model)
        if self.drag_area_m2 is not None:
            stage_env.setdefault("drag_area_m2", float(self.drag_area_m2))
        if self.lift_area_m2 is not None:
            stage_env.setdefault("lift_area_m2", float(self.lift_area_m2))
        if self.srp_area_m2 is not None:
            stage_env["srp_area_m2"] = float(self.srp_area_m2)
        c_bn = (
            quaternion_to_dcm_bn(state.attitude_quat_bn)
            if attitude_dcm_bn is None
            else attitude_dcm_bn
        )
        if (self.lift_axis_body is not None and float(self.lift_coefficient) != 0.0
                and not stage_env.get("physical_aerodynamics", False)):
            axis = np.asarray(self.lift_axis_body, dtype=float).reshape(3)
            norm = float(np.linalg.norm(axis))
            if norm > 0.0:
                stage_env["lift_coefficient"] = float(self.lift_coefficient)
                stage_env["lift_direction_eci"] = c_bn.T @ (axis / norm)
        area_profile = self.geometry_area_profile
        geometry = self._rectangular_prism_geometry()
        srp_geometry = None
        if area_profile is not None or geometry is not None:
            omega_raw = stage_env.get("drag_earth_rotation_rad_s", EARTH_ROT_RATE_RAD_S)
            relative_velocity = aero_core.atmosphere_relative_velocity_eci_km_s(
                state.position_eci_km,
                state.velocity_eci_km_s,
                t_s=float(state.t_s),
                earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
                frame_model=str(stage_env.get("drag_frame_model", "inertial_z")),
                jd_utc_start=stage_env.get("jd_utc_start"),
                eop_path=stage_env.get("drag_eop_path"),
                dut1_s=stage_env.get("dut1_s"),
                xp_arcsec=stage_env.get("xp_arcsec"),
                yp_arcsec=stage_env.get("yp_arcsec"),
                dat_s=stage_env.get("dat_s"),
                tt_minus_utc_s=stage_env.get("tt_minus_utc_s"),
                ddpsi_rad=float(stage_env.get("ddpsi_rad", 0.0) or 0.0),
                ddeps_rad=float(stage_env.get("ddeps_rad", 0.0) or 0.0),
                eop_extrapolation=str(stage_env.get("eop_extrapolation", "error") or "error"),
            )
            body_velocity = c_bn @ relative_velocity
            area_owner = area_profile if area_profile is not None else geometry
            stage_env["drag_area_m2"] = area_owner.projected_area_for_direction_m2(-body_velocity) if area_profile is not None else area_owner.projected_area_m2(-body_velocity)
            srp_geometry = resolve_srp_geometry(state.position_eci_km, state.t_s, stage_env)
            sun_direction = np.asarray(srp_geometry["sun_dir_sc_eci"], dtype=float)
            if float(np.linalg.norm(sun_direction)) > 0.0:
                body_sun = c_bn @ sun_direction
                stage_env["srp_area_m2"] = area_owner.projected_area_for_direction_m2(-body_sun) if area_profile is not None else area_owner.projected_area_m2(-body_sun)
        if getattr(getattr(self.disturbance_model, "config", None), "use_srp", False):
            _prepare_coupled_srp(state.position_eci_km, state.t_s, stage_env, srp_geometry)
        return stage_env

    def _rectangular_prism_geometry(self) -> RectangularPrismGeometry | None:
        dims = self.rectangular_prism_dims_m
        if dims is None:
            return None
        return RectangularPrismGeometry(lx_m=float(dims[0]), ly_m=float(dims[1]), lz_m=float(dims[2]))

    @staticmethod
    def _effective_substep(substep_s: float | None, dt_s: float) -> float:
        if substep_s is None:
            return dt_s
        return max(min(float(substep_s), dt_s), 1e-9)

    @staticmethod
    def _substep_sequence(total_dt_s: float, h_s: float) -> list[float]:
        if h_s >= total_dt_s:
            return [float(total_dt_s)]
        n = int(np.floor(total_dt_s / h_s))
        steps = [float(h_s)] * n
        rem = float(total_dt_s - n * h_s)
        if rem > 1e-12:
            steps.append(rem)
        return steps

    @staticmethod
    def _midpoint_translational_truth(state: StateTruth, x_orbit_next: np.ndarray, dt_s: float) -> StateTruth:
        x_orbit_now = np.empty(6, dtype=float)
        x_orbit_now[:3] = state.position_eci_km
        x_orbit_now[3:] = state.velocity_eci_km_s
        x_mid = 0.5 * (x_orbit_now + np.array(x_orbit_next, dtype=float).reshape(6))
        return StateTruth(
            position_eci_km=np.array(x_mid[:3], dtype=float),
            velocity_eci_km_s=np.array(x_mid[3:], dtype=float),
            attitude_quat_bn=np.array(state.attitude_quat_bn, dtype=float),
            angular_rate_body_rad_s=np.array(state.angular_rate_body_rad_s, dtype=float),
            mass_kg=float(state.mass_kg),
            t_s=float(state.t_s + 0.5 * dt_s),
        )
