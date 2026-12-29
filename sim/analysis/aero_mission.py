"""Bounded single-spacecraft ONP atmospheric steering study.

Screening prescribes the commanded attitude and holds loads over each step.
Full evaluation advances the coupled quaternion, mass and thermal network.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from sim.aero.core import sutton_graves_heat_rate_w_m2
from sim.aero.tables import CoefficientTable
from sim.analysis.vehicle_definition import (
    VehicleDefinition,
    resolve_vehicle_definition,
)
from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_J2
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2 as MU
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM as RE
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.quaternion import dcm_to_quaternion_bn, quaternion_to_dcm_bn

DRY = 187.0
VE = 320 * 9.80665
DEFAULTS = dict(
    vehicle=None,
    mode="aero",
    mass_kg=211.0,
    target_deg=10.0,
    entry_dv_m_s=115.84,
    rollout_km=96.0,
    bank_deg=90.0,
    alpha_deg=40.0,
    passes=1,
    restore_each=False,
    density_scale=1.0,
    aero_scale=1.0,
    delay_s=0.0,
    thrust_scale=1.0,
    fidelity="full",
    step_scale=1.0,
    thermal=True,
    reserve_kg=0.0,
    heat_limit_k=2000.0,
    pressure_limit_pa=5000.0,
    flux_limit_w_m2=500000.0,
    load_limit_g=5.0,
    heating_scale=1.0,
    moment_scale=1.0,
    heat_capacity_scale=1.0,
    initial_speed_error_m_s=0.0,
    alpha_exit_deg=40.0,
    hold_bank=False,
    numeric_backend="rust",
)

# Physical vehicle data have one owner in an entry case.  These names are
# common scenario-object fields, but accepting them beside ``vehicle`` would
# make precedence implicit (and would allow a partial vehicle to be silently
# combined with a different case input).
_AMBIGUOUS_VEHICLE_FIELDS = frozenset(
    {
        "vehicle_id",
        "dry_mass_kg",
        "inertia_kg_m2",
        "mass_properties",
        "aero",
        "thermal",
        "power",
        "propulsion",
        "control",
        "components",
    }
)


def validate_case(config):
    if not isinstance(config, dict):
        raise ValueError("Unknown atmospheric pass inputs")
    unknown = set(config) - DEFAULTS.keys()
    ambiguous = sorted(unknown & _AMBIGUOUS_VEHICLE_FIELDS)
    if ambiguous:
        fields = ", ".join(ambiguous)
        raise ValueError(
            f"Ambiguous vehicle override(s): {fields}. Put all reusable vehicle data under vehicle."
        )
    if unknown:
        raise ValueError("Unknown atmospheric pass inputs")
    c = {**DEFAULTS, **config}
    c["numeric_backend"] = normalize_numeric_backend(
        c["numeric_backend"], error_message="numeric_backend must be python or rust"
    )
    vehicle = resolve_vehicle_definition(c.get("vehicle"))
    c["vehicle"] = vehicle.to_mapping()
    for key, choices in (("mode", ("aero", "direct", "hybrid")), ("fidelity", ("full", "screen"))):
        if c[key] not in choices:
            raise ValueError(f"Invalid {key}")
    for k in ("restore_each", "thermal", "hold_bank"):
        if type(c[k]) is not bool:
            raise ValueError(k)
    if type(c["passes"]) is not int or not 1 <= c["passes"] <= 8:
        raise ValueError("passes must be 1..8")
    for key, lo, hi in (
        ("mass_kg", 188, 600),
        ("target_deg", 0, 20),
        ("entry_dv_m_s", 80, 150),
        ("rollout_km", 70, 125),
        ("bank_deg", -110, 110),
        ("alpha_deg", 0, 75),
        ("alpha_exit_deg", 0, 75),
        ("density_scale", 0.1, 4),
        ("aero_scale", 0.1, 3),
        ("delay_s", 0, 60),
        ("thrust_scale", 0.5, 1.5),
        ("step_scale", 0.25, 2),
        ("reserve_kg", 0, 400),
        ("heat_limit_k", 200, 5000),
        ("pressure_limit_pa", 1, 1e6),
        ("flux_limit_w_m2", 1, 1e8),
        ("load_limit_g", 0.1, 100),
        ("heating_scale", 0.1, 3),
        ("moment_scale", 0.1, 10),
        ("heat_capacity_scale", 0.5, 2),
        ("initial_speed_error_m_s", -5, 5),
    ):
        if type(c[key]) not in (float, int) or not lo <= c[key] <= hi:
            raise ValueError(f"{key} outside [{lo},{hi}]")
    if c["mass_kg"] <= vehicle.dry_mass_kg + c["reserve_kg"]:
        raise ValueError("No usable propellant for the selected vehicle")
    return c


def unit(x):
    return x / max(1e-15, float(np.linalg.norm(x)))


def smooth(u):
    return 0.5 - 0.5 * math.cos(math.pi * min(1, max(0, u)))


def reference(wind, h, alpha, bank):
    """Rotate the wind frame about the direction of travel, then pitch."""
    a, b = math.radians(alpha), math.radians(bank)
    up = np.cross(wind, h)
    lift = up * math.cos(b) + h * math.sin(b)
    return np.stack(
        (math.cos(a) * wind + math.sin(a) * lift, np.cross(lift, wind), math.cos(a) * lift - math.sin(a) * wind)
    )


def _angle(h):
    return math.degrees(math.atan2(math.hypot(*h[:2]), h[2]))


def initial_state(mass):
    r = np.array([-6876.919549909443, 129.40670323556117, 0.0])
    v = np.array([-0.14322519693199928, -7.611260716752658, 0.0])
    # J2-balanced equatorial circular initial state for both strategies.
    r = unit(r) * (RE + 500.0)
    v = unit(v) * math.sqrt(MU / (RE + 500.0) * (1 + 1.5 * EARTH_J2 * (RE / (RE + 500.0)) ** 2))
    return StateTruth(r, v, np.array([0.5, -0.5, -0.5, 0.5]), np.zeros(3), mass, 0.0)


class Guidance:
    """Causal event state machine. All phases share the same propagated state."""

    def __init__(self, c):
        self.c = c
        self.vehicle = resolve_vehicle_definition(c.get("vehicle"))
        self.dry_mass_kg = self.vehicle.dry_mass_kg
        self.main_thrust_n = float(self.vehicle.propulsion.get("main_thrust_n", 800.0))
        self.ve_m_s = float(self.vehicle.propulsion.get("main_isp_s", 320.0)) * 9.80665
        self.phase = "turn_plane" if c["mode"] == "direct" else "entry"
        self.phase_start = 0.0
        self.burn_dv = 0.0
        self.passes = 0
        self.roll_start = None
        self.recovery = None
        self.verified = []
        self.events = []
        self.sign = 1.0
        self.verify_start = None
        self.normal_sign = None
        self.decision = "running"
        self.inbound = False

    def switch(self, phase, t):
        self.phase = phase
        self.phase_start = t
        self.events.append(dict(phase=phase, time_s=t))

    def step(self, s, alt, radial, h, wind, normal, dt):
        c = self.c
        t = s.t_s
        age = t - self.phase_start
        thrust = np.zeros(3)
        force = self.main_thrust_n * c["thrust_scale"]
        a = b = 0.0
        if self.phase == "entry":
            # At a common equatorial start, point retrograde through the burn.
            a = 180.0
            if age >= 2:
                left = c["entry_dv_m_s"] - self.burn_dv
                if left > 1e-6:
                    thrust = -unit(s.velocity_eci_km_s) * min(force, -s.mass_kg * self.ve_m_s * math.expm1(-left / self.ve_m_s) / dt)
                else:
                    self.switch("descent", t)
                    age = 0.0
        if self.phase == "descent":
            a = 180 * (1 - smooth(age / 190)) + c["alpha_deg"] * smooth((age - 190) / 400)
            b = c["bank_deg"] * smooth((age - 900) / 500)
            if alt < 125 and radial < 0:
                self.inbound = True
            if self.inbound and alt <= c["rollout_km"] and self.roll_start is None and not c["hold_bank"]:
                self.roll_start = t + c["delay_s"]
                self.events.append(dict(phase="rollout_command", time_s=t))
            if self.roll_start is not None:
                fraction = smooth((t - self.roll_start) / 80)
                b *= 1 - fraction
                a += fraction * (c["alpha_exit_deg"] - c["alpha_deg"])
            if self.inbound and alt >= 125 and radial > 0:
                self.passes += 1
                self.inbound = False
                self.roll_start = None
                if self.passes < c["passes"] and not c["restore_each"]:
                    self.switch("eccentric", t)
                else:
                    from sim.flight_software.entry_transfer import EquatorialTransfer as Recovery

                    self.recovery = Recovery(
                        max_thrust_n=force, dry_mass_kg=self.dry_mass_kg,
                        reserve_mass_kg=c["reserve_kg"], ve_m_s=self.ve_m_s,
                    )
                    self.switch("recovery", t)
            elif not self.inbound and age > 3600:
                self.decision = "missed_entry"
            elif self.inbound and age > 4400:
                self.decision = "no_exit"
        elif self.phase == "eccentric":
            a = c["alpha_exit_deg"]
            if radial < 0:
                self.switch("descent", t)
                self.phase_start = t - 1600.0
        elif self.phase == "recovery":
            a = c["alpha_exit_deg"] * (1 - smooth(age / 250))
            from sim.flight_software.entry_transfer import TransferObservation

            observation = TransferObservation(s.position_eci_km.copy(), s.velocity_eci_km_s.copy(), s.mass_kg)
            phase, thrust = self.recovery.step(observation, dt)
            if phase == "failed":
                self.decision = "recovery_failed"
            elif phase == "verify":
                if self.passes < c["passes"]:
                    self.switch("prepare_entry", t)
                elif c["mode"] == "hybrid":
                    self.switch("turn_plane", t)
                else:
                    self.switch("verify", t)
            if a == 0:
                return reference(unit(np.cross(h, s.position_eci_km)), h, 0.0, 0.0), thrust, phase
            return reference(wind, normal, a, 0.0), thrust, phase
        elif self.phase == "prepare_entry":
            a = 180 * smooth(age / 200)
            if age >= 250:
                self.burn_dv = 0.0
                self.switch("entry", t)
        elif self.phase == "turn_plane":
            # Free node longitude. Normal thrust preserves speed in the continuous limit.
            err = c["target_deg"] - _angle(h)
            if self.normal_sign is None:
                self.sign = 1.0 if err >= 0 else -1.0
            if c["mode"] == "hybrid" and age == 0 and abs(unit(s.position_eci_km)[2]) > 0.24 * math.hypot(*h[:2]):
                self.phase_start = t + dt
                return reference(wind, normal, 0.0, 0.0), thrust, "node_coast"
            sensitivity = float(unit(np.cross(h, unit(s.position_eci_km)))[2]) / max(1e-10, math.hypot(*h[:2]))
            if self.normal_sign is None:
                self.normal_sign = 1.0 if abs(sensitivity) < 1e-6 or sensitivity * err > 0 else -1.0
            if abs(err) < 0.001 or self.sign * err < 0:
                self.switch("verify", t)
            elif age >= 160:
                direction = self.normal_sign
                dv = math.radians(abs(err)) * np.linalg.norm(s.velocity_eci_km_s) * 1000 / max(0.1, abs(sensitivity))
                thrust = direction * h * min(force, s.mass_kg * dv / dt)
            if self.phase == "turn_plane":
                direction = self.normal_sign
                return (
                    np.stack(
                        [
                            direction * h,
                            -direction * unit(s.velocity_eci_km_s),
                            unit(np.cross(unit(s.velocity_eci_km_s), h)),
                        ]
                    ),
                    thrust,
                    "turn_plane",
                )
        if self.phase == "verify":
            self.verified.append(alt)
            if self.verify_start is None:
                self.verify_start = t
            if t - self.verify_start >= 5730:
                self.decision = "completed"
        return reference(wind, normal, a, b), thrust, self.phase


def _resources(c, vehicle: VehicleDefinition):
    from sim.spacecraft_resources import SpacecraftResources

    if not vehicle.thermal or not bool(vehicle.thermal.get("enabled", False)):
        raise ValueError(f"Vehicle {vehicle.vehicle_id!r} does not define an enabled thermal model.")
    th = vehicle.scaled_thermal(
        heat_capacity_scale=c["heat_capacity_scale"],
        heating_scale=c["heating_scale"],
    )
    table = vehicle.aero["coefficient_table"]
    return SpacecraftResources.from_specs(
        dict(
            numeric_backend=c["numeric_backend"],
            thermal=th,
            power=copy.deepcopy(vehicle.power),
            aero={
                "nose_radius_m": float(vehicle.aero.get("nose_radius_m", 0.5)),
                "drag_area_m2": float(vehicle.aero.get("drag_area_m2", table.get("area_m2", 1.0))),
                "cd": float(vehicle.aero.get("cd", 0.9)),
            },
        )
    )


def _step_size(g, alt):
    screen = g.c["fidelity"] == "screen"
    if g.phase in ("turn_plane", "entry"):
        dt = 0.5
    elif g.phase == "recovery":
        dt = 1.0
    elif alt < 145:
        dt = 2.0 if screen else 0.5
    else:
        dt = 8.0 if screen else 2.0
    return dt * g.c["step_scale"]


def _temperatures(s):
    resources = s.resource_state or {}
    if "temperature_k" in resources:
        return {"temperature": float(resources["temperature_k"])}
    return {
        k.split(".")[1]: float(v)
        for k, v in resources.items()
        if k.startswith("thermal_node.") and k.endswith(".temperature_k")
    }


def _thermal_peak_from_state(state):
    """Return the authoritative resource-node peak and its accepted time."""

    resource_state = getattr(state, "resource_state", None) or {}
    best = None
    for key, value in resource_state.items():
        if not key.startswith("thermal_node.") or not key.endswith(".peak_temperature_k"):
            continue
        try:
            temperature = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(temperature):
            continue
        node_id = key[len("thermal_node.") : -len(".peak_temperature_k")]
        try:
            time_s = float(resource_state.get(f"thermal_node.{node_id}.peak_time_s", state.t_s))
        except (TypeError, ValueError):
            time_s = float(state.t_s)
        candidate = (temperature, time_s, node_id)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is not None:
        return best
    temperatures = _temperatures(state)
    if not temperatures:
        return None
    node_id, temperature = max(temperatures.items(), key=lambda item: item[1])
    return float(temperature), float(state.t_s), node_id


def _rate(target, last, dt):
    # Navigation-to-body orientation has a negative skew rate.
    diff = last @ target.T
    return np.array([diff[2, 1] - diff[1, 2], diff[0, 2] - diff[2, 0], diff[1, 0] - diff[0, 1]]) / (2 * dt)


def run_case(config):
    """Run one validated case and retain interval-start evidence in SI and km."""
    from sim.flight_software.entry_control import EntryControl, EntryControlConfig, EntryObservation

    c = validate_case(config)
    vehicle = resolve_vehicle_definition(c["vehicle"])
    g = Guidance(c)
    full = c["fidelity"] == "full"
    s = initial_state(c["mass_kg"])
    prop = OrbitPropagator(plugins=[j2_plugin], integrator="rk4")
    if c["initial_speed_error_m_s"]:
        s.velocity_eci_km_s += unit(s.velocity_eci_km_s) * c["initial_speed_error_m_s"] / 1000
    spec = vehicle.coefficient_table(aero_scale=c["aero_scale"], moment_scale=c["moment_scale"])
    table = CoefficientTable.from_spec(spec)
    heat_rate_coefficient = vehicle.heat_rate_coefficient * c["heating_scale"]
    inertia = np.diag(vehicle.inertia_for_mass(s.mass_kg))
    control_spec = vehicle.control
    propulsion = vehicle.propulsion
    default_kp = tuple(np.diag(inertia) * 0.10)
    default_kd = tuple(np.diag(inertia) * 0.50)
    control = EntryControl(
        EntryControlConfig(
            main_max_thrust_n=float(propulsion.get("main_thrust_n", 800.0)) * c["thrust_scale"],
            main_isp_s=float(propulsion.get("main_isp_s", 320.0)),
            attitude_kp_n_m_per_rad=tuple(control_spec.get("attitude_kp_n_m_per_rad", default_kp)),
            attitude_kd_n_m_s_per_rad=tuple(control_spec.get("attitude_kd_n_m_s_per_rad", default_kd)),
            main_engine_position_body_m=tuple(control_spec.get("main_engine_position_body_m", (-1.0, 0.0, 0.0))),
            rcs_max_torque_n_m=float(propulsion.get("rcs_max_torque_n_m", 2.0)),
            rcs_isp_s=float(propulsion.get("rcs_isp_s", 220.0)),
            rcs_arm_m=float(control_spec.get("rcs_arm_m", 0.50)),
        )
    )
    peak_temp = peak_q = peak_g = peak_flux = rcs = 0.0
    resources = _resources(c, vehicle) if full and c["thermal"] else None
    thermal_evaluated = resources is not None
    peak_temp_node_id = None
    peak_temp_time_s = None
    if resources:
        s.resource_state = resources.initial_state(0.0)
        initial_peak = _thermal_peak_from_state(s)
        if initial_peak is not None:
            peak_temp, peak_temp_time_s, peak_temp_node_id = initial_peak
    dynamics = OrbitalAttitudeDynamics(
        MU, inertia, coefficient_table=table, orbit_propagator=prop, resource_model=resources
    )
    env = dict(
        atmosphere_model="ussa1976", sun_pos_eci_km=np.array([149597870.7, 0.0, 0.0]), jd_utc_start=2461303.499803241
    )
    env["numeric_backend"] = c["numeric_backend"]
    if c["density_scale"] != 1:
        env["_aero_density_scale"] = c["density_scale"]
    samples = []
    by_phase = {}
    last = None
    prev_dt = 0.0
    dv = 0.0
    peak_q = peak_g = peak_flux = rcs = 0.0
    peri = math.inf
    track = []
    violations = set()
    max_time = 16000 * c["passes"] + 9000
    while s.t_s <= max_time:
        r, v = s.position_eci_km, s.velocity_eci_km_s
        h = unit(np.cross(r, v))
        alt = float(np.linalg.norm(r)) - RE
        radial = float(v @ unit(r))
        peri = min(alt, peri)
        dt = _step_size(g, alt)
        air = table.resolve_flow(s, env)
        wind = air.relative_velocity_eci_km_s * (1000.0 / air.relative_speed_m_s)
        normal = unit(np.cross(r, wind))
        target, request, phase = g.step(s, alt, radial, h, wind, normal, dt)
        if last is None or not full:
            s.attitude_quat_bn = dcm_to_quaternion_bn(target)
        flow = table.evaluate_flow(s, air, air.sound_speed_m_s, numeric_backend=c["numeric_backend"])
        if alt < 75:
            g.decision = "lost_altitude"
        if s.mass_kg <= vehicle.dry_mass_kg + c["reserve_kg"] + 1e-6:
            g.decision = "fuel_exhausted"
        if s.t_s + dt > max_time:
            g.decision = "timeout"
        cmd = None
        surfaces = np.zeros(3)
        if g.decision != "running":
            # The closing sample has no control interval. Do not allocate a
            # fictitious burn or charge the RCS for an unpropagated step.
            dt = mdot = 0.0
            request = thrust = np.zeros(3)
            surfaces = control.surface_rad
            telem = {
                "gimbal_rad": control.gimbal_rad,
                "rcs_torque_n_m": np.zeros(3),
                "control_saturated": False,
            }
        elif full:
            rates = np.zeros(3) if last is None else _rate(target, last, prev_dt)
            # Use guidance to point the whole vehicle. Avoid creating a large
            # off-axis moment to correct a small pointing error at full thrust.
            nose = quaternion_to_dcm_bn(s.attitude_quat_bn)[0]
            demand = np.linalg.norm(request)
            delivered_request = nose * demand if request @ nose >= demand * math.cos(math.radians(5)) else np.zeros(3)
            observation = EntryObservation(s.attitude_quat_bn.copy(), s.angular_rate_body_rad_s.copy(), s.mass_kg)
            action, telem = control.step(
                observation, target, rates, flow, delivered_request, dt,
                vehicle.dry_mass_kg + c["reserve_kg"], inertia,
            )
            cmd = Command(action.thrust_eci_km_s2, action.torque_body_nm, dict(action.mode_flags))
            if demand > 0 and np.linalg.norm(delivered_request) > 0:
                cmd.mode_flags["physical_force_body_n"] = np.array(
                    [np.linalg.norm(telem["delivered_thrust_eci_n"]), 0.0, 0.0]
                )
                cmd.mode_flags["physical_force_eci_n"] = np.zeros(3)
            thrust = telem["delivered_thrust_eci_n"]
            mdot = telem["mass_flow_kg_s"]
            surfaces = telem["surface_rad"]
            rcs = telem["rcs_propellant_kg"]
            if np.linalg.norm(request) > 0 and np.linalg.norm(thrust) == 0:
                violations.add("pointing")
        else:
            thrust = request
            mdot = np.linalg.norm(thrust) / g.ve_m_s
            available = s.mass_kg - vehicle.dry_mass_kg - c["reserve_kg"]
            if mdot * dt > available:
                thrust = thrust * (available / (mdot * dt))
                mdot = available / dt
        last = target
        prev_dt = dt
        flux = sutton_graves_heat_rate_w_m2(
            density_kg_m3=air.density_kg_m3,
            speed_m_s=air.relative_speed_m_s,
            nose_radius_m=float(vehicle.aero.get("nose_radius_m", 0.5)),
            coefficient=heat_rate_coefficient,
            numeric_backend=c["numeric_backend"],
        )
        temperatures = _temperatures(s)
        load = np.linalg.norm(flow.force_eci_n) / s.mass_kg / 9.80665
        peak_g = max(peak_g, load)
        peak_q = max(peak_q, flow.pressure_pa)
        peak_flux = max(peak_flux, flux)
        if thermal_evaluated:
            thermal_peak = _thermal_peak_from_state(s)
            if thermal_peak is not None and (
                peak_temp_node_id is None or thermal_peak[0] > peak_temp
            ):
                peak_temp, peak_temp_time_s, peak_temp_node_id = thermal_peak
        if alt < 125:
            track.append((flow.alpha_deg, flow.beta_deg))
        if full:
            body = quaternion_to_dcm_bn(s.attitude_quat_bn)
            bank = math.degrees(math.atan2(body[2] @ normal, body[2] @ np.cross(wind, normal)))
            eccentricity = np.linalg.norm(np.cross(v, np.cross(r, v)) / MU - unit(r))
            samples.append(
                dict(
                    time_s=float(s.t_s),
                    dt_s=dt,
                    position_eci_km=r.tolist(),
                    velocity_eci_km_s=v.tolist(),
                    attitude_quat_bn=s.attitude_quat_bn.tolist(),
                    omega_body_rad_s=s.angular_rate_body_rad_s.tolist(),
                    phase=phase,
                    pass_index=g.passes,
                    mass_kg=float(s.mass_kg),
                    altitude_km=alt,
                    inclination_deg=_angle(h),
                    eccentricity=float(eccentricity),
                    surface_rad=surfaces.tolist(),
                    pressure_pa=float(flow.pressure_pa),
                    lift_eci_n=flow.lift_eci_n.tolist(),
                    drag_eci_n=flow.drag_eci_n.tolist(),
                    force_eci_n=thrust.tolist(),
                    requested_eci_n=request.tolist(),
                    alpha_deg=flow.alpha_deg,
                    beta_deg=flow.beta_deg,
                    bank_deg=bank,
                    load_g=float(load),
                    heat_rate_w_m2=float(flux),
                    temperatures_k=temperatures,
                    node_temperatures_k={
                        key[len("thermal_node.") : -len(".temperature_k")]: float(value)
                        for key, value in (s.resource_state or {}).items()
                        if key.startswith("thermal_node.") and key.endswith(".temperature_k")
                    },
                    incident_load_j_m2=float((s.resource_state or {}).get("atmospheric_heat_load_j_m2", 0.0)),
                    absorbed_energy_j=float((s.resource_state or {}).get("atmospheric_heat_energy_j", 0.0)),
                    heat_energy_j={
                        k.split(".")[1]: float(v)
                        for k, v in (s.resource_state or {}).items()
                        if k.startswith("thermal_face.") and k.endswith(".atmospheric_heat_energy_j")
                    },
                    torque_body_nm=(flow.torque_body_nm + flow.control_jacobian_nm @ surfaces).tolist(),
                    delta_v_m_s=float(dv),
                    mach=flow.mach,
                    log10_kn=flow.log10_kn,
                    rcs_kg=float(rcs),
                    target_bn=target.tolist(),
                    gimbal_rad=telem["gimbal_rad"].tolist(),
                    rcs_torque_nm=telem["rcs_torque_n_m"].tolist(),
                    saturated=bool(telem["control_saturated"]),
                )
            )
        if not dt:
            break
        if mdot > 0 and mdot * dt > s.mass_kg - vehicle.dry_mass_kg - c["reserve_kg"] + 1e-9:
            g.decision = "fuel_exhausted"
            break
        if full:
            after = dynamics.step(s, cmd, env, dt)
        else:
            mass = s.mass_kg - mdot * dt
            accel = (flow.force_eci_n + thrust) / (0.5 * (mass + s.mass_kg)) / 1000
            x = prop.propagate(np.r_[r, v], dt, s.t_s, accel, env, OrbitContext(MU, s.mass_kg))
            after = StateTruth(x[:3], x[3:], s.attitude_quat_bn, s.angular_rate_body_rad_s, mass, s.t_s + dt)
        if mdot > 0 and np.any(thrust):
            cost = np.linalg.norm(thrust) * math.log(s.mass_kg / after.mass_kg) / mdot
            dv += cost
            if phase == "entry":
                g.burn_dv += cost
            by_phase[phase] = by_phase.get(phase, 0.0) + float(cost)
        if thermal_evaluated:
            thermal_peak = _thermal_peak_from_state(after)
            if thermal_peak is not None and (
                peak_temp_node_id is None or thermal_peak[0] > peak_temp
            ):
                peak_temp, peak_temp_time_s, peak_temp_node_id = thermal_peak
        s = after
    plane = _angle(unit(np.cross(s.position_eci_km, s.velocity_eci_km_s)))
    if full and any(p["saturated"] for p in samples if p["altitude_km"] < 125):
        violations.add("control")
    if peak_q > c["pressure_limit_pa"]:
        violations.add("pressure")
    if peak_flux > c["flux_limit_w_m2"]:
        violations.add("heat_flux")
    if peak_temp > c["heat_limit_k"]:
        violations.add("temperature")
    if peak_g > c["load_limit_g"]:
        violations.add("load")
    if not g.verified or max(abs(a - 500) for a in g.verified) > 1:
        violations.add("orbit")
    error = abs(plane - c["target_deg"])
    if error > 0.01:
        violations.add("plane")
    summary = dict(
        status=g.decision,
        feasible=g.decision == "completed" and not violations,
        violations=",".join(sorted(violations)),
        plane_change_deg=plane,
        plane_error_deg=error,
        fuel_kg=float(c["mass_kg"] - s.mass_kg),
        remaining_kg=float(s.mass_kg - vehicle.dry_mass_kg),
        delta_v_m_s=float(dv),
        recovery_dv_m_s=sum(v for k, v in by_phase.items() if k in ("raise", "circularize")),
        coast_min_km=min(g.verified, default=alt),
        coast_max_km=max(g.verified, default=alt),
        peri_km=peri,
        peak_flux_w_m2=float(peak_flux),
        peak_temp_k=float(peak_temp) if thermal_evaluated else 0.0,
        vehicle_definition_sha256=vehicle.content_sha256,
        duration_s=float(s.t_s),
        peak_pressure_pa=float(peak_q),
        peak_load_g=float(peak_g),
        pass_count=g.passes,
        rcs_kg=float(rcs),
        verified_revolutions=float(
            sum(
                math.atan2(
                    np.linalg.norm(np.cross(a["position_eci_km"], b["position_eci_km"])),
                    np.dot(a["position_eci_km"], b["position_eci_km"]),
                )
                for a, b in zip(samples, samples[1:])
                # A transfer can report "verify" just before a hybrid plane turn.
                # Credit only the final uninterrupted mission verification coast.
                if g.phase == "verify" and a["time_s"] >= g.phase_start and a["phase"] == "verify"
            )
            / (2 * math.pi)
        ),
        min_alpha_deg=min((p[0] for p in track), default=0.0),
        max_alpha_deg=max((p[0] for p in track), default=0.0),
        max_sideslip_deg=max((abs(p[1]) for p in track), default=0.0),
    )
    if thermal_evaluated:
        summary["peak_temp_node_id"] = peak_temp_node_id
        summary["peak_temp_time_s"] = float(peak_temp_time_s)
    if full and summary["verified_revolutions"] < 1:
        violations.add("verification")
        summary.update(violations=",".join(sorted(violations)), feasible=False)
    return dict(
        schema_version="oel.atmospheric_pass.v1",
        config=c,
        vehicle_definition_sha256=vehicle.content_sha256,
        summary=summary,
        samples=samples,
        events=g.events,
        burns=by_phase,
    )
