"""Mars ascent on the shared staged rocket engine, with a Mars-centered J2000 cutoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.config.scenario.primitives import _parse_float, _reject_unknown_fields
from sim.dynamics.planetary.atmosphere import prepare_atmosphere
from sim.dynamics.planetary.definitions import body_definition
from sim.dynamics.planetary.frames import prepare_rotation
from sim.dynamics.planetary.resources import publish_json, read_json, semantic_digest
from sim.presets.rockets import RocketStackPreset, RocketStagePreset
from sim.rocket.engine import G0_M_S2, RocketAscentSimulator, _stage_engine_perf
from sim.rocket.guidance import _quat_from_body_x_and_hint
from sim.rocket.models import GuidanceCommand, RocketSimConfig, RocketVehicleConfig
from sim.utils.geodesy import ecef_to_enu_rotation, fixed_lat_alt_rad_km, geodetic_to_fixed_km

MARS = body_definition("mars")


def _fields(value, keys, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    _reject_unknown_fields(value, path, set(keys.split()))


def _positive(value, name):
    number = _parse_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


class _MarsFlight(RocketAscentSimulator):
    """The ascent driver owns termination. The engine owns staging and all force integration."""

    _mu_km3_s2 = MARS.mu_km3_s2

    def __init__(self, config, vehicle, rotation, atmosphere):
        super().__init__(config, vehicle, self)
        self.rotation = rotation
        self.atmosphere = atmosphere
        datum = atmosphere.definition["altitude_datum"]
        if datum.get("kind") != "geodetic_ellipsoid":
            raise ValueError("Mars launch requires a geodetic ellipsoid atmosphere datum")
        self.a, self.b = (_positive(datum[k], k) for k in ("equatorial_radius_km", "polar_radius_km"))
        if self.b > self.a:
            raise ValueError("Launch ellipsoid requires polar radius <= equatorial radius")
        self.e2 = 1 - (self.b / self.a) ** 2

    def _pad_pose(self, t_s):
        cfg = self.sim_cfg
        fixed = geodetic_to_fixed_km(cfg.launch_lat_deg, cfg.launch_lon_deg, cfg.launch_alt_km, self.a, self.e2)
        matrix, derivative = self.rotation.evaluate(t_s)
        position = matrix.T @ fixed
        east, _, up = ecef_to_enu_rotation(cfg.launch_lat_deg, cfg.launch_lon_deg) @ matrix
        return position, -matrix.T @ (derivative @ position), _quat_from_body_x_and_hint(up, east)

    def local_frame(self, state):
        matrix, _ = self.rotation.evaluate(state.t_s)
        x, y, z = matrix @ state.position_eci_km
        lat, altitude = fixed_lat_alt_rad_km(x, y, z, self.a, self.b, self.e2)
        lon = np.arctan2(y, x)
        return altitude, ecef_to_enu_rotation(np.degrees(lat), np.degrees(lon)) @ matrix

    def _atmosphere(self, state):
        matrix, derivative = self.rotation.evaluate(state.t_s)
        sample = self.atmosphere.sample(matrix @ state.position_eci_km)
        wind = matrix.T @ sample.wind_body_m_s
        air_velocity = (
            1000 * (state.velocity_eci_km_s + matrix.T @ (derivative @ state.position_eci_km)) - wind,
            wind,
        )
        properties = {
            "density_kg_m3": sample.density_kg_m3,
            "pressure_pa": sample.pressure_pa if sample.within_domain else 0.0,
            "temperature_k": sample.temperature_k,
            "sound_speed_m_s": sample.sound_speed_m_s,
            "vacuum": not sample.within_domain,
        }

        return {}, properties, air_velocity

    def command_at(self, state, pitch_deg, throttle):
        _, (east, north, up) = self.local_frame(state)
        az = np.deg2rad(self.sim_cfg.launch_azimuth_deg)
        pitch = np.deg2rad(pitch_deg)
        horizontal = np.cos(az) * north + np.sin(az) * east
        axis = np.sin(pitch) * up + np.cos(pitch) * horizontal
        return GuidanceCommand(throttle, _quat_from_body_x_and_hint(axis, np.cross(up, horizontal)))

    def burn_time_left(self, state, throttle):
        stage = self.vehicle_cfg.stack.stages[state.active_stage_index]
        _, air, _ = self._atmosphere(state)
        thrust, isp = _stage_engine_perf(stage, air["pressure_pa"], self.sim_cfg.numeric_backend)
        return state.stage_prop_remaining_kg[state.active_stage_index] * isp * G0_M_S2 / (throttle * thrust)


def _energy(state):
    return float(
        0.5 * np.dot(state.velocity_eci_km_s, state.velocity_eci_km_s)
        - MARS.mu_km3_s2 / np.linalg.norm(state.position_eci_km)
    )


class MarsAscentProblem:
    def __init__(self, path, *, identity_receipt=None):
        self.path = Path(path).resolve()
        self.receipt, data = read_json(self.path)
        # ``receipt`` identifies the bytes actually opened by this owner.
        # Callers that seal a pathname may provide a separate logical receipt
        # for result identity while retaining this physical receipt for
        # verification.  Ordinary local callers keep the historical behavior.
        self.identity_receipt = self.receipt if identity_receipt is None else identity_receipt
        _fields(
            data,
            "schema initial_jd_utc assumed_tai_minus_utc_s rotation atmosphere site vehicle "
            "dt_s cutoff_s pad_hold_s program target_specific_energy_km2_s2",
            "Mars ascent",
        )
        if data.get("schema") != "oel.mars_ascent.v1":
            raise ValueError("Expected oel.mars_ascent.v1")
        self.dt = _positive(data["dt_s"], "dt_s")
        self.cutoff = _positive(data["cutoff_s"], "cutoff_s")
        if self.cutoff / self.dt > 1000000:
            raise ValueError("Mars ascent exceeds one million integration steps")
        self.hold = _parse_float(data.get("pad_hold_s", 0), "pad_hold_s")
        if self.hold < 0:
            raise ValueError("pad_hold_s must be nonnegative")
        self.epoch = _parse_float(data["initial_jd_utc"], "initial_jd_utc")
        self.assumed = data.get("assumed_tai_minus_utc_s")
        self.rotation_selection = self._resource(data["rotation"], "rotation")
        rotation = prepare_rotation(
            "mars",
            self.rotation_selection,
            self.epoch,
            duration_s=self.cutoff + self.hold,
            assumed_tai_minus_utc_s=self.assumed,
        )
        self.rotation_selection["sha256"] = rotation.receipt.sha256
        atm = self._resource(data["atmosphere"], "atmosphere")
        atmosphere = prepare_atmosphere(MARS, atm, rotation.frame_id)
        if atmosphere.thermodynamics is None:
            raise ValueError("Launch profile requires pressure, temperature and sound speed from the pad upward")
        site = data["site"]
        _fields(site, "latitude_deg longitude_deg altitude_km azimuth_deg", "site")
        lat, lon, height, az = (
            _parse_float(site[k], k) for k in ("latitude_deg", "longitude_deg", "altitude_km", "azimuth_deg")
        )
        if not -90 <= lat <= 90 or not -180 <= lon <= 180 or not 0 <= az < 360:
            raise ValueError("Invalid planetographic launch latitude, east longitude or azimuth")
        if not atmosphere.heights[0] <= height < atmosphere.heights[-1]:
            raise ValueError("Atmosphere must cover the launch pad")
        conditions = atmosphere.definition["conditions"]
        if not isinstance(conditions, dict) or conditions.get("type") not in {"idealized", "site_epoch_column"}:
            raise ValueError("Declare idealized or site_epoch_column atmosphere conditions")
        if conditions["type"] == "site_epoch_column":
            for key, actual in (("latitude_deg", lat), ("longitude_deg", lon), ("initial_jd_utc", self.epoch)):
                if _parse_float(conditions[key], key) != actual:
                    raise ValueError(f"Atmosphere conditions do not match launch {key}")

        vehicle = data["vehicle"]
        _fields(vehicle, "stages payload_mass_kg", "vehicle")
        stages = []
        for row in vehicle["stages"]:
            _fields(
                row,
                "name dry_mass_kg propellant_mass_kg diameter_m length_m sea_level_thrust_n vacuum_thrust_n "
                "sea_level_isp_s vacuum_isp_s",
                "stage",
            )
            if not isinstance(row.get("name"), str) or not row["name"].strip():
                raise ValueError("Each stage requires a name")
            numbers = {
                k: _positive(row[k], k)
                for k in (
                    "dry_mass_kg",
                    "propellant_mass_kg",
                    "diameter_m",
                    "length_m",
                    "sea_level_thrust_n",
                    "vacuum_thrust_n",
                    "sea_level_isp_s",
                    "vacuum_isp_s",
                )
            }
            thrust, isp = numbers["vacuum_thrust_n"], numbers["vacuum_isp_s"]
            stages.append(
                RocketStagePreset(
                    row["name"],
                    **numbers,
                    max_thrust_n=thrust,
                    isp_s=isp,
                    burn_time_s=numbers["propellant_mass_kg"] * isp * G0_M_S2 / thrust,
                )
            )
        stack = RocketVehicleConfig(
            RocketStackPreset("Mars ascent stack", tuple(stages)),
            _positive(vehicle["payload_mass_kg"], "payload_mass_kg"),
        )
        cfg = RocketSimConfig(
            dt_s=self.dt,
            max_time_s=self.cutoff,
            launch_lat_deg=lat,
            launch_lon_deg=lon,
            launch_alt_km=height,
            launch_azimuth_deg=az,
            enable_j2=False,
            attitude_mode="cheater",
        )
        self.flight = _MarsFlight(cfg, stack, rotation, atmosphere)
        rows = data["program"]
        if not isinstance(rows, list) or any(
            not isinstance(row, list) or len(row) != 3 or any(isinstance(value, bool) for value in row)
            for row in rows
        ):
            raise ValueError("Expected program rows of [time, elevation, throttle]")
        if len(rows) > 1000001:
            raise ValueError("Mars ascent exceeds one million integration steps")
        self.program = np.asarray(rows, dtype=float)
        if (
            self.program.ndim != 2
            or self.program.shape[1] != 3
            or len(self.program) < 2
            or not np.all(np.isfinite(self.program))
            or self.program[0, 0] != 0
            or self.program[-1, 0] != self.cutoff
            or np.any(np.diff(self.program[:, 0]) <= 0)
            or np.any(np.abs(self.program[:, 1]) > 90)
            or np.any((self.program[:, 2] < 0) | (self.program[:, 2] > 1))
        ):
            raise ValueError("Program requires ordered [time, elevation, throttle] rows spanning launch to cutoff")
        self.target = None
        if "target_specific_energy_km2_s2" in data:
            self.target = _parse_float(data["target_specific_energy_km2_s2"], "target_specific_energy_km2_s2")
            if self.target <= _energy(self.flight.initial_state()):
                raise ValueError("Cutoff energy must exceed initial energy")

    def _resource(self, selection, name):
        _fields(selection, "model data_path sha256" + (" out_of_domain" if name == "atmosphere" else ""), name)
        expected = "resource" if name == "rotation" else "table"
        if selection.get("model") != expected:
            raise ValueError(f"Mars ascent {name} requires model {expected}")
        return dict(selection, data_path=str((self.path.parent / selection["data_path"]).resolve()))

    def verify_inputs(self):
        for receipt in (self.receipt, self.flight.rotation.receipt, self.flight.atmosphere.receipt):
            receipt.verify()

    def run(self):
        return self._fly(self.program)

    def _fly(self, program):
        from sim.resource_limits import _planned_step_count

        self.verify_inputs()
        f = self.flight
        state = f.initial_state()
        if self.hold:
            state = f.hold_on_launch_pad(state, t_s=self.hold)
        launch_state = np.r_[state.position_eci_km, state.velocity_eci_km_s].tolist()
        program = program.copy()
        program[:, 0] += self.hold
        samples, stages = [], []
        reason = "scheduled_cutoff"
        maximum_q = 0.0
        for left, right in zip(program[:-1], program[1:]):
            # Count nominal steps from each program or stage boundary. Repeated
            # addition of decimal dt can otherwise leave a spurious tiny step.
            steps_left = _planned_step_count(right[0] - state.t_s, self.dt)
            while state.t_s < right[0]:
                if len(samples) >= 1000000:
                    raise ValueError("Mars ascent exceeds one million integration steps")
                remaining = right[0] - state.t_s
                h = remaining if steps_left == 1 else min(self.dt, remaining)
                steps_left -= 1
                throttle = float(left[2])
                if throttle:
                    h = min(h, f.burn_time_left(state, throttle))
                if state.t_s + h <= state.t_s:
                    raise ValueError("Mars ascent step is too small at this epoch")
                pitch = np.interp(state.t_s, [left[0], right[0]], [left[1], right[1]])
                command = f.command_at(state, pitch, throttle)
                previous = state
                state = f.step(previous, command, h)
                if self.target is not None and _energy(state) >= self.target:
                    lo, hi = 0.0, h
                    for _ in range(40):
                        mid = (lo + hi) / 2
                        if _energy(f.step(previous, command, mid)) >= self.target:
                            hi = mid
                        else:
                            lo = mid
                    state = f.step(previous, command, hi)
                    reason = "energy_cutoff"
                altitude, _ = f.local_frame(state)
                maximum_q = max(maximum_q, state._last_step_q_dyn_pa)
                if state.active_stage_index != previous.active_stage_index:
                    if state.t_s < right[0]:
                        steps_left = _planned_step_count(right[0] - state.t_s, self.dt)
                    stages.append(
                        {
                            "stage": previous.active_stage_index,
                            "elapsed_s": state.t_s,
                            "mass_after_separation_kg": state.mass_kg,
                        }
                    )
                samples.append(
                    {
                        "elapsed_s": state.t_s,
                        "altitude_km": altitude,
                        "mass_kg": state.mass_kg,
                        "state_km_km_s": np.r_[state.position_eci_km, state.velocity_eci_km_s].tolist(),
                        "step_start_s": previous.t_s,
                        "stage_at_step_start": previous.active_stage_index,
                        "elevation_command_deg": float(pitch),
                        "throttle": throttle,
                        "aero_force_n": state._last_step_aero_force_n,
                        "mach": None if state._last_step_vacuum else state._last_step_mach,
                        "pressure_pa": state._last_step_pressure_pa,
                        "density_kg_m3": state._last_step_density_kg_m3,
                        "dynamic_pressure_pa": state._last_step_q_dyn_pa,
                        "thrust_n": state._last_step_thrust_n,
                    }
                )
                if altitude < f.sim_cfg.launch_alt_km - 1e-8:
                    reason = "below_launch_surface"
                elif reason != "energy_cutoff" and state.active_stage_index == len(f.vehicle_cfg.stack.stages):
                    reason = "propellant_exhaustion"
                if reason != "scheduled_cutoff":
                    break
            if reason != "scheduled_cutoff":
                break
        self.verify_inputs()
        remaining_dv = 0.0
        mass = state.mass_kg
        for stage, prop in zip(
            f.vehicle_cfg.stack.stages[state.active_stage_index :],
            state.stage_prop_remaining_kg[state.active_stage_index :],
        ):
            remaining_dv += stage.vacuum_isp_s * G0_M_S2 * np.log(mass / (mass - prop))
            mass -= prop + stage.dry_mass_kg
        engine = None
        if state.active_stage_index < len(f.vehicle_cfg.stack.stages):
            stage = f.vehicle_cfg.stack.stages[state.active_stage_index]
            engine = {
                "vacuum_thrust_n": stage.vacuum_thrust_n,
                "vacuum_isp_s": stage.vacuum_isp_s,
                "minimum_mass_kg": state.mass_kg - state.stage_prop_remaining_kg[state.active_stage_index],
            }
        return {
            "schema": "oel.mars_ascent_result.v1",
            "input_sha256": self.identity_receipt.sha256,
            "rotation_sha256": f.rotation.receipt.sha256,
            "atmosphere_sha256": f.atmosphere.receipt.sha256,
            "launch_jd_utc": self.epoch,
            "initial_tt_s": f.rotation.initial_tt_s,
            "liftoff_elapsed_tai_s": self.hold,
            "liftoff_state_km_km_s": launch_state,
            "origin_id": 499,
            "axes": "J2000",
            "reason": reason,
            "elapsed_tai_s": state.t_s,
            "state_km_km_s": np.r_[state.position_eci_km, state.velocity_eci_km_s].tolist(),
            "altitude_km": float(altitude),
            "mass_kg": state.mass_kg,
            "post_cutoff_engine": engine,
            "propellant_remaining_kg": state.stage_prop_remaining_kg.tolist(),
            "ideal_remaining_vacuum_delta_v_m_s": float(remaining_dv),
            "specific_energy_km2_s2": _energy(state),
            "energy_target_met": None if self.target is None else reason == "energy_cutoff",
            "peak_sampled_dynamic_pressure_pa": maximum_q,
            "staging": stages,
            "samples": samples,
        }

    def cutoff_above_atmosphere(self, result):
        # Native planetary sampling includes the upper endpoint and one
        # micrometre of numerical tolerance inside the atmosphere domain.
        return bool(result["altitude_km"] > self.flight.atmosphere.heights[-1] + 1e-9)

    def coast_scenario(self, result, duration, dt, path):
        """Validate the exact receiving runtime before publishing a passive coast."""
        from sim.config.scenario.loader import load_simulation_yaml_bytes
        from sim.dynamics.planetary.runtime import create_runtime
        from sim.interchange.planetary_handoff import planetary_utc_clock

        if semantic_digest(result) != semantic_digest(self.run()):
            raise ValueError("Mars ascent cutoff differs from fresh propagation")
        if result["reason"] == "below_launch_surface" or result["energy_target_met"] is False:
            raise ValueError("Mars ascent failed its cutoff condition")
        if not self.cutoff_above_atmosphere(result):
            raise ValueError("Vacuum coast handoff requires cutoff above the atmosphere table")
        state = result["state_km_km_s"]
        frame = self.flight.rotation
        planet = {"gravity_frame": self.rotation_selection, "atmosphere_frame": self.rotation_selection}
        jd, assumed = planetary_utc_clock(frame, result["elapsed_tai_s"])
        if assumed is not None:
            planet["assumed_tai_minus_utc_s"] = assumed
        scenario = {
            "scenario_name": "mars_ascent_coast",
            "objects": {
                "mav": {
                    "kind": "satellite",
                    "runtime_profile": "trajectory_only",
                    "specs": {"mass_kg": result["mass_kg"]},
                    "initial_state": {"position_inertial_km": state[:3], "velocity_inertial_km_s": state[3:]},
                }
            },
            "simulator": {
                "central_body": "mars",
                "initial_jd_utc": jd,
                "duration_s": _positive(duration, "duration_s"),
                "dt_s": _positive(dt, "dt_s"),
                "planetary": planet,
                "dynamics": {"orbit": {"integrator": "rkf78"}},
            },
            "outputs": {
                "output_dir": str(Path(path).resolve().with_name(Path(path).stem + "_run")),
                "review": {"enabled": True, "detail": "standard"},
            },
            "metadata": {"mars_ascent_result_sha256": semantic_digest(result)},
        }
        cfg = load_simulation_yaml_bytes(json.dumps(scenario).encode(), source_path=path)
        runtime = create_runtime("mav", cfg.objects["mav"], cfg)
        truth = runtime.truth
        clock = runtime.dynamics.environment.gravity_frame
        if (
            abs((clock.initial_tt_s - frame.initial_tt_s) - result["elapsed_tai_s"]) > 5e-5
            or truth.mass_kg != result["mass_kg"]
            or not np.array_equal(np.r_[truth.position_eci_km, truth.velocity_eci_km_s], state)
        ):
            raise ValueError("Mars coast runtime failed cutoff state, mass or epoch continuity")
        return scenario


def main(argv=None):

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("problem", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate-only", action="store_true")
    action.add_argument("--output", type=Path)
    action.add_argument("--coast-output", type=Path, help="Produce a verified passive Mars scenario from fresh ascent")
    p.add_argument("--coast-duration-s", type=float)
    p.add_argument("--coast-dt-s", type=float)
    args = p.parse_args(argv)
    if bool(args.coast_output) != (args.coast_duration_s is not None and args.coast_dt_s is not None) or (
        not args.coast_output and (args.coast_duration_s is not None or args.coast_dt_s is not None)
    ):
        p.error("Supply --coast-output, --coast-duration-s and --coast-dt-s together")
    problem = MarsAscentProblem(args.problem)
    if args.validate_only:
        print("Valid Mars ascent problem")
        return 0
    result = problem.run()
    if args.coast_output:
        scenario = problem.coast_scenario(result, args.coast_duration_s, args.coast_dt_s, args.coast_output)
        publish_json(args.coast_output, scenario)
    else:
        publish_json(args.output, result)
    print(json.dumps({k: result[k] for k in ("reason", "elapsed_tai_s", "mass_kg", "energy_target_met")}))
    return 2 if result["reason"] == "below_launch_surface" or result["energy_target_met"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
