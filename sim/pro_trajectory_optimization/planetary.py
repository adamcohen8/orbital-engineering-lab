"""Bounded multi-vehicle targeting on one planetary ONP timeline."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from sim.config.scenario.loader import scenario_config_from_dict
from sim.config.scenario.planetary import _propellant_margin_kg
from sim.config.scenario.primitives import _parse_float, _parse_int, _reject_unknown_fields
from sim.dynamics.planetary.preparation import prepare_environment
from sim.dynamics.planetary.resources import read_json, semantic_digest
from sim.dynamics.planetary.runtime import create_runtime
from sim.interchange.planetary_handoff import center_state, export_planetary_handoff, translate_state
from sim.security import ConfigPathPolicy

from .core import _central_jacobian

SCHEMA = "oel.planetary_encounter_problem.v1"
RESULT = "oel.planetary_encounter_solution.v1"


def _fields(record, allowed, path):
    if not isinstance(record, dict):
        raise ValueError(f"{path} requires a mapping")
    _reject_unknown_fields(record, path, set(allowed.split()))


def _six(value):
    if not isinstance(value, list) or len(value) != 6:
        raise ValueError("Expected six Cartesian components in km and km/s")
    return np.array([_parse_float(x, "state component") for x in value])


def _vector_field(burn):
    return "thrust_j2000_n" if "thrust_j2000_n" in burn else "acceleration_j2000_m_s2"


def _polar(vector):
    x, y, z = vector
    return {
        "magnitude": math.hypot(x, y, z),
        "azimuth_deg": math.degrees(math.atan2(y, x)),
        "elevation_deg": math.degrees(math.atan2(z, math.hypot(x, y))),
    }


class InfeasibleSchedule(ValueError):
    def __init__(self, message, violation):
        super().__init__(message)
        self.violation = violation


def _ascent_source(path):
    from sim.rocket.mars_ascent import MarsAscentProblem

    ascent = MarsAscentProblem(path)
    result = ascent.run()
    if result["energy_target_met"] is False or result["reason"] == "below_launch_surface":
        raise ValueError("Cannot release a vehicle from a failed Mars ascent")
    if not ascent.cutoff_above_atmosphere(result):
        raise ValueError("Encounter handoff requires cutoff above the ascent atmosphere table")
    keys = ("initial_tt_s", "elapsed_tai_s", "state_km_km_s", "mass_kg", "post_cutoff_engine",
            "ideal_remaining_vacuum_delta_v_m_s")
    source = {"result_sha256": semantic_digest(result), **{key: result[key] for key in keys}}
    return source, (ascent.receipt, ascent.flight.rotation.receipt, ascent.flight.atmosphere.receipt)


def _check_ascent_burns(source, schedule):
    engine = source["post_cutoff_engine"]
    if not schedule["burns"]:
        return
    if engine is None or schedule["dry_mass_kg"] < engine["minimum_mass_kg"] - 1e-9:
        raise ValueError("Post-cutoff corrections must preserve carried mass and use an attached stage")
    for burn in schedule["burns"]:
        if ("thrust_j2000_n" not in burn or burn["isp_s"] > engine["vacuum_isp_s"]
                or math.hypot(*burn["thrust_j2000_n"]) > engine["vacuum_thrust_n"] * (1 + 1e-12)):
            raise ValueError("Post-cutoff correction exceeds the attached stage or uses unbudgeted acceleration")


class PlanetaryEncounterProblem:
    """An embedded scenario, explicit vehicle release states, and dated encounters."""

    def __init__(self, data, source_path):
        self.data = deepcopy(data)
        self.source_digest = semantic_digest(data)
        self.ascent_sources = {}
        self.ascent_receipts = []
        self.path = Path(source_path).resolve()
        _fields(data, "schema scenario releases encounters variables max_evaluations", "problem")
        if data.get("schema") != SCHEMA or not isinstance(data.get("scenario"), dict):
            raise ValueError("Expected a versioned planetary encounter problem and scenario")
        scenario = self.data["scenario"]
        if not isinstance(data.get("releases"), dict):
            raise ValueError("Supply one release epoch and origin for every enabled vehicle")
        for oid, release in data["releases"].items():
            if isinstance(release, dict) and "mars_ascent_path" in release:
                _fields(release, "mars_ascent_path", f"releases.{oid}")
                if oid not in scenario["objects"]:
                    raise ValueError("Ascent release requires a scenario vehicle")
                source, receipts = _ascent_source(self.path.parent / release["mars_ascent_path"])
                self.ascent_sources[oid] = source
                self.ascent_receipts.extend(receipts)
                obj = scenario["objects"][oid]
                obj.setdefault("specs", {})["mass_kg"] = self.ascent_sources[oid]["mass_kg"]
                if scenario["simulator"].get("central_body") == "mars":
                    cutoff = self.ascent_sources[oid]["state_km_km_s"]
                    obj["initial_state"] = {"position_inertial_km": cutoff[:3], "velocity_inertial_km_s": cutoff[3:]}
        if scenario.get("simulator", {}).get("central_body", "earth") == "earth":
            raise ValueError("Select a planetary mission origin, e.g. sun")
        cfg = self._config(scenario)
        # Trials operate on parsed quantities, including numeric strings
        # accepted by the scenario loader. Keep the original source digest.
        if "propulsion" in cfg.simulator.planetary:
            scenario["simulator"]["planetary"]["propulsion"] = deepcopy(cfg.simulator.planetary["propulsion"])
        if cfg.simulator.dynamics.attitude.get("enabled", False):
            raise ValueError("Encounter design uses translational vehicle states")
        self.duration = cfg.simulator.duration_s
        environment = prepare_environment(cfg)
        self.origin = environment.body.center_id
        self.releases = deepcopy(data["releases"])
        if not isinstance(self.releases, dict) or set(self.releases) != {
            k for k, v in cfg.objects.items() if v.enabled
        }:
            raise ValueError("Supply one release epoch and origin for every enabled vehicle")
        for oid, release in self.releases.items():
            if oid in self.ascent_sources:
                source = self.ascent_sources[oid]
                release = self.releases[oid] = {"center_id": 499, "state_km_km_s": source["state_km_km_s"],
                    "elapsed_s": (source["initial_tt_s"] - environment.gravity_frame.initial_tt_s) + source["elapsed_tai_s"]}
            _fields(release, "elapsed_s center_id state_km_km_s", f"releases.{oid}")
            release["elapsed_s"] = self._time(release["elapsed_s"])
            release["center_id"] = _parse_int(release["center_id"], "release center")
            if "state_km_km_s" in release:
                release["state_km_km_s"] = _six(release["state_km_km_s"]).tolist()
            elif release["elapsed_s"] or release["center_id"] != self.origin:
                raise ValueError("Noninitial or translated release requires an explicit local state")
        self.encounters = deepcopy(data["encounters"])
        if not isinstance(self.encounters, list) or not self.encounters:
            raise ValueError("At least one encounter is required")
        names = set()
        for event in self.encounters:
            _fields(
                event,
                "name elapsed_s vehicle partner center_id handoff_center_id relative_state_km_km_s position_tolerance_km velocity_tolerance_km_s distance_km speed_km_s radial_speed_km_s",
                "encounter",
            )
            name = event.get("name")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Encounters require unique nonempty names")
            names.add(name)
            t = event["elapsed_s"] = self._time(event["elapsed_s"])
            if ("partner" in event) == ("center_id" in event):
                raise ValueError("Select a cooperating vehicle or a physical body center per encounter")
            vehicles = [event["vehicle"]]
            if "partner" in event:
                vehicles.append(event["partner"])
            if len(set(vehicles)) != len(vehicles) or any(
                v not in self.releases or t < self.releases[v]["elapsed_s"] for v in vehicles
            ):
                raise ValueError("Encounter requires distinct vehicles after release")
            if "center_id" in event:
                event["center_id"] = _parse_int(event["center_id"], "encounter center")
            for key in ("position_tolerance_km", "velocity_tolerance_km_s"):
                event[key] = _parse_float(event[key], key)
                if event[key] <= 0:
                    raise ValueError(f"{key} must be positive")
            if "handoff_center_id" in event:
                event["handoff_center_id"] = _parse_int(event["handoff_center_id"], "handoff center")
            scalars = set(event) & {"distance_km", "speed_km_s", "radial_speed_km_s"}
            if scalars:
                if "center_id" not in event or "relative_state_km_km_s" in event:
                    raise ValueError("Scalar flyby conditions require a body and exclude a Cartesian target")
                for key in scalars:
                    event[key] = _parse_float(event[key], key)
                    if key != "radial_speed_km_s" and event[key] < 0:
                        raise ValueError(f"{key} must be nonnegative")
            else:
                event["relative_state_km_km_s"] = _six(event.get("relative_state_km_km_s", [0.0] * 6)).tolist()
        self.variables = []
        seen = set()
        for variable in data.get("variables", []):
            _fields(variable, "vehicle field burn component lower upper", "variable")
            oid, field = variable["vehicle"], variable["field"]
            if oid not in self.releases:
                raise ValueError("Variable requires an enabled vehicle")
            if field == "release_state":
                if oid in self.ascent_sources:
                    raise ValueError("An ascent-derived release state is fixed")
                i = _parse_int(variable["component"], "release state component")
                if "burn" in variable or i not in range(6) or "state_km_km_s" not in self.releases[oid]:
                    raise ValueError("Release variables require an explicit release state and component 0..5")
                initial = self.releases[oid]["state_km_km_s"][i]
            else:
                i = _parse_int(variable["burn"], "burn index")
                burns = cfg.simulator.planetary.get("propulsion", {}).get(oid, {}).get("burns", [])
                if (
                    "component" in variable
                    or not 0 <= i < len(burns)
                    or field not in ("start_s", "end_s", "magnitude", "azimuth_deg", "elevation_deg")
                ):
                    raise ValueError("Unknown burn variable, index or field")
                burn = burns[i]
                initial = burn[field] if field in burn else _polar(burn[_vector_field(burn)])[field]
            lower, upper = (_parse_float(variable[k], k) for k in ("lower", "upper"))
            key = (oid, field, i)
            if key in seen or not lower <= initial <= upper or lower >= upper or (field == "magnitude" and lower < 0):
                raise ValueError("Invalid variable bounds or repeated decision")
            seen.add(key)
            self.variables.append((oid, field, i, initial, lower, upper))
        self.budget = _parse_int(data.get("max_evaluations", 500), "max_evaluations")
        if not 1 <= self.budget <= 100000:
            raise ValueError("max_evaluations must be in 1..100000")

    def _time(self, value):
        value = _parse_float(value, "elapsed mission seconds")
        if not 0 <= value <= self.duration:
            raise ValueError("Epoch outside mission")
        return value

    def _config(self, scenario):
        policy = ConfigPathPolicy.default(config_path=self.path)
        # A portable encounter bundle may explicitly bind a resource to the
        # problem directory. Plain paths keep scenario workspace semantics.
        scenario = deepcopy(scenario)
        planetary = scenario.get("simulator", {}).get("planetary")
        if isinstance(planetary, dict):
            for name in ("gravity", "gravity_frame", "atmosphere", "atmosphere_frame", "ephemeris"):
                section = planetary.get(name)
                if isinstance(section, dict):
                    for key in ("data_path", "coeff_path", "label_path"):
                        path = section.get(key)
                        if isinstance(path, str) and path.startswith("@problem/"):
                            section[key] = str(policy.resolve_input_file(
                                path.removeprefix("@problem/"), purpose=f"planetary.{name}.{key}"
                            ))
        return scenario_config_from_dict(scenario, self.path, policy)

    @property
    def initial(self):
        return [v[3] for v in self.variables]

    def evaluate(self, values):
        for receipt in self.ascent_receipts:
            receipt.verify()
        if len(values) != len(self.variables):
            raise ValueError("Incorrect number of decision values")
        scenario = deepcopy(self.data["scenario"])
        releases = deepcopy(self.releases)
        schedules = scenario["simulator"].get("planetary", {}).get("propulsion", {})
        steering = {}
        for spec, value in zip(self.variables, values):
            oid, field, index, _, low, high = spec
            value = _parse_float(value, "decision")
            if not low <= value <= high:
                raise ValueError("Decision outside declared bounds")
            if field == "release_state":
                releases[oid]["state_km_km_s"][index] = value
            elif field in ("start_s", "end_s"):
                schedules[oid]["burns"][index][field] = value
            else:
                burn = schedules[oid]["burns"][index]
                steering.setdefault((oid, index), _polar(burn[_vector_field(burn)]))[field] = value
        for (oid, index), angles in steering.items():
            az, el = (math.radians(angles[k]) for k in ("azimuth_deg", "elevation_deg"))
            burn = schedules[oid]["burns"][index]
            burn[_vector_field(burn)] = (
                angles["magnitude"] * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            ).tolist()
        for oid, schedule in schedules.items():
            if oid in self.ascent_sources:
                _check_ascent_burns(self.ascent_sources[oid], schedule)
            previous = releases[oid]["elapsed_s"]
            for burn in schedule["burns"]:
                start, end = burn["start_s"], burn["end_s"]
                violation = max(previous - start, end - self.duration, start - end)
                if violation > 0 or start == end:
                    raise InfeasibleSchedule("Trial burn timing outside available interval", max(0.0, violation))
                previous = end
            available_mass = _propellant_margin_kg(float(scenario["objects"][oid]["specs"]["mass_kg"]), schedule)
            if available_mass < 0:
                raise InfeasibleSchedule("Trial burns exceed available propellant", -available_mass)
        cfg = self._config(scenario)
        env = prepare_environment(cfg)
        env.verify_resources()
        impact = env.selections["impact"]
        impact_radius = impact.get("radius_km", env.body.reference_radius_km)
        states, plans = {}, {}
        events = sorted(self.encounters, key=lambda e: e["elapsed_s"])
        for oid, release in releases.items():
            runtime = create_runtime(oid, cfg.objects[oid], cfg, env)
            prop = runtime.dynamics.orbit_propagator
            plan = plans[oid] = prop.plan
            t = release["elapsed_s"]
            if plan.boundaries and plan.boundaries[0] < t:
                raise ValueError("Burn starts before vehicle release")
            if "state_km_km_s" in release:
                x = translate_state(plan, release["state_km_km_s"], release["center_id"], self.origin, t)
                # The runtime checks the scenario initial state. An explicit
                # release supersedes that state, possibly at the first event.
                radius = np.linalg.norm(x[:3])
                if radius <= 0.0:
                    raise ValueError("Planetary release radius must be positive")
                if impact["enabled"] and radius <= impact_radius:
                    raise ValueError("Encounter release is inside the selected impact surface")
            else:
                x = np.r_[runtime.truth.position_eci_km, runtime.truth.velocity_eci_km_s]
            # A release can be an encounter at the same epoch. Validate
            # the force domain even if no integration stages will run.
            plan.stage(t, x)
            for end in sorted({e["elapsed_s"] for e in events if oid in (e["vehicle"], e.get("partner"))}):
                while t < end:
                    stop = min(end, t + cfg.simulator.dt_s)
                    if stop <= t:
                        raise ValueError("Time step too small at mission epoch")
                    x = prop.propagate(x, stop - t, t)
                    t = stop
                    if impact["enabled"] and np.linalg.norm(x[:3]) <= impact_radius:
                        raise ValueError("Encounter trajectory reached primary impact surface")
                    # A weighted RK endpoint need not be an integration stage.
                    plan.stage(t, x)
                states[oid, end] = x.copy()
        residuals, rows = [], []
        for event in events:
            t, oid = event["elapsed_s"], event["vehicle"]
            plan = plans[oid]
            x = states[oid, t]
            center = event.get("center_id", self.origin)
            target = states[event["partner"], t] if "partner" in event else center_state(plan, center, t)
            relative = x - target
            dr, dv = np.linalg.norm(relative[:3]), np.linalg.norm(relative[3:])
            pt, vt = event["position_tolerance_km"], event["velocity_tolerance_km_s"]
            if "relative_state_km_km_s" in event:
                error = relative - event["relative_state_km_km_s"]
                scaled = [*(error[:3] / pt), *(error[3:] / vt)]
                passed = np.linalg.norm(error[:3]) <= pt and np.linalg.norm(error[3:]) <= vt
            else:
                measured = {"distance_km": dr, "speed_km_s": dv}
                if "radial_speed_km_s" in event:
                    if dr == 0:
                        raise ValueError("Radial speed undefined at center")
                    measured["radial_speed_km_s"] = np.dot(relative[:3], relative[3:]) / dr
                scaled = [
                    (val - event[key]) / (pt if key == "distance_km" else vt)
                    for key, val in measured.items()
                    if key in event
                ]
                passed = max(map(abs, scaled)) <= 1
            margins = {}
            if "partner" in event and (oid in self.ascent_sources or event["partner"] in self.ascent_sources):
                margins = {"position_margin_km": float(pt - np.linalg.norm(error[:3])),
                           "velocity_margin_m_s": float(1000 * (vt - np.linalg.norm(error[3:])))}
            residuals.extend(scaled)
            destination = event.get("handoff_center_id", center)
            packet = export_planetary_handoff(
                plan,
                object_id=oid,
                state=x,
                elapsed_s=t,
                mass_kg=plan.native.mass_at(t) if plan.schedule else plan.mass_kg,
                destination_center_id=destination,
            )
            handoffs = {oid: packet}
            if "partner" in event:
                partner = event["partner"]
                other = plans[partner]
                handoffs[partner] = export_planetary_handoff(
                    other,
                    object_id=partner,
                    state=target,
                    elapsed_s=t,
                    destination_center_id=destination,
                    mass_kg=other.native.mass_at(t) if other.schedule else other.mass_kg,
                )
            for vehicle, packet in handoffs.items():
                if vehicle in self.ascent_sources:
                    source = self.ascent_sources[vehicle]
                    engine = source["post_cutoff_engine"]
                    remaining = 0. if engine is None else max(0., packet["mass_kg"] - engine["minimum_mass_kg"])
                    margins.setdefault("ascent_propulsion", {})[vehicle] = {
                        "correction_propellant_used_kg": source["mass_kg"] - packet["mass_kg"],
                        "attached_stage_propellant_remaining_kg": remaining,
                        "attached_stage_ideal_delta_v_remaining_m_s": 0. if engine is None else
                            engine["vacuum_isp_s"] * 9.80665 * math.log(packet["mass_kg"] / engine["minimum_mass_kg"]),
                    }
            rows.append(
                {
                    "name": event["name"],
                    **margins,
                    "elapsed_s": t,
                    "passed": bool(passed),
                    "range_km": float(dr),
                    "relative_speed_km_s": float(dv),
                    "relative_state_km_km_s": relative.tolist(),
                    "handoffs": handoffs,
                    "scaled_residuals": list(scaled),
                }
            )
        env.verify_resources()
        return {
            "schema": RESULT,
            "environment_sha256": env.digest,
            "problem_sha256": self.source_digest,
            **({"mars_ascents": deepcopy(self.ascent_sources)} if self.ascent_sources else {}),
            "decisions": list(values),
            "converged": all(r["passed"] for r in rows),
            "encounters": rows,
            "residuals": residuals,
            "propulsion": schedules,
            "releases": releases,
        }

    def solve(self):
        from sim.pro_features import FEATURE_TRAJECTORY_OPTIMIZATION, require_pro_feature

        require_pro_feature(FEATURE_TRAJECTORY_OPTIMIZATION)
        initial = np.asarray(self.initial)
        if not len(initial):
            return self.evaluate([])
        lo, hi = np.array([[v[4], v[5]] for v in self.variables]).T
        widths = hi - lo
        # Keep invalid trial schedules outside the force model. Return a continuous
        # violation measure for timing and propellant so a bounded trial can recover.
        baseline = self.evaluate(initial.tolist())
        if baseline["converged"]:
            result = self.evaluate(initial.tolist())
            result["design_evaluations"] = 1
            return result
        calls = 1
        best = initial
        best_cost = float(np.dot(baseline["residuals"], baseline["residuals"]))

        def residual(normalized):
            nonlocal calls, best, best_cost
            if calls >= self.budget:
                raise StopIteration
            calls += 1
            values = np.clip(lo + normalized * widths, lo, hi)
            try:
                row = self.evaluate(values.tolist())
            except InfeasibleSchedule as error:
                return np.full(len(baseline["residuals"]), (1 + np.sqrt(best_cost)) * (1 + error.violation))
            res = np.asarray(row["residuals"])
            cost = float(res @ res)
            if row["converged"]:
                best = values
                raise StopIteration
            if cost < best_cost:
                best, best_cost = values, cost
            return res

        low, high = np.zeros_like(lo), np.ones_like(hi)
        try:
            least_squares(
                residual,
                (initial - lo) / widths,
                bounds=(low, high),
                jac=lambda x: _central_jacobian(residual, x, low, high, 1.0e-5),
                ftol=1.0e-12,
                xtol=1.0e-12,
                gtol=1.0e-12,
            )
        except StopIteration:
            pass
        result = self.evaluate(best.tolist())
        result["design_evaluations"] = calls
        return result


def load_problem(path):
    return PlanetaryEncounterProblem(read_json(path)[1], path)
