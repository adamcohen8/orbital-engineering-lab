"""Declarative non-Earth configuration and explicit compatibility boundary."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np

from .primitives import _as_dict, _parse_bool, _parse_float, _reject_unknown_fields


def apply_planetary_defaults(root):
    root = deepcopy(root)
    objects = root.get("objects", {})
    if isinstance(objects, dict):
        for obj in objects.values():
            if isinstance(obj, dict):
                obj.setdefault("runtime_profile", "trajectory_only")
    outputs = root.setdefault("outputs", {})
    if isinstance(outputs, dict):
        for name, values in (
            ("plots", {"enabled": False}),
            ("animations", {"enabled": False}),
            ("review", {"enabled": True, "detail": "standard"}),
            ("stats", {"save_full_log": False}),
        ):
            section = outputs.setdefault(name, {})
            if isinstance(section, dict):
                for key, value in values.items():
                    section.setdefault(key, value)
    return root


def planetary_utc_window(start_jd: float, end_jd: float, planetary: dict) -> tuple[int, float]:
    """Return the TAI−UTC change and earliest elapsed time on the stop side of a leap."""
    from sim.dynamics.orbit.frame_time import (
        _DAY_S,
        _JD_UNIX_EPOCH,
        FrameTimeError,
        _leap_table,
        _utc_offset_for_seconds,
    )
    from sim.dynamics.planetary.frames import _initial_tt_seconds, _planetary_tai_seconds

    assumed = planetary.get("assumed_tai_minus_utc_s")
    table = _leap_table()

    def offset(seconds: float) -> int:
        if assumed is not None and seconds >= table.stop_utc_seconds:
            if seconds + assumed < table.stop_utc_seconds + table.entries[-1].tai_minus_utc_s:
                raise FrameTimeError("Assumed TAI−UTC maps the requested epoch back inside UTC table coverage.")
            return assumed
        return _utc_offset_for_seconds(seconds)

    start_dat = offset((start_jd - _JD_UNIX_EPOCH) * _DAY_S)
    end_seconds = (end_jd - _JD_UNIX_EPOCH) * _DAY_S
    end_dat = offset(end_seconds)
    minimum = 0.0
    if end_seconds in table.utc_steps:
        # At midnight even sub-microsecond rounding toward the previous
        # leap second prevents scalar UTC handoff. Use its exact clock.
        start_tai = _planetary_tai_seconds(_initial_tt_seconds(start_jd, start_dat), 0.0)
        minimum = (end_seconds + end_dat) - start_tai
    return end_dat - start_dat, minimum


def _finite_vector3(value, path):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{path} requires a three-vector")
    return [_parse_float(component, path) for component in value]


def _propellant_margin_kg(initial_mass, schedule):
    """Budget the same flow intervals as the native planetary plan."""
    amounts = []
    start = stop = rate = 0.0
    for burn in schedule["burns"]:
        if "isp_s" not in burn:
            continue
        x, y, z = burn["thrust_j2000_n"]
        flow = math.sqrt(x * x + y * y + z * z) / (9.80665 * burn["isp_s"])
        if not math.isfinite(flow):
            return -math.inf
        # Keep directional changes in the force schedule. For mass alone,
        # contiguous equal flows are one interval regardless of partitioning.
        if burn["start_s"] != stop or flow != rate:
            if rate:
                amounts.append((stop - start) * rate)
            start, rate = burn["start_s"], flow
        stop = burn["end_s"]
    amounts.append((stop - start) * rate)
    try:
        used = math.fsum(amounts)
    except OverflowError:
        return -math.inf
    dry = schedule["dry_mass_kg"]
    # Compare the final double-precision mass, as returned by mass_at, with
    # no tolerance. 100 - 0.1 equals the stored 99.9, whereas computing the
    # available mass as 100 - 99.9 would spuriously reject that burn.
    # A zero budget cannot fund even a sub-ULP consumption.
    if initial_mass == dry:
        return -used
    return (initial_mass - used) - dry


def _propulsion_schedule(raw, path):
    schedule = _as_dict(raw, path)
    _reject_unknown_fields(schedule, path, {"dry_mass_kg", "burns"})
    dry = _parse_float(schedule.get("dry_mass_kg"), f"{path}.dry_mass_kg")
    burns = schedule.get("burns")
    if dry <= 0 or not isinstance(burns, list) or not burns:
        raise ValueError(f"{path} requires positive dry mass and a nonempty burn list")
    normalized = []
    previous_end = 0.0
    for index, item in enumerate(burns):
        key = f"{path}.burns[{index}]"
        burn = _as_dict(item, key)
        field = "thrust_j2000_n" if "thrust_j2000_n" in burn else "acceleration_j2000_m_s2"
        fields = {"start_s", "end_s", field}
        if field == "thrust_j2000_n":
            fields.add("isp_s")
        _reject_unknown_fields(burn, key, fields)
        entry = {name: _parse_float(burn.get(name), f"{key}.{name}") for name in fields - {field}}
        entry[field] = _finite_vector3(burn.get(field), f"{key}.{field}")
        if entry["start_s"] < previous_end or entry["end_s"] <= entry["start_s"] or entry.get("isp_s", 1) <= 0:
            raise ValueError(f"{key} requires ordered nonoverlapping positive-duration burns and positive Isp")
        previous_end = entry["end_s"]
        normalized.append(entry)
    return {"dry_mass_kg": dry, "burns": normalized}


def normalize_planetary(raw, body_id):
    from sim.dynamics.planetary.definitions import body_definition

    body_definition(body_id)
    p = deepcopy(_as_dict(raw, "simulator.planetary"))
    path = "simulator.planetary"
    _reject_unknown_fields(
        p,
        path,
        {
            "inertial_frame",
            "gravity",
            "gravity_frame",
            "magnetic_field",
            "atmosphere",
            "atmosphere_frame",
            "drag",
            "srp",
            "yarkovsky",
            "third_bodies",
            "propulsion",
            "assumed_tai_minus_utc_s",
            "ephemeris",
            "impact",
        },
    )
    if "assumed_tai_minus_utc_s" in p:
        offset = p["assumed_tai_minus_utc_s"]
        if type(offset) is not int or not 0 < offset < 256:
            raise ValueError("assumed_tai_minus_utc_s requires an explicit positive integer offset < 256")
    if "propulsion" in p:
        schedules = _as_dict(p["propulsion"], f"{path}.propulsion")
        p["propulsion"] = {oid: _propulsion_schedule(item, f"{path}.propulsion.{oid}")
                           for oid, item in schedules.items()}
    if "yarkovsky" in p:
        if body_id != "sun":
            raise ValueError("Planetary yarkovsky requires central_body=sun")
        materials = _as_dict(p["yarkovsky"], f"{path}.yarkovsky")
        if not materials:
            raise ValueError("Planetary yarkovsky requires material keyed by object ID")
        for oid, raw_material in materials.items():
            key = f"{path}.yarkovsky.{oid}"
            material = _as_dict(raw_material, key)
            for name in ("diurnal", "seasonal"):
                if name in material:
                    material[name] = _parse_bool(material[name], f"{key}.{name}")
            if not material.get("diurnal", True) and not material.get("seasonal", False):
                raise ValueError(f"{key} must enable diurnal or seasonal recoil")
            positive = ("radius_m", "specific_heat_j_kg_k", "conductivity_w_m_k", "solar_flux_1au_w_m2")
            if material.get("diurnal", True) or "rotation_period_s" in material:
                positive += ("rotation_period_s",)
            _reject_unknown_fields(material, key, {*positive, "diurnal", "seasonal", "spin_axis_j2000", "absorptivity", "emissivity"})
            material.setdefault("solar_flux_1au_w_m2", 1361.0)
            for name in (*positive, "absorptivity", "emissivity"):
                material[name] = _parse_float(material.get(name), f"{key}.{name}")
            if any(material[name] <= 0 for name in positive):
                raise ValueError(f"{key} thermal and size parameters must be positive")
            if not 0 <= material["absorptivity"] <= 1 or not 0 < material["emissivity"] <= 1:
                raise ValueError(f"{key} requires absorptivity in [0,1] and emissivity in (0,1]")
            axis = _finite_vector3(material.get("spin_axis_j2000"), f"{key}.spin_axis_j2000")
            if abs(np.linalg.norm(axis) - 1) > 1e-10:
                raise ValueError(f"{key}.spin_axis_j2000 must be a unit vector")
            material["spin_axis_j2000"] = axis
            materials[oid] = material
        p["yarkovsky"] = materials
    if "magnetic_field" in p:
        field = _as_dict(p["magnetic_field"], f"{path}.magnetic_field")
        _reject_unknown_fields(field, f"{path}.magnetic_field", {"model", "body_id", "frame_id", "dipole_t_m3"})
        if field.get("model") != "centered_dipole" or field.get("body_id") != body_id:
            raise ValueError("Planetary magnetic_field requires model=centered_dipole and the selected body_id")
        if not isinstance(field.get("frame_id"), str) or not field["frame_id"]:
            raise ValueError("Planetary magnetic_field requires the selected gravity frame_id")
        field["dipole_t_m3"] = _finite_vector3(field.get("dipole_t_m3"), "planetary.magnetic_field.dipole_t_m3")
        p["magnetic_field"] = field
    p.setdefault("inertial_frame", "J2000")
    if p["inertial_frame"] != "J2000":
        raise ValueError(f"{path}.inertial_frame must be J2000")
    fields = {
        "gravity": {
            "model",
            "max_degree",
            "max_order",
            "coeff_path",
            "label_path",
            "frame_id",
            "sha256",
        },
        "gravity_frame": {"model", "data_path", "sha256"},
        "atmosphere_frame": {"model", "data_path", "sha256"},
        "atmosphere": {
            "model",
            "data_path",
            "sha256",
            "out_of_domain",
            "altitude_datum",
            "altitude_domain_km",
            "reference_density_kg_m3",
            "reference_altitude_km",
            "scale_height_km",
            "wind_body_m_s",
        },
        "drag": {"enabled"},
        "srp": {"enabled", "shadow_model"},
        "ephemeris": {"model", "data_path", "sha256"},
        "impact": {"enabled", "radius_km"},
    }
    for key, allowed in fields.items():
        d = _as_dict(p.get(key), f"{path}.{key}")
        _reject_unknown_fields(d, f"{path}.{key}", allowed)
        p[key] = d
    gravity = p["gravity"]
    gravity.setdefault("model", "point_mass")
    if gravity["model"] not in {
        "point_mass",
        "gmm2b_static",
        "mro120d_static",
        "gmm3_static",
        "pds_sha_static",
    }:
        raise ValueError(f"{path}.gravity.model unsupported")
    if gravity["model"] == "gmm3_static":
        raise ValueError(
            "GMM-3 is unavailable until its exact Konopliv rotation model is verified; use gmm2b_static with IAU1991_MARS"
        )
    if gravity["model"] == "gmm2b_static" and body_id != "mars":
        raise ValueError("gmm2b_static requires central_body=mars")
    if gravity["model"] == "mro120d_static" and body_id != "mars":
        raise ValueError("mro120d_static requires central_body=mars")
    unused_gravity = set(gravity) - {"model"}
    if gravity["model"] == "point_mass" and unused_gravity:
        raise ValueError("Point-mass gravity cannot select harmonic dataset options")
    if gravity["model"] == "gmm2b_static" and set(gravity) & {
        "coeff_path",
        "label_path",
        "frame_id",
        "sha256",
    }:
        raise ValueError(
            "Bundled GMM-2B uses its pinned dataset and frame; use pds_sha_static for custom data"
        )
    if gravity["model"] == "mro120d_static" and set(gravity) & {
        "coeff_path",
        "label_path",
        "frame_id",
        "sha256",
    }:
        raise ValueError(
            "Bundled MRO120D uses its pinned dataset and frame; use pds_sha_static for custom data"
        )
    if gravity["model"] == "gmm3_static" and body_id != "mars":
        raise ValueError("gmm3_static requires central_body=mars")
    if gravity["model"] != "point_mass":
        default_degree = 120 if gravity["model"] == "mro120d_static" else 20
        for key in ("max_degree", "max_order"):
            value = gravity.get(key, gravity.get("max_degree", default_degree))
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{path}.gravity.{key} must be an integer")
            gravity[key] = value
        # The bundled Mars GMM-2B resource contains a complete 80x80 field.
        # Custom Moon PDS SHA resources may use the bounded native 1200x1200
        # path. Other planetary bodies retain the established 20x20 envelope.
        harmonic_limit = 80 if body_id == "mars" else 20
        if gravity["model"] == "mro120d_static" or (
            gravity["model"] == "pds_sha_static" and body_id == "moon"
        ):
            harmonic_limit = 1200 if gravity["model"] == "pds_sha_static" else 120
        if (
            not 2 <= gravity["max_degree"] <= harmonic_limit
            or not 0 <= gravity["max_order"] <= gravity["max_degree"]
        ):
            raise ValueError(
                f"Planetary harmonics currently qualify degree 2..{harmonic_limit} and order <= degree"
            )
        if gravity["model"] == "pds_sha_static":
            for key in ("coeff_path", "label_path", "frame_id"):
                if not isinstance(gravity.get(key), str) or not gravity[key]:
                    raise ValueError(f"{path}.gravity.{key} is required")
    for name in ("gravity_frame", "atmosphere_frame"):
        p[name].setdefault(
            "model",
            (
                "iau1991"
                if name == "gravity_frame" and gravity["model"] == "gmm2b_static"
                else "mro120d"
                if name == "gravity_frame" and gravity["model"] == "mro120d_static"
                else "iau2000"
            ),
        )
        if p[name]["model"] not in {"iau2000", "iau1991", "mro120d", "resource"}:
            raise ValueError(f"{path}.{name}.model unsupported")
        if p[name]["model"] == "mro120d" and (
            body_id != "mars" or gravity["model"] != "mro120d_static"
        ):
            raise ValueError("mro120d rotation requires mro120d_static Mars gravity")
        if p[name]["model"] == "iau1991" and body_id != "mars":
            raise ValueError("The bundled IAU 1991 rotation is Mars-only")
        if p[name]["model"] == "resource" and not p[name].get("data_path"):
            raise ValueError(f"{path}.{name}.data_path is required")
        if p[name]["model"] != "resource" and set(p[name]) & {"data_path", "sha256"}:
            raise ValueError(f"{path}.{name} custom data requires model=resource")
    atm = p["atmosphere"]
    atm.setdefault("model", "none")
    atm.setdefault("out_of_domain", "error")
    if atm["model"] not in {"none", "exponential", "table", "mars_reference_table"}:
        raise ValueError(f"{path}.atmosphere.model unsupported")
    if atm["out_of_domain"] not in {"error", "vacuum_above"}:
        raise ValueError(f"{path}.atmosphere.out_of_domain unsupported")
    from sim.dynamics.planetary.atmosphere import validate_atmosphere_options

    validate_atmosphere_options(atm)
    if atm["model"] == "table" and not atm.get("data_path"):
        raise ValueError(f"{path}.atmosphere.data_path required")
    if atm["model"] == "exponential":
        for key in (
            "reference_density_kg_m3",
            "scale_height_km",
            "reference_altitude_km",
        ):
            atm[key] = _parse_float(atm.get(key), f"{path}.atmosphere.{key}")
        if atm["reference_density_kg_m3"] <= 0 or atm["scale_height_km"] <= 0:
            raise ValueError("Exponential atmosphere parameters must be positive")
        if (
            not isinstance(atm.get("altitude_domain_km"), list)
            or len(atm["altitude_domain_km"]) != 2
        ):
            raise ValueError("Exponential atmosphere requires altitude_domain_km")
        atm["altitude_domain_km"] = [
            _parse_float(v, "altitude_domain_km") for v in atm["altitude_domain_km"]
        ]
        if atm["altitude_domain_km"][0] >= atm["altitude_domain_km"][1]:
            raise ValueError("Atmosphere altitude domain must increase")
        if not isinstance(atm.get("altitude_datum"), dict):
            raise ValueError("Exponential atmosphere requires altitude_datum")
    for key in ("drag", "srp", "impact"):
        p[key]["enabled"] = _parse_bool(
            p[key].get(
                "enabled",
                key == "impact"
                and body_id not in {"sun", "jupiter", "saturn", "uranus", "neptune"},
            ),
            f"{path}.{key}.enabled",
        )
    if p["drag"]["enabled"] and atm["model"] == "none":
        raise ValueError("Planetary drag requires a selected atmosphere")
    if body_id == "sun" and (
        p["drag"]["enabled"]
        or atm["model"] != "none"
        or gravity["model"] != "point_mass"
    ):
        raise ValueError(
            "Sun-centered ONP supports point mass, SRP and external perturbers; neutral drag/solar harmonics unsupported"
        )
    p["srp"].setdefault("shadow_model", "none")
    if p["srp"]["shadow_model"] not in {"none", "cylindrical"}:
        raise ValueError("Planetary SRP shadow_model must be none or cylindrical")
    if body_id == "sun" and p["srp"]["shadow_model"] != "none":
        raise ValueError("The emitting Sun cannot eclipse itself")
    if "radius_km" in p["impact"]:
        p["impact"]["radius_km"] = _parse_float(
            p["impact"]["radius_km"], f"{path}.impact.radius_km"
        )
        if p["impact"]["radius_km"] <= 0:
            raise ValueError("Impact radius must be positive")
    bodies = p.setdefault("third_bodies", [])
    if not isinstance(bodies, list) or any(not isinstance(v, dict) for v in bodies):
        raise ValueError("Planetary third_bodies must be a list of mappings")
    targets = set()
    for i, d in enumerate(bodies):
        _reject_unknown_fields(
            d, f"{path}.third_bodies[{i}]", {"target_center_id", "mu_km3_s2", "name"}
        )
        target = d.get("target_center_id")
        if (
            isinstance(target, bool)
            or not isinstance(target, int)
            or target in targets
            or target == body_definition(body_id).center_id
        ):
            raise ValueError(
                "Planetary third bodies require unique external integer target_center_id"
            )
        targets.add(target)
        d["mu_km3_s2"] = _parse_float(
            d.get("mu_km3_s2"), f"{path}.third_bodies[{i}].mu_km3_s2"
        )
        if d["mu_km3_s2"] <= 0:
            raise ValueError("Third body GM must be positive")
    needs_ephem = bool(bodies) or (p["srp"]["enabled"] and body_id != "sun")
    if needs_ephem and not p["ephemeris"].get("data_path"):
        raise ValueError(
            "Planetary forces require an explicit geometric ephemeris table"
        )
    return p


def validate_planetary_scenario(cfg):
    """Reject components whose complete origin/frame contract is not audited."""
    s = cfg.simulator
    d = dict(s.dynamics)
    orbit = dict(d.get("orbit", {}))
    shared = {
        "model",
        "propagation_method",
        "integrator",
        "numeric_backend",
        "adaptive_atol",
        "adaptive_rtol",
        "orbit_substep_s",
        "schwarzschild",
    }
    extras = set(orbit) - shared
    if extras:
        raise ValueError(
            f"Planetary force selections belong in simulator.planetary; unsupported dynamics.orbit: {', '.join(sorted(extras))}"
        )
    if (
        orbit.get("model", "two_body") != "two_body"
        or orbit.get("propagation_method", "special") != "special"
    ):
        raise ValueError("Planetary scenarios require special ONP two_body dynamics")
    if orbit.get("integrator", "rk4") not in {"rk4", "rkf78", "dopri5", "adaptive"}:
        raise ValueError("Unsupported planetary integrator")
    if orbit.get("numeric_backend", "rust") != "rust":
        raise ValueError("Planetary ONP requires numeric_backend=rust")
    for key in ("adaptive_atol", "adaptive_rtol", "orbit_substep_s"):
        if key in orbit and orbit[key] is not None:
            value = _parse_float(orbit[key], f"simulator.dynamics.orbit.{key}")
            if value <= 0:
                raise ValueError(f"Planetary {key} must be positive")
    attitude = d.get("attitude", {})
    enabled = _parse_bool(attitude.get("enabled", False), "simulator.dynamics.attitude.enabled")
    torques = _as_dict(attitude.get("disturbance_torques"), "attitude.disturbance_torques")
    _reject_unknown_fields(torques, "attitude.disturbance_torques", {"gravity_gradient", "drag", "srp", "magnetic"})
    for name, selected in torques.items():
        if _parse_bool(selected, f"attitude.disturbance_torques.{name}"):
            if not enabled:
                raise ValueError("Planetary disturbance torques require attitude.enabled=true")
            if name in ("drag", "srp") and not s.planetary[name]["enabled"]:
                raise ValueError(f"Planetary {name} torque requires simulator.planetary.{name}.enabled=true")
            if name == "magnetic" and "magnetic_field" not in s.planetary:
                raise ValueError("Planetary magnetic torque requires a body-specific simulator.planetary.magnetic_field")
    if enabled and attitude.get("numeric_backend", "rust") == "rust":
        from .validation import _require_rust_symbols
        _require_rust_symbols("Planetary attitude", ("attitude_rigid_body_derivatives",))
    if d.get("aerodynamic_heating", {}).get("enabled"):
        raise ValueError("Aerodynamic heating currently requires Earth atmospheric flight.")
    if any(key in d and d[key] for key in ("rocket", "reentry")):
        raise ValueError("Planetary rockets and reentry diagnostics are unsupported")
    if s.initial_jd_utc is None:
        raise ValueError("Planetary scenarios require simulator.initial_jd_utc")
    if s.environment:
        raise ValueError("Planetary environment belongs in simulator.planetary")
    if s.collisions or s.system_force_models:
        raise ValueError("Planetary collision/system-force plugins are not qualified")
    execution = dict(s.execution)
    objects_execution = execution.get("object_parallelism", {})
    if (
        objects_execution.get("enabled", False)
        or objects_execution.get("backend", "serial") != "serial"
    ):
        raise ValueError("Planetary scenarios require serial execution")
    if cfg.ground_stations or cfg.ground_segment.get("enabled", False):
        raise ValueError("Planetary ground access/ground segment is unsupported")
    if cfg.analysis.enabled or cfg.monte_carlo.enabled:
        raise ValueError("Planetary covariance/campaign workflows are not qualified")
    if cfg.outputs.orbital_analysis.enabled:
        raise ValueError("Earth coverage/link analysis cannot consume planetary runs")
    if cfg.outputs.ai_report.get("enabled", False) or cfg.outputs.ai_config.get(
        "enabled", False
    ):
        raise ValueError("Planetary AI output workflows are not qualified")
    if cfg.outputs.plots.enabled or cfg.outputs.animations.enabled:
        raise ValueError(
            "Planetary output plots/animations require planetary review recipes; Earth output recipes are unsupported"
        )
    schedules = s.planetary.get("propulsion", {})
    for oid, schedule in schedules.items():
        if oid not in cfg.objects or not cfg.objects[oid].enabled:
            raise ValueError(f"Planetary propulsion requires enabled object {oid}")
        if enabled or s.additional_gravity or oid in s.planetary.get("yarkovsky", {}):
            raise ValueError("Scheduled propulsion currently requires translational planetary dynamics without external harmonics or thermal recoil")
        from sim.dynamics.planetary.native import module
        if not hasattr(module().PlanetaryPlan, "mass_at"):
            raise ValueError("Planetary propulsion requires rebuilding rust/oel-orbit")
        mass = _parse_float(cfg.objects[oid].specs.get("mass_kg"), f"objects.{oid}.specs.mass_kg")
        for burn in schedule["burns"]:
            if burn["end_s"] > s.duration_s:
                raise ValueError(f"Planetary burn for {oid} exceeds the scenario duration")
        if _propellant_margin_kg(mass, schedule) < 0.0:
            raise ValueError(f"Planetary burns for {oid} exceed available propellant")
    materials = s.planetary.get("yarkovsky", {})
    unknown = set(materials) - {obj.object_id for obj in cfg.objects.values() if obj.enabled}
    if unknown:
        raise ValueError(f"Planetary yarkovsky references absent or disabled objects: {sorted(unknown)}")
    for oid, obj in cfg.objects.items():
        if not obj.enabled:
            continue
        if obj.kind != "satellite" or obj.runtime_profile != "trajectory_only":
            raise ValueError(
                f"Planetary {oid} requires satellite runtime_profile=trajectory_only"
            )
        if obj.propagation_method not in {"", "special"} or obj.general:
            raise ValueError(
                f"Planetary objects.{oid} cannot select Earth general/TLE propagation"
            )
        for field in (
            "force_models",
            "flight_software",
            "knowledge",
            "orbit_control",
            "attitude_control",
            "mission_strategy",
            "mission_execution",
            "bridge",
            "reference_orbit",
            "guidance",
            "base_guidance",
            "guidance_modifiers",
            "mission_objectives",
        ):
            value = getattr(obj, field, None)
            if value:
                raise ValueError(f"Planetary objects.{oid}.{field} is unsupported")
        initial = obj.initial_state
        forms = set(initial) & {"position_inertial_km", "coes"}
        if len(forms) != 1:
            raise ValueError(
                f"Planetary objects.{oid} requires explicit inertial Cartesian state or COEs"
            )
        if "coes" in initial and (
            initial.get("reference_axes") != "J2000"
            or not ({"a_km", "semi_major_axis_km"} & set(initial["coes"]))
        ):
            raise ValueError(
                f"Planetary objects.{oid} COEs require reference_axes=J2000 and explicit semimajor axis"
            )
        specs = obj.specs
        aero = _as_dict(specs.get("aero"), f"objects.{oid}.specs.aero")
        if "coefficient_table" in specs or "coefficient_table" in aero:
            raise ValueError(f"Planetary objects.{oid} does not support aerodynamic coefficient_table loads.")
        if {"dry_mass_kg", "fuel_mass_kg"} & specs.keys():
            raise ValueError(
                f"Planetary objects.{oid} requires fixed total mass_kg; dry_mass_kg/fuel_mass_kg are unsupported"
            )
        for key in (
            "spacecraft_resources",
            "resources",
            "geometry",
            "geometry_profile_path",
            "actuators",
            "thrusters",
            "thermal",
            "power",
            "specular",
            "radiation",
        ):
            if specs.get(key):
                raise ValueError(f"Planetary objects.{oid}.specs.{key} is unsupported")
        if specs.get("mass_properties") and not enabled:
            raise ValueError(f"Planetary objects.{oid}.specs.mass_properties requires attitude.enabled=true")
        if enabled:
            from sim.digital_twin.mass_properties import resolve_inertia_kg_m2
            if "inertia_kg_m2" not in _as_dict(specs.get("mass_properties"), f"objects.{oid}.specs.mass_properties"):
                raise ValueError(f"Planetary attitude requires objects.{oid}.specs.mass_properties.inertia_kg_m2")
            resolve_inertia_kg_m2(specs)
            for name, key in (("drag", "drag_cp_offset_body_m"), ("srp", "srp_cp_offset_body_m"),
                              ("magnetic", "magnetic_dipole_body_a_m2")):
                if torques.get(name):
                    _finite_vector3(specs.get(key), f"objects.{oid}.specs.{key}")
        mass = _parse_float(specs.get("mass_kg"), f"objects.{oid}.specs.mass_kg")
        if mass <= 0:
            raise ValueError("Planetary mass_kg must be positive")
        if s.planetary["drag"]["enabled"]:
            for key in ("cd", "drag_area_m2"):
                value = _parse_float(specs.get(key), f"objects.{oid}.specs.{key}")
                if value <= 0:
                    raise ValueError(f"Planetary drag {key} must be positive")
        if s.planetary["srp"]["enabled"]:
            for key in ("cr", "srp_area_m2"):
                value = _parse_float(specs.get(key), f"objects.{oid}.specs.{key}")
                if value <= 0:
                    raise ValueError(f"Planetary SRP {key} must be positive")
    # Prepare declarative resources once during ordinary validation; no plugins.
    from sim.dynamics.planetary.preparation import prepare_environment

    environment = prepare_environment(cfg)
    from sim.dynamics.planetary.propagation import PlanetaryForcePlan
    from sim.dynamics.planetary.runtime import initial_truth

    for obj in cfg.objects.values():
        if obj.enabled:
            truth = initial_truth(obj, environment)
            plan = PlanetaryForcePlan(
                environment,
                mass_kg=obj.specs["mass_kg"],
                object_id=obj.object_id,
                cd=obj.specs.get("cd", 0.0),
                drag_area_m2=obj.specs.get("drag_area_m2", 0.0),
                cr=obj.specs.get("cr", 0.0),
                srp_area_m2=obj.specs.get("srp_area_m2", 0.0),
            )
            plan.stage(0.0, np.r_[truth.position_eci_km, truth.velocity_eci_km_s])
