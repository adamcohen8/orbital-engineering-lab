"""Admission for optional Earth-centered planetary point masses."""

from __future__ import annotations

import warnings


def validate_selection(cfg, orbit, backend):
    s = cfg.simulator
    names = orbit.get("third_body_planets")
    if "third_body_planets" in s.environment:
        if names:
            raise ValueError("Conflicting third_body_planets fields. Select planets under dynamics.orbit only.")
        warnings.warn(
            "environment.third_body_planets does not enable gravity. Use simulator.dynamics.orbit.third_body_planets.",
            UserWarning,
            stacklevel=3,
        )
    if not names:
        return
    if (
        s.central_body != "earth"
        or orbit.get("model", "two_body") != "two_body"
        or orbit.get("propagation_method", "special") != "special"
    ):
        raise ValueError("third_body_planets requires Earth-centered special two_body ONP")
    if s.additional_gravity:
        raise ValueError("third_body_planets cannot be combined with additional_gravity")
    if any(orbit.get(k) for k in ("de440_coeff_path", "de440_eop_path")):
        raise ValueError("Use simulator.environment for DE440 paths with third_body_planets")
    if (
        s.system_force_models
        or s.collisions.get("enabled")
        or orbit.get("lift")
        or s.dynamics.get("attitude", {}).get("enabled", True)
        or any(s.dynamics.get(k, {}).get("enabled") for k in ("rocket", "reentry"))
        or cfg.analysis.enabled
        or cfg.monte_carlo.enabled
        or s.execution.get("object_parallelism", {}).get("enabled")
    ):
        raise ValueError(
            "third_body_planets requires serial passive ONP without attitude, lift, system forces or campaigns"
        )
    for obj in cfg.objects.values():
        if not obj.enabled:
            continue
        if (
            obj.kind != "satellite"
            or obj.propagation_method not in (None, "", "special")
            or obj.general
            or obj.force_models
            or obj.runtime_profile != "trajectory_only"
            or any(
                getattr(obj, k, None)
                for k in (
                    "flight_software",
                    "knowledge",
                    "orbit_control",
                    "attitude_control",
                    "mission_strategy",
                    "mission_execution",
                    "bridge",
                    "reference_orbit",
                    "guidance",
                    "mission_objectives",
                )
            )
            or (obj.specs.get("aero") or {}).get("coefficient_table")
            or any((obj.specs.get(k) or {}).get("enabled") for k in ("power", "thermal"))
        ):
            raise ValueError(
                "third_body_planets requires passive trajectory_only satellites without custom forces or OGP"
            )
    if backend == "rust":
        from sim.rust_orbit_backend import _extension, native_harmonic_degree_limit

        ext = _extension()
        if (
            getattr(ext, "ONP_EARTH_PLANETS_VERSION", 0) != 1
            or getattr(ext, "ONP_PRECISION_FORCE_PLAN_VERSION", 0) != 1
        ):
            raise ValueError("third_body_planets requires a matching native ONP Earth planets wheel")
        sh = orbit.get("spherical_harmonics", {})
        if sh.get("enabled") and (
            sh.get("degree", 0) > native_harmonic_degree_limit()
            or any(not t.get("normalized", sh.get("normalized", False)) for t in sh.get("terms", []))
            or (sh.get("source") in {"hpop", "hpop_ggm03", "ggm03"} and not sh.get("normalized", True))
        ):
            raise ValueError("third_body_planets requires supported native normalized harmonics")
    from sim.dynamics.orbit.earth_planets import EarthPlanets

    EarthPlanets.prepare(names, s.initial_jd_utc, s.duration_s, s.environment)
