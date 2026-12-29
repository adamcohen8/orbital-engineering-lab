from __future__ import annotations

import importlib.util

from sim.config.scenario.models import (
    SimulationScenarioConfig,
)
from sim.config.scenario.primitives import (
    _as_dict,
    _parse_bool,
)
from sim.numeric_backend import normalize_numeric_backend

__all__ = [
    '_validate_physics_runtime_settings',
    '_validate_object_references',
    '_validate_orbital_analysis_references',
]


def _validate_orbital_analysis_references(cfg: SimulationScenarioConfig) -> None:
    section = cfg.outputs.orbital_analysis
    if not bool(section.enabled):
        return
    if cfg.simulator.initial_jd_utc is None:
        raise ValueError("outputs.orbital_analysis requires simulator.initial_jd_utc.")
    if not section.coverage and not section.directed_links and not section.imaging:
        raise ValueError(
            "outputs.orbital_analysis.enabled requires coverage, directed_links, or imaging entries."
        )
    objects = dict(cfg.objects or {})
    ground_stations = {
        str(station.id): station
        for station in list(cfg.ground_stations or [])
    }

    def require_object(object_id: str, path: str) -> object:
        item = objects.get(object_id)
        if item is None:
            raise ValueError(f"{path} references unknown object {object_id!r}.")
        if not bool(getattr(item, "enabled", False)):
            raise ValueError(f"{path} references disabled object {object_id!r}.")
        return item

    attitude_enabled = bool(
        dict(dict(cfg.simulator.dynamics or {}).get("attitude", {}) or {}).get("enabled", True)
    )
    default_method = str(
        dict(dict(cfg.simulator.dynamics or {}).get("orbit", {}) or {}).get(
            "propagation_method", "special"
        )
        or "special"
    ).strip().lower()

    def require_achieved_attitude(item: object, path: str) -> None:
        trajectory_only = str(getattr(item, "runtime_profile", "") or "").strip().lower() == "trajectory_only"
        propagation_method = str(getattr(item, "propagation_method", "") or default_method).strip().lower()
        if propagation_method == "general":
            raise ValueError(
                f"{path} requires achieved attitude, but general OGP propagation retains only static "
                "initial attitude. Use special ONP propagation or an attitude-independent product."
            )
        if not attitude_enabled or trajectory_only:
            raise ValueError(f"{path} requires achieved attitude from enabled non-trajectory-only dynamics.")

    for index, item in enumerate(section.coverage):
        path = f"outputs.orbital_analysis.coverage[{index}].source_object_id"
        source = require_object(str(item["source_object_id"]), path)
        require_achieved_attitude(source, path)
    if section.imaging and importlib.util.find_spec("sim.imaging") is None:
        raise ValueError(
            "outputs.orbital_analysis.imaging is not available in this OEL distribution."
        )
    for index, item in enumerate(section.imaging):
        path = f"outputs.orbital_analysis.imaging[{index}].source_object_id"
        source_object_id = str(item["source_object_id"])
        require_object(source_object_id, path)
        if not bool(cfg.outputs.review.enabled) or str(cfg.outputs.review.detail) == "compact":
            raise ValueError(
                "outputs.orbital_analysis.imaging requires outputs.review.enabled: true with "
                "standard or full detail so completed trajectory evidence is available."
            )
        request = dict(item.get("request", {}) or {})
        request_object_id = request.get("object_id")
        if request_object_id not in (None, "", source_object_id):
            raise ValueError(
                f"{path} conflicts with outputs.orbital_analysis.imaging[{index}].request.object_id."
            )
        request_analysis_id = request.get("analysis_id")
        if request_analysis_id not in (None, "", item.get("analysis_id")):
            raise ValueError(
                f"{path} conflicts with outputs.orbital_analysis.imaging[{index}].request.analysis_id."
            )
        request.setdefault("analysis_id", str(item["analysis_id"]))
        request.setdefault("object_id", source_object_id)
        try:
            from sim.imaging.api import validate_imaging_request

            validate_imaging_request(request)
        except (ImportError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(
                f"outputs.orbital_analysis.imaging[{index}].request is not a valid imaging request: {exc}"
            ) from exc
        map_plot = item.get("map_plot")
        if map_plot is not None:
            try:
                from sim.review.imaging import validate_imaging_map_request

                map_request = dict(map_plot.get("request", {}) or {})
                map_request_analysis_id = map_request.get("analysis_id")
                if map_request_analysis_id not in (None, "", item["analysis_id"]):
                    raise ValueError(
                        f"map_plot.request.analysis_id {map_request_analysis_id!r} conflicts with "
                        f"analysis_id {item['analysis_id']!r}."
                    )
                validate_imaging_map_request(
                    map_request,
                    analysis_id=str(item["analysis_id"]),
                )
            except (ImportError, TypeError, ValueError, KeyError, AttributeError) as exc:
                raise ValueError(
                    f"outputs.orbital_analysis.imaging[{index}].map_plot.request is not a valid "
                    f"imaging map request: {exc}"
                ) from exc
    for index, item in enumerate(section.directed_links):
        for endpoint in ("tx", "rx"):
            object_id = str(item.get(f"{endpoint}_object_id") or "").strip()
            station_id = str(item.get(f"{endpoint}_ground_station_id") or "").strip()
            endpoint_path = f"outputs.orbital_analysis.directed_links[{index}].{endpoint}"
            terminal = dict(item[f"{endpoint}_terminal"] or {})
            pattern = dict(terminal.get("pattern", {}) or {})
            if object_id:
                endpoint_object = require_object(object_id, f"{endpoint_path}_object_id")
                if str(pattern.get("kind", "constant") or "constant").lower() != "constant":
                    require_achieved_attitude(endpoint_object, f"{endpoint_path}_object_id")
            elif station_id:
                station = ground_stations.get(station_id)
                if station is None:
                    raise ValueError(
                        f"{endpoint_path}_ground_station_id references unknown ground station {station_id!r}."
                    )
                if not bool(station.enabled):
                    raise ValueError(
                        f"{endpoint_path}_ground_station_id references disabled ground station {station_id!r}."
                    )


def _validate_knowledge_fov_forms(cfg: SimulationScenarioConfig) -> None:
    """Reject ambiguous knowledge FOV forms before runtime normalization."""

    for object_id, obj in dict(cfg.objects or {}).items():
        knowledge = dict(getattr(obj, "knowledge", {}) or {})
        conditions = knowledge.get("conditions")
        if not isinstance(conditions, dict):
            continue
        if (
            conditions.get("fov_half_angle_rad") is not None
            and conditions.get("solid_angle_sr") is not None
        ):
            raise ValueError(
                f"objects.{object_id}.knowledge.conditions.fov_half_angle_rad and "
                "solid_angle_sr are mutually exclusive; configure exactly one."
            )


def _require_rust_symbols(path: str, symbols: tuple[str, ...]) -> None:
    try:
        import oel_rust_orbit as native
    except ImportError as exc:
        raise ValueError(f"{path} requires the oel_rust_orbit wheel in this Python environment.") from exc
    missing = [name for name in symbols if not callable(getattr(native, name, None))]
    if missing:
        raise ValueError(f"{path} requires an updated oel_rust_orbit wheel; missing kernels: {', '.join(missing)}.")


_LEGACY_AERO_FIELDS = frozenset({
    "cd", "cl", "drag_cd", "lift_axis_body", "lift_vector_body", "lift_coefficient",
    "coefficient_of_lift", "drag_area_m2", "lift_area_m2", "cp_offset_body_m",
    "center_of_pressure_offset_body_m",
})


def _validate_rocket_table(oid: str, specs: dict, aero: dict, rocket: dict) -> None:
    """The table owns its reference geometry and all six aerodynamic coefficients."""
    path = f"objects.{oid}.specs.aero.coefficient_table"
    if not _parse_bool(rocket.get("aero_model_enabled", True), "simulator.dynamics.rocket.aero_model_enabled"):
        raise ValueError(f"{path} requires simulator.dynamics.rocket.aero_model_enabled=true.")
    if _parse_bool(
        rocket.get("use_stagewise_aero_geometry", False), "simulator.dynamics.rocket.use_stagewise_aero_geometry"
    ):
        raise ValueError(f"{path} has fixed geometry and is incompatible with use_stagewise_aero_geometry=true.")
    conflicts = (specs.keys() | aero.keys()) & (_LEGACY_AERO_FIELDS | {
        "area_m2", "area_ref_m2", "reference_area_m2", "reference_length_m",
    })
    conflicts.update(aero.keys() - {"coefficient_table", "nose_radius_m", "reentry_nose_radius_m"})
    conflicts.update({"cd", "area_ref_m2"}.intersection(rocket))
    if rocket.get("aero"):
        conflicts.add("simulator.dynamics.rocket.aero")
    if conflicts:
        raise ValueError(f"{path} requires no duplicate aero loads or dimensions. Conflicts: {sorted(conflicts)}")


def _validate_physics_runtime_settings(cfg: SimulationScenarioConfig) -> None:
    _validate_knowledge_fov_forms(cfg)
    simulator = cfg.simulator
    dynamics = dict(getattr(simulator, "dynamics", {}) or {})
    execution = dict(getattr(simulator, "execution", {}) or {})
    orbit = dict(dynamics.get("orbit", {}) or {})
    default_propagation_method = str(
        orbit.get("propagation_method", "special") or "special"
    ).strip().lower()

    # Normalize every runtime selector before probing a native wheel or
    # consulting optional sections.  The config loader normally performs this
    # work, but this preflight is also called directly by focused validators
    # and must preserve their typed selector errors and ordering.
    native_requirements = {
        "attitude": ("attitude_propagate_exponential_map", "attitude_builtin_disturbance_torque"),
        "rocket": ("rocket_aero_state", "rocket_propellant_step"),
        "reentry": ("reentry_metrics",),
    }
    native_backends = {
        section: normalize_numeric_backend(
            dict(dynamics.get(section, {}) or {}).get("numeric_backend", "rust"),
            field_name=f"simulator.dynamics.{section}.numeric_backend",
        )
        for section in native_requirements
    }
    orbit_backend = normalize_numeric_backend(
        orbit.get("numeric_backend", "rust"),
        field_name="simulator.dynamics.orbit.numeric_backend",
    )
    collisions = dict(getattr(simulator, "collisions", {}) or {})
    collisions_backend = normalize_numeric_backend(
        collisions.get("numeric_backend", "rust"),
        field_name="simulator.collisions.numeric_backend",
    )
    analysis = getattr(cfg, "analysis", None)
    covariance = getattr(analysis, "covariance", None)
    covariance_backend = normalize_numeric_backend(
        getattr(covariance, "numeric_backend", "rust"),
        field_name="analysis.covariance.numeric_backend",
    )
    general_backends: dict[str, str] = {}
    tracking_backends: dict[str, str] = {}
    for object_id, obj in cfg.objects.items():
        general = dict(getattr(obj, "general", {}) or {})
        general_backends[object_id] = normalize_numeric_backend(
            general.get("numeric_backend", "rust"),
            field_name=f"objects.{object_id}.general.numeric_backend",
        )
        knowledge = dict(getattr(obj, "knowledge", {}) or {})
        estimation = dict(knowledge.get("estimation", {}) or {})
        estimation_ekf = dict(estimation.get("ekf", knowledge.get("ekf", {})) or {})
        top_level_ekf = dict(knowledge.get("ekf", {}) or {})
        for path, section in (
            (f"objects.{object_id}.knowledge", knowledge),
            (f"objects.{object_id}.knowledge.estimation", estimation),
            (f"objects.{object_id}.knowledge.estimation.ekf", estimation_ekf),
            (f"objects.{object_id}.knowledge.ekf", top_level_ekf),
        ):
            if "numeric_backend" in section:
                normalize_numeric_backend(section["numeric_backend"], field_name=f"{path}.numeric_backend")
        tracking_backends[object_id] = normalize_numeric_backend(
            estimation.get(
                "numeric_backend",
                estimation_ekf.get("numeric_backend", knowledge.get("numeric_backend", "rust")),
            ),
            field_name=f"objects.{object_id}.knowledge.numeric_backend",
        )

    def effective_propagation_method(obj: object) -> str:
        return str(
            getattr(obj, "propagation_method", "") or default_propagation_method or "special"
        ).strip().lower()

    if "third_body_planets" in orbit or "third_body_planets" in (getattr(simulator, "environment", None) or {}):
        from .earth_planets import validate_selection
        validate_selection(cfg, orbit, orbit_backend)
    if getattr(simulator, "additional_gravity", None) is not None:
        from .additional_gravity import validate_additional_gravity
        validate_additional_gravity(cfg)
    if simulator.central_body != "earth":
        ogp_parallelism = dict(execution.get("ogp_parallelism", {}) or {})
        if ogp_parallelism.get("enabled", False):
            raise ValueError(
                "simulator.execution.ogp_parallelism requires central_body=earth; "
                "planetary scenarios do not support OGP propagation."
            )
        from .planetary import validate_planetary_scenario
        validate_planetary_scenario(cfg)
        return
    for object_id, obj in cfg.objects.items():
        if "position_inertial_km" in obj.initial_state or "reference_axes" in obj.initial_state:
            raise ValueError(f"Earth objects.{object_id} must use existing Earth state fields; neutral states require non-Earth central_body.")

    ogp_parallelism = dict(execution.get("ogp_parallelism", {}) or {})
    if ogp_parallelism.get("enabled", False):
        ogp_objects = [
            (object_id, obj)
            for object_id, obj in cfg.objects.items()
            if obj.enabled
            and str(getattr(obj, "kind", "satellite") or "satellite").strip().lower() == "satellite"
            and effective_propagation_method(obj) == "general"
        ]
        if not ogp_objects or any(
            general_backends[object_id] != "rust"
            for object_id, obj in ogp_objects
        ):
            raise ValueError("simulator.execution.ogp_parallelism requires OGP objects with general.numeric_backend=rust.")
        from sim.rust_ogp_backend import _extension

        native = _extension()
        if not callable(getattr(native, "ogp_propagate_batch_parallel_bytes", None)):
            raise ValueError("simulator.execution.ogp_parallelism requires a Rust OGP wheel with parallel batch support.")
    parallelism = dict(execution.get("object_parallelism", {}) or {})
    if (parallelism.get("enabled", False) and parallelism.get("backend") == "thread_pool"
            and parallelism.get("thread_scope", "auto") == "native_history"):
        path = "simulator.execution.object_parallelism.backend=thread_pool"
        _require_rust_symbols(path, ("propagate_passive_sampled_eci_bytes",))
        import oel_rust_orbit

        if not getattr(oel_rust_orbit, "PASSIVE_HISTORY_GIL_RELEASED", False):
            raise ValueError(f"{path} requires a Rust wheel with GIL-releasing sampled histories.")
    for section, symbols in native_requirements.items():
        if native_backends[section] == "rust":
            _require_rust_symbols(f"simulator.dynamics.{section}.numeric_backend=rust", symbols)
    if collisions.get("enabled", False) and collisions_backend == "rust":
        _require_rust_symbols("simulator.collisions.numeric_backend=rust", ("collision_chord_geometry", "collision_elastic_impact"))
    if (
        getattr(analysis, "enabled", False)
        and getattr(covariance, "enabled", False)
        and covariance_backend == "rust"
    ):
        _require_rust_symbols("analysis.covariance.numeric_backend=rust", ("covariance_propagate_history",))
    for object_id, obj in cfg.objects.items():
        knowledge = dict(getattr(obj, "knowledge", {}) or {})
        if obj.runtime_profile == "trajectory_only" and not knowledge:
            # No onboard tracking exists on this profile; an OGP-only build
            # must not require unrelated native tracking kernels.
            continue
        tracking_backend = tracking_backends[object_id]
        if tracking_backend == "rust":
            _require_rust_symbols(
                f"objects.{object_id}.knowledge.numeric_backend=rust",
                ("tracking_measurement", "tracking_measurement_and_jacobian"),
            )
    model = str(orbit.get("model", "two_body") or "two_body").strip().lower()
    propagation_method = default_propagation_method
    integrator = str(orbit.get("integrator", "rk4") or "rk4").strip().lower()
    system_forces = list(getattr(simulator, "system_force_models", []) or [])
    if getattr(analysis, "enabled", False) and getattr(analysis, "study_type", None) == "covariance":
        # The covariance replay perturbs each satellite's ECI orbit propagator
        # independently. It cannot replay a rotating state, an OGP provider,
        # or a coupled system step with the other object's state held fixed.
        if model != "two_body":
            raise ValueError("analysis.covariance requires Earth-centered ECI ONP, not rotating CR3BP states.")
        if system_forces or collisions.get("enabled", False) or getattr(simulator, "docking", None):
            raise ValueError("analysis.covariance cannot replay system forces, collisions or docking.")
        for object_id, section in covariance.objects.items():
            if not section.enabled:
                continue
            obj = cfg.objects.get(object_id)
            # Analysis sections can be parsed before all participants are
            # bound. Execution checks membership against the actual run.
            if obj is None or not obj.enabled or obj.kind != "satellite":
                continue
            if effective_propagation_method(obj) != "special":
                path = f"analysis.covariance.objects.{object_id}"
                raise ValueError(f"{path} requires ECI ONP special propagation, not an OGP ephemeris.")
    ogp_objects = [
        (object_id, obj)
        for object_id, obj in cfg.objects.items()
        if obj.enabled
        and str(getattr(obj, "kind", "satellite") or "satellite").strip().lower() == "satellite"
        and effective_propagation_method(obj) == "general"
    ]
    if any(
        general_backends[object_id] == "rust"
        for object_id, obj in ogp_objects
    ):
        try:
            from sim.rust_ogp_backend import _extension

            ogp_native = _extension()
        except RuntimeError as exc:
            raise ValueError(
                "objects.*.general.numeric_backend=rust requires a compatible Rust OGP wheel (oel_rust_ogp or oel_rust_orbit)."
            ) from exc
        if not hasattr(ogp_native, "OGPContext"):
            raise ValueError("objects.*.general.numeric_backend=rust requires an OGP-enabled oel_rust_orbit wheel.")
    if orbit_backend == "rust" and propagation_method != "general":
        path = "simulator.dynamics.orbit.numeric_backend=rust"
        if model not in {"two_body", "cr3bp"} or propagation_method != "special":
            raise ValueError(f"simulator.dynamics.orbit.model with {path} requires two-body ECI ONP or rotating CR3BP special propagation.")
        if integrator not in {"rk4", "rkf78", "adaptive", "dopri5"}:
            raise ValueError(f"simulator.dynamics.orbit.integrator with {path} supports only RK4, RKF78, and DOPRI5.")
        from importlib.util import find_spec

        if find_spec("oel_rust_orbit") is None:
            raise ValueError(f"{path} requires the oel_rust_orbit wheel in this Python environment.")
        if model == "cr3bp":
            import oel_rust_orbit

            if not hasattr(oel_rust_orbit, "cr3bp_propagate"):
                raise ValueError(f"{path} with model=cr3bp requires a CR3BP-enabled oel_rust_orbit wheel (0.6.0 or newer).")
    collisions = dict(getattr(cfg.simulator, "collisions", {}) or {})
    if collisions.get("enabled", False):
        active = {oid: obj for oid, obj in cfg.objects.items() if obj.enabled}
        radii = dict(collisions.get("radii_m", {}) or {})
        execution = dict(cfg.simulator.execution or {})
        attitude = dict((cfg.simulator.dynamics or {}).get("attitude", {}) or {})
        if len(active) != 2 or set(radii) != set(active) or any(
            obj.kind != "satellite" or obj.runtime_profile != "trajectory_only"
            for obj in active.values()
        ):
            raise ValueError("simulator.collisions requires exactly two enabled trajectory_only satellites with radii_m entries.")
        if (model != "two_body"
                or propagation_method != "special"
                or any(obj.propagation_method not in (None, "", "special") for obj in active.values())):
            raise ValueError("simulator.collisions requires Earth-centered ECI ONP propagation.")
        if bool(attitude.get("enabled", True)):
            raise ValueError("simulator.collisions requires attitude.enabled=false in this first slice.")
        if system_forces or any(obj.force_models for obj in active.values()):
            raise ValueError("simulator.collisions cannot be combined with system or object force plugins.")
        if execution.get("policy", "configured") in {"auto", "parallel"} or bool(
            dict(execution.get("object_parallelism", {}) or {}).get("enabled", False)
        ):
            raise ValueError("simulator.collisions requires serial object execution.")
        if any(
            (obj.bridge is not None and obj.bridge.enabled)
            or bool(dict(obj.reference_orbit or {}).get("enabled", False))
            or any(bool(dict(obj.specs.get(name, {}) or {}).get("enabled", False)) for name in ("thermal", "power"))
            for obj in active.values()
        ):
            raise ValueError("simulator.collisions does not support bridges, reference orbits, or spacecraft resources.")
    if system_forces:
        attitude = dict((cfg.simulator.dynamics or {}).get("attitude", {}) or {})
        execution = dict(getattr(cfg.simulator, "execution", {}) or {})
        active = {oid: obj for oid, obj in cfg.objects.items() if obj.enabled}
        if len(active) != 2 or any(
            obj.kind != "satellite" or obj.runtime_profile != "trajectory_only"
            for obj in active.values()
        ):
            raise ValueError("simulator.system_force_models requires exactly two trajectory_only satellites.")
        if (model != "two_body"
                or propagation_method != "special"
                or integrator != "rk4"
                or any(obj.propagation_method not in (None, "", "special") for obj in active.values())):
            raise ValueError("simulator.system_force_models requires two-body ECI ONP with RK4.")
        if cfg.simulator.initial_jd_utc is None:
            raise ValueError("simulator.system_force_models requires simulator.initial_jd_utc.")
        if bool(attitude.get("enabled", True)):
            raise ValueError("simulator.system_force_models requires attitude.enabled=false.")
        if execution.get("policy", "configured") in {"auto", "parallel"} or bool(
            dict(execution.get("object_parallelism", {}) or {}).get("enabled", False)
        ):
            raise ValueError("simulator.system_force_models requires serial object execution.")
        if any(obj.force_models for obj in active.values()):
            raise ValueError("simulator.system_force_models cannot be combined with object force_models in this first slice.")
        if any(
            (obj.bridge is not None and obj.bridge.enabled)
            or bool(dict(obj.reference_orbit or {}).get("enabled", False))
            for obj in active.values()
        ):
            raise ValueError("simulator.system_force_models does not yet support bridges or reference orbits.")
        if any(
            bool(dict(obj.specs.get(name, {}) or {}).get("enabled", False))
            for obj in active.values() for name in ("thermal", "power")
        ):
            raise ValueError("simulator.system_force_models does not yet support spacecraft resources.")
        perturbations = ("j2", "j3", "j4", "drag", "lift", "srp", "third_body_sun", "third_body_moon")
        if any(bool(orbit.get(name, False)) for name in perturbations) or any(
            bool(dict(orbit.get(name, {}) or {}).get("enabled", False))
            for name in ("spherical_harmonics", "schwarzschild", "earth_radiation", "ocean_tides", "solid_earth_tides")
        ):
            raise ValueError("simulator.system_force_models currently requires unperturbed two-body ONP.")
    reentry = dict((cfg.simulator.dynamics or {}).get("reentry", {}) or {})
    if propagation_method not in {"special", "general"}:
        raise ValueError("simulator.dynamics.orbit.propagation_method must be one of: special, general.")
    if integrator not in {"rk4", "rkf78", "dopri5", "adaptive"}:
        raise ValueError("simulator.dynamics.orbit.integrator must be one of: adaptive, dopri5, rk4, rkf78.")

    env = dict(cfg.simulator.environment or {})
    heating = cfg.simulator.dynamics.get("aerodynamic_heating", {})
    rocket = dynamics.get("rocket") or {}
    rocket_aero = rocket.get("aero")
    heating_members = None
    if "coefficient_table" in rocket or (isinstance(rocket_aero, dict) and "coefficient_table" in rocket_aero):
        raise ValueError("Declare the rocket coefficient_table under objects.<id>.specs.aero.")
    for oid, obj in cfg.objects.items():
        specs = dict(getattr(obj, "specs", {}) or {})
        thermal = dict(specs.get("thermal", {}) or {})
        aero = _as_dict(specs.get("aero"), f"objects.{oid}.specs.aero")
        if "coefficient_table" in specs:
            raise ValueError(f"{oid}: put coefficient_table under specs.aero.")
        if "coefficient_table" in aero:
            from sim.aero.tables import CoefficientTable

            CoefficientTable.from_spec(aero["coefficient_table"])
            if obj.kind == "rocket":
                _validate_rocket_table(oid, specs, aero, rocket)
            else:
                attitude = dynamics.get("attitude", {})
                if (obj.kind != "satellite" or effective_propagation_method(obj) != "special" or integrator != "rk4"
                        or not orbit.get("drag") or not attitude.get("enabled", True)
                        or attitude.get("disturbance_torques", {}).get("drag")
                        or _LEGACY_AERO_FIELDS.intersection(specs.keys() | aero.keys())):
                    raise ValueError(f"{oid} coefficient_table requires ONP RK4 drag and attitude with no duplicate aero loads.")
        coupling = dict(thermal.get("atmospheric_heating", {}) or {})
        if bool(coupling.get("enabled", False)):
            if not heating.get("enabled", False):
                raise ValueError(
                    f"{oid}.specs.thermal.atmospheric_heating requires "
                    "simulator.dynamics.aerodynamic_heating.enabled=true."
                )
            if heating_members is None:
                # Index normalized IDs once. Keep the original sequence below for
                # ordered diagnostics, and preserve direct calls with raw values.
                heating_members = heating.get("object_ids") or cfg.objects
                if type(heating_members) is list and all(type(key) is str for key in heating_members):
                    heating_members = set(heating_members)
            if oid not in heating_members:
                raise ValueError(
                    f"{oid}.specs.thermal.atmospheric_heating requires the object in "
                    "simulator.dynamics.aerodynamic_heating.object_ids."
                )
            if obj.kind == "rocket":
                rocket_aero = cfg.simulator.dynamics.get("rocket", {}).get("aero_model_enabled", True)
                if not rocket_aero and not orbit.get("drag", False):
                    raise ValueError(
                        f"{oid}.specs.thermal.atmospheric_heating requires rocket aero or orbit.drag=true "
                        "so the coupling consumes the propagated atmospheric trajectory."
                    )
            elif not orbit.get("drag", False):
                raise ValueError(
                    f"{oid}.specs.thermal.atmospheric_heating requires orbit.drag=true "
                    "so the coupling consumes the propagated atmospheric trajectory."
                )
    if heating.get("enabled"):
        enabled_objects = {oid: obj for oid, obj in cfg.objects.items() if obj.enabled}
        selected = heating.get("object_ids") or enabled_objects
        for oid in selected:
            obj = enabled_objects.get(oid)
            if obj is None:
                raise ValueError(f"aerodynamic_heating.object_ids references unknown or disabled object {oid!r}.")
            if obj.kind == "rocket":
                rocket_aero = cfg.simulator.dynamics.get("rocket", {}).get("aero_model_enabled", True)
                if not rocket_aero and not orbit.get("drag", False):
                    raise ValueError("Aerodynamic heating requires rocket aero or drag.")
            elif not orbit.get("drag", False) or effective_propagation_method(obj) == "general":
                raise ValueError("Spacecraft aerodynamic heating requires numerical propagation with orbit.drag=true.")
    if _parse_bool(reentry.get("enabled", False), "simulator.dynamics.reentry.enabled"):
        if not _parse_bool(orbit.get("drag", False), "simulator.dynamics.orbit.drag"):
            raise ValueError(
                "simulator.dynamics.reentry.enabled requires simulator.dynamics.orbit.drag=true "
                "so reported atmospheric loads and heating use a trajectory propagated with drag."
            )
        selected_ids = [oid.strip() for oid in reentry.get("object_ids", [])]
        if (
            "" in selected_ids
            or len(selected_ids) != len(set(selected_ids))
            or (len(selected_ids) > 1 and {"*", "all"}.intersection(selected_ids))
        ):
            raise ValueError("reentry.object_ids must be unique nonempty IDs or a single wildcard.")
        if not selected_ids or selected_ids[0] in {"*", "all"}:
            selected_ids = [oid for oid, obj in cfg.objects.items() if obj.enabled and obj.kind == "satellite"]
        for oid in selected_ids:
            obj = cfg.objects.get(oid)
            if obj is None or not obj.enabled:
                raise ValueError(f"reentry.object_ids references unknown or disabled object {oid!r}.")
            if obj.kind == "satellite" and effective_propagation_method(obj) == "general":
                raise ValueError(f"reentry requires ONP drag for satellite {oid!r}.")
        reentry_atmosphere = str(reentry.get("atmosphere_model", "") or "").strip().lower().replace("-", "_")
        environment_atmosphere = str(env.get("atmosphere_model", "") or "").strip().lower().replace("-", "_")
        atmosphere_aliases = {
            "msis_86": "msis86",
            "jacchia_70": "jacchia70",
            "hp": "harris_priester",
            "hpop_harris_priester": "harris_priester",
            "hpop_msis86": "msis86",
            "hpop_jacchia70": "jacchia70",
        }
        reentry_atmosphere = atmosphere_aliases.get(reentry_atmosphere, reentry_atmosphere)
        environment_atmosphere = atmosphere_aliases.get(environment_atmosphere, environment_atmosphere)
        if (
            env.get("density_kg_m3") is None
            and reentry_atmosphere
            and environment_atmosphere
            and reentry_atmosphere != environment_atmosphere
        ):
            raise ValueError(
                "simulator.dynamics.reentry.atmosphere_model must match "
                "simulator.environment.atmosphere_model. Configure the shared atmospheric model under "
                "simulator.environment; the reentry field is a compatibility alias only."
            )
    if _parse_bool(orbit.get("drag", False), "simulator.dynamics.orbit.drag") or _parse_bool(
        orbit.get("lift", False), "simulator.dynamics.orbit.lift"
    ):
        if env.get("atmosphere_model") in (None, "") and env.get("density_kg_m3") is None:
            raise ValueError(
                "simulator.dynamics.orbit drag/lift requires simulator.environment.atmosphere_model "
                "or density_kg_m3; atmosphere selection is explicit."
            )
    ephemeris_mode = env.get("ephemeris_mode")
    if ephemeris_mode not in (None, ""):
        mode = str(ephemeris_mode).strip().lower()
        if mode not in {
            "analytic_enhanced",
            "enhanced",
            "analytic_simple",
            "simple",
            "de440",
            "hpop_de440",
            "de440_hpop",
            "spice",
            "spiceypy",
        }:
            raise ValueError(
                "simulator.environment.ephemeris_mode must be one of: analytic_enhanced, analytic_simple, "
                "de440, hpop_de440, de440_hpop, spice, spiceypy."
            )

    for oid, obj in cfg.objects.items():
        if any(dict(obj.specs.get(name, {}) or {}).get("enabled", False) for name in ("thermal", "power")):
            propagation = obj.propagation_method or orbit.get("propagation_method", "special")
            if model != "two_body" or propagation == "general":
                raise ValueError(f"objects.{oid}: spacecraft resources require Earth-centered ONP dynamics")
    if model not in {"two_body", "cr3bp"}:
        raise ValueError("simulator.dynamics.orbit.model must be one of: cr3bp, two_body.")
    for oid, obj in cfg.objects.items():
        if obj.enabled and model != "cr3bp" and ("cr3bp_rotating" in obj.initial_state or "cr3bp_halo" in obj.initial_state):
            raise ValueError(
                f"objects.{oid}.initial_state uses a rotating state and requires simulator.dynamics.orbit.model=cr3bp."
            )
        if obj.enabled and model != "cr3bp" and "relative_to_target_ric" in obj.initial_state:
            # Lunar RIC initialization subtracts the fixed rotating CR3BP
            # Moon state. That origin cannot be subtracted from ECI states.
            ric = obj.initial_state["relative_to_target_ric"]
            origin = str(ric.get("reference_frame", ric.get("origin", "target"))).strip().lower()
            if origin.replace("-", "_") in {"moon", "moon_ric", "lunar", "lunar_ric"}:
                raise ValueError(
                    f"objects.{oid}.initial_state.relative_to_target_ric uses a lunar origin "
                    "and requires simulator.dynamics.orbit.model=cr3bp."
                )
        if not obj.enabled or not obj.force_models:
            continue
        path = f"objects.{oid}.force_models"
        if obj.kind != "satellite" or model != "two_body" or (obj.propagation_method or propagation_method) != "special":
            raise ValueError(f"{path} requires ECI ONP special propagation for a satellite.")
        if cfg.simulator.initial_jd_utc is None:
            raise ValueError(f"{path} requires simulator.initial_jd_utc.")
    if bool(dict(orbit.get("schwarzschild", {}) or {}).get("enabled", False)):
        if model != "two_body" or propagation_method != "special":
            raise ValueError("schwarzschild requires Earth-centered special ONP propagation.")
        for oid, obj in cfg.objects.items():
            if obj.enabled and (obj.propagation_method or propagation_method) == "general":
                raise ValueError(f"objects.{oid}: schwarzschild cannot be applied to general OGP propagation.")
    radiation = dict(orbit.get("earth_radiation", {}) or {})
    if radiation.get("enabled", False):
        if model != "two_body" or propagation_method != "special":
            raise ValueError("earth_radiation requires Earth-centered special ONP propagation.")
        if cfg.simulator.initial_jd_utc is None:
            raise ValueError("earth_radiation requires simulator.initial_jd_utc.")
        if not env.get("ephemeris_mode"):
            raise ValueError("earth_radiation requires an explicit environment.ephemeris_mode.")
        for oid, obj in cfg.objects.items():
            if obj.enabled and (obj.propagation_method or propagation_method) == "general":
                raise ValueError(f"objects.{oid}: earth_radiation cannot be applied to general OGP propagation.")
    tides = dict(orbit.get("ocean_tides", {}) or {})
    if tides.get("enabled", False):
        if model != "two_body" or propagation_method != "special":
            raise ValueError("ocean_tides requires Earth-centered special ONP propagation.")
        for oid, obj in cfg.objects.items():
            if obj.enabled and (obj.propagation_method or propagation_method) == "general":
                raise ValueError(f"objects.{oid}: ocean_tides cannot be applied to general OGP propagation.")
        from sim.dynamics.orbit.frames import frame_context_from_mapping
        frame = frame_context_from_mapping(dict(cfg.simulator.frames), jd_utc_start=cfg.simulator.initial_jd_utc)
        if frame.jd_utc_start is None or not frame.eop_rotation_available:
            raise ValueError("ocean_tides requires an absolute epoch and EOP-backed simulator.frames.")
        if not frame.eop_path and any(getattr(frame, k) is None for k in ("dut1_s", "dat_s", "xp_arcsec", "yp_arcsec")):
            raise ValueError("ocean_tides requires EOP data or explicit dut1_s, dat_s, xp_arcsec, yp_arcsec.")
    tides = dict(orbit.get("solid_earth_tides", {}) or {})
    if tides.get("enabled", False):
        if model != "two_body" or propagation_method != "special":
            raise ValueError("solid_earth_tides requires Earth-centered special ONP propagation.")
        for oid, obj in cfg.objects.items():
            if obj.enabled and (obj.propagation_method or propagation_method) == "general":
                raise ValueError(f"objects.{oid}: solid_earth_tides cannot be applied to general OGP propagation.")
        from sim.dynamics.orbit.frames import frame_context_from_mapping
        frame = frame_context_from_mapping(dict(cfg.simulator.frames), jd_utc_start=cfg.simulator.initial_jd_utc)
        if frame.jd_utc_start is None or not frame.eop_rotation_available:
            raise ValueError("solid_earth_tides requires an absolute epoch and EOP-backed simulator.frames.")
        if not frame.eop_path and any(getattr(frame, k) is None for k in ("dut1_s", "dat_s", "xp_arcsec", "yp_arcsec")):
            raise ValueError("solid_earth_tides requires EOP data or explicit dut1_s, dat_s, xp_arcsec, yp_arcsec.")
        if not env.get("ephemeris_mode"):
            raise ValueError("solid_earth_tides requires an explicit environment.ephemeris_mode.")
    if model == "cr3bp":
        unsupported = []
        for key in ("j2", "j3", "j4", "drag", "srp", "third_body_sun", "third_body_moon", "lift"):
            if _parse_bool(orbit.get(key, False), f"simulator.dynamics.orbit.{key}"):
                unsupported.append(key)
        if (orbit.get("spherical_harmonics") or {}).get("enabled", False):
            unsupported.append("spherical_harmonics")
        if unsupported:
            raise ValueError(
                "simulator.dynamics.orbit.model=cr3bp does not support two-body perturbation flags: "
                + ", ".join(sorted(unsupported))
                + "."
            )

        from sim.dynamics.orbit.cr3bp import cr3bp_system

        cr3bp_system(str(orbit.get("cr3bp_system") or "earth_moon"))
        # These forms synthesize Earth-centered inertial states. No
        # alignment to the ideal rotating model is defined at this boundary.
        earth_forms = {"coes", "tle", "ogp_mean_elements", "default_circular_earth", "source"}
        for oid, obj in cfg.objects.items():
            if not obj.enabled or obj.kind != "satellite" or effective_propagation_method(obj) != "special":
                continue
            incompatible = earth_forms.intersection(obj.initial_state)
            if incompatible:
                raise ValueError(
                    f"objects.{oid}.initial_state.{sorted(incompatible)[0]} is Earth-centered and cannot "
                    "initialize model=cr3bp. Use cr3bp_rotating or cr3bp_halo."
                )

    sh = dict(orbit.get("spherical_harmonics", {}) or {})
    if _parse_bool(sh.get("enabled", False), "simulator.dynamics.orbit.spherical_harmonics.enabled"):
        degree = int(sh.get("degree", 0) or 0)
        source = str(sh.get("source", sh.get("model", "")) or "").strip().lower()
        terms = list(sh.get("terms", []) or [])
        has_terms = bool(terms)
        has_path = sh.get("coeff_path") not in (None, "") or sh.get("source_path") not in (None, "")
        if has_terms and (has_path or source):
            raise ValueError(
                "simulator.dynamics.orbit.spherical_harmonics must use either inline terms or a coefficient source, "
                "not both."
            )
        if not has_terms and degree < 2:
            raise ValueError(
                "File-backed simulator.dynamics.orbit.spherical_harmonics requires degree >= 2; "
                "inline terms infer degree and order when omitted."
            )
        supported_sources = {"hpop", "hpop_ggm03", "ggm03", "icgem", "gfc", "egm96"}
        if source and source not in supported_sources:
            choices = ", ".join(sorted(supported_sources))
            raise ValueError(
                f"simulator.dynamics.orbit.spherical_harmonics.source must be one of: {choices}."
            )
        if not has_terms and not source and not has_path:
            raise ValueError(
                "simulator.dynamics.orbit.spherical_harmonics.enabled requires inline terms or a supported "
                "coefficient source/path; degree and order alone do not define a gravity field."
            )
        if source in {"icgem", "gfc"} and not has_path:
            raise ValueError(
                "ICGEM spherical harmonics require spherical_harmonics.coeff_path or source_path."
            )
def _validate_object_references(cfg: SimulationScenarioConfig) -> None:
    objects = dict(cfg.objects or {})
    if not objects:
        objects = {
            "rocket": cfg.rocket,
            "chaser": cfg.chaser,
            "target": cfg.target,
        }
    delivery = cfg.analysis.orbital_delivery
    if delivery.get("enabled"):
        if cfg.simulator.central_body != "earth":
            raise ValueError("analysis.orbital_delivery requires central_body=earth.")
        for field in ("deployed_object_id", "reference_object_id"):
            oid = delivery[field]
            if oid and (oid not in objects or not objects[oid].enabled):
                raise ValueError(f"analysis.orbital_delivery.{field} references unknown or disabled object {oid!r}.")
    relative_forms = {
        "relative_to_target_ric",
        "relative_ric_rect",
        "relative_ric_curv",
        "relative_to_target_cislunar",
        "relative_cislunar",
    }
    # The virtual orbit shares the same key space as physical objects in
    # world truth, decision inputs, knowledge and interactive snapshots.
    if "target_reference" in objects and objects["target_reference"].enabled and any(
        section.enabled and (section.reference_orbit or {}).get("enabled", False)
        for section in objects.values()
    ):
        raise ValueError(
            "objects.target_reference conflicts with the virtual target_reference created by reference_orbit.enabled."
        )
    enabled_rockets = {
        object_id
        for object_id, section in objects.items()
        if bool(getattr(section, "enabled", False)) and str(getattr(section, "kind", "")).strip().lower() == "rocket"
    }
    termination = cfg.simulator.termination
    policies = dict(termination.get("by_object", {}) or {})
    for object_id, section in objects.items():
        specs = getattr(section, "specs", {}) or {}
        if "landing_gear" not in specs:
            if section.enabled and section.kind == "rocket" and section.flight_software is not None:
                raise ValueError(
                    f"objects.{object_id}.flight_software requires a satellite. "
                    "Use rocket guidance or mission execution for rocket commands."
                )
            continue
        from sim.rocket.landing_gear import LandingGear

        path = f"objects.{object_id}.specs.landing_gear"
        if str(getattr(section, "kind", "")).strip().lower() != "rocket":
            raise ValueError(f"{path} requires a rocket object.")
        try:
            LandingGear.from_mapping(specs["landing_gear"])
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if not bool(section.enabled):
            continue
        if getattr(section, "flight_software", None) is not None:
            raise ValueError(f"{path} uses rocket mission execution or guidance for commands.")
        policy = policies.get(object_id, {}).get("touchdown")
        if policy is None or policy.get("contact_height_m", 0.0) != 0.0:
            raise ValueError(f"{path} requires a touchdown policy with zero contact_height_m.")
        rocket_dynamics = cfg.simulator.dynamics.get("rocket", {}) or {}
        if str(rocket_dynamics.get("attitude_mode", "dynamic")).strip().lower() != "dynamic":
            raise ValueError(f"{path} requires dynamic rocket attitude.")
    for object_id, policy in policies.items():
        if "touchdown" not in policy:
            continue
        path = f"simulator.termination.by_object.{object_id}.touchdown"
        if object_id not in enabled_rockets:
            raise ValueError(f"{path} requires a named, enabled rocket object.")
        impact_enabled = termination.get("earth_impact_enabled", True)
        for key in ("*", "all", object_id):
            override = termination.get("by_object", {}).get(key, {})
            impact_enabled = override.get("earth_impact_enabled", impact_enabled)
        if not impact_enabled:
            raise ValueError(f"{path} requires earth_impact_enabled.")
        orbit = dict(cfg.simulator.dynamics.get("orbit", {}) or {})
        if orbit.get("model", "two_body") != "two_body":
            raise ValueError(f"{path} requires Earth-centered two_body dynamics.")
    # Relative initialization and virtual reference orbits consume truth
    # coordinates directly. Rockets and OGP supply ECI even under CR3BP.
    incompatible_references: set[str] = set()
    orbit = cfg.simulator.dynamics.get("orbit", {}) or {}
    if str(orbit.get("model", "")).strip().lower() == "cr3bp":
        default_method = str(orbit.get("propagation_method") or "special").strip().lower()
        incompatible_references = enabled_rockets.union(
            oid for oid, obj in objects.items()
            if obj.enabled and (obj.propagation_method or default_method) == "general"
        )
    relative_dependencies: dict[str, str] = {}
    for object_id, section in objects.items():
        initial_state = dict(getattr(section, "initial_state", {}) or {})
        if section.reference_orbit.get("enabled", False) and (
            section.kind != "satellite" or "source" in initial_state
        ):
            raise ValueError(
                f"objects.{object_id}.reference_orbit.enabled requires a satellite initialized at scenario start."
            )
        if section.reference_orbit.get("enabled", False) and object_id in incompatible_references:
            raise ValueError(
                f"objects.{object_id}.reference_orbit cannot initialize model=cr3bp from Earth-centered OGP truth."
            )
        if initial_state.get("source") in {"rocket_deployment", "rocket_insertion"} and not enabled_rockets:
            raise ValueError(
                f"objects.{object_id}.initial_state.source requires at least one enabled rocket object."
            )
        reference_id = str(initial_state.get("relative_to", "") or "").strip()
        selected_forms = relative_forms.intersection(initial_state)
        if not reference_id and selected_forms:
            target_defaulted = (
                bool(selected_forms.intersection({"relative_to_target_ric", "relative_to_target_cislunar"}))
                or str(object_id) == "chaser"
            )
            if target_defaulted and "target" in objects:
                reference_id = "target"
            else:
                path = f"objects.{object_id}.initial_state.relative_to"
                raise ValueError(f"{path} is required for relative initial-state form '{sorted(selected_forms)[0]}'.")
        if not reference_id:
            continue
        path = f"objects.{object_id}.initial_state.relative_to"
        if reference_id == str(object_id):
            raise ValueError(f"{path} cannot reference the same object.")
        reference = objects.get(reference_id)
        if reference is None:
            raise ValueError(f"{path} references unknown object '{reference_id}'.")
        if not bool(getattr(reference, "enabled", False)):
            raise ValueError(f"{path} references disabled object '{reference_id}'.")
        if selected_forms:
            reference_state = dict(getattr(reference, "initial_state", {}) or {})
            if reference_state.get("source") == "rocket_insertion" or (
                reference_state.get("source") == "rocket_deployment" and reference_state.get("deploy_time_s") != 0.0
            ):
                raise ValueError(f"{path} references object '{reference_id}' before deployment at the initial epoch.")
            if section.enabled and reference_id in incompatible_references:
                raise ValueError(
                    f"{path} references Earth-centered object '{reference_id}' and cannot initialize model=cr3bp."
                )
            relative_dependencies[str(object_id)] = reference_id

    visited: set[str] = set()
    for object_id in sorted(relative_dependencies):
        if object_id in visited:
            continue
        # Each relative state has one reference. Walk its chain without
        # consuming a Python stack frame for every dependent object.
        chain = [object_id]
        visiting: set[str] = set()
        while object_id in relative_dependencies and object_id not in visited:
            if object_id in visiting:
                start = chain.index(object_id)
                cycle = chain[start:] + [object_id]
                raise ValueError("Relative initial-state reference cycle: " + " -> ".join(cycle))
            visiting.add(object_id)
            object_id = relative_dependencies[object_id]
            chain.append(object_id)
        visited.update(visiting)
