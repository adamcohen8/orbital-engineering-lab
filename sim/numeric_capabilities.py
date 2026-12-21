"""Machine-readable contracts for optional native numerical capabilities.

The Python side owns workflow policy and fallback decisions.  This module is a
small, dependency-free discovery layer that can be imported by the bootstrap
doctor before NumPy, SciPy, or the simulation runtime is available.

The native extension has historically exposed symbols incrementally.  Callers
should ask for a capability contract instead of guessing from a package
version or attempting a kernel and catching an arbitrary exception halfway
through an analysis.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from sim.project_version import distribution_version_matches

NATIVE_CAPABILITY_MANIFEST_SCHEMA = "oel.native_capability_manifest.v1"
NATIVE_DISTRIBUTION = "oel-rust-orbit"
NATIVE_MODULE = "oel_rust_orbit"
NATIVE_SYMBOL_CONTRACT_VERSION = "oel.numeric.symbol_presence.v1"
# This is the public-core compatibility floor for the native wheel in this
# release line.  Individual contracts may require a newer wheel when a symbol
# was added later; a generic symbol request never claims support below this
# floor.
NATIVE_COMPATIBILITY_FLOOR = "0.18.7"


class NumericCapabilityError(RuntimeError):
    """Raised when a requested native capability is unavailable or incompatible."""


@dataclass(frozen=True)
class NumericCapability:
    """One versioned native capability contract.

    ``symbols`` are dotted attributes on the native module.  ``minimum_version``
    is intentionally kept as a string in the manifest so the document remains
    usable by hosts that do not have Python packaging helpers installed.
    ``fallback`` describes the supported policy when this capability is absent.
    It does not authorize a caller to silently change a requested backend.
    """

    capability_id: str
    contract_version: str
    family: str
    symbols: tuple[str, ...]
    minimum_version: str
    model: str
    reference: str
    tolerance: Mapping[str, Any]
    fallback: str
    owner: str
    tests: tuple[str, ...]
    qualification: str


@dataclass(frozen=True)
class NativeSurface:
    """Inventory entry for a native wrapper without a parity contract yet."""

    surface_id: str
    symbols: tuple[str, ...]
    owner: str
    tests: tuple[str, ...]
    fallback: str
    limit: str


# The extension contains more kernels than the currently qualified capability
# contracts above.  Keep their real wrapper requirements discoverable without
# turning symbol presence into a numerical-accuracy claim.  This inventory is
# deliberately conservative: each entry is ABI/version presence only until a
# focused parity contract supplies an owner-specific tolerance.
_SURFACES: tuple[NativeSurface, ...] = (
    NativeSurface(
        "onp.force_plan",
        (
            "rk4_zonal_step_eci", "rkf78_zonal_step_eci", "rk4_force_plan_eci",
            "rkf78_force_plan_eci", "dopri5_force_plan_eci", "rk4_callback_eci",
            "adaptive_callback_eci", "rk4_pair_callback_eci", "rk4_coupled_callback",
        ),
        "sim/rust_orbit_backend.py",
        ("sim/tests/test_rust_orbit_backend.py",),
        "wrapper-specific Python force/callback path",
        "No shared tolerance or qualification claim; inspect the owning force-plan test.",
    ),
    NativeSurface(
        "environment.models",
        (
            "ONPEnvironmentContext", "ONPForceContext", "ONPStageContext",
            "ONP_PRECISION_FORCE_PLAN_VERSION", "ONP_IAU76_80_SIDEREAL_VERSION",
            "environment_rotation_batch", "environment_simple_relative_velocity",
            "environment_state_batch", "environment_geodetic_batch",
            "environment_exponential_density", "environment_radial_exponential_density",
            "environment_radial_exponential_density_batch", "environment_simple_batch",
            "environment_jb_lower_atmosphere", "environment_jb_upper_atmosphere",
            "environment_de440_chebyshev_batch", "environment_nrlmsise00_density",
            "environment_nrlmsise00_low_altitude_density", "perturbation_zonal_acceleration",
            "perturbation_third_body", "perturbation_srp", "perturbation_schwarzschild",
            "perturbation_schwarzschild_prepared", "perturbation_tidal_acceleration",
            "perturbation_earth_radiation", "perturbation_earth_radiation_batch",
            "perturbation_force_bundle_batch", "perturbation_solid_tides", "OceanTidesContext",
        ),
        "sim/rust_environment_backend.py",
        ("sim/tests/test_rust_environment_backend.py", "sim/tests/test_rust_environment_packed_batches.py"),
        "wrapper-specific Python model path",
        "Presence does not qualify atmosphere, ephemeris, force-plan, or EOP domains.",
    ),
    NativeSurface(
        "ogp.history",
        ("OGPContext", "OGPObservationBatch", "ogp_propagate_batch_bytes", "ogp_propagate_batch_parallel_bytes"),
        "sim/rust_ogp_backend.py",
        ("sim/tests/test_rust_ogp_backend.py", "sim/tests/test_rust_ogp_parallel.py"),
        "documented OGP scalar/batch fallback",
        "Parallel worker and ONP/OGP entitlement policy remain outside symbol discovery.",
    ),
    NativeSurface(
        "targeting.solvers",
        (
            "targeting_first_apsis_bytes", "targeting_two_body_coast_bytes", "targeting_rollouts_bytes",
            "targeting_zonal_rollouts_bytes", "orbit_zonal_history_bytes", "targeting_lambert",
            "targeting_lambert_batch", "targeting_lambert_packed", "targeting_lambert_batch_packed",
            "targeting_finite_difference_jacobian", "targeting_scaled_residual_norms",
            "targeting_scaled_residual_norms_packed",
        ),
        "sim/rust_targeting_backend.py",
        ("sim/tests/test_rust_workflow_batches.py", "sim/tests/test_rust_control_targeting.py"),
        "wrapper-specific Python targeting policy",
        "Solver convergence, event semantics, and force envelopes are not implied by symbols.",
    ),
    NativeSurface(
        "mission_and_tasking.search",
        ("mission_schedule_search", "coverage_tasking_exact_search"),
        "sim/rust_mission_schedule_backend.py / sim/rust_coverage_backend.py",
        ("sim/tests/test_mission_scheduling.py", "sim/tests/test_rust_coverage_backend.py"),
        "bounded Python exact-search fallback",
        "Opportunity generation, resource policy, and operational-scale optimality stay Python-owned.",
    ),
    NativeSurface(
        "conjunction.probability",
        ("ConjunctionHistoryContext", "conjunction_hermite_batch", "conjunction_probability_integrand_capsule"),
        "sim/rust_conjunction_backend.py / sim/rust_conjunction_probability_backend.py",
        ("sim/tests/test_rust_conjunction_geometry.py", "sim/tests/test_rust_design_probability_trajectory.py"),
        "Python geometry and probability fallback",
        "The geometry entry is currently symbol-presence-only because exact parity tests fail on 0.18.5.",
    ),
    NativeSurface(
        "estimation.batches",
        (
            "SLRObservationContext", "iod_two_body_states_bytes", "estimation_ekf_update",
            "estimation_ekf_update_bytes", "estimation_ekf_update_innovation_bytes",
            "estimation_ukf_sigma_points", "estimation_ukf_sigma_points_bytes",
            "estimation_ukf_recombine", "estimation_ukf_recombine_bytes",
            "estimation_two_body_predict_and_jacobian_bytes", "estimation_jacobian_from_perturbed",
            "estimation_jacobian_from_perturbed_bytes", "estimation_whiten_residual_blocks",
            "estimation_whiten_residual_blocks_bytes", "measurement_whiten_rows",
            "measurement_whiten_rows_bytes", "measurement_whiten_variable_rows",
            "measurement_whiten_variable_rows_bytes", "measurement_ground_station_batch",
            "measurement_ground_station_batch_bytes", "measurement_optical_radec_batch",
            "measurement_optical_radec_batch_bytes", "measurement_range_batch",
            "measurement_range_batch_bytes",
        ),
        "sim/rust_estimation_backend.py / sim/rust_onp_od_backend.py",
        ("sim/tests/test_rust_estimation.py", "sim/tests/test_rust_od_numeric_bytes.py"),
        "Python filter, solver, and evidence fallback",
        "Only individual tests establish numerical tolerances; this inventory does not combine them.",
    ),
    NativeSurface(
        "relative_and_covariance",
        (
            "relative_chief_propagate_bytes", "relative_hcw_stm", "relative_hcw_stm_bytes",
            "relative_ss_j2_stm", "relative_ss_j2_stm_bytes", "relative_th_propagate",
            "relative_th_finite_difference", "relative_th_variational", "relative_th_variational_bytes",
            "relative_ya_propagate", "relative_ya_propagate_bytes", "relative_ya_stm",
            "relative_eci_to_ric_batch", "relative_eci_to_ric_batch_bytes", "relative_ric_to_eci_batch",
            "relative_ric_to_eci_batch_bytes", "covariance_finite_difference_stm",
            "covariance_finite_difference_stm_batch", "covariance_finite_difference_stm_batch_bytes",
            "covariance_propagate_history", "covariance_propagate_history_bytes",
            "covariance_orbit_trials_bytes", "covariance_small_object_collision_probability",
            "orbit_trial_batch_bytes",
        ),
        "sim/rust_relative_backend.py",
        ("sim/tests/test_rust_relative_backend.py", "sim/tests/test_rust_integrated_relative_od.py"),
        "Python relative-OD and covariance policy fallback",
        "Model selection, optimizer policy, and acceptance gates are not native symbol contracts.",
    ),
    NativeSurface(
        "tracking.measurements",
        (
            "tracking_measurement", "tracking_measurement_and_jacobian", "tracking_measurement_and_jacobian_bytes",
            "tracking_measurement_batch", "tracking_measurement_batch_bytes",
            "tracking_measurement_and_jacobian_batch", "tracking_measurement_and_jacobian_batch_bytes",
        ),
        "sim/rust_tracking_backend.py",
        ("sim/tests/test_rust_tracking_backend.py",),
        "Python measurement and estimator fallback",
        "Measurement-model applicability and estimator policy remain Python-owned.",
    ),
    NativeSurface(
        "coverage_and_links",
        (
            "coverage_access_batch", "coverage_aggregate_multiplicity", "coverage_aggregate_multiplicity_bytes",
            "coverage_communications_geometry_tile_bytes", "coverage_intersect_rays_wgs84",
            "coverage_intersect_rays_wgs84_bytes", "coverage_refine_transitions", "coverage_rich_cell_reasons_bytes",
            "coverage_rich_cell_reasons_tile_bytes", "coverage_sampled_windows", "coverage_summarize_mask",
            "coverage_summarize_mask_bytes", "coverage_surface_targets_ecef", "coverage_surface_targets_ecef_bytes",
            "coverage_surface_targets_tile_bytes", "link_earth_occulted", "link_earth_occulted_bytes",
            "link_endpoint_kinematics", "link_endpoint_kinematics_bytes", "link_free_space_ledger",
            "link_free_space_ledger_bytes", "link_p618_total_attenuation", "link_p838_rain_specific",
            "link_p840_cloud_attenuation", "link_terminal_pattern", "P676Context",
        ),
        "sim/rust_coverage_backend.py",
        ("sim/tests/test_rust_coverage_backend.py",),
        "Python coverage/link policy and artifact fallback",
        "Geometry parity and RF applicability are covered by separate focused tests, not this inventory.",
    ),
    NativeSurface(
        "attitude_and_control",
        (
            "AttitudeActuationContext", "ActuatorIntervalContext", "AttitudeEKFContext",
            "BuiltinDisturbanceContext", "attitude_builtin_disturbance_torque",
            "attitude_propagate_builtin_disturbances", "attitude_propagate_disturbances_packed",
            "attitude_propagate_exponential_map", "attitude_rigid_body_derivatives", "attitude_step_packed",
            "control_mat_vec", "control_mat_vec_clip", "control_mat_vec_packed", "control_mpc_packed",
            "control_mpc_rollout_cost_gradient", "control_project_sequence", "control_reaction_wheel_step_packed",
            "control_relative_mpc_cost_batch_packed", "RCSGeometryContext", "optical_pointing",
            "optical_gimbal_vector",
        ),
        "sim/rust_attitude_backend.py / sim/rust_control_backend.py",
        ("sim/tests/test_rust_attitude_backend.py", "sim/tests/test_rust_control_targeting.py"),
        "Python attitude/control policy fallback",
        "Controller, estimator, and actuator qualification remain owner-specific.",
    ),
    NativeSurface(
        "vehicle_and_resources",
        (
            "MechanicalContext", "spacecraft_facet_projected_batch", "spacecraft_facet_projected_batch_bytes",
            "spacecraft_silhouette_batch", "spacecraft_silhouette_batch_bytes", "resource_earth_radiation",
            "resource_earth_radiation_bytes", "resource_advance", "resource_advance_isotropic",
            "rocket_aero_loads", "rocket_aero_state", "rocket_propellant_step", "rocket_stage_engine_perf",
            "reentry_metrics", "collision_chord_geometry", "collision_elastic_impact",
            "collision_linear_contact_fraction",
        ),
        "sim/rust_spacecraft_backend.py / sim/rust_vehicle_backend.py",
        ("sim/tests/test_rust_spacecraft_backend.py", "sim/tests/test_rust_vehicle_backend.py"),
        "Python resource/vehicle fallback",
        "Thermal, mass, atmospheric, and collision assumptions remain outside symbol presence.",
    ),
    NativeSurface(
        "cr3bp",
        (
            "cr3bp_derivative", "cr3bp_jacobian", "cr3bp_propagate", "cr3bp_propagate_stm",
            "cr3bp_propagate_stm_buffer", "cr3bp_sampled_history_bytes",
        ),
        "sim/rust_orbit_backend.py",
        ("sim/tests/test_rust_cr3bp_backend.py",),
        "Python CR3BP integrator fallback",
        "Rotating-frame model and halo-seed scope remain documented model limits.",
    ),
    NativeSurface(
        "scale_and_campaign",
        (
            "scale_closest_sampled_approach", "scale_closest_sampled_approach_bytes", "scale_relative_metrics",
            "scale_relative_metrics_bytes", "screen_sampled_pairs", "screen_sampled_pairs_bytes",
            "campaign_aggregate_metric", "campaign_aggregate_metric_bytes", "campaign_pso_propose",
            "campaign_pso_propose_buffers", "campaign_pso_propose_bytes", "campaign_pso_update",
            "campaign_pso_update_bytes",
        ),
        "sim/rust_scale_backend.py",
        ("sim/tests/test_rust_scale_integration.py", "sim/tests/test_rust_scale_screening.py"),
        "Python screening/campaign fallback",
        "Campaign sizing, Monte Carlo policy, and optimization acceptance remain Python-owned.",
    ),
)


_CAPABILITIES: tuple[NumericCapability, ...] = (
    NumericCapability(
        "onp.core",
        "oel.numeric.onp.core.v1",
        "orbit",
        ("rk4_step_eci", "propagate_history_eci"),
        NATIVE_COMPATIBILITY_FLOOR,
        "ONP two-body and force-plan numerical propagation",
        "docs/models/orbit-dynamics.md",
        {"tested_state_atol_km": [1.0e-11, 1.0e-9],
         "source": "sim/tests/test_rust_orbit_backend.py"},
        "python",
        "sim/rust_orbit_backend.py",
        ("sim/tests/test_rust_orbit_backend.py",),
        "parity_tested",
    ),
    NumericCapability(
        "mission_scheduling.exact_search",
        "oel.numeric.mission_scheduling.v1",
        "mission_scheduling",
        ("mission_schedule_search",),
        NATIVE_COMPATIBILITY_FLOOR,
        "bounded exact subset search with deterministic tie-breaking",
        "sim/analysis/mission_scheduling.py",
        {"comparison": "semantic_sha256 equality", "source": "sim/tests/test_mission_scheduling.py"},
        "python",
        "sim/analysis/mission_scheduling.py",
        ("sim/tests/test_mission_scheduling.py", "sim/tests/test_rust_workflow_batches.py"),
        "parity_tested",
    ),
    NumericCapability(
        "conjunction.geometry",
        "oel.numeric.conjunction.geometry.v1",
        "conjunction",
        ("ConjunctionHistoryContext", "conjunction_hermite_batch"),
        NATIVE_COMPATIBILITY_FLOOR,
        "batched Hermite closest-approach interpolation",
        "sim/analysis/conjunction_geometry.py",
        {"comparison": "array equality",
         "source": "sim/tests/test_rust_conjunction_geometry.py"},
        "python",
        "sim/analysis/conjunction_geometry.py",
        ("sim/tests/test_rust_conjunction_geometry.py",),
        "parity_tested",
    ),
    NumericCapability(
        "targeting.rollouts",
        "oel.numeric.targeting.rollouts.v1",
        "targeting",
        ("targeting_rollouts_bytes",),
        NATIVE_COMPATIBILITY_FLOOR,
        "bounded fixed-duration trajectory rollouts",
        "sim/analysis/trajectory_targeting.py",
        {"tested_state_atol_km": [1.0e-10, 2.0e-9], "source": "sim/tests/test_rust_workflow_batches.py"},
        "python",
        "sim/analysis/trajectory_targeting.py",
        ("sim/tests/test_rust_workflow_batches.py",),
        "parity_tested",
    ),
    NumericCapability(
        "environment.context",
        "oel.numeric.environment.context.v1",
        "environment",
        ("ONPEnvironmentContext", "ONP_IAU76_80_SIDEREAL_VERSION"),
        NATIVE_COMPATIBILITY_FLOOR,
        "prepared frame and ephemeris environment context",
        "sim/rust_environment_backend.py",
        {"rotation_atol": 3.0e-14, "state_atol": 2.0e-13,
         "source": "sim/tests/test_rust_environment_backend.py"},
        "python",
        "sim/rust_environment_backend.py",
        ("sim/tests/test_rust_environment_backend.py",),
        "parity_tested",
    ),
)

CAPABILITIES: Mapping[str, NumericCapability] = {
    item.capability_id: item for item in _CAPABILITIES
}


def _version_at_least(actual: str | None, minimum: str) -> bool:
    return distribution_version_matches(actual, minimum=minimum)


def _lookup(module: Any, dotted: str) -> Any:
    value = module
    for part in dotted.split("."):
        value = getattr(value, part, None)
        if value is None:
            return None
    return value


def _native_module_and_version(module: Any | None = None) -> tuple[Any | None, str | None, str | None]:
    """Load the native module once and return ``(module, version, error)``."""

    imported = module
    import_error: str | None = None
    if imported is None:
        try:
            imported = importlib.import_module(NATIVE_MODULE)
        except Exception as exc:  # native loaders fail with host-specific errors
            imported = None
            import_error = f"{type(exc).__name__}: {exc}"
    version: str | None = None
    if imported is not None:
        value = getattr(imported, "__version__", None)
        version = str(value) if value is not None else None
    if version is None:
        try:
            version = importlib.metadata.version(NATIVE_DISTRIBUTION)
        except importlib.metadata.PackageNotFoundError:
            version = None
    return imported, version, import_error


def _spec_document(spec: NumericCapability) -> dict[str, Any]:
    result = asdict(spec)
    result["symbols"] = list(spec.symbols)
    result["tests"] = list(spec.tests)
    result["tolerance"] = dict(spec.tolerance)
    return result


def _surface_document(surface: NativeSurface) -> dict[str, Any]:
    return {
        "surface_id": surface.surface_id,
        "symbols": list(surface.symbols),
        "minimum_version": NATIVE_COMPATIBILITY_FLOOR,
        "owner": surface.owner,
        "tests": list(surface.tests),
        "fallback": surface.fallback,
        "qualification": "symbol_presence_only",
        "limit": surface.limit,
    }


def native_surface_inventory() -> dict[str, Any]:
    """Return the known wrapper surface without inventing parity tolerances."""

    return {
        "schema_version": "oel.native_surface_inventory.v1",
        "distribution": NATIVE_DISTRIBUTION,
        "module": NATIVE_MODULE,
        "compatibility_floor": NATIVE_COMPATIBILITY_FLOOR,
        "surfaces": {
            surface.surface_id: _surface_document(surface)
            for surface in sorted(_SURFACES, key=lambda item: item.surface_id)
        },
    }


def discover_native_surfaces(*, module: Any | None = None) -> dict[str, Any]:
    """Discover symbol/version availability for the inventory-only surfaces."""

    imported, version, import_error = _native_module_and_version(module)
    surfaces: dict[str, dict[str, Any]] = {}
    for surface in _SURFACES:
        missing = list(surface.symbols) if imported is None else [
            symbol for symbol in surface.symbols if _lookup(imported, symbol) is None
        ]
        compatible = _version_at_least(version, NATIVE_COMPATIBILITY_FLOOR)
        surfaces[surface.surface_id] = {
            **_surface_document(surface),
            "status": "ready" if imported is not None and not missing and compatible else "unavailable",
            "installed_version": version,
            "version_compatible": compatible,
            "missing_symbols": missing,
            "import_error": import_error,
        }
    return {
        "schema_version": "oel.native_surface_inventory.v1",
        "distribution": NATIVE_DISTRIBUTION,
        "module": NATIVE_MODULE,
        "compatibility_floor": NATIVE_COMPATIBILITY_FLOOR,
        "status": "available" if imported is not None else "unavailable",
        "installed_version": version,
        "import_error": import_error,
        "surfaces": surfaces,
    }


def capability_manifest() -> dict[str, Any]:
    """Return the stable, machine-readable capability contract document."""

    return {
        "schema_version": NATIVE_CAPABILITY_MANIFEST_SCHEMA,
        "distribution": NATIVE_DISTRIBUTION,
        "module": NATIVE_MODULE,
        "compatibility_floor": NATIVE_COMPATIBILITY_FLOOR,
        "surface_inventory": native_surface_inventory()["surfaces"],
        "capabilities": {
            key: _spec_document(CAPABILITIES[key]) for key in sorted(CAPABILITIES)
        },
    }


def capability_manifest_json() -> str:
    """Serialize the contract document deterministically for receipts and tools."""

    return json.dumps(capability_manifest(), sort_keys=True, separators=(",", ":"))


def discover_native_capabilities(*, module: Any | None = None) -> dict[str, Any]:
    """Inspect the installed extension without importing scientific packages."""

    imported, version, import_error = _native_module_and_version(module)
    capabilities: dict[str, dict[str, Any]] = {}
    for capability_id, spec in CAPABILITIES.items():
        missing = list(spec.symbols) if imported is None else [
            symbol for symbol in spec.symbols if _lookup(imported, symbol) is None
        ]
        version_ok = _version_at_least(version, spec.minimum_version)
        ready = imported is not None and not missing and version_ok
        capabilities[capability_id] = {
            "capability_id": capability_id,
            "contract_version": spec.contract_version,
            "status": "ready" if ready else "unavailable",
            "symbols": list(spec.symbols),
            "missing_symbols": missing,
            "minimum_version": spec.minimum_version,
            "installed_version": version,
            "version_compatible": version_ok,
            "fallback": spec.fallback,
            "model": spec.model,
            "reference": spec.reference,
            "tolerance": dict(spec.tolerance),
            "owner": spec.owner,
            "tests": list(spec.tests),
            "qualification": spec.qualification,
        }
    return {
        "schema_version": NATIVE_CAPABILITY_MANIFEST_SCHEMA,
        "distribution": NATIVE_DISTRIBUTION,
        "module": NATIVE_MODULE,
        "compatibility_floor": NATIVE_COMPATIBILITY_FLOOR,
        "surface_inventory": discover_native_surfaces(module=imported)["surfaces"],
        "status": "available" if imported is not None else "unavailable",
        "installed_version": version,
        "import_error": import_error,
        "capabilities": capabilities,
    }


def discover_native_symbols(
    symbols: Sequence[str],
    *,
    module: Any | None = None,
    minimum_version: str = NATIVE_COMPATIBILITY_FLOOR,
) -> dict[str, Any]:
    """Return a compatibility report for an arbitrary native symbol request.

    This inventory-level surface deliberately carries no numerical tolerance
    claim.  It answers only whether the requested dotted attributes exist and
    the installed wheel meets the compatibility floor.  Higher-level callers
    should use :func:`discover_native_capabilities` when they need a model,
    owner, and parity evidence contract.
    """

    requested = tuple(str(symbol).strip() for symbol in symbols)
    if not requested or any(not symbol for symbol in requested):
        raise NumericCapabilityError("At least one non-empty native symbol is required.")
    if len(set(requested)) != len(requested):
        raise NumericCapabilityError("Native symbol requests must be unique.")
    imported, version, import_error = _native_module_and_version(module)
    missing = list(requested) if imported is None else [
        symbol for symbol in requested if _lookup(imported, symbol) is None
    ]
    version_ok = _version_at_least(version, minimum_version)
    return {
        "schema_version": NATIVE_CAPABILITY_MANIFEST_SCHEMA,
        "distribution": NATIVE_DISTRIBUTION,
        "module": NATIVE_MODULE,
        "compatibility_floor": NATIVE_COMPATIBILITY_FLOOR,
        "contract_version": NATIVE_SYMBOL_CONTRACT_VERSION,
        "symbols": list(requested),
        "minimum_version": minimum_version,
        "installed_version": version,
        "version_compatible": version_ok,
        "missing_symbols": missing,
        "import_error": import_error,
        "status": "ready" if imported is not None and not missing and version_ok else "unavailable",
        "fallback": "caller_policy",
        "qualification": "symbol_and_version_presence_only",
    }


def preflight_native_symbols(
    symbols: Sequence[str],
    *,
    fallback: str = "error",
    minimum_version: str = NATIVE_COMPATIBILITY_FLOOR,
) -> dict[str, Any]:
    """Preflight arbitrary native symbols before a workflow allocates state.

    ``fallback='python'`` is an explicit policy report; this helper never
    silently changes a requested native path.  The returned report is an
    inventory/compatibility receipt, not physics qualification.
    """

    policy = str(fallback).strip().lower()
    if policy not in {"error", "python"}:
        raise NumericCapabilityError("native fallback policy must be error or python.")
    report = discover_native_symbols(symbols, minimum_version=minimum_version)
    if report["status"] == "ready":
        return {**report, "selected_backend": "rust", "fallback": False}
    if policy == "python":
        return {**report, "selected_backend": "python", "status": "fallback", "fallback": True}
    details: list[str] = []
    if report.get("installed_version") is None:
        details.append(f"{NATIVE_DISTRIBUTION} is not installed")
    elif not report.get("version_compatible"):
        details.append(
            f"installed {report['installed_version']} is older than {report['minimum_version']}"
        )
    if report.get("missing_symbols"):
        details.append("missing symbols: " + ", ".join(report["missing_symbols"]))
    raise NumericCapabilityError(
        "native symbol preflight failed (" + "; ".join(details or ["unknown reason"]) + "). "
        "Use numeric_backend='python' or set an explicit python fallback policy."
    )


def preflight_numeric_backend(
    backend: str,
    *,
    capability: str | None = None,
    fallback: str = "error",
) -> dict[str, Any]:
    """Resolve a numeric backend before an analysis allocates or runs state.

    ``backend='rust'`` is strict by default.  ``fallback='python'`` is an
    explicit caller choice and returns a report showing that fallback.  The
    ``auto`` selector uses the requested fallback policy and otherwise reports
    an unavailable capability rather than changing model fidelity silently.
    """

    requested = str(backend).strip().lower()
    policy = str(fallback).strip().lower()
    if requested not in {"python", "rust", "auto"}:
        raise NumericCapabilityError("numeric backend must be python, rust, or auto.")
    if policy not in {"error", "python"}:
        raise NumericCapabilityError("native fallback policy must be error or python.")
    if requested == "python":
        return {"requested_backend": requested, "selected_backend": "python", "status": "ready", "fallback": False}
    if capability is None:
        raise NumericCapabilityError("A capability id is required for native backend preflight.")
    spec = CAPABILITIES.get(capability)
    if spec is None:
        raise NumericCapabilityError(f"Unknown native numeric capability {capability!r}.")
    report = discover_native_capabilities()
    item = report["capabilities"][capability]
    if item["status"] == "ready":
        return {"requested_backend": requested, "selected_backend": "rust", "status": "ready", "fallback": False, "capability": item}
    if policy == "python":
        return {"requested_backend": requested, "selected_backend": "python", "status": "fallback", "fallback": True, "capability": item}
    details = []
    if item.get("installed_version") is None:
        details.append(f"{NATIVE_DISTRIBUTION} is not installed")
    elif not item.get("version_compatible"):
        details.append(f"installed {item['installed_version']} is older than {item['minimum_version']}")
    if item.get("missing_symbols"):
        details.append("missing symbols: " + ", ".join(item["missing_symbols"]))
    raise NumericCapabilityError(
        f"Native capability {capability!r} is unavailable ({'; '.join(details) or 'unknown reason'}). "
        "Use numeric_backend='python' or set an explicit python fallback policy."
    )


def require_native_capability(capability: str) -> dict[str, Any]:
    """Strictly require one capability and return its preflight receipt."""

    return preflight_numeric_backend("rust", capability=capability, fallback="error")


def capability_for_symbols(symbols: tuple[str, ...] | list[str]) -> str | None:
    """Find a registered capability whose symbol set contains all symbols."""

    wanted = set(str(item) for item in symbols)
    for capability_id, spec in CAPABILITIES.items():
        if wanted <= set(spec.symbols):
            return capability_id
    return None


__all__ = [
    "CAPABILITIES",
    "NATIVE_CAPABILITY_MANIFEST_SCHEMA",
    "NATIVE_COMPATIBILITY_FLOOR",
    "NATIVE_DISTRIBUTION",
    "NATIVE_MODULE",
    "NATIVE_SYMBOL_CONTRACT_VERSION",
    "NumericCapability",
    "NumericCapabilityError",
    "capability_for_symbols",
    "capability_manifest",
    "capability_manifest_json",
    "discover_native_capabilities",
    "discover_native_symbols",
    "preflight_numeric_backend",
    "preflight_native_symbols",
    "require_native_capability",
]
