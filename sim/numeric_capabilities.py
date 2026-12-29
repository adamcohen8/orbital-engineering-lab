"""Machine-readable contracts for OEL's primary Rust numerical engine.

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
NATIVE_COMPATIBILITY_FLOOR = "0.18.10"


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
            "targeting_multi_lambert", "targeting_lambert_batch", "targeting_lambert_packed", "targeting_lambert_batch_packed",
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
            "SLRObservationContext", "ONPForceContext.rk4_tracking_offset", "iod_two_body_states_bytes", "estimation_ekf_update",
            "estimation_stochastic_integrals_bytes", "estimation_rts_bytes",
            "estimation_multi_arc_bytes", "estimation_ekf_update_bytes", "estimation_ekf_update_innovation_bytes",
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
            "augmented_trials_bytes", "augmented_transition_bytes", "augmented_generator_bytes",
            "augmented_accumulate_bytes", "sequential_process_noise_bytes", "sequential_masked_ekf_update_bytes",
        ),
        "sim/rust_estimation_backend.py / sim/rust_onp_od_backend.py",
        ("sim/tests/test_rust_estimation.py", "sim/tests/test_rust_od_numeric_bytes.py"),
        "Python filter, solver, and evidence fallback",
        "Only individual tests establish numerical tolerances; this inventory does not combine them.",
    ),
    NativeSurface(
        "handoff.frames",
        ("handoff_jacobian", "handoff_state_map", "handoff_covariance_map", "handoff_transition_map",
         "handoff_parameter_cross_map", "handoff_cross_time_map", "handoff_inverse"),
        "sim/rust_handoff_backend.py",
        ("sim/tests/test_estimate_handoff_continuity.py",),
        "Explicit Python reference",
        "Frame and covariance maps require a validated product and a compatible origin.",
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
            "gnss_ionosphere_free", "gnss_ionosphere_free_batch_bytes", "radio_doppler_count_bytes",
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
        "imaging.quality",
        ("imaging_optical_quality_metrics", "imaging_sar_metrics_from_powers", "imaging_weighted_sweep",
         "imaging_sar_nesz_from_physics"),
        "sim/analysis/optical_collection.py / sim/imaging/sar.py",
        ("sim/tests/test_optical_collection.py", "sim/tests/test_sar_imaging.py"),
        "Explicit Python reference",
        "Individual optical and radar metrics do not establish product delivery.",
    ),
    NativeSurface(
        "docking.dynamics",
        ("DockingPairContext.step", "DockingMatedContext.step", "docking_mated_lock"),
        "sim/rust_docking_backend.py",
        ("sim/tests/test_docking.py", "sim/tests/test_docking_flight_software.py"),
        "Explicit Python reference",
        "The host supplies contact and actuator callbacks.",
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
            "AttitudeEKFContext.constraint_transition",
            "attitude_quaternion_history_sign_continuous_bytes", "attitude_quaternion_to_dcm_bn_batch_bytes",
            "BuiltinDisturbanceContext", "attitude_builtin_disturbance_torque",
            "attitude_propagate_builtin_disturbances", "attitude_propagate_disturbances_packed",
            "attitude_propagate_exponential_map", "attitude_rigid_body_derivatives", "attitude_step_packed",
            "control_mat_vec", "control_mat_vec_clip", "control_mat_vec_packed", "control_mpc_packed",
            "control_mpc_rollout_cost_gradient", "control_project_sequence", "control_reaction_wheel_step_packed",
            "control_relative_mpc_cost_batch_packed", "RCSGeometryContext", "optical_pointing",
            "optical_gimbal_vector",
        ),
        "sim/rust_attitude_backend.py / sim/rust_control_backend.py / sim/rust_attitude_ekf_backend.py",
        ("sim/tests/test_rust_attitude_backend.py", "sim/tests/test_rust_control_targeting.py",
         "sim/tests/test_estimation_filters.py"),
        "Python attitude/control policy fallback",
        "Controller, estimator, and actuator qualification remain owner-specific.",
    ),
    NativeSurface(
        "vehicle_and_resources",
        (
            "MechanicalContext", "spacecraft_facet_projected_batch", "spacecraft_facet_projected_batch_bytes",
            "spacecraft_silhouette_batch", "spacecraft_silhouette_batch_bytes", "resource_earth_radiation",
            "resource_earth_radiation_bytes", "resource_advance", "resource_advance_isotropic",
            "resource_control_prepare_bytes", "resource_control_allocate_bytes", "resource_control_observe_bytes",
            "resource_atmospheric_transfer", "sutton_graves_heat_rate_w_m2",
            "resource_thermal_network_bytes", "resource_thermal_balance_bytes", "rocket_table_aero_loads",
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
        "numerical_stages": json.loads(json.dumps(numerical_stages())),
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
    # Callers may tighten the release floor, but cannot weaken it.
    if _version_at_least(NATIVE_COMPATIBILITY_FLOOR, minimum_version):
        minimum_version = NATIVE_COMPATIBILITY_FLOOR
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
    "numerical_stages", "OGP_FIT_BACKENDS", "RUST_DISTRIBUTIONS",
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


# Reviewed stage contracts complement the ABI inventory. Keep discovery usable
# from the bootstrap doctor without importing NumPy or loading a wheel.
OGP_FIT_BACKENDS = ("rust", "scalar_reference", "accelerated", "python")
RUST_DISTRIBUTIONS = {
    NATIVE_DISTRIBUTION: (NATIVE_COMPATIBILITY_FLOOR, "oel_rust_orbit", "oel-orbit"),
    "oel-rust-game": ("0.5.1", "oel_rust_game", "oel-game"),
    "oel-rust-ogp": ("0.1.0", "oel_rust_ogp", "oel-ogp"),
    "oel-precision-forces": ("0.1.0", "oel_precision_forces", "oel-precision-forces"),
}


def numerical_stages() -> dict[str, dict[str, Any]]:
    """Declared routes only. A contract or import never constitutes execution evidence."""
    stages = {}

    def register(key, wrapper, source, symbol, tests, admission, *,
                 selectors=("rust", "python"), reference=None, fallback="strict",
                 distribution=NATIVE_DISTRIBUTION, features=("python",)):
        version, module, crate = RUST_DISTRIBUTIONS[distribution]
        operation, stage = key.rsplit(".", 1)
        stages[key] = dict(
            operation=operation, stage=stage, wrapper=wrapper, rust_source=source,
            distribution=distribution, minimum_version=version, module=module,
            crate=crate, features=features, binding=symbol, selectors=selectors,
            admission=admission, reference=reference, fallback=fallback, tests=tests,
            qualification=f"oel.stage.{key}.v1",
        )

    ogp = "sim/rust_ogp_backend.py"
    batch = "rust/oel-orbit/src/ogp_python.rs"
    tests = ("sim/tests/test_rust_ogp_backend.py", "validation/ogp_reference_vectors.py")
    reference = "sim/dynamics/orbit/ogp.py"
    for distribution, key in ((NATIVE_DISTRIBUTION, "ogp.batch"), ("oel-rust-ogp", "ogp.standalone")):
        register(key, ogp, batch, "ogp_propagate_batch_parallel_bytes", tests,
                 "SGP4 and SDP4 TEME rows with bounded workers", distribution=distribution,
                 selectors=("rust", "auto"), reference=reference,
                 fallback="Compatible native serial batch or OGPContext row API")
    register("ogp.fit", ogp, "rust/oel-orbit/src/lib.rs", "OGPObservationBatch",
             tests + ("sim/tests/test_data_io_fit.py", "validation/od_phase6_ogp.py"),
             "Full wheel for fused residuals. Analytic derivatives require supported samples.",
             selectors=OGP_FIT_BACKENDS, reference=reference,
             fallback="Native batch plus host whitening for supported finite differences")
    transport = "rust/oel-orbit/src/estimation/transport.rs"
    register("estimation.noise", "sim/rust_estimation_backend.py", transport,
             "estimation_stochastic_integrals_bytes", ("sim/tests/test_rust_estimation.py",
             "sim/tests/test_process_noise_calibration.py"), "Locally frozen continuous dynamics and spectral density",
             reference="sim/estimation/augmented_dynamics.py")
    register("estimation.rts", "sim/rust_estimation_backend.py", transport,
             "estimation_rts_bytes", ("sim/tests/test_rust_estimation.py", "sim/tests/test_deep_space_covariance.py",
             "sim/tests/test_tracking_joint_estimator.py", "sim/tests/test_multi_arc_continuity.py"),
             "Segmented or lagged backward smoothing with a host covariance policy",
             reference="sim/estimation/sequential_od.py",
             fallback="Strict native recursion. Sequential singular solves use the host pseudoinverse callback")
    register("estimation.augmented_trials", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation/augmented.rs",
             "augmented_trials_bytes", ("sim/tests/test_continuous_tracking_od.py",),
             "Signed clock and active parameter trials at the substep midpoint and endpoint",
             reference="sim/estimation/augmented_dynamics.py")
    register("estimation.augmented_stm", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation/augmented.rs",
             "augmented_transition_bytes", ("sim/tests/test_continuous_tracking_od.py",),
             "Paired augmented state endpoints on either side of each perturbation",
             reference="sim/estimation/augmented_dynamics.py")
    register("estimation.generator", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation/augmented.rs",
             "augmented_generator_bytes", ("sim/tests/test_continuous_tracking_od.py",),
             "Centered force derivatives, driven states and drift slots",
             reference="sim/estimation/augmented_dynamics.py")
    register("estimation.accumulate", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation/augmented.rs",
             "augmented_accumulate_bytes", ("sim/tests/test_process_noise_calibration.py",),
             "Transport of local noise and optional RTN response across substeps",
             reference="sim/estimation/augmented_dynamics.py")
    register("sequential.noise", "sim/rust_sequential_backend.py", "rust/oel-orbit/src/sequential.rs",
             "sequential_process_noise_bytes", ("sim/tests/test_sequential_od_native.py",),
             "White acceleration or state random walk in Cartesian units",
             reference="sim/estimation/sequential_od.py")
    register("tracking.ekf", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation.rs",
             "estimation_ekf_update_innovation_bytes", ("sim/tests/test_rust_estimation.py",),
             "Joseph update for full state innovations with an invertible innovation covariance",
             reference="sim/estimation/sequential_od.py")
    register("tracking.ukf", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation.rs",
             "estimation_ukf_recombine_bytes", ("sim/tests/test_rust_estimation.py",),
             "Weighted recombination of propagated sigma points",
             reference="sim/estimation/sequential_od.py")
    register("gnss.combination", "sim/rust_gnss_backend.py", "rust/oel-orbit/src/gnss.rs",
             "gnss_ionosphere_free", ("sim/tests/test_spaceborne_gnss.py",),
             "Dual-frequency code or phase with full correlated noise",
             reference="sim/estimation/gnss_measurements.py")
    register("radio.count", "sim/rust_radio_backend.py", "rust/oel-orbit/src/radio.rs",
             "radio_doppler_count_bytes", ("sim/tests/test_radiometric.py",),
             "Coherent radio counts over prepared ramp intervals",
             reference="sim/estimation/radiometric.py")
    register("conjunction.integrand", "sim/rust_conjunction_probability_backend.py", "rust/oel-orbit/src/conjunction_probability.rs",
             "conjunction_probability_integrand_capsule", ("sim/tests/test_rust_design_probability_trajectory.py",),
             "Native encounter probability integrand with SciPy adaptive quadrature and error estimate",
             reference="sim/analysis/conjunction_workflow.py")
    register("targeting.multirevolution", "sim/rust_lambert_backend.py", "rust/oel-orbit/src/targeting.rs",
             "targeting_multi_lambert", ("sim/tests/test_lambert_multirevolution.py",),
             "Multi-revolution Lambert branch selection and transfer velocities",
             reference="sim/dynamics/orbit/lambert_multirevolution.py")
    register("resources.thermal", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_thermal_network_bytes", ("sim/tests/test_spacecraft_resources.py",),
             "Fixed-property backward Euler thermal network with conducted heat and external flux",
             reference="sim/spacecraft_resources/network.py")
    register("resources.material_balance", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_thermal_balance_bytes", ("sim/tests/test_thermal_materials.py",),
             "Energy balance for temperature-dependent material properties with a host nonlinear solver",
             reference="sim/spacecraft_resources/network.py")
    register("coverage.surface", "sim/rust_coverage_backend.py", "rust/oel-orbit/src/coverage.rs",
             "coverage_surface_targets_ecef_bytes", ("sim/tests/test_rust_coverage_backend.py",),
             "Point coverage with prepared normals in Earth-fixed coordinates",
             reference="sim/analysis/access_chain_sensor.py")
    register("coverage.refinement", "sim/rust_coverage_backend.py", "rust/oel-orbit/src/coverage.rs",
             "coverage_refine_transitions", ("sim/tests/test_rust_coverage_backend.py",),
             "Transition bracketing and refinement on ordered samples",
             reference="sim/analysis/access_chain_sensor.py")
    register("imaging.optical", "sim/analysis/optical_collection.py", "rust/oel-orbit/src/imaging.rs",
             "imaging_optical_quality_metrics", ("sim/tests/test_optical_collection.py",),
             "Optical quality metrics from supplied physical inputs",
             reference="sim/analysis/optical_collection.py")
    register("imaging.sar", "sim/imaging/sar.py", "rust/oel-orbit/src/imaging.rs",
             "imaging_sar_metrics_from_powers", ("sim/tests/test_sar_imaging.py",),
             "SAR metrics from signal, noise and ambiguity power",
             reference="sim/imaging/sar.py")
    register("tracking.optical", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/measurements.rs",
             "measurement_optical_radec_batch_bytes", ("sim/tests/test_od_native_measurement_batches.py",),
             "Prepared line of sight with clock-corrected state perturbations",
             reference="sim/estimation/tracking_measurements.py")
    register("tracking.joint_whitening", "sim/rust_joint_backend.py", "rust/oel-orbit/src/measurements.rs",
             "measurement_whiten_variable_rows_bytes", ("sim/tests/test_rust_joint_backend.py",),
             "Variable-size residual blocks with known Cholesky factors",
             reference="sim/estimation/joint_tracking_arc.py")
    register("gnss.combination_batch", "sim/rust_gnss_backend.py", "rust/oel-orbit/src/gnss.rs",
             "gnss_ionosphere_free_batch_bytes", ("sim/tests/test_spaceborne_gnss.py",),
             "Correlated dual-frequency rows sharing the combination weights",
             reference="sim/estimation/gnss_measurements.py")
    register("docking.pair", "sim/rust_docking_backend.py", "rust/oel-orbit/src/mechanical.rs",
             "DockingPairContext", ("sim/tests/test_docking.py",),
             "Synchronous pair RK stages with a host wrench callback",
             reference="sim/execution/docking.py")
    register("docking.mated", "sim/rust_docking_backend.py", "rust/oel-orbit/src/mechanical.rs",
             "DockingMatedContext", ("sim/tests/test_docking.py",),
             "Composite rigid body stages with a host actuator callback",
             reference="sim/dynamics/docking.py")
    register("docking.lock", "sim/rust_docking_backend.py", "rust/oel-orbit/src/mechanical.rs",
             "docking_mated_lock", ("sim/tests/test_docking.py",),
             "Common frame mass, momentum and lock geometry",
             reference="sim/dynamics/docking.py")
    register("vehicle.coefficients", "sim/rust_vehicle_backend.py", "rust/oel-orbit/src/vehicle.rs",
             "rocket_table_aero_loads", ("sim/tests/test_rust_vehicle_backend.py",),
             "Tabulated aerodynamic coefficients, interpolated forces and moments",
             reference="sim/aero/tables.py")
    register("vehicle.atmosphere", "sim/rust_vehicle_backend.py", "rust/oel-orbit/src/vehicle.rs",
             "reentry_metrics", ("sim/tests/test_aero_mission.py",),
             "Atmospheric state and heating metrics for admitted reentry flows",
             reference="sim/dynamics/reentry.py")
    register("coverage.rays", "sim/rust_coverage_backend.py", "rust/oel-orbit/src/coverage.rs",
             "coverage_intersect_rays_wgs84_bytes", ("sim/tests/test_rust_coverage_backend.py",),
             "Earth-fixed WGS84 ellipsoid ray intersections",
             reference="sim/analysis/rich_coverage.py")
    register("tracking.sigma", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation.rs",
             "estimation_ukf_sigma_points_bytes", ("sim/tests/test_rust_estimation.py",),
             "Finite unscented weights and covariance factors",
             reference="sim/estimation/sequential_od.py")
    register("targeting.history", "sim/rust_targeting_backend.py", "rust/oel-orbit/src/covariance_orbit.rs",
             "orbit_zonal_history_bytes", ("sim/tests/test_rust_design_probability_trajectory.py",),
             "Fixed RK4 widths shared across each member history",
             reference="sim/analysis/constellation_design.py")
    register("targeting.adaptive", "sim/rust_orbit_backend.py", "rust/oel-orbit/src/lib.rs",
             "adaptive_callback_eci", ("sim/tests/test_trajectory_targeting.py",),
             "Adaptive integration with host force, segment and event callbacks",
             reference="sim/analysis/trajectory_targeting.py")
    register("imaging.sweep", "sim/imaging/optimization_score.py", "rust/oel-orbit/src/imaging.rs",
             "imaging_weighted_sweep", ("sim/tests/test_imaging_optimization_score.py",),
             "Closed epoch intervals and integer-weight coverage scores",
             reference="sim/imaging/optimization_score.py")
    register("tracking.masked", "sim/rust_sequential_backend.py", "rust/oel-orbit/src/sequential.rs",
             "sequential_masked_ekf_update_bytes", ("sim/tests/test_native_masked_update.py",),
             "Constrained updates with the Schmidt gain mask",
             reference="sim/estimation/sequential_od.py")
    register("attitude.continuity", "sim/rust_attitude_backend.py", "rust/oel-orbit/src/attitude.rs",
             "attitude_quaternion_history_sign_continuous_bytes", ("sim/tests/test_quaternion.py",),
             "Sign-continuous scalar-first histories, preserving tie behavior",
             reference="sim/utils/quaternion.py")
    register("attitude.dcm", "sim/rust_attitude_backend.py", "rust/oel-orbit/src/attitude.rs",
             "attitude_quaternion_to_dcm_bn_batch_bytes", ("sim/tests/test_quaternion.py",),
             "Body from inertial rotations on quaternion histories",
             reference="sim/utils/quaternion.py")
    register("handoff.jacobian", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_jacobian", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff jacobian",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.state_map", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_state_map", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff state map",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.covariance_map", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_covariance_map", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff covariance map",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.transition_map", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_transition_map", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff transition map",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.parameter_cross_map", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_parameter_cross_map", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff parameter cross map",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.cross_time_map", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_cross_time_map", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff cross time map",
             reference="sim/interchange/estimate_handoff.py")
    register("handoff.inverse", "sim/rust_handoff_backend.py", "rust/oel-orbit/src/handoff.rs",
             "handoff_inverse", ("sim/tests/test_estimate_handoff_continuity.py",),
             "Rotating-frame handoff inverse",
             reference="sim/interchange/estimate_handoff.py")
    register("resources.prepare", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_control_prepare_bytes", ("sim/tests/test_spacecraft_resources.py",),
             "Controlled load prepare stage with host state and event records",
             reference="sim/spacecraft_resources/controls.py")
    register("resources.allocate", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_control_allocate_bytes", ("sim/tests/test_spacecraft_resources.py",),
             "Controlled load allocate stage with host state and event records",
             reference="sim/spacecraft_resources/controls.py")
    register("resources.observe", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_control_observe_bytes", ("sim/tests/test_spacecraft_resources.py",),
             "Controlled load observe stage with host state and event records",
             reference="sim/spacecraft_resources/controls.py")
    register("resources.atmosphere", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources/heating.rs",
             "resource_atmospheric_transfer", ("sim/tests/test_physical_coupling.py",),
             "Absorbed power for midpoint flux, receiver patches and incident area",
             reference="sim/spacecraft_resources/model.py")
    register("vehicle.heat_flux", "sim/rust_vehicle_backend.py", "rust/oel-orbit/src/vehicle.rs",
             "sutton_graves_heat_rate_w_m2", ("sim/tests/test_rocket_table_runtime.py",),
             "Stagnation heating with finite flow inputs and positive nose radius",
             reference="sim/aero/core.py")
    register("imaging.nesz", "sim/imaging/sar.py", "rust/oel-orbit/src/imaging.rs",
             "imaging_sar_nesz_from_physics", ("sim/tests/test_sar_imaging.py",),
             "Admitted physical SAR noise and acquisition parameters",
             reference="sim/imaging/sar.py")
    register("sequential.update", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation.rs",
             "estimation_ekf_update_innovation_bytes", ("sim/tests/test_sequential_od_native.py",),
             "Fully estimated augmented EKF after the innovation gate, with a separate masked binding",
             reference="sim/estimation/sequential_od.py")
    register("estimation.multi_arc", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/estimation.rs",
             "estimation_multi_arc_bytes", ("sim/tests/test_deep_space_covariance.py",),
             "Validated covariance and STM chains with optional cross-time blocks",
             reference="sim/estimation/deep_space_covariance.py")
    register("estimation.trials", "sim/rust_relative_backend.py", "rust/oel-orbit/src/covariance_orbit.rs",
             "orbit_trial_batch_bytes", ("sim/tests/test_cartesian_od.py", "sim/tests/test_rust_estimation.py"),
             "Fixed-step Cartesian RK4 trials on identical two-body or zonal grids")
    register("estimation.stm", "sim/rust_relative_backend.py", "rust/oel-orbit/src/covariance.rs",
             "covariance_finite_difference_stm", ("sim/tests/test_cartesian_od.py",
             "sim/tests/test_cislunar_model_comparison.py"), "Six pairs of central-difference states")
    for stage, symbol in (("state", "cr3bp_propagate"), ("stm", "cr3bp_propagate_stm_buffer")):
        register("cislunar." + stage, "sim/dynamics/orbit/rust_cr3bp.py", "rust/oel-orbit/src/cr3bp.rs",
                 symbol, ("sim/tests/test_cislunar_od.py", "sim/tests/test_nonlinear_covariance.py"),
                 "Validated physical rotating barycentric state and optional variational equations",
                 reference="sim/dynamics/orbit/cr3bp.py")
    register("ground.prediction", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/measurements.rs",
             "measurement_ground_station_batch_bytes", ("sim/tests/test_od_native_measurement_batches.py",),
             "Reduced geometric station rows with frame-owned inertial and local coordinates")
    register("slr.observations", "sim/pro_slr_od/native.py", "rust/oel-orbit/src/slr_od.rs",
             "SLRObservationContext", ("sim/tests/test_slr_precise_epochs.py", "sim/tests/test_slr_native_batch.py"),
             "Supported RK4 plans. Nonzero row offsets require relative light time and two-part epochs.",
             selectors=("auto", "rust", "python"), fallback="Automatic selection retains unsupported reference models")
    register("slr.offset", "sim/estimation/tracking_measurements.py", "rust/oel-orbit/src/force_context.rs",
             "ONPForceContext", ("sim/tests/test_od_native_measurement_batches.py",),
             "Signed RK4 light-time legs on prepared force plans via rk4_tracking_offset")
    register("ground.whiten", "sim/rust_estimation_backend.py", "rust/oel-orbit/src/measurements.rs",
             "measurement_whiten_variable_rows", ("sim/tests/test_od_native_measurement_batches.py",),
             "Ground measurement blocks with validated whitening factors")
    for model, symbol in (("hcw", "hcw_stm"), ("ss_j2", "ss_j2_stm"),
                          ("ya", "ya_propagate"), ("th", "th_variational")):
        register("relative." + model, "sim/rust_relative_backend.py", "rust/oel-orbit/src/relative.rs",
                 "relative_" + symbol, ("sim/tests/test_relative_od.py",), "Validated relative transition")
    register("conjunction.hermite", "sim/rust_conjunction_backend.py", "rust/oel-orbit/src/conjunction.rs",
             "conjunction_hermite_batch", ("sim/tests/test_rust_conjunction_geometry.py",),
             "Bounded continuous closest approach on state histories")
    register("scale.aggregate", "sim/rust_scale_backend.py", "rust/oel-orbit/src/campaigns.rs",
             "campaign_aggregate_metric", ("sim/tests/test_scale_campaigns.py",),
             "Campaign and sensitivity summary metrics", features=("python", "pro"))
    register("scale.screen", "sim/scale/rust_screening.py", "rust/oel-orbit/src/lib.rs",
             "screen_sampled_pairs", ("sim/tests/test_scale_propagation.py",),
             "Sampled pair windows", features=("python", "pro"))
    register("orbit.step", "sim/rust_orbit_backend.py", "rust/oel-orbit/src/lib.rs",
             "rk4_zonal_step_eci", ("sim/tests/test_rust_orbit_backend.py",),
             "RK4 zonal force plan", reference="sim/dynamics/orbit/propagator.py")
    register("orbit.callback", "sim/rust_orbit_backend.py", "rust/oel-orbit/src/lib.rs",
             "rk4_callback_eci", ("sim/tests/test_rust_orbit_backend.py",),
             "Rust integration with Python force callbacks")
    register("relative.ric", "sim/rust_relative_backend.py", "rust/oel-orbit/src/relative.rs",
             "relative_eci_to_ric_batch", ("sim/tests/test_catalog_history.py",), "Valid chief frame")
    register("geometry.silhouette", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/spacecraft.rs",
             "spacecraft_silhouette_batch", ("sim/tests/test_spacecraft_twin_pro.py",),
             "Validated triangular mesh", reference="sim/spacecraft_twin/geometry.py")
    register("resources.advance", "sim/rust_spacecraft_backend.py", "rust/oel-orbit/src/resources.rs",
             "resource_advance", ("sim/tests/test_scheduled_resources.py",),
             "Supported resource networks", reference="sim/spacecraft_resources/model.py")
    register("game.frames", "sim/flight_software/rust_game_frames.py", "rust/oel-game/src/lib.rs",
             "FrameConverter", ("sim/tests/test_rust_game_backend.py", "sim/tests/test_ril_camera.py",
                                "sim/tests/test_rust_game_boundary_frames.py"),
             "Scalar-first quaternions and trainer sensor frames", distribution="oel-rust-game")
    register("game.attitude", "sim/flight_software/rust_game_backend.py", "rust/oel-game/src/lib.rs",
             "advance_attitude", ("sim/tests/test_fsw_attitude_reference.py",),
             "Attitude propagation from body rate and elapsed seconds", distribution="oel-rust-game")
    register("game.preview", "sim/flight_software/rust_game_backend.py", "rust/oel-game/src/lib.rs",
             "preview_two_body", ("sim/tests/test_rust_game_backend.py",),
             "Trainer two-body preview", distribution="oel-rust-game", selectors=("rust",))
    register("precision.library", None, "rust/oel-precision-forces/src/lib.rs", None,
             ("sim/tests/test_public_precision_forces.py",), "Standalone Rust library without a Python module",
             distribution="oel-precision-forces", selectors=("rust",), features=())
    return stages
