"""Open U3 engineering exercise for physical-parameter observability.

The example is intentionally small enough to run in a test, but it uses the
same maintained owners as an ordinary numerical study.  Drag and solar
pressure are evaluated by :mod:`sim.dynamics.orbit.propagator`, the local
augmented partials come from :class:`~sim.estimation.augmented_dynamics.AugmentedONPDynamics`,
and the information result is produced by the U3 JSON adapter.  The example
does not claim a unique physical explanation from a rank calculation.

``generate()`` returns a JSON-ready result.  Its ``request`` argument may be a
mapping with ``orientation``, ``duration_s``, ``step_s`` and ``include_profiles``
fields, or it may be omitted for the default broadside case.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, drag_plugin, srp_plugin
from sim.dynamics.spacecraft_geometry import RectangularPrismGeometry
from sim.estimation.arc_observability import analyze_arc_observability
from sim.estimation.augmented_dynamics import AugmentedONPDynamics, AugmentedParameter
from sim.estimation.physical_profiles import profile_parameter
from sim.estimation.uncertainty_propagation import JointUncertaintyForecast, build_uncertainty_packet

SCHEMA = "oel.physical_constraints_example.v1"
U3_REQUEST_SCHEMA = "oel.physical_observability.request.v1"
PARAMETER_NAMES = (
    "log_area_scale",
    "log_mass_scale",
    "log_density_scale",
    "log_cd_scale",
    "log_srp_scale",
    "bias_x_km",
)
PHYSICAL_NAMES = PARAMETER_NAMES[:-1]
PARAMETER_UNITS = ("1", "1", "1", "1", "1", "km")
NUISANCE_NAMES = ("bias_x_km",)
FORCE_NAMES = PHYSICAL_NAMES
COMPONENT_NAMES = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")

_AU_KM = 149_597_870.7
_BASE_MASS_KG = 300.0
_BASE_DRAG_AREA_M2 = 20.0
_BASE_SRP_AREA_M2 = 20.0
_BASE_CD = 2.2
_BASE_CR = 1.2
_BASE_DENSITY_KG_M3 = 1.0e-11
_BASE_STATE = np.array(
    [6778.0, 0.0, 80.0, 0.0, np.sqrt(EARTH_MU_KM3_S2 / 6778.0), 0.12],
    dtype=float,
)
_MEASUREMENT_SIGMA = np.array([1.0e-3, 1.0e-3, 1.0e-3, 2.0e-6, 2.0e-6, 2.0e-6])
_PRISM = RectangularPrismGeometry(4.0, 3.0, 1.0)
_ORIENTATIONS = {
    "broadside_plus": np.array([1.0, 0.0, 0.0]),
    "broadside_minus": np.array([-1.0, 0.0, 0.0]),
    "edge_on": np.array([0.0, 0.0, 1.0]),
}
_REFERENCE_PROJECTED_AREA_M2 = _PRISM.projected_area_m2(_ORIENTATIONS["broadside_plus"])
_PARAMETER_STEPS = {
    "log_area_scale": 1.0e-5,
    "log_mass_scale": 1.0e-5,
    "log_density_scale": 1.0e-5,
    "log_cd_scale": 1.0e-5,
    "log_srp_scale": 1.0e-5,
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _normalise_request(request: Mapping[str, Any] | str | None) -> dict[str, Any]:
    if request is None:
        result: dict[str, Any] = {}
    elif isinstance(request, str):
        result = {"orientation": request}
    elif isinstance(request, Mapping):
        result = dict(request)
    else:
        raise ValueError("U3 request must be a mapping, orientation name, or None")
    allowed = {"orientation", "duration_s", "step_s", "include_profiles", "include_shadow"}
    unknown = set(result) - allowed
    if unknown:
        raise ValueError(f"U3 request contains unsupported fields: {sorted(unknown)}")
    orientation = str(result.get("orientation", "broadside_plus"))
    if orientation not in _ORIENTATIONS:
        raise ValueError(f"unknown orientation {orientation!r}")
    duration_s = float(result.get("duration_s", 1800.0))
    step_s = float(result.get("step_s", 60.0))
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive")
    if not np.isfinite(step_s) or step_s <= 0.0:
        raise ValueError("step_s must be finite and positive")
    count = int(round(duration_s / step_s))
    if count < 2 or not np.isclose(count * step_s, duration_s, rtol=0.0, atol=1.0e-9):
        raise ValueError("duration_s must be an integer multiple of step_s and contain at least two samples")
    if not isinstance(result.get("include_profiles", True), bool):
        raise ValueError("include_profiles must be boolean")
    if not isinstance(result.get("include_shadow", True), bool):
        raise ValueError("include_shadow must be boolean")
    return {
        "orientation": orientation,
        "duration_s": duration_s,
        "step_s": step_s,
        "include_profiles": bool(result.get("include_profiles", True)),
        "include_shadow": bool(result.get("include_shadow", True)),
    }


def _physical_values(values: Mapping[str, float] | None = None) -> dict[str, float]:
    values = values or {}
    return {
        "area_scale": float(np.exp(float(values.get("log_area_scale", 0.0)))),
        "mass_scale": float(np.exp(float(values.get("log_mass_scale", 0.0)))),
        "density_scale": float(np.exp(float(values.get("log_density_scale", 0.0)))),
        "cd_scale": float(np.exp(float(values.get("log_cd_scale", 0.0)))),
        "srp_scale": float(np.exp(float(values.get("log_srp_scale", 0.0)))),
    }


def _initial_state(shadow: bool) -> np.ndarray:
    state = _BASE_STATE.copy()
    if shadow:
        # The fixed Sun direction is +x.  This puts the short control arc in
        # the cylindrical umbra and deliberately removes SRP information.
        state[0] *= -1.0
        state[4] *= -1.0
    return state


def _propagate(
    values: Mapping[str, float] | None = None,
    *,
    orientation: str = "broadside_plus",
    duration_s: float = 1800.0,
    step_s: float = 60.0,
    shadow: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate with the maintained OEL drag and SRP force owners."""

    if orientation not in _ORIENTATIONS:
        raise ValueError(f"unknown orientation {orientation!r}")
    values = _physical_values(values)
    projected_area = _PRISM.projected_area_m2(_ORIENTATIONS[orientation])
    orientation_factor = projected_area / _REFERENCE_PROJECTED_AREA_M2
    drag_area = _BASE_DRAG_AREA_M2 * orientation_factor * values["area_scale"]
    srp_area = _BASE_SRP_AREA_M2 * orientation_factor * values["area_scale"] * values["srp_scale"]
    mass = _BASE_MASS_KG * values["mass_scale"]
    environment = {
        "density_kg_m3": _BASE_DENSITY_KG_M3 * values["density_scale"],
        "drag_area_m2": drag_area,
        "drag_coefficient": _BASE_CD * values["cd_scale"],
        "drag_frame_model": "simple",
        "srp_area_m2": srp_area,
        "srp_shadow_model": "cylindrical" if shadow else "none",
        "sun_pos_eci_km": [_AU_KM, 0.0, 0.0],
    }
    propagator = OrbitPropagator(
        model="two_body",
        integrator="rk4",
        numeric_backend="python",
        plugins=[drag_plugin, srp_plugin],
    )
    context = OrbitContext(EARTH_MU_KM3_S2, mass, drag_area, _BASE_CD, _BASE_CR)
    count = int(round(duration_s / step_s))
    times = np.arange(count + 1, dtype=float) * step_s
    state = _initial_state(shadow)
    history = [state.copy()]
    for index in range(count):
        state = propagator.propagate(
            state,
            step_s,
            float(times[index]),
            np.zeros(3),
            environment,
            context,
        )
        history.append(state.copy())
    return times, np.asarray(history, dtype=float)


def _row_ids(times: np.ndarray, *, prefix: str = "pv") -> list[str]:
    return [f"{prefix}-{index}-{component}" for index in range(len(times)) for component in COMPONENT_NAMES]


def _measurement_covariance(times: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
    sigma = np.tile(_MEASUREMENT_SIGMA * float(scale), len(times))
    return sigma * sigma


def _design(
    *,
    orientation: str,
    duration_s: float,
    step_s: float,
    shadow: bool = False,
) -> dict[str, Any]:
    times, nominal = _propagate(orientation=orientation, duration_s=duration_s, step_s=step_s, shadow=shadow)
    columns: list[np.ndarray] = []
    finite_difference_errors: dict[str, float] = {}
    for name in PHYSICAL_NAMES:
        h = _PARAMETER_STEPS[name]
        plus, minus = {name: h}, {name: -h}
        _, plus_history = _propagate(plus, orientation=orientation, duration_s=duration_s, step_s=step_s, shadow=shadow)
        _, minus_history = _propagate(
            minus, orientation=orientation, duration_s=duration_s, step_s=step_s, shadow=shadow
        )
        column = ((plus_history - minus_history) / (2.0 * h)).reshape(-1)
        columns.append(column)
        finite_difference_errors[name] = float(np.max(np.abs(column)))
    bias = np.zeros(nominal.size, dtype=float)
    bias[0::6] = 1.0
    design = np.column_stack((*columns, bias))
    return {
        "times": times,
        "nominal": nominal,
        "design": design,
        "measurement_covariance": _measurement_covariance(times),
        "row_ids": _row_ids(times, prefix="shadow-pv" if shadow else "pv"),
        "finite_difference_peak": finite_difference_errors,
    }


def _constraints() -> list[dict[str, Any]]:
    # U3 constraints are named, independent measurement rows.  A one-column
    # row is sufficient here because the engineering source measures one
    # physical quantity, not an arbitrary prior over all parameters.
    records = (
        ("independent-mass-telemetry", "log_mass_scale", "independent mass telemetry"),
        ("independent-density-profile", "log_density_scale", "independent atmospheric density profile"),
    )
    return [
        {
            "id": identifier,
            "kind": "independent",
            "parameter_names": [parameter],
            "design": [[1.0]],
            "row_ids": [f"constraint-{identifier}"],
            "measurement_covariance": [0.05**2],
            "source": source,
        }
        for identifier, parameter, source in records
    ]


def _u3_request(
    design: dict[str, Any],
    *,
    constraints: list[dict[str, Any]] | None = None,
    prior_covariance: np.ndarray | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "schema": U3_REQUEST_SCHEMA,
        "design": design["design"].tolist(),
        "row_ids": list(design["row_ids"]),
        "parameter_names": list(PARAMETER_NAMES),
        "parameter_units": list(PARAMETER_UNITS),
        "parameter_scales": [1.0] * len(PARAMETER_NAMES),
        "nuisance_names": list(NUISANCE_NAMES),
        "physical_names": list(PHYSICAL_NAMES),
        "force_names": list(FORCE_NAMES),
        "u2_packet": _u2_packet(design),
        "model": {
            "owner": "sim.dynamics.orbit.propagator",
            "propagator": "OrbitPropagator",
            "integrator": "rk4",
            "numeric_backend": "python",
            "forces": ["two_body", "drag_plugin", "srp_plugin"],
            "partials": "independent central perturbations; augmented CD/SRP cross-check",
        },
        "source_digest": _digest({"row_ids": design["row_ids"], "design": design["design"].tolist()}),
    }
    if constraints:
        request["constraints"] = constraints
    if prior_covariance is not None:
        request["prior_covariance"] = np.asarray(prior_covariance, dtype=float).tolist()
    return request


def _u2_packet(design: dict[str, Any]) -> dict[str, Any]:
    """Bind the diagonal engineering covariance through the maintained U2 owner."""

    covariance = np.diag(np.asarray(design["measurement_covariance"], dtype=float))
    forecast = JointUncertaintyForecast(
        covariance=covariance,
        method="linear_joint_measurement_covariance",
        metadata={"owner": "open_u3_engineering_example"},
    )
    return build_uncertainty_packet(
        forecast=forecast,
        metadata={"order": list(design["row_ids"]), "owner": "sim.estimation.uncertainty_propagation"},
    )


def _run_u3(request: dict[str, Any]) -> dict[str, Any]:
    try:
        from sim.estimation.physical_observability import analyze_physical_observability
    except ImportError as exc:  # pragma: no cover - retained for partial installs
        return {"status": "unavailable", "reason": str(exc), "request": request}
    try:
        result = analyze_physical_observability(request)
    except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "error", "reason": str(exc), "request": request}
    return {"status": "ok", "result": _jsonable(result)}


def _augmented_partial_cross_check(
    *, orientation: str, duration_s: float, step_s: float, design: dict[str, Any]
) -> dict[str, Any]:
    """Compare maintained augmented CD/SRP partials with perturbed propagation."""

    projected_area = _PRISM.projected_area_m2(_ORIENTATIONS[orientation])
    orientation_factor = projected_area / _REFERENCE_PROJECTED_AREA_M2
    drag_area = _BASE_DRAG_AREA_M2 * orientation_factor
    srp_area = _BASE_SRP_AREA_M2 * orientation_factor
    propagator = OrbitPropagator(
        model="two_body",
        integrator="rk4",
        numeric_backend="python",
        plugins=[drag_plugin, srp_plugin],
    )
    environment = {
        "density_kg_m3": _BASE_DENSITY_KG_M3,
        "drag_area_m2": drag_area,
        "drag_coefficient": _BASE_CD,
        "drag_frame_model": "simple",
        "srp_area_m2": srp_area,
        "srp_shadow_model": "none",
        "sun_pos_eci_km": [_AU_KM, 0.0, 0.0],
    }
    augmented = AugmentedONPDynamics(
        propagator=propagator,
        context=OrbitContext(EARTH_MU_KM3_S2, _BASE_MASS_KG, drag_area, _BASE_CD, _BASE_CR),
        environment=environment,
        parameters=(
            AugmentedParameter("cd_scale", "cd_scale", "1", 1.0e-5),
            AugmentedParameter("srp_scale", "srp_scale", "1", 1.0e-5),
        ),
        step_s=step_s,
    )
    state = np.r_[_BASE_STATE, 1.0, 1.0]
    _, transition, _ = augmented.predict(state, 0.0, duration_s)
    final_slice = slice(-6, None)
    finite_cd = design["design"][final_slice, PARAMETER_NAMES.index("log_cd_scale")]
    finite_srp = design["design"][final_slice, PARAMETER_NAMES.index("log_srp_scale")]
    augmented_cd = transition[:6, 6]
    augmented_srp = transition[:6, 7]
    cd_error = float(np.linalg.norm(augmented_cd - finite_cd) / max(np.linalg.norm(finite_cd), 1.0e-15))
    srp_error = float(np.linalg.norm(augmented_srp - finite_srp) / max(np.linalg.norm(finite_srp), 1.0e-15))
    return {
        "owner": "sim.estimation.augmented_dynamics.AugmentedONPDynamics",
        "parameters": ["cd_scale", "srp_scale"],
        "duration_s": float(duration_s),
        "step_s": float(step_s),
        "relative_error": {"log_cd_scale": cd_error, "log_srp_scale": srp_error},
        "pass": bool(cd_error < 2.0e-3 and srp_error < 2.0e-3),
    }


def _step_refinement(orientation: str, duration_s: float, step_s: float) -> dict[str, Any]:
    coarse = _design(orientation=orientation, duration_s=duration_s, step_s=step_s)
    refined = _design(orientation=orientation, duration_s=duration_s, step_s=step_s / 2.0)
    errors = {}
    for index, name in enumerate(PARAMETER_NAMES[:-1]):
        coarse_column = coarse["design"][-6:, index]
        refined_column = refined["design"][-6:, index]
        errors[name] = float(
            np.linalg.norm(coarse_column - refined_column) / max(np.linalg.norm(refined_column), 1.0e-15)
        )
    maximum = max(errors.values())
    return {
        "coarse_step_s": float(step_s),
        "refined_step_s": float(step_s / 2.0),
        "endpoint_relative_error": errors,
        "maximum_endpoint_relative_error": float(maximum),
        "pass": bool(maximum < 2.0e-3),
    }


def _profile_grid(
    design: dict[str, Any],
    constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bounded density/CD profiles with and without an independent density row."""

    matrix = np.asarray(design["design"], dtype=float)
    covariance = np.asarray(design["measurement_covariance"], dtype=float)
    truth = np.array([0.12, -0.08, 0.17, -0.17, 0.11, 0.0], dtype=float)
    grid = np.linspace(-0.35, 0.35, 9)
    nuisance_names = ("log_area_scale", "log_mass_scale", "log_cd_scale", "log_srp_scale", "bias_x_km")

    def profile(extra_constraints: list[dict[str, Any]]) -> dict[str, Any]:
        rows = [matrix]
        variances = [covariance]
        if extra_constraints:
            for constraint in extra_constraints:
                parameter = constraint["parameter_names"][0]
                index = PARAMETER_NAMES.index(parameter)
                row = np.zeros((1, matrix.shape[1]), dtype=float)
                row[0, index] = 1.0
                rows.append(row)
                variances.append(np.asarray(constraint["measurement_covariance"], dtype=float).reshape(-1))
        augmented_matrix = np.vstack(rows)
        augmented_variance = np.concatenate(variances)
        observations = augmented_matrix @ truth

        def evaluator(parameters: Mapping[str, float]) -> np.ndarray:
            values = {name: 0.0 for name in PARAMETER_NAMES}
            values["log_density_scale"] = float(parameters["log_density_scale"])
            values.update({name: float(parameters[name]) for name in nuisance_names})
            return augmented_matrix @ np.array([values[name] for name in PARAMETER_NAMES])

        profile_result = profile_parameter(
            observations,
            "log_density_scale",
            grid,
            evaluator,
            nuisance_names=nuisance_names,
            nuisance_initial={name: 0.0 for name in nuisance_names},
            measurement_covariance=augmented_variance,
            row_ids=(design["row_ids"] + [item["row_ids"][0] for item in extra_constraints]),
            row_units=["km"] * len(observations),
            parameter_unit="1",
            nuisance_units={name: ("km" if name == "bias_x_km" else "1") for name in nuisance_names},
            delta_objective_threshold=1.0,
            regime_bounds=(-0.35, 0.35),
        )
        return profile_result.to_dict()

    data_only = profile([])
    constrained = profile([constraints[1]])
    data_objective = [item["objective_data"] for item in data_only["profiles"]]
    constrained_objective = [item["objective_data"] for item in constrained["profiles"]]
    return {
        "parameter_pair": ["log_density_scale", "log_cd_scale"],
        "grid": grid.tolist(),
        "data_only_objective": data_objective,
        "with_independent_density_constraint_objective": constrained_objective,
        "data_only_flat": bool(max(data_objective) - min(data_objective) < 1.0e-10),
        "constraint_resolves_trade": bool(max(constrained_objective) - min(constrained_objective) > 1.0e-3),
        "nuisance_refit": True,
        "owner": "sim.estimation.physical_profiles.profile_parameter",
        "data_only_result": data_only,
        "with_constraint_result": constrained,
    }


def _unit_invariance(design: dict[str, Any]) -> dict[str, Any]:
    factors = np.tile(np.full(6, 1000.0), len(design["times"]))
    scaled_design = np.asarray(design["design"], dtype=float) * factors[:, None]
    scaled_covariance = np.asarray(design["measurement_covariance"], dtype=float) * factors * factors
    original = analyze_arc_observability(
        design["design"],
        PARAMETER_NAMES,
        measurement_covariance=design["measurement_covariance"],
        nuisance_names=NUISANCE_NAMES,
        force_names=FORCE_NAMES,
    )
    converted = analyze_arc_observability(
        scaled_design,
        PARAMETER_NAMES,
        measurement_covariance=scaled_covariance,
        nuisance_names=NUISANCE_NAMES,
        force_names=FORCE_NAMES,
    )
    return {
        "conversion": "km and km/s to m and m/s with covariance converted consistently",
        "rank_original": int(original.rank),
        "rank_converted": int(converted.rank),
        "singular_values_match": bool(
            np.allclose(original.singular_values, converted.singular_values, rtol=1.0e-10, atol=1.0e-10)
        ),
        "pass": bool(
            original.rank == converted.rank
            and np.allclose(original.singular_values, converted.singular_values, rtol=1.0e-10, atol=1.0e-10)
        ),
    }


def _orientation_summary(duration_s: float, step_s: float) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for name, direction in _ORIENTATIONS.items():
        projected = _PRISM.projected_area_m2(direction)
        _, history = _propagate(orientation=name, duration_s=duration_s, step_s=step_s)
        summary.append(
            {
                "name": name,
                "body_incident_direction": direction.tolist(),
                "projected_area_m2": float(projected),
                "orientation_factor_relative_to_broadside_plus": float(projected / _REFERENCE_PROJECTED_AREA_M2),
                "endpoint_delta_norm_km_or_km_s": float(np.linalg.norm(history[-1] - history[0])),
            }
        )
    return summary


def _shadow_boundary(design: dict[str, Any]) -> dict[str, Any]:
    result = _run_u3(
        _u3_request(design),
    )
    if result.get("status") != "ok":
        return {"status": result.get("status"), "reason": result.get("reason")}
    data = result["result"]["data_only"]
    srp_index = PHYSICAL_NAMES.index("log_srp_scale")
    srp_column_norm = float(np.linalg.norm(np.asarray(design["design"])[:, srp_index]))
    return {
        "status": "regime_boundary",
        "shadow_model": "cylindrical",
        "data_only_rank": data["rank"],
        "srp_column_norm": srp_column_norm,
        "srp_individually_supported": bool(
            result["result"]["data_only"]["individual_withholding"][srp_index]["individually_supported"]
        ),
        "conclusion": data["conclusion"],
        "zero_column_detected": bool(srp_column_norm == 0.0),
        "result": result["result"],
    }


def generate(request: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    """Generate the U3 open engineering result as JSON-compatible data."""

    options = _normalise_request(request)
    orientation = options["orientation"]
    duration_s = options["duration_s"]
    step_s = options["step_s"]
    design = _design(orientation=orientation, duration_s=duration_s, step_s=step_s)

    data_only_run = _run_u3(_u3_request(design))
    constraints = _constraints()
    constrained_run = _run_u3(_u3_request(design, constraints=constraints))
    full_constrained_rank = (
        constrained_run.get("result", {}).get("constrained_data", {}).get("physical_rank_after_nuisance_projection")
    )
    withdrawal: list[dict[str, Any]] = []
    for removed in constraints:
        retained = [item for item in constraints if item["id"] != removed["id"]]
        run = _run_u3(_u3_request(design, constraints=retained))
        result = run.get("result", {})
        data = result.get("data_only", {})
        constrained = result.get("constrained_data", {})
        posterior = result.get("prior_influence", {})
        rank_without = constrained.get("physical_rank_after_nuisance_projection")
        withdrawal.append(
            {
                "withdrawn": removed["id"],
                "remaining_constraints": [item["id"] for item in retained],
                "status": run.get("status"),
                "data_only_rank": data.get("rank"),
                "data_only_conclusion": data.get("conclusion"),
                "constrained_physical_rank": full_constrained_rank,
                "constrained_physical_rank_without_withheld": rank_without,
                "posterior_full_rank": posterior.get("posterior_full_rank"),
                "ambiguity_returns": bool(
                    full_constrained_rank == len(PHYSICAL_NAMES)
                    and rank_without is not None
                    and rank_without < full_constrained_rank
                ),
            }
        )

    tight_prior = np.diag([1.0e-8] * len(PHYSICAL_NAMES) + [1.0e-3])
    prior_run = _run_u3(_u3_request(design, prior_covariance=tight_prior))
    prior_result = prior_run.get("result", {})
    prior_influence = prior_result.get("prior_influence", {})
    data_result = data_only_run.get("result", {})
    data_only = data_result.get("data_only", {})

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "request": options,
        "owner": {
            "drag": "sim.dynamics.orbit.propagator.drag_plugin -> accel_drag_resolved",
            "solar_pressure": "sim.dynamics.orbit.propagator.srp_plugin -> accel_srp_resolved",
            "geometry": "sim.dynamics.spacecraft_geometry.RectangularPrismGeometry",
            "augmented_partials": "sim.estimation.augmented_dynamics.AugmentedONPDynamics",
            "uncertainty": "sim.estimation.uncertainty_propagation.build_uncertainty_packet",
            "observability": "sim.estimation.physical_observability.analyze_physical_observability",
            "information_geometry": "sim.estimation.arc_observability.analyze_arc_observability",
        },
        "physical_case": {
            "orientation": orientation,
            "duration_s": float(duration_s),
            "step_s": float(step_s),
            "measurement": "Cartesian state samples with declared diagonal covariance",
            "parameters": list(PARAMETER_NAMES),
            "physical_parameters": list(PHYSICAL_NAMES),
            "nuisance_parameters": list(NUISANCE_NAMES),
            "area_mass_product": "drag and SRP projected areas scale with area/mass",
            "density_cd_product": "drag acceleration scales with density*Cd",
        },
        "request_for_u3": _u3_request(design),
        "u3_data_only": data_only_run,
        "u3_with_independent_constraints": constrained_run,
        "constraint_withdrawal": withdrawal,
        "misleading_tight_prior": {
            "run": prior_run,
            "data_only_rank_unchanged": bool(prior_result.get("data_only", {}).get("rank") == data_only.get("rank")),
            "posterior_full_rank": bool(prior_influence.get("posterior_full_rank", False)),
            "warning": "The tight prior regularizes a posterior; it does not add data observability.",
        },
        "profiles": _profile_grid(design, constraints) if options["include_profiles"] else {"status": "omitted"},
        "step_refinement": _step_refinement(orientation, duration_s, step_s),
        "augmented_partial_cross_check": _augmented_partial_cross_check(
            orientation=orientation, duration_s=duration_s, step_s=step_s, design=design
        ),
        "unit_invariance": _unit_invariance(design),
        "orientation_cases": _orientation_summary(duration_s, step_s),
        "disconnected_orientation": {
            "alternatives": ["broadside_plus", "broadside_minus"],
            "projected_area_equal": bool(
                np.isclose(
                    _PRISM.projected_area_m2(_ORIENTATIONS["broadside_plus"]),
                    _PRISM.projected_area_m2(_ORIENTATIONS["broadside_minus"]),
                )
            ),
            "conclusion": "local force rank cannot choose disconnected equal-area orientations",
        },
        "design_summary": {
            "rows": int(design["design"].shape[0]),
            "columns": int(design["design"].shape[1]),
            "finite_difference_peak": design["finite_difference_peak"],
        },
        "engineering_decision": {
            "data_only_component_estimates_released": bool(
                data_only.get("physical_full_rank_after_nuisance_projection", False)
            ),
            "constrained_component_estimates_released": bool(
                constrained_run.get("result", {})
                .get("constrained_data", {})
                .get("physical_full_rank_after_nuisance_projection", False)
            ),
            "missing_constraint_or_observation": data_only.get("missing_constraint_or_observation"),
            "policy_preference": None,
        },
    }
    if options["include_shadow"]:
        shadow_design = _design(
            orientation=orientation,
            duration_s=min(duration_s, 300.0),
            step_s=step_s if step_s <= min(duration_s, 300.0) else min(duration_s, 300.0),
            shadow=True,
        )
        result["regime_boundary"] = _shadow_boundary(shadow_design)
    else:
        result["regime_boundary"] = {"status": "omitted"}
    result["digest"] = _digest(result)
    return _jsonable(result)


__all__ = ["SCHEMA", "generate"]
