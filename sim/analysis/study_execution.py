"""Explicit local execution of bounded domain problems using the study lifecycle.

Only built-in functions can be called. A plan is a description, never a request
to import a callable, run a shell command or launch a simulation from YAML.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from sim.analysis.study_graph import capability_catalog, validate_capability_graph
from sim.analysis.study_lifecycle import (
    CAPABILITY_CONTRACTS,
    MAX_STUDY_EVIDENCE_BYTES,
    StudyClaims,
    StudyLifecycleError,
    StudyPlan,
    StudyRequest,
    build_study_bundle,
    compare_study_bundles,
    inspect_study_bundle,
)
from sim.numeric_capabilities import NumericCapabilityError, require_native_capability
from sim.utils.io import read_regular_file_nofollow

EXECUTION_SCHEMA = "oel.local_study_execution.v1"
RECEIPT_SCHEMA = "oel.local_study_execution_receipt.v1"
_MAX_NOMINAL_STEPS = 250_000
_MAX_PRODUCT_ARTIFACT_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class _Step:
    problem: Any
    run: Callable[[Path, dict[str, Path]], dict[str, Any]]
    estimates: dict[str, int]
    bind_result: Callable[[dict[str, Any], Mapping[str, dict[str, Any]]], dict[str, Any]] | None = None


def _document(value: Any, keys: set[str], name: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise StudyLifecycleError(f"{name} must be an object with exactly these fields: {sorted(keys)}.")


def _encode(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def read_execution_document(path: str | Path) -> dict[str, Any]:
    from sim.data_io.common import strict_json

    raw = read_regular_file_nofollow(Path(path), min_bytes=1, max_bytes=MAX_STUDY_EVIDENCE_BYTES)
    value = strict_json(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise StudyLifecycleError("Expected a local study execution object.")
    return value


def _schedule(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .mission_scheduling import MissionSchedulingProblem, solve_mission_schedule, write_mission_scheduling_artifacts

    problem = MissionSchedulingProblem.from_mapping(raw["problem"])

    def run(destination, products):
        result = solve_mission_schedule(problem)
        write_mission_scheduling_artifacts(result, destination)
        return result.summary

    return _Step(problem, run, {"candidate_subsets": 1 << len(problem.opportunities)})


def _power(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .mission_scheduling import MissionSchedulingProblem
    from .spacecraft_power import (
        SpacecraftPowerProblem,
        assess_spacecraft_power,
        power_history_from_mapping,
        problem_with_mission_schedule,
        validate_spacecraft_power_inputs,
    )

    fields = {"problem", "history"}
    if parents:
        fields.update(("activity_power_w", "schedule_epoch_jd_utc"))
    _document(raw, fields, "power inputs")
    problem = SpacecraftPowerProblem.from_mapping(raw["problem"])
    history = power_history_from_mapping(raw["history"])
    validate_spacecraft_power_inputs(problem, history)
    if parents:
        parent = next(iter(parents.values())).problem
        if len(parents) != 1 or not isinstance(parent, MissionSchedulingProblem):
            raise StudyLifecycleError("Power execution takes at most one mission schedule.")
        epoch = raw["schedule_epoch_jd_utc"]
        if type(epoch) not in (float, int) or not math.isclose(epoch, problem.epoch_jd_utc, abs_tol=1e-12, rel_tol=0):
            raise StudyLifecycleError("Schedule epoch must match power epoch_jd_utc.")
        if parent.horizon_start_s < problem.horizon_start_s or parent.horizon_end_s > problem.horizon_end_s:
            raise StudyLifecycleError("Schedule horizon lies outside the power-analysis horizon.")
        if problem.asset_id not in {asset.asset_id for asset in parent.assets}:
            raise StudyLifecycleError("Power asset is absent from the scheduling problem.")
        loads = raw["activity_power_w"]
        _document(loads, {"observation", "downlink"}, "activity_power_w")
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in loads.values()):
            raise StudyLifecycleError("Activity loads must be finite nonnegative watts.")

    def run(destination, products):
        bound = problem
        if parents:
            bound = problem_with_mission_schedule(problem, products[next(iter(parents))], activity_power_w=loads)
        return assess_spacecraft_power(bound, history).summary

    return _Step(problem, run, {"history_samples": len(history.times_s)})


def _scheduled_resources(raw: dict, parents: dict[str, _Step]) -> _Step:
    """Execute a fixed mission schedule through the coupled resource owner.

    The domain owner is intentionally kept separate from this lifecycle
    adapter.  The adapter supplies the validated problem and the exact
    retained mission-schedule product, then stores the owner's
    ``oel.scheduled_resources_evidence.v1`` envelope.  The owner has one typed
    entry point so input validation remains explicit and fail-closed.
    """

    _document(raw, {"problem"}, "scheduled-resources inputs")
    if len(parents) != 1:
        raise StudyLifecycleError("scheduled-resources execution requires exactly one mission schedule parent.")
    parent_id = next(iter(parents))
    parent = parents[parent_id].problem
    from .mission_scheduling import MissionSchedulingProblem

    if not isinstance(parent, MissionSchedulingProblem):
        raise StudyLifecycleError("scheduled-resources parent must be a mission scheduling problem.")
    problem = raw["problem"]
    if not isinstance(problem, Mapping):
        raise StudyLifecycleError("scheduled-resources problem must be a JSON object.")
    allowed_problem_fields = {
        "epoch_jd_utc", "history", "resource_specs", "activity_power_w",
        "asset_id", "attitude_mode", "sun_pos_eci_km", "initial_storage_bytes",
        "delivery_deadlines_s", "default_delivery_deadline_s", "environment",
    }
    unknown = sorted(set(problem) - allowed_problem_fields)
    if unknown:
        raise StudyLifecycleError(f"scheduled-resources problem has unknown fields: {', '.join(unknown)}.")
    required_problem_fields = {"epoch_jd_utc", "history", "resource_specs", "activity_power_w"}
    missing_problem_fields = sorted(required_problem_fields - set(problem))
    if missing_problem_fields:
        raise StudyLifecycleError(
            "scheduled-resources problem is missing: " + ", ".join(missing_problem_fields)
        )
    problem = json.loads(_encode(problem))

    def _history(value: Any) -> Any:
        from sim.trajectory import trajectory_history_from_mapping

        if not isinstance(value, Mapping):
            raise StudyLifecycleError("scheduled-resources problem.history must be an object.")
        try:
            return trajectory_history_from_mapping(value, error_type=StudyLifecycleError)
        except (TypeError, ValueError, OverflowError) as exc:
            raise StudyLifecycleError(f"Invalid scheduled-resources history: {exc}") from exc

    # Validate every supplied consumer input during preflight.  The retained
    # schedule itself is a producer artifact and can only be checked after the
    # mission-scheduling step has run, but its history/model configuration must
    # not be deferred until execution.
    history = _history(problem["history"])
    epoch = problem["epoch_jd_utc"]
    if isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(float(epoch)):
        raise StudyLifecycleError("scheduled-resources epoch_jd_utc must be finite.")
    if not math.isclose(float(epoch), history.initial_jd_utc, abs_tol=1.0e-12, rel_tol=0.0):
        raise StudyLifecycleError("scheduled-resources epoch_jd_utc does not match history.initial_jd_utc.")
    if not isinstance(problem["activity_power_w"], Mapping) or set(problem["activity_power_w"]) != {
        "observation", "downlink",
    }:
        raise StudyLifecycleError("scheduled-resources activity_power_w must contain observation and downlink.")
    for kind, value in problem["activity_power_w"].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise StudyLifecycleError(f"scheduled-resources activity_power_w.{kind} must be finite and nonnegative.")
    from sim.spacecraft_resources import validate_resource_specs

    specs = problem["resource_specs"]
    if not isinstance(specs, Mapping):
        raise StudyLifecycleError("scheduled-resources resource_specs must be an object.")
    normalized_specs = json.loads(_encode(dict(specs)))
    try:
        _, power = validate_resource_specs(normalized_specs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StudyLifecycleError(f"Invalid scheduled-resources resource_specs: {exc}") from exc
    if not power.get("enabled", False):
        raise StudyLifecycleError("scheduled-resources resource_specs.power.enabled must be true.")
    if power.get("load_schedule"):
        raise StudyLifecycleError(
            "scheduled-resources resource_specs.power.load_schedule cannot be supplied; "
            "activity windows own the aggregate schedule."
        )
    attitude_mode = problem.get("attitude_mode", "history")
    if attitude_mode not in {"history", "identity"}:
        raise StudyLifecycleError("scheduled-resources attitude_mode must be history or identity.")
    if attitude_mode == "history" and history.attitude_quat_bn is None:
        raise StudyLifecycleError(
            "scheduled-resources history requires explicit attitude evidence or attitude_mode='identity'."
        )
    selected_asset_id = problem.get("asset_id", history.object_id)
    if not isinstance(selected_asset_id, str) or not selected_asset_id.strip():
        raise StudyLifecycleError("scheduled-resources asset_id must be a non-empty string.")
    selected_asset_id = selected_asset_id.strip()
    asset_constraints = {
        asset.asset_id: asset
        for asset in parent.assets
    }
    if selected_asset_id not in asset_constraints:
        raise StudyLifecycleError(
            f"scheduled-resources asset_id {selected_asset_id!r} is absent from the mission schedule."
        )
    if selected_asset_id != history.object_id:
        raise StudyLifecycleError("scheduled-resources asset_id must match history.asset_id.")
    parent_initial_storage = float(asset_constraints[selected_asset_id].initial_storage_bytes)
    if "initial_storage_bytes" not in problem:
        problem["initial_storage_bytes"] = parent_initial_storage
    else:
        supplied_initial_storage = problem["initial_storage_bytes"]
        if (
            isinstance(supplied_initial_storage, bool)
            or not isinstance(supplied_initial_storage, (int, float))
            or not math.isfinite(float(supplied_initial_storage))
            or supplied_initial_storage < 0
        ):
            raise StudyLifecycleError("scheduled-resources initial_storage_bytes must be finite and nonnegative.")
        if not math.isclose(
            float(supplied_initial_storage), parent_initial_storage,
            abs_tol=1.0e-12, rel_tol=0.0,
        ):
            raise StudyLifecycleError(
                "scheduled-resources initial_storage_bytes must match the selected mission asset."
            )
    problem["asset_id"] = selected_asset_id
    delivery_deadlines = problem.get("delivery_deadlines_s")
    if delivery_deadlines is not None:
        if not isinstance(delivery_deadlines, Mapping):
            raise StudyLifecycleError("scheduled-resources delivery_deadlines_s must be an object.")
        opportunities_by_id = {
            opportunity.opportunity_id: opportunity for opportunity in parent.opportunities
        }
        for opportunity_id, deadline in delivery_deadlines.items():
            if not isinstance(opportunity_id, str) or not opportunity_id.strip():
                raise StudyLifecycleError("scheduled-resources delivery deadline keys must be non-empty strings.")
            opportunity = opportunities_by_id.get(opportunity_id)
            if opportunity is None:
                raise StudyLifecycleError(
                    f"scheduled-resources delivery deadline names unknown opportunity {opportunity_id!r}."
                )
            if opportunity.asset_id != selected_asset_id:
                raise StudyLifecycleError(
                    f"scheduled-resources delivery deadline for {opportunity_id!r} belongs to a different asset."
                )
            if (
                isinstance(deadline, bool) or not isinstance(deadline, (int, float))
                or not math.isfinite(float(deadline))
            ):
                raise StudyLifecycleError(
                    f"scheduled-resources delivery_deadlines_s.{opportunity_id} must be finite."
                )
            if float(deadline) < float(opportunity.end_s) - 1.0e-12:
                raise StudyLifecycleError(
                    f"scheduled-resources delivery_deadlines_s.{opportunity_id} must not precede the opportunity end."
                )
    if "default_delivery_deadline_s" in problem:
        default_deadline = problem["default_delivery_deadline_s"]
        if (
            isinstance(default_deadline, bool) or not isinstance(default_deadline, (int, float))
            or not math.isfinite(float(default_deadline))
        ):
            raise StudyLifecycleError("scheduled-resources default_delivery_deadline_s must be finite.")
        if parent.require_observation_delivery_by_horizon and not math.isclose(
            float(default_deadline), float(parent.horizon_end_s),
            abs_tol=1.0e-12, rel_tol=0.0,
        ):
            raise StudyLifecycleError(
                "scheduled-resources default_delivery_deadline_s must match the mission horizon."
            )
    elif parent.require_observation_delivery_by_horizon:
        problem["default_delivery_deadline_s"] = float(parent.horizon_end_s)
    if "sun_pos_eci_km" in problem:
        sun = problem["sun_pos_eci_km"]
        if (
            not isinstance(sun, (list, tuple)) or len(sun) != 3
            or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)) for item in sun)
        ):
            raise StudyLifecycleError("scheduled-resources sun_pos_eci_km must be three finite numbers.")
    if "environment" in problem and not isinstance(problem["environment"], Mapping):
        raise StudyLifecycleError("scheduled-resources environment must be an object.")
    initial_storage = problem.get("initial_storage_bytes", 0.0)
    if (
        isinstance(initial_storage, bool) or not isinstance(initial_storage, (int, float))
        or not math.isfinite(float(initial_storage)) or initial_storage < 0
    ):
        raise StudyLifecycleError("scheduled-resources initial_storage_bytes must be finite and nonnegative.")
    history_end_s = float(history.times_s[-1])
    if history.max_gap_s is not None and any(
        float(following) - float(previous) > float(history.max_gap_s) + 1.0e-12
        for previous, following in zip(history.times_s, history.times_s[1:])
    ):
        raise StudyLifecycleError(
            "scheduled-resources history contains a gap larger than its declared max_gap_s."
        )
    deadline_values = [float(value) for value in (delivery_deadlines or {}).values()]
    if "default_delivery_deadline_s" in problem:
        deadline_values.append(float(problem["default_delivery_deadline_s"]))
    if any(value > history_end_s + 1.0e-12 for value in deadline_values):
        raise StudyLifecycleError(
            "scheduled-resources delivery deadlines lie outside the retained history."
        )

    def _read_schedule(path: Path) -> dict[str, Any]:
        candidate = path / "mission_schedule_summary.json"
        if not candidate.is_file() or candidate.is_symlink():
            raise StudyLifecycleError("Mission schedule product is missing its retained summary.")
        value = json.loads(read_regular_file_nofollow(candidate, min_bytes=1, max_bytes=MAX_STUDY_EVIDENCE_BYTES))
        if not isinstance(value, dict):
            raise StudyLifecycleError("Mission schedule summary must be a JSON object.")
        return value

    def run(destination: Path, products: dict[str, Path]) -> dict[str, Any]:
        from .scheduled_resources import (
            assess_scheduled_resources,
            write_scheduled_resource_artifacts,
        )

        schedule_dir = products[parent_id]
        schedule = _read_schedule(schedule_dir)
        kwargs = {
            "activity_power_w": problem["activity_power_w"],
        }
        for name in (
            "asset_id", "attitude_mode", "sun_pos_eci_km", "initial_storage_bytes",
            "delivery_deadlines_s", "default_delivery_deadline_s", "environment",
        ):
            if name in problem:
                kwargs[name] = problem[name]
        result = assess_scheduled_resources(
            schedule_dir,
            history,
            problem["resource_specs"],
            **kwargs,
        )
        evidence = result.to_evidence()
        schedule_digest = schedule.get("schedule_semantic_sha256")
        if not isinstance(schedule_digest, str) or len(schedule_digest) != 64:
            raise StudyLifecycleError("Mission schedule summary has no semantic digest.")
        if evidence.get("source_product_sha256s") != [schedule_digest]:
            raise StudyLifecycleError("scheduled-resources evidence does not bind the exact mission schedule.")
        destination.mkdir(parents=True, exist_ok=True)
        # Keep the owner's complete content-addressed packet alongside the
        # lifecycle envelope.  The envelope is intentionally narrow for graph
        # verification; this packet is the replay/review surface for the
        # retained resource history, activity ledger, and artifact receipts.
        write_scheduled_resource_artifacts(result, destination / "resources")
        (destination / "mission_schedule_summary.json").write_bytes(_encode(schedule))
        (destination / "scheduled_resources_evidence.json").write_bytes(_encode(evidence))
        return evidence

    return _Step(problem, run, {"activities": len(parent.opportunities)})


def _target(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .trajectory_targeting import TrajectoryTargetingProblem, solve_trajectory_target, trajectory_resource_plan

    problem = TrajectoryTargetingProblem.from_mapping(raw["problem"])
    plan = trajectory_resource_plan(problem, solve=True, max_step_budget=_MAX_NOMINAL_STEPS)
    if plan["nominal_steps"] > _MAX_NOMINAL_STEPS:
        raise StudyLifecycleError("Targeting exceeds the local nominal step budget.")
    return _Step(problem, lambda *_: solve_trajectory_target(problem), plan)


def _conjunction(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .conjunction_workflow import ConjunctionAssessmentProblem, assess_conjunction

    problem = ConjunctionAssessmentProblem.from_mapping(raw["problem"])
    count = 2 + len(problem.screening_objects) + len(problem.avoidance_candidates)
    steps = math.ceil(problem.duration_s / problem.propagation.step_s) * count
    if steps > _MAX_NOMINAL_STEPS:
        raise StudyLifecycleError("Conjunction exceeds the local nominal step budget.")
    return _Step(problem, lambda *_: assess_conjunction(problem), {"nominal_steps": steps})


def _lifetime(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .orbit_lifetime import OrbitLifetimeProblem, assess_orbit_lifetime

    problem = OrbitLifetimeProblem.from_mapping(raw["problem"])
    return _Step(problem, lambda *_: assess_orbit_lifetime(problem).summary,
                 {"integration_steps": math.ceil(problem.duration_s / problem.integration_step_s)})


def _constellation(raw: dict, parents: dict[str, _Step]) -> _Step:
    from .constellation_design import ConstellationDesignProblem, solve_constellation_design

    problem = ConstellationDesignProblem.from_mapping(raw["problem"])
    return _Step(problem, lambda *_: solve_constellation_design(problem).evidence, {"designs": len(problem.designs)})


_AERO_METRIC_UNITS = {
    "plane_change_deg": "deg",
    "plane_error_deg": "deg",
    "fuel_kg": "kg",
    "remaining_kg": "kg",
    "delta_v_m_s": "m/s",
    "recovery_dv_m_s": "m/s",
    "coast_min_km": "km",
    "coast_max_km": "km",
    "peri_km": "km",
    "peak_flux_w_m2": "W/m^2",
    "peak_temp_k": "K",
    "duration_s": "s",
}

# These fields describe the maneuver strategy under comparison.  Every other
# resolved case field is a matched physical assumption, including vehicle
# definition, initial-state values, perturbations, limits, resource reserves,
# and numerical fidelity controls.
_AERO_STRATEGY_VARIATION_FIELDS = frozenset({
    "mode", "entry_dv_m_s", "bank_deg", "alpha_deg", "restore_each", "hold_bank",
    "delay_s", "alpha_exit_deg",
})


def _aero_config_differences(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], *, prefix: str = ""
) -> list[str]:
    """Return resolved physical-assumption differences between two cases."""

    differences: list[str] = []
    keys = sorted(set(baseline) | set(candidate))
    for key in keys:
        if not prefix and key in _AERO_STRATEGY_VARIATION_FIELDS:
            continue
        name = f"{prefix}.{key}" if prefix else key
        if key not in baseline or key not in candidate:
            differences.append(name)
            continue
        left, right = baseline[key], candidate[key]
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            differences.extend(_aero_config_differences(left, right, prefix=name))
        elif left != right:
            differences.append(name)
    return differences


def _aero_metric_availability(config: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return explicit availability for every scalar atmospheric metric."""

    declared = summary.get("metric_availability")
    result: dict[str, dict[str, Any]] = {}
    for metric, units in _AERO_METRIC_UNITS.items():
        item = declared.get(metric) if isinstance(declared, Mapping) else None
        if isinstance(item, Mapping):
            status = str(item.get("status", "")).strip().lower()
            reason = item.get("reason")
            if status in {"available", "evaluated", "measured"}:
                status = "evaluated"
            elif status in {"not_evaluated", "disabled", "unavailable"}:
                status = "not_evaluated"
            elif status not in {"missing", "out_of_domain", "failed", "insufficient"}:
                status = "missing"
            normalized = {"status": status, "units": str(item.get("units", units))}
            if reason is not None:
                normalized["reason"] = str(reason)
            result[metric] = normalized
            continue
        if metric not in summary:
            result[metric] = {"status": "missing", "units": units, "reason": "field_absent"}
        elif metric == "peak_temp_k" and (
            str(config.get("fidelity", "screen")) != "full" or not bool(config.get("thermal", True))
        ):
            reason = "screen_fidelity" if str(config.get("fidelity", "screen")) != "full" else "thermal_disabled"
            result[metric] = {"status": "not_evaluated", "units": units, "reason": reason}
        else:
            result[metric] = {"status": "evaluated", "units": units}
    return result


def _aero_metric_is_available(availability: Mapping[str, Any], metric: str) -> bool:
    item = availability.get(metric)
    return isinstance(item, Mapping) and str(item.get("status", "")) in {"available", "evaluated"}


def _check_comparison_fields(value: Mapping[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise StudyLifecycleError(f"aero-comparison {field} has unknown fields: {', '.join(unknown)}.")


def _aero_comparison_objective(raw: Any) -> tuple[str, str]:
    """Normalize the deliberately small objective language for v1."""

    if raw is None:
        raw = {"quantity": "fuel_kg", "sense": "minimize"}
    if isinstance(raw, str):
        quantity, sense = raw, "minimize"
    elif isinstance(raw, Mapping):
        _check_comparison_fields(raw, {"quantity", "sense"}, "objective")
        quantity = raw.get("quantity", "fuel_kg")
        sense = raw.get("sense", "minimize")
    else:
        raise StudyLifecycleError("aero-comparison objective must be a string or object.")
    if quantity != "fuel_kg" or sense != "minimize":
        raise StudyLifecycleError("aero-comparison currently supports only fuel_kg minimize.")
    return str(quantity), str(sense)


def _aero_pass(raw: dict, parents: dict[str, _Step]) -> _Step:
    """Prepare the bounded atmospheric-pass evidence adapter."""
    from .aero_mission import run_case, validate_case

    _document(raw, {"problem"}, "aero-pass inputs")
    problem = raw["problem"]
    if not isinstance(problem, dict) or set(problem) != {"config"}:
        raise StudyLifecycleError("aero-pass problem must contain exactly one config object.")
    config = validate_case(problem["config"])
    if not isinstance(config, Mapping):
        raise StudyLifecycleError("aero-pass validation must return a mapping.")
    config = json.loads(_encode(config))
    problem_digest = _digest(config)
    fidelity = str(config.get("fidelity", "screen"))
    passes = int(config.get("passes", 1))
    nominal_steps = (30_000 if fidelity == "full" else 3_000) * max(1, passes)
    if nominal_steps > _MAX_NOMINAL_STEPS:
        raise StudyLifecycleError("aero-pass exceeds the local nominal step budget.")

    def run(destination, products):
        result = run_case(config)
        if not isinstance(result, Mapping):
            raise StudyLifecycleError("aero-pass runner must return a mapping.")
        summary = result.get("summary")
        samples = result.get("samples", [])
        if not isinstance(summary, Mapping) or not isinstance(samples, list):
            raise StudyLifecycleError("aero-pass runner must return summary and samples.")
        summary = json.loads(_encode(summary))
        samples = json.loads(_encode(samples))
        raw_status = str(summary.get("status", "")).strip()
        status = "completed" if bool(summary.get("feasible")) and raw_status == "completed" else (
            "infeasible" if raw_status in {"fuel_exhausted", "lost_altitude"} else "inconclusive"
        )
        summary["source_status"] = raw_status
        summary["status"] = status
        summary["feasible"] = bool(summary.get("feasible")) and status == "completed"
        metric_availability = _aero_metric_availability(config, summary)
        result_digest = _digest({"summary": summary, "samples": samples})
        evidence = {
            "schema_version": "oel.aero_pass_evidence.v1",
            "status": status,
            "analysis_id": "bounded_atmospheric_pass_v1",
            "input_semantic_sha256": problem_digest,
            "problem_sha256": problem_digest,
            "execution_sha256": _digest({"problem_sha256": problem_digest, "result_semantic_sha256": result_digest}),
            "result_semantic_sha256": result_digest,
            "summary": summary,
            "metric_availability": metric_availability,
            "sample_count": len(samples),
            "samples_digest": _digest(samples),
            "samples": samples,
            "resources": {"fidelity": fidelity, "passes": passes, "nominal_step_budget": nominal_steps},
            "claim_limits": [
                "Bounded OEL atmospheric-pass adapter evidence is model-dependent.",
                "It is not flight qualification or an operational recommendation.",
            ],
        }
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_bytes(_encode(config))
        (destination / "samples.json").write_bytes(_encode(samples))
        return evidence

    return _Step(config, run, {"nominal_steps": nominal_steps, "passes": passes})


def _aero_comparison(raw: dict, parents: dict[str, _Step]) -> _Step:
    """Run a deterministic comparison of two to eight bounded atmospheric cases."""
    from .aero_mission import run_case, validate_case

    _document(raw, {"problem"}, "aero-comparison inputs")
    problem = raw["problem"]
    if not isinstance(problem, dict) or "cases" not in problem:
        raise StudyLifecycleError("aero-comparison problem must contain cases.")
    _check_comparison_fields(problem, {"cases", "objective"}, "problem")
    cases = problem["cases"]
    if not isinstance(cases, list) or len(cases) < 2 or len(cases) > 8:
        raise StudyLifecycleError("aero-comparison cases must contain 2 to 8 cases.")
    objective_quantity, objective_sense = _aero_comparison_objective(problem.get("objective"))
    normalized: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, item in enumerate(cases):
        if not isinstance(item, Mapping):
            raise StudyLifecycleError(f"aero-comparison case {index} must be an object.")
        if "config" in item:
            _check_comparison_fields(item, {"case_id", "config"}, f"case {index}")
        case_id = item.get("case_id", f"case-{index + 1}")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise StudyLifecycleError("aero-comparison case IDs must be unique and non-empty.")
        ids.add(case_id)
        config = validate_case(item.get("config", item))
        normalized.append({"case_id": case_id, "config": json.loads(_encode(config))})
    baseline = normalized[0]["config"]
    if baseline.get("mode") != "direct":
        raise StudyLifecycleError("aero-comparison first case must be the direct-propulsion baseline.")
    for item in normalized[1:]:
        config = item["config"]
        mismatches = _aero_config_differences(baseline, config)
        if mismatches:
            raise StudyLifecycleError(
                "aero-comparison cases must match resolved physical fields. "
                f"Differences: {', '.join(mismatches)}."
            )
    if parents:
        if len(parents) != 1:
            raise StudyLifecycleError("aero-comparison accepts at most one upstream aero_pass.")
        parent = next(iter(parents.values()))
        parent_config = parent.problem if isinstance(parent.problem, Mapping) else None
        if not isinstance(parent_config, Mapping) or _digest(parent_config) != _digest(baseline):
            raise StudyLifecycleError("Upstream aero_pass must bind the comparison baseline configuration.")
    problem_digest = _digest(
        {"cases": normalized, "objective": {"quantity": objective_quantity, "sense": objective_sense}}
    )

    def run(destination, products):
        records = []
        for item in normalized:
            result = run_case(item["config"])
            summary = result.get("summary") if isinstance(result, Mapping) else None
            samples = result.get("samples", []) if isinstance(result, Mapping) else []
            if not isinstance(summary, Mapping):
                raise StudyLifecycleError("aero-comparison case runner must return summary.")
            if not isinstance(samples, list):
                raise StudyLifecycleError("aero-comparison case runner samples must be an array.")
            summary = json.loads(_encode(summary))
            samples = json.loads(_encode(samples))
            raw_status = str(summary.get("status", "")).strip()
            status = "completed" if bool(summary.get("feasible")) and raw_status == "completed" else (
                "infeasible" if raw_status in {"fuel_exhausted", "lost_altitude"} else "inconclusive"
            )
            summary["source_status"] = raw_status
            summary["status"] = status
            summary["feasible"] = bool(summary.get("feasible")) and status == "completed"
            case_result_digest = _digest({"summary": summary, "samples": samples})
            availability = _aero_metric_availability(item["config"], summary)
            reasons: list[str] = []
            if not bool(summary.get("feasible")):
                reasons.append("runner_infeasible")
            if str(summary.get("status", "")) != "completed":
                reasons.append("runner_status_not_completed")
            if not _aero_metric_is_available(availability, objective_quantity):
                reasons.append(f"objective_{availability[objective_quantity]['status']}")
            records.append(
                {
                    "case_id": item["case_id"],
                    "summary": summary,
                    "metric_availability": availability,
                    "runner_feasible": bool(summary.get("feasible")),
                    "eligible": not reasons,
                    "eligibility_reasons": reasons,
                    "config_sha256": _digest(item["config"]),
                    "result_semantic_sha256": case_result_digest,
                    "samples_digest": _digest(samples),
                }
            )
        baseline_feasible = bool(records[0]["eligible"])
        feasible = [r for r in records if bool(r["eligible"])]
        ordered = sorted(feasible, key=lambda r: float(r["summary"][objective_quantity]))
        best = ordered[0] if ordered else None
        baseline_fuel = float(records[0]["summary"][objective_quantity]) if baseline_feasible else None
        best_fuel = float(best["summary"][objective_quantity]) if best else None
        savings = baseline_fuel - best_fuel if baseline_fuel is not None and best_fuel is not None else None
        if baseline_feasible and len(feasible) == 1:
            # The baseline is a valid reference, but there is no alternate
            # candidate against which a saving can be measured.
            savings = None
            disposition = "baseline_only_eligible"
        elif baseline_feasible:
            disposition = "completed" if best is not None else "no_eligible_candidate"
        elif best is not None:
            disposition = "baseline_infeasible_alternative_found"
        else:
            disposition = "no_eligible_candidate"
        comparison = {
            "case_count": len(records),
            "feasible_case_count": len(feasible),
            "eligible_case_count": len(feasible),
            "baseline_case_id": records[0]["case_id"],
            "baseline_feasible": baseline_feasible,
            "best_case_id": None if best is None else best["case_id"],
            "objective_quantity": objective_quantity,
            "objective_sense": objective_sense,
            "best_fuel_kg": best_fuel,
            "fuel_savings_kg": savings,
            "fuel_savings_percent": (
                100.0 * savings / baseline_fuel
                if savings is not None and baseline_fuel and baseline_fuel > 0
                else None
            ),
            "disposition": disposition,
        }
        status = "completed" if baseline_feasible and best is not None else ("infeasible" if best is None else "inconclusive")
        result_digest = _digest({"case_results": records, "comparison": comparison})
        evidence = {
            "schema_version": "oel.aero_comparison_evidence.v1",
            "comparison_schema_version": "oel.aero_comparison_result.v2",
            "status": status,
            "analysis_id": "bounded_atmospheric_comparison_v1",
            "input_semantic_sha256": problem_digest,
            "problem_sha256": problem_digest,
            "execution_sha256": _digest({"problem_sha256": problem_digest, "result_semantic_sha256": result_digest}),
            "result_semantic_sha256": result_digest,
            "case_results": records,
            "comparison": comparison,
            "resources": {"case_count": len(records)},
            "source_product_sha256s": [],
            "claim_limits": [
                "Comparison ranks only the supplied bounded cases.",
                "It does not establish global optimality or flight readiness.",
            ],
        }
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "cases.json").write_bytes(_encode(normalized))
        return evidence

    def bind_result(result: dict[str, Any], completed: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
        bound = dict(result)
        source_digests: list[str] = []
        if parents:
            for parent in parents:
                if parent not in completed:
                    raise StudyLifecycleError(f"Missing completed upstream aero_pass {parent!r}.")
                upstream = completed[parent]
                if upstream.get("problem_sha256") != _digest(baseline):
                    raise StudyLifecycleError("Upstream aero_pass problem digest does not match comparison baseline.")
                cases = bound.get("case_results")
                if not isinstance(cases, list) or not cases:
                    raise StudyLifecycleError("Comparison has no case result for upstream binding.")
                upstream_result_digest = upstream.get("result_semantic_sha256")
                if cases[0].get("result_semantic_sha256") != upstream_result_digest:
                    raise StudyLifecycleError("Upstream aero_pass result does not match the comparison baseline result.")
                source_digests.append(str(upstream_result_digest))
        bound["source_product_sha256s"] = sorted(set(source_digests))
        return bound

    return _Step(normalized, run, {"cases": len(normalized)}, bind_result)


# This is a narrower execution allowlist than the set of importable evidence
# schemas. Never treat a lifecycle capability or a dependency alone as a runner.
def _standalone(prepare):
    def validate(raw, parents):
        _document(raw, {"problem"}, "standalone inputs")
        if parents:
            raise StudyLifecycleError("This local adapter takes no upstream products.")
        return prepare(raw, parents)

    return validate


_RUNNERS = {
    "mission_scheduling": _standalone(_schedule),
    "spacecraft_power": _power,
    "scheduled_resources": _scheduled_resources,
    "trajectory_targeting": _standalone(_target),
    "conjunction_assessment": _standalone(_conjunction),
    "orbit_lifetime": _standalone(_lifetime),
    "constellation_design": _standalone(_constellation),
    "aero_pass": _aero_pass,
    "aero_comparison": _aero_comparison,
}


def study_execution_catalog() -> dict[str, Any]:
    """Expose the exact supported products and their input bindings."""
    graph = capability_catalog()
    return {
        name: {**CAPABILITY_CONTRACTS[name], **graph[name], "local_execution": name in _RUNNERS}
        for name in sorted(graph)
    }


def _check_backend(capability: str, problem: Any) -> None:
    if capability == "mission_scheduling":
        require_native_capability("mission_scheduling.exact_search")
    elif capability == "conjunction_assessment":
        require_native_capability("conjunction.geometry")
    elif capability == "trajectory_targeting":
        require_native_capability("targeting.rollouts")
    elif capability == "constellation_design" and problem.propagation.get("numeric_backend", "rust") == "rust":
        require_native_capability("onp.core")
    elif capability == "orbit_lifetime" and problem.numeric_backend == "rust":
        from .rust_numeric import require_native

        require_native("ONPForceContext.rk4", "ONPStageContext")
    elif capability == "spacecraft_power" and problem.numeric_backend == "rust":
        from .rust_numeric import require_native

        require_native("ONPEnvironmentContext.analytic_sun_km")


def _prepare(document: Mapping[str, Any], *, check_backend: bool = True):
    payload = _encode(document)
    if len(payload) > MAX_STUDY_EVIDENCE_BYTES:
        raise StudyLifecycleError("Local execution document exceeds the study byte limit.")
    # Detach nested objects from caller-owned mutable mappings.
    data = json.loads(payload)
    _document(data, {"schema_version", "request", "plan", "claims", "inputs"}, "execution document")
    if data["schema_version"] != EXECUTION_SCHEMA:
        raise StudyLifecycleError("Unsupported local study execution schema.")
    request = StudyRequest.from_mapping(data["request"])
    plan = StudyPlan.from_mapping(data["plan"], request)
    claims = StudyClaims.from_mapping(data["claims"], request, plan)
    steps = plan.to_dict()["steps"]
    by_id = {step["step_id"]: step for step in steps}
    _document(data["inputs"], set(by_id), "execution inputs")
    prepared: dict[str, _Step] = {}
    for key in validate_capability_graph(steps):
        step = by_id[key]
        capability = step["capability"]
        if capability not in _RUNNERS:
            raise StudyLifecycleError(f"No local execution adapter for {capability}.")
        parents = {name: prepared[name] for name in step["depends_on"]}
        raw = data["inputs"][key]
        try:
            prepared[key] = _RUNNERS[capability](raw, parents)
            if check_backend:
                _check_backend(capability, prepared[key].problem)
        except (ValueError, OverflowError, TypeError, KeyError, NumericCapabilityError) as exc:
            raise StudyLifecycleError(f"Invalid inputs for step {key}: {exc}") from exc
    report = {
        "study_id": request.to_dict()["study_id"],
        "execution_sha256": _digest(data),
        "order": list(prepared),
        "estimates": {key: step.estimates for key, step in prepared.items()},
    }
    return data, request, plan, claims, prepared, report


def preflight_study_execution(document: Mapping[str, Any]) -> dict[str, Any]:
    """Validate every problem and producer/consumer combination without executing."""
    return {"status": "valid", **_prepare(document)[-1]}


def _product_step_ids(plan: StudyPlan) -> tuple[str, ...]:
    return tuple(str(step["step_id"]) for step in plan.to_dict()["steps"])


def _product_tree_digest(root: Path) -> str:
    """Return a bounded receipt over one retained product directory."""

    if root.is_symlink() or not root.is_dir():
        raise StudyLifecycleError(f"Retained product must be a regular directory: {root}.")
    records: list[dict[str, Any]] = []
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in sorted((*directories, *files)):
            candidate = current_path / name
            if candidate.is_symlink():
                raise StudyLifecycleError(f"Retained product contains a symbolic link: {candidate}.")
            if not candidate.is_dir() and not candidate.is_file():
                raise StudyLifecycleError(f"Retained product contains a non-regular artifact: {candidate}.")
        for name in sorted(files):
            candidate = current_path / name
            relative = candidate.relative_to(root).as_posix()
            try:
                content = read_regular_file_nofollow(
                    candidate, max_bytes=_MAX_PRODUCT_ARTIFACT_BYTES, min_bytes=0
                )
            except OSError as exc:
                raise StudyLifecycleError(
                    f"Could not safely read retained product artifact {relative}: {exc}"
                ) from exc
            records.append({
                "path": relative,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
    records.sort(key=lambda item: str(item["path"]))
    return _digest(records)


def _copy_product_tree(source: Path, destination: Path) -> None:
    """Copy a built-in adapter product after rejecting links and special files."""

    if source.is_symlink():
        raise StudyLifecycleError(f"Adapter product must not be a symbolic link: {source}.")
    if not source.exists():
        destination.mkdir(parents=True)
        return
    if not source.is_dir():
        raise StudyLifecycleError(f"Adapter product must be a directory: {source}.")
    # Inspect before copying so a symlink cannot be followed by copytree.
    _product_tree_digest(source)
    shutil.copytree(source, destination, symlinks=False)
    _product_tree_digest(destination)


def _retain_products(
    products: Mapping[str, Path], plan: StudyPlan, destination: Path
) -> Path:
    """Publish every step product under a stable execution-relative path."""

    if destination.exists() or destination.is_symlink():
        raise StudyLifecycleError(f"Retained product root already exists: {destination}.")
    destination.mkdir(parents=True)
    for step_id in _product_step_ids(plan):
        source = products.get(step_id)
        target = destination / step_id
        if source is None:
            target.mkdir()
        else:
            _copy_product_tree(source, target)
    return destination


def _inspect_retained_products(
    root: Path, plan: StudyPlan, study_root: Path
) -> dict[str, dict[str, Any]] | None:
    """Verify retained products and bind scheduled-resource packets to study evidence."""

    products_root = root / "products"
    if not products_root.exists() and not products_root.is_symlink():
        return None
    if products_root.is_symlink() or not products_root.is_dir():
        raise StudyLifecycleError("Execution products must be a regular directory.")
    expected_ids = set(_product_step_ids(plan))
    actual_ids = {item.name for item in products_root.iterdir()}
    if actual_ids != expected_ids:
        raise StudyLifecycleError("Execution product inventory does not match the study plan.")

    receipts: dict[str, dict[str, Any]] = {}
    for step in plan.to_dict()["steps"]:
        step_id = str(step["step_id"])
        capability = str(step["capability"])
        product = products_root / step_id
        tree_sha256 = _product_tree_digest(product)
        record: dict[str, Any] = {"tree_sha256": tree_sha256}
        if capability == "scheduled_resources":
            resource_root = product / "resources"
            try:
                from .scheduled_resources import inspect_scheduled_resource_artifacts

                resource_report = inspect_scheduled_resource_artifacts(resource_root)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise StudyLifecycleError(
                    f"Retained scheduled-resource product for {step_id!r} failed verification: {exc}"
                ) from exc
            packet_path = product / "scheduled_resources_evidence.json"
            if packet_path.is_symlink() or not packet_path.is_file():
                raise StudyLifecycleError(
                    f"Retained scheduled-resource product for {step_id!r} is missing its lifecycle envelope."
                )
            packet = read_execution_document(packet_path)
            study_packet = read_execution_document(study_root / "evidence" / f"{step_id}.json")
            if _encode(packet) != _encode(study_packet):
                raise StudyLifecycleError(
                    f"Retained scheduled-resource lifecycle envelope for {step_id!r} differs from the study."
                )
            for field in (
                "asset_id",
                "schedule_semantic_sha256",
                "history_semantic_sha256",
                "resource_specs_sha256",
                "resource_problem_sha256",
                "problem_semantic_sha256",
                "result_semantic_sha256",
            ):
                if resource_report.get(field) != packet.get(field):
                    raise StudyLifecycleError(
                        f"Retained scheduled-resource {field} does not bind its lifecycle envelope."
                    )
            manifest_path = resource_root / "scheduled_resources_manifest.json"
            try:
                manifest_content = read_regular_file_nofollow(
                    manifest_path, max_bytes=_MAX_PRODUCT_ARTIFACT_BYTES, min_bytes=1
                )
            except OSError as exc:
                raise StudyLifecycleError(
                    f"Could not safely read retained scheduled-resource manifest: {exc}"
                ) from exc
            record.update({
                "resource_result_semantic_sha256": resource_report["result_semantic_sha256"],
                "resource_manifest_sha256": hashlib.sha256(manifest_content).hexdigest(),
            })
        receipts[step_id] = record
    return receipts


def execute_study(document: Mapping[str, Any], output_dir: str | Path, *, expected_sha256: str) -> dict[str, Any]:
    """Explicitly execute one preflighted graph in dependency order and publish atomically."""
    data, request, plan, claims, prepared, report = _prepare(document)
    if expected_sha256 != report["execution_sha256"]:
        raise StudyLifecycleError("Execution digest mismatch. Preflight the exact inputs first.")
    output = Path(output_dir).expanduser()
    if output.is_symlink() or output.exists():
        raise StudyLifecycleError("Execution output must be a new directory.")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".study-") as temp:
        root = Path(temp)
        products: dict[str, Path] = {}
        sources: dict[str, Path] = {}
        completed_results: dict[str, dict[str, Any]] = {}
        for i, (key, adapter) in enumerate(prepared.items()):
            target = root / f"product-{i}"
            try:
                result = adapter.run(target, products)
                if adapter.bind_result is not None:
                    result = adapter.bind_result(result, completed_results)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                raise StudyLifecycleError(f"Step {key} could not produce evidence: {exc}") from exc
            source = root / f"evidence-{i}.json"
            source.write_bytes(_encode(result))
            sources[key] = source
            products[key] = target
            completed_results[key] = result
        published = root / "execution"
        published.mkdir()
        bundle = build_study_bundle(request, plan, claims, sources, published / "study")
        inspection = inspect_study_bundle(bundle.output_dir)
        _retain_products(products, plan, published / "products")
        product_receipts = _inspect_retained_products(published, plan, published / "study")
        receipt = {
            "schema_version": RECEIPT_SCHEMA, **report,
            "bundle_semantic_sha256": inspection["bundle_semantic_sha256"],
            "product_receipts": product_receipts,
        }
        (published / "execution.json").write_bytes(_encode(data))
        (published / "receipt.json").write_bytes(_encode(receipt))
        if output.exists() or output.is_symlink():
            raise StudyLifecycleError("Execution output appeared during execution.")
        os.rename(published, output)
    return {
        "status": "completed",
        "receipt": receipt,
        "study": inspection,
        "products": str(output / "products"),
    }


def verify_study_execution(output_dir: str | Path) -> dict[str, Any]:
    """Verify inputs, receipt, evidence and assertions without running a solver."""
    root = Path(output_dir).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise StudyLifecycleError("Expected exactly the local execution document, receipt and study.")
    root_entries = {p.name for p in root.iterdir()}
    if root_entries not in (
        {"execution.json", "receipt.json", "study"},
        {"execution.json", "receipt.json", "study", "products"},
    ):
        raise StudyLifecycleError("Expected exactly the local execution document, receipt, study and products.")
    document = read_execution_document(root / "execution.json")
    receipt = read_execution_document(root / "receipt.json")
    _, request, plan, claims, _, report = _prepare(document, check_backend=False)
    study = inspect_study_bundle(root / "study")
    product_receipts = _inspect_retained_products(root, plan, root / "study")
    for key, record in (("request", request), ("plan", plan), ("claims", claims)):
        if study[f"{key}_sha256"] != _digest(record.to_dict()):
            raise StudyLifecycleError(f"Execution {key} does not match the retained study.")
    expected = {
        "schema_version": RECEIPT_SCHEMA, **report,
        "bundle_semantic_sha256": study["bundle_semantic_sha256"],
    }
    if product_receipts is not None:
        expected["product_receipts"] = product_receipts
    if _encode(receipt) != _encode(expected):
        raise StudyLifecycleError("Execution receipt does not match retained inputs or evidence.")
    return {
        "status": "verified",
        "receipt": receipt,
        "study": study,
        "products": None if product_receipts is None else str(root / "products"),
    }


def recompute_study_execution(
    source: str | Path, output_dir: str | Path, *, expected_sha256: str,
) -> dict[str, Any]:
    """Run the reviewed inputs again, retaining both sets of domain summaries."""
    root = Path(source).expanduser()
    original = verify_study_execution(root)
    if original["receipt"]["execution_sha256"] != expected_sha256:
        raise StudyLifecycleError("Execution digest mismatch. Review the retained inputs first.")
    fresh = execute_study(read_execution_document(root / "execution.json"), output_dir, expected_sha256=expected_sha256)
    comparison = compare_study_bundles(root / "study", Path(output_dir).expanduser() / "study")
    if comparison["left_bundle_semantic_sha256"] != original["receipt"]["bundle_semantic_sha256"]:
        raise StudyLifecycleError("Original study changed during recomputation.")
    if comparison["right_bundle_semantic_sha256"] != fresh["receipt"]["bundle_semantic_sha256"]:
        raise StudyLifecycleError("New study changed during recomputation.")
    if original["receipt"].get("product_receipts") != fresh["receipt"].get("product_receipts"):
        raise StudyLifecycleError("Retained products changed during recomputation.")
    return {**fresh, "comparison": comparison}
