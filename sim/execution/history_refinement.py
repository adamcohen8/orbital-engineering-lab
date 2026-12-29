"""Retained-history refinement for fixed scheduled-resource assessments.

The numerical owner is run at one fixed ONP integration configuration for each
level.  Only the retained ECI history is thinned before the resource owner
consumes it.  This keeps a change in the schedule result attributable to
history coverage rather than to a silently changed propagator step.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.analysis.convergence import ConvergencePlan, ConvergenceResult, run_convergence, validate_convergence_plan
from sim.analysis.history_adapters import AnalysisHistory, history_from_single_run
from sim.analysis.scheduled_resources import ScheduledResourceResult, assess_scheduled_resources
from sim.config import object_section
from sim.public_api.config import SimulationConfig
from sim.public_api.workspace import SimulationWorkspace
from sim.trajectory import TrajectoryEvent

HISTORY_REFINEMENT_SCHEMA = "oel.retained_history_refinement.v1"
HISTORY_REFINEMENT_PARAMETER = "retained_history_spacing_s"


class HistoryRefinementError(ValueError):
    """Raised when a retained-history refinement request is not supportable."""


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HistoryRefinementError(f"value is not canonical JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def _copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise HistoryRefinementError(f"value is not JSON-compatible: {exc}") from exc


def _finite(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise HistoryRefinementError(f"{field} must be finite") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise HistoryRefinementError(f"{field} must be finite and positive")
    return number


def _config_digest(config: SimulationConfig) -> str:
    """Hash physical scenario inputs while removing output-only destination."""

    value = _copy(config.to_dict())
    outputs = value.get("outputs")
    if isinstance(outputs, dict):
        outputs["output_dir"] = "<refinement-output>"
    return _digest(value)


def _events_from_payload(payload: Mapping[str, Any], *, object_id: str) -> tuple[TrajectoryEvent, ...]:
    rows = payload.get("impulsive_maneuvers", ())
    if not isinstance(rows, (list, tuple)):
        return ()
    events: list[TrajectoryEvent] = []
    for row in rows:
        if not isinstance(row, Mapping) or str(row.get("object_id")) != object_id:
            continue
        events.append(TrajectoryEvent.from_run_row(row))
    return tuple(events)


def _history_from_result(result: Any, *, object_id: str) -> AnalysisHistory:
    frames = result.payload.get("object_state_frames") or {}
    propagation = (result.payload.get("object_propagation") or {}).get(object_id) or {}
    frame = frames.get(object_id, propagation.get("state_history_frame", "eci"))
    if frame != "eci" or propagation.get("propagator_family", "ONP") != "ONP":
        raise HistoryRefinementError("Retained-history refinement requires ONP truth in canonical ECI.")
    times = np.asarray(result.time_s, dtype=float).reshape(-1)
    truth = result.truth.get(object_id)
    if truth is None:
        raise HistoryRefinementError(f"ONP result does not contain object {object_id!r}")
    states = np.asarray(truth, dtype=float)
    if states.ndim != 2 or states.shape[0] != times.size or states.shape[1] < 6:
        raise HistoryRefinementError("ONP result has no complete ECI truth history")
    config = result.config.to_dict()
    simulator = config.get("simulator", {})
    if not isinstance(simulator, Mapping) or simulator.get("initial_jd_utc") is None:
        raise HistoryRefinementError("ONP scenario requires an absolute simulator.initial_jd_utc")
    dynamics = simulator.get("dynamics", {})
    attitude_cfg = dynamics.get("attitude", {}) if isinstance(dynamics, Mapping) else {}
    attitude_enabled = bool(attitude_cfg.get("enabled", True)) if isinstance(attitude_cfg, Mapping) else True
    attitude_enabled = attitude_enabled and states.shape[1] >= 10
    return history_from_single_run(
        object_id=object_id,
        times_s=times,
        truth_state=states,
        initial_jd_utc=float(simulator["initial_jd_utc"]),
        attitude_enabled=attitude_enabled,
        state_provider_id=f"onp:{result.config.scenario_name}:{object_id}",
        product_kind="onp_completed_run",
        events=_events_from_payload(result.payload, object_id=object_id),
        frame_model=(simulator.get("frames") or {}).get("model") if isinstance(simulator.get("frames"), Mapping) else None,
        time_scale_model=(simulator.get("frames") or {}).get("time_scale_model") if isinstance(simulator.get("frames"), Mapping) else None,
    )


def retain_history(history: AnalysisHistory, spacing_s: float) -> AnalysisHistory:
    """Return exact producer samples at approximately ``spacing_s`` seconds.

    No state is interpolated or synthesized.  The initial and terminal samples
    and every event sample are retained, which makes discontinuities visible to
    the scheduled-resource owner.
    """

    spacing = _finite(spacing_s, "history spacing")
    times = history.times_s
    chosen: set[int] = {0, times.size - 1}
    # Keep the first producer sample at or after each grid crossing. Work
    # per input sample, so even a sub-ULP spacing cannot stall the clock.
    # Allow for rounding of the producer grid and the division by spacing.
    with np.errstate(over="ignore"):
        steps = (times - times[0]) / spacing
        bins = np.floor(np.nextafter(np.nextafter(steps, np.inf), np.inf))
        crossed = (bins[1:] > bins[:-1]) | (np.diff(times) >= spacing)
    chosen.update((np.flatnonzero(crossed) + 1).tolist())
    for event in history.events:
        chosen.add(int(event.sample_index))
    indices = np.array(sorted(chosen), dtype=int)
    remap = {int(old): int(new) for new, old in enumerate(indices)}
    events = tuple(replace(event, sample_index=remap[event.sample_index]) for event in history.events)
    return AnalysisHistory(
        object_id=history.object_id,
        product_kind=history.product_kind,
        state_provider_id=history.state_provider_id,
        frame=history.frame,
        initial_jd_utc=history.initial_jd_utc,
        times_s=history.times_s[indices],
        position_eci_km=history.position_eci_km[indices],
        velocity_eci_km_s=history.velocity_eci_km_s[indices],
        attitude_quat_bn=None if history.attitude_quat_bn is None else history.attitude_quat_bn[indices],
        attitude_source_kind=history.attitude_source_kind,
        attitude_provider_id=history.attitude_provider_id,
        refinement_source=f"{history.refinement_source}:retained_spacing={spacing:g}s",
        events=events,
        frame_model=history.frame_model,
        time_scale_model=history.time_scale_model,
        max_gap_s=history.max_gap_s,
    )


def _history_metric(result: ScheduledResourceResult, name: str) -> dict[str, Any]:
    summary = result.summary
    units = {
        "minimum_battery_soc": "fraction",
        "minimum_battery_soc_fraction": "fraction",
        "peak_temperature_k": "K",
        "total_unmet_energy_wh": "Wh",
        "total_served_energy_wh": "Wh",
        "data_delivered_bytes": "bytes",
        "data_produced_bytes": "bytes",
        "completed_activity_count": "count",
        "interrupted_activity_count": "count",
        "delivery_deadline_miss_count": "count",
        "feasibility": "unitless",
    }
    key = "minimum_battery_soc_fraction" if name == "minimum_battery_soc" else name
    if key not in summary or summary[key] is None:
        return {"available": False, "value": None, "units": units.get(name, "unitless"), "reason": "metric_missing"}
    value = summary[key]
    if isinstance(value, (bool, int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            return {"available": False, "value": None, "units": units.get(name, "unitless"), "reason": "nonfinite"}
    return {"available": True, "value": value, "units": units.get(name, "unitless"), "reason": ""}


def _record_for_level(
    request: Mapping[str, Any],
    plan: ConvergencePlan,
    config: SimulationConfig,
    result: Any,
    *,
    schedule: Mapping[str, Any] | str | Path,
    resource_specs: Mapping[str, Any],
    activity_power_w: Mapping[str, float],
    asset_id: str,
    attitude_mode: str,
    initial_storage_bytes: float,
    delivery_deadlines_s: Mapping[str, float] | None,
    default_delivery_deadline_s: float | None,
    environment: Mapping[str, Any] | None,
    sun_pos_eci_km: tuple[float, float, float] | list[float] | None,
    physical_base_sha256: str,
) -> dict[str, Any]:
    requested = _finite(request.get("value"), "refinement level.value")
    history = _history_from_result(result, object_id=asset_id)
    solver_times = np.diff(history.times_s)
    # A shortened terminal interval or event split cannot make the
    # producer or the retained grid finer over the rest of the history.
    solver_step = float(np.max(solver_times)) if solver_times.size else None
    if solver_step is None or requested < solver_step - 1.0e-9:
        return {
            "status": "unsupported",
            "reason": "requested_history_spacing_below_solver_step",
            "effective_resolution": None if solver_step is None else {
                "requested_parameter": plan.parameter,
                "effective_step_s": requested,
            },
            "metadata": {"physical_base_sha256": physical_base_sha256, "solver_step_s": solver_step},
            "metrics": {}, "events": [], "decision": {},
        }
    retained = retain_history(history, requested)
    actual_diffs = np.diff(retained.times_s)
    actual_min = float(np.min(actual_diffs)) if actual_diffs.size else None
    actual_max = float(np.max(actual_diffs)) if actual_diffs.size else None
    assessed = assess_scheduled_resources(
        schedule=schedule,
        history=retained,
        resource_specs=resource_specs,
        activity_power_w=activity_power_w,
        asset_id=asset_id,
        attitude_mode=attitude_mode,
        initial_storage_bytes=initial_storage_bytes,
        delivery_deadlines_s=delivery_deadlines_s,
        default_delivery_deadline_s=default_delivery_deadline_s,
        environment=environment,
        sun_pos_eci_km=sun_pos_eci_km,
    )
    metrics = {metric.name: _history_metric(assessed, metric.name) for metric in plan.metrics}
    events = [
        {
            "id": item.activity_id,
            "kind": item.disposition,
            "time_s": item.limiting_time_s if item.limiting_time_s is not None else item.end_s,
            "activity_id": item.activity_id,
        }
        for item in assessed.activities
    ]
    summary = assessed.summary
    base_problem_sha256 = _digest(
        {
            "physical_base_sha256": physical_base_sha256,
            "schedule_semantic_sha256": assessed.schedule_semantic_sha256,
            "resource_specs_sha256": assessed.resource_specs_sha256,
            "asset_id": assessed.asset_id,
        }
    )
    decision = {
        "feasibility": summary.get("feasibility"),
        "completed_activity_count": summary.get("completed_activity_count"),
        "interrupted_activity_count": summary.get("interrupted_activity_count"),
        "data_delivered_bytes": summary.get("data_delivered_bytes"),
    }
    return {
        "status": "completed",
        "metrics": metrics,
        "events": events,
        "decision": decision,
        "effective_resolution": {
            "requested_parameter": plan.parameter,
            "requested_spacing_s": requested,
            "effective_step_s": actual_max,
            "actual_min_spacing_s": actual_min,
            "actual_max_spacing_s": actual_max,
            "solver_step_s": solver_step,
            "sample_count": int(retained.times_s.size),
        },
        "metadata": {
            "physical_base_sha256": physical_base_sha256,
            "base_problem_sha256": base_problem_sha256,
            "solver_owner": "sim.public_api.workspace.SimulationWorkspace",
            "solver_step_s": solver_step,
            "history_semantic_sha256": assessed.history_semantic_sha256,
            "scheduled_resource_result_semantic_sha256": assessed.result_semantic_sha256,
            "schedule_semantic_sha256": assessed.schedule_semantic_sha256,
            "resource_problem_sha256": assessed.resource_problem_sha256,
        },
        "summary": summary,
    }


def build_scheduled_resource_history_runner(
    plan: Mapping[str, Any] | ConvergencePlan,
    scenario: SimulationConfig | Mapping[str, Any] | str | Path,
    *,
    schedule: Mapping[str, Any] | str | Path,
    resource_specs: Mapping[str, Any],
    activity_power_w: Mapping[str, float],
    asset_id: str,
    attitude_mode: str = "history",
    initial_storage_bytes: float = 0.0,
    delivery_deadlines_s: Mapping[str, float] | None = None,
    default_delivery_deadline_s: float | None = None,
    environment: Mapping[str, Any] | None = None,
    sun_pos_eci_km: tuple[float, float, float] | list[float] | None = None,
    workspace: SimulationWorkspace | None = None,
    output_root: str | Path | None = None,
) -> tuple[ConvergencePlan, Any]:
    """Build a runner that regenerates ONP histories for each retention level."""

    normalized = validate_convergence_plan(plan)
    if normalized.parameter != HISTORY_REFINEMENT_PARAMETER:
        raise HistoryRefinementError(
            f"history refinement requires parameter={HISTORY_REFINEMENT_PARAMETER!r}; got {normalized.parameter!r}"
        )
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise HistoryRefinementError("asset_id must be a non-empty string")
    active_workspace = workspace or SimulationWorkspace(allow_external_config_paths=True)
    if isinstance(scenario, SimulationConfig):
        base_config = scenario
    elif isinstance(scenario, (str, Path)):
        base_config = active_workspace.load(scenario)
    elif isinstance(scenario, Mapping):
        base_config = active_workspace.from_dict(dict(scenario))
    else:
        raise HistoryRefinementError("scenario must be a SimulationConfig, mapping, or YAML path")
    physical_base_sha256 = _config_digest(base_config)
    root_owner: tempfile.TemporaryDirectory[str] | None = None
    if output_root is None:
        root_owner = tempfile.TemporaryDirectory(prefix="oel-history-refinement-")
        root = Path(root_owner.name)
    else:
        root = Path(output_root).expanduser().resolve()
        if root.exists() and root.is_symlink():
            raise HistoryRefinementError("output_root must not be a symlink")
        root.mkdir(parents=True, exist_ok=True)

    def runner(request: Mapping[str, Any]) -> Mapping[str, Any]:
        level = str(request.get("label", "level"))
        level_dir = root / level
        if level_dir.exists():
            raise HistoryRefinementError(f"refinement output already exists: {level_dir}")
        # ``SimulationConfig.with_value`` deliberately blocks filesystem path
        # edits.  Output destinations are execution-local bookkeeping, so
        # construct a fresh validated config from the already trusted mapping.
        config_data = _copy(base_config.to_dict())
        config_data.setdefault("outputs", {})["output_dir"] = str(level_dir)
        config = SimulationConfig.from_dict(config_data)
        # Check the selected asset, since an ONP override can share a
        # scenario with OGP objects. Keep the independent result check too.
        from sim.single_run import _effective_propagation_method

        cfg = config.to_scenario_config()
        asset = object_section(cfg, asset_id)
        orbit = cfg.simulator.dynamics.get("orbit", {})
        if (
            cfg.simulator.central_body != "earth"
            or asset is None
            or not asset.enabled
            or asset.kind != "satellite"
            or str(orbit.get("model", "")).strip().lower() == "cr3bp"
            or _effective_propagation_method(cfg, asset) == "general"
        ):
            raise HistoryRefinementError("Retained-history refinement requires ONP truth in canonical ECI.")
        report = active_workspace.validate(config)
        if not bool(report.get("ok", False)):
            raise HistoryRefinementError(f"ONP scenario failed validation: {report.get('errors', [])}")
        result = active_workspace.run(config)
        return _record_for_level(
            request, normalized, config, result, schedule=schedule,
            resource_specs=resource_specs, activity_power_w=activity_power_w,
            asset_id=asset_id, attitude_mode=attitude_mode,
            initial_storage_bytes=initial_storage_bytes,
            delivery_deadlines_s=delivery_deadlines_s,
            default_delivery_deadline_s=default_delivery_deadline_s,
            environment=environment, sun_pos_eci_km=sun_pos_eci_km,
            physical_base_sha256=physical_base_sha256,
        )

    # Keep the temporary directory alive through the runner closure.
    runner._history_refinement_output_owner = root_owner  # type: ignore[attr-defined]
    return normalized, runner


def run_scheduled_resource_history_refinement(
    plan: Mapping[str, Any] | ConvergencePlan,
    scenario: SimulationConfig | Mapping[str, Any] | str | Path,
    **kwargs: Any,
) -> ConvergenceResult:
    """Run and compare fixed-solver ONP histories at declared retentions."""

    normalized, runner = build_scheduled_resource_history_runner(plan, scenario, **kwargs)
    return run_convergence(normalized, runner)


__all__ = [
    "HISTORY_REFINEMENT_PARAMETER",
    "HISTORY_REFINEMENT_SCHEMA",
    "HistoryRefinementError",
    "build_scheduled_resource_history_runner",
    "retain_history",
    "run_scheduled_resource_history_refinement",
]
