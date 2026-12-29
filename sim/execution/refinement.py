"""Trusted numerical-refinement execution adapters.

``sim.analysis.convergence`` owns the comparison contract.  This module owns
the small amount of domain plumbing needed to run an existing OEL owner at
each declared level:

* ``onp`` runs a validated scenario through :class:`SimulationWorkspace`;
* ``thermal`` runs the same owner while changing a declared resource or
  simulator resolution parameter; and
* ``atmospheric`` runs the bounded atmospheric-pass owner in
  :mod:`sim.analysis.aero_mission`.

The adapters never build a second propagator or thermal model.  They preserve
the caller's physical inputs and only apply the declared numerical parameter
and explicit level controls.  Returned records include requested and measured
cadence, stable decision fields, and event identities so a refinement packet
cannot silently compare different event sequences.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from operator import is_
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim.analysis.convergence import (
    ConvergencePlan,
    ConvergenceResult,
    read_convergence_evidence,
    run_convergence,
    validate_convergence_plan,
)
from sim.analysis.engineering_margins import canonical_unit, inferred_units
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.planetary.definitions import body_definition
from sim.execution.parameter_paths import object_synced_parameter_paths
from sim.public_api.config import SimulationConfig
from sim.public_api.workspace import SimulationWorkspace

REFINEMENT_EXECUTION_SCHEMA = "oel.numerical_refinement_execution.v1"
REFINEMENT_DOMAINS = ("atmospheric", "onp", "thermal")
_DEFAULT_MAX_STEP_COUNT = 5_000_000
_DEFAULT_MAX_STORAGE_BYTES = 512 * 1024 * 1024
_DEFAULT_MAX_MEMORY_BYTES = 512 * 1024 * 1024


class RefinementExecutionError(ValueError):
    """Raised when a trusted refinement adapter cannot prepare a level."""


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise RefinementExecutionError(f"Value is not JSON-compatible: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def supported_refinement_domains() -> tuple[str, ...]:
    """Return the domain names accepted by :func:`run_refinement`."""

    return REFINEMENT_DOMAINS


def _as_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RefinementExecutionError(f"{field_name} must be a JSON object.")
    return dict(value)


def _finite(value: Any, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RefinementExecutionError(f"{field_name} must be finite.") from exc
    if not math.isfinite(result):
        raise RefinementExecutionError(f"{field_name} must be finite.")
    return result


def _budget_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RefinementExecutionError(f"{field_name} must be a positive integer.")
    return value


def _budget_limits(plan: ConvergencePlan) -> dict[str, int]:
    """Normalize the bounded execution envelope owned by this module."""

    raw = _as_mapping(plan.resource_budget, "resource_budget")
    allowed = {
        "max_step_count",
        "max_steps",
        "max_storage_bytes",
        "max_memory_bytes",
        "max_level_step_count",
        "max_level_storage_bytes",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise RefinementExecutionError("resource_budget contains unsupported fields: " + ", ".join(unknown))
    if "max_step_count" in raw and "max_steps" in raw and raw["max_step_count"] != raw["max_steps"]:
        raise RefinementExecutionError("resource_budget.max_step_count and max_steps disagree.")
    return {
        "max_step_count": _budget_integer(
            raw.get("max_step_count", raw.get("max_steps", _DEFAULT_MAX_STEP_COUNT)),
            "resource_budget.max_step_count",
        ),
        "max_storage_bytes": _budget_integer(
            raw.get("max_storage_bytes", _DEFAULT_MAX_STORAGE_BYTES),
            "resource_budget.max_storage_bytes",
        ),
        "max_memory_bytes": _budget_integer(
            raw.get("max_memory_bytes", _DEFAULT_MAX_MEMORY_BYTES),
            "resource_budget.max_memory_bytes",
        ),
        "max_level_step_count": _budget_integer(
            raw.get("max_level_step_count", _DEFAULT_MAX_STEP_COUNT),
            "resource_budget.max_level_step_count",
        ),
        "max_level_storage_bytes": _budget_integer(
            raw.get("max_level_storage_bytes", _DEFAULT_MAX_STORAGE_BYTES),
            "resource_budget.max_level_storage_bytes",
        ),
    }


def _estimate_simulation_budget(
    config: SimulationConfig,
    *,
    thermal: bool,
) -> dict[str, Any]:
    raw = config.to_dict()
    simulator = _as_mapping(raw.get("simulator", {}), "simulator")
    dynamics = _as_mapping(simulator.get("dynamics", {}), "simulator.dynamics")
    orbit = _as_mapping(dynamics.get("orbit", {}), "simulator.dynamics.orbit")
    attitude = _as_mapping(dynamics.get("attitude", {}), "simulator.dynamics.attitude")
    duration_s = _finite(simulator.get("duration_s", 0.0), "simulator.duration_s")
    outer_s = _finite(simulator.get("dt_s", 1.0), "simulator.dt_s")
    orbit_s = _finite(orbit.get("orbit_substep_s", outer_s), "orbit_substep_s")
    attitude_s = (
        _finite(attitude.get("attitude_substep_s"), "attitude_substep_s")
        if bool(attitude.get("enabled", True)) and attitude.get("attitude_substep_s") is not None
        else None
    )
    solver_s = min(value for value in (orbit_s, attitude_s) if value is not None)
    outer_steps = max(1, int(math.ceil(max(duration_s, 0.0) / outer_s)))
    solver_steps = max(1, int(math.ceil(max(duration_s, 0.0) / solver_s)))
    resource_steps = 1
    resource_limits = _resource_max_steps(raw) if thermal else ()
    if resource_limits:
        resource_steps = max(1, int(math.ceil(outer_s / min(resource_limits) - 1.0e-12)))
        # Each satellite dynamics call starts a fresh resource subdivision.
        # Estimate this on the validated integer grid without walking an
        # unbounded number of steps before enforcing the budget.
        trajectory_limits = _resource_max_steps(raw, trajectory_only=True)
        if trajectory_limits:
            parent_s = min(outer_s, max(1e-9, solver_s))
            parents = max(1, round(outer_s / parent_s))
            resource_steps = max(resource_steps, parents * math.ceil(parent_s / min(trajectory_limits)))
    step_count = max(solver_steps, outer_steps * resource_steps)
    objects = raw.get("objects", {})
    object_count = len(objects) if isinstance(objects, Mapping) else 1
    sample_count = outer_steps + 1
    # Keep the estimate intentionally conservative: full histories retain
    # truth, attitude, force, and resource rows in addition to the 6-state.
    state_bytes = sample_count * max(1, object_count) * 6 * 8 * 8
    storage_bytes = state_bytes + sample_count * max(1, object_count) * 1024 + 64 * 1024
    memory_bytes = state_bytes * 2 + 2 * 1024 * 1024
    return {
        "step_count": int(step_count),
        "sample_count": int(sample_count),
        "storage_bytes": int(storage_bytes),
        "memory_bytes": int(memory_bytes),
        "outer_step_s": outer_s,
        "solver_step_s": solver_s,
        "resource_step_count_per_outer": int(resource_steps),
    }


def _estimate_atmospheric_budget(case: Mapping[str, Any], level_value: float) -> dict[str, int]:
    passes = case.get("passes", 1)
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise RefinementExecutionError("atmospheric case.passes must be a positive integer.")
    scale = _finite(level_value, "atmospheric step_scale")
    if scale <= 0.0:
        raise RefinementExecutionError("atmospheric step_scale must be positive.")
    max_time_s = 16_000.0 * passes + 9_000.0
    # Guidance uses 0.5 s * step_scale in its finest phases.  This is an
    # upper-bound estimate; the actual record retains the accepted dt_s rows.
    step_count = max(1, int(math.ceil(max_time_s / (0.5 * scale))))
    sample_bytes = 4096 if str(case.get("fidelity", "full")) == "full" else 128
    storage_bytes = step_count * sample_bytes + 64 * 1024
    memory_bytes = storage_bytes * 2
    return {
        "step_count": step_count,
        "sample_count": step_count,
        "storage_bytes": storage_bytes,
        "memory_bytes": memory_bytes,
        "max_time_s": int(max_time_s),
    }


def _enforce_budget(
    plan: ConvergencePlan,
    estimates: Sequence[Mapping[str, Any]],
    *,
    domain: str,
) -> dict[str, int]:
    limits = _budget_limits(plan)
    total_steps = sum(int(item["step_count"]) for item in estimates)
    total_storage = sum(int(item["storage_bytes"]) for item in estimates)
    max_memory = max((int(item["memory_bytes"]) for item in estimates), default=0)
    max_level_steps = max((int(item["step_count"]) for item in estimates), default=0)
    max_level_storage = max((int(item["storage_bytes"]) for item in estimates), default=0)
    checks = (
        (total_steps, limits["max_step_count"], "step_count"),
        (total_storage, limits["max_storage_bytes"], "storage_bytes"),
        (max_memory, limits["max_memory_bytes"], "memory_bytes"),
        (max_level_steps, limits["max_level_step_count"], "level_step_count"),
        (max_level_storage, limits["max_level_storage_bytes"], "level_storage_bytes"),
    )
    for observed, limit, name in checks:
        if observed > limit:
            raise RefinementExecutionError(
                f"{domain} refinement exceeds resource budget {name}: observed={observed}, limit={limit}."
            )
    return {
        **limits,
        "estimated_step_count": total_steps,
        "estimated_storage_bytes": total_storage,
        "estimated_memory_bytes": max_memory,
    }


def _level_value(request: Mapping[str, Any]) -> float:
    value = request.get("value")
    if isinstance(value, bool):
        raise RefinementExecutionError("refinement level.value must be numeric.")
    return _finite(value, "refinement level.value")


def _controls(request: Mapping[str, Any]) -> dict[str, Any]:
    value = request.get("controls", {})
    controls = _as_mapping(value, "refinement level.controls")
    unknown = sorted(set(controls) - {"parameter_path"})
    if unknown:
        raise RefinementExecutionError(
            f"refinement level.controls may contain only parameter_path; unsupported fields: {', '.join(unknown)}."
        )
    if "parameter_path" in controls:
        parameter_path = controls["parameter_path"]
        if not isinstance(parameter_path, str) or not parameter_path.strip():
            raise RefinementExecutionError("controls.parameter_path must be a non-empty string.")
    return controls


def _validated_request_label(plan: ConvergencePlan, request: Mapping[str, Any]) -> str:
    """Bind a direct runner invocation to a level that passed resource preflight."""
    for level in plan.levels:
        if (
            level.label == request.get("label")
            and _level_value(request) == level.value
            and request.get("parameter", plan.parameter) == plan.parameter
            and _controls(request) == level.controls
        ):
            return level.label
    raise RefinementExecutionError("refinement request does not match a validated plan level.")


def _output_root(output_root: str | Path | None, prefix: str) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    if output_root is None:
        owner = tempfile.TemporaryDirectory(prefix=f"oel-{prefix}-refinement-")
        return Path(owner.name), owner
    root = Path(output_root).expanduser().absolute()
    if root.is_symlink():
        raise RefinementExecutionError("refinement output_root must not be a symlink.")
    root.mkdir(parents=True, exist_ok=True)
    return root, None


def _coerce_config(config: Any, workspace: SimulationWorkspace) -> SimulationConfig:
    if isinstance(config, SimulationConfig):
        return config
    if isinstance(config, (str, Path)):
        return workspace.load(config)
    if isinstance(config, Mapping):
        return workspace.from_dict(dict(config))
    raise RefinementExecutionError("scenario must be a SimulationConfig, path, or mapping.")


def _mask_path(root: Any, path: str) -> None:
    """Mask one declared numerical field before computing a physical digest."""

    tokens = path.split(".")
    current = root
    for index, token in enumerate(tokens):
        last = index == len(tokens) - 1
        if "[" in token and token.endswith("]"):
            key, raw_index = token[:-1].split("[", 1)
            try:
                list_index = int(raw_index)
            except ValueError:
                return
            if key:
                if not isinstance(current, Mapping) or key not in current:
                    return
                current = current[key]
            if not isinstance(current, list) or not 0 <= list_index < len(current):
                return
            if last:
                current[list_index] = {"__numerical_control__": True}
                return
            current = current[list_index]
            continue
        if not isinstance(current, Mapping) or token not in current:
            return
        if last:
            if isinstance(current, dict):
                current[token] = {"__numerical_control__": True}
            return
        current = current[token]


def _scenario_inputs(config: SimulationConfig) -> dict[str, Any]:
    """Exclude the temporary output destination from repeatable solver identity."""
    raw = _json_copy(config.to_dict())
    if isinstance(raw.get("outputs"), dict):
        raw["outputs"]["output_dir"] = "<refinement-output>"
    return raw


def _physical_base_sha256(config: SimulationConfig, plan: ConvergencePlan) -> str:
    raw = _scenario_inputs(config)
    for path in object_synced_parameter_paths(raw, plan.parameter):
        _mask_path(raw, path)
    return _digest(raw)


def _validate_resume_physical_digest(
    resume_from: str | Path | Mapping[str, Any] | None,
    expected: str,
    *,
    domain: str | None = None,
) -> None:
    if resume_from is None:
        return
    evidence = read_convergence_evidence(resume_from) if isinstance(resume_from, (str, Path)) else dict(resume_from)
    records = evidence.get("records") if isinstance(evidence, Mapping) else None
    if not isinstance(records, list) or not records:
        raise RefinementExecutionError("resume evidence must retain records with physical-base digests.")
    observed: set[str] = set()
    for record in records:
        metadata = record.get("metadata") if isinstance(record, Mapping) else None
        digest = metadata.get("physical_base_sha256") if isinstance(metadata, Mapping) else None
        status = str(record.get("status", "")) if isinstance(record, Mapping) else ""
        if status != "completed" and digest is None:
            # Checkpoints deliberately use incomplete placeholders for levels
            # not reached yet.  They carry no reusable solver result.
            continue
        if not isinstance(digest, str) or len(digest) != 64:
            raise RefinementExecutionError("resume evidence is missing physical_base_sha256 metadata.")
        if domain is not None and metadata.get("domain") != domain:
            raise RefinementExecutionError("resume evidence is bound to a different refinement domain.")
        observed.add(digest)
    if observed and observed != {expected}:
        raise RefinementExecutionError("resume evidence is bound to a different physical base problem.")


def _validate_numerical_parameter(domain: str, plan: ConvergencePlan) -> None:
    parameter = str(plan.parameter).strip()
    allowed = parameter in {
        "simulator.dt_s",
        "simulator.dynamics.orbit.orbit_substep_s",
        "simulator.dynamics.attitude.attitude_substep_s",
    }
    parts = parameter.removeprefix("objects.").split(".")
    if domain == "thermal" and len(parts) == 4 and parts[0]:
        allowed |= parts[1:] in (["specs", "thermal", "max_step_s"], ["specs", "power", "max_step_s"])
    if not allowed:
        raise RefinementExecutionError(
            f"{domain} refinement parameter {parameter!r} is not a supported numerical resolution control."
        )
    for level in plan.levels:
        controls = _controls(level.to_mapping())
        if controls.get("parameter_path", parameter).strip() != parameter:
            raise RefinementExecutionError("controls.parameter_path must match the declared numerical parameter.")


def _apply_controls(config: SimulationConfig, request: Mapping[str, Any]) -> SimulationConfig:
    """Apply only explicit level controls through the existing config API."""

    controls = _controls(request)
    parameter = str(request.get("parameter", "")).strip()
    if not parameter:
        raise RefinementExecutionError("refinement request is missing parameter.")
    parameter_path = str(controls.get("parameter_path", parameter)).strip()
    if not parameter_path:
        raise RefinementExecutionError("controls.parameter_path must be non-empty.")
    try:
        active = config.with_value(parameter_path, _level_value(request))
    except (KeyError, TypeError, ValueError) as exc:
        raise RefinementExecutionError(
            f"numerical refinement parameter {parameter_path!r} is not writable in the base scenario: {exc}"
        ) from exc
    return active


def _resource_parameter_owner(parameter: str) -> str | None:
    """Return the vehicle named by a validated resource step control."""
    path = parameter.strip().removeprefix("objects.")
    if path.endswith((".specs.thermal.max_step_s", ".specs.power.max_step_s")):
        return path.split(".", 1)[0]
    return None


def _resource_max_steps(
    raw: Mapping[str, Any], *, object_id: str | None = None, trajectory_only: bool = False,
) -> tuple[float, ...]:
    objects = raw.get("objects", {})
    if not isinstance(objects, Mapping):
        return ()
    values: list[float] = []
    for name, object_config in objects.items():
        if object_id is not None and name != object_id:
            continue
        if not isinstance(object_config, Mapping) or not object_config.get("enabled", True):
            continue
        if trajectory_only and (
            object_config.get("kind", "satellite") != "satellite"
            or object_config.get("runtime_profile") != "trajectory_only"
        ):
            continue
        specs = object_config.get("specs", {})
        if not isinstance(specs, Mapping):
            continue
        for resource_name in ("thermal", "power"):
            resource = specs.get(resource_name, {})
            if not isinstance(resource, Mapping) or not resource.get("enabled", False):
                continue
            values.append(_finite(resource.get("max_step_s", 1.0), f"{resource_name}.max_step_s"))
    return tuple(value for value in values if value > 0.0)


def _scenario_resolution(
    config: SimulationConfig,
    payload: Mapping[str, Any],
    requested: float,
    *,
    thermal: bool = False,
    resource_object_id: str | None = None,
) -> dict[str, Any]:
    raw = config.to_dict()
    simulator = _as_mapping(raw.get("simulator", {}), "simulator")
    dynamics = _as_mapping(simulator.get("dynamics", {}), "simulator.dynamics")
    orbit = _as_mapping(dynamics.get("orbit", {}), "simulator.dynamics.orbit")
    attitude = _as_mapping(dynamics.get("attitude", {}), "simulator.dynamics.attitude")
    times = np.asarray(payload.get("time_s", []), dtype=float).reshape(-1)
    differences = np.diff(times) if times.size > 1 else np.array([], dtype=float)
    differences = differences[np.isfinite(differences) & (differences > 0.0)]
    minimum = float(np.min(differences)) if differences.size else None
    maximum = float(np.max(differences)) if differences.size else None
    declared_outer = simulator.get("dt_s")
    declared_orbit = orbit.get("orbit_substep_s", declared_outer)
    attitude_enabled = bool(attitude.get("enabled", True))
    declared_attitude = attitude.get("attitude_substep_s") if attitude_enabled else None
    candidates = [value for value in (declared_orbit, declared_attitude) if value is not None]
    declared = min((_finite(value, "declared simulator resolution") for value in candidates), default=None)

    resource_steps = _resource_max_steps(raw, object_id=resource_object_id) if thermal else ()
    resource_interval_count = 0
    resource_step_max = 0.0
    trajectory_grid = False
    if resource_steps and minimum is not None and maximum is not None:
        resource_limit = min(resource_steps)
        # Trajectory-only satellites split output intervals before calling
        # OrbitalAttitudeDynamics.step. Reuse those exact parent widths and
        # the owner's ceiling on each width, including a shortened final one.
        trajectory_grid = declared is not None and resource_steps == _resource_max_steps(
            raw, object_id=resource_object_id, trajectory_only=True,
        )
        intervals = differences
        if trajectory_grid:
            from sim.execution.passive_history import (
                _ORIGINAL_TRAJECTORY_ONLY_INTERVAL_WIDTHS,
                _trajectory_only_interval_widths,
            )

            # A positive width no longer than the parent step is emitted
            # unchanged. Keep the owner for split grids, filtered timestamps
            # (including their subtraction warnings), and custom splitters.
            parent_step = max(1e-9, declared)
            if (
                _trajectory_only_interval_widths is not _ORIGINAL_TRAJECTORY_ONLY_INTERVAL_WIDTHS
                or differences.size != times.size - 1
                or maximum > parent_step
            ):
                intervals = (
                    width
                    for start, stop in zip(times[:-1], times[1:], strict=True)
                    if math.isfinite(stop - start) and stop > start
                    for width in _trajectory_only_interval_widths(start, stop, parent_step)
                )

        def subdivisions(interval: float) -> int:
            ratio = interval / resource_limit
            return max(1, math.ceil(ratio if trajectory_grid else ratio - 1.0e-12))

        # Counts are monotone for positive finite widths. Equal counts at
        # both extrema imply a common divisor and an exact integer total.
        if intervals is differences and (count := subdivisions(maximum)) == subdivisions(minimum):
            resource_interval_count = count * int(differences.size)
            resource_step_max = maximum / count
        else:
            for interval in intervals:
                count = subdivisions(float(interval))
                resource_interval_count += count
                resource_step_max = max(resource_step_max, float(interval) / count)
    if resource_interval_count:
        effective_solver_step = resource_step_max
        effective_source = "trajectory_resource_interval_count" if trajectory_grid else "resource_interval_count"
    elif declared is not None:
        effective_solver_step = declared
        effective_source = "onp_substep_control"
    else:
        effective_solver_step = None
        effective_source = "not_recorded"
    return {
        "requested_value": requested,
        "requested_parameter": None,
        # Output cadence is not the integrator cadence.  Thermal intervals are
        # reconstructed from the owner's declared max_step subdivision count.
        "effective_step_s": effective_solver_step,
        "observed_output_step_min_s": minimum,
        "observed_output_step_max_s": maximum,
        "sample_count": int(times.size),
        "outer_step_s": None if declared_outer is None else _finite(declared_outer, "simulator.dt_s"),
        "orbit_substep_s": None if declared_orbit is None else _finite(declared_orbit, "orbit_substep_s"),
        "attitude_substep_s": None if declared_attitude is None else _finite(declared_attitude, "attitude_substep_s"),
        "resource_max_step_s": min(resource_steps) if resource_steps else None,
        "resource_interval_count": resource_interval_count if resource_steps else None,
        "resource_effective_step_max_s": resource_step_max if resource_interval_count else None,
        "effective_step_source": effective_source,
    }


def _owner_units(name: str, declared: str) -> str:
    """Keep equivalent spellings but never relabel a measured quantity."""
    actual = inferred_units(name)
    return declared if actual is None or canonical_unit(declared) == actual else actual


def _metric_value(value: Any, units: str) -> dict[str, Any]:
    if value is None:
        return {"available": False, "value": None, "units": units, "reason": "metric_missing"}
    if isinstance(value, (bool, int, float, str)):
        return {"available": True, "value": value, "units": units, "reason": ""}
    return {"available": False, "value": None, "units": units, "reason": "metric_not_scalar"}


def _lookup(mapping: Mapping[str, Any], path: str) -> Any:
    value: Any = mapping
    for token in path.split("."):
        if isinstance(value, Mapping) and token in value:
            value = value[token]
        else:
            return None
    return value


def _summary_metric_aliases(name: str) -> tuple[str, ...]:
    aliases = {
        "peak_temperature_k": ("peak_temperature_k", "peak_temp_k"),
        "peak_heat_flux_w_m2": ("peak_heat_flux_w_m2", "peak_flux_w_m2"),
        "peak_dynamic_pressure_pa": ("peak_dynamic_pressure_pa", "peak_pressure_pa"),
        "final_time_s": ("final_time_s", "duration_s"),
        "sample_count": ("sample_count", "samples"),
        "final_altitude_km": ("final_altitude_km",),
        "final_speed_km_s": ("final_speed_km_s",),
    }
    return aliases.get(name, (name,))


def _resource_scalar(payload: Mapping[str, Any], name: str, *, peak: bool = False) -> float | None:
    resources = payload.get("spacecraft_resources", {})
    if not isinstance(resources, Mapping) or (not peak and len(resources) > 1):
        return None
    result: float | None = None
    names = {name}
    if name in {"peak_temperature_k", "peak_temp_k"}:
        # Scalar resource histories expose instantaneous node temperatures;
        # the peak is the maximum retained row when no dedicated peak field
        # is present.
        names.add("temperature_k")
    suffixes = tuple(f".{candidate}" for candidate in names)
    layout: tuple[str, ...] | None = None
    selected: tuple[str, ...] = ()
    for rows in resources.values():
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            continue
        for row in rows:
            if peak and type(row) is dict:
                # Resource histories copy the previous state. Reuse only
                # the selected columns when every key is identical and
                # in the same order, preserving first-equal maximum ties.
                if layout is None or len(row) != len(layout) or not all(map(is_, row, layout)):
                    layout = tuple(row) if all(type(key) is str for key in row) else None
                    if layout is not None:
                        selected = tuple(key for key in layout if key in names or key.endswith(suffixes))
                # Arbitrary conversions can affect later fields. Keep the
                # original item iterator for anything except plain floats.
                if layout is not None and all(type(row[key]) is float for key in selected):
                    for key in selected:
                        number = row[key]
                        if math.isfinite(number) and (result is None or number > result):
                            result = number
                    continue
            if not isinstance(row, Mapping):
                continue
            # Face heat load is absorbed energy per face area. Only the
            # top-level key records the vehicle's incident atmospheric load.
            fields = row.items() if peak else ((name, row.get(name)),)
            for key, value in fields:
                text = str(key)
                if any(text == candidate or text.endswith(f".{candidate}") for candidate in names):
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number) and (not peak or result is None or number > result):
                        result = number
    return result


def _simulation_metrics(
    plan: ConvergencePlan,
    config: SimulationConfig,
    payload: Mapping[str, Any],
    *,
    thermal: bool = False,
) -> dict[str, Any]:
    summary = payload.get("summary", {})
    summary = summary if isinstance(summary, Mapping) else {}
    result: dict[str, Any] = {}
    truth = payload.get("truth_by_object", {})
    truth = truth if isinstance(truth, Mapping) else {}
    # A scalar may only represent an unambiguous object. Selecting the first
    # history made the answer depend on dictionary insertion order.
    if len(truth) == 1:
        object_history = next(iter(truth.values()))
        try:
            final = np.asarray(object_history[-1], dtype=float).reshape(-1)
            if final.size >= 6 and np.all(np.isfinite(final[:6])):
                radius = float(np.linalg.norm(final[:3]))
                result.update(
                    final_position_norm_km=radius,
                    final_speed_km_s=float(np.linalg.norm(final[3:6])),
                )
                simulator = config.to_dict().get("simulator", {})
                if _lookup(simulator, "dynamics.orbit.model") != "cr3bp":
                    body = simulator.get("central_body", "earth")
                    radius_km = EARTH_RADIUS_KM if body == "earth" else body_definition(body).reference_radius_km
                    result["final_altitude_km"] = radius - radius_km
        except (TypeError, ValueError, IndexError, KeyError):
            pass
    times = payload.get("time_s", [])
    try:
        result["sample_count"] = len(times)
        result["final_time_s"] = float(times[-1]) if len(times) else None
    except (TypeError, IndexError, ValueError):
        result["sample_count"] = None
        result["final_time_s"] = None
    result.update(summary)
    metrics = {}
    resources = payload.get("spacecraft_resources", {}) if thermal else {}
    if not isinstance(resources, Mapping):
        resources = {}
    owner = _resource_parameter_owner(plan.parameter) if thermal else None
    if owner is not None:
        resources = {owner: resources[owner]} if owner in resources else {}
    resource_payload = {"spacecraft_resources": resources}
    for metric in plan.metrics:
        units = _owner_units(metric.name, metric.units)
        if thermal and metric.name in {
            "temperature_k",
            "peak_temperature_k",
            "peak_temp_k",
            "thermal_balance_residual_w",
            "atmospheric_heat_rate_w_m2",
            "atmospheric_heat_load_j_m2",
        }:
            # Resource-disabled and resource-unrecorded runs must not expose
            # the legacy scalar zero as a measured thermal quantity.
            peak = metric.name in {"temperature_k", "peak_temperature_k", "peak_temp_k"}
            # A peak can span a fleet. A terminal reading cannot be selected
            # by whichever object happened to be serialized last.
            resource_value = _resource_scalar(resource_payload, metric.name, peak=peak)
            metrics[metric.name] = _metric_value(resource_value, units)
            if resource_value is None:
                metrics[metric.name]["reason"] = (
                    "ambiguous_resource_object" if not peak and len(resources) > 1 else "thermal_not_evaluated"
                )
            continue
        value = None
        for alias in _summary_metric_aliases(metric.name):
            value = _lookup(result, alias)
            if value is not None:
                break
        metrics[metric.name] = _metric_value(value, units)
    return metrics


def _stable_simulation_events(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    def append(kind: str, identity: Any, source: Mapping[str, Any]) -> None:
        event = {"id": f"{kind}:{identity}", "kind": kind}
        for key in ("object_id", "object_ids", "component_id", "activity_id", "load_id", "phase", "status", "time_s"):
            if source.get(key) is not None:
                event[key] = source[key]
        if source.get("kind") is not None:
            event["event_kind"] = source["kind"]
        events.append(event)

    for event in payload.get("collision_events", []) if isinstance(payload.get("collision_events", []), list) else []:
        if isinstance(event, Mapping):
            identity = event.get("event_id", event.get("kind", event.get("event_type", "collision")))
            append("collision", identity, event)
    maneuvers = payload.get("impulsive_maneuvers", [])
    if isinstance(maneuvers, list):
        for index, event in enumerate(maneuvers):
            if isinstance(event, Mapping):
                identity = event.get("maneuver_id", event.get("event_id", index))
                append("maneuver", identity, event)
    records = payload.get("spacecraft_resource_records", {})
    if isinstance(records, Mapping):
        resource_events = records.get("resource_events", [])
        if isinstance(resource_events, list):
            for index, event in enumerate(resource_events):
                if isinstance(event, Mapping):
                    identity = event.get("event_id", event.get("kind", index))
                    object_id = event.get("object_id", "")
                    append("resource", f"{object_id}:{identity}", event)
    docking = payload.get("docking") or {}
    if isinstance(docking, Mapping):
        pair = docking.get("summary") or {}
        for event in docking.get("events") or []:
            if isinstance(event, Mapping):
                append("docking", event["event"], {
                    **event, "object_ids": [pair.get("probe_id"), pair.get("receiver_id")],
                })
    summary = payload.get("summary") or {}
    if isinstance(summary, Mapping) and summary.get("terminated_early"):
        append("termination", summary.get("termination_reason"), {
            "object_id": summary.get("termination_object_id"), "time_s": summary.get("termination_time_s"),
        })
    if all("time_s" in event for event in events):
        events.sort(key=lambda event: float(event["time_s"]))
    return events


def _simulation_decision(payload: Mapping[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", {})
    summary = summary if isinstance(summary, Mapping) else {}
    return {
        "status": str(summary.get("status", "completed")),
        "terminated_early": bool(summary.get("terminated_early", False)),
        "termination_reason": summary.get("termination_reason"),
    }


def _simulation_record(
    plan: ConvergencePlan,
    request: Mapping[str, Any],
    config: SimulationConfig,
    payload: Mapping[str, Any],
    *,
    domain: str,
    thermal: bool = False,
    physical_base_sha256: str,
    budget_estimate: Mapping[str, Any],
) -> dict[str, Any]:
    summary = payload.get("summary", {})
    summary = summary if isinstance(summary, Mapping) else {}
    status = str(summary.get("status", "completed")).strip().lower()
    if status == "complete":
        status = "completed"
    elif status != "completed":
        status = "failed" if status not in {"incomplete", "unsupported"} else status
    resolution = _scenario_resolution(
        config, payload, _level_value(request), thermal=thermal,
        resource_object_id=_resource_parameter_owner(plan.parameter) if thermal else None,
    )
    resolution["requested_parameter"] = plan.parameter
    return {
        "status": status,
        "metrics": _simulation_metrics(plan, config, payload, thermal=thermal),
        "decision": _simulation_decision(payload),
        "events": _stable_simulation_events(payload),
        "effective_resolution": resolution,
        "metadata": {
            "execution_schema": REFINEMENT_EXECUTION_SCHEMA,
            "domain": domain,
            "solver_owner": "sim.public_api.SimulationWorkspace",
            "config_sha256": _digest(_scenario_inputs(config)),
            "physical_base_sha256": physical_base_sha256,
            "requested_parameter": plan.parameter,
            "budget_estimate": _json_copy(budget_estimate),
        },
    }


def _simulation_runner(
    plan: ConvergencePlan,
    scenario: Any,
    *,
    domain: str,
    workspace: SimulationWorkspace | None,
    output_root: str | Path | None,
    thermal: bool = False,
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    _validate_numerical_parameter(domain, plan)
    active_workspace = workspace or SimulationWorkspace()
    base_config = _coerce_config(scenario, active_workspace)
    if domain == "onp":
        raw = base_config.to_dict()
        default = _lookup(raw, "simulator.dynamics.orbit.propagation_method") or "special"
        objects = _as_mapping(raw.get("objects", {}), "objects")
        active = [obj for obj in objects.values() if isinstance(obj, Mapping) and obj.get("enabled", True)]
        if active and all(
            obj.get("kind", "satellite") == "satellite" and (obj.get("propagation_method") or default) == "general"
            for obj in active
        ):
            raise RefinementExecutionError("ONP refinement cannot use OGP output spacing as an integration step.")
    root, owner = _output_root(output_root, domain)
    physical_base_sha256 = _physical_base_sha256(base_config, plan)

    # Validate every level before the first owner run.  A malformed fine level
    # must not leave a partially executed refinement that looks like evidence.
    candidates: list[tuple[dict[str, Any], SimulationConfig, dict[str, int]]] = []
    for level in plan.levels:
        request = {
            "label": level.label,
            "value": level.value,
            "controls": _json_copy(level.controls),
            "parameter": plan.parameter,
            "base_problem": _json_copy(plan.base_problem),
        }
        candidate = _apply_controls(base_config, request).with_output_dir(root / level.label)
        report = active_workspace.validate(candidate)
        if not bool(report.get("ok", False)):
            errors = list(report.get("errors", []) or [])
            raise RefinementExecutionError(f"{domain} level {level.label!r} failed validation: {errors}")
        if report.get("study_type", "single_run") != "single_run":
            raise RefinementExecutionError(f"{domain} refinement requires a single_run scenario per level.")
        candidates.append((request, candidate, _estimate_simulation_budget(candidate, thermal=thermal)))
    budget_summary = _enforce_budget(plan, [item[2] for item in candidates], domain=domain)
    by_label = {request["label"]: (candidate, estimate) for request, candidate, estimate in candidates}

    def run_one(request: Mapping[str, Any]) -> Mapping[str, Any]:
        label = _validated_request_label(plan, request)
        config, estimate = by_label[label]
        result = active_workspace.run(config)
        payload = result.payload if hasattr(result, "payload") else result
        if not isinstance(payload, Mapping):
            raise RefinementExecutionError(f"{domain} owner returned a non-object payload.")
        record = _simulation_record(
            plan,
            request,
            config,
            payload,
            domain=domain,
            thermal=thermal,
            physical_base_sha256=physical_base_sha256,
            budget_estimate={**estimate, "plan": budget_summary},
        )
        # Keep the temporary-directory owner alive for the runner's lifetime.
        _ = owner
        return record

    return run_one


def build_onp_refinement_runner(
    plan: Mapping[str, Any] | ConvergencePlan,
    scenario: Any,
    *,
    workspace: SimulationWorkspace | None = None,
    output_root: str | Path | None = None,
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """Build a runner that executes each level through the OEL ONP owner."""

    validated = validate_convergence_plan(plan)
    return _simulation_runner(validated, scenario, domain="onp", workspace=workspace, output_root=output_root)


def build_thermal_refinement_runner(
    plan: Mapping[str, Any] | ConvergencePlan,
    scenario: Any,
    *,
    workspace: SimulationWorkspace | None = None,
    output_root: str | Path | None = None,
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """Build a runner for coupled spacecraft-resource/thermal refinements."""

    validated = validate_convergence_plan(plan)
    return _simulation_runner(
        validated,
        scenario,
        domain="thermal",
        workspace=workspace,
        output_root=output_root,
        thermal=True,
    )


def _atmospheric_record(
    plan: ConvergencePlan,
    request: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    physical_base_sha256: str,
    budget_estimate: Mapping[str, Any],
) -> dict[str, Any]:
    summary = result.get("summary", {})
    summary = summary if isinstance(summary, Mapping) else {}
    status = str(summary.get("status", "")).strip().lower()
    if status in {"completed", "complete"}:
        normalized_status = "completed"
    elif status == "inconclusive":
        normalized_status = "incomplete"
    elif status in {"incomplete", "unsupported"}:
        normalized_status = status
    else:
        normalized_status = "failed"
    samples = result.get("samples", [])
    differences: list[float] = []
    if isinstance(samples, list):
        for row in samples:
            if isinstance(row, Mapping):
                try:
                    step = float(row.get("dt_s"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(step) and step > 0.0:
                    differences.append(step)
    config = result.get("config", {})
    config = config if isinstance(config, Mapping) else {}
    thermal_evaluated = bool(config.get("thermal", False)) and str(config.get("fidelity", "full")) == "full"
    resolution = {
        "requested_value": _level_value(request),
        "requested_parameter": plan.parameter,
        "effective_step_s": min(differences) if differences else None,
        "observed_output_step_min_s": min(differences) if differences else None,
        "observed_output_step_max_s": max(differences) if differences else None,
        "sample_count": len(samples) if isinstance(samples, list) else 0,
        "solver_owner": "sim.analysis.aero_mission.run_case",
        "effective_step_source": "atmospheric_sample_dt" if differences else "not_recorded",
    }
    metrics: dict[str, Any] = {}
    for metric in plan.metrics:
        units = _owner_units(metric.name, metric.units)
        if metric.name in {"temperature_k", "peak_temperature_k", "peak_temp_k"} and not thermal_evaluated:
            metrics[metric.name] = _metric_value(None, units)
            metrics[metric.name]["reason"] = "thermal_not_evaluated"
            continue
        value = None
        for alias in _summary_metric_aliases(metric.name):
            value = _lookup(summary, alias)
            if value is not None:
                break
        metrics[metric.name] = _metric_value(value, units)
    events = []
    raw_events = result.get("events", [])
    if isinstance(raw_events, list):
        for index, event in enumerate(raw_events):
            if isinstance(event, Mapping):
                phase = str(event.get("phase", event.get("kind", event.get("event", index))))
                retained = {"id": f"phase:{phase}", "kind": "phase"}
                if event.get("time_s") is not None:
                    retained["time_s"] = event["time_s"]
                events.append(retained)
    return {
        "status": normalized_status,
        "metrics": metrics,
        "decision": {
            "status": status,
            "feasible": bool(summary.get("feasible", False)),
            "violations": str(summary.get("violations", "")),
        },
        "events": events,
        "effective_resolution": resolution,
        "metadata": {
            "execution_schema": REFINEMENT_EXECUTION_SCHEMA,
            "domain": "atmospheric",
            "solver_owner": "sim.analysis.aero_mission.run_case",
            "physical_base_sha256": physical_base_sha256,
            "budget_estimate": _json_copy(budget_estimate),
        },
    }


def build_atmospheric_refinement_runner(
    plan: Mapping[str, Any] | ConvergencePlan,
    case: Mapping[str, Any],
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """Build a runner for the deterministic atmospheric-pass owner.

    The atmospheric owner calls its numerical cadence ``step_scale``.  A plan
    using another parameter must explicitly map it through
    ``level.controls.parameter_path``; this prevents an apparently refined
    plan from changing a physical input by accident.
    """

    validated = validate_convergence_plan(plan)
    base = _json_copy(_as_mapping(case, "atmospheric case"))
    parameter = validated.parameter
    explicit_paths = {
        str(level.controls.get("parameter_path", "")).strip()
        for level in validated.levels
        if isinstance(level.controls, Mapping)
    }
    if parameter != "step_scale" and explicit_paths != {"step_scale"}:
        raise RefinementExecutionError(
            "atmospheric refinement requires parameter='step_scale' or an explicit controls.parameter_path mapping."
        )
    estimates: list[dict[str, Any]] = []
    for level in validated.levels:
        controls = _controls(level.to_mapping())
        if controls.get("parameter_path", parameter).strip() != "step_scale":
            raise RefinementExecutionError("atmospheric refinement parameter_path must resolve to step_scale.")
        candidate = _json_copy(base)
        candidate["step_scale"] = level.value
        from sim.analysis.aero_mission import validate_case

        validate_case(candidate)
        estimates.append({"label": level.label, **_estimate_atmospheric_budget(candidate, level.value)})
    budget_summary = _enforce_budget(validated, estimates, domain="atmospheric")
    estimate_by_label = {str(item["label"]): item for item in estimates}
    physical_problem = _json_copy(base)
    _mask_path(physical_problem, "step_scale")
    physical_base_sha256 = _digest(physical_problem)

    def run_one(request: Mapping[str, Any]) -> Mapping[str, Any]:
        from sim.analysis.aero_mission import run_case, validate_case

        label = _validated_request_label(validated, request)
        active = _json_copy(base)
        active["step_scale"] = _level_value(request)
        normalized = validate_case(active)
        result = run_case(normalized)
        if not isinstance(result, Mapping):
            raise RefinementExecutionError("atmospheric owner returned a non-object result.")
        return _atmospheric_record(
            validated,
            request,
            result,
            physical_base_sha256=physical_base_sha256,
            budget_estimate={**estimate_by_label[label], "plan": budget_summary},
        )

    return run_one


def run_refinement(
    domain: str,
    plan: Mapping[str, Any] | ConvergencePlan,
    problem: Any,
    *,
    workspace: SimulationWorkspace | None = None,
    output_root: str | Path | None = None,
    resume_from: str | Path | Mapping[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> ConvergenceResult:
    """Execute one of the supported refinement domains serially."""

    validated = validate_convergence_plan(plan)
    name = str(domain).strip().lower()
    if resume_from is not None:
        if isinstance(resume_from, (str, Path)):
            resume_from = read_convergence_evidence(resume_from)
        if name in {"onp", "thermal"}:
            active_workspace = workspace or SimulationWorkspace()
            base_config = _coerce_config(problem, active_workspace)
            _validate_resume_physical_digest(
                resume_from,
                _physical_base_sha256(base_config, validated),
                domain=name,
            )
            if name == "thermal":
                raw = base_config.to_dict()
                owner = _resource_parameter_owner(validated.parameter)
                steps = _resource_max_steps(raw, object_id=owner)
                if steps and steps == _resource_max_steps(raw, object_id=owner, trajectory_only=True):
                    for record in resume_from["records"]:
                        if not isinstance(record, Mapping) or record.get("status") != "completed":
                            continue
                        resolution = record.get("effective_resolution")
                        if (
                            isinstance(resolution, Mapping)
                            and resolution.get("effective_step_source") == "resource_interval_count"
                        ):
                            raise RefinementExecutionError(
                                "Resume evidence predates trajectory resource subdivision. Rerun the refinement."
                            )
        elif name == "atmospheric":
            physical_problem = _json_copy(_as_mapping(problem, "atmospheric case"))
            _mask_path(physical_problem, "step_scale")
            _validate_resume_physical_digest(resume_from, _digest(physical_problem), domain=name)
    if name == "onp":
        runner = build_onp_refinement_runner(validated, problem, workspace=workspace, output_root=output_root)
    elif name == "thermal":
        runner = build_thermal_refinement_runner(validated, problem, workspace=workspace, output_root=output_root)
    elif name == "atmospheric":
        runner = build_atmospheric_refinement_runner(validated, problem)
    else:
        raise RefinementExecutionError(f"Unsupported refinement domain {domain!r}; expected {REFINEMENT_DOMAINS}.")
    return run_convergence(
        validated,
        runner,
        resume_from=resume_from,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
    )


def run_onp_refinement(plan: Mapping[str, Any] | ConvergencePlan, scenario: Any, **kwargs: Any) -> ConvergenceResult:
    """Execute a serial ONP numerical refinement."""

    return run_refinement("onp", plan, scenario, **kwargs)


def run_thermal_refinement(
    plan: Mapping[str, Any] | ConvergencePlan, scenario: Any, **kwargs: Any
) -> ConvergenceResult:
    """Execute a serial coupled thermal/resource numerical refinement."""

    return run_refinement("thermal", plan, scenario, **kwargs)


def run_atmospheric_refinement(
    plan: Mapping[str, Any] | ConvergencePlan, case: Mapping[str, Any], **kwargs: Any
) -> ConvergenceResult:
    """Execute a serial atmospheric-pass numerical refinement."""

    if kwargs.get("workspace") is not None:
        raise RefinementExecutionError("atmospheric refinement does not use SimulationWorkspace.")
    kwargs.pop("workspace", None)
    return run_refinement("atmospheric", plan, case, **kwargs)


__all__ = [
    "REFINEMENT_DOMAINS",
    "REFINEMENT_EXECUTION_SCHEMA",
    "RefinementExecutionError",
    "build_atmospheric_refinement_runner",
    "build_onp_refinement_runner",
    "build_thermal_refinement_runner",
    "run_atmospheric_refinement",
    "run_onp_refinement",
    "run_refinement",
    "run_thermal_refinement",
    "supported_refinement_domains",
]
