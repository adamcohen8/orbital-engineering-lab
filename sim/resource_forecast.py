"""Config-only planning estimates. Never execute user code or allocate per sample."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sim.config import iter_object_sections

if TYPE_CHECKING:
    from sim.resource_limits import HistoryMemoryEstimate

_MIB = 1024**2
# Rounded reference costs from passive single- and two-object CLI runs.
# Compact review omits sample tables. Full adds per-sample diagnostic rows.
_REVIEW_BYTES_PER_OBJECT_SAMPLE = {"compact": 0, "standard": 6144, "full": 11264}
_REVIEW_SCHEMA_BYTES = 560 * 1024
# Extra releases retain flight packets without another full truth sample.
# Rounded allowances include SQLite indexes and JSON diagnostic fields from
# passive, mixed sensor/task and long-arc low-thrust runs.
_EXTRA_REVIEW_BYTES_PER_RELEASE = {"compact": 0, "standard": 6656, "full": 11264}
_EXTRA_LOG_BYTES_PER_RELEASE = 12288
# These are planning rates, not a disk bandwidth benchmark. They include
# conversion, row generation, indexes and serialization on the reference host.
_REVIEW_MIB_PER_SECOND = (8.0, 16.0)
_LOG_MIB_PER_SECOND = 40.0


@dataclass(frozen=True)
class OutputForecast:
    review_mb: float
    total_mb: float
    runtime_range_s: tuple[float, float]
    notes: tuple[str, ...]


def available_output_mb(output_dir: str) -> float | None:
    """Probe the destination volume without creating the output directory."""
    try:
        path = Path(output_dir).expanduser()
        while True:
            try:
                return shutil.disk_usage(path).free / _MIB
            except FileNotFoundError:
                if path.parent == path:
                    return None
                path = path.parent
    except (OSError, RuntimeError, ValueError):
        return None


@dataclass(frozen=True)
class CampaignClocks:
    case: Any
    periods: dict[str, float]
    unbounded: tuple[str, ...]
    coarse_case: Any | None
    variable_span: bool


def campaign_clocks(cfg: Any, study_type: str) -> CampaignClocks:
    """Bound declared clocks in O(input size), without generating cases or random draws."""
    bounds: dict[str, float] = {}
    unknown: set[str] = set()
    longest_step = cfg.simulator.dt_s

    def include(path: str, value: Any, *, stochastic: bool = False) -> None:
        nonlocal longest_step
        key = path.removeprefix("objects.")
        if key.endswith(".knowledge") and isinstance(value, dict):
            if "refresh_rate_s" in value:
                include(key + ".refresh_rate_s", value["refresh_rate_s"])
            return
        if key.endswith((".flight_software", ".flight_software.task_period_s", ".flight_software.stack")):
            from sim.runtime.satellites.factory import _stack_task_period_s

            name, _, field = key.rpartition(".flight_software")
            obj = cfg.objects.get(name)
            section = obj.flight_software if obj else None
            if not section:
                return
            key = name + ".flight_software.task_period_s"
            stack, profile = section.stack, section.profile
            if not field and isinstance(value, dict):
                stack, profile = value.get("stack"), value.get("profile")
                value = value.get("task_period_s")
            elif field == ".stack":
                stack, value = value, section.task_period_s
            if value is None and not stochastic:
                if profile:
                    from sim.flight_software.profiles import resolve_use_case_profile

                    value = resolve_use_case_profile(profile).default_task_period_s
                else:
                    value = _stack_task_period_s(stack, None, cfg)
        elif key not in {"simulator.duration_s", "simulator.dt_s"} and not key.endswith(".knowledge.refresh_rate_s"):
            return
        if stochastic:
            unknown.add(key)
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            unknown.add(key)
            return
        if seconds <= 0 or not math.isfinite(seconds * 1e9):
            unknown.add(key)
            return
        if key == "simulator.dt_s":
            longest_step = max(longest_step, seconds)
        extreme = max if key == "simulator.duration_s" else min
        bounds[key] = extreme(bounds.get(key, seconds), seconds)

    def distribution(path: str, spec: Any, mode: str) -> None:
        # Normal samplers ignore low/high, unlike a truncated normal. Use
        # the mean as a planning value and disclose any unbounded spread.
        if mode == "normal":
            include(path, spec.mean, stochastic=spec.std != 0)
        elif mode == "choice":
            for value in spec.options:
                include(path, value)
        else:
            include(path, spec.low)
            include(path, spec.high)

    if study_type == "sensitivity":
        design = cfg.analysis.sensitivity
        for parameter in design.parameters:
            if design.method == "lhs":
                distribution(parameter.parameter_path, parameter, parameter.distribution)
            else:
                for value in parameter.values:
                    include(parameter.parameter_path, value)
    elif study_type == "monte_carlo":
        mc = cfg.monte_carlo
        for variation in getattr(mc, "variations", ()):
            distribution(variation.parameter_path, variation, variation.mode)
        for bundle in getattr(mc, "bundles", ()):
            for option in bundle.options:
                for path, value in option.values.items():
                    include(path, value)
        for group in getattr(mc, "correlated_normals", ()):
            for path, mean, std in zip(group.parameter_paths, group.means, group.stds, strict=True):
                include(path, mean, stochastic=std != 0)

    case = cfg
    duration = bounds.pop("simulator.duration_s", None)
    step = bounds.pop("simulator.dt_s", None)
    if duration or step:
        simulator = cfg.simulator
        case = replace(cfg, simulator=replace(
            simulator,
            duration_s=max(simulator.duration_s, duration or simulator.duration_s),
            dt_s=min(simulator.dt_s, step or simulator.dt_s),
        ))
    coarse = None
    if longest_step > case.simulator.dt_s:
        coarse = replace(case, simulator=replace(case.simulator, dt_s=longest_step))
    return CampaignClocks(case, bounds, tuple(sorted(unknown)), coarse, case is not cfg)


def forecast_outputs(
    cfg: Any, *, history: HistoryMemoryEstimate, runs: int, workers: int, batch: bool,
    clocks: CampaignClocks | None = None,
) -> OutputForecast:
    """Estimate aggregate bytes written and elapsed seconds for a fresh study."""
    planned = _forecast_cases(
        clocks.case if clocks else cfg, history, runs, workers, batch=batch, baseline=False, clocks=clocks,
    )
    if clocks and clocks.coarse_case is not None:
        from sim.resource_limits import estimate_history_memory_from_config

        # For fixed duration and periods each byte estimate is linear in
        # sample count plus positive multiples of max(0, releases - samples).
        # Either end of the step interval may be the more expensive one.
        coarse = _forecast_cases(
            clocks.coarse_case, estimate_history_memory_from_config(clocks.coarse_case),
            runs, workers, batch=batch, baseline=False, clocks=clocks,
        )
        planned = OutputForecast(
            review_mb=max(planned.review_mb, coarse.review_mb),
            total_mb=max(planned.total_mb, coarse.total_mb),
            runtime_range_s=(
                min(planned.runtime_range_s[0], coarse.runtime_range_s[0]),
                max(planned.runtime_range_s[1], coarse.runtime_range_s[1]),
            ),
            notes=coarse.notes if coarse.total_mb > planned.total_mb else planned.notes,
        )
    analysis = getattr(cfg, "analysis", None)
    if not batch or getattr(analysis, "study_type", None) != "sensitivity":
        return planned
    baseline = analysis.baseline
    if not (baseline.mode == "run" or (baseline.mode == "none" and baseline.enabled)):
        return planned
    # A fresh baseline finishes before any parallel iterations launch.
    if clocks and clocks.variable_span:
        from sim.resource_limits import estimate_history_memory_from_config

        history = estimate_history_memory_from_config(cfg)
    extra = _forecast_cases(cfg, history, 1, 1, batch=True, baseline=True)
    low, high = planned.runtime_range_s
    return OutputForecast(
        review_mb=planned.review_mb + extra.review_mb,
        total_mb=planned.total_mb + extra.total_mb,
        runtime_range_s=(low + extra.runtime_range_s[0], high + extra.runtime_range_s[1]),
        notes=planned.notes + ("Includes one serial sensitivity baseline run.",),
    )


def flight_software_releases(
    cfg: Any, samples: int, periods: dict[str, float], *, span_s: float | None = None,
) -> int:
    """Count scheduled invocations after any per-object sample allowance."""
    span = cfg.simulator.duration_s if span_s is None else span_s
    if not math.isfinite(span * 1e9):
        raise ValueError("Flight history duration must be finite in nanoseconds.")
    span_ns = round(span * 1e9)
    extra = 0
    for object_id, obj in iter_object_sections(cfg, enabled_only=True):
        section = obj.flight_software
        if obj.kind != "satellite" or obj.runtime_profile == "trajectory_only" or section is None:
            continue
        from sim.runtime.satellites.factory import _game_mode, _stack_task_period_s, _task_period_s

        if section.stack == "fsw.game_pilot_reference":
            # The pilot runtime derives its clock from its control mode and
            # physical substep. Local stack parameters override game metadata.
            game = {**(cfg.metadata.get("game") or {}), **section.params}
            mode = _game_mode(
                str(game.get("control_mode", "") or "").strip().lower(),
                str(game.get("input_profile", "") or ""),
            )
            task_s = _task_period_s(mode, cfg)
            task_limit = None
        else:
            task_s = _stack_task_period_s(section.stack, section.task_period_s, cfg)
            task_limit = periods.get(f"{object_id}.flight_software.task_period_s")
        sensor_limit = periods.get(f"{object_id}.knowledge.refresh_rate_s")
        refresh = (obj.knowledge or {}).get("refresh_rate_s")
        task_s = min(task_s, task_limit or task_s)
        sensor_s = float(refresh or task_s)
        sensor_s = min(sensor_s, sensor_limit or sensor_s)
        # Match the onboard clock. At a shared boundary both releases use
        # the same invocation, including at t=0 and at an aligned endpoint.
        task_ns = max(1, round(task_s * 1e9))
        sensor_ns = max(1, round(sensor_s * 1e9))
        # A slower clock can coincide less often. Only remove coincidences
        # for fixed periods or a sensor that always follows the task clock.
        independent = sensor_limit is not None or (task_limit is not None and refresh is not None)
        shared = 0 if independent else span_ns // math.lcm(task_ns, sensor_ns)
        releases = 1 + span_ns // task_ns + span_ns // sensor_ns - shared
        extra += max(0, releases - samples)
    return extra


def _forecast_cases(
    cfg: Any, history: HistoryMemoryEstimate, runs: int, workers: int, *, batch: bool, baseline: bool,
    clocks: CampaignClocks | None = None,
) -> OutputForecast:
    samples = history.samples
    outputs = cfg.outputs
    stats = outputs.stats
    review = outputs.review
    objects = [section for _, section in iter_object_sections(cfg, enabled_only=True)]
    count = len(objects)
    # Trajectory-only objects omit the flight stack and its diagnostic packets.
    trajectory = sum(obj.runtime_profile == "trajectory_only" for obj in objects)
    onboard = count - trajectory
    object_samples = samples * count
    retention = outputs.campaign_retention if batch else {}
    # Retention extracts from a full per-iteration store, even if it later
    # deletes that store. Estimate writes before retirement, not archive size.
    # The baseline keeps the original review settings in full mode and
    # disables review and logs in compact retention modes.
    detail = "full" if retention and not baseline else review.detail
    logs = not retention or retention.get("mode", "stats") == "full"
    notes = [
        "Rough wall time for a fresh run on reference hardware. Actual speed varies."
    ]
    periods = clocks.periods if clocks else {}
    if batch:
        if clocks and not clocks.unbounded and (periods or clocks.variable_span):
            notes.append("Uses conservative declared clock bounds for each run before evidence retirement.")
        else:
            notes.append("Base case multiplied across runs before checkpoint reuse or evidence retirement.")
        if clocks and clocks.unbounded:
            notes.append("No positive finite bound for some draws. Verify generated values for " + ", ".join(clocks.unbounded))

    review_bytes = 0
    writes_review = (review.enabled and logs) if baseline else (review.enabled or retention)
    extra_releases = 0
    if (writes_review and detail != "compact") or (logs and stats.save_full_log):
        extra_releases = flight_software_releases(cfg, samples, periods)
        if extra_releases:
            notes.append(
                f"Includes {extra_releases} extra periodic flight-software invocations per run. "
                "Event-triggered releases and custom diagnostic payload sizes can vary."
            )
    if writes_review:
        review_bytes = (
            _REVIEW_SCHEMA_BYTES
            + _REVIEW_BYTES_PER_OBJECT_SAMPLE[detail] * samples * onboard
            + _EXTRA_REVIEW_BYTES_PER_RELEASE[detail] * extra_releases
        )
        if detail != "compact":
            review_bytes += samples * (
                352 * trajectory
                + 160 * max(count - 1, 0)
                + 256 * history.knowledge_pairs
            )
    # Include the receipt, effective config, index and review schema sidecar.
    other_bytes = 16 * 1024 + (336 * 1024 if review_bytes else 0)
    if logs:
        if stats.save_full_log:
            other_bytes += samples * (10240 * onboard + 512 * trajectory)
            other_bytes += _EXTRA_LOG_BYTES_PER_RELEASE * extra_releases
        if stats.save_csv:
            other_bytes += 160 * object_samples
        if stats.save_history_npz:
            other_bytes += history.array_bytes
        if outputs.plots.enabled or outputs.animations.enabled:
            notes.append(
                "Figures and movies are excluded from time and output estimates."
            )

    runtime_range = _runtime_range(
        cfg,
        objects,
        samples,
        runs,
        workers,
        review_bytes,
        other_bytes,
        trajectory,
        history.knowledge_pairs,
        notes,
    )
    return OutputForecast(
        review_mb=review_bytes * runs / _MIB,
        total_mb=(review_bytes + other_bytes) * runs / _MIB,
        runtime_range_s=runtime_range,
        notes=tuple(notes),
    )


def _runtime_range(
    cfg: Any,
    objects: list[Any],
    samples: int,
    runs: int,
    workers: int,
    review_bytes: int,
    other_bytes: int,
    trajectory: int,
    knowledge_pairs: int,
    notes: list[str],
) -> tuple[float, float]:
    # Rounded passive propagation cost, plus an allowance for numerical
    # integration substeps. The review writer often dominates short timesteps.
    dynamics = cfg.simulator.dynamics
    orbit = dynamics.get("orbit") or {}
    dt = cfg.simulator.dt_s
    substep = float(orbit.get("orbit_substep_s") or dt)
    substeps = max(1, round(dt / substep))
    numerical = sum(obj.propagation_method != "general" for obj in objects)
    advanced = any(
        obj.kind != "satellite"
        or obj.force_models
        or getattr(obj.bridge, "enabled", False)
        or getattr(obj.flight_software, "stack", None) not in (None, "fsw.passive")
        for obj in objects
    )
    if (
        advanced
        or (dynamics.get("attitude") or {}).get("enabled", True)
        or knowledge_pairs
    ):
        notes.append(
            "Passive baseline only. Custom dynamics, control, attitude and sensor costs may dominate."
        )
    compute_s = (samples - 1) * (
        0.00014 * (len(objects) - trajectory)
        + 0.00004 * (trajectory + numerical * (substeps - 1))
    )
    log_s = other_bytes / _MIB / _LOG_MIB_PER_SECOND
    waves = (runs + workers - 1) // workers
    # Timing is informational. Bracket the observed writer rates for small
    # and large review stores. This is not a statistical confidence interval.
    slow, fast = _REVIEW_MIB_PER_SECOND
    low = 0.8 + waves * (0.8 * compute_s + log_s + review_bytes / _MIB / fast)
    high = 1.2 + waves * (1.2 * compute_s + log_s + review_bytes / _MIB / slow)
    return low, high
