from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from sim.acceleration.settings import acceleration_settings_from_config
from sim.config import default_reference_object_id, iter_object_sections
from sim.resource_forecast import (
    CampaignClocks,
    available_output_mb,
    campaign_clocks,
    flight_software_releases,
    forecast_outputs,
)


class SimulationMemoryBudgetError(MemoryError):
    """Raised before a run allocates more history memory than the active budget allows."""


class ResourcePressureError(RuntimeError):
    """Raised when a guarded batch run should not start on the current machine."""


@dataclass(frozen=True)
class HistoryMemoryEstimate:
    samples: int
    active_objects: int
    knowledge_pairs: int
    array_bytes: int
    estimated_peak_bytes: int
    limit_bytes: int

    @property
    def estimated_peak_mb(self) -> float:
        return float(self.estimated_peak_bytes) / (1024.0 * 1024.0)

    @property
    def limit_mb(self) -> float:
        return float(self.limit_bytes) / (1024.0 * 1024.0)


DEFAULT_MAX_HISTORY_MEMORY_MB = 1024.0
_ENV_MAX_HISTORY_MEMORY_MB = "OEL_MAX_HISTORY_MEMORY_MB"

# NumPy history arrays use ``np.intp``/the platform pointer-sized integer for
# their leading dimension.  Keep the check in this dependency-light module so
# config preflight and the live single-run owner reject the same impossible
# duration/timestep pair before trying to construct an array.
_MAX_PLANNED_STEPS = sys.maxsize - 1


def _simulation_completion_tolerance_s(duration_s: float) -> float:
    """Return one local floating-point ULP without consuming a duration."""

    duration = float(duration_s)
    if not math.isfinite(duration):
        raise ValueError("simulation duration_s must be finite.")
    if duration <= 0.0:
        return 0.0
    # A scale-relative tolerance (for example, 1e-9 * duration) can consume
    # thousands of seconds from a long simulation.  The next representable
    # value at the requested epoch is the appropriate roundoff bound.
    return min(math.ulp(duration), 0.5 * duration)


def _planned_step_count(duration_s: float, dt_s: float) -> int:
    """Return the bounded number of intervals needed for a run.

    The check is deliberately performed before history sizing/allocation.  A
    finite duration divided by a subnormal timestep can overflow to ``inf``;
    converting that value to an array length otherwise raises an opaque
    ``OverflowError`` (or attempts an impossible allocation).
    """

    duration = float(duration_s)
    dt = float(dt_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("simulation duration_s must be positive and finite.")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("simulation dt_s must be positive and finite.")

    ratio = duration / dt
    if not math.isfinite(ratio):
        raise ValueError(
            "simulation duration_s/dt_s ratio is not representable for history allocation; "
            "reduce duration_s or increase dt_s."
        )

    completion_tol_s = _simulation_completion_tolerance_s(duration)
    cutoff = duration - completion_tol_s
    adjusted_ratio = max(cutoff / dt, 0.0)
    if not math.isfinite(adjusted_ratio):
        raise ValueError(
            "simulation duration_s/dt_s ratio is not representable for history allocation; "
            "reduce duration_s or increase dt_s."
        )
    # A positive duration always needs at least one advancing interval, even
    # when duration/dt underflows to zero (for example, a subnormal duration
    # paired with an intentionally very large requested timestep).
    planned_steps = max(1, int(math.ceil(adjusted_ratio)))
    # Division may round across an integer boundary in either direction.
    # Compare the nominal grid products used by SimulationTimeline against
    # the same completion cutoff as the owner. Search only on a mismatch.
    if not (planned_steps - 1) * dt < cutoff <= planned_steps * dt:
        planned_steps = 1 + bisect_left(
            range(1, _MAX_PLANNED_STEPS + 1), cutoff, key=lambda tick: tick * dt
        )
    if planned_steps > _MAX_PLANNED_STEPS:
        raise ValueError(
            "simulation duration_s/dt_s ratio exceeds the platform's representable "
            "history length; reduce duration_s or increase dt_s."
        )
    return planned_steps


@dataclass(frozen=True)
class ResourceProfile:
    name: str
    description: str
    max_parallel_workers: int | None = None
    force_serial: bool = False
    disable_plots: bool = False
    checkpoint_enabled: bool = True
    throttle_enabled: bool = True
    # Legacy config names are retained, but these floors apply to projected
    # post-start headroom rather than the raw preflight snapshot.
    min_available_memory_mb: float | None = None
    hard_min_available_memory_mb: float | None = None
    max_load_per_cpu: float | None = None
    pause_seconds: float = 10.0
    max_wait_s: float = 1800.0


@dataclass(frozen=True)
class ResourceSnapshot:
    timestamp_s: float
    cpu_count: int
    load_1m: float | None = None
    total_memory_mb: float | None = None
    available_memory_mb: float | None = None
    memory_pressure_free_percent: float | None = None
    platform: str = platform.system()

    @property
    def load_per_cpu(self) -> float | None:
        if self.load_1m is None or self.cpu_count <= 0:
            return None
        return float(self.load_1m) / float(self.cpu_count)


@dataclass(frozen=True)
class ResourceEstimate:
    profile: str
    study_type: str
    runs: int
    steps_per_run: int
    requested_workers: int
    effective_workers: int
    active_objects: int
    plots_enabled: bool
    checkpoint_enabled: bool
    estimated_history_mb_per_run: float
    estimated_parallel_history_mb: float
    estimated_incremental_memory_mb: float
    current_available_memory_mb: float | None
    projected_available_memory_mb: float | None
    memory_pressure_free_percent: float | None
    load_per_cpu: float | None
    acceleration_mode: str
    acceleration_backend: str
    risk: str
    notes: tuple[str, ...] = ()
    hierarchical_processes: int = 1
    object_workers_per_run: int = 0
    estimated_runtime_s: float = 0.0
    estimated_runtime_range_s: tuple[float, float] = (0.0, 0.0)
    estimated_output_mb: float = 0.0
    estimated_review_mb: float = 0.0
    current_free_disk_mb: float | None = None
    projected_free_disk_mb: float | None = None
    forecast_notes: tuple[str, ...] = ()

    @property
    def action(self) -> str:
        if self.risk == "unsafe":
            return "refuse"
        if self.risk in {"moderate", "heavy"}:
            return "advisory"
        return "proceed"


DEFAULT_PARALLEL_WORKER_OVERHEAD_MB = 192.0
DEFAULT_PLOT_OVERHEAD_MB = 96.0
MACOS_MEMORY_PRESSURE_WARN_PERCENT = 10.0
MACOS_MEMORY_PRESSURE_CRITICAL_PERCENT = 5.0


RESOURCE_PROFILES: dict[str, ResourceProfile] = {
    "off": ResourceProfile(
        name="off",
        description="Do not apply resource safety rewrites or runtime pressure checks.",
        checkpoint_enabled=False,
        throttle_enabled=False,
    ),
    "config": ResourceProfile(
        name="config",
        description="Use the config as written, but keep checkpointing and pressure checks enabled.",
    ),
    "laptop-safe": ResourceProfile(
        name="laptop-safe",
        description="One run at a time, plots disabled, checkpoint/resume enabled, and conservative pressure gates.",
        max_parallel_workers=1,
        force_serial=True,
        disable_plots=True,
        checkpoint_enabled=True,
        throttle_enabled=True,
        min_available_memory_mb=512.0,
        hard_min_available_memory_mb=256.0,
        max_load_per_cpu=1.25,
        pause_seconds=15.0,
    ),
    "standard": ResourceProfile(
        name="standard",
        description="A balanced local profile with checkpointing, throttling, and at most two workers.",
        max_parallel_workers=2,
        checkpoint_enabled=True,
        throttle_enabled=True,
        min_available_memory_mb=512.0,
        hard_min_available_memory_mb=256.0,
        max_load_per_cpu=1.75,
        pause_seconds=10.0,
    ),
    "aggressive": ResourceProfile(
        name="aggressive",
        description="Checkpoint/resume stays on, but worker count follows the config unless the system is already unsafe.",
        checkpoint_enabled=True,
        throttle_enabled=True,
        min_available_memory_mb=256.0,
        hard_min_available_memory_mb=128.0,
        max_load_per_cpu=3.0,
        pause_seconds=5.0,
    ),
}


def _positive_float_or_none(value: Any, *, field: str) -> float | None:
    if value in (None, ""):
        return None
    message = f"{field} must be positive and finite."
    try:
        limit = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(message)
    return limit


def configured_history_memory_limit_mb(cfg: Any) -> float:
    external_limit = _positive_float_or_none(
        os.environ.get(_ENV_MAX_HISTORY_MEMORY_MB), field=_ENV_MAX_HISTORY_MEMORY_MB
    )
    if external_limit is None:
        external_limit = DEFAULT_MAX_HISTORY_MEMORY_MB

    resource_limits = dict(getattr(getattr(cfg, "outputs", None), "resource_limits", {}) or {})
    config_limit = _positive_float_or_none(
        resource_limits.get("max_history_memory_mb"), field="outputs.resource_limits.max_history_memory_mb"
    )
    if config_limit is None:
        return float(external_limit)
    return float(min(external_limit, config_limit))


def bytes_from_mb(value_mb: float) -> int:
    return int(float(value_mb) * 1024.0 * 1024.0)


def format_bytes_mb(value: int) -> str:
    return f"{float(value) / (1024.0 * 1024.0):.2f} MB"


def enforce_history_memory_budget(estimate: HistoryMemoryEstimate) -> None:
    if estimate.estimated_peak_bytes <= estimate.limit_bytes:
        return
    raise SimulationMemoryBudgetError(
        "Estimated simulation history memory exceeds the active budget: "
        f"estimated_peak={format_bytes_mb(estimate.estimated_peak_bytes)}, "
        f"limit={format_bytes_mb(estimate.limit_bytes)}, "
        f"samples={estimate.samples}, active_objects={estimate.active_objects}, "
        f"knowledge_pairs={estimate.knowledge_pairs}. "
        f"Raise the caller-controlled cap with {_ENV_MAX_HISTORY_MEMORY_MB} or "
        "--max-history-memory-mb, or reduce duration/dt/object count."
    )


def _config_item_count(values: Any) -> int:
    # Avoid copying each axis of a sweep or each observer's target list.
    # For custom iterables (including subclasses), keep list conversion's
    # iteration, length-hint and error behavior.
    if type(values) is list or type(values) is tuple:
        return len(values)
    return len(list(values or ()))


def _resource_record_bytes(
    specs: dict[str, Any], simulator: Any, samples: int, *, is_rocket: bool, variable_step: bool = False,
) -> int:
    """Budget endpoint control fields and detached records without enumerating steps."""
    power = specs.get("power") or {}
    thermal = specs.get("thermal") or {}
    network = thermal.get("network") or {}
    loads = power.get("controlled_loads") or power.get("loads") or ()
    links = network.get("links", ())
    if not (loads or links) or not samples:
        return 0

    # Endpoint rows retain load rates and energy totals plus controller state.
    controls = [load["thermal_control"] for load in loads if load.get("thermal_control")]
    endpoint_bytes = samples * 2048 * (len(loads) + len(controls))
    if samples == 1:
        return endpoint_bytes

    # Both backends emit one record per load and conductive link for every
    # accepted resource interval, including those between output samples.
    duration = float(simulator.duration_s)
    width = min(float(simulator.dt_s), duration)
    span = min(duration, (samples - 1) * width)
    if not is_rocket:
        # Satellite dynamics already split the output interval before the
        # resource model subdivides each segment. Every segment retains rows.
        dynamics = getattr(simulator, "dynamics", {}) or {}
        orbit = dynamics.get("orbit") or {}
        attitude = dynamics.get("attitude") or {}
        physical_step = float(orbit.get("orbit_substep_s") or width)
        if attitude.get("enabled", True):
            physical_step = min(physical_step, float(attitude.get("attitude_substep_s") or width))
        width = min(width, max(1.0e-9, physical_step))
    max_step = min(float(d.get("max_step_s", 1.0)) for d in (thermal, power) if d.get("enabled"))
    spacing = width / _planned_step_count(width, max_step)
    clocks = {float(control.get("tick_s", 1.0)) for control in controls}
    if variable_step:
        # A step just above k * max_step produces k + 1 records. Bound
        # all interior choices using ceil(w / max_step) / w <=
        # 1 / max_step + 1 / min_width, without assuming aligned clocks.
        intervals = _planned_step_count(span, width) + _planned_step_count(span, max_step)
        fastest = None
    else:
        clocks.add(spacing)
        fastest = min(clocks)
        intervals = _planned_step_count(span, fastest)
    # Aligned slower clocks already fall on the fastest grid. Allow extra
    # splits for other clocks and distinct changes in the declared schedules.
    for clock in clocks:
        if fastest is None or not (clock / fastest).is_integer():
            intervals += _planned_step_count(span, clock) - 1
    schedules = [power.get("load_schedule", ())]
    schedules.extend(load.get("load_schedule") or load.get("schedule") or () for load in loads)
    schedules.extend(face.get("applied_flux_schedule", ()) for face in network.get("surfaces", ()))
    intervals += len({
        point["time_s"] for schedule in schedules for point in schedule
        if 0 < point["time_s"] < duration and (fastest is None or not (point["time_s"] / fastest).is_integer())
    })
    # Rounded dictionary, value and list storage before the peak multiplier.
    return endpoint_bytes + intervals * (1024 * len(loads) + 768 * len(links))


def estimate_history_memory_from_config(
    cfg: Any,
    *,
    samples: int | None = None,
    clocks: CampaignClocks | None = None,
) -> HistoryMemoryEstimate:
    """Estimate retained single-run history using the engine's allocation contract.

    This stays config-only so resource preflight does not instantiate dynamics,
    controllers, bridges, or other user-provided plugins.
    """

    if samples is None:
        duration_s = float(getattr(cfg.simulator, "duration_s", 0.0) or 0.0)
        dt_s = float(getattr(cfg.simulator, "dt_s", 1.0) or 1.0)
        sample_count = _planned_step_count(duration_s, dt_s) + 1
    else:
        sample_count = int(max(samples, 0))

    active = [(str(object_id), section) for object_id, section in iter_object_sections(cfg, enabled_only=True)]
    active_ids = {object_id for object_id, _section in active}
    active_objects = len(active)
    attitude_cfg = dict(dict(getattr(cfg.simulator, "dynamics", {}) or {}).get("attitude", {}) or {})
    attitude_enabled = bool(attitude_cfg.get("enabled", True))

    float_columns = 1  # t_s
    reference_id = default_reference_object_id(cfg, available_ids=active_ids)
    reference_section = next((section for object_id, section in active if object_id == reference_id), None)
    if reference_section is not None and bool(dict(getattr(reference_section, "reference_orbit", {}) or {}).get("enabled", False)):
        float_columns += 6

    knowledge_pairs = 0
    retained_python_bytes_per_sample = 0
    retained_resource_bytes = 0
    rocket_count = 0
    satellite_ids: list[str] = []
    controller_debug_enabled = bool(getattr(getattr(cfg.outputs, "stats", None), "controller_debug", False))

    for object_id, section in active:
        kind = str(getattr(section, "kind", "satellite") or "satellite").strip().lower()
        is_rocket = kind == "rocket"
        if is_rocket:
            rocket_count += 1
            belief_columns = 6
        else:
            satellite_ids.append(object_id)
            belief_columns = 13 if attitude_enabled else 6

        float_columns += 14  # truth
        float_columns += belief_columns
        float_columns += 3  # thrust
        float_columns += 3  # torque
        float_columns += 4  # desired attitude
        if is_rocket:
            float_columns += 1  # throttle history
        elif controller_debug_enabled:
            retained_python_bytes_per_sample += 4096

        if getattr(cfg, "ground_segment", {}).get("enabled", False):
            retained_python_bytes_per_sample += 8192 + 4096 * len(cfg.ground_stations)
        specs = dict(getattr(section, "specs", {}) or {})
        if any(dict(specs.get(name, {}) or {}).get("enabled", False) for name in ("thermal", "power")):
            retained_python_bytes_per_sample += 4096  # resource row dict, values, cumulative ledgers
            retained_resource_bytes += _resource_record_bytes(
                specs, cfg.simulator, sample_count, is_rocket=is_rocket,
                variable_step=clocks is not None and clocks.coarse_case is not None,
            )
            atmospheric_heating = dict(dict(specs.get("thermal", {}) or {}).get("atmospheric_heating", {}) or {})
            if atmospheric_heating.get("enabled", False):
                # Coupling retains four aggregate heat quantities and, when a
                # network face is selected, two face-scoped ledgers in each
                # resource row. Keep the preflight conservative and bounded.
                retained_python_bytes_per_sample += 768
            network = specs.get("thermal", {}).get("network", {})
            node_count = len(network.get("nodes", ()))
            scheduled_faces = sum("applied_flux_schedule" in face for face in network.get("surfaces", ()))
            retained_python_bytes_per_sample += 512 * node_count
            if network.get("materials") or scheduled_faces or atmospheric_heating.get("enabled"):
                # Per-sample node peaks, timestamps, storage and applied power,
                # Each scheduled face retains area, flux, power and cumulative energy.
                retained_python_bytes_per_sample += 512 * node_count + 672 * scheduled_faces
        knowledge = dict(getattr(section, "knowledge", {}) or {})
        target_count = _config_item_count(knowledge.get("targets", ()))
        knowledge_pairs += target_count
        float_columns += 12 * target_count  # estimated state and raw measurement histories

        bridge = getattr(section, "bridge", None)
        if bridge is not None and bool(getattr(bridge, "enabled", False)):
            retained_python_bytes_per_sample += 512

    if rocket_count:
        float_columns += 20  # stage/q/mach plus rocket GNC/navigation metric histories

    reentry_raw = dict(dict(getattr(cfg.simulator, "dynamics", {}) or {}).get("reentry", {}) or {})
    if bool(reentry_raw.get("enabled", False)):
        configured = reentry_raw.get("object_ids", ())
        configured_ids = [configured] if isinstance(configured, str) else list(configured or ())
        configured_ids = [str(item).strip() for item in configured_ids if str(item).strip()]
        if configured_ids and not any(item in {"*", "all"} for item in configured_ids):
            reentry_count = sum(1 for object_id in configured_ids if object_id in active_ids)
        else:
            reentry_count = len(satellite_ids)
        # Keep this local to avoid importing the dynamics stack during ordinary config parsing.
        from sim.dynamics.reentry import REENTRY_METRIC_KEYS

        float_columns += reentry_count * len(REENTRY_METRIC_KEYS)

    heating = cfg.simulator.dynamics.get("aerodynamic_heating", {})
    if heating.get("enabled"):
        from sim.dynamics.reentry import HEATING_METRIC_KEYS, heating_object_ids

        float_columns += len(heating_object_ids(cfg.simulator.dynamics, active_ids)) * len(HEATING_METRIC_KEYS)

    itemsize = 8
    array_bytes = int(sample_count * float_columns * itemsize) + int(
        sample_count * retained_python_bytes_per_sample
    )
    array_bytes += retained_resource_bytes
    # Packet lists are separate from sampled arrays and do not enlarge
    # NPZ files. A passive flight stack retained about 6 KiB per invocation
    # across 20 s runs with 21–2001 releases. Budget 8 KiB even with review
    # and full logs disabled. Dynamic allocations cover their current span.
    releases = 0
    if sample_count:
        span_s = min(cfg.simulator.duration_s, (sample_count - 1) * cfg.simulator.dt_s)
        releases = flight_software_releases(cfg, 0, clocks.periods if clocks else {}, span_s=span_s)
    estimated_peak_bytes = 2 * array_bytes + 8192 * releases
    return HistoryMemoryEstimate(
        samples=sample_count,
        active_objects=max(active_objects, 1),
        knowledge_pairs=knowledge_pairs,
        array_bytes=array_bytes,
        estimated_peak_bytes=estimated_peak_bytes,
        limit_bytes=bytes_from_mb(configured_history_memory_limit_mb(cfg)),
    )


def resource_profile(name: str | None) -> ResourceProfile:
    key = str(name or "config").strip().lower()
    if not key:
        key = "config"
    if key not in RESOURCE_PROFILES:
        available = ", ".join(sorted(RESOURCE_PROFILES))
        raise ValueError(f"Unknown resource profile {name!r}. Available: {available}")
    return RESOURCE_PROFILES[key]


def _dict_section(root: dict[str, Any], key: str) -> dict[str, Any]:
    value = root.get(key)
    if isinstance(value, dict):
        return dict(value)
    return {}


def apply_resource_profile_to_config_dict(root: dict[str, Any], profile_name: str | None) -> dict[str, Any]:
    """Return a config copy with conservative resource-profile rewrites applied."""
    profile = resource_profile(profile_name)
    out = deepcopy(dict(root))
    if profile.name == "off":
        simulator = _dict_section(out, "simulator")
        simulator["resource_profile"] = "off"
        out["simulator"] = simulator
        outputs = _dict_section(out, "outputs")
        resource_limits = _dict_section(outputs, "resource_limits")
        resource_limits["checkpoint_enabled"] = False
        resource_limits["throttle_enabled"] = False
        outputs["resource_limits"] = resource_limits
        mc_outputs = _dict_section(outputs, "monte_carlo")
        mc_outputs["checkpoint_enabled"] = False
        outputs["monte_carlo"] = mc_outputs
        out["outputs"] = outputs
        return out

    simulator = _dict_section(out, "simulator")
    simulator["resource_profile"] = profile.name
    simulator_execution = _dict_section(simulator, "execution")
    object_parallelism = _dict_section(simulator_execution, "object_parallelism")
    if profile.force_serial:
        if str(simulator_execution.get("policy", "configured") or "configured").strip().lower() != "parallel":
            simulator_execution["policy"] = "serial"
        object_parallelism["enabled"] = False
        object_parallelism["backend"] = "serial"
        object_parallelism["workers"] = 1
    elif profile.max_parallel_workers is not None and (
        object_parallelism.get("enabled", False)
        or str(simulator_execution.get("policy", "")).strip().lower() in {"auto", "parallel"}
    ):
        current = int(object_parallelism.get("workers", 0) or 0)
        if current <= 0:
            object_parallelism["workers"] = int(profile.max_parallel_workers)
        else:
            object_parallelism["workers"] = int(max(1, min(current, profile.max_parallel_workers)))
    if object_parallelism:
        simulator_execution["object_parallelism"] = object_parallelism
        simulator["execution"] = simulator_execution
    out["simulator"] = simulator

    outputs = _dict_section(out, "outputs")
    resource_limits = _dict_section(outputs, "resource_limits")
    resource_limits.setdefault("checkpoint_enabled", bool(profile.checkpoint_enabled))
    resource_limits.setdefault("throttle_enabled", bool(profile.throttle_enabled))
    if profile.min_available_memory_mb is not None:
        resource_limits.setdefault("min_available_memory_mb", float(profile.min_available_memory_mb))
    if profile.hard_min_available_memory_mb is not None:
        resource_limits.setdefault("hard_min_available_memory_mb", float(profile.hard_min_available_memory_mb))
    if profile.max_load_per_cpu is not None:
        resource_limits.setdefault("max_load_per_cpu", float(profile.max_load_per_cpu))
    resource_limits.setdefault("resource_pause_seconds", float(profile.pause_seconds))
    resource_limits.setdefault("resource_max_wait_s", float(profile.max_wait_s))
    outputs["resource_limits"] = resource_limits

    if profile.disable_plots:
        plots = _dict_section(outputs, "plots")
        plots["enabled"] = False
        outputs["plots"] = plots

    mc_outputs = _dict_section(outputs, "monte_carlo")
    mc_outputs.setdefault("checkpoint_enabled", bool(profile.checkpoint_enabled))
    outputs["monte_carlo"] = mc_outputs
    out["outputs"] = outputs

    mc = _dict_section(out, "monte_carlo")
    if mc.get("enabled", False):
        if profile.force_serial:
            mc["parallel_enabled"] = False
            mc["parallel_workers"] = 1
        elif profile.max_parallel_workers is not None:
            current = int(mc.get("parallel_workers", 0) or 0)
            if current <= 0:
                mc["parallel_workers"] = int(profile.max_parallel_workers)
            else:
                mc["parallel_workers"] = int(max(1, min(current, profile.max_parallel_workers)))
        out["monte_carlo"] = mc

    analysis = _dict_section(out, "analysis")
    execution = _dict_section(analysis, "execution")
    if analysis.get("enabled", False):
        if profile.force_serial:
            execution["parallel_enabled"] = False
            execution["parallel_workers"] = 1
        elif profile.max_parallel_workers is not None:
            current = int(execution.get("parallel_workers", 0) or 0)
            if current <= 0:
                execution["parallel_workers"] = int(profile.max_parallel_workers)
            else:
                execution["parallel_workers"] = int(max(1, min(current, profile.max_parallel_workers)))
        analysis["execution"] = execution
        out["analysis"] = analysis
    return out


def _read_proc_mem_available_mb() -> tuple[float | None, float | None]:
    meminfo = "/proc/meminfo"
    if not os.path.exists(meminfo):
        return None, None
    values: dict[str, float] = {}
    try:
        with open(meminfo, encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    values[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    except OSError:
        return None, None
    return values.get("MemTotal"), values.get("MemAvailable")


def _run_text(command: list[str], timeout_s: float = 1.0) -> str:
    try:
        proc = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout_s)
    except Exception:
        return ""
    return proc.stdout.strip()


def _read_macos_memory_mb() -> tuple[float | None, float | None]:
    if platform.system() != "Darwin":
        return None, None
    total_mb: float | None = None
    total_text = _run_text(["sysctl", "-n", "hw.memsize"])
    try:
        total_mb = float(total_text) / (1024.0 * 1024.0) if total_text else None
    except ValueError:
        total_mb = None

    vm_text = _run_text(["vm_stat"])
    if not vm_text:
        return total_mb, None
    parsed_total_mb, available_mb = _parse_macos_vm_stat_mb(vm_text)
    if total_mb is None:
        total_mb = parsed_total_mb
    return total_mb, available_mb


def _parse_macos_memory_pressure(text: str) -> tuple[float | None, float | None]:
    total_mb: float | None = None
    free_percent: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("The system has "):
            parts = stripped.split()
            try:
                total_bytes = int(parts[3])
            except (IndexError, ValueError):
                continue
            total_mb = float(total_bytes) / (1024.0 * 1024.0)
        elif stripped.startswith("System-wide memory free percentage:"):
            raw = stripped.partition(":")[2].strip().rstrip("%")
            try:
                free_percent = float(raw)
            except ValueError:
                continue
    return total_mb, free_percent


def _read_macos_memory_pressure() -> tuple[float | None, float | None]:
    if platform.system() != "Darwin":
        return None, None
    text = _run_text(["memory_pressure", "-Q"])
    if not text:
        return None, None
    return _parse_macos_memory_pressure(text)


def _parse_macos_vm_stat_mb(vm_text: str) -> tuple[float | None, float | None]:
    page_size = 4096.0
    values: dict[str, float] = {}
    for line in vm_text.splitlines():
        if "page size of" in line:
            words = [w for w in line.replace(".", "").split() if w.isdigit()]
            if words:
                page_size = float(words[-1])
            continue
        label, _, raw_value = line.partition(":")
        key = label.strip()
        value_text = raw_value.strip().rstrip(".").replace(",", "")
        try:
            values[key] = float(value_text)
        except ValueError:
            continue

    # macOS keeps useful cache in inactive/speculative pages. Counting only
    # "Pages free" makes ordinary desktops look exhausted and causes false
    # resource-preflight pressure for runs that only need modest memory.
    available_pages = sum(
        values.get(key, 0.0)
        for key in (
            "Pages free",
            "Pages speculative",
            "Pages inactive",
            "Pages purgeable",
        )
    )
    total_pages = sum(
        values.get(key, 0.0)
        for key in (
            "Pages free",
            "Pages active",
            "Pages inactive",
            "Pages speculative",
            "Pages wired down",
            "Pages occupied by compressor",
        )
    )
    available_mb = (available_pages * page_size) / (1024.0 * 1024.0) if available_pages > 0 else None
    total_mb = (total_pages * page_size) / (1024.0 * 1024.0) if total_pages > 0 else None
    return total_mb, available_mb


def _memory_bytes_to_mb(total_bytes: int, available_bytes: int) -> tuple[float, float]:
    return float(total_bytes) / (1024.0 * 1024.0), float(available_bytes) / (1024.0 * 1024.0)


def _read_windows_memory_mb() -> tuple[float | None, float | None]:
    if platform.system() != "Windows":
        return None, None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        if not ok:
            return None, None
        return _memory_bytes_to_mb(int(status.ullTotalPhys), int(status.ullAvailPhys))
    except Exception:
        return None, None


def current_resource_snapshot() -> ResourceSnapshot:
    cpu_count = int(os.cpu_count() or 1)
    load_1m: float | None = None
    try:
        load_1m = float(os.getloadavg()[0])
    except (AttributeError, OSError):
        load_1m = None
    memory_pressure_free_percent = None
    total_mb, available_mb = _read_proc_mem_available_mb()
    if total_mb is None and available_mb is None:
        total_mb, available_mb = _read_macos_memory_mb()
        pressure_total_mb, memory_pressure_free_percent = _read_macos_memory_pressure()
        if pressure_total_mb is not None:
            total_mb = pressure_total_mb
        if total_mb is not None and memory_pressure_free_percent is not None:
            available_mb = total_mb * memory_pressure_free_percent / 100.0
    if total_mb is None and available_mb is None:
        total_mb, available_mb = _read_windows_memory_mb()
    return ResourceSnapshot(
        timestamp_s=time.monotonic(),
        cpu_count=cpu_count,
        load_1m=load_1m,
        total_memory_mb=total_mb,
        available_memory_mb=available_mb,
        memory_pressure_free_percent=memory_pressure_free_percent,
    )


def _resource_limits_dict(cfg: Any) -> dict[str, Any]:
    limits = dict(getattr(getattr(cfg, "outputs", None), "resource_limits", {}) or {})
    simulator_profile = getattr(getattr(cfg, "simulator", None), "resource_profile", None)
    if simulator_profile not in (None, ""):
        limits["resource_profile"] = str(simulator_profile)
    return limits


def checkpoint_enabled(cfg: Any, mc_out_cfg: dict[str, Any] | None = None) -> bool:
    mc_out = dict(mc_out_cfg or {})
    if "checkpoint_enabled" in mc_out:
        return bool(mc_out.get("checkpoint_enabled"))
    limits = _resource_limits_dict(cfg)
    if "checkpoint_enabled" in limits:
        return bool(limits.get("checkpoint_enabled"))
    return bool(resource_profile(limits.get("resource_profile", "config")).checkpoint_enabled)


class ResourceGovernor:
    def __init__(self, cfg: Any, *, emit: Any = None) -> None:
        limits = _resource_limits_dict(cfg)
        profile = resource_profile(limits.get("resource_profile", "config"))
        self.profile = profile
        self.enabled = bool(limits.get("throttle_enabled", profile.throttle_enabled))
        self.min_available_memory_mb = _optional_float(
            limits.get("min_available_memory_mb"), profile.min_available_memory_mb
        )
        self.hard_min_available_memory_mb = _optional_float(
            limits.get("hard_min_available_memory_mb"), profile.hard_min_available_memory_mb
        )
        self.max_load_per_cpu = _optional_float(limits.get("max_load_per_cpu"), profile.max_load_per_cpu)
        pause_seconds = limits.get("resource_pause_seconds", profile.pause_seconds)
        if pause_seconds in (None, ""):
            pause_seconds = profile.pause_seconds
        max_wait_s = limits.get("resource_max_wait_s", profile.max_wait_s)
        if max_wait_s in (None, ""):
            max_wait_s = profile.max_wait_s
        if isinstance(pause_seconds, bool) or isinstance(max_wait_s, bool):
            raise ValueError("resource wait settings must be numeric, not boolean.")
        self.pause_seconds = float(pause_seconds)
        self.max_wait_s = float(max_wait_s)
        if not math.isfinite(self.pause_seconds) or self.pause_seconds <= 0.0:
            raise ValueError("outputs.resource_limits.resource_pause_seconds must be positive and finite.")
        if not math.isfinite(self.max_wait_s) or self.max_wait_s < 0.0:
            raise ValueError("outputs.resource_limits.resource_max_wait_s must be nonnegative and finite.")
        self.emit = emit
        estimate = estimate_resource_requirements(cfg)
        self.estimated_incremental_memory_mb = float(estimate.estimated_incremental_memory_mb)
        self.wait_event_count = 0
        self.total_wait_s = 0.0

    def projected_available_memory_mb(self, snapshot: ResourceSnapshot) -> float | None:
        if snapshot.available_memory_mb is None:
            return None
        return float(snapshot.available_memory_mb) - self.estimated_incremental_memory_mb

    def pressure_reasons(self, snapshot: ResourceSnapshot, *, include_load: bool = True) -> list[str]:
        reasons: list[str] = []
        projected_mb = self.projected_available_memory_mb(snapshot)
        if self.min_available_memory_mb is not None and projected_mb is not None:
            if projected_mb < self.min_available_memory_mb:
                reasons.append(
                    f"projected post-start headroom {projected_mb:.0f} MB < {self.min_available_memory_mb:.0f} MB"
                )
        if (
            snapshot.memory_pressure_free_percent is not None
            and snapshot.memory_pressure_free_percent < MACOS_MEMORY_PRESSURE_WARN_PERCENT
        ):
            reasons.append(
                f"macOS memory-pressure free percentage {snapshot.memory_pressure_free_percent:.0f}% "
                f"< {MACOS_MEMORY_PRESSURE_WARN_PERCENT:.0f}%"
            )
        if include_load and self.max_load_per_cpu is not None and snapshot.load_per_cpu is not None:
            if snapshot.load_per_cpu > self.max_load_per_cpu:
                reasons.append(f"load/core {snapshot.load_per_cpu:.2f} > {self.max_load_per_cpu:.2f}")
        return reasons

    def assert_safe_to_start(self) -> ResourceSnapshot:
        snapshot = current_resource_snapshot()
        if not self.enabled:
            return snapshot
        if (
            (self.min_available_memory_mb is not None or self.hard_min_available_memory_mb is not None)
            and snapshot.available_memory_mb is None
            and snapshot.memory_pressure_free_percent is None
        ):
            raise ResourcePressureError(
                "Memory telemetry is unavailable, so the configured memory safety floor cannot be enforced."
            )
        if (
            snapshot.memory_pressure_free_percent is not None
            and snapshot.memory_pressure_free_percent < MACOS_MEMORY_PRESSURE_CRITICAL_PERCENT
        ):
            raise ResourcePressureError(
                "macOS reports critical memory pressure: "
                f"free={snapshot.memory_pressure_free_percent:.0f}%, "
                f"critical={MACOS_MEMORY_PRESSURE_CRITICAL_PERCENT:.0f}%."
            )
        projected_mb = self.projected_available_memory_mb(snapshot)
        if (
            self.hard_min_available_memory_mb is not None
            and projected_mb is not None
            and projected_mb < self.hard_min_available_memory_mb
        ):
            raise ResourcePressureError(
                "Projected post-start memory headroom is below the hard safety floor: "
                f"available={snapshot.available_memory_mb:.0f} MB, "
                f"estimated_increment={self.estimated_incremental_memory_mb:.1f} MB, "
                f"projected={projected_mb:.0f} MB, "
                f"floor={self.hard_min_available_memory_mb:.0f} MB."
            )
        return snapshot

    def wait_for_capacity(self, *, context: str = "batch run", include_load: bool = True) -> ResourceSnapshot:
        snapshot = self.assert_safe_to_start()
        if not self.enabled:
            return snapshot
        started = time.monotonic()
        waited = False
        while True:
            reasons = self.pressure_reasons(snapshot, include_load=include_load)
            if not reasons:
                if waited:
                    waited_s = max(time.monotonic() - started, 0.0)
                    self.wait_event_count += 1
                    self.total_wait_s += waited_s
                    if self.emit is not None:
                        self.emit(f"Resuming {context} after {waited_s:.1f}s of resource waiting.")
                return snapshot
            remaining_s = self.max_wait_s - (time.monotonic() - started)
            if remaining_s <= 0.0:
                raise ResourcePressureError(
                    f"Resource pressure remained high before {context}: " + "; ".join(reasons)
                )
            delay_s = min(self.pause_seconds, remaining_s)
            if self.emit is not None and not waited:
                self.emit(
                    f"Throttling {context}: " + "; ".join(reasons) + f"; waiting {delay_s:g}s."
                )
            waited = True
            time.sleep(delay_s)
            snapshot = self.assert_safe_to_start()

    def telemetry(self) -> dict[str, Any]:
        return {
            "wait_event_count": int(self.wait_event_count),
            "total_wait_s": float(self.total_wait_s),
            "estimated_incremental_memory_mb": float(self.estimated_incremental_memory_mb),
        }


def _optional_float(value: Any, default: float | None) -> float | None:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError("resource limit values must be numeric, not boolean.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("resource limit values must be finite.")
    if parsed < 0.0:
        raise ValueError("resource limit values must be nonnegative.")
    return parsed


def _active_object_count(cfg: Any) -> int:
    object_ids = {str(object_id) for object_id, _agent in iter_object_sections(cfg, enabled_only=True)}
    return max(len(object_ids), 1)


def _study_type(cfg: Any) -> str:
    analysis = getattr(cfg, "analysis", None)
    if bool(getattr(analysis, "enabled", False)):
        return str(getattr(analysis, "study_type", "monte_carlo") or "monte_carlo").strip().lower()
    if bool(getattr(getattr(cfg, "monte_carlo", None), "enabled", False)):
        return "monte_carlo"
    return "single_run"


def _sensitivity_run_count(cfg: Any) -> int:
    sensitivity = getattr(getattr(cfg, "analysis", None), "sensitivity", None)
    method = str(getattr(sensitivity, "method", "one_at_a_time") or "one_at_a_time").strip().lower()
    params = list(getattr(sensitivity, "parameters", []) or [])
    if method == "lhs":
        return max(int(getattr(sensitivity, "samples", 0) or 0), 0)
    if method == "two_parameter_grid" and len(params) == 2:
        rows = _config_item_count(getattr(params[0], "values", ()))
        columns = _config_item_count(getattr(params[1], "values", ()))
        return rows * columns
    return sum(_config_item_count(getattr(param, "values", ())) for param in params)


def _incremental_memory_mb(
    *,
    history_mb_per_run: float,
    effective_workers: int,
    plots_enabled: bool,
) -> float:
    workers = max(int(effective_workers), 1)
    worker_overhead_mb = float(max(workers - 1, 0)) * DEFAULT_PARALLEL_WORKER_OVERHEAD_MB
    plot_overhead_mb = DEFAULT_PLOT_OVERHEAD_MB if plots_enabled else 0.0
    return float(history_mb_per_run) * float(workers) + worker_overhead_mb + plot_overhead_mb


def _metric_gate_entries(gates: Any) -> list[dict[str, Any]]:
    if isinstance(gates, list):
        return [dict(item) for item in gates if isinstance(item, dict)]
    if not isinstance(gates, dict):
        return []
    entries: list[dict[str, Any]] = []
    for key in ("metric_gates", "metrics", "generic"):
        raw = gates.get(key)
        if isinstance(raw, list):
            entries.extend(dict(item) for item in raw if isinstance(item, dict))
    return entries


def _monte_carlo_retains_full_payloads(cfg: Any) -> bool:
    from sim.execution.metrics import _metric_paths_need_payload, normalize_study_metric_specs

    monte_carlo_outputs = dict(getattr(getattr(cfg, "outputs", None), "monte_carlo", {}) or {})
    metrics = getattr(getattr(cfg, "analysis", None), "metrics", ())
    paths = [spec["path"] for spec in normalize_study_metric_specs(metrics)]
    paths.extend(
        str(gate.get("metric", "") or gate.get("path", "") or "").strip()
        for gate in _metric_gate_entries(monte_carlo_outputs.get("gates", {}) or {})
    )
    return _metric_paths_need_payload(paths)


def _retained_payload_run_count(cfg: Any, *, study_type: str, runs: int) -> int:
    if study_type == "monte_carlo":
        return max(int(runs), 0) if _monte_carlo_retains_full_payloads(cfg) else 0
    if study_type != "sensitivity":
        return 0
    retained_runs = max(int(runs), 0)
    retention = getattr(cfg.outputs, "campaign_retention", None)
    if retention and retention.get("mode", "stats") == "stats":
        from sim.execution.metrics import normalize_study_metric_specs

        # Stats reduce the review rows, then compact_iteration_result removes
        # the history. Keep the conservative allowance for arbitrary cached
        # paths that can point directly to an array, and for fields mode.
        specs = normalize_study_metric_specs(cfg.analysis.metrics)
        if all(spec["path"].startswith(("summary.", "derived.")) for spec in specs):
            retained_runs = 0
    baseline = getattr(getattr(cfg, "analysis", None), "baseline", None)
    baseline_mode = str(getattr(baseline, "mode", "none") or "none").strip().lower()
    if baseline_mode == "run" or (baseline_mode == "none" and bool(getattr(baseline, "enabled", False))):
        retained_runs += 1
    return retained_runs


def _raise_risk(current: str, candidate: str) -> str:
    order = {"safe": 0, "moderate": 1, "heavy": 2, "unsafe": 3}
    return candidate if order[candidate] > order[current] else current


def _study_run_count(cfg: Any, study_type: str) -> int:
    if study_type == "monte_carlo":
        return int(getattr(cfg.monte_carlo, "iterations", 1))
    if study_type == "sensitivity":
        return max(_sensitivity_run_count(cfg), 1)
    return 1


def estimate_output_mb(cfg: Any) -> float:
    """Check output requirements before the CLI creates or archives evidence."""
    study_type = _study_type(cfg)
    clocks = campaign_clocks(cfg, study_type)
    return forecast_outputs(
        cfg,
        clocks=clocks,
        history=estimate_history_memory_from_config(clocks.case, clocks=clocks),
        runs=_study_run_count(cfg, study_type),
        workers=1,
        batch=study_type != "single_run",
    ).total_mb


def _campaign_has_fixed_object_limits(cfg: Any, study_type: str) -> bool:
    """Only narrow the forecast when all draws leave membership and execution policy fixed."""
    if study_type == "sensitivity":
        paths = [param.parameter_path for param in cfg.analysis.sensitivity.parameters]
    else:
        mc = cfg.monte_carlo
        paths = [variation.parameter_path for variation in getattr(mc, "variations", ())]
        paths.extend(path for group in getattr(mc, "correlated_normals", ()) for path in group.parameter_paths)
        paths.extend(path for bundle in getattr(mc, "bundles", ()) for option in bundle.options for path in option.values)
    for path in paths:
        # Both objects.<id>.<field> and <id>.<field> can address an object.
        # Keep the original reservation for whole-object or non-object draws.
        parts = str(path).removeprefix("objects.").split(".")
        if (
            len(parts) < 2 or parts[0] == "simulator" or parts[0] not in getattr(cfg, "objects", {})
            or parts[1] == "enabled"
        ):
            return False
    return True


def estimate_resource_requirements(cfg: Any) -> ResourceEstimate:
    study_type = _study_type(cfg)
    runs = _study_run_count(cfg, study_type)
    clocks = campaign_clocks(cfg, study_type)
    history_estimate = estimate_history_memory_from_config(clocks.case, clocks=clocks)
    steps = history_estimate.samples - 1
    if study_type == "monte_carlo":
        parallel_enabled = bool(getattr(cfg.monte_carlo, "parallel_enabled", False))
        requested_workers = int(getattr(cfg.monte_carlo, "parallel_workers", 0) or 0) if parallel_enabled else 1
    elif study_type == "sensitivity":
        execution = getattr(getattr(cfg, "analysis", None), "execution", None)
        parallel_enabled = bool(getattr(execution, "parallel_enabled", False))
        requested_workers = int(getattr(execution, "parallel_workers", 0) or 0) if parallel_enabled else 1
    else:
        parallel_enabled = False
        requested_workers = 1
    if parallel_enabled and requested_workers <= 0:
        requested_workers = max(1, int(os.cpu_count() or 1) - 1)
    effective_workers = max(1, min(requested_workers, max(runs, 1)))
    limits = _resource_limits_dict(cfg)
    profile = resource_profile(limits.get("resource_profile", "config"))
    if profile.force_serial:
        effective_workers = 1
    elif profile.max_parallel_workers is not None:
        effective_workers = max(1, min(effective_workers, int(profile.max_parallel_workers)))
    active_objects = _active_object_count(cfg)
    hierarchical_processes = effective_workers
    object_workers_per_run = 0
    fixed_object_limits = study_type == "single_run"
    prepared_config_memory_mb = 0.0
    if study_type in {"monte_carlo", "sensitivity"} and runs > 0:
        try:
            from sim.execution.hierarchical import plan_hierarchical_execution
        except ModuleNotFoundError as exc:
            if exc.name != "sim.execution.hierarchical":
                raise
        else:
            config_root = cfg.to_dict() if callable(getattr(cfg, "to_dict", None)) else {}
            serialized_root_bytes = len(
                json.dumps(config_root, sort_keys=True, default=str).encode("utf-8")
            )
            # Estimate retained campaign configuration memory arithmetically.
            # Resource preflight must remain bounded and must not materialize
            # every deep-copied trial before it can refuse an oversized study.
            prepared_config_memory_mb = (
                serialized_root_bytes * max(runs, 1) / (1024.0 * 1024.0)
            )
            hierarchy = plan_hierarchical_execution(
                task_roots=(config_root,),
                task_count=max(runs, 1),
                requested_campaign_workers=requested_workers if parallel_enabled else 1,
                profile=profile,
            )
            effective_workers = int(hierarchy.campaign_workers)
            object_workers_per_run = int(hierarchy.object_workers_per_run)
            if object_workers_per_run and _campaign_has_fixed_object_limits(cfg, study_type):
                from sim.execution.worker_budget import object_worker_limit

                fixed_object_limits = True
                execution = dict(getattr(cfg.simulator, "execution", {}) or {})
                objects = dict(execution.get("object_parallelism", {}) or {})
                slots, _ = object_worker_limit(
                    objects, active_objects, profile.max_parallel_workers, cpu_count=os.cpu_count,
                )
                if active_objects < int(objects.get("min_objects", 3)) or slots <= 1:
                    object_workers_per_run = 0
                else:
                    object_workers_per_run = min(object_workers_per_run, slots)
            hierarchical_processes = effective_workers * (1 + object_workers_per_run)
    if study_type == "single_run" and not profile.force_serial:
        execution = dict(getattr(cfg.simulator, "execution", {}) or {})
        objects = dict(execution.get("object_parallelism", {}) or {})
        if (
            objects.get("enabled") and objects.get("backend") == "process_pool"
            and active_objects >= int(objects.get("min_objects", 3))
        ):
            from sim.execution.worker_budget import object_worker_limit

            slots, _ = object_worker_limit(
                objects, active_objects, profile.max_parallel_workers, cpu_count=os.cpu_count,
            )
            if slots > 1:
                object_workers_per_run = slots
                hierarchical_processes = 1 + slots
    estimated_history_mb_per_run = history_estimate.estimated_peak_mb
    # An object worker gets a bounded snapshot. Only its run owner retains
    # full history. Keep the conservative estimate for variable campaigns.
    history_workers = effective_workers if fixed_object_limits else hierarchical_processes
    estimated_parallel_history_mb = estimated_history_mb_per_run * history_workers
    plots_enabled = bool(getattr(getattr(cfg, "outputs", None), "plots", {}).get("enabled", True))
    estimated_incremental_memory_mb = _incremental_memory_mb(
        history_mb_per_run=estimated_history_mb_per_run,
        effective_workers=history_workers,
        plots_enabled=plots_enabled,
    )
    estimated_incremental_memory_mb += (
        hierarchical_processes - history_workers
    ) * DEFAULT_PARALLEL_WORKER_OVERHEAD_MB
    estimated_incremental_memory_mb += prepared_config_memory_mb
    retained_payload_runs = _retained_payload_run_count(cfg, study_type=study_type, runs=runs)
    if retained_payload_runs:
        estimated_incremental_memory_mb += estimated_history_mb_per_run * retained_payload_runs
    snapshot = current_resource_snapshot()
    projected_available_memory_mb = (
        None
        if snapshot.available_memory_mb is None
        else float(snapshot.available_memory_mb) - estimated_incremental_memory_mb
    )
    acceleration = acceleration_settings_from_config(cfg)
    min_available_mb = _optional_float(limits.get("min_available_memory_mb"), profile.min_available_memory_mb)
    hard_min_available_mb = _optional_float(
        limits.get("hard_min_available_memory_mb"), profile.hard_min_available_memory_mb
    )
    max_load_per_cpu = _optional_float(limits.get("max_load_per_cpu"), profile.max_load_per_cpu)
    notes: list[str] = []
    if prepared_config_memory_mb > 0.0:
        notes.append(f"prepared campaign configs retain approximately {prepared_config_memory_mb:.2f} MB")
    risk = "safe"
    if retained_payload_runs:
        notes.append(f"full run payloads retained for {retained_payload_runs} batch runs")
    forecast = forecast_outputs(
        cfg,
        clocks=clocks,
        history=history_estimate,
        runs=runs,
        workers=min(effective_workers, max(1, snapshot.cpu_count)),
        batch=study_type != "single_run",
    )
    disk_mb = available_output_mb(cfg.outputs.output_dir)
    remaining_disk_mb = None if disk_mb is None else disk_mb - forecast.total_mb
    # A second copy of the same footprint is a useful margin for an approximate
    # forecast. Do not use elapsed time or raw step counts as admission limits.
    if history_estimate.estimated_peak_bytes > history_estimate.limit_bytes:
        risk = "unsafe"
        notes.append("per-run history exceeds the configured memory budget")
    if projected_available_memory_mb is not None:
        if projected_available_memory_mb <= 0:
            risk = "unsafe"
            notes.append("estimated memory demand exhausts available memory")
        elif projected_available_memory_mb < estimated_incremental_memory_mb:
            risk = _raise_risk(risk, "moderate")
            notes.append("estimated allocation uses over half of available memory")
    if remaining_disk_mb is not None:
        if remaining_disk_mb <= 0:
            risk = "unsafe"
            notes.append("estimated writes exceed free disk space on the output volume")
        elif remaining_disk_mb < forecast.total_mb:
            risk = _raise_risk(risk, "moderate")
            notes.append("estimated writes use over half of free output volume space")
    if snapshot.cpu_count > 0 and hierarchical_processes > snapshot.cpu_count:
        risk = _raise_risk(risk, "moderate")
        notes.append("parallel workers exceed available logical CPUs")
    if object_workers_per_run and study_type == "single_run":
        notes.append(
            f"budgeted up to {object_workers_per_run} object processes plus the owner, "
            "subject to runtime eligibility and policy"
        )
    elif object_workers_per_run:
        notes.append(
            f"hierarchical execution may launch {effective_workers} campaign workers plus "
            f"{object_workers_per_run} object workers per active run "
            f"({hierarchical_processes} worker processes total)"
        )
    if plots_enabled and runs > 1:
        notes.append("plots enabled for a batch workflow")
    if (
        snapshot.memory_pressure_free_percent is not None
        and snapshot.memory_pressure_free_percent < MACOS_MEMORY_PRESSURE_CRITICAL_PERCENT
    ):
        risk = "unsafe"
        notes.append("macOS reports critical memory pressure")
    elif (
        snapshot.memory_pressure_free_percent is not None
        and snapshot.memory_pressure_free_percent < MACOS_MEMORY_PRESSURE_WARN_PERCENT
    ):
        risk = _raise_risk(risk, "heavy")
        notes.append("macOS reports elevated memory pressure")
    if (
        # Only an isolated host with a separate memory guard may delegate
        # missing telemetry. Never let delegation clear an unrelated refusal.
        risk != "unsafe"
        and (min_available_mb is not None or hard_min_available_mb is not None)
        and snapshot.available_memory_mb is None
        and snapshot.memory_pressure_free_percent is None
    ):
        risk = "unsafe"
        notes.append("memory telemetry is unavailable for the configured safety floor")
    if hard_min_available_mb is not None and projected_available_memory_mb is not None:
        if projected_available_memory_mb < hard_min_available_mb:
            risk = "unsafe"
            notes.append("projected post-start memory is below the hard safety floor")
    if min_available_mb is not None and projected_available_memory_mb is not None:
        if projected_available_memory_mb < min_available_mb and risk != "unsafe":
            risk = _raise_risk(risk, "heavy")
            notes.append("projected post-start memory is below the profile's preferred headroom")
    if (
        hierarchical_processes > 1
        and max_load_per_cpu is not None
        and snapshot.load_per_cpu is not None
        and snapshot.load_per_cpu > max_load_per_cpu
    ):
        risk = _raise_risk(risk, "heavy")
        notes.append("current system load is elevated for a parallel launch")
    return ResourceEstimate(
        profile=str(_resource_limits_dict(cfg).get("resource_profile", "config") or "config"),
        study_type=study_type,
        runs=runs,
        steps_per_run=steps,
        requested_workers=requested_workers,
        effective_workers=effective_workers,
        active_objects=active_objects,
        plots_enabled=plots_enabled,
        checkpoint_enabled=checkpoint_enabled(
            cfg, getattr(cfg.outputs, "monte_carlo", None) if study_type == "monte_carlo" else None,
        ),
        estimated_history_mb_per_run=estimated_history_mb_per_run,
        estimated_parallel_history_mb=estimated_parallel_history_mb,
        estimated_incremental_memory_mb=estimated_incremental_memory_mb,
        current_available_memory_mb=snapshot.available_memory_mb,
        projected_available_memory_mb=projected_available_memory_mb,
        memory_pressure_free_percent=snapshot.memory_pressure_free_percent,
        load_per_cpu=snapshot.load_per_cpu,
        acceleration_mode=acceleration.requested_mode,
        acceleration_backend=acceleration.effective_backend,
        risk=risk,
        notes=tuple(notes),
        hierarchical_processes=hierarchical_processes,
        object_workers_per_run=object_workers_per_run,
        estimated_runtime_s=sum(forecast.runtime_range_s) / 2,
        estimated_runtime_range_s=forecast.runtime_range_s,
        estimated_output_mb=forecast.total_mb,
        estimated_review_mb=forecast.review_mb,
        current_free_disk_mb=disk_mb,
        projected_free_disk_mb=remaining_disk_mb,
        forecast_notes=forecast.notes + (("Output volume free space unavailable.",) if disk_mb is None else ()),
    )
