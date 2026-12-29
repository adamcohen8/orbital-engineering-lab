from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from sim.acceleration.settings import acceleration_context_from_config, acceleration_settings_from_config
from sim.aero import AeroState, resolve_vehicle_aero_properties
from sim.config import (
    SimulationScenarioConfig,
    configured_objects,
    default_reference_object_id,
    relative_reference_for_object,
    scenario_config_from_dict,
)
from sim.config.plugin_validation import _uses_sampled_rocket_guidance
from sim.core.models import Command, StateBelief, StateTruth
from sim.dynamics.attitude.rigid_body import (
    activate_attitude_guardrail_stats,
    new_attitude_guardrail_stats,
)
from sim.dynamics.orbit.atmosphere import altitude_km_from_eci
from sim.dynamics.orbit.epoch import TIME_DEPENDENT_ENV_CACHE_KEY
from sim.dynamics.orbit.frames import (
    FRAME_MODEL_SIMPLE_GMST,
    FrameContext,
    frame_context_from_mapping,
    normalize_frame_model,
)
from sim.dynamics.orbit.spherical_harmonics import configure_spherical_harmonics_env
from sim.dynamics.orbit.tle import tle_block_initialization_metadata
from sim.dynamics.reentry import (
    HEATING_METRIC_KEYS,
    REENTRY_METRIC_KEYS,
    ReentryObjectProperties,
    atmospheric_flow_for_state,
    heating_object_ids,
    record_atmospheric_sample,
    reentry_config_from_dynamics,
)
from sim.execution.collisions import SphericalCollisionStepper
from sim.execution.object_step_coordinator import ObjectStepCoordinator
from sim.execution.object_workers import (
    ObjectKnowledgeSyncResult,
    ObjectStepBackendUnavailable,
    ObjectStepExecutor,
    ObjectStepInput,
    ObjectStepResult,
    SerialObjectStepExecutor,
)
from sim.execution.runtime_profile import _RuntimeProfiler
from sim.execution.single_run_history import SingleRunHistoryStore
from sim.execution.system_forces import SystemForceStepper
from sim.execution.timeline import SimulationTimeline, TimelineInputError
from sim.numeric_backend import normalize_numeric_backend
from sim.reporting.run_payload_assembly import SingleRunPayloadAssembler, _SingleRunPayloadParts
from sim.resource_limits import (
    HistoryMemoryEstimate,
    SimulationMemoryBudgetError,
    _planned_step_count,
    _simulation_completion_tolerance_s,
    enforce_history_memory_budget,
    estimate_history_memory_from_config,
)
from sim.rocket.navigation import build_rocket_nav_state, rocket_heating_flow
from sim.runtime_support import (
    AgentRuntime,
    _apply_relative_cislunar_init_from_reference,
    _apply_relative_init_from_reference,
    _build_knowledge_base,
    _create_rocket_runtime,
    _create_satellite_runtime,
    _deploy_from_rocket,
    _rocket_state_to_truth,
    _run_mission_execution,
    _run_mission_modules,
    _run_mission_strategy,
    _scenario_uses_aerodynamic_lift,
)
from sim.single_run_support import (
    _BudgetedControllerProxy,
    _check_reentry_or_impact,
    _DecisionContext,
    _DecisionContextBuilder,
    _KnowledgeSynchronizer,
    _RocketStepper,
    _RocketStepResult,
    _SatelliteStepper,
    _TerminationMonitor,
)
from sim.utils.quaternion import quaternion_to_dcm_bn

if TYPE_CHECKING:
    from sim.dynamics.orbit.sgp4 import SGP4EphemerisProvider

_AUTO_OBJECT_PARALLEL_RUN_WORK_THRESHOLD = 250.0

logger = logging.getLogger(__name__)


OBJECT_WORKER_BUDGET_ENV = "OEL_OBJECT_WORKER_BUDGET"
CAMPAIGN_WORKER_COUNT_ENV = "OEL_CAMPAIGN_WORKER_COUNT"
TOTAL_PROCESS_BUDGET_ENV = "OEL_TOTAL_PROCESS_BUDGET"

# Sparse records are separated from scalar resource rows at the runtime
# boundary.  Keeping the old rows flat preserves legacy readers while the
# record ledger retains every accepted resource subinterval.
_RESOURCE_RECORD_FIELDS = (
    "resource_events",
    "resource_loads",
    "resource_limits",
    "resource_activities",
    "resource_link_flows",
)
_RESOURCE_RECORD_KEYS = frozenset(
    {
        "time_s", "event_id", "activity_id", "component_id", "limit_id",
        "load_id", "source_node_id", "target_node_id", "link_id",
    }
)


def _stable_resource_key(field: str, item: dict) -> bool:
    # Record copies are shallow. A custom mutable ID or metric can change
    # its string/hash between calls and must take the original rescan path.
    fields = ("object_id", "event_id") if field == "resource_events" else (
        "object_id", "time_s", "limit_id", "metric",
    )
    return type(item) is dict and all(
        type(item.get(key)) in (str, int, float, bool, type(None)) for key in fields
    )


class _StepInputError(ValueError):
    """An invalid step argument rejected before advancing runtime state."""


class _StepHistoryBudgetError(SimulationMemoryBudgetError):
    """A history growth request rejected before advancing runtime state."""


@dataclass(frozen=True)
class _ObjectWorkerInitialization:
    """Bounded owner-to-worker state for one persistent object executor.

    A worker executes one object step at a time.  It must receive the object
    runtime and the immutable model context needed by that step, but it must
    never receive the owner's timeline-sized arrays or output/history stores.
    Keeping this record explicit makes additions to the simulation owner
    visible at the worker boundary instead of relying on ``copy(self)`` and a
    growing list of fields that happen to be cleared afterwards.
    """

    object_id: str
    agent: AgentRuntime
    cfg: SimulationScenarioConfig
    base_environment: dict[str, Any]
    attitude_enabled: bool
    sim_substep_s: float
    orbit_command_period_s: float
    orbit_controller_budget_ms: float
    attitude_controller_budget_ms: float
    controller_deadline_policy: str
    dt: float
    zero3: np.ndarray
    eye6: np.ndarray
    general_propagation: dict[str, Any]
    forecast_dynamics_by_object: dict[str, Any]
    runtime_profiler_enabled: bool
    attitude_guardrail_policy: str
    last_orbital_command_eval_t_s: float | None
    latched_orbital_thrust_cmd: np.ndarray


def _effective_propagation_method(cfg: SimulationScenarioConfig, agent_cfg: Any) -> str:
    orbit = dict((cfg.simulator.dynamics or {}).get("orbit", {}) or {})
    default_method = str(orbit.get("propagation_method", "special") or "special").strip().lower()
    return str(getattr(agent_cfg, "propagation_method", "") or default_method or "special").strip().lower()


def _object_initialization_metadata(
    cfg: SimulationScenarioConfig, object_configs: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for object_id, agent_cfg in sorted(dict(object_configs or {}).items()):
        if _effective_propagation_method(cfg, agent_cfg) == "general":
            continue
        initial_state = dict(getattr(agent_cfg, "initial_state", {}) or {})
        tle = initial_state.get("tle")
        if not isinstance(tle, dict):
            continue
        metadata[str(object_id)] = tle_block_initialization_metadata(
            tle,
            target_jd_utc=getattr(cfg.simulator, "initial_jd_utc", None),
            duration_s=float(getattr(cfg.simulator, "duration_s", 0.0) or 0.0),
        )
    return metadata


def _apply_frame_context_to_environment(
    env: dict[str, Any],
    *,
    frame_context: FrameContext,
    orbit_cfg: dict[str, Any],
) -> dict[str, Any]:
    out = dict(env or {})
    out["frame_context"] = frame_context
    out["frame_model"] = frame_context.legacy_frame_model
    out["frame_model_canonical"] = frame_context.model
    out["frame_provenance"] = frame_context.metadata()
    out["time_scale_model"] = frame_context.time_scale_model
    out["eop_extrapolation"] = frame_context.eop_extrapolation
    out["tt_minus_utc_s"] = float(frame_context.tt_minus_utc_s)
    if frame_context.eop_path is not None:
        out["eop_path"] = frame_context.eop_path
    if frame_context.dut1_s is not None:
        out["dut1_s"] = float(frame_context.dut1_s)
    if frame_context.xp_arcsec is not None:
        out["xp_arcsec"] = float(frame_context.xp_arcsec)
    if frame_context.yp_arcsec is not None:
        out["yp_arcsec"] = float(frame_context.yp_arcsec)
    if frame_context.dat_s is not None:
        out["dat_s"] = float(frame_context.dat_s)
    out["ddpsi_rad"] = float(frame_context.ddpsi_rad)
    out["ddeps_rad"] = float(frame_context.ddeps_rad)

    # Both DE440 paths can be authored under dynamics.orbit. Keep explicit
    # environment choices authoritative before applying frame defaults.
    for key in ("de440_coeff_path", "de440_eop_path"):
        if out.get(key) in (None, "") and orbit_cfg.get(key) not in (None, ""):
            out[key] = orbit_cfg[key]

    legacy_model = frame_context.legacy_frame_model
    if "drag_frame_model" not in out and orbit_cfg.get("drag_frame_model") is None:
        out["drag_frame_model"] = legacy_model
    if "density_frame_model" not in out:
        out["density_frame_model"] = str(out.get("drag_frame_model", legacy_model))
    if frame_context.eop_path is not None:
        if "drag_eop_path" not in out and orbit_cfg.get("drag_eop_path") is None:
            out["drag_eop_path"] = frame_context.eop_path
        if "density_eop_path" not in out:
            out["density_eop_path"] = str(out.get("drag_eop_path", frame_context.eop_path))
        if "spherical_harmonics_eop_path" not in out:
            out["spherical_harmonics_eop_path"] = frame_context.eop_path
    # File loaders set standalone defaults before the scenario frame is
    # available. Only explicit per-force selections override that frame.
    sh = orbit_cfg.get("spherical_harmonics") or {}
    if "spherical_harmonics_frame_model" not in out or (
        sh.get("enabled") and sh.get("frame_model") is None
    ):
        out["spherical_harmonics_frame_model"] = legacy_model
    source = str(sh.get("source") or sh.get("model") or "").strip().lower()
    if sh.get("enabled") and source in {"hpop", "hpop_ggm03", "ggm03"} and not sh.get("eop_path"):
        # The GGM03 loader fallback path must not mask the scenario's
        # table or manual Earth orientation, or be required for simple GMST.
        if frame_context.eop_path:
            out["spherical_harmonics_eop_path"] = frame_context.eop_path
        elif frame_context.has_manual_eop or (
            normalize_frame_model(out["spherical_harmonics_frame_model"]) == FRAME_MODEL_SIMPLE_GMST
        ):
            out.pop("spherical_harmonics_eop_path", None)
    return out


def _write_state_truth(row: np.ndarray, truth: StateTruth) -> None:
    """Write one canonical truth row without allocating a temporary array."""
    row[0:3] = truth.position_eci_km
    row[3:6] = truth.velocity_eci_km_s
    row[6:10] = truth.attitude_quat_bn
    row[10:13] = truth.angular_rate_body_rad_s
    row[13] = truth.mass_kg


def _onboard_belief_vector(agent: AgentRuntime) -> np.ndarray | None:
    runtime = agent.flight_software_runtime
    return None if runtime is None else runtime.onboard_state_vector()


def _relative_initialization_order(
    pending: Mapping[str, tuple[AgentRuntime, dict[str, Any], str]],
) -> Iterator[str]:
    """Release dependents in sorted rounds, preserving reference and error order."""
    # Each relative state has one reference. Index its dependents once so a
    # long chain does not rescan all unresolved objects for each generation.
    remaining = len(pending)
    dependents: dict[str, list[str]] = {}
    ready = []
    for aid, (_agent, _state, reference_id) in pending.items():
        if reference_id in pending:
            dependents.setdefault(reference_id, []).append(aid)
        else:
            ready.append(aid)
    while ready:
        following = []
        for aid in sorted(ready):
            yield aid
            remaining -= 1
            following.extend(dependents.get(aid, ()))
        ready = following
    if remaining:
        raise ValueError("Relative initial-state references contain an unresolved cycle.")


class _SingleRunEngine:
    def __init__(
        self,
        cfg: SimulationScenarioConfig,
        *,
        step_callback: Callable[[int, int], None] | None = None,
        history_mode: str = "full",
        initial_history_capacity: int = 4096,
        max_history_samples: int = 4096,
    ) -> None:
        # The engine is the owner of live simulation state.  A threaded
        # object-step backend may be running while a session-facing caller
        # publishes an input or requests a snapshot, so keep those operations
        # on one re-entrant owner boundary.  Worker snapshots clear this
        # transient lock before transport/pickle; they never own live state.
        self._owner_state_lock = RLock()
        if dict(getattr(cfg, "metadata", {}) or {}).get("acquisition_inputs"):
            from sim.data_acquisition.binding import verify_config

            verify_config(cfg)
        self.cfg = cfg
        self.active_step_callback = step_callback
        self.history_mode = str(history_mode or "full").strip().lower()
        self.live_history = self.history_mode == "live"
        if self.live_history:
            self.history_mode = "dynamic"
        if self.history_mode not in {"full", "dynamic"}:
            raise ValueError("history_mode must be 'full', 'dynamic' or 'live'.")
        self._object_worker_compact_buffers = False
        self.dt = float(cfg.simulator.dt_s)
        controller_execution = dict(dict(getattr(cfg.simulator, "execution", {}) or {}).get("controller", {}) or {})
        self.orbit_controller_budget_ms = float(controller_execution.get("orbit_budget_ms", 2.0) or 2.0)
        self.attitude_controller_budget_ms = float(controller_execution.get("attitude_budget_ms", 2.0) or 2.0)
        self.controller_deadline_policy = str(
            controller_execution.get("deadline_policy", "record") or "record"
        ).strip().lower()
        # The final interval may be shorter than ``dt`` when the requested
        # duration is not an exact multiple.  Size the planned history and
        # progress denominator for that partial interval as well.  Subtract
        # the same completion tolerance used by ``done`` so roundoff at an
        # exact boundary does not invent an extra sample.
        duration_s = float(cfg.simulator.duration_s)
        self.timeline = SimulationTimeline(
            duration_s=duration_s, dt_s=self.dt, sampled_guidance=_uses_sampled_rocket_guidance(cfg),
        )
        planned_steps = _planned_step_count(duration_s, self.dt)
        self.planned_samples = planned_steps + 1
        self.sample_offset = 0
        self.max_history_samples = int(max(2, max_history_samples))
        if self.history_mode == "dynamic":
            self.n = int(max(2, min(self.planned_samples, self.max_history_samples, int(initial_history_capacity))))
        else:
            self.n = self.planned_samples
        self.outdir = Path(cfg.outputs.output_dir)

        seed = int(cfg.metadata.get("seed", 123))
        rng = np.random.default_rng(seed)
        dynamics_cfg = dict(cfg.simulator.dynamics or {})
        orbit_cfg = dict(dynamics_cfg.get("orbit", {}) or {})
        att_cfg = dict(dynamics_cfg.get("attitude", {}) or {})
        self.attitude_guardrail_stats = new_attitude_guardrail_stats(
            policy=str(att_cfg.get("guardrail_policy", "error") or "error")
        )
        activate_attitude_guardrail_stats(self.attitude_guardrail_stats)
        self.planetary_environment = None
        if cfg.simulator.central_body != "earth":
            from sim.dynamics.planetary.preparation import prepare_environment
            self.planetary_environment = prepare_environment(cfg)
            self.planetary_environment.verify_resources()
            self.frame_context = None
            self.base_environment = {}
        else:
            self.frame_context = frame_context_from_mapping(
                dict(getattr(cfg.simulator, "frames", {}) or {}),
                jd_utc_start=cfg.simulator.initial_jd_utc,
            )
            self.base_environment = configure_spherical_harmonics_env(dict(cfg.simulator.environment or {}), orbit_cfg)
            atmosphere_env = self.base_environment.pop("atmosphere_env", None)
            if isinstance(atmosphere_env, dict):
                self.base_environment = {**dict(atmosphere_env), **self.base_environment}
            if orbit_cfg.get("atmosphere_model") not in (None, "") and "atmosphere_model" not in self.base_environment:
                self.base_environment["atmosphere_model"] = str(orbit_cfg.get("atmosphere_model")).strip().lower()
            if cfg.simulator.initial_jd_utc is not None and "jd_utc_start" not in self.base_environment:
                self.base_environment["jd_utc_start"] = float(cfg.simulator.initial_jd_utc)
            self.base_environment = _apply_frame_context_to_environment(
                self.base_environment,
                frame_context=self.frame_context,
                orbit_cfg=orbit_cfg,
            )
        self._time_dependent_env_cache: dict[tuple, dict[str, np.ndarray]] = {}
        self.reentry_cfg = reentry_config_from_dynamics(dynamics_cfg)
        self.attitude_enabled = bool(att_cfg.get("enabled", True))
        orbit_substep_s = float(max(float(orbit_cfg.get("orbit_substep_s", self.dt) or self.dt), 1e-9))
        attitude_substep_s = float(max(float(att_cfg.get("attitude_substep_s", self.dt) or self.dt), 1e-9))
        self.orbit_command_period_s = orbit_substep_s
        self.sim_substep_s = (
            float(min(orbit_substep_s, attitude_substep_s)) if self.attitude_enabled else orbit_substep_s
        )
        self.eye6 = np.eye(6) * 1e-4
        self.eye12 = np.eye(12) * 1e-4
        self.zero3 = np.zeros(3, dtype=float)
        self.decision_contexts = _DecisionContextBuilder(
            base_environment=self.base_environment,
            attitude_enabled=self.attitude_enabled,
            orbit_command_period_s=self.orbit_command_period_s,
        )
        self.rocket_stepper = _RocketStepper(self)
        self.satellite_stepper = _SatelliteStepper(self)
        if self.planetary_environment is None:
            self.termination_monitor = _TerminationMonitor(self)
        else:
            from sim.dynamics.planetary.runtime import PlanetaryTerminationMonitor
            self.termination_monitor = PlanetaryTerminationMonitor(self)

        self.agents: dict[str, AgentRuntime] = {}
        self.object_configs = configured_objects(cfg)
        scenario_uses_aerodynamic_lift = _scenario_uses_aerodynamic_lift(cfg)
        for aid, agent_cfg in self.object_configs.items():
            if not bool(agent_cfg.enabled):
                continue
            if str(agent_cfg.kind).strip().lower() == "rocket":
                self.agents[aid] = _create_rocket_runtime(cfg, object_id=aid, agent_cfg=agent_cfg)
            else:
                self.agents[aid] = _create_satellite_runtime(
                    aid,
                    agent_cfg,
                    cfg,
                    np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
                    scenario_uses_aerodynamic_lift=scenario_uses_aerodynamic_lift,
                    planetary_environment=self.planetary_environment,
                )
        for agent in self.agents.values():
            if agent.kind == "satellite" and agent.deploy_source in {"rocket_deployment", "rocket_insertion"}:
                agent.active = False
        self._forecast_dynamics_by_object = {
            object_id: runtime.dynamics
            for object_id, runtime in self.agents.items()
            if runtime.kind == "satellite" and runtime.dynamics is not None
        }
        self._forecast_truth_cache: dict[tuple[float, float, str, int, int], StateTruth] = {}

        self.general_propagation: dict[str, SGP4EphemerisProvider] = {}
        for aid, agent in self.agents.items():
            agent_cfg = self.object_configs.get(aid)
            if agent.kind != "satellite" or agent_cfg is None:
                continue
            if _effective_propagation_method(cfg, agent_cfg) != "general":
                continue
            initial_state = dict(getattr(agent_cfg, "initial_state", {}) or {})
            general = dict(getattr(agent_cfg, "general", {}) or {})
            if str(general.get("model", "") or "").strip().lower() != "sgp4":
                continue
            if agent.truth is None:
                continue
            from sim.dynamics.orbit.sgp4 import SGP4EphemerisProvider

            provider_kwargs = dict(
                mass_kg=float(agent.truth.mass_kg),
                start_jd_utc=cfg.simulator.initial_jd_utc,
                duration_s=float(cfg.simulator.duration_s),
                output_frame=str(general.get("output_frame", "teme") or "teme"),
                frame_transform=general.get("frame_transform"),
                attitude_quat_bn=agent.truth.attitude_quat_bn,
                angular_rate_body_rad_s=agent.truth.angular_rate_body_rad_s,
                max_tle_age_days_warning=(
                    None
                    if general.get("max_tle_age_days_warning") is None
                    else float(general.get("max_tle_age_days_warning"))
                ),
                acceleration_mode=acceleration_settings_from_config(cfg).requested_mode,
                numeric_backend=normalize_numeric_backend(
                    general.get("numeric_backend", "rust"),
                    field_name=f"objects.{aid}.general.numeric_backend",
                ),
            )
            if isinstance(initial_state.get("ogp_mean_elements"), dict):
                provider = SGP4EphemerisProvider.from_mean_elements(
                    dict(initial_state["ogp_mean_elements"]), **provider_kwargs
                )
            else:
                provider = SGP4EphemerisProvider.from_tle_block(
                    dict(initial_state.get("tle", {}) or {}), **provider_kwargs
                )
            self.general_propagation[aid] = provider
            # Onboard samples between output ticks must use the configured
            # OGP ephemeris, including in mixed OGP and ONP runs.
            self._forecast_dynamics_by_object[aid] = provider
            agent.truth = provider.canonical_state_at(0.0)
            if agent.belief is not None and agent.belief.state.size >= 6:
                agent.belief.state[:6] = np.hstack((agent.truth.position_eci_km, agent.truth.velocity_eci_km_s))
                agent.belief.last_update_t_s = 0.0

        # Keep the primary rocket consistent for deployment, insertion
        # and the single rocket metrics series, regardless of worker order.
        self.rocket = self.agents.get("rocket")
        if self.rocket is None or self.rocket.kind != "rocket":
            self.rocket = next((a for a in self.agents.values() if a.kind == "rocket"), None)
        self.chaser = self.agents.get("chaser")
        self.target = self.agents.get("target")
        execution_cfg = dict(getattr(cfg.simulator, "execution", {}) or {})
        runtime_profiler_cfg = dict(execution_cfg.get("runtime_profiler", {}) or {})
        self.runtime_profiler = _RuntimeProfiler(
            object_ids=list(self.agents.keys()),
            enabled=bool(runtime_profiler_cfg.get("enabled", True)),
        )
        self.controller_debug_enabled = bool(getattr(cfg.outputs.stats, "controller_debug", True))
        self.object_step_executor: ObjectStepExecutor = SerialObjectStepExecutor(self)
        self.reentry_object_ids = self._resolve_reentry_object_ids()
        self.reentry_active_by_object = {aid: False for aid in self.reentry_object_ids}

        # Resolve separation at epoch zero before relative initialization,
        # sensor release and the first snapshot can observe a placeholder.
        if self.rocket is not None:
            for agent in self.agents.values():
                if agent.deploy_source == "rocket_deployment" and agent.deploy_time_s == 0.0:
                    _deploy_from_rocket(agent, self.rocket, 0.0)

        relative_forms = {
            "relative_to_target_ric", "relative_ric_rect", "relative_ric_curv",
            "relative_to_target_cislunar", "relative_cislunar",
        }
        pending_relative: dict[str, tuple[AgentRuntime, dict[str, Any], str]] = {}
        for aid, agent in self.agents.items():
            if agent.kind != "satellite" or agent.deploy_source in {"rocket_deployment", "rocket_insertion"}:
                continue
            if aid in self.general_propagation:
                continue
            agent_cfg = self.object_configs.get(aid)
            initial_state = dict(getattr(agent_cfg, "initial_state", {}) or {})
            if not relative_forms.intersection(initial_state):
                continue
            reference_id = str(relative_reference_for_object(cfg, aid) or "").strip()
            pending_relative[aid] = (agent, initial_state, reference_id)
        for aid in _relative_initialization_order(pending_relative):
            agent, initial_state, reference_id = pending_relative.pop(aid)
            reference = self.agents.get(reference_id)
            if reference is None or not reference.active:
                raise ValueError(f"Relative initial-state reference {reference_id!r} is unavailable.")
            _apply_relative_init_from_reference(agent=agent, reference=reference, initial_state=initial_state)
            _apply_relative_cislunar_init_from_reference(
                agent=agent,
                reference=reference,
                initial_state=initial_state,
            )

        target_reference_id = default_reference_object_id(cfg, available_ids=self.agents.keys()) or "target"
        target_reference_section = self.object_configs.get(target_reference_id)
        target_reference_cfg = dict(
            (target_reference_section.reference_orbit if target_reference_section is not None else {}) or {}
        )
        target_reference_agent = self.agents.get(target_reference_id)
        self.target_reference_truth = None
        self.target_reference_dynamics = None
        self.target_reference_orbit_hist = None
        if (
            bool(target_reference_cfg.get("enabled", False))
            and target_reference_agent is not None
            and target_reference_agent.truth is not None
        ):
            self.target_reference_truth = target_reference_agent.truth.copy()
            self.target_reference_dynamics = replace(
                target_reference_agent.dynamics,
                disturbance_model=None,
                propagate_attitude=False,
                use_rectangular_prism_for_aero_srp=False,
                rectangular_prism_dims_m=None,
            )

        for aid, agent in self.agents.items():
            cfg_src = self.object_configs[aid]
            if agent.runtime_profile == "trajectory_only":
                agent.knowledge_base = None
            else:
                agent.knowledge_base = _build_knowledge_base(
                    observer_id=aid,
                    agent_cfg=cfg_src,
                    dt_s=self.dt,
                    rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
                )
        initial_world_truth = {
            aid: (
                agent.truth.copy()
                if agent.kind == "satellite"
                else _rocket_state_to_truth(agent.rocket_state).copy()
            )
            for aid, agent in self.agents.items()
            if agent.active
        }
        for _aid, agent in self.agents.items():
            if (not cfg.simulator.docking.get("commanded") and agent.kind == "satellite"
                    and agent.active and agent.flight_software_runtime is not None):
                agent.flight_software_runtime.prepare_interval(
                    agent.truth,
                    start_time_ns=0,
                    world_truth=initial_world_truth,
                )

        self.history_memory_estimate = self._estimate_history_memory()
        enforce_history_memory_budget(self.history_memory_estimate)

        self.t_s = np.arange(self.n, dtype=float)
        self.t_s *= self.dt
        self.outdir.mkdir(parents=True, exist_ok=True)

        if self.target_reference_truth is not None and self.target_reference_orbit_hist is None:
            self.target_reference_orbit_hist = np.full((self.n, 6), np.nan)
            self.target_reference_orbit_hist[0, 0:3] = self.target_reference_truth.position_eci_km
            self.target_reference_orbit_hist[0, 3:6] = self.target_reference_truth.velocity_eci_km_s

        self.truth_hist = {aid: np.full((self.n, 14), np.nan) for aid in self.agents.keys()}
        self.belief_hist = {
            aid: np.full(
                (
                    self.n,
                    int(agent.belief.state.size)
                    if agent.belief is not None
                    else int(_onboard_belief_vector(agent).size)
                    if _onboard_belief_vector(agent) is not None
                    else 0,
                ),
                np.nan,
            )
            for aid, agent in self.agents.items()
        }
        self.thrust_hist = {aid: np.full((self.n, 3), np.nan) for aid in self.agents.keys()}
        self.torque_hist = {aid: np.full((self.n, 3), np.nan) for aid in self.agents.keys()}
        self.desired_attitude_hist = {aid: np.full((self.n, 4), np.nan) for aid in self.agents.keys()}
        self.controller_debug_hist: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self.agents.keys()}
        self.command_decision_hist: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self.agents.keys()}
        self._last_orbital_command_eval_t_s: dict[str, float | None] = {aid: None for aid in self.agents.keys()}
        self._latched_orbital_thrust_cmd_by_object: dict[str, np.ndarray] = {
            aid: self.zero3.copy() for aid in self.agents.keys()
        }
        self.throttle_hist = {
            aid: np.full(self.n, np.nan) for aid, agent in self.agents.items() if agent.kind == "rocket"
        }
        self.rocket_stage_hist = np.full(self.n, np.nan) if self.rocket is not None else None
        self.rocket_q_dyn_hist = np.full(self.n, np.nan) if self.rocket is not None else None
        self.rocket_mach_hist = np.full(self.n, np.nan) if self.rocket is not None else None
        self.rocket_metric_hist_keys = [
            "altitude_km",
            "speed_km_s",
            "vertical_speed_km_s",
            "horizontal_speed_km_s",
            "flight_path_angle_deg",
            "apoapsis_alt_km",
            "periapsis_alt_km",
            "eccentricity",
            "alpha_deg",
            "beta_deg",
            "tvc_gimbal_deg",
            "aero_force_n",
            "aero_moment_nm",
            "thrust_to_weight",
            "propellant_remaining_kg",
            "propellant_remaining_fraction",
            "guidance_phase_code",
        ]
        self.rocket_metric_hists = (
            {key: np.full(self.n, np.nan) for key in self.rocket_metric_hist_keys}
            if self.rocket is not None
            else {}
        )
        self.heating_metric_hists = {
            aid: {key: np.full(self.n, np.nan) for key in HEATING_METRIC_KEYS}
            for aid in heating_object_ids(dynamics_cfg, self.agents.keys())
        }
        self.reentry_metric_hists = {
            aid: {key: np.full(self.n, np.nan) for key in REENTRY_METRIC_KEYS}
            for aid in self.reentry_object_ids
        }
        self.knowledge_hist: dict[str, dict[str, np.ndarray]] = {}
        self.knowledge_measurement_hist: dict[str, dict[str, np.ndarray]] = {}
        self.bridge_hist: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self.agents.keys()}
        for aid, agent in self.agents.items():
            if agent.knowledge_base is not None:
                self.knowledge_hist[aid] = {}
                self.knowledge_measurement_hist[aid] = {}
                for tid in agent.knowledge_base.target_ids():
                    self.knowledge_hist[aid][tid] = np.full((self.n, 6), np.nan)
                    self.knowledge_measurement_hist[aid][tid] = np.full((self.n, 6), np.nan)
        self.knowledge_sync = _KnowledgeSynchronizer(self)
        self.history_store = SingleRunHistoryStore(self)
        self.knowledge_sync.initialize()
        self.worker_knowledge_detection_by_observer: dict[str, Any] | None = None
        self.worker_knowledge_consistency_by_observer: dict[str, Any] | None = None

        self.terminated_early = False
        self.termination_reason: str | None = None
        self.rocket_touchdown: dict[str, Any] | None = None
        self.rocket_terminal_state: dict[str, Any] | None = None
        self.rocket_terminal_step: _RocketStepResult | None = None
        self.termination_time_s: float | None = None
        self.termination_object_id: str | None = None
        self.rocket_inserted = False
        self.rocket_insertion_time_s: float | None = None
        self.rocket_insertion_hold_s = 0.0
        self.total_dv_m_s_by_object = {aid: 0.0 for aid in self.agents.keys()}
        self.impulsive_maneuvers: list[dict[str, Any]] = []
        self.collision_events: list[dict[str, Any]] = []
        self.burn_samples_by_object = {aid: 0 for aid in self.agents.keys()}
        self.max_accel_km_s2_by_object = {aid: 0.0 for aid in self.agents.keys()}
        self.current_index = 0
        from sim.spacecraft_resources.artifacts import ResourceRecordIndex

        self._resource_record_index = ResourceRecordIndex()
        self.resource_hist = {}
        # Sparse resource-control/activity records are kept separately from
        # scalar resource samples so output cadence cannot erase events.
        self.resource_records: dict[str, list[dict[str, Any]]] = {}

        for aid, agent in self.agents.items():
            if not agent.active:
                continue
            truth = agent.truth if agent.kind == "satellite" else _rocket_state_to_truth(agent.rocket_state)
            _write_state_truth(self.truth_hist[aid][0, :], truth)
            if truth.resource_state is not None:
                self._append_resource_history(aid, truth.resource_state, time_s=float(truth.t_s))
            if agent.belief is not None:
                self._ensure_belief_hist_width(aid, agent.belief.state.size)
                self.belief_hist[aid][0, : agent.belief.state.size] = agent.belief.state
            else:
                onboard = _onboard_belief_vector(agent)
                if onboard is not None:
                    self._ensure_belief_hist_width(aid, onboard.size)
                    self.belief_hist[aid][0, : onboard.size] = onboard
            if agent is self.rocket and agent.rocket_state is not None and self.rocket_stage_hist is not None:
                self.rocket_stage_hist[0] = float(agent.rocket_state.active_stage_index)
                if self.rocket_q_dyn_hist is not None:
                    self.rocket_q_dyn_hist[0] = float(getattr(agent.rocket_state, "_last_step_q_dyn_pa", 0.0))
                if self.rocket_mach_hist is not None:
                    self.rocket_mach_hist[0] = float(getattr(agent.rocket_state, "_last_step_mach", 0.0))
                if agent.rocket_sim is not None:
                    nav = build_rocket_nav_state(
                        agent.rocket_state,
                        agent.rocket_sim.sim_cfg,
                        agent.rocket_sim.vehicle_cfg,
                    )
                    initial_metrics = {
                        "altitude_km": nav.altitude_km,
                        "speed_km_s": nav.speed_km_s,
                        "vertical_speed_km_s": nav.vertical_speed_km_s,
                        "horizontal_speed_km_s": nav.horizontal_speed_km_s,
                        "flight_path_angle_deg": nav.flight_path_angle_deg,
                        "apoapsis_alt_km": nav.apoapsis_alt_km,
                        "periapsis_alt_km": nav.periapsis_alt_km,
                        "eccentricity": nav.eccentricity,
                        "alpha_deg": nav.alpha_deg,
                        "beta_deg": nav.beta_deg,
                        "tvc_gimbal_deg": 0.0,
                        "aero_force_n": 0.0,
                        "aero_moment_nm": 0.0,
                        "thrust_to_weight": nav.thrust_to_weight,
                        "propellant_remaining_kg": nav.propellant_remaining_kg,
                        "propellant_remaining_fraction": nav.propellant_remaining_fraction,
                    }
                    for metric_key, metric_value in initial_metrics.items():
                        if metric_key in self.rocket_metric_hists:
                            self.rocket_metric_hists[metric_key][0] = float(metric_value)
            self._record_reentry_metrics(aid=aid, truth=truth, sample_index=0, dt_s=0.0)

        # Satellites may arrive invalidly inside Earth and must fail at the
        # initial sample. Launch vehicles legitimately begin on the pad at the
        # surface, so their impact policy starts after the first propagation.
        if not self.termination_monitor.check_earth_impact(
            t_s=float(self.t_s[0]), include_rockets=False
        ):
            self.termination_monitor.check_reentry(t_s=float(self.t_s[0]))
        self.ground_segment = None
        if cfg.ground_segment.get("enabled", False):
            from sim.ground_segment import SimulatedGroundSegment

            self.ground_segment = SimulatedGroundSegment(
                cfg.ground_segment,
                stations=cfg.ground_stations,
                object_ids=list(self.agents),
                jd_utc_start=cfg.simulator.initial_jd_utc,
                frame_context=self.frame_context,
            )
            self._advance_ground_segment(0)
        if not cfg.simulator.docking.get("commanded"):
            self._emit_step_callback(0)
        self.object_step_executor = self._build_object_step_executor()
        self.system_force_stepper = (
            SystemForceStepper(
                pointers=list(cfg.simulator.system_force_models),
                initial_jd_utc=float(cfg.simulator.initial_jd_utc),
                substep_s=self.sim_substep_s,
                numeric_backend=normalize_numeric_backend(
                    dict(cfg.simulator.dynamics.get("orbit", {}) or {}).get("numeric_backend", "rust"),
                    field_name="simulator.dynamics.orbit.numeric_backend",
                ),
            )
            if cfg.simulator.system_force_models else None
        )
        self.collision_stepper = (
            SphericalCollisionStepper(
                self,
                dict(cfg.simulator.collisions["radii_m"]),
                numeric_backend=normalize_numeric_backend(
                    cfg.simulator.collisions.get("numeric_backend", "rust"),
                    field_name="simulator.collisions.numeric_backend",
                ),
            )
            if cfg.simulator.collisions.get("enabled", False) else None
        )

        self.docking_stepper = None
        if cfg.simulator.docking:
            from sim.execution.docking import DockingStepper

            self.docking_stepper = DockingStepper(
                cfg.simulator.docking, self.agents, self.base_environment, self.sim_substep_s,
            )
            if cfg.simulator.docking.get("commanded"):
                self.docking_stepper.prepare_initial_inputs(self.agents)
                self._emit_step_callback(0)

    def _build_object_step_executor(self) -> ObjectStepExecutor:
        return ObjectStepCoordinator(self, cpu_count=os.cpu_count).build_executor()

    def _estimated_object_parallel_work_score(self, active_ids: list[str]) -> float:
        return ObjectStepCoordinator(self, cpu_count=os.cpu_count).estimated_work_score(active_ids)

    @staticmethod
    def _object_worker_allocation(object_ids: list[str], workers: int) -> dict[str, list[str]]:
        return ObjectStepCoordinator.object_worker_allocation(object_ids, workers)

    def _resolve_reentry_object_ids(self) -> list[str]:
        if not bool(self.reentry_cfg.enabled):
            return []
        configured = [str(item).strip() for item in self.reentry_cfg.object_ids if str(item).strip()]
        if configured and not any(item in {"*", "all"} for item in configured):
            return [aid for aid in configured if aid in self.agents]
        return [aid for aid, agent in self.agents.items() if agent.kind == "satellite"]

    def _reentry_properties_for_agent(
        self, aid: str, agent: AgentRuntime, truth: StateTruth, *, flow: AeroState | None = None,
    ) -> ReentryObjectProperties:
        agent_cfg = self.object_configs.get(aid)
        specs = dict(getattr(agent_cfg, "specs", {}) or {}) if agent_cfg is not None else {}
        dynamics = getattr(agent, "dynamics", None)
        aero = resolve_vehicle_aero_properties(
            specs,
            default_reference_area_m2=1.0,
            default_cd=2.2,
            default_cl=0.0,
            default_nose_radius_m=self.reentry_cfg.default_nose_radius_m,
        )
        area_m2 = float(getattr(dynamics, "area_m2", aero.reference_area_m2) or aero.reference_area_m2)
        drag_area_m2 = getattr(dynamics, "drag_area_m2", None)
        if drag_area_m2 is None:
            drag_area_m2 = aero.drag_area_m2 if aero.drag_area_m2 is not None else area_m2
        profile = getattr(dynamics, "geometry_area_profile", None)
        if profile is not None and flow is not None:
            # Match the ONP force stage before resolving the default lift area.
            body_velocity = quaternion_to_dcm_bn(truth.attitude_quat_bn) @ flow.relative_velocity_eci_km_s
            drag_area_m2 = profile.projected_area_for_direction_m2(-body_velocity)
        cd = float(getattr(dynamics, "cd", aero.cd) or aero.cd)
        lift_area_m2 = getattr(dynamics, "lift_area_m2", None)
        if lift_area_m2 is None:
            lift_area_m2 = aero.lift_area_m2 if aero.lift_area_m2 is not None else drag_area_m2
        cl = float(getattr(dynamics, "lift_coefficient", aero.cl) or 0.0)
        return ReentryObjectProperties(
            mass_kg=float(max(float(truth.mass_kg), 1e-12)),
            drag_area_m2=float(max(float(drag_area_m2), 0.0)),
            cd=cd,
            nose_radius_m=float(aero.nose_radius_m),
            lift_area_m2=None if lift_area_m2 is None else float(max(float(lift_area_m2), 0.0)),
            cl=cl,
        )

    def _record_reentry_metrics(self, *, aid: str, truth: StateTruth, sample_index: int, dt_s: float) -> None:
        entry = self.reentry_metric_hists.get(aid)
        heating = self.heating_metric_hists.get(aid)
        if entry is None and heating is None:
            return
        agent = self.agents[aid]
        env = self.base_environment
        altitude = altitude_km_from_eci(truth.position_eci_km, truth.t_s, env=env)
        entry_active = entry is not None and altitude <= self.reentry_cfg.begin_altitude_km
        flow = None
        table = None
        if entry_active or heating is not None:
            sim_cfg = None if agent.rocket_sim is None else agent.rocket_sim.sim_cfg
            if sim_cfg is not None:
                table = sim_cfg.aero.coefficient_table
                flow = rocket_heating_flow(
                    truth.position_eci_km, truth.velocity_eci_km_s, truth.t_s, self.reentry_cfg,
                    sim_cfg=sim_cfg, state=agent.rocket_state,
                )
            elif entry_active and (table := getattr(agent.dynamics, "coefficient_table", None)) is not None:
                flow = table.resolve_flow(truth, env)
            else:
                flow = atmospheric_flow_for_state(
                    truth.position_eci_km, truth.velocity_eci_km_s, truth.t_s, self.reentry_cfg, env,
                    model=env.get("atmosphere_model"),
                )

        if entry is not None:
            self.reentry_active_by_object[aid] |= entry_active
        record_atmospheric_sample(
            altitude_km=altitude, entry_active=entry_active, flow=flow, cfg=self.reentry_cfg,
            props=self._reentry_properties_for_agent(
                aid, agent, truth, flow=flow if entry_active and table is None else None,
            ),
            dt_s=dt_s, index=sample_index,
            entry=entry, heating=heating,
            table_loads=table.evaluate_flow(truth, flow, flow.sound_speed_m_s) if entry_active and table is not None else None,
        )

    def _estimate_history_memory(self, *, samples: int | None = None) -> HistoryMemoryEstimate:
        return estimate_history_memory_from_config(self.cfg, samples=self.n if samples is None else samples)

    @property
    def total_steps(self) -> int:
        return max(self.planned_samples - 1, 0)

    @property
    def retained_start_step(self) -> int:
        return int(self.sample_offset)

    @property
    def retained_end_step(self) -> int:
        return int(self.sample_offset + int(self.current_index))

    @property
    def retained_sample_count(self) -> int:
        return int(self.current_index + 1)

    @property
    def allocated_history_samples(self) -> int:
        return int(self.n)

    @property
    def done(self) -> bool:
        current_time_s = 0.0
        if hasattr(self, "t_s") and self.t_s.size:
            current_time_s = float(self.t_s[min(int(self.current_index), self.t_s.size - 1)])
        duration_s = float(self.cfg.simulator.duration_s)
        return bool(
            self.terminated_early
            or current_time_s >= duration_s - _simulation_completion_tolerance_s(duration_s)
        )

    def _emit_step_callback(self, step: int) -> None:
        if self.active_step_callback is None:
            return
        try:
            self.active_step_callback(int(self.sample_offset + int(step)), self.total_steps)
        except (TypeError, ValueError) as exc:
            logger.warning("Disabling step callback after runtime error: %s", exc)
            self.active_step_callback = None

    def _owner_state_context(self):
        """Return the live-owner lock, or a no-op context for worker copies."""

        lock = getattr(self, "_owner_state_lock", None)
        return nullcontext(None) if lock is None else lock

    def _ensure_belief_hist_width(self, aid: str, width: int) -> None:
        self.history_store.ensure_belief_width(aid, width)

    def _grow_axis0(self, arr: np.ndarray | None, rows: int, *, fill: float = np.nan) -> np.ndarray | None:
        return self.history_store.grow_axis0(arr, rows, fill=fill)

    def _compact_axis0_latest(
        self,
        arr: np.ndarray | None,
        *,
        start: int,
        count: int,
        fill: float = np.nan,
    ) -> np.ndarray | None:
        return self.history_store.compact_axis0_latest(arr, start=start, count=count, fill=fill)

    def _compact_event_history_latest(self, rows: list[dict[str, Any]], *, retained_start_time_s: float) -> list[dict[str, Any]]:
        return self.history_store.compact_event_history_latest(
            rows,
            retained_start_time_s=retained_start_time_s,
        )

    def _compact_dynamic_history_if_needed(self, *, keep_latest: int | None = None) -> None:
        self.history_store.compact_if_needed(keep_latest=keep_latest)

    def _ensure_sample_capacity(self, sample_index: int) -> None:
        self.history_store.ensure_sample_capacity(sample_index)

    def _append_resource_history(
        self,
        object_id: str,
        resource_state: Mapping[str, Any],
        *,
        time_s: float | None = None,
    ) -> None:
        """Append one scalar resource row and detach sparse owner records.

        ``SpacecraftResources`` returns the endpoint state plus records from
        every accepted subinterval in the same mapping.  The truth state must
        retain that mapping for continuation, but the history store and old
        CSV readers need a flat scalar row.  This boundary therefore copies
        the row, moves record collections into a cadence-independent ledger,
        and leaves the live truth state untouched.
        """

        row = dict(resource_state)
        row_time = float(row.get("time_s", time_s if time_s is not None else 0.0))
        row["time_s"] = row_time
        index = getattr(self, "_resource_record_index", None)
        linked_record_batch = False
        for field in _RESOURCE_RECORD_FIELDS:
            payload = row.pop(field, None)
            if payload is None:
                continue
            if isinstance(payload, Mapping):
                if _RESOURCE_RECORD_KEYS.intersection(payload):
                    items = (dict(payload),)
                else:
                    items = tuple(dict(item) for item in payload.values() if isinstance(item, Mapping))
            elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
                items = tuple(dict(item) for item in payload if isinstance(item, Mapping))
            else:
                items = ()
            if not items:
                continue
            if field == "resource_link_flows":
                linked_record_batch = True
            ledger = self.resource_records.setdefault(field, [])
            # The owner only appends detached rows between compactions.
            # Check out a set for this batch and publish it after success.
            # An exception after a partial append forces a fresh scan.
            cache = None
            seen: set[tuple] = set()
            if field in ("resource_events", "resource_limits"):
                cache = getattr(getattr(self, "history_store", None), "resource_keys", None)
                prior = cache.pop(field, None) if cache is not None else None
                if prior is not None and prior[0] is ledger and prior[1] == len(ledger):
                    seen = prior[2]
                else:
                    if field == "resource_events":
                        seen = {
                            (str(item.get("object_id", "")), str(item.get("event_id")))
                            for item in ledger if item.get("event_id") is not None
                        }
                    else:
                        seen = {
                            (str(item.get("object_id", "")), item.get("time_s"),
                             item.get("limit_id"), item.get("metric"))
                            for item in ledger if item.get("limit_id") is not None
                        }
                    if cache is not None and not all(_stable_resource_key(field, row_item) for row_item in ledger):
                        cache = None
            for item in items:
                if not item.get("object_id"):
                    item["object_id"] = str(object_id)
                item.setdefault("time_s", row_time)
                # Do not let the cumulative controller ledger reintroduce
                # events from before a compacted dynamic history window.
                if getattr(self, "sample_offset", 0) and float(item["time_s"]) < float(self.t_s[0]) - 1.0e-9:
                    continue
                # Control events are cumulative in the live state.  Keep one
                # copy even when several output rows follow the same trip.
                event_id = item.get("event_id")
                event_key = (str(item.get("object_id", "")), str(event_id))
                if field == "resource_events" and event_id is not None and event_key in seen:
                    continue
                if field == "resource_limits":
                    limit_key = (
                        str(item.get("object_id", "")), item.get("time_s"),
                        item.get("limit_id"), item.get("metric"),
                    )
                    if item.get("limit_id") is not None and limit_key in seen:
                        continue
                if index is not None:
                    index.observe_record(field, ledger, item)
                ledger.append(item)
                if field == "resource_events" and event_id is not None:
                    seen.add(event_key)
                if field == "resource_limits" and item.get("limit_id") is not None:
                    seen.add(limit_key)
                if cache is not None and not _stable_resource_key(field, item):
                    cache = None
            if cache is not None:
                cache[field] = (ledger, len(ledger), seen)
        if linked_record_batch:
            # Link metadata is represented by the sparse ledger, not by the
            # legacy scalar resource row.
            for key in tuple(row):
                if key.startswith(("thermal_link.", "resource_link.")):
                    row.pop(key, None)
        if index is not None:
            index.observe_scalars(str(object_id), row)
        self.resource_hist.setdefault(str(object_id), []).append(row)

    def _advance_ground_segment(self, index: int) -> None:
        if self.ground_segment is not None:
            from sim.spacecraft_resources.artifacts import resource_snapshot

            t = float(self.t_s[index])
            self.ground_segment.step(
                t,
                truth={oid: hist[index] for oid, hist in self.truth_hist.items()},
                resources=resource_snapshot(self.resource_hist, t),
            )

    def snapshot(
        self,
        step_index: int | None = None,
        *,
        include_flight_software: bool = True,
    ) -> dict[str, Any]:
        # Snapshot reads are part of the same owner boundary as live writes;
        # callbacks may call back into this method because the owner lock is
        # re-entrant.
        with self._owner_state_context():
            return self._snapshot_owned(
                step_index,
                include_flight_software=include_flight_software,
            )

    def _snapshot_owned(
        self,
        step_index: int | None = None,
        *,
        include_flight_software: bool = True,
    ) -> dict[str, Any]:
        if step_index is None:
            idx = self.current_index
        elif self.history_mode == "dynamic":
            idx = int(step_index) - int(self.sample_offset)
        else:
            idx = int(step_index)
        if idx < 0 or idx > int(self.current_index) or idx >= self.n:
            raise IndexError(
                f"step_index {step_index} is outside retained steps "
                f"{self.retained_start_step}..{self.retained_end_step}."
            )
        # A localized event can precede the trial endpoint. Use the same
        # terminal state as the report for step(), repeated reads and replay.
        terminal_parts = None
        if idx == self.current_index and (
            self.rocket_touchdown is not None
            or (self.terminated_early and self.termination_time_s is not None
                and self.termination_time_s < self.t_s[idx])
        ):
            terminal_parts = self._build_payload_parts()
        time_s = float(self.t_s[idx] if terminal_parts is None else terminal_parts.t_s[idx])
        truth_hist = self.truth_hist if terminal_parts is None else terminal_parts.truth_hist
        belief_hist = self.belief_hist if terminal_parts is None else terminal_parts.belief_hist
        thrust_hist = self.thrust_hist if terminal_parts is None else terminal_parts.thrust_hist
        torque_hist = self.torque_hist if terminal_parts is None else terminal_parts.torque_hist
        truth = {oid: np.array(hist[idx], dtype=float) for oid, hist in truth_hist.items()}
        target_reference_hist = (
            self.target_reference_orbit_hist if terminal_parts is None else terminal_parts.target_reference_orbit_truth
        )
        if target_reference_hist is not None:
            ref_state = np.array(target_reference_hist[idx], dtype=float).reshape(-1)
            if ref_state.size >= 6 and np.all(np.isfinite(ref_state[:6])):
                # The uncommanded reference retains its own mass. Its
                # source object may have any ID and may burn propellant.
                target_mass_kg = float(self.target_reference_truth.mass_kg)
                truth["target_reference"] = np.hstack(
                    (
                        ref_state[:6],
                        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, target_mass_kg]),
                    )
                )
        from sim.spacecraft_resources.artifacts import resource_snapshot

        flight_software = {}
        if include_flight_software:
            for object_id, agent in self.agents.items():
                runtime = agent.flight_software_runtime
                if runtime is not None and (checkpoint := runtime.checkpoint()) is not None:
                    flight_software[object_id] = checkpoint
        return {
            "step_index": int(self.sample_offset + idx),
            "time_s": time_s,
            "truth": truth,
            "belief": {oid: np.array(hist[idx], dtype=float) for oid, hist in belief_hist.items()},
            "applied_thrust": {oid: np.array(hist[idx], dtype=float) for oid, hist in thrust_hist.items()},
            "applied_torque": {oid: np.array(hist[idx], dtype=float) for oid, hist in torque_hist.items()},
            "flight_software": flight_software,
            **({"state_metadata": {"central_body": self.planetary_environment.body.body_id,
               "origin_center_id": self.planetary_environment.body.center_id, "inertial_axes": "J2000",
               "environment_sha256": self.planetary_environment.digest}} if self.planetary_environment is not None else {}),
            "spacecraft_resources": resource_snapshot(self.resource_hist, time_s),
            "spacecraft_resource_records": self._resource_record_index.snapshot(
                self.resource_hist, self.resource_records, time_s
            ),
            "ground_segment": self.ground_segment.ground.snapshot(time_s) if self.ground_segment else {},
        }

    def publish_fsw_input(self, object_id: str, event: object) -> None:
        with self._owner_state_context():
            self._publish_fsw_input_owned(object_id, event)

    def _publish_fsw_input_owned(self, object_id: str, event: object) -> None:
        agent = self.agents.get(str(object_id))
        runtime = None if agent is None else agent.flight_software_runtime
        if runtime is None:
            raise ValueError(f"Object {object_id!r} does not use a v2 SatelliteFlightSoftware runtime.")
        runtime.enqueue(event)

    def add_fsw_input_publisher(self, object_id: str, publisher: Callable[..., object]) -> None:
        with self._owner_state_context():
            self._add_fsw_input_publisher_owned(object_id, publisher)

    def _add_fsw_input_publisher_owned(self, object_id: str, publisher: Callable[..., object]) -> None:
        agent = self.agents.get(str(object_id))
        runtime = None if agent is None else agent.flight_software_runtime
        if runtime is None:
            raise ValueError(f"Object {object_id!r} does not use a v2 SatelliteFlightSoftware runtime.")
        runtime.add_input_publisher(publisher)

    def request_fsw_input_publisher_poll(self, object_id: str) -> None:
        with self._owner_state_context():
            self._request_fsw_input_publisher_poll_owned(object_id)

    def _request_fsw_input_publisher_poll_owned(self, object_id: str) -> None:
        agent = self.agents.get(str(object_id))
        runtime = None if agent is None else agent.flight_software_runtime
        if runtime is None:
            raise ValueError(f"Object {object_id!r} does not use a v2 SatelliteFlightSoftware runtime.")
        time_ns = int(round(float(self.t_s[self.current_index]) * 1.0e9))
        runtime.request_input_publisher_poll(time_ns=time_ns)

    def _run_agent_decision(self, ctx: _DecisionContext) -> dict[str, Any]:
        from sim.gnc.contracts import merge_mission_intent_layers

        agent = ctx.agent
        orbit_proxy = (
            None
            if ctx.orbit_controller is None
            else _BudgetedControllerProxy(
                ctx.orbit_controller,
                budget_ms=self.orbit_controller_budget_ms,
                deadline_policy=self.controller_deadline_policy,
            )
        )
        attitude_proxy = (
            None
            if ctx.attitude_controller is None
            else _BudgetedControllerProxy(
                ctx.attitude_controller,
                budget_ms=self.attitude_controller_budget_ms,
                deadline_policy=self.controller_deadline_policy,
            )
        )
        module_out = _run_mission_modules(
            agent=agent,
            t_s=ctx.t_s,
            dt_s=ctx.dt_s,
            env=ctx.env,
            orbit_controller=orbit_proxy,
            attitude_controller=attitude_proxy,
            orb_belief=ctx.orb_belief,
            att_belief=ctx.att_belief,
        )
        strategy_out = _run_mission_strategy(
            agent=agent,
            t_s=ctx.t_s,
            dt_s=ctx.dt_s,
            env=ctx.env,
            orbit_controller=orbit_proxy,
            attitude_controller=attitude_proxy,
            orb_belief=ctx.orb_belief,
            att_belief=ctx.att_belief,
        )
        pre_execution = merge_mission_intent_layers(
            (
                ("mission_modules", module_out),
                ("mission_strategy", strategy_out),
            )
        )
        execution_out = _run_mission_execution(
            agent=agent,
            intent=dict(pre_execution.values),
            t_s=ctx.t_s,
            dt_s=ctx.dt_s,
            env=ctx.env,
            orbit_controller=orbit_proxy,
            attitude_controller=attitude_proxy,
            orb_belief=ctx.orb_belief,
            att_belief=ctx.att_belief,
        )
        mission_out = merge_mission_intent_layers(
            (
                ("mission_modules", module_out),
                ("mission_strategy", strategy_out),
                ("mission_execution", execution_out),
            )
        ).to_runtime_dict()
        if orbit_proxy is not None and orbit_proxy.call_count:
            mission_out["_integrated_orbit_runtime_ms"] = float(orbit_proxy.runtime_ms)
            mission_out["_integrated_orbit_deadline_missed"] = bool(orbit_proxy.deadline_missed)
        if attitude_proxy is not None and attitude_proxy.call_count:
            mission_out["_integrated_attitude_runtime_ms"] = float(attitude_proxy.runtime_ms)
            mission_out["_integrated_attitude_deadline_missed"] = bool(attitude_proxy.deadline_missed)
        return mission_out

    def _build_object_step_inputs(
        self,
        *,
        world_truth_start: dict[str, StateTruth],
        t_s: float,
        t_next: float,
        sample_index: int,
    ) -> list[ObjectStepInput]:
        inputs: list[ObjectStepInput] = []
        for aid, agent in self.agents.items():
            if not agent.active:
                continue
            inputs.append(
                ObjectStepInput(
                    object_id=aid,
                    agent=agent,
                    initial_truth=world_truth_start[aid],
                    # The step uses Jacobi-style immutable start-of-interval
                    # truth. Share one mapping across inputs so process chunks
                    # serialize it once rather than once per object.
                    world_truth_decision=world_truth_start,
                    t_s=float(t_s),
                    t_next=float(t_next),
                    sample_index=int(sample_index),
                )
            )
        return inputs

    def _step_object_serial(self, item: ObjectStepInput) -> ObjectStepResult:
        aid = item.object_id
        agent = item.agent
        object_t0 = perf_counter()

        if agent.kind == "rocket":
            rocket_result = self.rocket_stepper.step(
                agent=agent,
                world_truth_decision=item.world_truth_decision,
                t_s=item.t_s,
                t_next=item.t_next,
            )
            agent.truth = rocket_result.truth
            result = ObjectStepResult(
                object_id=aid,
                stage="rocket_step",
                elapsed_s=perf_counter() - object_t0,
                truth=rocket_result.truth,
                thrust_eci_km_s2=np.array(rocket_result.thrust_eci_km_s2, dtype=float),
                torque_body_nm=np.array(rocket_result.torque_body_nm, dtype=float),
                delta_v_m_s=float(rocket_result.delta_v_m_s),
                max_accel_km_s2=float(rocket_result.max_accel_km_s2),
                burned=bool(rocket_result.burned),
                throttle=rocket_result.throttle,
                stage_index=rocket_result.stage_index,
                q_dyn_pa=rocket_result.q_dyn_pa,
                mach=rocket_result.mach,
                metrics=dict(rocket_result.metrics or {}),
                rocket_touchdown=rocket_result.touchdown,
            )
        else:
            provider = self.general_propagation.get(aid)
            if provider is not None:
                native_truth = self.satellite_stepper.passive_history.step(
                    aid=aid, agent=agent, initial=item.initial_truth, t_s=item.t_s, t_next=item.t_next,
                )
                agent.truth = native_truth if native_truth is not None else provider.canonical_state_at(item.t_next)
                if agent.belief is not None and agent.belief.state.size >= 6:
                    agent.belief.state[:6] = np.hstack((agent.truth.position_eci_km, agent.truth.velocity_eci_km_s))
                    agent.belief.last_update_t_s = item.t_next
                result = ObjectStepResult(
                    object_id=aid,
                    stage="general_propagation_step",
                    elapsed_s=perf_counter() - object_t0,
                    truth=agent.truth,
                    thrust_eci_km_s2=self.zero3.copy(),
                    torque_body_nm=self.zero3.copy(),
                )
            else:
                sat_result = self.satellite_stepper.step(
                    aid=aid,
                    agent=agent,
                    initial_truth=item.initial_truth,
                    world_truth_decision=item.world_truth_decision,
                    t_s=item.t_s,
                    t_next=item.t_next,
                    sample_index=item.sample_index,
                )
                agent.truth = sat_result.truth
                result = ObjectStepResult(
                    object_id=aid,
                    stage="satellite_step",
                    elapsed_s=perf_counter() - object_t0,
                    truth=sat_result.truth,
                    thrust_eci_km_s2=np.array(sat_result.average_thrust_eci_km_s2, dtype=float),
                    torque_body_nm=np.array(sat_result.average_torque_body_nm, dtype=float),
                    delta_v_m_s=float(sat_result.delta_v_m_s),
                    max_accel_km_s2=float(sat_result.max_accel_km_s2),
                    burned=bool(sat_result.burned),
                )

        if agent.bridge is None:
            return result

        bridge_t0 = perf_counter()
        evt = {"t_s": float(item.t_next), "object_id": aid}
        if hasattr(agent.bridge, "step"):
            try:
                ret = agent.bridge.step(evt)
                if ret is not None:
                    evt["bridge"] = ret
            except Exception as ex:
                if bool(getattr(self.cfg.simulator.plugin_validation, "strict_runtime", False)):
                    raise RuntimeError(f"{aid} bridge.step failed at t={float(item.t_next):.6g} s") from ex
                evt["bridge_error"] = str(ex)
        return replace(
            result,
            bridge_events=[evt],
            bridge_elapsed_s=perf_counter() - bridge_t0,
        )

    def _apply_object_step_result(self, result: ObjectStepResult, *, sample_index: int) -> None:
        aid = result.object_id
        if result.updated_agent is not None:
            result.updated_agent.knowledge_base = self.agents[aid].knowledge_base
            self.agents[aid] = result.updated_agent
            self._refresh_agent_role_pointers(aid, result.updated_agent)
        agent = self.agents[aid]
        agent.truth = result.truth
        for name, delta in result.attitude_guardrail_count_deltas.items():
            if hasattr(self.attitude_guardrail_stats, name):
                setattr(
                    self.attitude_guardrail_stats,
                    name,
                    int(getattr(self.attitude_guardrail_stats, name)) + int(delta),
                )
        if result.belief_state is not None:
            agent.belief = StateBelief(
                state=np.array(result.belief_state, dtype=float),
                covariance=(
                    self.eye6.copy()
                    if result.belief_covariance is None
                    else np.array(result.belief_covariance, dtype=float)
                ),
                last_update_t_s=(
                    float(result.belief_last_update_t_s)
                    if result.belief_last_update_t_s is not None
                    else float(result.truth.t_s)
                ),
            )
        k = int(sample_index)

        if result.stage == "rocket_step" and aid in self.throttle_hist and result.throttle is not None:
            self.throttle_hist[aid][k] = float(result.throttle)
        if result.stage == "rocket_step" and agent is self.rocket:
            if self.rocket_stage_hist is not None and result.stage_index is not None:
                self.rocket_stage_hist[k + 1] = float(result.stage_index)
            if self.rocket_q_dyn_hist is not None and result.q_dyn_pa is not None:
                self.rocket_q_dyn_hist[k + 1] = float(result.q_dyn_pa)
            if self.rocket_mach_hist is not None and result.mach is not None:
                self.rocket_mach_hist[k + 1] = float(result.mach)
            for metric_key, metric_value in dict(result.metrics or {}).items():
                if metric_key in self.rocket_metric_hists:
                    self.rocket_metric_hists[metric_key][k + 1] = float(metric_value)

        self.thrust_hist[aid][k + 1, :] = result.thrust_eci_km_s2
        self.torque_hist[aid][k + 1, :] = result.torque_body_nm
        if result.desired_attitude_quat_bn is not None and aid in self.desired_attitude_hist:
            self.desired_attitude_hist[aid][k + 1, :] = np.array(result.desired_attitude_quat_bn, dtype=float)
        self.total_dv_m_s_by_object[aid] += float(result.delta_v_m_s)
        self.max_accel_km_s2_by_object[aid] = max(
            self.max_accel_km_s2_by_object[aid],
            float(result.max_accel_km_s2),
        )
        if result.burned:
            self.burn_samples_by_object[aid] += 1

        self.runtime_profiler.record_object(aid, result.stage, float(result.elapsed_s))
        self.runtime_profiler.record_stage("object_step", float(result.elapsed_s))
        if self.runtime_profiler.enabled:
            for stage, elapsed_s in dict(result.profile_stage_seconds).items():
                count = int(dict(result.profile_stage_counts).get(stage, 0))
                if count <= 0:
                    continue
                self.runtime_profiler.object_stage_seconds.setdefault(aid, {})[str(stage)] = float(
                    self.runtime_profiler.object_stage_seconds.setdefault(aid, {}).get(str(stage), 0.0)
                    + float(elapsed_s)
                )
                self.runtime_profiler.object_stage_counts.setdefault(aid, {})[str(stage)] = int(
                    self.runtime_profiler.object_stage_counts.setdefault(aid, {}).get(str(stage), 0) + count
                )
        if result.controller_debug_events:
            self.controller_debug_hist[aid].extend(result.controller_debug_events)
        if result.command_decision_events:
            self.command_decision_hist[aid].extend(result.command_decision_events)
        if result.updated_agent is not None or result.last_orbital_command_eval_t_s is not None:
            self._last_orbital_command_eval_t_s[aid] = result.last_orbital_command_eval_t_s
        if result.latched_orbital_thrust_cmd is not None:
            self._latched_orbital_thrust_cmd_by_object[aid] = np.array(
                result.latched_orbital_thrust_cmd,
                dtype=float,
            )
        if result.bridge_events:
            self.bridge_hist[aid].extend(result.bridge_events)
            self.runtime_profiler.record_object(aid, "bridge_step", float(result.bridge_elapsed_s))
            self.runtime_profiler.record_stage("bridge_step", float(result.bridge_elapsed_s))

    def _refresh_agent_role_pointers(self, aid: str, agent: AgentRuntime) -> None:
        if self.rocket is not None and aid == self.rocket.object_id:
            self.rocket = agent
        if aid == "chaser":
            self.chaser = agent
        if aid == "target":
            self.target = agent

    def _apply_worker_knowledge_sync_results(
        self,
        results: list[ObjectKnowledgeSyncResult],
        *,
        sample_index: int,
    ) -> None:
        detection: dict[str, Any] = {}
        consistency: dict[str, Any] = {}
        for result in results:
            aid = str(result.object_id)
            if result.detection_summary:
                detection[aid] = dict(result.detection_summary)
            if result.consistency_summary:
                consistency[aid] = dict(result.consistency_summary)
            snapshot = dict(result.knowledge_snapshot)
            for tid, hist in self.knowledge_hist.get(aid, {}).items():
                if tid not in snapshot and sample_index > 0:
                    hist[sample_index, :] = hist[sample_index - 1, :]
            for tid, belief in dict(result.knowledge_snapshot).items():
                hist = self.knowledge_hist.get(aid, {}).get(tid)
                if hist is None:
                    continue
                hist[sample_index, :] = np.array(belief.state, dtype=float).reshape(-1)[:6]
            for tid, meas in dict(result.measurement_snapshot).items():
                measurement_hist = self.knowledge_measurement_hist.get(aid, {}).get(tid)
                if measurement_hist is None:
                    continue
                arr = np.array(meas, dtype=float).reshape(-1)
                n = min(int(arr.size), int(measurement_hist.shape[1]))
                measurement_hist[sample_index, :n] = arr[:n]
        if detection:
            self.worker_knowledge_detection_by_observer = detection
        if consistency:
            self.worker_knowledge_consistency_by_observer = consistency

    def _worker_initialization(self, item: ObjectStepInput) -> _ObjectWorkerInitialization:
        """Capture only bounded model state required by one object worker.

        The simulation owner retains the timeline, event streams, history
        arrays, review writers, and lifecycle callbacks.  Worker initialization
        is consequently independent of the requested duration and retained
        sample count.
        """

        aid = str(item.object_id)
        return _ObjectWorkerInitialization(
            object_id=aid,
            agent=item.agent,
            cfg=self.cfg,
            base_environment=dict(self.base_environment),
            attitude_enabled=bool(self.attitude_enabled),
            sim_substep_s=float(self.sim_substep_s),
            orbit_command_period_s=float(self.orbit_command_period_s),
            orbit_controller_budget_ms=float(self.orbit_controller_budget_ms),
            attitude_controller_budget_ms=float(self.attitude_controller_budget_ms),
            controller_deadline_policy=str(self.controller_deadline_policy),
            dt=float(self.dt),
            zero3=np.array(self.zero3, dtype=float),
            eye6=np.array(self.eye6, dtype=float),
            general_propagation={
                oid: provider for oid, provider in self.general_propagation.items() if oid == aid
            },
            forecast_dynamics_by_object={
                object_id: runtime.dynamics
                for object_id, runtime in self.agents.items()
                if runtime.active and runtime.kind == "satellite" and runtime.dynamics is not None
            },
            runtime_profiler_enabled=bool(getattr(self.runtime_profiler, "enabled", True)),
            attitude_guardrail_policy=str(getattr(self.attitude_guardrail_stats, "policy", "sanitize")),
            last_orbital_command_eval_t_s=self._last_orbital_command_eval_t_s.get(aid),
            latched_orbital_thrust_cmd=np.array(
                self._latched_orbital_thrust_cmd_by_object.get(aid, self.zero3), dtype=float,
            ),
        )

    @staticmethod
    def _build_object_worker_engine(initialization: _ObjectWorkerInitialization) -> _SingleRunEngine:
        """Build an isolated object-step engine from an explicit state record.

        ``_SingleRunEngine.__init__`` owns the full simulation lifecycle and
        allocates duration-sized history.  Calling it for each persistent
        worker would do unnecessary work and would blur ownership.  This
        constructor instead initializes the small, documented object-step
        surface directly, with no owner timeline or artifact state attached.
        """

        aid = initialization.object_id
        worker = object.__new__(_SingleRunEngine)
        worker._owner_state_lock = None
        worker.cfg = initialization.cfg
        worker.active_step_callback = None
        worker.history_mode = "dynamic"
        worker._object_worker_compact_buffers = True
        worker.dt = initialization.dt
        worker.orbit_controller_budget_ms = initialization.orbit_controller_budget_ms
        worker.attitude_controller_budget_ms = initialization.attitude_controller_budget_ms
        worker.controller_deadline_policy = initialization.controller_deadline_policy
        worker.base_environment = dict(initialization.base_environment)
        worker.attitude_enabled = initialization.attitude_enabled
        worker.sim_substep_s = initialization.sim_substep_s
        worker.orbit_command_period_s = initialization.orbit_command_period_s
        worker.zero3 = np.array(initialization.zero3, dtype=float)
        worker.eye6 = np.array(initialization.eye6, dtype=float)
        worker.attitude_guardrail_stats = new_attitude_guardrail_stats(
            policy=initialization.attitude_guardrail_policy,
        )
        worker.planetary_environment = None
        worker._time_dependent_env_cache = {}
        worker._forecast_truth_cache = {}
        worker._forecast_dynamics_by_object = dict(initialization.forecast_dynamics_by_object)
        worker.agents = {aid: initialization.agent}
        worker.rocket = worker.agents.get(aid) if initialization.agent.kind == "rocket" else None
        worker.chaser = worker.agents.get(aid) if aid == "chaser" else None
        worker.target = worker.agents.get(aid) if aid == "target" else None
        worker.general_propagation = dict(initialization.general_propagation)
        worker.decision_contexts = _DecisionContextBuilder(
            base_environment=worker.base_environment,
            attitude_enabled=worker.attitude_enabled,
            orbit_command_period_s=worker.orbit_command_period_s,
        )
        worker.runtime_profiler = _RuntimeProfiler(
            object_ids=[aid], enabled=initialization.runtime_profiler_enabled,
        )
        worker.controller_debug_hist = {aid: []}
        worker.command_decision_hist = {aid: []}
        worker.bridge_hist = {aid: []}
        worker.object_step_executor = SerialObjectStepExecutor(worker)
        worker.rocket_stepper = _RocketStepper(worker)
        worker.satellite_stepper = _SatelliteStepper(worker)
        worker._object_worker_evidence_offsets = {}
        worker.desired_attitude_hist = {aid: np.full((1, 4), np.nan)}
        worker._last_orbital_command_eval_t_s = {
            aid: initialization.last_orbital_command_eval_t_s,
        }
        worker._latched_orbital_thrust_cmd_by_object = {
            aid: np.array(initialization.latched_orbital_thrust_cmd, dtype=float),
        }
        # The object-step worker never owns owner-side history.  Empty
        # containers are retained only for helpers that expose compatibility
        # attributes while executing a step.
        worker.truth_hist = {}
        worker.belief_hist = {}
        worker.thrust_hist = {}
        worker.torque_hist = {}
        worker.knowledge_hist = {}
        worker.knowledge_measurement_hist = {}
        worker.knowledge_sync = None
        worker.collision_stepper = None
        worker.system_force_stepper = None
        return worker

    def _process_worker_engine_snapshot(self, item: ObjectStepInput) -> _SingleRunEngine:
        """Return a worker engine built from explicit bounded initialization."""

        return self._build_object_worker_engine(self._worker_initialization(item))

    @staticmethod
    def _validate_object_step_results(
        inputs: list[ObjectStepInput],
        results: list[ObjectStepResult],
    ) -> None:
        input_ids = [item.object_id for item in inputs]
        result_ids = [item.object_id for item in results]
        if result_ids != input_ids:
            raise RuntimeError(
                "Object step executor must return exactly one result per input in input order. "
                f"expected={input_ids!r}, received={result_ids!r}"
            )

    def apply_impulse(
        self,
        object_id: str,
        delta_v_eci_m_s: tuple[float, float, float] | np.ndarray,
        *,
        maneuver_id: str,
    ) -> dict[str, Any]:
        """Apply an exact ECI velocity jump at the current sample boundary.

        This explicit run operation is limited to passive ONP satellites. The
        pre/post pair is retained separately because object_state has one row
        per object and sample, whose event-time row is the post-impulse state.
        """
        with self._owner_state_context():
            return self._apply_impulse_owned(
                object_id,
                delta_v_eci_m_s,
                maneuver_id=maneuver_id,
            )

    def _apply_impulse_owned(
        self,
        object_id: str,
        delta_v_eci_m_s: tuple[float, float, float] | np.ndarray,
        *,
        maneuver_id: str,
    ) -> dict[str, Any]:
        if self.terminated_early or self.done:
            raise ValueError("Cannot apply an impulse after the run has ended")
        if self.docking_stepper is not None:
            raise ValueError("Individual impulses are unavailable in a docking scenario.")
        agent = self.agents.get(object_id)
        if agent is None or not agent.active or agent.kind != "satellite" or agent.truth is None:
            raise ValueError("Impulse object must be an active satellite")
        if object_id in self.general_propagation or agent.dynamics is None:
            raise ValueError("Impulse requires an ONP numerical satellite")
        if agent.flight_software_runtime is not None and str(agent.runtime_profile) != "trajectory_only":
            raise ValueError("Impulse execution currently requires a passive trajectory_only object")
        if not maneuver_id or any(row["maneuver_id"] == maneuver_id for row in self.impulsive_maneuvers):
            raise ValueError("maneuver_id must be nonempty and unique in this run")
        dv = np.asarray(delta_v_eci_m_s, dtype=float)
        if dv.shape != (3,) or not np.isfinite(dv).all() or not 0.0 < float(np.linalg.norm(dv)) <= 100_000.0:
            raise ValueError("Impulse delta_v_eci_m_s must be a finite nonzero three-vector within 100 km/s")
        index = int(self.current_index)
        t_s = float(self.t_s[index])
        pre = np.concatenate((agent.truth.position_eci_km, agent.truth.velocity_eci_km_s))
        agent.truth.velocity_eci_km_s = agent.truth.velocity_eci_km_s + dv / 1000.0
        post = np.concatenate((agent.truth.position_eci_km, agent.truth.velocity_eci_km_s))
        _write_state_truth(self.truth_hist[object_id][index, :], agent.truth)
        self._forecast_truth_cache = {}
        row = {
            "maneuver_id": maneuver_id,
            "object_id": object_id,
            "sample_index": index,
            "time_s": t_s,
            "frame": "eci",
            "delta_v_eci_m_s": dv.tolist(),
            "pre_state_eci": pre.tolist(),
            "post_state_eci": post.tolist(),
        }
        self.impulsive_maneuvers.append(row)
        return dict(row)

    def step(self, dt_s: float | None = None) -> dict[str, Any]:
        return self._advance_step(dt_s=dt_s, return_snapshot=True)

    def _advance_step(
        self, *, dt_s: float | None = None, return_snapshot: bool = True,
    ) -> dict[str, Any]:
        # Keep each owner step atomic with respect to session-facing live
        # input/maneuver/publisher operations.  RLock is intentional: the
        # owner callback and compatibility seams may call back into the engine.
        with self._owner_state_context():
            return self._advance_step_owned(dt_s=dt_s, return_snapshot=return_snapshot)

    def _advance_step_owned(
        self, *, dt_s: float | None = None, return_snapshot: bool = True,
    ) -> dict[str, Any]:
        activate_attitude_guardrail_stats(self.attitude_guardrail_stats)
        if not bool(getattr(self, "_acceleration_context_active", False)):
            with acceleration_context_from_config(self.cfg):
                self._acceleration_context_active = True
                try:
                    return self._advance_step_owned(dt_s=dt_s, return_snapshot=return_snapshot)
                finally:
                    self._acceleration_context_active = False
        if self.done:
            return self.snapshot(include_flight_software=False) if return_snapshot else {}

        k = int(self.current_index)
        t = float(self.t_s[k])
        try:
            planned = self.timeline.plan_step(
                sample_index=k,
                start_s=t,
                requested_dt_s=dt_s,
                sample_offset=self.sample_offset,
                fixed_cadence=self.ground_segment is not None,
            )
        except TimelineInputError as exc:
            raise _StepInputError(str(exc)) from exc
        if planned is None:
            return self.snapshot(include_flight_software=False)
        step_dt = planned.dt_s
        t_next = planned.end_s

        step_wall_t0 = perf_counter()
        compact_t0 = perf_counter()
        if self.live_history:
            self.history_store.retire_live_history(int(round(t * 1.0e9)))
        self._compact_dynamic_history_if_needed()
        self.runtime_profiler.record_stage("dynamic_history_compaction", perf_counter() - compact_t0)
        # Compaction retains the latest sample but reindexes it within the
        # bounded window.  The validated t/t_next interval remains the same;
        # only the destination row must follow the retained current index.
        k = int(self.current_index)
        boundary_eps = planned.boundary_epsilon_s
        split_dt_s = self.timeline.deployment_split_dt(
            start_s=t,
            end_s=t_next,
            agents=self.agents.values(),
            rocket_present=self.rocket is not None,
        )
        if split_dt_s is not None:
            # Make a time-gated deployment an actual sample boundary. The
            # payload is copied from the rocket at deployment and is only
            # propagated during the interval that follows it.
            return self.step(dt_s=split_dt_s)
        capacity_t0 = perf_counter()
        try:
            self._ensure_sample_capacity(k + 1)
        except SimulationMemoryBudgetError as exc:
            raise _StepHistoryBudgetError(str(exc)) from exc
        self.runtime_profiler.record_stage("history_capacity", perf_counter() - capacity_t0)
        self.t_s[k + 1] = t_next
        self._time_dependent_env_cache = {}
        self._forecast_truth_cache = {}

        if self.rocket is not None:
            for agent in self.agents.values():
                if agent.kind == "satellite" and not agent.active and agent.deploy_source == "rocket_deployment":
                    if agent.deploy_time_s is not None and float(agent.deploy_time_s) <= t:
                        _deploy_from_rocket(agent, self.rocket, t)
                        if agent.active and agent.truth is not None:
                            _write_state_truth(self.truth_hist[agent.object_id][k, :], agent.truth)
                            if agent.truth.resource_state is not None:
                                self._append_resource_history(agent.object_id, agent.truth.resource_state)
                            if agent.belief is not None:
                                self._ensure_belief_hist_width(agent.object_id, agent.belief.state.size)
                                self.belief_hist[agent.object_id][k, : agent.belief.state.size] = agent.belief.state

        snapshot_t0 = perf_counter()
        world_truth_start = {
            aid: (
                agent.truth.copy()
                if agent.kind == "satellite"
                else _rocket_state_to_truth(agent.rocket_state).copy()
            )
            for aid, agent in self.agents.items()
            if agent.active
        }
        if self.target_reference_truth is not None:
            world_truth_start["target_reference"] = self.target_reference_truth.copy()
        world_truth_live = dict(world_truth_start)
        self.runtime_profiler.record_stage("world_snapshot", perf_counter() - snapshot_t0)

        if self.target_reference_truth is not None and self.target_reference_dynamics is not None:
            target_ref_t0 = perf_counter()
            env_ref = {
                **self.base_environment,
                "world_truth": world_truth_live,
                "attitude_disabled": True,
                TIME_DEPENDENT_ENV_CACHE_KEY: self._time_dependent_env_cache,
            }
            self.target_reference_truth = self.target_reference_dynamics.step(
                state=self.target_reference_truth,
                command=Command.zero(),
                env=env_ref,
                dt_s=step_dt,
            )
            assert self.target_reference_orbit_hist is not None
            self.target_reference_orbit_hist[k + 1, 0:3] = self.target_reference_truth.position_eci_km
            self.target_reference_orbit_hist[k + 1, 3:6] = self.target_reference_truth.velocity_eci_km_s
            world_truth_live["target_reference"] = self.target_reference_truth.copy()
            self.runtime_profiler.record_stage("target_reference_step", perf_counter() - target_ref_t0)

        object_inputs = self._build_object_step_inputs(
            world_truth_start=world_truth_start,
            t_s=t,
            t_next=t_next,
            sample_index=k,
        )
        try:
            object_results = (
                self.docking_stepper.step_objects(object_inputs)
                if self.docking_stepper is not None
                else self.collision_stepper.step_objects(object_inputs)
                if self.collision_stepper is not None
                else self.system_force_stepper.step_objects(object_inputs)
                if self.system_force_stepper is not None
                else self.object_step_executor.step_objects(object_inputs)
            )
        except ObjectStepBackendUnavailable as exc:
            policy = str(dict(self.object_execution_plan or {}).get("policy", "configured"))
            if policy != "auto":
                raise
            self.object_step_executor.shutdown()
            self.object_step_executor = SerialObjectStepExecutor(self)
            self.object_execution_plan["initial_selected_backend"] = self.object_execution_plan.get(
                "selected_backend",
                "process_pool",
            )
            self.object_execution_plan["selected_backend"] = "serial"
            self.object_execution_plan["selected_workers"] = 1
            self.object_execution_plan["runtime_fallback_reason"] = str(exc)
            self.object_execution_plan["reason"] = (
                "auto planner fell back to serial after object-worker transport became unavailable"
            )
            object_results = self.object_step_executor.step_objects(object_inputs)
        except ValueError as exc:
            if self.planetary_environment is None or not self.termination_monitor.handle_gravity_domain_exit(exc, object_inputs):
                raise
            self.runtime_profiler.record_stage("step_wall", perf_counter() - step_wall_t0)
            return self.snapshot(include_flight_software=False) if return_snapshot else {}
        self._validate_object_step_results(object_inputs, object_results)
        had_collision = self.collision_stepper is not None and bool(self.collision_stepper.last_events)
        if had_collision:
            t_next = self.termination_monitor.resolve_collision_step(
                object_results, self.collision_stepper.last_events, end_s=t_next,
            )
            if t_next == t:
                # An immediate impulse can trip an atmospheric limit. Keep
                # the post-event state without duplicating the initial epoch.
                self.collision_events.extend(self.collision_stepper.last_events)
                for result in object_results:
                    self.agents[result.object_id].truth = result.truth
                    _write_state_truth(self.truth_hist[result.object_id][k], result.truth)
                return self.snapshot(include_flight_software=False) if return_snapshot else {}
            self.t_s[k + 1] = t_next
            step_dt = t_next - t
        touchdown_result = min(
            (result for result in object_results if result.rocket_touchdown is not None),
            key=lambda result: (result.rocket_touchdown.state.t_s, result.object_id),
            default=None,
        )
        for result in object_results:
            self._apply_object_step_result(result, sample_index=k)
            agent = self.agents[result.object_id]
            world_truth_live[result.object_id] = (
                agent.truth if agent.kind == "satellite" else _rocket_state_to_truth(agent.rocket_state)
            )
        if self.collision_stepper is not None:
            self.collision_events.extend(self.collision_stepper.last_events)

        if self.rocket is not None:
            for aid, agent in self.agents.items():
                if (
                    agent.kind == "satellite"
                    and not agent.active
                    and agent.deploy_source == "rocket_deployment"
                    and agent.deploy_time_s is not None
                    and float(agent.deploy_time_s) <= t_next + boundary_eps
                ):
                    _deploy_from_rocket(agent, self.rocket, t_next)
                    if agent.active and agent.truth is not None:
                        world_truth_live[aid] = agent.truth

        termination_update_t0 = perf_counter()
        self.termination_monitor.update_rocket_insertion(t_s=t_next, dt_s=step_dt)
        if self.rocket is not None and self.rocket_inserted:
            for aid, agent in self.agents.items():
                if agent.kind == "satellite" and not agent.active and agent.deploy_source == "rocket_insertion":
                    _deploy_from_rocket(agent, self.rocket, t_next)
                    if agent.active and agent.truth is not None:
                        world_truth_live[aid] = agent.truth
        self.runtime_profiler.record_stage("termination_update", perf_counter() - termination_update_t0)

        knowledge_t0 = perf_counter()
        worker_knowledge_results = self.object_step_executor.sync_after_step(
            world_truth=world_truth_live,
            sample_index=k + 1,
            t_s=t_next,
        )
        if worker_knowledge_results is None:
            self.knowledge_sync.update_after_step(
                world_truth=world_truth_live,
                sample_index=k + 1,
                t_s=t_next,
            )
        else:
            self._apply_worker_knowledge_sync_results(
                worker_knowledge_results,
                sample_index=k + 1,
            )
        self.runtime_profiler.record_stage("knowledge_sync", perf_counter() - knowledge_t0)

        history_t0 = perf_counter()
        for aid, agent in self.agents.items():
            if not agent.active:
                continue
            truth = agent.truth if agent.kind == "satellite" else _rocket_state_to_truth(agent.rocket_state)
            _write_state_truth(self.truth_hist[aid][k + 1, :], truth)
            if truth.resource_state is not None:
                self._append_resource_history(aid, truth.resource_state)
            if agent.belief is not None:
                self._ensure_belief_hist_width(aid, agent.belief.state.size)
                self.belief_hist[aid][k + 1, : agent.belief.state.size] = agent.belief.state
            else:
                runtime = agent.flight_software_runtime
                if runtime is not None and not self.cfg.simulator.docking.get("commanded"):
                    runtime.prepare_interval(
                        truth,
                        start_time_ns=int(round(t_next * 1.0e9)),
                        world_truth=world_truth_live,
                    )
                onboard = _onboard_belief_vector(agent)
                if onboard is not None:
                    self._ensure_belief_hist_width(aid, onboard.size)
                    self.belief_hist[aid][k + 1, : onboard.size] = onboard
            if not had_collision:
                self._record_reentry_metrics(aid=aid, truth=truth, sample_index=k + 1, dt_s=step_dt)
        self.runtime_profiler.record_stage("history_write", perf_counter() - history_t0)

        self.current_index = k + 1
        self._advance_ground_segment(self.current_index)

        termination_check_t0 = perf_counter()
        if touchdown_result is not None:
            self.termination_monitor.check_rocket_touchdown(
                t_s=t_next, object_id=touchdown_result.object_id, contact=touchdown_result.rocket_touchdown,
            )
        elif not had_collision:
            _check_reentry_or_impact(self.termination_monitor, t_s=t_next)
        self.runtime_profiler.record_stage("termination_check", perf_counter() - termination_check_t0)
        # Reentrant snapshot readers must see the selected terminal boundary.
        self._emit_step_callback(self.current_index)
        self.runtime_profiler.record_stage("step_wall", perf_counter() - step_wall_t0)
        return self.snapshot(include_flight_software=False) if return_snapshot else {}

    def run(self) -> dict[str, Any]:
        self._ensure_full_history_payload_allowed()
        if not bool(getattr(self, "_acceleration_context_active", False)):
            with acceleration_context_from_config(self.cfg):
                self._acceleration_context_active = True
                try:
                    return self.run()
                finally:
                    self._acceleration_context_active = False
        try:
            while not self.done:
                if getattr(self.step, "__func__", None) is _SingleRunEngine.step:
                    # Full runs retain the same sample/lifecycle boundaries,
                    # but no caller consumes their per-step copied snapshot.
                    self._advance_step(return_snapshot=False)
                else:
                    # Preserve downstream step overrides and patch seams.
                    self.step()
            self._shutdown_flight_software()
            return self.build_payload()
        finally:
            try:
                self._shutdown_flight_software()
            finally:
                self.object_step_executor.shutdown()

    def _release_session_owners(self) -> None:
        """Break collaborator cycles only after the session discards this engine.

        Completion alone is too early. The caller can still inspect a snapshot
        or assemble a full result. Leave any returned arrays and payloads intact.
        """
        with self._owner_state_lock:
            del self.rocket_stepper, self.satellite_stepper, self.termination_monitor
            del self.knowledge_sync, self.history_store, self.collision_stepper
            del self.object_step_executor

    def _shutdown_flight_software(self, *, reason: str = "simulation_complete") -> None:
        shutdown_time_ns = int(round(float(self.t_s[self.current_index]) * 1.0e9))
        for agent in self.agents.values():
            runtime = agent.flight_software_runtime
            if runtime is None:
                continue
            aligned_time_ns = shutdown_time_ns - shutdown_time_ns % runtime.tick_period_ns
            if reason == "simulation_complete":
                runtime.shutdown(time_ns=aligned_time_ns)
            else:
                runtime.shutdown(time_ns=aligned_time_ns, reason=reason)

    def _build_payload_parts(self) -> _SingleRunPayloadParts:
        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).build_parts()

    def _payload_from_parts(self, parts: _SingleRunPayloadParts) -> dict[str, Any]:
        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).payload_from_parts(parts)

    def _primary_rocket_throttle_history(self) -> np.ndarray:
        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).primary_rocket_throttle_history()

    def _ensure_full_history_payload_allowed(self) -> None:
        SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).ensure_full_history_allowed()

    def build_run_payload(self) -> dict[str, Any]:
        """Build the in-memory run payload without rendering or writing artifacts."""

        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).build_run_payload()

    def _write_artifacts(self, payload: dict[str, Any], parts: _SingleRunPayloadParts) -> dict[str, Any]:
        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).write_artifacts(payload, parts)

    def build_payload(self) -> dict[str, Any]:
        return SingleRunPayloadAssembler(
            self,
            initialization_metadata_builder=_object_initialization_metadata,
        ).build_payload()


def _run_single_config(
    cfg: SimulationScenarioConfig,
    step_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    # The public-safe budget helper owns the execution-local marker.  Import
    # the private contract module only for an active thread campaign so public
    # single-run imports do not cross the private campaign boundary.
    from sim.execution.worker_budget import current_thread_campaign_runtime_scope

    with acceleration_context_from_config(cfg):
        engine = _SingleRunEngine(cfg, step_callback=step_callback)
        try:
            runtime_scope = current_thread_campaign_runtime_scope()
            if runtime_scope is not None:
                from sim.execution.thread_campaign import preflight_thread_campaign_engine_if_active

                preflight_thread_campaign_engine_if_active(engine)
        except BaseException:
            # Engine construction creates the selected object executor.  If a
            # runtime contract catches an unsafe materialized hook, close that
            # executor before the worker future reports the failure.
            try:
                engine.object_step_executor.shutdown()
            except Exception:
                pass
            raise
        return engine.run()


def _is_truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _coerce_noninteractive_for_automation(cfg: SimulationScenarioConfig) -> SimulationScenarioConfig:
    if not (_is_truthy_env("SIM_AUTOMATION") or _is_truthy_env("CI")):
        return cfg
    root = cfg.to_dict()
    outputs = root.setdefault("outputs", {})
    mode = str(outputs.get("mode", "interactive")).strip().lower()
    if mode == "interactive":
        outputs["mode"] = "save"
    updated = scenario_config_from_dict(root, source_path=getattr(cfg, "source_path", None))
    if hasattr(cfg, "_receipt_study"):
        object.__setattr__(updated, "_receipt_study", cfg._receipt_study)
        object.__setattr__(updated, "_receipt_policy", cfg._receipt_policy)
    return updated
