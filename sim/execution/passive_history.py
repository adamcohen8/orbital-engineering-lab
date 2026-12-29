"""Bounded native passive histories consumed at ordinary scenario boundaries.

Only checked-in passive built-in forces, CR3BP and OGP providers are eligible.
The scenario still visits every sample, callback, knowledge update, impact
check, and output boundary. Commands or state changes invalidate future rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from types import MethodType
from typing import Any

import numpy as np

from sim.core.models import StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics, _orbit_substep_schedule
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.cr3bp import cr3bp_system
from sim.dynamics.orbit.epoch import TIME_DEPENDENT_ENV_CACHE_KEY
from sim.dynamics.orbit.integrators import AdaptiveStepInfo, combine_adaptive_step_info
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin, j3_plugin, j4_plugin
from sim.dynamics.orbit.rust_force_plan import immutable_builtin_plan_signature


def _optional_adaptive_float(value: float) -> float | None:
    if type(value) is np.float64:
        scalar = float(value)
        return None if math.isnan(scalar) else scalar
    return None if np.isnan(value) else float(value)


def _adaptive_block_info(method: str, rows: np.ndarray) -> AdaptiveStepInfo | None:
    """Fold a dense block of native telemetry for a single consumed sample."""
    # Native adaptive histories have at most 4096 attempts per row and
    # 4096 rows per schedule. Integer conversion before summation matches
    # int(row[i]) and leaves ample room in int64. Retain the scalar fold
    # for empty steps, missing optional fields or unexpected native data.
    counts = rows[:, :3]
    if (
        not 0 < len(rows) <= 4096 or not np.isfinite(rows).all()
        or counts.min() < 0 or counts.max() > 4096 or counts[:, 2].min() < 1
    ):
        return None
    accepted, rejected, attempted = counts.sum(axis=0, dtype=np.int64)
    # Select the first occurrence on ties, including differently signed zeros.
    return AdaptiveStepInfo(
        method=method, accepted_steps=int(accepted), rejected_steps=int(rejected),
        attempted_steps=int(attempted),
        min_step_s=float(rows[rows[:, 3].argmin(), 3]),
        max_step_s=float(rows[rows[:, 4].argmax(), 4]),
        final_step_s=float(rows[-1, 5]), suggested_next_step_s=float(rows[-1, 6]),
        max_error_ratio=float(rows[rows[:, 7].argmax(), 7]),
    )


def _same_history_state(row: np.ndarray, state: np.ndarray) -> bool:
    # For six doubles, comparing two short lists avoids a temporary boolean
    # array and reduction. Numeric equality keeps signed zeros equal and
    # rejects NaNs, including when both sides carry the same NaN payload.
    if (
        type(row) is np.ndarray and type(state) is np.ndarray
        and row.shape == state.shape == (6,)
        and row.dtype == state.dtype == np.float64
    ):
        return row.tolist() == state.tolist()
    return np.array_equal(row, state)


@dataclass
class _PreparedHistory:
    definition: tuple[Any, ...]
    intervals: list[tuple[float, float]]
    truth_times: list[float]
    states: np.ndarray
    index: int = 0
    adaptive_infos: np.ndarray | None = None
    adaptive_method: str | None = None
    step_times: list[float] | None = None
    step_widths: list[float] | None = None
    sample_ends: list[int] | None = None


@dataclass
class _SampledSchedule:
    widths: list[float]
    times: list[float]
    ends: list[int]
    intervals: list[tuple[float, float]]
    truth_times: list[float]


def _trajectory_only_interval_widths(
    t_s: float, t_next: float, substep_s: float,
):
    """Yield the owner-owned trajectory-only split as exact widths."""
    current_s = float(t_s)
    final_s = float(t_next)
    step_s = max(float(substep_s), 1.0e-12)
    interval_s = final_s - current_s
    substep_count = max(1, int(math.ceil(interval_s / step_s - 1.0e-12)))
    for substep_index in range(substep_count):
        if substep_index == substep_count - 1:
            next_s = final_s
        else:
            next_s = min(final_s, float(t_s + (substep_index + 1) * step_s))
        h = next_s - current_s
        if h <= 0.0:
            raise RuntimeError("trajectory-only dynamics produced a nonpositive interval")
        yield h
        # Rounded subtraction can inflate the estimated count by one even
        # when the endpoint arithmetic has already reached the exact stop.
        if next_s == final_s:
            return
        current_s = next_s


# Refinement may reuse unsplit widths only with the original trajectory owner.
_ORIGINAL_TRAJECTORY_ONLY_INTERVAL_WIDTHS = _trajectory_only_interval_widths
_ORIGINAL_ORBIT_SUBSTEP_SCHEDULE = _orbit_substep_schedule
_ORIGINAL_EFFECTIVE_SUBSTEP = OrbitalAttitudeDynamics._effective_substep
_ORIGINAL_SUBSTEP_SEQUENCE = OrbitalAttitudeDynamics._substep_sequence


class PassiveHistoryCache:
    """Reuse numerical rows without advancing the scenario's event lifecycle."""

    max_samples = 256
    max_steps = 4096

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.entries: dict[str, _PreparedHistory] = {}
        self.preparation_count = 0
        self.consumed_samples = 0
        self._thread_errors: dict[str, Exception] = {}
        self._last_schedule: tuple[tuple[Any, ...], _SampledSchedule] | None = None

    def thread_definition(self, agent: Any, initial: StateTruth) -> tuple[Any, ...] | None:
        """Restrict concurrent work to independent, callback-free ONP kernels."""
        if self.engine.attitude_enabled:
            return None
        if agent.kind != "satellite" or agent.runtime_profile != "trajectory_only":
            return None
        if any(getattr(agent, name, None) is not None for name in (
            "orbit_controller", "attitude_controller", "sensor", "estimator",
            "knowledge_base", "mission_strategy", "mission_execution",
        )) or agent.mission_modules:
            return None
        dynamics = agent.dynamics
        if type(dynamics) is not OrbitalAttitudeDynamics:
            return None
        propagator = dynamics.orbit_propagator
        if type(propagator) is not OrbitPropagator:
            return None
        if propagator.plugins and not (
            len(propagator.plugins) == 1 and propagator.plugins[0] is j2_plugin
        ):
            return None
        definition = self._definition(agent, initial)
        return definition if definition is not None and definition[-2] == "two_body" else None

    def prepare_objects(self, inputs: list[Any], pool: Any, *, max_workers: int) -> None:
        """Prepare histories in bounded groups; only raw native calls use threads.

        Schedules, cache mutation, profiling, errors, and row consumption remain
        on the timeline owner. Native errors surface at ordinary object order.
        """
        native = import_module("oel_rust_orbit")
        propagate = native.propagate_passive_sampled_eci_bytes
        schedules: dict[tuple[Any, ...], _SampledSchedule | None] = {}
        pending = []
        started: float | None = None
        for item in inputs:
            definition = self.thread_definition(item.agent, item.initial_truth)
            if definition is None or self._matching_entry(
                item.object_id, definition, item.initial_truth, item.t_s, item.t_next,
            ) is not None:
                continue
            if started is None:
                started = perf_counter()
            key = (definition[5:8], item.initial_truth.t_s, item.t_s, item.t_next)
            if key not in schedules:
                # Distinct cadences must not retain one large internal schedule
                # per object. Both memoized schedules and pending calls are bounded.
                if len(schedules) >= max_workers:
                    schedules.clear()
                schedules[key] = self._schedule(definition, item.initial_truth, item.t_s, item.t_next)
            schedule = schedules[key]
            if schedule is not None:
                pending.append((item, definition, schedule))
                if len(pending) >= max_workers:
                    self._prepare_thread_group(pending, pool, propagate)
                    pending = []
        if pending:
            self._prepare_thread_group(pending, pool, propagate)
        if started is not None:
            self.engine.runtime_profiler.record_stage("passive_history_prepare_threaded", perf_counter() - started)

    def _prepare_thread_group(self, group: list[Any], pool: Any, propagate: Any) -> None:
        futures = [pool.submit(
            propagate,
            np.concatenate((item.initial_truth.position_eci_km, item.initial_truth.velocity_eci_km_s)).tolist(),
            np.asarray(schedule.widths, dtype="<f8").tobytes(), schedule.ends,
            definition[2], definition[3],
        ) for item, definition, schedule in group]
        for (item, definition, schedule), future in zip(group, futures):
            try:
                raw = future.result()
                states = np.frombuffer(raw, dtype="<f8").copy().reshape(len(schedule.ends) + 1, 6)
            except (ValueError, ArithmeticError):
                # A speculative future failure must not preempt an earlier
                # impact, termination, or ordinary current-step failure.
                continue
            except Exception as exc:
                self._thread_errors[item.object_id] = exc
                continue
            self.entries[item.object_id] = _PreparedHistory(
                definition, schedule.intervals, schedule.truth_times, states,
            )
            self.preparation_count += 1

    def _environment(self, agent: Any) -> dict[str, Any]:
        dynamics = agent.dynamics
        env = {
            **self.engine.base_environment, "object_id": agent.object_id,
            "attitude_disabled": not self.engine.attitude_enabled,
            TIME_DEPENDENT_ENV_CACHE_KEY: self.engine._time_dependent_env_cache,
        }
        for key in ("drag_area_m2", "lift_area_m2"):
            value = getattr(dynamics, key)
            if value is not None and key not in env:
                env[key] = float(value)
        if dynamics.srp_area_m2 is not None:
            env["srp_area_m2"] = float(dynamics.srp_area_m2)
        return env

    def _definition(self, agent: Any, initial: StateTruth) -> tuple[Any, ...] | None:
        provider = getattr(self.engine, "general_propagation", {}).get(agent.object_id)
        if provider is not None:
            # Keep catalog-style OGP dependencies lazy.  The passive-history
            # cache also serves ordinary ONP runs, and importing the SGP4
            # provider here would eagerly load numba/scipy for every run.
            from sim.dynamics.orbit.sgp4 import SGP4EphemerisProvider
            if type(provider) is not SGP4EphemerisProvider or provider.numeric_backend != "rust":
                return None
            if not callable(getattr(provider, "canonical_states_at", None)):
                return None
            if getattr(self.engine, "collision_stepper", None) is not None or (
                getattr(self.engine, "system_force_stepper", None) is not None
            ):
                return None
            return (
                id(provider), id(provider._rust_context), float(provider.start_jd_utc),
                provider.elements, float(self.engine.dt), float(self.engine.sim_substep_s),
                None, float(self.engine.cfg.simulator.duration_s), None, "ogp", "",
            )
        dynamics = agent.dynamics
        if type(dynamics) is not OrbitalAttitudeDynamics:
            return None
        propagator = dynamics.orbit_propagator
        if type(propagator) is not OrbitPropagator or propagator.numeric_backend != "rust":
            return None
        model = str(propagator.model or "two_body").strip().lower()
        if propagator.integrator not in {"rk4", "rkf78", "adaptive", "dopri5"} or model not in {"two_body", "cr3bp"}:
            return None
        if propagator.integrator != "rk4" and model != "two_body":
            return None
        if (model == "cr3bp" and propagator.plugins) or (model == "two_body" and propagator.state_frame != "eci"):
            return None
        if dynamics.resource_model is not None or (
            dynamics.propagate_attitude and self.engine.attitude_enabled
        ):
            return None
        if dynamics.geometry_area_profile is not None or dynamics.use_rectangular_prism_for_aero_srp:
            # Geometry preparation may load frame/ephemeris resources or call
            # user-supplied area models even when this force list is passive.
            return None
        if dynamics.lift_axis_body is not None and float(dynamics.lift_coefficient) != 0.0:
            return None
        if agent.bridge is not None or agent.flight_software_runtime is not None:
            return None
        if getattr(self.engine, "collision_stepper", None) is not None or (
            getattr(self.engine, "system_force_stepper", None) is not None
        ):
            return None
        plan_signature = None
        simple_passive = not propagator.plugins or (
            len(propagator.plugins) == 1 and propagator.plugins[0] is j2_plugin
        )
        if model == "two_body" and not simple_passive:
            if all(any(plugin is known for known in (j2_plugin, j3_plugin, j4_plugin))
                   for plugin in propagator.plugins):
                # These exact built-ins read only mu and state. Bind their
                # order without repeatedly hashing unrelated frame/weather
                # resources at every ordinary lifecycle boundary.
                plan_signature = ("zonal", tuple(propagator.plugins))
            else:
                ctx = OrbitContext(dynamics.mu_km3_s2, initial.mass_kg, dynamics.area_m2, dynamics.cd, dynamics.cr)
                plan_signature = immutable_builtin_plan_signature(propagator, self._environment(agent), ctx)
                if plan_signature is None:
                    return None
            model = "force_plan"
        if propagator.integrator in {"rkf78", "adaptive", "dopri5"}:
            adaptive_kind = "adaptive_force_plan" if model == "force_plan" and not all(
                any(plugin is known for known in (j2_plugin, j3_plugin, j4_plugin))
                for plugin in propagator.plugins
            ) else "adaptive_zonal"
            plan_signature = (
                adaptive_kind, propagator.integrator, tuple(propagator.plugins), plan_signature,
                float(propagator.adaptive_atol), float(propagator.adaptive_rtol),
            )
            model = adaptive_kind
        return (
            id(dynamics), id(propagator), float(dynamics.mu_km3_s2),
            bool(propagator.plugins), float(self.engine.dt),
            float(self.engine.sim_substep_s), dynamics.orbit_substep_s,
            float(self.engine.cfg.simulator.duration_s), plan_signature,
            model, str(propagator.cr3bp_system_name),
        )

    def _prepare(
        self, definition: tuple[Any, ...], initial: StateTruth, t_s: float, t_next: float, agent: Any,
    ) -> _PreparedHistory | None:
        _, _, mu, j2, dt, sim_substep, orbit_substep, duration, _, model, system_name = definition
        if model == "ogp":
            provider = self.engine.general_propagation[agent.object_id]
            return self._prepare_ogp(definition, initial, t_s, t_next, provider)
        native = import_module("oel_rust_orbit")
        propagate = getattr(native, (
            "cr3bp_sampled_history_bytes" if model == "cr3bp"
            else "propagate_passive_sampled_eci_bytes"
        ), None)
        if propagate is None and model not in {"force_plan", "adaptive_zonal", "adaptive_force_plan"}:
            # Compatible older wheels retain the ordinary Rust stepper.
            return None
        schedule = self._schedule(definition, initial, t_s, t_next)
        if schedule is None:
            return None
        widths, times, ends = schedule.widths, schedule.times, schedule.ends
        intervals, truth_times = schedule.intervals, schedule.truth_times
        initial_vector = np.concatenate((initial.position_eci_km, initial.velocity_eci_km_s))
        try:
            packed_widths = np.asarray(widths, dtype="<f8").tobytes()
            adaptive_infos = None
            if model == "adaptive_zonal":
                propagator = agent.dynamics.orbit_propagator
                codes = [{j2_plugin: 2, j3_plugin: 3, j4_plugin: 4}[plugin]
                         for plugin in propagator.plugins]
                adaptive = getattr(native, "propagate_adaptive_sampled_eci_bytes", None)
                if adaptive is None:
                    return None
                h_init = propagator._rkf78_h_next
                if (propagator._rkf78_last_t_s is None
                        or times[0] < float(propagator._rkf78_last_t_s) - 1.0e-12):
                    h_init = None
                raw, info_raw = adaptive(
                    initial_vector.tolist(), np.asarray(times, dtype="<f8").tobytes(),
                    packed_widths, ends, mu, codes,
                    float(propagator.adaptive_atol), float(propagator.adaptive_rtol),
                    h_init,
                    1 if propagator.integrator == "dopri5" else 0,
                )
                adaptive_infos = np.frombuffer(info_raw, dtype="<f8").copy().reshape(len(widths), 8)
            elif model == "adaptive_force_plan":
                dynamics = agent.dynamics
                ctx = OrbitContext(mu, initial.mass_kg, dynamics.area_m2, dynamics.cd, dynamics.cr)
                prepared = dynamics.orbit_propagator.try_propagate_adaptive_sampled_steps(
                    initial_vector, widths, ends, initial.t_s, np.zeros(3),
                    self._environment(agent), ctx, step_times=times,
                )
                if prepared is None:
                    return None
                states, adaptive_infos = prepared
            elif model == "force_plan":
                dynamics = agent.dynamics
                ctx = OrbitContext(mu, initial.mass_kg, dynamics.area_m2, dynamics.cd, dynamics.cr)
                states = dynamics.orbit_propagator.try_propagate_sampled_steps(
                    initial_vector, widths, ends, initial.t_s, np.zeros(3),
                    self._environment(agent), ctx, step_times=times,
                )
                if states is None:
                    return None
            elif model == "cr3bp":
                system = cr3bp_system(system_name)
                raw = propagate(
                    initial_vector.tolist(), packed_widths, ends,
                    system.distance_km, system.mu, system.mean_motion_rad_s,
                )
            else:
                raw = propagate(initial_vector.tolist(), packed_widths, ends, mu, j2)
        except (ValueError, ArithmeticError, RuntimeError):
            # A future numerical failure must not surface before an earlier
            # termination boundary. The ordinary current step remains owner.
            return None
        if model not in {"force_plan", "adaptive_force_plan"}:
            states = np.frombuffer(raw, dtype="<f8").copy().reshape(len(ends) + 1, 6)
        self.preparation_count += 1
        return _PreparedHistory(
            definition, intervals, truth_times, states, adaptive_infos=adaptive_infos,
            adaptive_method=("dopri5" if agent.dynamics.orbit_propagator.integrator == "dopri5" else "rkf78")
            if adaptive_infos is not None else None,
            step_times=times if adaptive_infos is not None else None,
            step_widths=widths if adaptive_infos is not None else None,
            sample_ends=ends if adaptive_infos is not None else None,
        )


    def _schedule(
        self, definition: tuple[Any, ...], initial: StateTruth, t_s: float, t_next: float,
    ) -> _SampledSchedule | None:
        sim_substep, orbit_substep, _duration = definition[5:8]
        outer_intervals = self._outer_intervals
        intervals = outer_intervals(definition, t_s, t_next)
        if not intervals:
            return None
        # Custom providers may reuse mutable interval rows. Keep them out
        # of the cache key and preserve their original return objects.
        if (
            type(outer_intervals) is not MethodType
            or outer_intervals.__func__ is not PassiveHistoryCache._original_outer_intervals
        ):
            return self._split_schedule(initial, intervals, sim_substep, orbit_substep)
        # Serial objects on one owner timeline often have identical splits.
        # Re-evaluate the outer grid (including overrides) and retain just
        # one private, bounded split. Never share the mutable result lists.
        agents = getattr(self.engine, "agents", None)
        if (
            type(agents) is not dict or len(agents) < 2
            or type(initial) is not StateTruth or type(initial.t_s) is not float or not math.isfinite(initial.t_s)
            or type(sim_substep) is not float
            or (orbit_substep is not None and type(orbit_substep) is not float)
            or type(self.max_steps) is not int or self.max_steps > 4096 or len(intervals) > 256
            or _trajectory_only_interval_widths is not _ORIGINAL_TRAJECTORY_ONLY_INTERVAL_WIDTHS
            or _orbit_substep_schedule is not _ORIGINAL_ORBIT_SUBSTEP_SCHEDULE
            or OrbitalAttitudeDynamics._effective_substep is not _ORIGINAL_EFFECTIVE_SUBSTEP
            or OrbitalAttitudeDynamics._substep_sequence is not _ORIGINAL_SUBSTEP_SEQUENCE
        ):
            return self._split_schedule(initial, intervals, sim_substep, orbit_substep)
        key = (tuple(intervals), initial.t_s.hex(), sim_substep, orbit_substep, self.max_steps)
        prior = self._last_schedule
        if prior is None or prior[0] != key:
            schedule = self._split_schedule(initial, intervals, sim_substep, orbit_substep)
            if schedule is None:
                return None
            self._last_schedule = (key, schedule)
        else:
            schedule = prior[1]
        return _SampledSchedule(
            schedule.widths.copy(), schedule.times.copy(), schedule.ends.copy(),
            intervals[:len(schedule.ends)], schedule.truth_times.copy(),
        )

    def _split_schedule(
        self, initial: StateTruth, intervals: list[tuple[float, float]],
        sim_substep: float, orbit_substep: float | None,
    ) -> _SampledSchedule | None:
        widths: list[float] = []
        times: list[float] = []
        ends: list[int] = []
        truth_times = [float(initial.t_s)]
        truth_clock = float(initial.t_s)
        for start, stop in intervals:
            interval_widths: list[float] = []
            interval_times: list[float] = []
            next_truth_clock = truth_clock
            for h in _trajectory_only_interval_widths(start, stop, sim_substep):
                inner_h = OrbitalAttitudeDynamics._effective_substep(orbit_substep, h)
                # Bound before asking the helper for a list.  A pathological
                # orbit_substep can otherwise allocate millions of widths
                # before the bounded-history guard gets a chance to reject it.
                if len(widths) + len(interval_widths) + int(h / inner_h) + 1 > self.max_steps:
                    return _SampledSchedule(
                        widths, times, ends, intervals[:len(ends)], truth_times,
                    ) if ends else None
                inner_widths = OrbitalAttitudeDynamics._substep_sequence(h, inner_h)
                if len(widths) + len(interval_widths) + len(inner_widths) > self.max_steps:
                    return _SampledSchedule(
                        widths, times, ends, intervals[:len(ends)], truth_times,
                    ) if ends else None
                for local_clock, inner_width in _orbit_substep_schedule(next_truth_clock, h, inner_widths):
                    interval_times.append(local_clock)
                    interval_widths.append(inner_width)
                next_truth_clock += h
            widths.extend(interval_widths)
            times.extend(interval_times)
            ends.append(len(widths))
            truth_clock = next_truth_clock
            truth_times.append(truth_clock)
        return _SampledSchedule(widths, times, ends, intervals, truth_times)

    def _outer_intervals(
        self, definition: tuple[Any, ...], t_s: float, t_next: float,
    ) -> list[tuple[float, float]]:
        """Build the same future owner intervals as ``_SingleRunEngine``.

        A regular owner step follows the preplanned ``dt`` grid. Explicit
        cadence overrides (and event-split boundaries) follow the cumulative
        clock instead. Keeping that distinction here is required because a
        nominal ``t + dt`` and ``(step + 1) * dt`` can differ by one ulp.
        """
        duration = float(definition[7])
        dt = float(t_next) - float(t_s)
        if not (np.isfinite(duration) and np.isfinite(dt) and dt > 0.0):
            return []

        engine = self.engine
        configured_dt = float(definition[4])
        global_step = int(getattr(engine, "sample_offset", 0)) + int(
            getattr(engine, "current_index", 0)
        )
        nominal_t = float(global_step * configured_dt)
        nominal_next = min(duration, float((global_step + 1) * configured_dt))
        nominal = float(t_s) == nominal_t and float(t_next) == nominal_next

        intervals: list[tuple[float, float]] = []
        start = float(t_s)
        stop = float(t_next)
        for offset in range(self.max_samples):
            if nominal:
                step = global_step + offset
                start = min(duration, float(step * configured_dt))
                stop = min(duration, float((step + 1) * configured_dt))
            elif offset:
                start = stop
                stop = min(duration, float(start + dt))
            if stop <= start:
                break
            intervals.append((start, stop))
        return intervals

    _original_outer_intervals = _outer_intervals

    def _prepare_ogp(
        self, definition: tuple[Any, ...], initial: StateTruth, t_s: float, t_next: float, provider: Any,
    ) -> _PreparedHistory | None:
        intervals, truth_times = self.ogp_schedule(definition, initial, t_s, t_next)
        try:
            states = provider.canonical_states_at(truth_times)
        except (ValueError, ArithmeticError, RuntimeError):
            # Preserve current-step failure/termination order when an error
            # belongs to a later speculative epoch.
            return None
        self.preparation_count += 1
        return _PreparedHistory(definition, intervals, truth_times, states)

    def ogp_schedule(
        self, definition: tuple[Any, ...], initial: StateTruth, t_s: float, t_next: float,
    ) -> tuple[list[tuple[float, float]], list[float]]:
        """Bound OGP lookahead without advancing the scenario timeline."""
        intervals = self._outer_intervals(definition, t_s, t_next)
        truth_times = [float(initial.t_s)]
        for _start, stop in intervals:
            truth_times.append(stop)
        return intervals, truth_times

    def _matching_entry(
        self, aid: str, definition: tuple[Any, ...], initial: StateTruth, t_s: float, t_next: float,
    ) -> _PreparedHistory | None:
        state = np.concatenate((initial.position_eci_km, initial.velocity_eci_km_s))
        prepared = self.entries.get(aid)
        if prepared is not None and (
            prepared.definition != definition
            or prepared.index >= len(prepared.intervals)
            or prepared.intervals[prepared.index] != (float(t_s), float(t_next))
            or prepared.truth_times[prepared.index] != float(initial.t_s)
            or not _same_history_state(prepared.states[prepared.index], state)
        ):
            prepared = None
            self.entries.pop(aid, None)
        return prepared

    def step(
        self, *, aid: str, agent: Any, initial: StateTruth, t_s: float, t_next: float,
    ) -> StateTruth | None:
        error = self._thread_errors.pop(aid, None)
        if error is not None:
            raise error
        definition = self._definition(agent, initial)
        if definition is None:
            self.entries.pop(aid, None)
            return None
        prepared = self._matching_entry(aid, definition, initial, t_s, t_next)
        if prepared is None:
            started = perf_counter()
            prepared = self._prepare(definition, initial, t_s, t_next, agent)
            self.engine.runtime_profiler.record_stage("passive_history_prepare", perf_counter() - started)
            if prepared is None:
                return None
            self.entries[aid] = prepared
        prepared.index += 1
        self.consumed_samples += 1
        vector = prepared.states[prepared.index]
        if definition[-2] == "ogp":
            provider = self.engine.general_propagation[aid]
            return StateTruth(
                position_eci_km=vector[:3].copy(), velocity_eci_km_s=vector[3:].copy(),
                attitude_quat_bn=provider._attitude_quat(), angular_rate_body_rad_s=provider._angular_rate_body(),
                mass_kg=float(provider.mass_kg), t_s=prepared.truth_times[prepared.index],
            )
        propagator = agent.dynamics.orbit_propagator
        propagator.last_numeric_path = "rust_native_passive_history"
        if prepared.adaptive_infos is not None:
            assert prepared.sample_ends is not None and prepared.step_times is not None
            assert prepared.step_widths is not None
            first = 0 if prepared.index == 1 else prepared.sample_ends[prepared.index - 2]
            last = prepared.sample_ends[prepared.index - 1]
            # Only the final row sets the public last-step diagnostics and
            # next-step hint. Fold earlier rows together for long samples,
            # keeping the ordinary scalar path for the final row.
            if last - first >= 16:
                assert prepared.adaptive_method is not None
                block = _adaptive_block_info(prepared.adaptive_method, prepared.adaptive_infos[first:last - 1])
                if block is not None:
                    previous = propagator.adaptive_step_info
                    propagator.adaptive_step_info = (
                        block if previous is None else combine_adaptive_step_info(
                            prepared.adaptive_method, [previous, block],
                        )
                    )
                    first = last - 1
            for step_index in range(first, last):
                row = prepared.adaptive_infos[step_index]
                assert prepared.adaptive_method is not None
                info = AdaptiveStepInfo(
                    method=prepared.adaptive_method, accepted_steps=int(row[0]), rejected_steps=int(row[1]),
                    attempted_steps=int(row[2]), min_step_s=_optional_adaptive_float(row[3]),
                    max_step_s=_optional_adaptive_float(row[4]), final_step_s=_optional_adaptive_float(row[5]),
                    suggested_next_step_s=_optional_adaptive_float(row[6]), max_error_ratio=float(row[7]),
                )
                propagator._rkf78_h_next = info.suggested_next_step_s
                propagator._rkf78_last_t_s = (
                    prepared.step_times[step_index] + prepared.step_widths[step_index]
                )
                propagator.last_adaptive_step_info = info
                previous = propagator.adaptive_step_info
                propagator.adaptive_step_info = combine_adaptive_step_info(
                    prepared.adaptive_method, [info] if previous is None else [previous, info],
                )
        if definition[-2] == "cr3bp":
            propagator = agent.dynamics.orbit_propagator
            propagator.last_adaptive_step_info = None
            if propagator._rkf78_last_t_s is None or float(initial.t_s) < float(propagator._rkf78_last_t_s) - 1e-12:
                propagator._rkf78_h_next = None
        return StateTruth(
            position_eci_km=vector[:3].copy(), velocity_eci_km_s=vector[3:].copy(),
            attitude_quat_bn=initial.attitude_quat_bn.copy(),
            angular_rate_body_rad_s=initial.angular_rate_body_rad_s.copy(),
            mass_kg=max(0.0, float(initial.mass_kg)),
            t_s=prepared.truth_times[prepared.index],
        )
