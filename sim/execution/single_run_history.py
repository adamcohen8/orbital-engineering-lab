"""Allocation growth and compaction for single-run history arrays."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from sim.resource_limits import HistoryMemoryEstimate, enforce_history_memory_budget

if TYPE_CHECKING:
    from sim.single_run import _SingleRunEngine


class SingleRunHistoryStore:
    """Own history resizing and retention while the engine owns lifecycle state."""

    def __init__(self, engine: _SingleRunEngine) -> None:
        self.engine = engine
        # Ledger identity, committed length and the corresponding dedup keys.
        # Entries are valid only while the owner appends detached records.
        self.resource_keys: dict[str, tuple[list, int, set[tuple]]] = {}

    def ensure_belief_width(self, aid: str, width: int) -> None:
        engine = self.engine
        hist = engine.belief_hist[aid]
        if hist.shape[1] >= int(width):
            return
        extra_columns = int(width) - int(hist.shape[1])
        extra_array_bytes = int(engine.n * extra_columns * np.dtype(float).itemsize)
        next_estimate = HistoryMemoryEstimate(
            samples=engine.history_memory_estimate.samples,
            active_objects=engine.history_memory_estimate.active_objects,
            knowledge_pairs=engine.history_memory_estimate.knowledge_pairs,
            array_bytes=engine.history_memory_estimate.array_bytes + extra_array_bytes,
            estimated_peak_bytes=engine.history_memory_estimate.estimated_peak_bytes + (2 * extra_array_bytes),
            limit_bytes=engine.history_memory_estimate.limit_bytes,
        )
        enforce_history_memory_budget(next_estimate)
        expanded = np.full((engine.n, int(width)), np.nan)
        if hist.shape[1] > 0:
            expanded[:, : hist.shape[1]] = hist
        engine.belief_hist[aid] = expanded
        engine.history_memory_estimate = next_estimate

    @staticmethod
    def grow_axis0(arr: np.ndarray | None, rows: int, *, fill: float = np.nan) -> np.ndarray | None:
        if arr is None:
            return None
        if arr.shape[0] >= int(rows):
            return arr
        shape = (int(rows), *arr.shape[1:])
        expanded = np.full(shape, fill, dtype=arr.dtype)
        expanded[: arr.shape[0], ...] = arr
        return expanded

    @staticmethod
    def compact_axis0_latest(
        arr: np.ndarray | None,
        *,
        start: int,
        count: int,
        fill: float = np.nan,
    ) -> np.ndarray | None:
        if arr is None:
            return None
        start_i = int(start)
        count_i = int(count)
        # Dynamic history always retains a valid, non-empty prefix shorter
        # than the allocated axis.  In that hot path, only the discarded
        # suffix needs filling; clearing the whole array first writes the
        # retained rows twice.  Keep the original sequence as a fallback for
        # unusual slices so its validation and error behavior remain intact.
        # Keep the shortcut to the engine's contiguous native-float64 history
        # arrays with the ordinary NaN/float fill.  Integer/structured,
        # read-only, zero-dimensional, strided, and unusual-fill inputs retain
        # the original all-at-once assignment/error behavior.
        if (
            type(arr) is np.ndarray
            and arr.ndim >= 1
            and arr.flags.c_contiguous
            and arr.flags.writeable
            and arr.dtype == np.dtype(np.float64)
            and type(fill) is float
            and 0 < count_i < arr.shape[0]
            and 0 <= start_i
            and start_i + count_i <= arr.shape[0]
        ):
            # Move toward lower addresses in one contiguous 1-D view.
            # NumPy can assign overlapping 1-D slices directly, whereas a
            # multidimensional assignment can allocate a retained-size copy.
            flat = arr.ravel()
            row_size = arr.size // arr.shape[0]
            first = start_i * row_size
            size = count_i * row_size
            flat[:size] = flat[first : first + size]
            arr[count_i:, ...] = fill
            return arr
        retained = arr[start_i : start_i + count_i, ...].copy()
        arr[...] = fill
        arr[:count_i, ...] = retained
        return arr

    @staticmethod
    def compact_event_history_latest(
        rows: list[dict[str, Any]], *, retained_start_time_s: float
    ) -> list[dict[str, Any]]:
        threshold = float(retained_start_time_s) - 1.0e-9
        retained: list[dict[str, Any]] = []
        for row in rows:
            event_t = (
                row.get(
                    "interval_end_t_s",
                    row.get("interval_end_time_s", row.get("t_s", row.get("time_s"))),
                )
                if isinstance(row, dict)
                else None
            )
            try:
                t_s = float(event_t)
            except (TypeError, ValueError):
                retained.append(row)
                continue
            if t_s >= threshold:
                retained.append(row)
        return retained

    def retire_live_history(self, time_ns: int) -> None:
        """Retire consumed packets each interval, independent of array capacity."""
        engine = self.engine
        if engine.docking_stepper is not None:
            # The event log is a separate absolute cursor used for rejoin.
            del engine.docking_stepper.samples[:-1]
        # Parallel object executors own append-only evidence offsets.
        if engine.object_execution_plan.get("selected_backend") == "serial":
            for agent in engine.agents.values():
                if agent.flight_software_runtime is not None:
                    agent.flight_software_runtime.retire_live_history(time_ns)

    def compact_if_needed(self, *, keep_latest: int | None = None) -> None:
        engine = self.engine
        if engine.history_mode != "dynamic" or engine.current_index < engine.n - 1:
            return
        if engine.n < engine.max_history_samples:
            return
        if keep_latest is None:
            keep_latest = max(1, (int(engine.n) * 3) // 4)
        keep = int(max(1, min(int(keep_latest), engine.current_index + 1)))
        start = int(engine.current_index - keep + 1)
        retained_start_time_s = float(engine.t_s[start])
        if getattr(engine, "ground_segment", None) is not None:
            engine.ground_segment.ground.retain_from(retained_start_time_s)
        for aid, rows in getattr(engine, "resource_hist", {}).items():
            engine.resource_hist[aid] = [row for row in rows if row["time_s"] >= retained_start_time_s]
        # Drop keys and references to discarded prefixes before replacing ledgers.
        self.resource_keys.clear()
        for field, records in getattr(engine, "resource_records", {}).items():
            engine.resource_records[field] = [
                row for row in records if float(row["time_s"]) >= retained_start_time_s - 1.0e-9
            ]
        engine.t_s = self.compact_axis0_latest(engine.t_s, start=start, count=keep)
        engine.target_reference_orbit_hist = self.compact_axis0_latest(
            engine.target_reference_orbit_hist,
            start=start,
            count=keep,
        )
        for name in ("truth_hist", "belief_hist", "thrust_hist", "torque_hist", "desired_attitude_hist", "throttle_hist"):
            histories = getattr(engine, name)
            setattr(
                engine,
                name,
                {aid: self.compact_axis0_latest(hist, start=start, count=keep) for aid, hist in histories.items()},
            )
        engine.rocket_stage_hist = self.compact_axis0_latest(engine.rocket_stage_hist, start=start, count=keep)
        engine.rocket_q_dyn_hist = self.compact_axis0_latest(engine.rocket_q_dyn_hist, start=start, count=keep)
        engine.rocket_mach_hist = self.compact_axis0_latest(engine.rocket_mach_hist, start=start, count=keep)
        engine.rocket_metric_hists = {
            key: self.compact_axis0_latest(hist, start=start, count=keep)
            for key, hist in engine.rocket_metric_hists.items()
        }
        for name in ("reentry_metric_hists", "heating_metric_hists"):
            histories = getattr(engine, name, {})
            setattr(engine, name, {
                aid: {key: self.compact_axis0_latest(hist, start=start, count=keep) for key, hist in metrics.items()}
                for aid, metrics in histories.items()
            })
        engine.knowledge_hist = {
            obs: {tgt: self.compact_axis0_latest(hist, start=start, count=keep) for tgt, hist in by_tgt.items()}
            for obs, by_tgt in engine.knowledge_hist.items()
        }
        engine.knowledge_measurement_hist = {
            obs: {tgt: self.compact_axis0_latest(hist, start=start, count=keep) for tgt, hist in by_tgt.items()}
            for obs, by_tgt in engine.knowledge_measurement_hist.items()
        }
        engine.controller_debug_hist = {
            aid: self.compact_event_history_latest(rows, retained_start_time_s=retained_start_time_s)
            for aid, rows in engine.controller_debug_hist.items()
        }
        engine.bridge_hist = {
            aid: self.compact_event_history_latest(rows, retained_start_time_s=retained_start_time_s)
            for aid, rows in engine.bridge_hist.items()
        }
        engine.command_decision_hist = {
            aid: self.compact_event_history_latest(rows, retained_start_time_s=retained_start_time_s)
            for aid, rows in engine.command_decision_hist.items()
        }
        engine.sample_offset += start
        engine.current_index = keep - 1

    def ensure_sample_capacity(self, sample_index: int) -> None:
        engine = self.engine
        needed = int(sample_index) + 1
        if needed <= engine.n:
            return
        grow_to = max(needed, int(max(engine.n * 2, engine.n + 1)))
        if engine.history_mode == "dynamic":
            grow_to = min(grow_to, engine.max_history_samples)
            if needed > grow_to:
                raise RuntimeError("dynamic history compaction did not free space for the next sample.")
        next_estimate = engine._estimate_history_memory(samples=grow_to)
        # The config estimate cannot see belief columns added during execution.
        allocated_bytes = engine.history_memory_estimate.array_bytes * grow_to // engine.n
        if allocated_bytes > next_estimate.array_bytes:
            extra_bytes = allocated_bytes - next_estimate.array_bytes
            next_estimate = replace(
                next_estimate,
                array_bytes=allocated_bytes,
                estimated_peak_bytes=next_estimate.estimated_peak_bytes + 2 * extra_bytes,
            )
        enforce_history_memory_budget(next_estimate)

        grown = {}
        for name in ("t_s", "target_reference_orbit_hist", "rocket_stage_hist", "rocket_q_dyn_hist", "rocket_mach_hist"):
            grown[name] = self.grow_axis0(getattr(engine, name), grow_to)
        for name in (
            "truth_hist", "belief_hist", "thrust_hist", "torque_hist", "desired_attitude_hist", "throttle_hist",
            "rocket_metric_hists",
        ):
            histories = getattr(engine, name)
            grown[name] = {key: self.grow_axis0(hist, grow_to) for key, hist in histories.items()}
        for name in ("reentry_metric_hists", "heating_metric_hists", "knowledge_hist", "knowledge_measurement_hist"):
            histories = getattr(engine, name)
            grown[name] = {
                object_id: {key: self.grow_axis0(hist, grow_to) for key, hist in by_key.items()}
                for object_id, by_key in histories.items()
            }
        for name, history in grown.items():
            setattr(engine, name, history)
        engine.n = grow_to
        engine.history_memory_estimate = next_estimate
