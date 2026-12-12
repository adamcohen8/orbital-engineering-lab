"""Deterministic thermal operating limits and resource-load controls.

The resource integrator owns physical state.  This module owns the small
state machine used to decide whether a named electrical load is available at
the beginning of a resource interval.  Controls are deliberately explicit
and bounded.  They do not infer a controller from a temperature trace.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from operator import itemgetter
from typing import Any, Mapping

from sim.spacecraft_resources.fields import _mapping

CONTROL_PREFIX = "resource_control."
LOAD_PREFIX = "resource_load."
HEATER_PREFIX = "resource_control.heater."

_RESPONSES = frozenset(("monitor", "throttle", "suspend"))
_SCHEDULE_TIME = itemgetter(0)
_MIN_TICK_S = 1.0e-6
_MAX_TICK_S = 1.0e9
_MAX_TICK_BOUNDARIES = 1_000_000


class ResourceControlError(ValueError):
    """Raised when a controlled-resource specification is malformed."""


def _clock_tolerance(*values: float) -> float:
    """Return a small absolute tolerance appropriate for simulation clocks."""
    scale = max(1.0, *(abs(float(value)) for value in values))
    return max(1.0e-12, 8.0 * math.ulp(scale))


def _key(identifier: str, field: str) -> str:
    return f"{CONTROL_PREFIX}{identifier}.{field}"


def _load_key(identifier: str, field: str) -> str:
    return f"{LOAD_PREFIX}{identifier}.{field}"


def _finite(value: Any, path: str, *, low: float = 0.0, high: float | None = None,
            positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResourceControlError(f"{path} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or value < low or (positive and value <= low) or (high is not None and value > high):
        raise ResourceControlError(f"{path} outside allowed range")
    return value


@dataclass(frozen=True)
class ThermalControl:
    node_id: str
    maximum_temperature_k: float
    restart_temperature_k: float
    response: str
    throttle_fraction: float
    tick_s: float
    heater_load_w: float
    heater_node_id: str
    heater_on_below_k: float | None


@dataclass(frozen=True)
class ControlledLoad:
    identifier: str
    baseline_load_w: float
    schedule: tuple[tuple[float, float], ...]
    heat_fraction: float
    priority: int
    heat_node_id: str
    thermal_control: ThermalControl | None

    def nominal_load_w(self, time_s: float) -> float:
        if not self.schedule:
            return self.baseline_load_w
        index = bisect_right(self.schedule, float(time_s), key=_SCHEDULE_TIME)
        return self.schedule[index - 1][1] if index else self.baseline_load_w


def _validate_schedule(value: Any, path: str) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ResourceControlError(f"{path} must be a list")
    rows: list[tuple[float, float]] = []
    previous = -math.inf
    for index, item in enumerate(value):
        point = _mapping(item, f"{path}[{index}]", {"time_s", "load_w"})
        time_s = _finite(point.get("time_s"), f"{path}[{index}].time_s")
        load_w = _finite(point.get("load_w"), f"{path}[{index}].load_w")
        if time_s <= previous:
            raise ResourceControlError(f"{path}[{index}].time_s must increase strictly")
        previous = time_s
        rows.append((time_s, load_w))
    return tuple(rows)


def _validate_control(raw: Any, path: str, *, node_ids: set[str], scalar_thermal: bool) -> ThermalControl:
    control = _mapping(
        raw,
        path,
        {
            "node_id", "maximum_temperature_k", "max_temperature_k", "restart_temperature_k",
            "response", "throttle_fraction", "tick_s", "heater_load_w", "heater_node_id",
            "heater_on_below_k",
        },
    )
    node = "__scalar__" if scalar_thermal else control.get("node_id")
    if not isinstance(node, str) or not node:
        raise ResourceControlError(f"{path}.node_id is required for a network thermal model")
    if not scalar_thermal and node not in node_ids:
        raise ResourceControlError(f"{path}.node_id must reference a declared thermal node")
    maximum = control.get("maximum_temperature_k", control.get("max_temperature_k"))
    maximum = _finite(maximum, f"{path}.maximum_temperature_k", positive=True)
    restart = _finite(control.get("restart_temperature_k", maximum), f"{path}.restart_temperature_k", positive=True)
    if restart > maximum:
        raise ResourceControlError(f"{path}.restart_temperature_k must not exceed maximum_temperature_k")
    response = control.get("response", "monitor")
    if response not in _RESPONSES:
        raise ResourceControlError(f"{path}.response must be one of {sorted(_RESPONSES)}")
    throttle = _finite(control.get("throttle_fraction", 0.5), f"{path}.throttle_fraction", high=1.0)
    if response == "throttle" and throttle >= 1.0:
        raise ResourceControlError(f"{path}.throttle_fraction must be below 1 for throttle response")
    tick = _finite(
        control.get("tick_s", 1.0), f"{path}.tick_s",
        low=_MIN_TICK_S, high=_MAX_TICK_S, positive=True,
    )
    heater = _finite(control.get("heater_load_w", 0.0), f"{path}.heater_load_w")
    heater_node = "__scalar__" if scalar_thermal else control.get("heater_node_id", node)
    if not isinstance(heater_node, str) or not heater_node:
        raise ResourceControlError(f"{path}.heater_node_id must be a non-empty string")
    if not scalar_thermal and heater_node not in node_ids:
        raise ResourceControlError(f"{path}.heater_node_id must reference a declared thermal node")
    heater_below = control.get("heater_on_below_k")
    if heater and heater_below is None:
        raise ResourceControlError(f"{path}.heater_on_below_k is required when heater_load_w is positive")
    if heater_below is not None:
        heater_below = _finite(heater_below, f"{path}.heater_on_below_k", positive=True)
    return ThermalControl(
        node_id=node,
        maximum_temperature_k=maximum,
        restart_temperature_k=restart,
        response=response,
        throttle_fraction=throttle,
        tick_s=tick,
        heater_load_w=heater,
        heater_node_id=heater_node,
        heater_on_below_k=heater_below,
    )


def validate_controlled_loads(
    power: dict,
    path: str,
    *,
    thermal: Mapping[str, Any] | None = None,
) -> tuple[dict, ...]:
    """Normalize and validate ``power.controlled_loads``.

    ``power.loads`` is accepted as a readable alias.  The normalized value is
    always retained under ``controlled_loads``.  A list is intentionally
    required so the order, priority tie-break and evidence identity are
    deterministic.
    """
    supplied = power.get("controlled_loads")
    alias = power.get("loads")
    if supplied is not None and alias is not None:
        raise ResourceControlError(f"{path}: controlled_loads and loads cannot both be supplied")
    supplied = supplied if supplied is not None else alias
    if supplied is None:
        power.pop("controlled_loads", None)
        power.pop("loads", None)
        return ()
    if not isinstance(supplied, list) or not supplied:
        raise ResourceControlError(f"{path}.controlled_loads must be a nonempty list")
    network = thermal.get("network") if isinstance(thermal, Mapping) else None
    node_ids = {str(item["id"]) for item in (network or {}).get("nodes", []) if isinstance(item, Mapping) and "id" in item}
    scalar_thermal = bool(thermal and thermal.get("enabled") and network is None)
    normalized: list[dict] = []
    identifiers: set[str] = set()
    for index, item in enumerate(supplied):
        item_path = f"{path}.controlled_loads[{index}]"
        raw = _mapping(
            item,
            item_path,
            {"id", "baseline_load_w", "load_schedule", "schedule", "heat_fraction", "priority", "heat_node_id", "thermal_control"},
        )
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for ch in identifier):
            raise ResourceControlError(f"{item_path}.id must be unique and identifier-safe")
        identifiers.add(identifier)
        baseline = _finite(raw.get("baseline_load_w", 0.0), f"{item_path}.baseline_load_w")
        schedule = _validate_schedule(raw.get("load_schedule", raw.get("schedule")), f"{item_path}.load_schedule")
        heat_fraction = _finite(raw.get("heat_fraction", 1.0), f"{item_path}.heat_fraction", high=1.0)
        priority_raw = raw.get("priority", 0)
        if isinstance(priority_raw, bool) or not isinstance(priority_raw, int):
            raise ResourceControlError(f"{item_path}.priority must be an integer")
        heat_node = "__scalar__" if scalar_thermal else raw.get("heat_node_id")
        if not scalar_thermal and heat_node is None:
            heat_node = str((network or {}).get("load_node", ""))
        if not isinstance(heat_node, str) or not heat_node:
            raise ResourceControlError(f"{item_path}.heat_node_id must reference a declared thermal node")
        if not scalar_thermal and heat_node not in node_ids:
            raise ResourceControlError(f"{item_path}.heat_node_id must reference a declared thermal node")
        control = None
        if raw.get("thermal_control") is not None:
            control = _validate_control(
                raw["thermal_control"], f"{item_path}.thermal_control", node_ids=node_ids, scalar_thermal=scalar_thermal,
            )
        normalized_item: dict[str, Any] = {
            "id": identifier,
            "baseline_load_w": baseline,
            "load_schedule": [{"time_s": t, "load_w": load} for t, load in schedule],
            "heat_fraction": heat_fraction,
            "priority": priority_raw,
            "heat_node_id": heat_node,
        }
        if control is not None:
            normalized_item["thermal_control"] = {
                "node_id": control.node_id,
                "maximum_temperature_k": control.maximum_temperature_k,
                "restart_temperature_k": control.restart_temperature_k,
                "response": control.response,
                "throttle_fraction": control.throttle_fraction,
                "tick_s": control.tick_s,
                "heater_load_w": control.heater_load_w,
                "heater_node_id": control.heater_node_id,
                "heater_on_below_k": control.heater_on_below_k,
            }
        normalized.append(normalized_item)
    power["controlled_loads"] = normalized
    power.pop("loads", None)
    return tuple(normalized)


def parse_controlled_loads(rows: tuple[dict, ...] | list[dict]) -> tuple[ControlledLoad, ...]:
    """Parse already-normalized rows into immutable runtime values."""
    parsed: list[ControlledLoad] = []
    for row in rows:
        schedule = tuple((float(x["time_s"]), float(x["load_w"])) for x in row.get("load_schedule", ()))
        control_row = row.get("thermal_control")
        control = None if control_row is None else ThermalControl(
            node_id=str(control_row["node_id"]),
            maximum_temperature_k=float(control_row["maximum_temperature_k"]),
            restart_temperature_k=float(control_row["restart_temperature_k"]),
            response=str(control_row["response"]),
            throttle_fraction=float(control_row.get("throttle_fraction", 0.5)),
            tick_s=float(control_row["tick_s"]),
            heater_load_w=float(control_row.get("heater_load_w", 0.0)),
            heater_node_id=str(control_row.get("heater_node_id", control_row["node_id"])),
            heater_on_below_k=None if control_row.get("heater_on_below_k") is None else float(control_row["heater_on_below_k"]),
        )
        parsed.append(ControlledLoad(
            identifier=str(row["id"]), baseline_load_w=float(row["baseline_load_w"]), schedule=schedule,
            heat_fraction=float(row["heat_fraction"]), priority=int(row["priority"]),
            heat_node_id=str(row.get("heat_node_id", "__scalar__")), thermal_control=control,
        ))
    return tuple(parsed)


class ResourceControlSet:
    """State-machine operations used by :class:`SpacecraftResources`."""

    def __init__(self, rows: tuple[dict, ...] | list[dict]):
        self.loads = parse_controlled_loads(rows)
        self._schedule_times = tuple(sorted({t for load in self.loads for t, _ in load.schedule}))
        self.tick_s = min((load.thermal_control.tick_s for load in self.loads if load.thermal_control), default=math.inf)

    @property
    def enabled(self) -> bool:
        return bool(self.loads)

    @property
    def has_thermal_controls(self) -> bool:
        return any(load.thermal_control is not None for load in self.loads)

    @property
    def schedule_times(self) -> tuple[float, ...]:
        return self._schedule_times

    def tick_boundaries(
        self,
        start_s: float,
        end_s: float,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> tuple[float, ...]:
        if not math.isfinite(float(start_s)) or not math.isfinite(float(end_s)):
            raise ResourceControlError("control boundary interval must be finite")
        first = bisect_right(self._schedule_times, start_s)
        last = bisect_left(self._schedule_times, end_s)
        boundaries = set(self._schedule_times[first:last])
        clocks: set[tuple[float, float]] = set()
        for load in self.loads:
            control = load.thermal_control
            if control is None:
                continue
            tick = control.tick_s
            prefix = f"{CONTROL_PREFIX}{load.identifier}."
            initialized = bool(state and state.get(prefix + "controller_initialized", 0.0))
            first_tick = float(state.get(prefix + "next_tick_s", start_s + tick)) if initialized else start_s + tick
            if not math.isfinite(first_tick):
                raise ResourceControlError(f"control clock for {load.identifier!r} is not finite")
            tolerance = _clock_tolerance(start_s, end_s, first_tick, tick)
            if first_tick <= start_s + tolerance:
                missed = start_s - first_tick
                if missed > tolerance:
                    first_tick += (math.floor(missed / tick + tolerance / tick) + 1) * tick
                else:
                    first_tick = start_s + tick
            clocks.add((tick, first_tick))
        for tick, first_tick in sorted(clocks):
            # Work from the saved/accepted next tick rather than assuming
            # every controller is phase-locked to absolute t=0.  This matters
            # for deployment-time initialization and checkpoint continuation.
            end_ratio = (end_s - first_tick) / tick
            tolerance = _clock_tolerance(start_s, end_s, first_tick, tick)
            count = max(0, math.ceil(end_ratio - tolerance / tick)) if first_tick < end_s else 0
            if count > _MAX_TICK_BOUNDARIES:
                raise ResourceControlError(
                    f"control tick {tick:g} would create {count} interval boundaries; "
                    "increase tick_s or shorten the resource interval"
                )
            # This clock is monotone. Only its last accepted tick and the
            # two nearest pre-existing boundaries can coincide with a new
            # tick. Preserve precedence of schedules and earlier clocks.
            existing = sorted(boundaries)
            previous = -math.inf
            for index in range(count):
                boundary = float(first_tick + index * tick)
                if start_s < boundary < end_s:
                    if boundary - previous <= tolerance:
                        continue
                    point = bisect_left(existing, boundary)
                    if point and boundary - existing[point - 1] <= tolerance:
                        continue
                    if point < len(existing) and existing[point] - boundary <= tolerance:
                        continue
                    boundaries.add(boundary)
                    previous = boundary
        return tuple(sorted(boundaries))

    def initial_state(self, time_s: float = 0.0) -> dict[str, float]:
        state: dict[str, float] = {}
        for load in self.loads:
            control = load.thermal_control
            if control is not None:
                prefix = f"{CONTROL_PREFIX}{load.identifier}."
                state[prefix + "active_fraction"] = 1.0
                state[prefix + "tripped"] = 0.0
                state[prefix + "last_event_code"] = 0.0
                state[prefix + "last_event_time_s"] = float(time_s)
                state[prefix + "trip_count"] = 0.0
                state[prefix + "restart_count"] = 0.0
                state[prefix + "peak_temperature_k"] = 0.0
                state[prefix + "peak_time_s"] = float(time_s)
                state[prefix + "controller_initialized"] = 0.0
                state[prefix + "next_tick_s"] = float(time_s)
                state[prefix + "pending_trip"] = 0.0
                state[prefix + "pending_restart"] = 0.0
                state[prefix + "pending_event_time_s"] = float(time_s)
            prefix = f"{LOAD_PREFIX}{load.identifier}."
            for field in ("requested_energy_j", "enabled_energy_j", "served_energy_j", "unmet_energy_j", "withheld_energy_j", "heater_requested_energy_j", "heater_served_energy_j"):
                state[prefix + field] = 0.0
        return state

    @staticmethod
    def _temperature(state: Mapping[str, Any], node_id: str, scalar_temperature: float | None = None) -> float | None:
        if node_id == "__scalar__":
            return None if scalar_temperature is None else float(scalar_temperature)
        value = state.get(f"thermal_node.{node_id}.temperature_k")
        return None if value is None else float(value)

    def prepare(self, state: Mapping[str, Any], time_s: float, *, scalar_temperature: float | None = None) -> dict[str, Any]:
        """Apply a policy at its controller clock boundary.

        Resource integration may use a smaller physical step than a control
        policy's tick.  Such steps update observables and crossing brackets,
        while this method changes the active fraction only at the declared
        controller clock (or once for an initially hot component).
        """
        result = dict(state)
        events = [dict(item) for item in result.get("resource_events", ()) if isinstance(item, Mapping)]
        for load in self.loads:
            control = load.thermal_control
            if control is None:
                continue
            prefix = f"{CONTROL_PREFIX}{load.identifier}."
            temperature = self._temperature(result, control.node_id, scalar_temperature)
            if temperature is None:
                continue
            previous_peak = float(result.get(prefix + "peak_temperature_k", 0.0))
            if temperature > previous_peak:
                result[prefix + "peak_temperature_k"] = temperature
                result[prefix + "peak_time_s"] = float(time_s)
            initialized = bool(result.get(prefix + "controller_initialized", 0.0))
            next_tick = float(result.get(prefix + "next_tick_s", time_s))
            if not initialized:
                result[prefix + "controller_initialized"] = 1.0
                next_tick = float(time_s + control.tick_s)
                result[prefix + "next_tick_s"] = next_tick
                if temperature >= control.maximum_temperature_k:
                    self._apply_trip(result, load, time_s, events, reason="initial_temperature")
                continue
            clock_tolerance = _clock_tolerance(time_s, next_tick, control.tick_s)
            if time_s < next_tick - clock_tolerance:
                continue
            # Advance this policy clock without using a potentially enormous
            # loop when a caller resumes far beyond the saved state.
            elapsed_ticks = max(
                1,
                math.floor((time_s - next_tick) / control.tick_s + clock_tolerance / control.tick_s) + 1,
            )
            if elapsed_ticks > _MAX_TICK_BOUNDARIES:
                raise ResourceControlError(
                    f"control clock for {load.identifier!r} missed {elapsed_ticks} ticks; "
                    "shorten the resumed interval"
                )
            result[prefix + "next_tick_s"] = next_tick + elapsed_ticks * control.tick_s
            tripped = bool(result.get(prefix + "tripped", 0.0))
            pending_trip = bool(result.get(prefix + "pending_trip", 0.0))
            pending_restart = bool(result.get(prefix + "pending_restart", 0.0))
            if (pending_restart or tripped) and temperature <= control.restart_temperature_k:
                result[prefix + "tripped"] = 0.0
                result[prefix + "active_fraction"] = 1.0
                result[prefix + "last_event_code"] = 2.0
                result[prefix + "last_event_time_s"] = float(time_s)
                result[prefix + "restart_count"] = float(result.get(prefix + "restart_count", 0.0)) + 1.0
                result[prefix + "pending_restart"] = 0.0
                self._append_event(
                    events, load, time_s, "thermal_restart", "restarted", temperature,
                    detail={"threshold_time_s": result.get(prefix + "pending_event_time_s", time_s)},
                )
            elif (pending_trip or not tripped) and temperature >= control.maximum_temperature_k:
                self._apply_trip(result, load, time_s, events, reason="controller_tick")
                result[prefix + "pending_trip"] = 0.0
            elif pending_trip and temperature < control.maximum_temperature_k:
                # The excursion was real and remains in the event log, but a
                # short excursion that clears before the controller clock does
                # not trigger a protective action.
                result[prefix + "pending_trip"] = 0.0
            if pending_restart and temperature > control.restart_temperature_k:
                result[prefix + "pending_restart"] = 0.0
        if self.enabled:
            result["resource_events"] = events
        return result

    def requests(self, time_s: float, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        requests: list[dict[str, Any]] = []
        for load in self.loads:
            nominal = load.nominal_load_w(time_s)
            active = float(state.get(_key(load.identifier, "active_fraction"), 1.0))
            requests.append({
                "id": load.identifier,
                "nominal_w": nominal,
                "requested_w": nominal * active,
                "withheld_w": max(0.0, nominal - nominal * active),
                "priority": load.priority,
                "heat_fraction": load.heat_fraction,
                "heat_node_id": load.heat_node_id,
                "thermal_control": load.thermal_control,
            })
        return requests

    def heaters(self, time_s: float, state: Mapping[str, Any], *, scalar_temperature: float | None = None) -> list[dict[str, Any]]:
        heaters: list[dict[str, Any]] = []
        for load in self.loads:
            control = load.thermal_control
            if control is None or control.heater_load_w <= 0.0 or control.heater_on_below_k is None:
                continue
            temperature = self._temperature(state, control.node_id, scalar_temperature)
            active = temperature is not None and temperature < control.heater_on_below_k
            # A prior interval's rates survive state copies. Commit a zero
            # request after shutoff so the thermal network sees zero heat.
            if active or f"{HEATER_PREFIX}{load.identifier}.heat_w" in state:
                heaters.append({
                    "id": load.identifier,
                    "requested_w": control.heater_load_w if active else 0.0,
                    "priority": load.priority,
                    "node_id": control.heater_node_id,
                    "heat_fraction": 1.0,
                })
        return heaters

    def observe(
        self,
        result: dict[str, Any],
        old: Mapping[str, Any],
        start_s: float,
        end_s: float,
        *,
        scalar_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Record threshold crossings and arm the next interval's response."""
        result = dict(result)
        events = [dict(item) for item in result.get("resource_events", ()) if isinstance(item, Mapping)]
        for load in self.loads:
            control = load.thermal_control
            if control is None:
                continue
            prefix = f"{CONTROL_PREFIX}{load.identifier}."
            temperature = self._temperature(result, control.node_id, scalar_temperature)
            previous = self._temperature(
                old,
                control.node_id,
                None if control.node_id != "__scalar__" else old.get("temperature_k"),
            )
            if temperature is None:
                continue
            peak = max(float(result.get(prefix + "peak_temperature_k", 0.0)), temperature)
            result[prefix + "peak_temperature_k"] = peak
            if temperature >= float(result.get(prefix + "peak_temperature_k", 0.0)):
                result[prefix + "peak_time_s"] = float(end_s)
            tripped = bool(old.get(prefix + "tripped", 0.0))
            if not tripped and previous is not None and previous < control.maximum_temperature_k <= temperature:
                fraction = (control.maximum_temperature_k - previous) / max(temperature - previous, 1e-15)
                crossing_time = float(start_s + (end_s - start_s) * min(1.0, max(0.0, fraction)))
                result[prefix + "pending_trip"] = 1.0
                result[prefix + "pending_event_time_s"] = crossing_time
                result[prefix + "crossing_time_s"] = crossing_time
                self._append_event(
                    events, load, crossing_time, "thermal_excursion", "observed", control.maximum_temperature_k,
                    detail={"action_time_s": result.get(prefix + "next_tick_s", end_s)},
                )
            elif tripped and previous is not None and previous > control.restart_temperature_k >= temperature:
                fraction = (previous - control.restart_temperature_k) / max(previous - temperature, 1e-15)
                crossing_time = float(start_s + (end_s - start_s) * min(1.0, max(0.0, fraction)))
                result[prefix + "pending_restart"] = 1.0
                result[prefix + "pending_event_time_s"] = crossing_time
                result[prefix + "crossing_time_s"] = crossing_time
        if self.enabled:
            result["resource_events"] = events
        return result

    @staticmethod
    def _append_event(events, load, time_s, kind, status, value, *, detail=None):
        sequence = len(events)
        events.append({
            "time_s": float(time_s),
            "event_id": f"{load.identifier}-{kind}-{sequence}",
            "kind": kind,
            "status": status,
            "reason": "thermal_operating_limit",
            "component_id": load.thermal_control.node_id if load.thermal_control else load.identifier,
            "load_id": load.identifier,
            "value": float(value),
            "units": "K",
            "detail_json": detail or {},
        })

    def _apply_trip(self, result, load, time_s, events, *, reason):
        control = load.thermal_control
        prefix = f"{CONTROL_PREFIX}{load.identifier}."
        result[prefix + "tripped"] = 1.0
        result[prefix + "active_fraction"] = 1.0 if control.response == "monitor" else (
            control.throttle_fraction if control.response == "throttle" else 0.0
        )
        result[prefix + "last_event_code"] = 1.0
        result[prefix + "last_event_time_s"] = float(time_s)
        result[prefix + "trip_count"] = float(result.get(prefix + "trip_count", 0.0)) + 1.0
        threshold_time = float(result.get(prefix + "pending_event_time_s", time_s))
        for event in reversed(events):
            if (
                event.get("load_id") == load.identifier
                and event.get("kind") == "thermal_excursion"
                and math.isclose(float(event.get("time_s", -math.inf)), threshold_time, rel_tol=0.0, abs_tol=1e-12)
            ):
                event.update(
                    time_s=float(time_s),
                    event_id=(
                        f"{load.identifier}-trip-{float(time_s):g}"
                        if not any(
                            item is not event
                            and item.get("event_id") == f"{load.identifier}-trip-{float(time_s):g}"
                            for item in events
                        )
                        else f"{load.identifier}-trip-{float(time_s):.17g}-{len(events)}"
                    ),
                    kind="thermal_limit",
                    status="monitored" if control.response == "monitor" else control.response,
                    detail_json={"reason": reason, "threshold_time_s": threshold_time, "action_time_s": float(time_s)},
                )
                break
        else:
            self._append_event(
                events, load, time_s, "thermal_limit", "monitored" if control.response == "monitor" else control.response,
                control.maximum_temperature_k,
                detail={"reason": reason, "threshold_time_s": threshold_time, "action_time_s": float(time_s)},
            )

    def record_loads(self, result: dict[str, Any], old: Mapping[str, Any], h: float, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            identifier = str(row["id"])
            prefix = f"{LOAD_PREFIX}{identifier}."
            requested = float(row.get("nominal_w", 0.0))
            enabled = float(row.get("requested_w", 0.0))
            served = float(row.get("served_w", 0.0))
            unmet = max(0.0, enabled - served)
            withheld = max(0.0, requested - enabled)
            result[prefix + "nominal_load_w"] = requested
            result[prefix + "load_demand_w"] = enabled
            result[prefix + "load_served_w"] = served
            result[prefix + "unmet_load_w"] = unmet
            result[prefix + "withheld_load_w"] = withheld
            heat_w = served * float(row.get("heat_fraction", 1.0))
            result[prefix + "heat_w"] = heat_w
            result[prefix + "requested_energy_j"] = float(old.get(prefix + "requested_energy_j", 0.0)) + requested * h
            result[prefix + "enabled_energy_j"] = float(old.get(prefix + "enabled_energy_j", 0.0)) + enabled * h
            result[prefix + "served_energy_j"] = float(old.get(prefix + "served_energy_j", 0.0)) + served * h
            result[prefix + "unmet_energy_j"] = float(old.get(prefix + "unmet_energy_j", 0.0)) + unmet * h
            result[prefix + "withheld_energy_j"] = float(old.get(prefix + "withheld_energy_j", 0.0)) + withheld * h


__all__ = [
    "CONTROL_PREFIX", "HEATER_PREFIX", "LOAD_PREFIX", "ControlledLoad", "ResourceControlError",
    "ResourceControlSet", "ThermalControl", "parse_controlled_loads", "validate_controlled_loads",
]
