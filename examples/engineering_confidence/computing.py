"""Evidence extraction for the v1.5.0 orbital-computing fixture.

This module consumes retained OEL result evidence. It does not advance a
solver, infer a battery state from a missing history, or turn a placeholder
zero into an evaluated metric.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from sim import SimulationConfig

CONFIG = Path(__file__).with_name("computing.yaml")
COMPUTE_LOAD_ID = "compute_payload"
COMPUTE_BURST_START_S = 0.0
COMPUTE_BURST_END_S = 600.0


def load_variant_config() -> SimulationConfig:
    """Load the validated development variant without running it."""

    return SimulationConfig.from_yaml(CONFIG, allow_external_config_paths=True)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return _mapping(value)


def _payload(source: Any) -> tuple[Mapping[str, Any], Path | None]:
    """Return a result payload and its output directory when known."""

    if isinstance(source, (str, Path)):
        root = Path(source).expanduser().resolve()
        return {
            "spacecraft_resources": _read_json(root / "spacecraft_resources.json").get("objects", {}),
            "spacecraft_resource_records": _read_json(root / "spacecraft_resource_records.json").get("records", {}),
            "summary": _read_json(root / "master_run_summary.json"),
            "config": _read_json(root / "effective_config.json"),
        }, root
    candidate = getattr(source, "payload", source)
    if isinstance(candidate, Mapping):
        output_dir = getattr(source, "output_dir", None)
        return candidate, Path(output_dir).resolve() if output_dir is not None else None
    return {}, None


def _records(payload: Mapping[str, Any]) -> Mapping[str, list[Mapping[str, Any]]]:
    raw = payload.get("spacecraft_resource_records", {})
    if isinstance(raw, Mapping) and isinstance(raw.get("records"), Mapping):
        raw = raw["records"]
    return {
        str(key): [item for item in value if isinstance(item, Mapping)]
        for key, value in _mapping(raw).items()
        if isinstance(value, list)
    }


def _rows(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = payload.get("spacecraft_resources", {})
    if isinstance(raw, Mapping) and isinstance(raw.get("objects"), Mapping):
        raw = raw["objects"]
    if isinstance(raw, Mapping):
        raw = raw.get("spacecraft", [])
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []


def _overlap(start: float, end: float, low: float, high: float) -> float:
    return max(0.0, min(end, high) - max(start, low))


def _mapping_path_value(data: Mapping[str, Any], path: str) -> Any:
    """Resolve a plain dotted path from an effective configuration mapping."""

    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _identity(payload: Mapping[str, Any]) -> str | None:
    summary = _mapping(payload.get("summary"))
    value = summary.get("config_sha256", payload.get("config_sha256"))
    value = str(value).lower() if value is not None else None
    return value if value and len(value) == 64 and all(char in "0123456789abcdef" for char in value) else None


def _metric_declaration(
    *,
    units: str,
    source: str,
    component: str,
    pointer: str,
    result_identity: str | None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "status": "evaluated",
        "units": units,
        "source": source,
        "component": component,
        "evidence_pointer": pointer,
    }
    if result_identity is not None:
        value["result_identity"] = result_identity
    return value


def _unavailable(reason: str, *, source: str, component: str, status: str = "insufficient_evidence") -> dict[str, Any]:
    return {"status": status, "reason": reason, "source": source, "component": component}


def extract_metrics(
    source: Any, *, burst_start_s: float = COMPUTE_BURST_START_S, burst_end_s: float = COMPUTE_BURST_END_S
) -> dict[str, Any]:
    """Extract auditable compute, thermal and battery metrics from OEL evidence.

    The requested-energy denominator is integrated from ``requested_w`` over
    the declared burst window. It is never replaced with realized service or
    the final summary's cumulative value. Every returned quantity has a
    matching availability declaration, so ``evaluate_margin_matrix`` can
    distinguish evaluated, incomplete and contradictory evidence.
    """

    if not (math.isfinite(float(burst_start_s)) and math.isfinite(float(burst_end_s)) and burst_end_s > burst_start_s):
        raise ValueError("burst window must be finite and increasing")
    payload, _output_dir = _payload(source)
    rows = _rows(payload)
    records = _records(payload)
    loads = [row for row in records.get("resource_loads", []) if row.get("load_id") == COMPUTE_LOAD_ID]
    # Source labels are semantic identities rather than filesystem paths, so
    # the packet remains replayable after a bundle is moved.
    resource_source = "oel.spacecraft_resource_records.v1"
    history_source = "oel.spacecraft_resource_history.v1"
    identity = _identity(payload)
    requested_j = served_j = withheld_j = unmet_j = 0.0
    config = getattr(source, "config", None)
    config_data = _mapping(config.to_dict() if hasattr(config, "to_dict") else payload.get("config"))
    specs = _mapping(_mapping_path_value(config_data, "objects.spacecraft.specs"))
    power = _mapping(specs.get("power"))
    controls = power.get("controlled_loads", [])
    load = next((c for c in controls if c.get("id") == COMPUTE_LOAD_ID), {})
    thermal_limit = _finite(_mapping(load.get("thermal_control")).get("maximum_temperature_k"))
    configured_mass = _finite(specs.get("mass_kg"))
    simulator = _mapping(config_data.get("simulator"))
    duration_s = _finite(simulator.get("duration_s"))
    step_s = _finite(simulator.get("dt_s"))
    # Freeze the initial scheduled request before observing withheld service.
    schedule = load.get("load_schedule", [])
    request = _finite(schedule[0].get("load_w")) if schedule else None
    if config_data and (
        request is None
        or schedule[0].get("time_s") != 0
        or any(event["time_s"] < burst_end_s for event in schedule[1:])
    ):
        raise ValueError("The computing study requires a constant scheduled burst from time zero.")
    malformed_records: list[int] = []
    intervals: list[tuple[float, float, Mapping[str, Any]]] = []
    for index, item in enumerate(loads):
        end = _finite(item.get("time_s"))
        start = _finite(item.get("interval_start_s"))
        requested_w = _finite(item.get("requested_w"))
        served = _finite(item.get("served_w"))
        if (
            end is None
            or start is None
            or requested_w is None
            or end <= start
            or served is None
            or not 0 <= served <= requested_w
            or (request is not None and start < burst_end_s and end > burst_start_s and requested_w != request)
        ):
            malformed_records.append(index)
            continue
        intervals.append((start, end, item))
    ordered_intervals = sorted(intervals, key=lambda value: (value[0], value[1]))
    overlap_records: list[int] = []
    previous_end: float | None = None
    for index, (start, end, _item) in enumerate(ordered_intervals):
        if previous_end is not None and start < previous_end - 1.0e-12:
            overlap_records.append(index)
        previous_end = max(previous_end or end, end)
    merged: list[tuple[float, float]] = []
    for start, end, _item in ordered_intervals:
        low = max(start, float(burst_start_s))
        high = min(end, float(burst_end_s))
        if high <= low:
            continue
        if merged and low <= merged[-1][1] + 1.0e-12:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    covered_union_s = sum(high - low for low, high in merged)
    gaps = []
    cursor = float(burst_start_s)
    for low, high in merged:
        if low > cursor + 1.0e-12:
            gaps.append((cursor, low))
        cursor = max(cursor, high)
    if cursor < float(burst_end_s) - 1.0e-12:
        gaps.append((cursor, float(burst_end_s)))
    interval_status = "valid"
    if malformed_records or overlap_records:
        interval_status = "invalid"
    elif gaps:
        interval_status = "incomplete"
    for start, end, item in intervals:
        duration = _overlap(start, end, float(burst_start_s), float(burst_end_s))
        if duration <= 0.0:
            continue
        requested_w = _finite(item.get("requested_w"))
        requested_j += max(0.0, requested_w or 0.0) * duration
        served_j += max(0.0, _finite(item.get("served_w")) or 0.0) * duration
        withheld_j += max(0.0, _finite(item.get("withheld_w")) or 0.0) * duration
        unmet_j += max(0.0, _finite(item.get("unmet_w")) or 0.0) * duration
    if request is not None:
        requested_j = request * (burst_end_s - burst_start_s)

    # Reject partial histories even if all surviving rows individually pass.
    complete = bool(rows)
    if config_data:
        complete = bool(
            complete
            and duration_s
            and step_s
            and duration_s >= burst_end_s
            and len(rows) == math.ceil(duration_s / step_s) + 1
            and all(_finite(row.get("time_s")) == min(i * step_s, duration_s) for i, row in enumerate(rows))
        )
    soc_values = [_finite(row.get("battery_soc")) for row in rows]
    if not complete or any(v is None or not 0 <= v <= 1 for v in soc_values):
        soc_values = []
    if config_data and soc_values and not math.isclose(soc_values[0], power["initial_soc"], abs_tol=1e-12):
        raise ValueError("Battery history disagrees with the trial initial state.")
    temperatures = [_finite(row.get("thermal_node.payload.temperature_k")) for row in rows]
    if not complete or any(v is None for v in temperatures):
        temperatures = []
    elif config_data:
        # Controller ticks can fall between output samples. The retained peak
        # for this payload includes those ticks, which can change the margin.
        peaks = [_finite(row.get("resource_control.compute_payload.peak_temperature_k")) for row in rows]
        if (
            any(v is None for v in peaks)
            or not _mapping(specs.get("thermal")).get("enabled")
            or _mapping(load.get("thermal_control")).get("node_id") != "payload"
        ):
            temperatures = []
        else:
            temperatures.extend(peaks)
    metrics: dict[str, Any] = {
        "compute": {
            "requested_energy_j": requested_j if loads and interval_status == "valid" else None,
            "served_energy_j": served_j if loads and interval_status == "valid" else None,
            "withheld_energy_j": withheld_j if loads and interval_status == "valid" else None,
            "unmet_energy_j": unmet_j if loads and interval_status == "valid" else None,
            "served_fraction": served_j / requested_j if requested_j > 0.0 and interval_status == "valid" else None,
            "covered_duration_s": covered_union_s if loads and interval_status == "valid" else None,
        },
        "battery": {"minimum_soc": min(soc_values) if soc_values else None},
        "thermal": {
            "peak_temperature_k": max(temperatures) if temperatures else None,
            "limit_temperature_k": thermal_limit,
            "limiting_margin_k": thermal_limit - max(temperatures)
            if thermal_limit is not None and temperatures
            else None,
        },
    }
    # These stable leaf names make the packet convenient for requirement
    # matrices while the grouped form above preserves domain ownership.
    metrics["service_fraction"] = metrics["compute"]["served_fraction"]
    metrics["peak_payload_temperature_k"] = metrics["thermal"]["peak_temperature_k"]
    metrics["minimum_soc"] = metrics["battery"]["minimum_soc"]
    metrics["mass_kg"] = configured_mass
    availability: dict[str, Any] = {"compute": {}, "battery": {}, "thermal": {}}
    for name, value, units, component in (
        ("requested_energy_j", metrics["compute"]["requested_energy_j"], "J", "compute_payload"),
        ("served_energy_j", metrics["compute"]["served_energy_j"], "J", "compute_payload"),
        ("withheld_energy_j", metrics["compute"]["withheld_energy_j"], "J", "compute_payload"),
        ("unmet_energy_j", metrics["compute"]["unmet_energy_j"], "J", "compute_payload"),
        ("served_fraction", metrics["compute"]["served_fraction"], "fraction", "compute_payload"),
        ("covered_duration_s", metrics["compute"]["covered_duration_s"], "s", "compute_payload"),
    ):
        availability["compute"][name] = (
            _metric_declaration(
                units=units,
                source=resource_source,
                component=component,
                pointer=f"/compute/{name}",
                result_identity=identity,
            )
            if value is not None
            else _unavailable(
                "resource_load_records_missing_or_incomplete",
                source=resource_source,
                component=component,
                status="invalid" if interval_status == "invalid" else "insufficient_evidence",
            )
        )
    availability["battery"]["minimum_soc"] = (
        _metric_declaration(
            units="fraction",
            source=history_source,
            component="battery",
            pointer="/battery/minimum_soc",
            result_identity=identity,
        )
        if soc_values
        else _unavailable("battery_history_missing", source=history_source, component="battery")
    )
    availability["thermal"]["peak_temperature_k"] = (
        _metric_declaration(
            units="K",
            source=history_source,
            component="payload",
            pointer="/thermal/peak_temperature_k",
            result_identity=identity,
        )
        if temperatures
        else _unavailable("thermal_history_missing", source=history_source, component="payload")
    )
    availability["thermal"]["limit_temperature_k"] = (
        _metric_declaration(
            units="K",
            source=resource_source,
            component="payload",
            pointer="/thermal/limit_temperature_k",
            result_identity=identity,
        )
        if thermal_limit is not None
        else _unavailable("thermal_limit_missing", source=resource_source, component="payload")
    )
    availability["thermal"]["limiting_margin_k"] = (
        _metric_declaration(
            units="K",
            source=history_source,
            component="payload",
            pointer="/thermal/limiting_margin_k",
            result_identity=identity,
        )
        if metrics["thermal"]["limiting_margin_k"] is not None
        else _unavailable("thermal_history_or_limit_missing", source=history_source, component="payload")
    )
    availability.update(
        {
            "service_fraction": availability["compute"]["served_fraction"],
            "peak_payload_temperature_k": availability["thermal"]["peak_temperature_k"],
            "minimum_soc": availability["battery"]["minimum_soc"],
            "mass_kg": (
                _metric_declaration(
                    units="kg",
                    source="oel.scenario.configuration.v1",
                    component="spacecraft",
                    pointer="/mass_kg",
                    result_identity=identity,
                )
                if configured_mass is not None
                else _unavailable(
                    "spacecraft_mass_missing", source="oel.scenario.configuration.v1", component="spacecraft"
                )
            ),
        }
    )
    return {
        "schema_version": "oel.engineering_confidence_computing_metrics.v1",
        "status": "evaluated"
        if temperatures and soc_values and loads and interval_status == "valid"
        else ("invalid" if interval_status == "invalid" else "insufficient_evidence"),
        "burst_window_s": {"start": float(burst_start_s), "end": float(burst_end_s)},
        **metrics,
        "metric_availability": availability,
        "audit": {
            "load_record_count": len(loads),
            "resource_sample_count": len(rows),
            "result_identity": identity,
            "interval_status": interval_status,
            "covered_duration_s": covered_union_s,
            "gaps": gaps,
            "malformed_record_indices": malformed_records,
            "overlap_record_indices": overlap_records,
        },
    }


__all__ = ["COMPUTE_BURST_END_S", "COMPUTE_BURST_START_S", "extract_metrics", "load_variant_config"]
