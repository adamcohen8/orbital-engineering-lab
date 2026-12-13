"""Matched orbital-computing alternatives for the v1.5.0 confidence study.

Every case uses the deterministic OEL single-run owner. The trajectory,
spacecraft mass, battery capacity, initial state, output cadence and physical
duration stay fixed. The small Cartesian screen varies solar-array area, the
within-burst load schedule, and the thermal-control response. It is a design
screen, not an optimizer or a reliability demonstration.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from sim import SimulationConfig, SimulationWorkspace

from .computing import COMPUTE_BURST_END_S, COMPUTE_BURST_START_S, load_variant_config

MAX_SCREEN_BYTES = 75 * 1024 * 1024
COMPUTE_LOAD_ID = "compute_payload"
ARRAY_AREAS_M2 = (500.0, 700.0)
# Keep the radiator near the original task's thermal boundary so the thermal
# policy axis produces an observable event in the front-loaded case. The
# radiator is held fixed across all alternatives.
RADIATOR_AREA_M2 = 320.0
SCHEDULES: dict[str, tuple[tuple[float, float], ...]] = {
    "continuous": ((0.0, 250_000.0), (600.0, 175_000.0)),
    "front_loaded": ((0.0, 300_000.0), (300.0, 200_000.0), (600.0, 175_000.0)),
}
THERMAL_RESPONSES = ("monitor", "suspend")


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


def _schedule_energy(schedule: tuple[tuple[float, float], ...]) -> float:
    total = 0.0
    for (start, load), (end, _next) in zip(schedule, (*schedule[1:], (COMPUTE_BURST_END_S, 0.0))):
        total += float(load) * max(0.0, min(COMPUTE_BURST_END_S, end) - max(COMPUTE_BURST_START_S, start))
    return total


def _schedule_load(schedule: tuple[tuple[float, float], ...], time_s: float) -> float:
    current = schedule[0][1]
    for start, load in schedule:
        if time_s >= start:
            current = load
        else:
            break
    return float(current)


def _case_id(array_area_m2: float, schedule_name: str, thermal_response: str) -> str:
    return f"array-{int(array_area_m2)}-schedule-{schedule_name}-thermal-{thermal_response}"


def _case_digest(case: Mapping[str, Any]) -> str:
    encoded = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def matched_cases() -> list[dict[str, Any]]:
    """Return the deterministic 2 × 2 × 2 screen design."""

    cases: list[dict[str, Any]] = []
    for array_area_m2 in ARRAY_AREAS_M2:
        for schedule_name, schedule in SCHEDULES.items():
            for thermal_response in THERMAL_RESPONSES:
                case = {
                    "case_id": _case_id(array_area_m2, schedule_name, thermal_response),
                    "array_area_m2": array_area_m2,
                    "schedule_name": schedule_name,
                    "schedule": [list(item) for item in schedule],
                    "thermal_response": thermal_response,
                    "requested_energy_j": _schedule_energy(schedule),
                    "screen_role": "matched_parametric_alternative",
                }
                case["case_digest"] = _case_digest(case)
                cases.append(case)
    return cases


def _case_config(base: SimulationConfig, case: Mapping[str, Any], output_dir: Path) -> SimulationConfig:
    data = copy.deepcopy(base.to_dict())
    power = data["objects"]["spacecraft"]["specs"]["power"]
    power["panels"][0]["area_m2"] = float(case["array_area_m2"])
    for surface in data["objects"]["spacecraft"]["specs"]["thermal"]["network"]["surfaces"]:
        surface["area_m2"] = RADIATOR_AREA_M2
    load = next(item for item in power["controlled_loads"] if item.get("id") == COMPUTE_LOAD_ID)
    load["load_schedule"] = [
        {"time_s": float(time_s), "load_w": float(load_w)} for time_s, load_w in case["schedule"]
    ]
    load["thermal_control"]["response"] = str(case["thermal_response"])
    config = SimulationConfig.from_dict(data)
    return config.with_output_dir(output_dir)


def _resource_rows(result: Any) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    payload = _mapping(getattr(result, "payload", result))
    histories = _mapping(payload.get("spacecraft_resources"))
    rows = histories.get("spacecraft", []) if isinstance(histories, Mapping) else []
    records = _mapping(payload.get("spacecraft_resource_records"))
    loads = records.get("resource_loads", []) if isinstance(records, Mapping) else []
    return (
        [row for row in rows if isinstance(row, Mapping)],
        [row for row in loads if isinstance(row, Mapping) and row.get("load_id") == COMPUTE_LOAD_ID],
    )


def _extract_case_metrics(config: SimulationConfig, result: Any, case: Mapping[str, Any]) -> dict[str, Any]:
    """Extract metrics from retained rows, including nonconstant schedules."""

    rows, loads = _resource_rows(result)
    schedule = tuple((float(item[0]), float(item[1])) for item in case["schedule"])
    requested_energy_j = _schedule_energy(schedule)
    served_energy_j = 0.0
    malformed: list[int] = []
    intervals: list[tuple[float, float, Mapping[str, Any]]] = []
    for index, item in enumerate(loads):
        start = _finite(item.get("interval_start_s"))
        end = _finite(item.get("time_s"))
        served_w = _finite(item.get("served_w"))
        requested_w = _finite(item.get("requested_w"))
        if start is None or end is None or end <= start or served_w is None or requested_w is None:
            malformed.append(index)
            continue
        if served_w < 0.0 or served_w > requested_w:
            malformed.append(index)
            continue
        expected = _schedule_load(schedule, (start + end) / 2.0)
        if not math.isclose(requested_w, expected, rel_tol=0.0, abs_tol=1.0e-6):
            malformed.append(index)
        low = max(start, COMPUTE_BURST_START_S)
        high = min(end, COMPUTE_BURST_END_S)
        if high > low:
            served_energy_j += served_w * (high - low)
        intervals.append((start, end, item))
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    overlaps = [index for index, pair in enumerate(ordered[1:], start=1) if pair[0] < ordered[index - 1][1] - 1.0e-12]
    coverage: list[tuple[float, float]] = []
    for start, end, _item in ordered:
        low, high = max(start, COMPUTE_BURST_START_S), min(end, COMPUTE_BURST_END_S)
        if high <= low:
            continue
        if coverage and low <= coverage[-1][1] + 1.0e-12:
            coverage[-1] = coverage[-1][0], max(coverage[-1][1], high)
        else:
            coverage.append((low, high))
    covered_s = sum(high - low for low, high in coverage)
    integrity = "valid" if not malformed and not overlaps and math.isclose(covered_s, COMPUTE_BURST_END_S, abs_tol=1.0e-9) else "invalid"
    soc = [_finite(row.get("battery_soc")) for row in rows]
    soc = [value for value in soc if value is not None and 0.0 <= value <= 1.0]
    temperature = [_finite(row.get("thermal_node.payload.temperature_k")) for row in rows]
    temperature = [value for value in temperature if value is not None]
    control = config.to_dict()["objects"]["spacecraft"]["specs"]["power"]["controlled_loads"][0]
    thermal_limit = float(control["thermal_control"]["maximum_temperature_k"])
    peak_temperature = max(temperature, default=None)
    minimum_soc = min(soc, default=None)
    service_fraction = served_energy_j / requested_energy_j if requested_energy_j > 0 and integrity == "valid" else None
    mass_kg = float(config.to_dict()["objects"]["spacecraft"]["specs"]["mass_kg"])
    metrics = {
        "service_fraction": service_fraction,
        "compute.served_fraction": service_fraction,
        "requested_energy_j": requested_energy_j if integrity == "valid" else None,
        "served_energy_j": served_energy_j if integrity == "valid" else None,
        "minimum_soc": minimum_soc,
        "battery.minimum_soc": minimum_soc,
        "peak_payload_temperature_k": peak_temperature,
        "thermal.peak_temperature_k": peak_temperature,
        "thermal.limiting_margin_k": thermal_limit - peak_temperature if peak_temperature is not None else None,
        "mass_kg": mass_kg,
    }
    requirements = {
        "service": service_fraction is not None and service_fraction >= 0.95,
        "battery": minimum_soc is not None and minimum_soc >= 0.2,
        "thermal": peak_temperature is not None and peak_temperature <= thermal_limit,
    }
    return {
        "status": "completed" if integrity == "valid" and rows else "inconclusive",
        "metrics": metrics,
        "requirements": requirements,
        "joint_pass": bool(requirements) and all(requirements.values()),
        "integrity": {
            "status": integrity,
            "load_record_count": len(loads),
            "resource_sample_count": len(rows),
            "covered_duration_s": covered_s,
            "malformed_record_indices": malformed,
            "overlap_record_indices": overlaps,
        },
        "metric_availability": {
            "service_fraction": {"status": "evaluated" if service_fraction is not None else "invalid", "units": "fraction", "source": "oel.spacecraft_resource_records.v1"},
            "minimum_soc": {"status": "evaluated" if minimum_soc is not None else "insufficient_evidence", "units": "fraction", "source": "oel.spacecraft_resource_history.v1"},
            "peak_payload_temperature_k": {"status": "evaluated" if peak_temperature is not None else "insufficient_evidence", "units": "K", "source": "oel.spacecraft_resource_history.v1"},
            "mass_kg": {"status": "evaluated", "units": "kg", "source": "oel.scenario.configuration.v1"},
        },
    }


def run_alternatives(output_root: str | Path) -> dict[str, Any]:
    """Execute all matched alternatives and return a replayable summary."""

    destination = Path(output_root).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output_root must be absent or empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    cases = matched_cases()
    estimated_bytes = len(cases) * 6 * 1024 * 1024
    if estimated_bytes > MAX_SCREEN_BYTES:
        raise ValueError("matched alternative screen exceeds its 75 MiB scratch budget")
    workspace = SimulationWorkspace(allow_external_config_paths=True)
    base = load_variant_config()
    results: list[dict[str, Any]] = []
    for case in cases:
        case_dir = destination / str(case["case_id"])
        config = _case_config(base, case, case_dir)
        validation = workspace.validate(config)
        if not validation["ok"]:
            raise ValueError(f"alternative {case['case_id']} failed validation: {validation['errors']}")
        result = workspace.run(config)
        extracted = _extract_case_metrics(config, result, case)
        results.append({**case, **extracted, "output_dir": str(case_dir)})
    summary = {
        "schema_version": "oel.engineering_confidence_computing_alternatives.v1",
        "status": "verified" if all(item["status"] == "completed" for item in results) else "inconclusive",
        "question": "How do solar-array area, load scheduling, and thermal protection change the matched computing task?",
        "baseline_fixture": "examples/engineering_confidence/computing.yaml",
        "case_count": len(results),
        "estimated_storage_bytes": estimated_bytes,
        "alternatives": results,
        "claim_limits": [
            "The screen varies three declared inputs over two levels each and makes no global optimum claim.",
            "All cases use synthetic spacecraft and workload assumptions from the computing fixture.",
            "The service fraction is conditional on each schedule's declared 150 MJ requested burst.",
            "The joint pass is a deterministic screen. It is not a statistical reliability demonstration or physical validation.",
            "Cases share the same deterministic initial state, so their comparison is paired and should not be pooled as independent trials.",
        ],
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


__all__ = [
    "ARRAY_AREAS_M2",
    "RADIATOR_AREA_M2",
    "SCHEDULES",
    "THERMAL_RESPONSES",
    "matched_cases",
    "run_alternatives",
]
