# ruff: noqa: E402
"""Run the public orbital-computing resource acceptance study."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import SimulationConfig, SimulationWorkspace
from sim.analysis.convergence import (
    run_convergence,
    verify_convergence_evidence,
    write_convergence_evidence,
)

CONFIG = Path(__file__).with_name("orbital_computing.yaml")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _effective_resolution(result: Any) -> float | None:
    """Largest accepted load interval, independent of the output cadence."""
    durations = [
        float(row["time_s"]) - float(row["interval_start_s"])
        for row in result.payload.get("spacecraft_resource_records", {}).get("resource_loads", [])
        if row.get("load_id") == "compute_payload" and row.get("interval_start_s") is not None
    ]
    return max(durations, default=None)


def _heat_rejection_variant(config: SimulationConfig, area_scale: float) -> SimulationConfig:
    """Return a trusted config with a changed radiator area, not a fake metric."""

    if area_scale <= 0.0 or not math.isfinite(area_scale):
        raise ValueError("area_scale must be finite and positive")
    data = copy.deepcopy(config.to_dict())
    surfaces = data["objects"]["spacecraft"]["specs"]["thermal"]["network"]["surfaces"]
    for surface in surfaces:
        surface["area_m2"] = float(surface["area_m2"]) * area_scale
    return SimulationConfig.from_dict(data)


def _case_metrics(config: SimulationConfig, result: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract node, control, limit and retained-record evidence from one run."""

    records = result.payload.get("spacecraft_resource_records", {})
    loads = [
        dict(item)
        for item in records.get("resource_loads", [])
        if item.get("load_id") == "compute_payload"
    ]
    events = [dict(item) for item in records.get("resource_events", [])]
    limits = [dict(item) for item in records.get("resource_limits", [])]
    duration_by_interval = [
        max(0.0, float(item.get("time_s", 0.0)) - float(item.get("interval_start_s", 0.0)))
        for item in loads
    ]
    protected_seconds = sum(
        duration
        for item, duration in zip(loads, duration_by_interval, strict=True)
        if float(item.get("withheld_w", 0.0)) > 0.0
    )
    served_seconds = sum(
        duration
        for item, duration in zip(loads, duration_by_interval, strict=True)
        if float(item.get("served_w", 0.0)) > 0.0
    )
    payload_temperatures = [
        (_finite(row.get("thermal_node.payload.peak_temperature_k", row.get("thermal_node.payload.temperature_k"))), _finite(row.get("thermal_node.payload.peak_time_s", row.get("time_s"))))
        for row in rows
    ]
    payload_temperatures = [item for item in payload_temperatures if item[0] is not None]
    peak_payload_temperature_k, peak_payload_time_s = max(
        payload_temperatures, key=lambda item: item[0], default=(None, None)
    )
    node_peaks: dict[str, dict[str, float | str | None]] = {}
    for row in rows:
        time_s = _finite(row.get("time_s"))
        for key, value in row.items():
            prefix, suffix = str(key).split(".", 1) if "." in str(key) else ("", "")
            if not (prefix == "thermal_node" and suffix.endswith(".temperature_k")):
                continue
            node = suffix[: -len(".temperature_k")]
            temperature = _finite(row.get(f"thermal_node.{node}.peak_temperature_k", value))
            if temperature is None:
                continue
            previous = node_peaks.get(node)
            if previous is None or temperature > float(previous["temperature_k"]):
                node_peaks[node] = {
                    "node": node,
                    "temperature_k": temperature,
                    "time_s": _finite(row.get(f"thermal_node.{node}.peak_time_s", time_s)),
                }
    peak_node = max(
        node_peaks.values(),
        key=lambda item: float(item["temperature_k"]),
        default={"node": None, "temperature_k": None, "time_s": None},
    )
    control = config.to_dict()["objects"]["spacecraft"]["specs"]["power"]["controlled_loads"][0]
    maximum_temperature_k = float(control["thermal_control"]["maximum_temperature_k"])
    final = rows[-1] if rows else {}
    return {
        "protected_hours": protected_seconds / 3600.0,
        "served_hours": served_seconds / 3600.0,
        "retained_load_record_count": len(loads),
        "peak_temperature_node": peak_node["node"],
        "peak_temperature_k": peak_node["temperature_k"],
        "peak_temperature_time_s": peak_node["time_s"],
        "peak_payload_temperature_k": peak_payload_temperature_k,
        "peak_payload_temperature_time_s": peak_payload_time_s,
        "thermal_limit_temperature_k": maximum_temperature_k,
        "limiting_margin_k": (
            None
            if peak_payload_temperature_k is None
            else maximum_temperature_k - peak_payload_temperature_k
        ),
        "minimum_recorded_limit_margin_k": min(
            (float(item.get("margin")) for item in limits if item.get("margin") is not None),
            default=None,
        ),
        "trip_count": _finite(final.get("resource_control.compute_payload.trip_count")),
        "restart_count": _finite(final.get("resource_control.compute_payload.restart_count")),
        "limit_event_times_s": [
            float(item["time_s"])
            for item in events
            if item.get("kind") in {"thermal_excursion", "thermal_limit"}
        ],
        "resource_record_categories": {
            key: len(value) for key, value in records.items() if isinstance(value, list)
        },
    }


def run_study(output_root: str | Path) -> dict[str, Any]:
    """Compare monitor-only and protected compute bursts and refine one case."""

    destination = Path(output_root).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output_root must be absent or empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    workspace = SimulationWorkspace(allow_external_config_paths=True)
    base = SimulationConfig.from_yaml(CONFIG, allow_external_config_paths=True)

    def run_case(config: SimulationConfig, name: str) -> dict[str, Any]:
        config = config.with_output_dir(destination / name)
        validation = workspace.validate(config)
        if not validation["ok"]:
            raise ValueError(f"orbital-computing {name} case failed validation: {validation['errors']}")
        result = workspace.run(config)
        rows = list(result.payload.get("spacecraft_resources", {}).get("spacecraft", []))
        final = rows[-1] if rows else {}
        metrics = _case_metrics(config, result, rows)
        return {
            "status": "completed",
            "output_dir": str(result.output_dir),
            "resource_samples": len(rows),
            "served_energy_j": _finite(final.get("resource_load.compute_payload.served_energy_j")),
            "unmet_energy_j": _finite(final.get("resource_load.compute_payload.unmet_energy_j")),
            "withheld_energy_j": _finite(final.get("resource_load.compute_payload.withheld_energy_j")),
            "trip_count": _finite(final.get("resource_control.compute_payload.trip_count")),
            "restart_count": _finite(final.get("resource_control.compute_payload.restart_count")),
            "control_response": config.to_dict()["objects"]["spacecraft"]["specs"]["power"]["controlled_loads"][0]["thermal_control"]["response"],
            "review_store": result.summary.get("review_sqlite_path"),
            "evidence_manifest": result.evidence_manifest(),
            **metrics,
        }

    monitor = run_case(base, "monitor")
    protected_config = base.with_value(
        "objects.spacecraft.specs.power.controlled_loads[0].thermal_control.response", "suspend"
    )
    protected = run_case(protected_config, "protected")
    enhanced_monitor = run_case(
        _heat_rejection_variant(base, 2.0), "monitor-enhanced-rejection"
    )
    enhanced_protected = run_case(
        _heat_rejection_variant(protected_config, 2.0), "protected-enhanced-rejection"
    )

    def refinement_runner(request: dict[str, Any]) -> dict[str, Any]:
        level = float(request["value"])
        config = base.with_value("objects.spacecraft.specs.thermal.max_step_s", level)
        config = config.with_output_dir(destination / f"refinement-{level:g}")
        validation = workspace.validate(config)
        if not validation["ok"]:
            raise ValueError(f"orbital-computing refinement failed validation: {validation['errors']}")
        result = workspace.run(config)
        rows = list(result.payload.get("spacecraft_resources", {}).get("spacecraft", []))
        final = rows[-1] if rows else {}
        temperatures = [_finite(row.get("thermal_node.payload.peak_temperature_k", row.get("thermal_node.payload.temperature_k"))) for row in rows]
        temperatures = [value for value in temperatures if value is not None]
        effective_resolution = _effective_resolution(result)
        return {
            "status": "completed",
            "metrics": {
                "peak_payload_temperature": {"value": max(temperatures, default=None), "units": "K"},
                "served_energy": {"value": _finite(final.get("resource_load.compute_payload.served_energy_j")), "units": "J"},
            },
            "decision": {"response": "monitor", "trip_count": _finite(final.get("resource_control.compute_payload.trip_count"))},
            "events": [],
            # Measure accepted intervals, keeping the 2 s output clock fixed.
            "effective_resolution": effective_resolution,
        }

    convergence_plan = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "coupled_orbital_computing_refinement",
        "parameter": "objects.spacecraft.specs.thermal.max_step_s",
        "levels": [
            {"label": "coarse", "value": 1.0},
            {"label": "medium", "value": 0.5},
            {"label": "fine", "value": 0.25},
        ],
        "metrics": [
            {"name": "peak_payload_temperature", "units": "K", "absolute_tolerance": 0.1, "relative_tolerance": 0.0},
            {"name": "served_energy", "units": "J", "absolute_tolerance": 1.0, "relative_tolerance": 1.0e-8},
        ],
        "direction": "decreasing",
        "minimum_successive_pairs": 2,
        "decision_fields": ["response", "trip_count"],
        "base_problem": base.to_dict(),
    }
    convergence = run_convergence(convergence_plan, refinement_runner)
    refinement_path = write_convergence_evidence(convergence, destination / "refinement.json")
    refinement_verification = verify_convergence_evidence(refinement_path)
    effective_resolutions = [
        record.get("effective_resolution") for record in convergence.records
    ]
    effective_resolution_refined = (
        all(isinstance(value, (int, float)) for value in effective_resolutions)
        and all(
            float(left) > float(right)
            for left, right in zip(effective_resolutions, effective_resolutions[1:])
        )
    )
    monitor_served = monitor.get("served_energy_j")
    protected_served = protected.get("served_energy_j")
    protected_withheld = protected.get("withheld_energy_j")
    monitor_peak = monitor.get("peak_payload_temperature_k")
    protected_peak = protected.get("peak_payload_temperature_k")
    comparison = {
        "protection_changes_service": (
            monitor_served is not None
            and protected_served is not None
            and protected_served < monitor_served
        ),
        "protected_withholds_energy": (
            protected_withheld is not None and protected_withheld > 0.0
        ),
        "protected_reduces_peak_temperature": (
            monitor_peak is not None
            and protected_peak is not None
            and protected_peak < monitor_peak
        ),
        "enhanced_heat_rejection_reduces_monitor_peak": (
            enhanced_monitor["peak_temperature_k"] < monitor["peak_temperature_k"]
        ),
        "enhanced_heat_rejection_changes_protected_peak": (
            enhanced_protected["peak_temperature_k"] < protected["peak_temperature_k"]
        ),
        "effective_resolution_is_solver_refined": effective_resolution_refined,
    }
    evidence_verified = (
        all(
            item.get("status") == "completed"
            for item in (monitor, protected, enhanced_monitor, enhanced_protected)
        )
        and all(comparison.values())
        and refinement_verification.get("status") == "verified"
        and convergence.passed
    )
    summary = {
        "schema_version": "oel.coupled_orbital_computing_summary.v1",
        "status": "verified" if evidence_verified else "inconclusive",
        "question": "How much of a fixed compute burst is served without exceeding the modeled payload temperature?",
        "scenario_name": "coupled_orbital_computing",
        "output_dir": str(destination),
        "monitor": monitor,
        "protected": protected,
        "heat_rejection": {
            "area_scale": 2.0,
            "enhanced_monitor": enhanced_monitor,
            "enhanced_protected": enhanced_protected,
        },
        "comparison": comparison,
        "refinement": {
            "path": str(refinement_path),
            "status": convergence.status,
            "disposition": convergence.disposition,
            "passed": convergence.passed,
            "semantic_sha256": convergence.semantic_sha256,
            "verification_status": refinement_verification.get("status"),
            "effective_resolutions": effective_resolutions,
            "effective_resolution_refined": effective_resolution_refined,
        },
        "claim_limits": [
            "The workload, spacecraft properties and radiator geometry are synthetic inputs.",
            "This is a fixed-duration resource study, not a spacecraft design or lifetime claim.",
            "Protection changes the modeled load service. It does not establish payload survivability outside the declared network and material assumptions.",
            "Heat rejection is varied by doubling the declared radiator surface areas; the improved case is not a hardware design claim.",
            "The refinement packet establishes stability only over the retained timesteps and tolerances.",
        ],
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run_study(args.output_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
