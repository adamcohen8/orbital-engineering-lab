# ruff: noqa: E402,I001
"""Run the public collection, scheduling and scheduled-resource evidence chain."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXAMPLES = ROOT / "examples" / "python"
if str(PYTHON_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(PYTHON_EXAMPLES))

from mission_scheduling_source_chain import generate_source_chain  # noqa: E402
from spacecraft_power_schedule_chain import _orbit_history, _read_json  # noqa: E402
from sim import SimulationConfig  # noqa: E402
from sim.analysis.mission_scheduling import verify_mission_scheduling_artifacts  # noqa: E402
from sim.analysis.scheduled_resources import (  # noqa: E402
    assess_scheduled_resources,
    inspect_scheduled_resource_artifacts,
    write_scheduled_resource_artifacts,
)
from sim.analysis.spacecraft_power import SpacecraftPowerProblem  # noqa: E402


def _resource_specs() -> dict[str, Any]:
    """Load the fixture on the Rust-primary controlled-resource path.

    The thermal-stress case installs a controlled load with a thermal
    operating limit.  The native event port owns controller state transitions,
    priority allocation, hysteresis, and event evidence.
    """

    specs = SimulationConfig.from_yaml(ROOT / "configs" / "spacecraft_resources_demo.yaml").to_dict()[
        "objects"
    ]["spacecraft"]["specs"]
    specs["numeric_backend"] = "rust"
    return specs


def _case_specs(base: dict[str, Any], case: str) -> dict[str, Any]:
    """Return one explicit resource comparison case.

    The power-limited case raises the checked-in fixture's baseline demand to
    make the fixed schedule fail on available power.  The thermal-stress case
    binds the observation to a named controlled load whose thermal limit trips
    and suspends service.  The unconstrained case has deliberately ample
    battery and no housekeeping load so that the same fixed schedule can
    complete.  The deadline case keeps ample power but deliberately misses a
    delivery threshold to exercise storage reconciliation.
    """

    specs = copy.deepcopy(base)
    power = specs["power"]
    thermal = specs["thermal"]
    if case == "thermal_stress":
        power["baseline_load_w"] = 0.0
        thermal.update({
            "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 10_000.0,
            "infrared_emissivity": 0.0,
            "earth_ir_w_m2": 0.0,
            "internal_heat_w": 1000.0,
        })
        power["controlled_loads"] = [{
            "id": "camera_payload",
            "baseline_load_w": 0.0,
            "heat_fraction": 1.0,
            "priority": 10,
            "thermal_control": {
                "node_id": "__scalar__",
                "maximum_temperature_k": 290.1,
                "restart_temperature_k": 289.0,
                "response": "suspend",
                "tick_s": 1.0,
            },
        }]
    elif case in {"unconstrained", "deadline_limited"}:
        power.update(
            {
                "baseline_load_w": 0.0,
                "battery_capacity_wh": 10_000.0,
                "initial_soc": 1.0,
                "max_charge_w": 10_000.0,
                "max_discharge_w": 10_000.0,
            }
        )
    elif case == "power_limited":
        # The fixture's 150 W baseline is serviceable during the short source
        # windows.  1000 W is still a valid deterministic resource input, but
        # exceeds the panel/battery margin and produces a real shortfall.
        power["baseline_load_w"] = 1000.0
    else:
        raise ValueError(f"unknown resource comparison case: {case}")
    return specs


def _assessment_summary(
    result: Any,
    inspected: dict[str, Any],
    evidence_dir: Path,
) -> dict[str, Any]:
    summary = result.summary
    activity_results = [asdict(item) for item in result.activities]
    delivery_results = [asdict(item) for item in result.deliveries]
    initial_storage = float(summary.get("initial_storage_bytes", 0.0))
    produced_bytes = float(summary["data_produced_bytes"])
    delivered_bytes = float(summary["data_delivered_bytes"])
    undelivered_bytes = float(summary["data_undelivered_bytes"])
    expected_final_storage = initial_storage + produced_bytes - delivered_bytes
    observed_final_storage = sum(float(item["undelivered_bytes"]) for item in delivery_results)
    storage_reconciliation = {
        "initial_storage_bytes": initial_storage,
        "produced_bytes": produced_bytes,
        "delivered_bytes": delivered_bytes,
        "undelivered_bytes": undelivered_bytes,
        "expected_final_storage_bytes": expected_final_storage,
        "observed_final_storage_bytes": observed_final_storage,
        "peak_storage_bytes": summary.get("storage_peak_bytes"),
        "balanced": math.isclose(
            expected_final_storage,
            observed_final_storage,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ),
    }
    return {
        "status": "verified"
        if inspected.get("result_semantic_sha256") == result.result_semantic_sha256
        else "error",
        "feasibility": summary["feasibility"],
        "planned_activity_count": summary["planned_activity_count"],
        "completed_activity_count": summary["completed_activity_count"],
        "interrupted_activity_count": summary["interrupted_activity_count"],
        "total_requested_energy_wh": summary["total_requested_energy_wh"],
        "total_served_energy_wh": summary["total_served_energy_wh"],
        "total_unmet_energy_wh": summary["total_unmet_energy_wh"],
        "data_produced_bytes": summary["data_produced_bytes"],
        "data_delivered_bytes": summary["data_delivered_bytes"],
        "data_undelivered_bytes": summary["data_undelivered_bytes"],
        "delivery_deadline_miss_count": summary.get("delivery_deadline_miss_count", 0),
        "activity_results": activity_results,
        "delivery_results": delivery_results,
        "storage_reconciliation": storage_reconciliation,
        "minimum_battery_soc": summary["minimum_battery_soc"],
        "minimum_battery_soc_fraction": summary.get("minimum_battery_soc_fraction"),
        "peak_temperature_k": summary["peak_temperature_k"],
        "peak_temperature_by_node_k": summary.get("peak_temperature_by_node_k", {}),
        "resource_sample_count": summary["resource_sample_count"],
        "schedule_semantic_sha256": result.schedule_semantic_sha256,
        "result_semantic_sha256": result.result_semantic_sha256,
        "evidence_dir": str(evidence_dir),
    }


def _case_schedule(source_schedule: dict[str, Any], case: str) -> dict[str, Any]:
    """Create a content-bound schedule variant without mutating source evidence."""

    schedule = copy.deepcopy(source_schedule)
    schedule.pop("schedule_semantic_sha256", None)
    schedule["parent_schedule_semantic_sha256"] = source_schedule["schedule_semantic_sha256"]
    if case == "thermal_stress":
        for activity in schedule["activities"]:
            if activity["asset_id"] == "SAT-A" and activity["kind"] == "observation":
                activity["resource_load_id"] = "camera_payload"
    return schedule


def run_study(output_root: str | Path) -> dict[str, Any]:
    """Build and verify a synthetic EO collection-to-resource chain.

    The source scheduler selects activities first.  The scheduled-resource
    owner then evaluates the retained SAT-A windows four times, preserving
    the schedule while exposing thermal, power-limited, ample-resource and
    late-delivery outcomes for direct comparison.
    """

    destination = Path(output_root).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output_root must be absent or empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    source_root = destination / "sources"
    source_summary = generate_source_chain(source_root)

    base_problem = SpacecraftPowerProblem.from_mapping(
        _read_json(ROOT / "examples" / "spacecraft_power" / "public_schedule_power_problem.json")
    )
    history = _orbit_history(base_problem)
    schedule_dir = source_root / "evidence" / "schedule"
    source_schedule = verify_mission_scheduling_artifacts(schedule_dir)
    base_specs = _resource_specs()
    resource_root = destination / "scheduled_resources"
    assessments: dict[str, dict[str, Any]] = {}
    for case in ("thermal_stress", "power_limited", "unconstrained", "deadline_limited"):
        deadline = None
        if case == "deadline_limited":
            deadline = {
                item["opportunity_id"]: 90.0
                for item in source_schedule["activities"]
                if item["asset_id"] == "SAT-A" and item["kind"] == "observation"
            }
        result = assess_scheduled_resources(
            schedule=_case_schedule(source_schedule, case),
            history=history,
            resource_specs=_case_specs(base_specs, case),
            activity_power_w={"observation": 180.0, "downlink": 120.0},
            asset_id="SAT-A",
            attitude_mode="identity",
            delivery_deadlines_s=deadline,
        )
        evidence_dir = write_scheduled_resource_artifacts(result, resource_root / case)
        inspected = inspect_scheduled_resource_artifacts(evidence_dir)
        assessments[case] = _assessment_summary(result, inspected, evidence_dir)
    selected = source_summary.get("summary", {})
    delivery_csv = schedule_dir / "mission_data_delivery.csv"
    source_delivered_data_bytes = 0.0
    if delivery_csv.exists():
        with delivery_csv.open(newline="", encoding="utf-8") as stream:
            source_delivered_data_bytes = sum(
                float(row["delivered_bytes"]) for row in csv.DictReader(stream)
            )
    thermal = assessments["thermal_stress"]
    power = assessments["power_limited"]
    unconstrained = assessments["unconstrained"]
    deadline_limited = assessments["deadline_limited"]
    thermal_observation = next(
        item for item in thermal["activity_results"] if item["kind"] == "observation"
    )
    comparison = {
        "power_limited_vs_unconstrained_unmet_energy_delta_wh": (
            power["total_unmet_energy_wh"] - unconstrained["total_unmet_energy_wh"]
        ),
        "power_limited_vs_unconstrained_delivered_bytes_delta": (
            unconstrained["data_delivered_bytes"] - power["data_delivered_bytes"]
        ),
        "thermal_stress_peak_temperature_delta_k": (
            thermal["peak_temperature_k"] - unconstrained["peak_temperature_k"]
        ),
        "thermal_stress_withholds_named_observation": (
            thermal_observation["disposition"] == "interrupted"
            and thermal_observation["data_realized_bytes"] == 0.0
            and str(thermal_observation["limiting_reason"]).startswith("thermal_")
        ),
        "deadline_threshold_fails": (
            deadline_limited["delivery_deadline_miss_count"] == 1
            and deadline_limited["data_produced_bytes"] > 0.0
            and deadline_limited["data_delivered_bytes"] == 0.0
        ),
        "storage_reconciles_all_cases": all(
            item["storage_reconciliation"]["balanced"] for item in assessments.values()
        ),
        "unconstrained_delivers_real_image_bytes": (
            unconstrained["data_produced_bytes"] > 0.0
            and unconstrained["data_delivered_bytes"] > 0.0
            and any(
                item["fully_delivered"] and item["delivered_bytes"] > 0.0
                for item in unconstrained["delivery_results"]
            )
        ),
        "unconstrained_completes_fixed_schedule": (
            unconstrained["feasibility"] == "feasible"
            and unconstrained["completed_activity_count"]
            == unconstrained["planned_activity_count"]
        ),
        "power_limit_changes_outcome": (
            power["feasibility"] != unconstrained["feasibility"]
            or power["data_delivered_bytes"] != unconstrained["data_delivered_bytes"]
        ),
    }
    evidence_verified = (
        all(item["status"] == "verified" for item in assessments.values())
        and comparison["power_limit_changes_outcome"]
        and comparison["unconstrained_completes_fixed_schedule"]
        and comparison["thermal_stress_peak_temperature_delta_k"] > 1.0
        and comparison["thermal_stress_withholds_named_observation"]
        and comparison["deadline_threshold_fails"]
        and comparison["storage_reconciles_all_cases"]
        and comparison["unconstrained_delivers_real_image_bytes"]
    )
    summary = {
        "schema_version": "oel.coupled_earth_observation_summary.v1",
        "status": "verified" if source_summary.get("status") == "verified" and evidence_verified else "error",
        "question": "Which planned observations and downlinks remain achievable under the modeled resource limits?",
        "source_status": source_summary.get("status"),
        "selected_observation_count": selected.get("selected_observation_count"),
        "selected_activity_count": selected.get("selected_count"),
        "resource_asset_id": "SAT-A",
        "source_delivered_data_bytes": source_delivered_data_bytes,
        "schedule_semantic_sha256": source_summary.get("schedule_semantic_sha256"),
        "resource_assessments": assessments,
        "comparison": comparison,
        "output_dir": str(destination),
        "claim_limits": [
            "Collection and link opportunities are synthetic, caller-supplied evidence.",
            "The scheduled-resource owner evaluates one fixed SAT-A schedule and does not reschedule missed activities.",
            "Thermal, power and battery values are model-dependent results from the declared resource fixture; they are not hardware qualification.",
            "The unconstrained case is an ample-resource comparison, not an operational recommendation.",
            "The thermal-stress case intentionally trips a named camera load; its interrupted observation is not credited as an image.",
            "The deadline-limited case intentionally misses a delivery threshold; retained bytes are reconciled as undelivered storage.",
            "Resource assessment covers SAT-A; the source scheduler selected activities for SAT-A and SAT-B.",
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
