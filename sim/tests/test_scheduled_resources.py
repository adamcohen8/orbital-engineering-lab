from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.analysis.scheduled_resources import (
    ScheduledResourceError,
    assess_scheduled_resources,
    inspect_scheduled_resource_artifacts,
    write_scheduled_resource_artifacts,
)
from sim.trajectory import TrajectoryEvent


def _history(*, attitude: bool = True) -> AnalysisHistory:
    kwargs = {}
    if attitude:
        kwargs.update(
            attitude_quat_bn=np.array([[1.0, 0.0, 0.0, 0.0]] * 5),
            attitude_source_kind="analytic_ideal",
            attitude_provider_id="test.identity",
        )
    return AnalysisHistory(
        object_id="sat-1",
        product_kind="test.history",
        state_provider_id="test.provider",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.arange(0.0, 41.0, 10.0),
        position_eci_km=np.array([[7000.0, 75.0 * i, 0.0] for i in range(5)]),
        velocity_eci_km_s=np.array([[0.0, 7.5, 0.0]] * 5),
        **kwargs,
    )


def _specs(*, initial_soc: float = 0.5, efficiency: float = 0.3) -> dict:
    return {
        "numeric_backend": "python",
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 2.0, "normal_body": [1.0, 0.0, 0.0], "efficiency": efficiency}],
            "baseline_load_w": 0.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": initial_soc,
            "max_charge_w": 1000.0,
            "max_discharge_w": 1000.0,
        },
        "thermal": {
            "enabled": True,
            "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 10_000.0,
            "solar_absorptivity": 0.0,
            "infrared_emissivity": 0.8,
            "projected_area_m2": 1.0,
            "radiating_area_m2": 4.0,
            "internal_heat_w": 0.0,
        },
    }


def _schedule(*, downlink: bool = True) -> dict:
    activities = [
        {
            "activity_id": "obs-1",
            "opportunity_id": "obs-1",
            "asset_id": "sat-1",
            "kind": "observation",
            "start_s": 0.0,
            "end_s": 10.0,
            "data_produced_bytes": 100.0,
        }
    ]
    if downlink:
        activities.append(
            {
                "activity_id": "dl-1",
                "opportunity_id": "dl-1",
                "asset_id": "sat-1",
                "kind": "downlink",
                "start_s": 20.0,
                "end_s": 30.0,
                "data_downlinked_bytes": 100.0,
            }
        )
    return {"asset_id": "sat-1", "schedule_semantic_sha256": "a" * 64, "activities": activities}


def test_fixed_schedule_records_realized_service_and_data_delivery() -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    assert result.summary["feasibility"] == "feasible"
    assert result.summary["completed_activity_count"] == 2
    assert result.summary["data_produced_bytes"] == pytest.approx(100.0)
    assert result.summary["data_delivered_bytes"] == pytest.approx(100.0)
    assert [item.disposition for item in result.activities] == ["completed", "completed"]
    assert result.deliveries[0].fully_delivered
    assert result.summary["minimum_battery_soc"] >= 0.5


def test_power_shortfall_does_not_credit_interrupted_observation() -> None:
    result = assess_scheduled_resources(
        _schedule(downlink=False), _history(), _specs(initial_soc=0.01, efficiency=1.0e-6),
        activity_power_w={"observation": 10_000.0, "downlink": 20.0},
    )
    activity = result.activities[0]
    assert result.summary["feasibility"] == "infeasible"
    assert activity.disposition == "interrupted"
    assert activity.data_realized_bytes == 0.0
    assert activity.unmet_energy_wh > 0.0
    assert result.deliveries[0].produced_bytes == 0.0
    assert result.deliveries[0].delivered_bytes == 0.0
    assert not result.deliveries[0].fully_delivered


def test_overlapping_fixed_schedule_is_rejected() -> None:
    schedule = _schedule(downlink=False)
    schedule["activities"].append(
        {
            "activity_id": "obs-2", "opportunity_id": "obs-2", "asset_id": "sat-1",
            "kind": "observation", "start_s": 5.0, "end_s": 15.0,
            "data_produced_bytes": 10.0,
        }
    )
    with pytest.raises(ScheduledResourceError, match="overlap"):
        assess_scheduled_resources(
            schedule, _history(), _specs(), activity_power_w={"observation": 10.0, "downlink": 20.0}
        )


def test_identity_attitude_requires_explicit_opt_in() -> None:
    with pytest.raises(ScheduledResourceError, match="attitude evidence"):
        assess_scheduled_resources(
            _schedule(downlink=False), _history(attitude=False), _specs(),
            activity_power_w={"observation": 10.0, "downlink": 20.0},
        )
    result = assess_scheduled_resources(
        _schedule(downlink=False), _history(attitude=False), _specs(),
        activity_power_w={"observation": 10.0, "downlink": 20.0}, attitude_mode="identity",
    )
    assert result.summary["feasibility"] == "feasible"


def test_artifact_round_trip_without_rerunning(tmp_path) -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    output = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    inspected = inspect_scheduled_resource_artifacts(output)
    assert inspected["result_semantic_sha256"] == result.result_semantic_sha256
    assert inspected["summary"]["data_delivered_bytes"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    "filename",
    (
        "scheduled_resources_evidence.json",
        "scheduled_resources_history.json",
        "scheduled_resources_activities.csv",
        "scheduled_resources_manifest.json",
    ),
)
def test_artifact_inspection_rejects_tampering(tmp_path, filename: str) -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    output = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    path = output / filename
    if filename.endswith(".csv"):
        path.write_text(path.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        if filename.endswith("manifest.json"):
            value["asset_id"] = "tampered"
        elif filename.endswith("history.json"):
            value[0]["time_s"] = float(value[0]["time_s"]) + 1.0
        else:
            value["summary"]["event_count"] = int(value["summary"]["event_count"]) + 1
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ScheduledResourceError):
        inspect_scheduled_resource_artifacts(output)


def test_lifecycle_evidence_envelope_has_the_supported_schema() -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    evidence = result.to_evidence()
    assert evidence["schema_version"] == "oel.scheduled_resources_evidence.v1"
    assert evidence["activity_count"] == 2
    assert evidence["completed_activity_count"] == 2
    assert evidence["source_product_sha256s"] == ["a" * 64]
    assert evidence["activities"][0]["opportunity_id"] == "obs-1"
    assert evidence["resource_summary"]["initial_storage_bytes"] == 0.0


def test_initial_storage_is_drained_before_new_observation_data() -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(),
        activity_power_w={"observation": 100.0, "downlink": 20.0},
        initial_storage_bytes=25.0,
    )
    initial = next(item for item in result.deliveries if item.opportunity_id == "__initial_storage__")
    observation = next(item for item in result.deliveries if item.opportunity_id == "obs-1")
    assert initial.delivered_bytes == pytest.approx(25.0)
    assert initial.fully_delivered
    assert observation.delivered_bytes == pytest.approx(75.0)
    assert observation.undelivered_bytes == pytest.approx(25.0)
    assert result.summary["initial_storage_delivered_bytes"] == pytest.approx(25.0)


def test_delivery_deadline_miss_is_explicit_and_not_laundered() -> None:
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(),
        activity_power_w={"observation": 100.0, "downlink": 20.0},
        delivery_deadlines_s={"obs-1": 15.0},
    )
    observation = next(item for item in result.deliveries if item.opportunity_id == "obs-1")
    activity = next(item for item in result.activities if item.opportunity_id == "obs-1")
    assert observation.delivered_bytes == pytest.approx(0.0)
    assert observation.undelivered_bytes == pytest.approx(100.0)
    assert activity.delivery_deadline_s == pytest.approx(15.0)
    assert activity.disposition == "missed"
    assert result.summary["delivery_deadline_miss_count"] == 1
    assert result.summary["feasibility"] == "infeasible"


def test_history_prefix_and_baseline_are_integrated_without_replacement() -> None:
    schedule = _schedule(downlink=False)
    schedule["activities"][0]["start_s"] = 10.0
    schedule["activities"][0]["end_s"] = 20.0
    specs = _specs()
    specs["power"]["baseline_load_w"] = 25.0
    result = assess_scheduled_resources(
        schedule, _history(), specs, activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    idle = next(row for row in result.history if row["time_s"] == pytest.approx(1.0))
    active = next(row for row in result.history if row["time_s"] == pytest.approx(11.0))
    assert idle["active_activity_ids"] == []
    assert idle["load_demand_w"] == pytest.approx(25.0)
    assert active["load_demand_w"] == pytest.approx(125.0)
    assert all(row["time_s"] - row["interval_start_s"] <= 1.0 + 1.0e-12 for row in result.history)
    assert result.activities[0].requested_energy_wh == pytest.approx(100.0 * 10.0 / 3600.0)


def test_activity_before_retained_history_is_rejected() -> None:
    schedule = _schedule(downlink=False)
    schedule["activities"][0]["start_s"] = -1.0
    schedule["activities"][0]["end_s"] = 5.0
    with pytest.raises(ScheduledResourceError, match="outside the retained history"):
        assess_scheduled_resources(
            schedule, _history(), _specs(), activity_power_w={"observation": 10.0, "downlink": 20.0}
        )


def test_user_aggregate_load_schedule_is_rejected_as_ambiguous() -> None:
    specs = _specs()
    specs["power"]["load_schedule"] = [{"time_s": 0.0, "load_w": 50.0}]
    with pytest.raises(ScheduledResourceError, match="load_schedule"):
        assess_scheduled_resources(
            _schedule(downlink=False), _history(), specs,
            activity_power_w={"observation": 10.0, "downlink": 20.0},
        )


def test_named_controlled_load_withholding_interrupts_observation() -> None:
    schedule = _schedule(downlink=False)
    schedule["activities"][0]["resource_load_id"] = "payload"
    specs = _specs()
    specs["thermal"].update(
        initial_temperature_k=290.0,
        heat_capacity_j_k=10.0,
        infrared_emissivity=0.0,
        earth_ir_w_m2=0.0,
    )
    specs["power"]["controlled_loads"] = [{
        "id": "payload",
        "baseline_load_w": 0.0,
        "heat_fraction": 1.0,
        "priority": 10,
        "thermal_control": {
            "node_id": "body",
            "maximum_temperature_k": 290.1,
            "restart_temperature_k": 289.0,
            "response": "suspend",
            "tick_s": 1.0,
        },
    }]
    result = assess_scheduled_resources(
        schedule, _history(), specs, activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    activity = result.activities[0]
    assert activity.disposition == "interrupted"
    assert activity.data_realized_bytes == 0.0
    assert activity.served_duration_s < activity.requested_duration_s
    assert any(
        row.get("resource_load.payload.load_served_w", 0.0) == pytest.approx(0.0)
        for row in result.history
        if row["time_s"] >= 1.0
    )


def test_trajectory_event_is_closed_pre_event_and_reopened_post_event() -> None:
    history = _history()
    velocity = history.velocity_eci_km_s.copy()
    velocity[2] = [0.0, 8.0, 0.0]
    event = TrajectoryEvent(
        event_id="burn-1",
        object_id="sat-1",
        sample_index=2,
        time_s=20.0,
        kind="impulsive_maneuver",
        frame="eci",
        pre_state_eci=(7000.0, 150.0, 0.0, 0.0, 7.5, 0.0),
        post_state_eci=(7000.0, 150.0, 0.0, 0.0, 8.0, 0.0),
        delta_v_eci_m_s=(0.0, 500.0, 0.0),
    )
    history = replace(history, velocity_eci_km_s=velocity, events=(event,))
    result = assess_scheduled_resources(
        _schedule(), history, _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    assert any(row["time_s"] == pytest.approx(20.0) for row in result.history)
    assert any(row["interval_start_s"] == pytest.approx(20.0) for row in result.history)


def test_delivery_deadline_is_enforced_in_time_order() -> None:
    schedule = _schedule()
    schedule["activities"][0]["delivery_deadline_s"] = 15.0
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    assert result.activities[0].delivery_deadline_s == pytest.approx(15.0)
    assert result.summary["delivery_deadline_miss_count"] == 1
    assert result.summary["data_delivered_bytes"] == pytest.approx(0.0)
    assert not result.deliveries[0].fully_delivered
    assert any(row["time_s"] == pytest.approx(15.0) for row in result.history)


@pytest.mark.parametrize("initial_storage", [0.0, 25.0])
def test_observation_id_cannot_be_confused_with_initial_storage(tmp_path, initial_storage):
    schedule = _schedule()
    schedule["activities"][0].update(opportunity_id="__initial_storage__", delivery_deadline_s=15.0)
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 10.0, "downlink": 2.0},
        initial_storage_bytes=initial_storage,
    )
    # The downlink ends too late for the observation but can drain preloaded data.
    assert result.summary["data_produced_bytes"] == 100.0
    assert result.summary["initial_storage_delivered_bytes"] == initial_storage
    assert result.summary["data_undelivered_bytes"] == 100.0
    assert result.summary["missed_activity_count"] == 1
    assert result.activities[0].disposition == "missed"
    assert len({row.opportunity_id for row in result.deliveries}) == len(result.deliveries)
    assert result.deliveries[-1].opportunity_id == "__initial_storage__"
    path = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    assert inspect_scheduled_resource_artifacts(path)["summary"] == result.summary
