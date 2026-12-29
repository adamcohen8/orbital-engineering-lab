from __future__ import annotations

import json
import math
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


@pytest.mark.parametrize("backend", [None, "rust", "python"])
def test_power_shortfall_does_not_credit_interrupted_observation(monkeypatch, backend) -> None:
    from sim import rust_spacecraft_backend

    specs = _specs(initial_soc=0.01, efficiency=1.0e-6)
    if backend is None:
        del specs["numeric_backend"]
    else:
        specs["numeric_backend"] = backend
    calls = []
    native = rust_spacecraft_backend.advance

    def observed(*args, **kwargs):
        calls.append(args[0].numeric_backend)
        return native(*args, **kwargs)

    monkeypatch.setattr(rust_spacecraft_backend, "advance", observed)
    result = assess_scheduled_resources(
        _schedule(downlink=False), _history(), specs,
        activity_power_w={"observation": 10_000.0, "downlink": 20.0},
    )
    activity = result.activities[0]
    assert set(calls) == (set() if backend == "python" else {"rust"})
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


@pytest.mark.parametrize("field, incorrect", [
    ("feasibility", "feasible"),
    ("completed_activity_count", 2),
    ("interrupted_activity_count", 1),
    ("missed_activity_count", 0),
    ("delivery_deadline_miss_count", 0),
    ("delivery_deadline_miss_count", True),
    ("resource_sample_count", 0),
])
def test_inspection_reconciles_outcomes_even_with_matching_receipts(tmp_path, field, incorrect):
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        delivery_deadlines_s={"obs-1": 15.0},
    )
    assert result.activities[0].disposition == "missed"
    # Write through the normal serializer so every receipt and digest is current.
    changed = replace(result, summary={**result.summary, field: incorrect})
    output = write_scheduled_resource_artifacts(changed, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match=field):
        inspect_scheduled_resource_artifacts(output)


@pytest.mark.parametrize("change, error", [
    ({"delivery_time_s": 31.0}, "after its deadline"),
    ({"delivery_time_s": 5.0}, "before production"),
    ({"delivery_time_s": 25.0}, "downlink"),
    ({"fully_delivered": False}, "fully_delivered"),
    ({"delivery_time_s": None}, "delivery time"),
    ({"delivery_deadline_s": None}, "source"),
    ({"delivery_deadline_s": 31.0}, "source"),
    ({"opportunity_id": "dl-1"}, "source"),
    ({"produced_bytes": 101.0}, "source"),
])
def test_inspection_binds_delivery_to_observation_and_deadline(tmp_path, change, error):
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        delivery_deadlines_s={"obs-1": 30.0},
    )
    packet, = result.deliveries
    assert packet.delivery_time_s == packet.delivery_deadline_s == 30.0
    changed = replace(result, deliveries=(replace(packet, **change),))
    if "produced_bytes" in change:
        # Even matching aggregate totals cannot override the observation.
        changed = replace(changed, summary={**result.summary, "data_produced_bytes": 101.0})
    output = write_scheduled_resource_artifacts(changed, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match=error):
        inspect_scheduled_resource_artifacts(output)


@pytest.mark.parametrize("initial, produced, delivered, remaining", [
    (0.0, 100.0, 1.0, 0.0),  # fully delivered with 99 bytes missing
    (0.0, 1.0e12, 1.0e12 - 1.0, 0.0),  # a relative tolerance would hide a byte
    (0.0, 100.0, 101.0, -1.0),
    (0.0, 100.0, -1.0, 101.0),
    (100.0, 100.0, 1.0, 0.0),  # preloaded packet must also balance
])
def test_inspection_checks_packet_balance_even_with_agreeing_totals(
    tmp_path, initial, produced, delivered, remaining,
):
    schedule = _schedule()
    observation, link = schedule["activities"]
    observation.update(data_produced_bytes=produced)
    link.update(data_downlinked_bytes=produced)
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        initial_storage_bytes=initial, delivery_deadlines_s={"obs-1": 30.0} if delivered >= 0 else None,
    )
    packet, *rest = result.deliveries
    changed = replace(
        packet, delivered_bytes=delivered, undelivered_bytes=remaining,
        delivery_time_s=30.0 if delivered > 0 else None, fully_delivered=remaining <= 0,
    )
    stored = remaining + sum(item.undelivered_bytes for item in rest)
    summary = {
        **result.summary, "data_delivered_bytes": delivered, "data_undelivered_bytes": stored,
        "final_storage_bytes": stored, "initial_storage_delivered_bytes": delivered if initial else 0.0,
    }
    result = replace(result, deliveries=(changed, *rest), summary=summary)
    output = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match="packet balance"):
        inspect_scheduled_resource_artifacts(output)


def test_inspection_allows_roundoff_from_multiple_fractional_transfers(tmp_path):
    schedule = _schedule()
    observation, link = schedule["activities"]
    observation.update(data_produced_bytes=1.0e9)
    schedule["activities"] = [observation] + [
        dict(link, activity_id=str(i), opportunity_id=str(i), start_s=10.0+i, end_s=11.0+i,
             data_downlinked_bytes=0.1) for i in range(20)
    ]
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
    )
    packet, = result.deliveries
    assert packet.delivered_bytes + packet.undelivered_bytes != packet.produced_bytes
    output = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    assert inspect_scheduled_resource_artifacts(output)["summary"] == result.summary


@pytest.mark.parametrize("field", ["final_storage_bytes", "initial_storage_delivered_bytes"])
def test_inspection_reconciles_storage_summary_with_packets(tmp_path, field):
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        initial_storage_bytes=25.0,
    )
    changed = replace(result, summary={**result.summary, field: 0.0})
    output = write_scheduled_resource_artifacts(changed, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match=field):
        inspect_scheduled_resource_artifacts(output)


def test_inspection_binds_observation_to_explicit_deadline(tmp_path):
    def assess(deadline):
        return assess_scheduled_resources(
            _schedule(), _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
            delivery_deadlines_s={"obs-1": deadline},
        )

    missed, on_time = assess(15.0), assess(30.0)
    # Replace both ledgers together, retaining the original problem binding.
    keys = ("delivery_deadlines_s", "resource_problem_sha256", "problem_semantic_sha256")
    summary = {**on_time.summary, **{key: missed.summary[key] for key in keys}}
    changed = replace(missed, activities=on_time.activities, deliveries=on_time.deliveries, summary=summary)
    output = write_scheduled_resource_artifacts(changed, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match="deadline override"):
        inspect_scheduled_resource_artifacts(output)


def test_inspection_preserves_inline_deadline_over_default(tmp_path):
    schedule = _schedule()
    schedule["activities"][0]["delivery_deadline_s"] = 30.0
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        default_delivery_deadline_s=15.0,
    )
    output = write_scheduled_resource_artifacts(result, tmp_path / "evidence")
    inspected = inspect_scheduled_resource_artifacts(output)
    assert inspected["summary"]["feasibility"] == "feasible"
    assert inspected["deliveries"][0]["delivery_deadline_s"] == 30.0


def test_inspection_checks_missed_opportunities_against_packets(tmp_path):
    result = assess_scheduled_resources(
        _schedule(), _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0},
        delivery_deadlines_s={"obs-1": 15.0},
    )
    observation, link = result.activities
    changed = replace(result, activities=(
        replace(observation, disposition="completed"), replace(link, disposition="missed"),
    ))
    output = write_scheduled_resource_artifacts(changed, tmp_path / "evidence")
    with pytest.raises(ScheduledResourceError, match="missed opportunities"):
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


@pytest.mark.parametrize("initial, volume, transfer, delivered", [
    (1_000_000.0, 100.1, 1_000_100.1, True),
    (100_000_000.0, 100.1, 100_000_100.1, True),
    (1_000_000.0, 100.1, 1_000_100.09, False),
    (0.0, 100.0, 100.0 - 1e-10, False),
])
def test_fifo_packet_completion_and_deadline_agree(initial, volume, transfer, delivered):
    schedule = _schedule()
    schedule["activities"][0].update(data_produced_bytes=volume, delivery_deadline_s=30.0)
    schedule["activities"][1]["data_downlinked_bytes"] = transfer
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), initial_storage_bytes=initial,
        activity_power_w={"observation": 1.0, "downlink": 2.0},
    )
    packet = result.deliveries[-1]
    assert packet.fully_delivered is delivered
    assert (packet.undelivered_bytes == 0.0) is delivered
    assert result.summary["delivery_deadline_miss_count"] == int(not delivered)
    assert result.activities[0].disposition == ("completed" if delivered else "missed")


@pytest.mark.parametrize("initial, sizes, transfer, next_size, capacity, accepted", [
    # Debiting a rounded total would reject this observation by one ULP.
    (1_000_000.0, (0.3,), 500_000.0, 500_000.3, 1_000_000.6, True),
    # A reportable completion can leave real bytes below the tolerance.
    (0.0, (10.0,), 10.0 - 8.0e-13, 10.0 + 5.0e-13, 10.0, False),
    # A running total would lose both single bytes before the large packet drains.
    (2.0**53, (1.0, 1.0), 2.0**53, 2.0**53, 2.0**53, False),
])
def test_fifo_capacity_preserves_packet_order(initial, sizes, transfer, next_size, capacity, accepted):
    schedule = _schedule()
    schedule["resource_summary"] = {
        "sat-1": {"initial_storage_bytes": initial, "storage_capacity_bytes": capacity}
    }
    observation, link = schedule["activities"]
    observation.update(data_produced_bytes=sizes[0])
    link.update(data_downlinked_bytes=transfer)
    if len(sizes) == 2:
        schedule["activities"].append(
            dict(observation, activity_id="extra", opportunity_id="extra", start_s=10.0, end_s=20.0,
                 data_produced_bytes=sizes[1])
        )
    schedule["activities"].append(
        dict(observation, activity_id="last", opportunity_id="last", start_s=30.0, end_s=40.0,
             data_produced_bytes=next_size)
    )
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), initial_storage_bytes=initial,
        activity_power_w={"observation": 1.0, "downlink": 2.0},
    )
    assert result.activities[-1].data_realized_bytes == (next_size if accepted else 0.0)
    assert result.activities[-1].limiting_reason == (None if accepted else "storage_capacity")


@pytest.mark.parametrize("link_end, delivered", [
    (10_000.0, True),
    (math.nextafter(10_000.0, math.inf), False),  # 1.819 ps after the deadline
])
def test_fifo_deadline_compares_elapsed_time_at_large_epochs(tmp_path, link_end, delivered):
    history = _history()
    schedule = _schedule()
    observation, link = schedule["activities"]
    observation.update(start_s=9970.0, end_s=9980.0, delivery_deadline_s=10_000.0)
    link.update(start_s=9990.0, end_s=link_end)
    result = assess_scheduled_resources(
        schedule, replace(history, times_s=history.times_s + 9970.0), _specs(),
        activity_power_w={"observation": 1.0, "downlink": 2.0},
    )
    assert result.deliveries[0].fully_delivered is delivered
    assert result.deliveries[0].delivery_time_s == (link_end if delivered else None)
    assert result.summary["delivery_deadline_miss_count"] == int(not delivered)
    assert result.summary["feasibility"] == ("feasible" if delivered else "infeasible")
    output = write_scheduled_resource_artifacts(result, tmp_path / "packet")
    assert inspect_scheduled_resource_artifacts(output)["summary"] == result.summary


@pytest.mark.parametrize("error", ["must not precede", "overlap", "outside the retained history"])
def test_scheduled_time_bounds_reject_one_step_beyond_tolerance(error):
    history = _history()
    schedule = _schedule()
    observation, link = schedule["activities"]
    observation.update(start_s=9970.0, end_s=9980.0)
    link.update(start_s=9990.0, end_s=10_000.0)
    if error == "must not precede":
        observation["delivery_deadline_s"] = math.nextafter(9980.0, -math.inf)
    elif error == "overlap":
        link["start_s"] = math.nextafter(9980.0, -math.inf)
    else:
        observation["delivery_deadline_s"] = math.nextafter(10_010.0, math.inf)
    with pytest.raises(ScheduledResourceError, match=error):
        assess_scheduled_resources(
            schedule, replace(history, times_s=history.times_s + 9970.0), _specs(),
            activity_power_w={"observation": 1.0, "downlink": 2.0},
        )


def test_fifo_deadline_does_not_discard_an_eligible_link_within_overlap_tolerance():
    schedule = _schedule()
    observation, link = schedule["activities"]
    observation.update(end_s=1.0, delivery_deadline_s=1.0)
    # This link ends outside the deadline tolerance, but the next one ends
    # just inside it. Their sub-picosecond overlap is accepted by the owner.
    link.update(start_s=1.0, end_s=1.0 + 1.2e-12)
    last_end = 1.0 + 0.9e-12
    schedule["activities"].append(
        dict(link, activity_id="last", opportunity_id="last", start_s=1.0 + 0.3e-12, end_s=last_end)
    )
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0}
    )
    assert result.deliveries[0].fully_delivered
    assert result.deliveries[0].delivery_time_s == last_end


@pytest.mark.parametrize("partial", [1.0, 1.25])
def test_fifo_expired_packet_still_occupies_storage_after_other_packets_drain(partial):
    schedule = _schedule()
    schedule["resource_summary"] = {
        "sat-1": {"initial_storage_bytes": 0.0, "storage_capacity_bytes": 10.0}
    }
    obs, link = schedule["activities"]

    def row(template, i, **fields):
        return dict(template, activity_id=str(i), opportunity_id=str(i),
                    start_s=i * 4.0, end_s=(i + 1) * 4.0, **fields)

    schedule["activities"] = [
        row(obs, 0, data_produced_bytes=4.0, delivery_deadline_s=5.0),
        row(obs, 1, data_produced_bytes=6.0),
        row(link, 2, data_downlinked_bytes=partial),
        row(obs, 3, data_produced_bytes=2.0),  # refused while the second packet remains
        row(link, 4, data_downlinked_bytes=10.0),
        row(obs, 5, data_produced_bytes=7.0),  # expired packet still occupies four bytes
        row(obs, 6, data_produced_bytes=6.0),
        row(link, 7, data_downlinked_bytes=6.0),
    ]
    result = assess_scheduled_resources(
        schedule, _history(), _specs(), activity_power_w={"observation": 1.0, "downlink": 2.0}
    )
    assert result.activities[0].disposition == "missed"
    assert result.activities[3].limiting_reason == result.activities[5].limiting_reason == "storage_capacity"
    assert [item.delivered_bytes for item in result.deliveries] == [0.0, 6.0, 0.0, 0.0, 6.0]
    assert [item.delivery_time_s for item in result.deliveries] == [None, 20.0, None, None, 32.0]
    assert result.summary["storage_peak_bytes"] == 10.0
    assert result.summary["final_storage_bytes"] == 4.0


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


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_thermal_trip_time_is_committed_control_action(backend):
    schedule = _schedule(downlink=False)
    schedule["activities"][0]["resource_load_id"] = "payload"
    specs = _specs(efficiency=0.0)
    specs["numeric_backend"] = backend
    specs["power"].update(discharge_efficiency=1.0, controlled_loads=[{
        "id": "payload", "thermal_control": {
            "maximum_temperature_k": 295.0, "response": "suspend", "tick_s": 3.0,
        },
    }])
    specs["thermal"].update(heat_capacity_j_k=10.0, infrared_emissivity=0.0)
    result = assess_scheduled_resources(
        schedule, _history(), specs, activity_power_w={"observation": 100.0, "downlink": 20.0}
    )
    trip = result.history[-1]["resource_events"][0]
    assert trip["detail_json"]["threshold_time_s"] == pytest.approx(0.5)
    activity = result.activities[0]
    assert activity.served_duration_s == 3.0
    assert activity.limiting_event == "thermal_trip"
    assert activity.limiting_time_s == trip["time_s"] == 3.0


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


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("capacity, accepted", [(100.0, False), (200.0, True)])
def test_failed_downlink_does_not_free_recorder_space(backend, capacity, accepted):
    schedule = _schedule()
    schedule["resource_summary"] = {
        "sat-1": {"initial_storage_bytes": 0.0, "storage_capacity_bytes": capacity}
    }
    first, link = schedule["activities"]
    link.update(start_s=10.0, end_s=20.0)
    schedule["activities"].extend([
        dict(first, activity_id="obs-2", opportunity_id="obs-2", start_s=20.0, end_s=30.0),
        dict(link, activity_id="dl-2", opportunity_id="dl-2", start_s=30.0, end_s=40.0),
    ])
    specs = _specs(efficiency=0.0)
    specs["numeric_backend"] = backend
    specs["power"]["controlled_loads"] = [{
        "id": "priority", "priority": 1,
        "load_schedule": [{"time_s": 10.0, "load_w": 1000.0}, {"time_s": 20.0, "load_w": 0.0}],
    }]
    result = assess_scheduled_resources(
        schedule, _history(), specs, activity_power_w={"observation": 20.0, "downlink": 40.0}
    )
    assert result.activities[1].limiting_reason == "unmet_power"
    second = result.activities[2]
    assert second.served_energy_wh == pytest.approx(200.0 / 3600.0)
    assert second.disposition == ("completed" if accepted else "interrupted")
    assert second.limiting_reason == (None if accepted else "storage_capacity")
    assert second.limiting_time_s == (None if accepted else 30.0)
    assert second.data_realized_bytes == (100.0 if accepted else 0.0)
    assert result.deliveries[0].fully_delivered and result.deliveries[0].delivery_time_s == 40.0
    assert result.deliveries[1].produced_bytes == second.data_realized_bytes
    assert result.summary["storage_peak_bytes"] == capacity
    assert result.summary["data_produced_bytes"] == capacity
    assert result.summary["final_storage_bytes"] == second.data_realized_bytes


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("shortfall", [0.0, 1.0])
def test_full_service_downlink_preserves_recorder_capacity_on_decimal_grid(backend, shortfall):
    schedule = _schedule()
    volume = 1_000_000_000.0
    schedule["resource_summary"] = {
        "sat-1": {"initial_storage_bytes": 0.0, "storage_capacity_bytes": volume}
    }
    first, link = schedule["activities"]
    first.update(end_s=0.3, data_produced_bytes=volume, delivery_deadline_s=32.9)
    link.update(start_s=0.3, end_s=32.9, data_downlinked_bytes=volume - shortfall)
    schedule["activities"].append(dict(
        first, activity_id="obs-2", opportunity_id="obs-2", start_s=32.9, end_s=40.0, delivery_deadline_s=None,
    ))
    specs = _specs()
    specs["numeric_backend"] = backend
    result = assess_scheduled_resources(
        schedule, _history(), specs, activity_power_w={"observation": 10.0, "downlink": 1.0}
    )
    downlink, second = result.activities[1:]
    assert downlink.unmet_energy_wh == 0.0
    assert downlink.served_duration_s == downlink.requested_duration_s
    assert downlink.service_fraction == 1.0
    assert result.deliveries[0].undelivered_bytes == shortfall
    assert result.summary["delivery_deadline_miss_count"] == int(shortfall > 0.0)
    assert second.limiting_reason == ("storage_capacity" if shortfall else None)
    assert second.data_realized_bytes == (0.0 if shortfall else volume)
    assert result.summary["feasibility"] == ("infeasible" if shortfall else "feasible")
