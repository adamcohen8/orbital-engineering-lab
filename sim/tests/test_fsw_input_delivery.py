from __future__ import annotations

import json
from dataclasses import replace

import pytest

from sim.flight_software import (
    ClockScale,
    ClockTag,
    FlightSoftwareInputBatch,
    FrameId,
    GyroMeasurement,
    InputEvent,
    InputKind,
    MeasurementEvent,
    PacketId,
    PilotInputPayload,
    Quality,
)
from sim.flight_software.delivery import InputDeliveryQueue
from sim.sensors.event_source import PhysicalSensorEventSource


def _event(source: str, sequence: int, delivery_tick: int) -> InputEvent:
    source_time = ClockTag("clock", 0, 100, ClockScale.ONBOARD)
    delivery_time = ClockTag("clock", delivery_tick, 100, ClockScale.ONBOARD)
    return InputEvent(
        PacketId(source, "boot", sequence),
        InputKind.PILOT_INPUT,
        source_time,
        delivery_time,
        Quality(),
        PilotInputPayload("profile"),
    )


def test_delivery_queue_resolves_modeled_order_then_packet_identity() -> None:
    queue = InputDeliveryQueue()
    queue.enqueue(_event("z", 1, 5))
    queue.enqueue(_event("a", 2, 5))
    queue.enqueue(_event("explicit", 8, 5), transport_order=0)
    assert queue.deliver_due(499) == ()
    delivered = queue.deliver_due(500)
    assert [(event.packet_id.source_id, event.packet_id.sequence) for event in delivered] == [
        ("explicit", 8),
        ("a", 2),
        ("z", 1),
    ]


def test_drained_delivery_checkpoint_preserves_clock_domain() -> None:
    queue = InputDeliveryQueue()
    event = _event("source", 0, 5)
    queue.enqueue(event)
    assert queue.deliver_due(500) == (event,)

    restored = InputDeliveryQueue()
    restored.restore_state(json.loads(json.dumps(queue.snapshot_state())))
    other_clock_event = replace(event, delivery_time=replace(event.delivery_time, reset_counter=1))
    with pytest.raises(ValueError, match="not directly comparable"):
        restored.enqueue(other_clock_event)
    restored.enqueue(event)
    assert restored.deliver_due(500) == (event,)


@pytest.mark.parametrize("legacy", [False, True])
def test_delivery_checkpoint_preserves_pending_order(legacy: bool) -> None:
    queue = InputDeliveryQueue()
    last = _event("a", 0, 5)
    first = _event("z", 0, 5)
    queue.enqueue(last)
    queue.enqueue(first, transport_order=0)
    state = json.loads(json.dumps(queue.snapshot_state()))
    if legacy:
        del state["clock_reference"]

    restored = InputDeliveryQueue()
    restored.restore_state(state)
    assert restored.deliver_due(500) == (first, last)


@pytest.mark.parametrize(
    ("corruption", "error"),
    [("timestamp", "ordering key"), ("clock_domain", "not directly comparable")],
)
def test_invalid_delivery_checkpoint_preserves_fresh_queue(corruption: str, error: str) -> None:
    queue = InputDeliveryQueue()
    first = _event("source", 0, 5)
    last = _event("source", 1, 6)
    queue.enqueue(first)
    queue.enqueue(last)
    state = json.loads(json.dumps(queue.snapshot_state()))
    second_entry = state["queued"][1]
    if corruption == "timestamp":
        second_entry["key"][0] += 1
    else:
        second_entry["event"]["delivery_time"]["clock_id"] = "other"

    restored = InputDeliveryQueue()
    with pytest.raises(ValueError, match=error):
        restored.restore_state(state)
    assert restored.next_delivery_time_ns is None
    restored.restore_state(queue.snapshot_state())
    assert restored.deliver_due(600) == (first, last)


def test_empty_task_release_batch_is_valid_and_does_not_invent_inputs() -> None:
    invocation_time = ClockTag("clock", 10, 100, ClockScale.ONBOARD)
    batch = FlightSoftwareInputBatch("sat", 3, invocation_time, ())
    assert batch.events == ()


def test_missing_sensor_sample_does_not_suppress_another_sensor_packet() -> None:
    time = ClockTag("clock", 1, 100, ClockScale.ONBOARD)
    missing_source = PhysicalSensorEventSource("missing", "boot")
    gyro_source = PhysicalSensorEventSource("gyro", "boot")
    assert missing_source.packetize(None, source_time=time, delivery_time=time) is None
    measurement = MeasurementEvent(
        "gyro",
        "gyro.v1",
        time,
        FrameId("OEL/SENSOR/sat/gyro", "v1"),
        GyroMeasurement((0.0, 0.0, 0.0)),
    )
    gyro_event = gyro_source.packetize(measurement, source_time=time, delivery_time=time)
    assert gyro_event is not None
    queue = InputDeliveryQueue()
    queue.enqueue(gyro_event)
    assert queue.deliver_due(100) == (gyro_event,)
