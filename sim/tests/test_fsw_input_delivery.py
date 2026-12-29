from __future__ import annotations

import json
from copy import copy
from dataclasses import replace

import pytest

from sim.flight_software import (
    ActuatorTelemetryPayload,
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


def test_filtered_delivery_shares_insertions_and_partial_drains_with_shallow_copy() -> None:
    pilot = frozenset({InputKind.PILOT_INPUT})
    queue = InputDeliveryQueue()
    first = _event("pilot", 1, 4)
    queue.enqueue(first)
    queue.enqueue(_event("pilot", 2, 9))
    assert queue.next_delivery_time_ns_for(pilot) == 400
    alias = copy(queue)
    assert alias.deliver_due(400) == (first,)
    assert queue.next_delivery_time_ns_for(pilot) == 900

    alias.enqueue(_event("pilot", 3, 12))
    assert queue.next_delivery_time_ns_for(pilot) == 900
    alias.enqueue(_event("pilot", 4, 6))
    assert queue.next_delivery_time_ns_for(pilot) == 600


def test_delivery_aliases_share_order_clock_and_checkpoint() -> None:
    queue = InputDeliveryQueue()
    alias = copy(queue)
    event = _event("pilot", 1, 4)
    alias.enqueue(event)
    other_clock = replace(event, delivery_time=replace(event.delivery_time, reset_counter=1))
    with pytest.raises(ValueError, match="not directly comparable"):
        queue.enqueue(other_clock)
    queue.enqueue(_event("pilot", 2, 4))
    state = queue.snapshot_state()
    assert state == alias.snapshot_state()
    assert state["insertion"] == 2
    restored = InputDeliveryQueue()
    restored.restore_state(json.loads(json.dumps(state)))
    assert restored.deliver_due(400) == alias.deliver_due(400) == (event, _event("pilot", 2, 4))
    assert queue.deliver_due(400) == ()
    with pytest.raises(ValueError, match="not directly comparable"):
        queue.enqueue(other_clock)


def test_filtered_delivery_detaches_lookup_when_restoring_a_shallow_copy() -> None:
    pilot = frozenset({InputKind.PILOT_INPUT})
    source = InputDeliveryQueue()
    source.enqueue(_event("pilot", 1, 4))
    source.enqueue(_event("pilot", 2, 9))
    original = InputDeliveryQueue()
    restored = copy(original)
    restored.restore_state(source.snapshot_state())
    assert restored.next_delivery_time_ns_for(pilot) == 400
    original.enqueue(_event("other", 1, 2))
    assert original.next_delivery_time_ns_for(pilot) == 200
    assert restored.next_delivery_time_ns_for(pilot) == 400


@pytest.mark.parametrize("restored", [False, True])
def test_filtered_delivery_comparator_reads_current_minimum_during_pop(restored: bool) -> None:
    queue = InputDeliveryQueue()
    pilot = frozenset({InputKind.PILOT_INPUT})
    seen = []

    class Order(int):
        def __lt__(self, other):
            seen.append(queue.next_delivery_time_ns_for(pilot))
            return int.__lt__(self, other)

    for i, tick in enumerate((1, 2, 2, 3, 4)):
        queue.enqueue(_event("pilot", i, tick), transport_order=Order(i))
    if restored:
        state = queue.snapshot_state()
        queue = InputDeliveryQueue()
        queue.restore_state(state)
    seen.clear()
    assert queue.next_delivery_time_ns_for(pilot) == 100
    # While the equal-time siblings are compared, the 400 ns item is at the root.
    queue.deliver_due(100)
    assert seen and all(due == 200 for due in seen)
    assert queue.next_delivery_time_ns_for(pilot) == 200


def test_filtered_delivery_comparator_sees_new_match_during_push() -> None:
    queue = InputDeliveryQueue()
    pilot = frozenset({InputKind.PILOT_INPUT})
    seen = []

    class Source(str):
        def __lt__(self, other):
            seen.append(queue.next_delivery_time_ns_for(pilot))
            return str.__lt__(self, other)

    for i, tick in enumerate((1, 2)):
        queue.enqueue(replace(
            _event("wheel", i, tick), kind=InputKind.ACTUATOR_TELEMETRY, payload=ActuatorTelemetryPayload("wheel", ())
        ))
    assert queue.next_delivery_time_ns_for(pilot) is None
    # The new pilot packet is already present during the equal-time comparison.
    queue.enqueue(_event(Source("pilot"), 2, 1))
    assert seen and all(due == 100 for due in seen)
    assert queue.next_delivery_time_ns_for(pilot) == 100


def test_failed_enqueue_rolls_back_partial_sift_for_shared_queue() -> None:
    class BrokenOrder(int):
        def __lt__(self, other):
            raise TypeError("packet comparison failed")

    queue = InputDeliveryQueue()
    alias = copy(queue)
    events = tuple(_event("pilot", i, tick) for i, tick in enumerate((5, 8, 9)))
    for event in events:
        queue.enqueue(event)
    before = queue.snapshot_state()
    # The rejected packet passes the 800 ns parent before comparing with the root.
    with pytest.raises(TypeError, match="packet comparison failed"):
        alias.enqueue(_event("rejected", 3, 5), transport_order=BrokenOrder(0))
    assert queue.snapshot_state() == alias.snapshot_state() == before
    replacement = _event("replacement", 3, 6)
    alias.enqueue(replacement)
    restored = InputDeliveryQueue()
    restored.restore_state(json.loads(json.dumps(queue.snapshot_state())))
    assert restored.deliver_due(900) == queue.deliver_due(900) == (events[0], replacement, *events[1:])


def test_failed_first_enqueue_does_not_bind_clock_domain() -> None:
    queue = InputDeliveryQueue()
    event = _event("pilot", 0, 1)
    with pytest.raises(AttributeError):
        queue.enqueue(replace(event, packet_id=None))
    assert queue.snapshot_state() == InputDeliveryQueue().snapshot_state()
    other = replace(event, delivery_time=replace(event.delivery_time, reset_counter=1))
    queue.enqueue(other)
    assert queue.deliver_due(100) == (other,)


def test_filtered_delivery_scans_after_failed_heap_pop() -> None:
    class BrokenOrder(str):
        def __lt__(self, other):
            raise TypeError("packet comparison failed")

    queue = InputDeliveryQueue()
    pilot = frozenset({InputKind.PILOT_INPUT})
    # The equal-time siblings are compared for the first time on removal.
    for i, tick in enumerate((1, 2, 2, 3, 4)):
        queue.enqueue(_event(BrokenOrder(str(i)), i, tick))
    assert queue.next_delivery_time_ns_for(pilot) == 100
    with pytest.raises(TypeError, match="packet comparison failed"):
        queue.deliver_due(100)
    assert queue.next_delivery_time_ns_for(pilot) == 200


def test_delivery_retry_repairs_order_after_failed_pop() -> None:
    class UnavailableOrder(str):
        unavailable = True

        def __lt__(self, other):
            if self.unavailable:
                raise TypeError("packet comparison unavailable")
            return str.__lt__(self, other)

    queue = InputDeliveryQueue()
    alias = copy(queue)
    events = tuple(_event(UnavailableOrder(str(i)), i, tick) for i, tick in enumerate((1, 2, 2, 3, 4)))
    for event in events:
        queue.enqueue(event)
    with pytest.raises(TypeError, match="packet comparison unavailable"):
        alias.deliver_due(100)
    assert queue.next_delivery_time_ns == 200
    assert queue.deliver_due(199) == ()
    with pytest.raises(TypeError, match="packet comparison unavailable"):
        queue.deliver_due(200)
    UnavailableOrder.unavailable = False
    assert alias.deliver_due(200) == events[1:3]
    assert queue.deliver_due(400) == events[3:]


def test_filtered_delivery_preserves_custom_filter_errors() -> None:
    class InvalidFilter(frozenset):
        def __contains__(self, item):
            raise StopIteration

    queue = InputDeliveryQueue()
    queue.enqueue(_event("pilot", 1, 4))
    queue.enqueue(_event("pilot", 2, 9))
    with pytest.raises(RuntimeError, match="generator raised StopIteration"):
        queue.next_delivery_time_ns_for(InvalidFilter({InputKind.PILOT_INPUT}))


def test_filtered_delivery_handles_mutable_filters_and_dynamic_packet_kinds() -> None:
    queue = InputDeliveryQueue()
    queue.enqueue(_event("pilot", 1, 4))
    queue.enqueue(_event("pilot", 2, 9))
    mutable = {InputKind.PILOT_INPUT}
    assert queue.next_delivery_time_ns_for(mutable) == 400
    mutable.clear()
    mutable.add(InputKind.MEASUREMENT)
    assert queue.next_delivery_time_ns_for(mutable) is None

    class DynamicPacket:
        packet_id = PacketId("external", "boot", 3)
        delivery_time = ClockTag("clock", 1, 100, ClockScale.ONBOARD)
        kind = InputKind.MEASUREMENT

    pilot = frozenset({InputKind.PILOT_INPUT})
    assert queue.next_delivery_time_ns_for(pilot) == 400
    packet = DynamicPacket()
    copy(queue).enqueue(packet)
    assert queue.next_delivery_time_ns_for(pilot) == 400
    packet.kind = InputKind.PILOT_INPUT
    assert queue.next_delivery_time_ns_for(pilot) == 100


def test_filtered_delivery_tracks_earlier_insertions_and_partial_drains() -> None:
    queue = InputDeliveryQueue()
    pilot = frozenset({InputKind.PILOT_INPUT})
    actuator = frozenset({InputKind.ACTUATOR_TELEMETRY})
    telemetry = replace(
        _event("wheel", 0, 1), kind=InputKind.ACTUATOR_TELEMETRY, payload=ActuatorTelemetryPayload("wheel", ())
    )
    queue.enqueue(telemetry)
    queue.enqueue(replace(telemetry, packet_id=PacketId("wheel", "boot", 1)))
    assert queue.next_delivery_time_ns_for(pilot) is None
    future = _event("pilot", 1, 9)
    early = _event("pilot", 2, 3)
    queue.enqueue(future)
    assert queue.next_delivery_time_ns_for(pilot) == 900
    queue.enqueue(early)
    assert queue.next_delivery_time_ns_for(pilot) == 300
    assert queue.next_delivery_time_ns_for(actuator) == 100
    assert queue.next_delivery_time_ns_for(frozenset()) is None
    assert queue.next_delivery_time_ns_for(pilot) == 300

    restored = InputDeliveryQueue()
    restored.restore_state(queue.snapshot_state())
    for owner in (queue, restored):
        assert owner.next_delivery_time_ns_for(pilot) == 300
        assert owner.deliver_due(99) == ()
        assert len(owner.deliver_due(100)) == 2
        assert owner.next_delivery_time_ns_for(actuator) is None
        assert owner.next_delivery_time_ns_for(pilot) == 300
        assert owner.deliver_due(300) == (early,)
        assert owner.next_delivery_time_ns_for(pilot) == 900
        assert owner.deliver_due(900) == (future,)
        assert owner.next_delivery_time_ns_for(pilot) is None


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
