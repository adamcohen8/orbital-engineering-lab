from __future__ import annotations

from dataclasses import replace

import numpy as np

from sim.flight_software import (
    ActuatorTelemetryPayload,
    AttitudeReferenceFlightSoftwareStack,
    DataValidity,
    InputEvent,
    InputKind,
    ModeledFaultIndicationPayload,
    PacketId,
    Quality,
    TelemetryField,
    canonical_json_bytes,
    canonical_loads,
)
from sim.tests.fsw_v2_helpers import BOOT_ID, attitude_config, batch, boot_event, clock, ideal_event


def _fault(sequence: int, tick: int, component: str, *, active: bool) -> InputEvent:
    time = clock(tick)
    return InputEvent(
        PacketId("fault-monitor", BOOT_ID, sequence),
        InputKind.MODELED_FAULT_INDICATION,
        time,
        time,
        Quality(),
        ModeledFaultIndicationPayload(component, "modeled_failure", active, "fault-monitor"),
    )


def test_modeled_fault_indication_has_a_canonical_schema_round_trip() -> None:
    event = _fault(0, 1, "gyro", active=True)
    assert canonical_loads(canonical_json_bytes(event)) == event


def test_sensor_fault_indication_holds_last_accepted_measurement_until_cleared() -> None:
    stack = AttitudeReferenceFlightSoftwareStack(attitude_config())
    stack.boot(boot_event())
    first = stack.step(batch(1, ideal_event(0, 1, rate=(0.2, 0.0, 0.0))))
    held = stack.step(
        batch(
            2,
            _fault(0, 2, "ideal-own-state", active=True),
            ideal_event(1, 2, rate=(0.0, 0.0, 0.0)),
        )
    )
    cleared = stack.step(
        batch(
            3,
            _fault(1, 3, "ideal-own-state", active=False),
            ideal_event(2, 3, rate=(0.0, 0.0, 0.0)),
        )
    )
    first_torque = np.linalg.norm(first.commands[0].payload.torque_n_m)  # type: ignore[union-attr]
    held_torque = np.linalg.norm(held.commands[0].payload.torque_n_m)  # type: ignore[union-attr]
    cleared_torque = np.linalg.norm(cleared.commands[0].payload.torque_n_m)  # type: ignore[union-attr]
    assert held_torque >= first_torque
    assert cleared_torque < held_torque / 10.0


def test_actuator_fault_indication_suppresses_publication_and_clear_resumes() -> None:
    stack = AttitudeReferenceFlightSoftwareStack(attitude_config())
    stack.boot(boot_event())
    failed = stack.step(
        batch(
            1,
            ideal_event(0, 1, rate=(0.2, 0.0, 0.0)),
            _fault(0, 1, "attitude-actuator", active=True),
        )
    )
    recovered = stack.step(
        batch(
            2,
            _fault(1, 2, "attitude-actuator", active=False),
            ideal_event(1, 2, rate=(0.2, 0.0, 0.0)),
        )
    )
    assert failed.commands == ()
    assert len(recovered.commands) == 1


def test_invalid_fault_clear_cannot_restore_actuator_or_navigation_health() -> None:
    stack = AttitudeReferenceFlightSoftwareStack(attitude_config())
    stack.boot(boot_event())
    component = "attitude-actuator"
    stack.step(batch(1, ideal_event(0, 1), _fault(0, 1, component, active=True)))
    clear = _fault(1, 2, component, active=False)
    invalid_clear = replace(clear, quality=Quality(DataValidity.INVALID))
    held = stack.step(batch(2, ideal_event(1, 2, rate=(0.2, 0.0, 0.0)), invalid_clear))
    assert held.commands == ()
    fields = {field.name: field.value for field in held.telemetry[0].fields}
    assert fields["active_fault_count"] == 1
    assert fields["isolated_component_count"] == 1
    recovered = stack.step(batch(3, ideal_event(2, 3, rate=(0.2, 0.0, 0.0)), clear))
    assert recovered.commands


def test_delayed_clear_cannot_release_an_actuator_or_start_its_clear_dwell() -> None:
    config = attitude_config()
    stack = AttitudeReferenceFlightSoftwareStack(replace(config, health=replace(config.health, clear_dwell_s=0.2)))
    stack.boot(boot_event())
    component = "attitude-actuator"
    stack.step(batch(1, ideal_event(0, 1), _fault(1, 1, component, active=True)))
    delayed = replace(_fault(0, 0, component, active=False), delivery_time=clock(2))
    stack.step(batch(2, ideal_event(1, 2), delayed))
    stack.restore(stack.snapshot())
    held = stack.step(batch(4, ideal_event(2, 4, rate=(0.2, 0.0, 0.0))))
    fields = {field.name: field.value for field in held.telemetry[0].fields}
    assert fields["active_fault_count"] == fields["isolated_component_count"] == 1
    assert held.commands == ()
    cleared = stack.step(batch(5, ideal_event(3, 5), _fault(2, 5, component, active=False)))
    assert cleared.commands == ()
    assert stack.step(batch(6, ideal_event(4, 6))).commands == ()
    assert stack.step(batch(7, ideal_event(5, 7, rate=(0.2, 0.0, 0.0)))).commands


def test_saturation_recovery_cannot_clear_an_active_modeled_actuator_fault() -> None:
    config = attitude_config()
    stack = AttitudeReferenceFlightSoftwareStack(replace(config, health=replace(config.health, saturation_limit=1)))
    stack.boot(boot_event())
    component = "attitude-actuator"
    stack.step(batch(1, ideal_event(0, 1), _fault(0, 1, component, active=True)))
    for tick, saturated in ((2, True), (3, False)):
        telemetry = InputEvent(
            PacketId("wrench-monitor", BOOT_ID, tick),
            InputKind.ACTUATOR_TELEMETRY,
            clock(tick),
            clock(tick),
            Quality(),
            ActuatorTelemetryPayload(component, (TelemetryField("saturated", saturated),)),
        )
        held = stack.step(batch(tick, ideal_event(tick - 1, tick, rate=(0.2, 0.0, 0.0)), telemetry))
        assert held.commands == ()
        assert {field.name: field.value for field in held.telemetry[0].fields}["health_state"] == "recovery"
    cleared = stack.step(batch(4, ideal_event(3, 4), _fault(1, 4, component, active=False)))
    assert cleared.commands
