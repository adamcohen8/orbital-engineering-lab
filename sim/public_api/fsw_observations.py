"""Read the published spacecraft boundary, without exposing plant state."""

from __future__ import annotations

from sim.flight_software.schemas import to_primitive


def flight_software_observations(engine: object, object_id: str) -> dict:
    runtime = engine.agents[object_id].flight_software_runtime
    if runtime is None:
        raise ValueError(f"{object_id!r} has no flight software")
    telemetry, actuators = runtime.latest_observations()
    return {"telemetry": [to_primitive(record) for record in telemetry],
            "actuator_telemetry": [to_primitive(event) for event in actuators]}


def star_tracker_observation(engine: object, object_id: str) -> dict | None:
    """Latest delivered star tracker measurement within a bounded input window."""
    from itertools import islice

    from sim.flight_software.contracts import MeasurementEvent, StarTrackerMeasurement

    runtime = engine.agents[object_id].flight_software_runtime
    if runtime is None:
        return None
    for event in islice(reversed(runtime.evidence.input_events), 256):
        sample = event.payload
        if isinstance(sample, MeasurementEvent) and isinstance(sample.payload, StarTrackerMeasurement):
            return dict(sample=to_primitive(sample), delivery=to_primitive(event.delivery_time),
                        quality=to_primitive(event.quality))
    return None


def flight_software_progress(engine: object, object_id: str) -> dict | None:
    """Read the last completed release without copying or polling the stack."""
    runtime = engine.agents[object_id].flight_software_runtime
    if runtime is None or not runtime.evidence.invocations:
        return None
    evidence = runtime.evidence
    release = evidence.invocations[-1]
    task = release["task_releases"][-1]
    commands = release["command_ids"]
    realized = evidence.realizations[-1] if evidence.realizations else None
    return dict(
        invocation=str(release["invocation_id"]), release_ns=str(release["invocation_time_ns"]),
        batches=runtime.evidence_count("invocations"), inputs=runtime.evidence_count("input_events"),
        batch_inputs=len(release["input_packet_ids"]), batch_commands=len(commands),
        last_command_sequence=str(commands[-1]["sequence"]) if commands else None,
        receipts=runtime.evidence_count("receipts"), realizations=runtime.evidence_count("realizations"),
        last_saturated=bool(realized.saturated) if realized is not None else None,
        host_execution_ns=str(task["host_execution_duration_ns"])
        if task["host_execution_duration_ns"] is not None else None,
        missed_tasks=release["missed_task_releases"], missed_sensors=release["missed_sensor_releases"],
    )
