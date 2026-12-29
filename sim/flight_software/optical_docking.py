"""Example relative navigation from a dated port track. No world or renderer access."""

from dataclasses import replace
from hashlib import sha256
from math import dist, hypot, isfinite
from pathlib import Path

from sim.flight_software.contracts import (
    ActuatorCommand,
    ClockScale,
    ClockTag,
    DataValidity,
    DiagnosticTelemetry,
    DockingMechanismCommand,
    FlightSoftwareOutput,
    FrameId,
    IdealWrenchCommand,
    InputEvent,
    InputKind,
    MeasurementEvent,
    PacketId,
    Quality,
    RelativeObservationMeasurement,
    StackIdentity,
    TelemetryField,
    ValidityInterval,
)

PROFILE = "oel.optical.docking.v1"
SENSOR = "chaser/nose"
FRAME = FrameId("OEL/BODY/chaser", "frames-v1")
TRACK = "target/receiver"
TICK_NS = 50_000_000


def observation(generation, tick, xyz_m, delay_ticks=1):
    """Port-center measurement for the example's zero-offset 1 ns onboard clock."""
    if type(tick) is not int or tick < 0 or type(delay_ticks) is not int or delay_ticks not in (1, 2, 3):
        raise ValueError("Require a dated observation and one to three ticks of delay")
    xyz = tuple(map(float, xyz_m))
    distance = dist(xyz, (0.0, 0.0, 0.0))
    if not isfinite(distance) or not 0.4 <= xyz[2] <= 0.81 or distance > 1.0:
        raise ValueError("Port outside optical envelope")
    track = RelativeObservationMeasurement(
        range_m=distance, los_unit=tuple(x / distance for x in xyz), target_track_id=TRACK
    )
    sample = ClockTag("chaser/onboard", tick * TICK_NS, 1, ClockScale.ONBOARD)
    delivery = replace(sample, ticks=sample.ticks + delay_ticks * TICK_NS)
    packet = MeasurementEvent(SENSOR, track.schema, sample, FRAME, track)
    return InputEvent(PacketId(SENSOR, generation, tick), InputKind.MEASUREMENT, sample, delivery, Quality(), packet)


class OpticalDockingStack:
    """Filtered finite-difference steering for a fixed attitude, ballistic approach."""

    numeric_backend = "python"
    external_measurements_only = True

    def __init__(self):
        self.identity = StackIdentity(PROFILE, "1.0", 1, sha256(Path(__file__).read_bytes()).hexdigest(), False)

    def boot(self, event):
        self.boot_id = event.boot_id
        self.track = None
        self.velocity = (0.0, 0.0, 0.0)
        self.last = -1
        self.source = None

    def shutdown(self, event):
        pass

    def snapshot(self):
        raise ValueError("Optical docking does not support checkpoints")

    def restore(self, snapshot):
        raise ValueError("Optical docking does not support checkpoints")

    def _update(self, event, now):
        packet = event.payload
        if not isinstance(packet, MeasurementEvent):
            return False
        track = packet.payload
        tick = event.packet_id.sequence
        if (
            not isinstance(track, RelativeObservationMeasurement)
            or not track.los_unit
            or not track.range_m
            or tick <= self.last
            or self.source not in (None, event.packet_id.boot_id)
            or event.quality.validity is not DataValidity.VALID
            or event.delivery_time != now
        ):
            return False
        sample = ClockTag("chaser/onboard", tick * TICK_NS, 1, ClockScale.ONBOARD)
        if (
            event.packet_id.source_id != SENSOR
            or packet.sensor_id != SENSOR
            or packet.frame != FRAME
            or event.source_time != sample
            or packet.sample_time != sample
            or track.target_track_id != TRACK
            or now not in tuple(replace(sample, ticks=sample.ticks + d * TICK_NS) for d in (1, 2, 3))
            or not 0 < track.range_m <= 1.0
            or abs(hypot(*track.los_unit) - 1.0) > 1e-9
        ):
            return False
        xyz = tuple(x * track.range_m for x in track.los_unit)
        if not 0.4 <= xyz[2] <= 0.81:
            return False
        dt = (tick - self.last) * TICK_NS / 1e9
        if self.track and dt <= 0.25:
            self.velocity = tuple(0.55 * v + 0.45 * (x - old) / dt for v, x, old in zip(self.velocity, xyz, self.track))
        else:
            self.velocity = (0.0, 0.0, 0.0)
        self.track, self.last, self.source = xyz, tick, event.packet_id.boot_id
        return True

    def step(self, batch):
        now = batch.invocation_time
        # Different delays can deliver several captures at the same release.
        updated = False
        for event in batch.events:
            if self._update(event, now):
                updated = True
        age = now.ticks - self.last * TICK_NS
        valid = self.track is not None and 0 < age <= 200_000_000
        estimate = tuple(x + v * age / 1e9 for x, v in zip(self.track, self.velocity)) if valid else (0.0,) * 3
        x, y, z = estimate
        aligned = valid and hypot(x, y) < 0.012
        mate = aligned and abs(z - 0.5) < 0.004 and abs(self.velocity[2]) < 0.012
        mechanism = DockingMechanismCommand(arm_capture=aligned and not mate, request_hard_mate=mate)
        fx, fy = (
            max(-5.0, min(5.0, 100 * (1.3 * p + 1.9 * v))) if valid and z > 0.52 else 0.0
            for p, v in zip((x, y), self.velocity)
        )
        wrench = IdealWrenchCommand((fx, fy, 0.0), (0.0, 0.0, 0.0))
        expires = replace(now, ticks=now.ticks + TICK_NS)
        commands = tuple(
            ActuatorCommand(
                PacketId(f"{batch.satellite_id}/optical", self.boot_id, 2 * batch.invocation_id + i),
                batch.satellite_id,
                device,
                now,
                ValidityInterval(now, expires),
                FrameId(f"OEL/ACTUATOR/{batch.satellite_id}/{device}", "frames-v1"),
                payload,
            )
            for i, (device, payload) in enumerate((("wrench", wrench), ("docking", mechanism)))
        )
        telemetry = DiagnosticTelemetry(
            PROFILE,
            now,
            (
                TelemetryField("capture_tick", self.last if valid else -1),
                TelemetryField("updated", updated),
                *(TelemetryField(k, v, "m") for k, v in zip(("x", "y", "z"), estimate)),
            ),
        )
        return FlightSoftwareOutput(batch.satellite_id, batch.invocation_id, commands, (telemetry,))
