"""Manual probe with one-release controls. No client or simulation state access."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from sim.flight_software.contracts import (
    ActuatorCommand,
    DataValidity,
    DiagnosticTelemetry,
    DockingMechanismCommand,
    DockingPortMeasurement,
    FlightSoftwareOutput,
    FrameId,
    IdealWrenchCommand,
    MeasurementEvent,
    PacketId,
    PilotInputPayload,
    StackIdentity,
    TelemetryField,
    ValidityInterval,
)

PROFILE = "oel.manual.docking.v1"
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
ACTIONS = ("arm_capture", "hard_mate")
FORCE_N = 6.
TORQUE_N_M = 1.


class ManualDockingStack:
    """Accept a fresh body-axis sample or go neutral on every invocation."""

    numeric_backend = "python"

    def __init__(self, navigation_initialization="ideal"):
        if navigation_initialization != "ideal":
            raise ValueError("Manual docking requires ideal port observations")
        self.identity = StackIdentity(PROFILE, "1.0", 1, sha256(Path(__file__).read_bytes()).hexdigest(), False)

    def boot(self, event):
        self.boot_id = event.boot_id
        self.phase = None

    def shutdown(self, event):
        pass

    def snapshot(self):
        raise ValueError("Manual docking does not support checkpoints")

    def restore(self, snapshot):
        raise ValueError("Manual docking does not support checkpoints")

    def step(self, batch):
        now = batch.invocation_time
        sample = None
        for event in batch.events:
            if event.quality.validity is not DataValidity.VALID:
                continue
            packet = event.payload
            if isinstance(packet, MeasurementEvent) and isinstance(packet.payload, DockingPortMeasurement):
                self.phase = packet.payload.phase
            if (isinstance(packet, PilotInputPayload) and packet.input_profile_id == PROFILE
                    and event.source_time == now):
                if sample is not None:
                    raise ValueError("Multiple pilots on one release")
                sample = packet
        axes = {a.control_id: a.value for a in sample.axes} if sample else {}
        actions = sample.pressed_actions if sample else ()
        if set(axes) - set(AXES) or set(actions) - set(ACTIONS) or len(actions) > 1:
            raise ValueError("Invalid manual docking controls")
        if self.phase not in ("approach", "separated"):
            axes.clear()
        wrench = IdealWrenchCommand(tuple(FORCE_N * axes.get(k, 0.) for k in AXES[:3]),
                                    tuple(TORQUE_N_M * axes.get(k, 0.) for k in AXES[3:]))
        mechanism = DockingMechanismCommand(
            arm_capture="arm_capture" in actions and self.phase in ("approach", "contact"),
            request_hard_mate="hard_mate" in actions and self.phase == "captured",
        )
        expires = replace(now, ticks=now.ticks + 100_000_000 // now.tick_period_ns)
        commands = tuple(
            ActuatorCommand(
                PacketId(f"{batch.satellite_id}/manual", self.boot_id, 2 * batch.invocation_id + i),
                batch.satellite_id, device, now, ValidityInterval(now, expires),
                FrameId(f"OEL/ACTUATOR/{batch.satellite_id}/{device}", "frames-v1"), payload,
            )
            for i, (device, payload) in enumerate((("wrench", wrench), ("docking", mechanism)))
        )
        telemetry = ()
        if sample:
            telemetry = (DiagnosticTelemetry(PROFILE, now, (
                TelemetryField("capture_armed", mechanism.arm_capture),
                TelemetryField("hard_mate_requested", mechanism.request_hard_mate),
                *(TelemetryField(k, value) for k, value in zip(AXES, (*wrench.force_n, *wrench.torque_n_m))),
            )),)
        return FlightSoftwareOutput(batch.satellite_id, batch.invocation_id, commands, telemetry)
