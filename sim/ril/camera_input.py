"""Trusted local RGB8 instrument ingress. No renderer or network dependencies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from sim.flight_software.contracts import (
    CameraFrame,
    ClockScale,
    ClockTag,
    FrameId,
    InputEvent,
    InputKind,
    MeasurementEvent,
    PacketId,
    Quality,
)

from .contracts import Error, names

if TYPE_CHECKING:
    from .runtime import Runtime


@dataclass(frozen=True, slots=True)
class Exposure:
    """Owner-side ticket binding one render to its instrument and simulation boundary."""

    session: str
    generation: str
    sensor: str
    tick: int
    capture_ns: int
    delivery_ns: int

    def __post_init__(self):
        # Python considers False, 0.0 and 0 equal. Only integer clock tags can identify a capture.
        if any(type(value) is not int for value in (self.tick, self.capture_ns, self.delivery_ns)):
            raise Error("stale_or_foreign_exposure")


class CameraInput:
    """Create through Runtime.camera_input. Owner thread only, one submission per tick."""

    def __init__(
        self,
        owner: Runtime,
        object_id: str,
        name: str,
        *,
        width: int,
        height: int,
        latency_ticks: int,
        record_to: Path | None,
    ):
        names((object_id,))
        names((name,))
        if any(type(x) is not int or x <= 0 for x in (width, height, latency_ticks)):
            raise Error("invalid_camera_geometry_or_delay")
        self._owner = owner
        self._object_id = object_id
        self._sensor = f"{object_id}/{name}"
        self._size = (width, height)
        self._latency = latency_ticks
        self._capacity = width * height * 3 * latency_ticks
        self._last_tick = -1
        stream = owner._stream
        dt = stream.identity["dt_s"] * 1e9
        if round(dt) <= 0 or abs(dt - round(dt)) > 1e-4:
            raise Error("camera_requires_integer_nanosecond_step")
        self._period_ns = round(dt)
        self._generation = stream.identity["generation"]
        ports = owner._camera_inputs
        if self._sensor in ports:
            raise Error("duplicate_camera")
        if (
            width * height > 4096 * 2160
            or latency_ticks > 64
            or len(ports) >= 16
            or sum(p._capacity for p in ports.values()) + self._capacity > 64 * 1024**2
        ):
            raise Error("camera_capacity_exceeded")
        if object_id not in stream.catalog:
            raise Error("unknown_camera_host")
        self._directory = None if record_to is None else Path(record_to).absolute()
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=False)
        ports[self._sensor] = self

    def capture(self) -> Exposure:
        """Stamp a request before rendering. Unsubmitted exposures produce no input."""
        owner = self._owner
        owner._check_open()
        if owner._camera_inputs.get(self._sensor) is not self:
            raise Error("stale_camera")
        if owner.done or owner._paused:
            raise Error("camera_unavailable")
        sample = owner._stream.latest
        if sample.tick <= self._last_tick:
            raise Error("duplicate_exposure")
        ns = sample.tick * self._period_ns
        if round(sample.time_s * 1e9) != ns:
            raise Error("unaligned_camera_clock")
        return Exposure(
            owner._id, self._generation, self._sensor, sample.tick, ns, ns + self._period_ns * self._latency
        )

    def _header(self, exposure: Exposure, pixels: bytes, binding: bytes | None = None) -> bytes:
        # Session and generation are rebound on replay, never reused as live packet identities.
        record = dict(
            schema="oel.ril.rgb8.v1",
            sensor=self._sensor,
            size=self._size,
            tick=exposure.tick,
            capture_ns=exposure.capture_ns,
            delivery_ns=exposure.delivery_ns,
            sha256=sha256(pixels).hexdigest(),
        )
        if binding is not None:
            record.update(schema="oel.ril.rgb8.v2", instrument=json.loads(binding))
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"

    def submit(self, exposure: Exposure, rgb: object, *, _binding: bytes | None = None) -> None:
        """Copy a packed byte string or an H × W × 3 uint8 buffer before queuing it."""
        current = self.capture()
        if type(exposure) is not Exposure or exposure != current:
            raise Error("stale_or_foreign_exposure")
        w, h = self._size
        if type(rgb) is bytes:
            data = rgb
        else:
            view = memoryview(rgb)
            if view.format != "B" or view.shape != (h, w, 3):
                raise Error("invalid_rgb8_buffer")
            data = view.tobytes()
        image = CameraFrame(w, h, data)
        clock = f"{self._object_id}/onboard"
        start = ClockTag(clock, current.capture_ns, 1, ClockScale.ONBOARD)
        due = ClockTag(clock, current.delivery_ns, 1, ClockScale.ONBOARD)
        frame = FrameId(f"OEL/CAMERA/{self._sensor}", "frames-v1")
        packet = PacketId(self._sensor, self._generation, current.tick)
        event = InputEvent(
            packet,
            InputKind.MEASUREMENT,
            start,
            due,
            Quality(),
            MeasurementEvent(self._sensor, image.schema, start, frame, image),
        )
        path = None
        if self._directory is not None:
            path = self._directory / f"{current.tick}.rgb8"
            with path.open("xb") as out:
                out.write(self._header(current, data, _binding))
                out.write(data)
        try:
            self._owner.session.publish_fsw_input(self._object_id, event)
        except BaseException:
            if path is not None:
                path.unlink()
            raise
        self._last_tick = current.tick

    def replay(self, directory: Path, *, _binding: bytes | None = None) -> None:
        """Submit the current tick's recorded frame after checking timing, identity and bytes."""
        exposure = self.capture()
        path = Path(directory) / f"{exposure.tick}.rgb8"
        size = self._size[0] * self._size[1] * 3
        with path.open("rb") as src:
            header = src.readline(17408 if _binding is not None else 1024)
            data = src.read(size + 1)
        if len(data) != size or header != self._header(exposure, data, _binding):
            raise Error("invalid_camera_recording")
        self.submit(exposure, data, _binding=_binding)
