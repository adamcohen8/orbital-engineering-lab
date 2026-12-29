"""Bounded, passive harness tap for trusted single-vehicle software tests."""

from __future__ import annotations

import json
import math
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass
from importlib.resources import files
from time import monotonic_ns

from .contracts import Error
from .runtime import Publisher
from .views import ViewGrant

PROFILE = "oel.ril.bench.v1"
WINDOW = 128


@dataclass(frozen=True)
class BenchReading:
    """A copy from an existing harness. The caller maps its time to simulation ns."""

    sequence: int
    sample_ns: int
    q_bn_wxyz: tuple[float, float, float, float] | None = None
    vehicle_fault: bool | None = None


def _angle(q):
    if len(q) == 4 and abs(math.hypot(*q) - 1) <= 1e-5:
        return math.degrees(2 * math.atan2(math.hypot(*q[1:]), abs(q[0])))
    return None


def _failure(exc, key):
    # Never forward exception strings, packet contents, or another object's evidence.
    evidence = getattr(exc, "bridge_failure_evidence", None)
    if isinstance(evidence, dict) and evidence.get("satellite_id") == key:
        events = evidence.get("bridge_transport")
        if events and events[-1].get("status") == "bridge_failure":
            event = events[-1]
            seq = event.get("sequence")
            return dict(kind="timeout" if event.get("failure_type") == "TimeoutError" else "bridge",
                        sequence=str(seq) if type(seq) is int and 0 <= seq < 2**64 else None)
    from sim.fsw_authoring.native_transport import NativeBridgeFailure

    if isinstance(exc, NativeBridgeFailure):
        return dict(kind="native_bridge", sequence=None)
    return dict(kind="owner_error", sequence=None)


_SCALARS = frozenset((type(None), str, bool, int, float))


def _copy_packet(packet):
    # _append owns each row. Its only container is a separately projected
    # flight_software_progress dict of scalar release counters (or None).
    # Preserve the general copy path for richer release records.
    rows = []
    for row in packet["rows"]:
        copy = row.copy()
        release = row["release"]
        if release is not None:
            if (type(release) is not dict or not _SCALARS.issuperset(map(type, release))
                    or not _SCALARS.issuperset(map(type, release.values()))):
                return deepcopy(packet)
            copy["release"] = release.copy()
        rows.append(copy)
    return deepcopy(packet, {id(packet["rows"]): rows})


class BenchObserver(AbstractContextManager):
    """Attach after reset. Only the owner calls capture, failed and close.

    An optional period describes a wall-clock budget. This class never paces,
    advances, retries, cancels or closes the simulation. The browser sees a
    bounded immutable publication, with no access to the session.
    """

    def __init__(self, session, object_id: str, *, period_s=None, limit=4096, source="simulated"):
        if type(limit) is not int or not 1 <= limit <= 16384:
            raise Error("invalid_trace_limit")
        if period_s is not None and (type(period_s) not in (int, float) or not 0 < period_s <= 3600):
            raise Error("invalid_period")
        if type(source) is not str or source not in ("simulated", "loopback", "external"):
            raise Error("invalid_source")
        self._source = source
        self._sequence = None
        view = ViewGrant("recorder", (object_id,), ("bench", "sensor", "pose"))
        self._publisher = Publisher(session, telemetry=("bench", "sensor"))
        self._key = object_id
        self._limit = limit
        self._period = period_s
        self._rows = []
        self._closed = False
        self._last_sensor = None
        try:
            self._reader = self._publisher.local_client(view)
            first = self._reader.subscribe(objects=view.objects, channels=view.channels)
            self._append(first, None, None)
        except BaseException:
            self._publisher.close()
            raise

    def _publish(self, status, failure=None):
        # One pointer swap. A slow HTTP reader cannot hold an owner lock.
        packet = dict(profile=PROFILE, source=self._source, object_id=self._key, period_s=self._period,
                      status=status, failure=failure, omitted=max(0, len(self._rows) - WINDOW),
                      rows=self._rows[-WINDOW:])
        self._publication = packet, monotonic_ns()

    @property
    def _packet(self):
        return self._publication[0]

    def _append(self, sample, elapsed, late, reading=None):
        source = sample["objects"][0]
        sensor = source["sensor"]
        measured = stamp = None
        seq = fault = None
        lost = 0
        if reading is not None:
            if (self._source == "simulated" or type(reading) is not BenchReading
                    or any(type(v) is not int or not 0 <= v < 2**63
                           for v in (reading.sequence, reading.sample_ns))
                    or (reading.vehicle_fault is not None and type(reading.vehicle_fault) is not bool)
                    or (self._sequence is not None and reading.sequence <= self._sequence)):
                raise Error("invalid_reading")
            if reading.q_bn_wxyz is not None:
                measured = _angle(reading.q_bn_wxyz)
                if measured is None:
                    raise Error("invalid_attitude")
            if self._sequence is not None:
                lost = reading.sequence - self._sequence - 1
            self._sequence = reading.sequence
            seq, stamp = str(reading.sequence), str(reading.sample_ns)
            fault = reading.vehicle_fault
        elif (self._source == "simulated" and sensor and sensor["validity"] == "valid" and sensor["frame"] == "OEL/BODY/" + self._key
                and sensor["sample_onboard_ns"] != self._last_sensor):
            measured = _angle(sensor["q_sensor_from_inertial"])
            stamp = self._last_sensor = sensor["sample_onboard_ns"]
        pose = source["pose"]
        self._rows.append(dict(tick=sample["tick"], time_s=sample["time_s"],
                               model_deg=_angle(pose["q_bn_wxyz"]) if pose else None,
                               sequence=seq, lost=lost, vehicle_fault=fault,
                               measured_deg=measured, sample_ns=stamp, release=source["bench"],
                               step_ms=elapsed, late_ms=late, skipped=sample["skipped"]))
        self._publish(sample["status"])

    def capture(self, started_ns: int, *, scheduled_ns: int | None = None,
                reading: BenchReading | None = None) -> bool:
        """After each successful step, pass its monotonic start and optional due time."""
        if self._closed or self._packet["status"] != "running":
            return False
        try:
            end = monotonic_ns()
            if len(self._rows) >= self._limit:
                self._publish("truncated")
                return False
            if type(started_ns) is not int or not 0 <= started_ns <= end:
                raise Error("invalid_clock")
            late = None
            if scheduled_ns is not None:
                if type(scheduled_ns) is not int or scheduled_ns < 0:
                    raise Error("invalid_clock")
                late = (started_ns - scheduled_ns) / 1e6
            self._publisher.capture()
            self._append(self._reader.poll(), (end - started_ns) / 1e6, late, reading)
            return True
        except Exception:
            self._publish("observer_error")
            return False

    def failed(self, exc: Exception):
        """Call in the owner's exception handler before re-raising the original."""
        if not self._closed and self._packet["status"] == "running":
            try:
                failure = _failure(exc, self._key)
            except Exception:
                failure = dict(kind="owner_error", sequence=None)
            self._publish("failed", failure)

    def window(self):
        """Latest display window with an approximate host age, safe for a reader thread."""
        packet, stamp = self._publication
        return dict(_copy_packet(packet), age_ms=max(0, monotonic_ns() - stamp) / 1e6)

    def trace(self):
        """Owner-side copy for post-test use after stepping has stopped."""
        return _copy_packet(dict(self._packet, rows=self._rows, omitted=0))

    def render(self, path):
        """Write a self-contained read-only replay. No solver or server needed."""
        from sim.security.output_writes import write_output_text

        data = json.dumps(self.trace(), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        page = files("examples.ril").joinpath("bench.html").read_text(encoding="utf-8")
        write_output_text(path, page.replace("const recording=null;", "const recording=" + data + ";"))

    def close(self):
        if not self._closed:
            self._closed = True
            if self._packet["status"] == "running":
                self._publish("detached")
            self._reader.close()
            self._publisher.close()

    def __exit__(self, *exc):
        self.close()
