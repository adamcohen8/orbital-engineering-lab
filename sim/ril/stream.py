"""Single-owner sampling and bounded reads. No client callbacks on the owner."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic

from .contracts import MAX_BYTES, MAX_OBJECTS, VERSION, Error, Grant, index, names


@dataclass(frozen=True)
class Sample:
    tick: int
    time_s: float
    status: str
    captured: float
    poses: dict[str, tuple[float, ...]]
    cursor: int
    events: tuple[tuple[int, str, str, float, int], ...]
    phase: str | None
    fields: dict = field(default_factory=dict)
    revisions: dict = field(default_factory=dict)


def pose(state) -> tuple[float, ...]:
    values = tuple(map(float, state[:3])) + tuple(map(float, state[6:10]))
    if (len(values) != 7 or not all(map(math.isfinite, values))
            or abs(math.hypot(*values[3:]) - 1) > 1e-5):
        raise Error("invalid_pose")
    return values + tuple(map(float, state[3:6]))


class Stream:
    """Publish by swapping one snapshot. Only the owner writes to this stream."""

    def __init__(self, identity, catalog, pair, limit, telemetry=()):
        self.telemetry = telemetry
        self.identity = identity
        self.catalog = catalog
        self.pair = pair
        self.limit = limit
        self.lock = Lock()
        self.latest: Sample | None = None

    def replace(self, sample):
        with self.lock:
            self.latest = sample

    def reader(self, grant, transport: str):
        from .views import ViewGrant, ViewReader

        if isinstance(grant, ViewGrant):
            return ViewReader(self, grant, transport)
        if not isinstance(grant, Grant) or not set(grant.objects) <= self.latest.poses.keys():
            raise Error("invalid_grant")
        if grant.docking and (not self.pair or not self.pair <= set(grant.objects)):
            raise Error("docking_denied")
        return Reader(self, grant, transport)


class Reader:
    """Validate every request, including stateless reconnects, before projection."""

    def __init__(self, stream, grant, transport):
        self.stream = stream
        self.grant = grant
        self.transport = transport

    def __call__(self, request):
        if request.get("version") != VERSION:
            raise Error("incompatible_version")
        stream, grant = self.stream, self.grant
        with stream.lock:
            sample = stream.latest
        if sample is None:
            raise Error("stale_generation")
        channels = ["pose"] if grant.objects else []
        if grant.velocity and grant.objects:
            channels.append("velocity")
        if grant.docking:
            channels.append("docking")
        if request.get("op") == "hello" and set(request) == {"op", "version"}:
            return dict(stream.identity, version=VERSION, role=grant.role, transport=self.transport,
                        catalog=[dict(id=k, kind=stream.catalog[k]) for k in grant.objects],
                        channels=channels, controls=[], max_events=stream.limit,
                        max_objects=MAX_OBJECTS, max_bytes=MAX_BYTES)
        if request.get("op") != "read" or set(request) != {
            "op", "version", "session", "generation", "objects", "channels", "tick", "cursor", "status"
        }:
            raise Error("invalid_request")
        if any(request[k] != stream.identity[k] for k in ("session", "generation")):
            raise Error("stale_generation")
        selected, wanted = names(request["objects"]), names(request["channels"])
        if "navigation" in wanted:
            raise Error("navigation_unavailable")
        if not grant.objects or not selected or not set(selected) <= set(grant.objects):
            raise Error("truth_denied")
        if "pose" not in wanted or not set(wanted) <= set(channels):
            raise Error("channel_denied")
        docking = "docking" in wanted
        if docking and not stream.pair <= set(selected):
            raise Error("docking_denied")
        tick = None if request["tick"] is None else index(request["tick"])
        if tick is None:
            if request["status"] is not None:
                raise Error("invalid_request")
        elif request["status"] not in ("running", "completed", "cancelled", "failed") or request["cursor"] is None:
            raise Error("invalid_request")
        end = sample.cursor if docking else 0
        start = end if request["cursor"] is None else index(request["cursor"])
        if start > end or (tick is not None and tick > sample.tick):
            raise Error("invalid_cursor")
        if end - start > len(sample.events):
            raise Error("cursor_expired")
        if tick == sample.tick and request["status"] == sample.status and start == end:
            return None
        kind = "baseline" if tick is None else ("pose" if sample.status == "running" else "terminal")
        objects = []
        for key in selected:
            if key not in sample.poses:
                raise Error("object_unavailable")
            row = sample.poses[key]
            obj = dict(id=key, position_eci_km=list(row[:3]), q_bn_wxyz=list(row[3:7]))
            if "velocity" in wanted:
                if not all(map(math.isfinite, row[7:])):
                    raise Error("velocity_unavailable")
                obj["velocity_eci_km_s"] = list(row[7:])
            objects.append(obj)
        events = [dict(id=str(i), event=name, phase=phase, time_s=t, tick=str(at))
                  for i, name, phase, t, at in sample.events if docking and i > start]
        return dict(kind=kind, session=request["session"], generation=request["generation"],
                    tick=str(sample.tick), time_s=sample.time_s, status=sample.status,
                    age_s=max(0., monotonic() - sample.captured), objects=objects,
                    skipped=0 if tick is None else max(0, sample.tick - tick - 1),
                    cursor=str(end), events=events, phase=sample.phase if docking else None,
                    history_excluded=tick is None and start > 0)
