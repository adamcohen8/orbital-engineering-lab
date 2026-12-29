"""Independent, stateless projections of a single published sample."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from .contracts import MAX_BYTES, VERSION, Error, index, names
from .transports.framing import encode

PROFILE = "oel.ril.view.v1"
TELEMETRY = ("navigation", "sensor", "resources", "environment", "access", "mission", "mechanism", "actuation", "bench")
ALL = ("pose", "velocity", "docking", *TELEMETRY)
ROLES = {"pilot": ("navigation",), "spectator": ("pose", "velocity"),
         "instructor": ALL, "recorder": ALL}
MAX_VIEWS = 16


def cadence(value):
    if type(value) is not int or not 1 <= value <= 1_000_000:
        raise Error("invalid_cadence")
    return value


@dataclass(frozen=True)
class ViewGrant:
    """A read-only upper bound. Even an instructor receives only listed channels."""

    role: str
    objects: tuple[str, ...]
    channels: tuple[str, ...]
    minimum_ticks: int = 1

    def __post_init__(self):
        for field in ("objects", "channels"):
            object.__setattr__(self, field, names(getattr(self, field)))
        if (not isinstance(self.role, str) or self.role not in ROLES or not self.objects
                or not self.channels or not set(self.channels) <= set(ROLES[self.role])):
            raise Error("invalid_view_grant")
        cadence(self.minimum_ticks)


def _velocity_available(pose):
    return all(map(math.isfinite, pose[7:]))


def revisions(previous, fields, poses, catalog, tick):
    """Keep one change tick per object and field, with no global activity side channel."""
    result = {}
    for key in catalog:
        changed = not previous or (key in poses) != (key in previous.poses)
        result[key, "active"] = tick if changed else previous.revisions[key, "active"]
        if key in poses:
            different = changed or _velocity_available(poses[key]) != _velocity_available(previous.poses[key])
            result[key, "velocity"] = tick if different else previous.revisions[key, "velocity"]
        values = fields.get(key, {})
        old = previous.fields.get(key, {}) if previous else {}
        for name, value in values.items():
            different = changed or (value is None) != (old.get(name) is None)
            result[key, name] = tick if different else previous.revisions[key, name]
    return result


class ViewReader:
    def __init__(self, stream, grant, transport):
        if not set(grant.objects) <= stream.catalog.keys():
            raise Error("invalid_view_grant")
        if not set(grant.channels) <= {"pose", "velocity", "docking", *stream.telemetry}:
            raise Error("channel_unavailable")
        self.stream, self.grant = stream, grant
        self._pair(grant.objects, grant.channels)
        self.caps = dict(version=VERSION, profile=PROFILE, transport=transport, role=grant.role,
                         session=stream.identity["session"], generation=stream.identity["generation"],
                         dt_s=stream.identity["dt_s"], time_basis="simulation_seconds", frame="ECI",
                         attitude="passive_bn_wxyz", channels=list(grant.channels), controls=[],
                         catalog=[{"id": k, "kind": stream.catalog[k]} for k in grant.objects],
                         minimum_ticks=grant.minimum_ticks, max_bytes=MAX_BYTES)
        if "docking" in grant.channels:
            self.caps["max_events"] = stream.limit

    def _pair(self, objects, channels):
        pair = self.stream.pair
        if set(channels).intersection(("docking", "mechanism")) and (not pair or not pair <= set(objects)):
            raise Error("docking_denied")

    def __call__(self, request):
        if request.get("version") != VERSION:
            raise Error("incompatible_version")
        with self.stream.lock:
            sample = self.stream.latest
        if sample is None:
            raise Error("stale_generation")
        if request == {"op": "hello", "version": VERSION}:
            return deepcopy(self.caps)
        if request.get("op") != "view" or set(request) != {
            "op", "version", "session", "generation", "objects", "channels", "tick",
            "cursor", "status", "every", "revision",
        }:
            raise Error("invalid_request")
        if any(request[k] != self.caps[k] for k in ("session", "generation")):
            raise Error("stale_generation")
        objects, channels = names(request["objects"]), names(request["channels"])
        if (not objects or not channels or not set(objects) <= set(self.grant.objects)
                or not set(channels) <= set(self.grant.channels)):
            raise Error("view_denied")
        self._pair(objects, channels)
        every = cadence(request["every"])
        if every < self.grant.minimum_ticks:
            raise Error("cadence_denied")
        tick = None if request["tick"] is None else index(request["tick"])
        if tick is None:
            if request["revision"] is not None or request["status"] is not None:
                raise Error("invalid_request")
            since = -1
        else:
            since = index(request["revision"])
            if (request["cursor"] is None or tick > sample.tick or since > tick
                    or request["status"] not in ("running", "completed", "cancelled", "failed")):
                raise Error("invalid_cursor")
        docking = "docking" in channels
        end = sample.cursor if docking else 0
        start = end if request["cursor"] is None else index(request["cursor"])
        if start > end:
            raise Error("invalid_cursor")
        if end - start > len(sample.events):
            raise Error("cursor_expired")
        if (tick is not None and sample.tick - tick < every and sample.status == request["status"]
                and start == end):
            return None
        rows, changes, revision = [], [], 0
        for key in objects:
            active = key in sample.poses
            at = sample.revisions[key, "active"]
            revision = max(revision, at)
            if at > since:
                changes.append(dict(id=key, channel="active", available=active, tick=str(at)))
            row = {"id": key}
            for name in channels:
                if name == "docking":
                    continue
                if not active:
                    row[name] = None
                    continue
                if name == "pose":
                    p = sample.poses[key]
                    value = dict(position_eci_km=list(p[:3]), q_bn_wxyz=list(p[3:7]))
                elif name == "velocity":
                    p = sample.poses[key]
                    value = list(p[7:]) if _velocity_available(p) else None
                else:
                    value = sample.fields[key][name]
                at = sample.revisions.get((key, name), sample.revisions[key, "active"])
                revision = max(revision, at)
                if at > since:
                    changes.append(dict(id=key, channel=name, available=value is not None, tick=str(at)))
                row[name] = deepcopy(value)
            rows.append(row)
        data = dict(profile=PROFILE, kind="baseline" if tick is None else
                    ("sample" if sample.status == "running" else "terminal"),
                    session=self.caps["session"], generation=self.caps["generation"],
                    tick=str(sample.tick), time_s=sample.time_s, status=sample.status,
                    age_s=max(0., monotonic() - sample.captured), objects=rows,
                    revision=str(revision), changes=changes,
                    skipped=0 if tick is None else max(0, sample.tick - tick - 1),
                    cursor=str(end), history_excluded=tick is None and start > 0,
                    events=[])
        if docking:
            data["phase"] = sample.phase
            data["events"] = [dict(id=str(i), event=name, phase=phase, time_s=t, tick=str(at))
                              for i, name, phase, t, at in sample.events if i > start]
        if self.caps["transport"] == "embedded":
            encode({"result": data})  # Same byte limit on both transports.
        return data
