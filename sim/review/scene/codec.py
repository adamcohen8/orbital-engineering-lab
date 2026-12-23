"""Shared wire format for OEL and standalone scene consumers. Standard library only."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict

from .records import MAX_ROWS, Event, Sample, Selection, Source, State
from .schema import BASIS, VERSION, schemas

_LIMITS = {"manifest.json": 256_000, "samples.json": 16_000_000}


def _bytes(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _features(source, relative, thrust):
    names = ["earth_eci", "recorded_epochs", "events"]
    if source.attitude_enabled:
        names.append("attitude_bn")
    if relative:
        names.append("pair_range")
    if thrust:
        names.append("thrust_eci")
    return names


def _encode(selection):
    payload = _bytes(dict(samples=[asdict(s) for s in selection.samples], events=[asdict(e) for e in selection.events]))
    scope = dict(
        objects=selection.objects,
        interval_s=selection.interval_s,
        sample_count=len(selection.samples),
        include_relative=selection.include_relative,
        include_thrust=selection.include_thrust,
        prefix_reason=selection.prefix_reason,
    )
    header = dict(
        version=VERSION,
        basis=BASIS,
        source=asdict(selection.source),
        selection=scope,
        required_features=_features(selection.source, selection.include_relative, selection.include_thrust),
        samples_sha256=_digest(payload),
    )
    header["content_sha256"] = _digest(_bytes(header))
    return {"samples.json": payload, "manifest.json": _bytes(header)}


def manifest_digest(selection):
    return _digest(_encode(selection)["manifest.json"])


def _decode_record(name, raw, schema, validate):
    if len(raw) > _LIMITS[name]:
        raise ValueError(f"Oversize {name}")
    value = json.loads(raw.decode("utf-8"))
    if raw != _bytes(value):
        raise ValueError(f"Noncanonical or duplicate fields in {name}")
    validate(name, value, schema)
    return value


def _state(row, source, thrust):
    q = row["q_bn"]
    if q is not None and (not source.attitude_enabled or abs(math.hypot(*q) - 1) > 1e-5):
        raise ValueError("Inconsistent attitude evidence")
    acc = row["thrust_km_s2"]
    if acc is not None and not thrust:
        raise ValueError("Unrequested acceleration")
    return State(
        row["object_id"],
        tuple(row["position_km"]),
        tuple(row["velocity_km_s"]),
        None if q is None else tuple(q),
        None if acc is None else tuple(acc),
    )


def decode(files, validate):
    specs = schemas()
    m = _decode_record("manifest.json", files["manifest.json"], specs["manifest.json"], validate)
    claimed = m.pop("content_sha256")
    if claimed != _digest(_bytes(m)) or m["samples_sha256"] != _digest(files["samples.json"]):
        raise ValueError("Scene digest mismatch")
    src = Source(**m["source"])
    scope = m["selection"]
    names = tuple(scope["objects"])
    relative, thrust = scope["include_relative"], scope["include_thrust"]
    if m["required_features"] != _features(src, relative, thrust) or (relative and len(names) != 2):
        raise ValueError("Inconsistent required features")
    if (src.status == "recorded") != (src.reason is None):
        raise ValueError("Inconsistent source disposition")
    data = _decode_record("samples.json", files["samples.json"], specs["samples.json"], validate)
    if len(data["samples"]) != scope["sample_count"] or len(names) * scope["sample_count"] > MAX_ROWS:
        raise ValueError("Invalid sample count")
    samples = []
    for row in data["samples"]:
        i, t = row["sample_index"], row["time_s"]
        if (
            type(i) is not int
            or i >= src.samples
            or t > src.last_time_s
            or (samples and (i != samples[-1].sample_index + 1 or t <= samples[-1].time_s))
        ):
            raise ValueError("Invalid sample clock")
        states = tuple(_state(r, src, thrust) for r in row["states"])
        if tuple(s.object_id for s in states) != names or (row["range_rate_km_s"] is not None) != relative:
            raise ValueError("Sample does not match selection")
        samples.append(Sample(i, t, states, row["range_rate_km_s"]))
    events = tuple(Event(**r) for r in data["events"])
    result = Selection(src, names, tuple(samples), events, thrust, relative, scope["prefix_reason"])
    if result.interval_s != tuple(scope["interval_s"]) or len({e.event_id for e in events}) != len(events):
        raise ValueError("Changed interval or duplicate event")
    for event in events:
        if (
            type(event.sample_index) is not int
            or not samples[0].sample_index <= event.sample_index <= samples[-1].sample_index
        ):
            raise ValueError("Event has no retained sample")
        if event.event_type != "termination" and event.object_id not in (None, *names):
            raise ValueError("Event outside selection")
    return result
