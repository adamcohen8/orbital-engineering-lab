"""Pinned simulated binary-system tracks, separate from Earth review evidence."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from . import geometry

_HEADER = dict(
    schema="oel.binary.tracks.v1",
    kind="simulation",
    frame="binary_barycentric_inertial",
    position="km",
    size="m",
    time="elapsed_s",
    attitude="q_bn_wxyz",
)
_LIMIT = 64 << 20


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _vector(value, n):
    if not isinstance(value, list) or len(value) != n or not all(_number(x) for x in value):
        raise ValueError(f"Expected {n} finite coordinates")
    return tuple(value)


@dataclass(frozen=True)
class BodyTrack:
    dimensions_m: tuple
    positions_km: tuple
    q_bn: tuple | None


@dataclass(frozen=True)
class BinaryTracks:
    sha256: str
    model: str
    source_sha256: str
    primaries: tuple
    times_s: tuple
    tracks: Mapping[str, BodyTrack]

    def pose(self, body, index, *, origin_km):
        """Return a local translation in metres and the body-to-world Blender rotation if supplied."""
        if type(index) is not int or not 0 <= index < len(self.times_s):
            raise IndexError(index)
        origin = _vector(list(origin_km), 3)
        track = self.tracks[body]
        return geometry.local_m(track.positions_km[index], origin), track.q_bn[index] if track.q_bn else None

    def place(self, objects, index, *, origin_km):
        """Apply one common sample to unparented Blender anchors. Meshes and cameras belong to the author."""
        from .bake import assign

        if (
            self.tracks.keys() != objects.keys()
            or len(set(objects.values())) != len(objects)
            or any(obj.parent is not None or obj.constraints for obj in objects.values())
        ):
            raise ValueError("Provide one independent anchor per track")
        poses = {key: self.pose(key, index, origin_km=origin_km) for key in self.tracks}
        for key, obj in objects.items():
            assign(obj, *poses[key])


def _decode(raw):
    if len(raw) > _LIMIT:
        raise ValueError("Binary tracks exceed 64 MiB")
    data = json.loads(raw.decode("utf8"))
    if (
        not isinstance(data, dict)
        or _encode(data) != raw
        or data.keys() != _HEADER.keys() | {"model", "source_sha256", "primaries", "times_s", "tracks"}
        or any(data[k] != v for k, v in _HEADER.items())
    ):
        raise ValueError("Expected canonical binary tracks with explicit simulated frame and units")
    model = data["model"]
    source = data["source_sha256"]
    if (
        not isinstance(model, str)
        or not model.strip()
        or len(model) > 512
        or not isinstance(source, str)
        or not re.fullmatch("[a-f0-9]{64}", source)
    ):
        raise ValueError("Supply a model description and source SHA-256")
    times = data["times_s"]
    if (
        not isinstance(times, list)
        or not 2 <= len(times) <= 10000
        or not all(_number(t) and t >= 0 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Use increasing elapsed sample times")
    rows = data["tracks"]
    pair = data["primaries"]
    if (
        not isinstance(rows, dict)
        or not 2 <= len(rows) <= 512
        or not isinstance(pair, list)
        or len(pair) != 2
        or pair[0] == pair[1]
        or not all(isinstance(k, str) and k in rows for k in pair)
    ):
        raise ValueError("Identify two distinct primary bodies")
    bodies = {}
    for key, row in rows.items():
        if (
            not re.fullmatch("[A-Za-z0-9_.-]{1,64}", key)
            or not isinstance(row, dict)
            or set(row) != {"positions_km", "q_bn", "dimensions_m"}
        ):
            raise ValueError("Invalid track ID or fields")
        size = _vector(row["dimensions_m"], 3)
        points = row["positions_km"]
        if min(size) <= 0 or not isinstance(points, list) or len(points) != len(times):
            raise ValueError("Require positive body dimensions and one position per epoch")
        rotations = row["q_bn"]
        if rotations is not None:
            if not isinstance(rotations, list) or len(rotations) != len(times):
                raise ValueError("Require one orientation per epoch or null")
            rotations = tuple(geometry.attitude(_vector(q, 4)) for q in rotations)
        bodies[key] = BodyTrack(size, tuple(_vector(p, 3) for p in points), rotations)
    return BinaryTracks(
        hashlib.sha256(raw).hexdigest(), model, source, tuple(pair), tuple(times), MappingProxyType(bodies)
    )


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def export_binary(path, *, model, source_sha256, primaries, times_s, tracks):
    """Freeze an explicitly simulated set of barycentric tracks. No frame conversion or propagation."""
    raw = _encode(
        dict(_HEADER, model=model, source_sha256=source_sha256, primaries=primaries, times_s=times_s, tracks=tracks)
    )
    result = _decode(raw)
    with Path(path).open("xb") as f:
        f.write(raw)
    return result.sha256


def load_binary(path, *, expected_sha256):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Use a regular binary track file")
    with path.open("rb") as f:
        raw = f.read(_LIMIT + 1)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Unexpected binary track digest")
    return _decode(raw)
