"""Read a pinned, sample-aligned Earth context in OEL or embedded Python."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .codec import _bytes, _digest
from .records import Selection, Vector, finite
from .schema import BASIS

LIMIT = 8_000_000
SUN = "OEL analytic_enhanced Earth-to-Sun ECI km"


def require_earth(evidence):
    # The v1 reader only accepts the closed Earth/ECI basis, including offline.
    if type(evidence) is not Selection or BASIS["origin"] != "Earth" or BASIS["axes"] != "ECI":
        raise ValueError("An Earth ECI selection is required")
    return evidence.verified_digest()


def header(evidence, sunlight):
    digest = require_earth(evidence)
    source = evidence.source
    if source.initial_jd_utc is None:
        raise ValueError("Earth registration requires an absolute epoch. Use unregistered studio lighting")
    if (source.frame_model, source.time_scale_model) != ("simple_gmst", "utc_only"):
        raise ValueError("Earth registration supports only simple_gmst with utc_only")
    return dict(
        schema="oel.scene.earth.v1",
        manifest_sha256=digest,
        initial_jd_utc=source.initial_jd_utc,
        frame_model=source.frame_model,
        time_scale_model=source.time_scale_model,
        rotation="OEL ECEF to ECI, Greenwich unit vector",
        sun_provider=SUN if sunlight else None,
        objects=list(evidence.objects),
    )


@dataclass(frozen=True)
class EarthRow:
    sample_index: int
    time_s: float
    greenwich: Vector
    sun_eci_km: Vector | None
    sunlit: tuple[float | None, ...]


@dataclass(frozen=True)
class EarthContext:
    manifest_sha256: str
    sha256: str
    rows: tuple[EarthRow, ...]

    def at(self, key):
        if type(key) is not int:
            raise KeyError(key)
        i = key - self.rows[0].sample_index
        if not 0 <= i < len(self.rows) or self.rows[i].sample_index != key:
            raise KeyError(key)
        return self.rows[i]

    def verify(self, evidence):
        meta = header(evidence, self.rows[0].sun_eci_km is not None)
        if self.manifest_sha256 != meta["manifest_sha256"] or self.sha256 != _digest(encode(meta, self.rows)):
            raise ValueError("Changed Earth context or different scene selection")


def encode(meta, rows):
    from dataclasses import asdict

    return _bytes(dict(meta, rows=[asdict(r) for r in rows]))


def _vector(v):
    if not isinstance(v, list) or len(v) != 3 or not all(finite(x) for x in v):
        raise ValueError("Invalid Earth reference vector")
    return tuple(v)


def decode(evidence, raw, expected_sha256):
    if len(raw) > LIMIT or _digest(raw) != expected_sha256:
        raise ValueError("Oversized Earth context or unexpected digest")
    try:
        packet = json.loads(raw.decode("utf-8"))
    except (RecursionError, UnicodeError) as exc:
        raise ValueError("Invalid Earth JSON") from exc
    if not isinstance(packet, dict):
        raise ValueError("Invalid Earth context")
    rows = packet.pop("rows", None)
    solar = packet.get("sun_provider") is not None
    if packet != header(evidence, solar) or not isinstance(rows, list) or len(rows) != len(evidence.samples):
        raise ValueError("Earth context does not match the selected evidence")
    result = []
    for row, sample in zip(rows, evidence.samples, strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != set(EarthRow.__annotations__)
            or type(row["sample_index"]) is not int
            or row["sample_index"] != sample.sample_index
            or not finite(row["time_s"])
            or row["time_s"] != sample.time_s
        ):
            raise ValueError("Earth sample identity mismatch")
        axis = _vector(row["greenwich"])
        if abs(math.hypot(*axis) - 1) > 1e-10 or axis[2] != 0:
            raise ValueError("Invalid Greenwich reference")
        sun = row["sun_eci_km"]
        if solar:
            sun = _vector(sun)
            if not 1.4e8 < math.hypot(*sun) < 1.6e8:
                raise ValueError("Invalid Earth-to-Sun distance")
        elif sun is not None:
            raise ValueError("Sun vector lacks provider evidence")
        values = row["sunlit"]
        if (
            not isinstance(values, list)
            or len(values) != len(evidence.objects)
            or any(x is not None and (not finite(x) or not 0 <= x <= 1) for x in values)
        ):
            raise ValueError("Invalid recorded sunlight fraction")
        result.append(EarthRow(sample.sample_index, sample.time_s, axis, sun, tuple(values)))
    ctx = EarthContext(packet["manifest_sha256"], expected_sha256, tuple(result))
    ctx.verify(evidence)
    return ctx


def load_earth_context(evidence, path, *, expected_sha256):
    """Require the digest retained independently by the OEL exporter."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular Earth context file")
    with path.open("rb") as stream:
        return decode(evidence, stream.read(LIMIT + 1), expected_sha256)
