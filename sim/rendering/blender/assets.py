"""Data-only registrations for rigid spacecraft. Body positions are relative to the OEL anchor."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import glb


def _read(value, limit, suffix):
    if isinstance(value, bytes):
        raw = value
    else:
        path = Path(value)
        if path.suffix.lower() != suffix or path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular local {suffix} file")
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversize asset input")
    return raw


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
        raise ValueError("Invalid asset identifier")
    return value


def _unit(axis):
    v = glb.vector(axis)
    if abs(math.hypot(*v) - 1) > 1e-7:
        raise ValueError("Expected a unit axis")
    return v


def _rotation(matrix):
    if not isinstance(matrix, list) or len(matrix) != 3:
        raise ValueError("Expected a 3x3 mesh-to-body rotation")
    x, y, z = map(_unit, matrix)
    if (
        math.dist((x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]), z) > 1e-7
        or abs(sum(a * b for a, b in zip(x, y))) > 1e-7
    ):
        raise ValueError("Expected a proper orthonormal mesh-to-body rotation")
    return x, y, z


def _manifest(row, raw):
    glb.fields(
        row,
        "schema id revision sha256 source rights credit units pivot body_from_mesh dimensions_m nose_mesh attachments materials",
    )
    if row["schema"] != "oel.spacecraft_asset.v1" or row["materials"] != ["opaque_metallic_roughness"]:
        raise ValueError("Unsupported asset schema or material features")
    if row["sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("GLB digest mismatch")
    _id(row["id"])
    _id(row["revision"])
    for key in ("source", "rights", "credit"):
        if not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > 1024:
            raise ValueError(f"Missing or invalid {key}")
    if row["units"] not in ("m", "cm", "mm"):
        raise ValueError("Unsupported asset units")
    _unit(row["nose_mesh"])
    if not isinstance(row["attachments"], dict) or len(row["attachments"]) > 64:
        raise ValueError("Invalid attachments")
    for name, mount in row["attachments"].items():
        _id(name)
        glb.fields(mount, "position_body_m axis_body")
        glb.vector(mount["position_body_m"])
        _unit(mount["axis_body"])
    return _rotation(row["body_from_mesh"]), glb.vector(row["pivot"]), glb.vector(row["dimensions_m"], lo=1e-6)


@dataclass(frozen=True)
class Asset:
    """Portable registration. Immutable bytes are rechecked before creating Blender data."""

    manifest_bytes: bytes = field(repr=False)
    glb_bytes: bytes = field(repr=False)

    @property
    def manifest(self):
        return glb.document(self.manifest_bytes)

    @property
    def digest(self):
        return hashlib.sha256(self.manifest_bytes).hexdigest()

    def validated_mesh(self):
        row = self.manifest
        rotation, pivot, declared = _manifest(row, self.glb_bytes)
        mesh = glb.decode(self.glb_bytes)
        unit = {"m": 1.0, "cm": 0.01, "mm": 0.001}[row["units"]]
        lo, hi = glb.bounds(
            tuple(
                tuple(unit * sum((v - p) * r for v, p, r in zip(point, pivot, axis)) for axis in rotation)
                for point in mesh.points
            )
        )
        if any(not math.isclose(b - a, d, rel_tol=1e-5, abs_tol=1e-7) for a, b, d in zip(lo, hi, declared)):
            raise ValueError("Declared dimensions do not match the registered body bounds")
        return mesh, unit


def register_asset(manifest, glb_file, *, expected_sha256=None):
    """Read an explicit manifest and GLB. Manifest fields never select resources."""
    if isinstance(manifest, dict):
        manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    asset = Asset(_read(manifest, 65536, ".json"), _read(glb_file, glb.MAX_BYTES, ".glb"))
    if expected_sha256 is not None and asset.digest != expected_sha256:
        raise ValueError("Asset manifest digest mismatch")
    asset.validated_mesh()
    return asset


def checked_twin(row):
    glb.fields(row, "schema id version dimensions_m")
    if row["schema"] not in ("oel.spacecraft_twin.v0", "oel.spacecraft_twin.v1"):
        raise ValueError("Unsupported twin schema")
    dims = row["dimensions_m"]
    if dims is not None and not isinstance(dims, (tuple, list)):
        raise ValueError("Invalid twin dimensions")
    return dict(
        schema=row["schema"],
        id=_id(row["id"]),
        version=_id(row["version"]),
        dimensions_m=None if dims is None else glb.vector(list(dims), lo=1e-6),
    )


def twin_summary(model):
    """Copy the ID, revision and explicit body extents. Never follow physical profile paths."""
    if not isinstance(model, dict):
        raise ValueError("Supply a spacecraft twin mapping")
    schema = model.get("schema")
    if schema == "oel.spacecraft_twin.v1":
        identifier = model.get("id")
        metadata = model.get("metadata", {})
    elif schema == "oel.spacecraft_twin.v0":
        identifier = model.get("object_id")
        metadata = model.get("geometry", {})
    else:
        raise ValueError("Unsupported twin schema")
    if not isinstance(metadata, dict):
        raise ValueError("Invalid twin metadata")
    return checked_twin(
        dict(schema=schema, id=identifier, version=model.get("version"), dimensions_m=metadata.get("dimensions_m"))
    )
