"""Read fixed B1 bundles in an embedded Python with no third-party packages.

This validates only the closed subset emitted by schema.schemas(). It never
interprets schema instructions supplied by a data file.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

from .codec import _LIMITS, _digest, decode
from .records import Selection

_KEYWORDS = {
    "$schema",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "anyOf",
    "const",
    "items",
    "minItems",
    "maxItems",
    "uniqueItems",
    "enum",
    "minLength",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
}


def _valid(value, rule):
    if rule.keys() - _KEYWORDS:
        raise ValueError("Unsupported scene schema keyword")
    if "anyOf" in rule:
        return any(_valid(value, r) for r in rule["anyOf"])
    if "const" in rule:
        return value == rule["const"]
    if "enum" in rule:
        return value in rule["enum"]
    kind = rule["type"]
    if kind == "object":
        fields = rule["properties"]
        return (
            isinstance(value, dict)
            and rule["additionalProperties"] is False
            and value.keys() == fields.keys() == set(rule["required"])
            and all(_valid(value[name], field) for name, field in fields.items())
        )
    if kind == "array":
        return (
            isinstance(value, list)
            and rule["minItems"] <= len(value) <= rule["maxItems"]
            and all(_valid(v, rule["items"]) for v in value)
            and (not rule.get("uniqueItems") or len(set(value)) == len(value))
        )
    if kind == "string":
        return (
            isinstance(value, str)
            and len(value) >= rule.get("minLength", 0)
            and ("pattern" not in rule or re.fullmatch(rule["pattern"], value) is not None)
        )
    if kind in ("number", "integer"):
        return (
            type(value) in (int, float)
            and (kind == "number" or type(value) is int)
            and math.isfinite(value)
            and rule.get("minimum", -math.inf) <= value <= rule.get("maximum", math.inf)
            and value > rule.get("exclusiveMinimum", -math.inf)
        )
    if kind == "boolean":
        return type(value) is bool
    if kind == "null":
        return value is None
    raise ValueError("Unsupported scene schema type")


def _validate(name, value, schema):
    if not _valid(value, schema):
        raise ValueError(f"Invalid {name} for this scene reader")


def load(path: str | Path, *, expected_sha256: str | None = None) -> Selection:
    """Load trusted local data. Pin an independent digest to detect replacement."""
    root = Path(path)
    files = {}
    for name, limit in _LIMITS.items():
        member = root / name
        if member.is_symlink() or not member.is_file():
            raise ValueError(f"Expected a regular {name}")
        with member.open("rb") as stream:
            files[name] = stream.read(limit + 1)
        if len(files[name]) > limit:
            raise ValueError(f"Oversize {name}")
    digest = _digest(files["manifest.json"])
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Unexpected scene manifest digest")
    return replace(decode(files, _validate), _identity=digest)
