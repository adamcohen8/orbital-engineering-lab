"""Content-bound local resources. No network or executable providers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

DATA_ROOT = Path(__file__).with_name("data")
MAX_RESOURCE_BYTES = 32 * 1024 * 1024
MAX_PDS_SHA_BYTES = 128 * 1024 * 1024
# A source file may contain more terms than the primary Moon evaluator
# supports. Keep this admission bound aligned with the native constructor.
# The normalized Moon path is bounded at degree 1200. This is a resource
# admission limit and does not claim that every 1200-degree field has been
# flight-qualified.
MAX_MOON_PDS_SHA_DEGREE = 1200


@dataclass(frozen=True)
class ResourceReceipt:
    path: str
    sha256: str
    size_bytes: int

    @classmethod
    def read(
        cls,
        path: str | Path,
        expected_sha256: str | None = None,
        *,
        max_bytes: int = MAX_RESOURCE_BYTES,
    ) -> tuple[ResourceReceipt, bytes]:
        p = Path(path).resolve()
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("Planetary resource max_bytes must be a positive integer")
        if p.stat().st_size > max_bytes:
            raise ValueError(f"Planetary declarative resource exceeds {max_bytes} bytes: {p}")
        with p.open("rb") as stream:
            content = stream.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError(f"Planetary declarative resource exceeds {max_bytes} bytes: {p}")
        digest = hashlib.sha256(content).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"Planetary resource SHA256 mismatch: {p}")
        return cls(str(p), digest, len(content)), content

    def verify(self) -> None:
        # Reuse the size recorded at ingestion. This permits a deliberately
        # admitted large PDS field to be reverified while still rejecting a
        # replacement that grows beyond the originally accepted resource.
        self.read(self.path, self.sha256, max_bytes=max(MAX_RESOURCE_BYTES, self.size_bytes))


def read_json(path: str | Path, expected_sha256: str | None = None):
    receipt, data = ResourceReceipt.read(path, expected_sha256)

    def invalid_constant(value):
        raise ValueError(f"Nonfinite planetary JSON value: {value}")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate planetary JSON key: {key}")
            result[key] = value
        return result

    result = json.loads(
        data, parse_constant=invalid_constant, object_pairs_hook=unique_pairs
    )
    json.dumps(result, allow_nan=False)
    return receipt, result


def publish_json(path, value):
    """Publish a complete JSON product without replacing an existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def semantic_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def tdb_interval(start, end):
    """Format TDB coordinates on their own calendar, without a UTC conversion."""
    def endpoint(seconds):
        try:
            value = float(seconds)
            if not math.isfinite(value):
                raise ValueError
            return (datetime(2000, 1, 1, 12) + timedelta(seconds=value)).isoformat()
        except (OverflowError, TypeError, ValueError):
            return f"{seconds!s} seconds past J2000"
    return [endpoint(start), endpoint(end)]


def require_time_coverage(dataset, bounds, requested):
    try:
        low, high = (float(value) for value in bounds)
        start, end = (float(value) for value in requested)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{dataset} has non-numeric time coverage") from exc
    if not all(math.isfinite(value) for value in (low, high, start, end)):
        raise ValueError(f"{dataset} has non-finite time coverage")
    if low >= high:
        raise ValueError(f"{dataset} has an invalid time coverage interval")
    if low <= start <= end <= high:
        return
    raise ValueError(
        f"{dataset} does not cover the requested interval "
        f"{' to '.join(tdb_interval(start, end))} TDB; supported interval "
        f"{' to '.join(tdb_interval(low, high))} TDB "
        f"([{low!s}, {high!s}] seconds past J2000, inclusive)"
    )
