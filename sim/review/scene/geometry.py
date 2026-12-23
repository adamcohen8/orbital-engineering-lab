"""ECI-aligned local geometry shared by OEL and Blender. No renderer dependencies."""

from __future__ import annotations

import math

from .records import finite


def origin_at(sample, origin):
    if isinstance(origin, str):
        for state in sample.states:
            if state.object_id == origin:
                return state.position_km
        raise KeyError(origin)
    if not isinstance(origin, tuple) or len(origin) != 3 or not all(finite(v) for v in origin):
        raise ValueError("Use an object ID or a fixed ECI origin in km")
    return origin


def local_m(position_km, origin_km):
    """Subtract before scaling or narrowing. Directions never pass through here."""
    point = tuple((x - y) * 1000 for x, y in zip(position_km, origin_km, strict=True))
    if not all(math.isfinite(v) and abs(v) <= 1e12 for v in point):
        raise ValueError("Position outside the local marker envelope")
    return point


def positions(sample, origin_km):
    return {s.object_id: local_m(s.position_km, origin_km) for s in sample.states}


def source_spacing_m(sample, origin_km):
    """Worst binary64 spacing of a source component before subtraction."""
    return 1000 * max(math.ulp(x) for p in (origin_km, *(s.position_km for s in sample.states)) for x in p)


def attitude(q_bn, previous=None):
    """OEL uses passive C_bn. The same wxyz is the active body-to-world rotation in Blender."""
    if q_bn is None:
        return None
    norm = math.hypot(*q_bn)
    if not math.isfinite(norm) or abs(norm - 1) > 1e-5:
        raise ValueError("Invalid recorded attitude")
    if previous is not None and sum(x * y for x, y in zip(q_bn, previous)) < 0:
        norm = -norm
    return tuple(v / norm for v in q_bn)


def camera_basis(back, up=(0, 0, 1)):
    """World directions for camera +X, +Y and +Z. Optical axis is -Z."""

    def unit(v):
        n = math.hypot(*v)
        if not math.isfinite(n) or n < 1e-12:
            raise ValueError("Degenerate camera basis")
        return tuple(c / n for c in v)

    def cross(a, b):
        x, y, z = a
        i, j, k = b
        return y * k - z * j, z * i - x * k, x * j - y * i

    back = unit(back)
    right = unit(cross(unit(up), back))
    return right, cross(back, right), back
