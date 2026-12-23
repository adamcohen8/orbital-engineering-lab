"""Camera geometry on recorded evidence. Evaluated without Blender or NumPy."""

from __future__ import annotations

import math

from . import geometry


def vector(v):
    if not isinstance(v, (tuple, list)) or len(v) != 3 or not all(geometry.finite(x) for x in v):
        raise ValueError("Expected a finite three-component camera vector")
    return tuple(v)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(v, k):
    return tuple(x * k for x in v)


def difference(a, b):
    return add(a, scale(b, -1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    i, j, k = b
    return y * k - z * j, z * i - x * k, x * j - y * i


def unit(v):
    n = math.hypot(*v)
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("Degenerate camera direction or RIC state")
    return scale(v, 1 / n)


def transform(columns, v):
    return tuple(dot(row, v) for row in zip(*columns, strict=True))


def ric(state):
    """Columns of C_IR as in sim.utils.frames.ric_dcm_ir_from_rv."""
    r = unit(state.position_km)
    h = cross(r, unit(state.velocity_km_s))
    if math.hypot(*h) < 1e-9 or math.hypot(*cross(state.position_km, state.velocity_km_s)) <= 1e-12:
        raise ValueError("Undefined RIC angular momentum")
    c = unit(h)
    return r, unit(cross(c, r)), c


def check_convention(convention):
    if convention not in ("rectangular", "curvilinear"):
        raise ValueError("Choose rectangular or curvilinear RIC")


def _radius_m(chief):
    return 1000 * math.hypot(*chief.position_km)


def _relative_m(chief, position_km, axes, convention):
    """Position part of OEL ric_rect_to_curv, in metres, for standalone Blender."""
    delta = geometry.local_m(position_km, chief.position_km)
    radial, along, normal = (dot(axis, delta) for axis in axes)
    if convention == "rectangular":
        return radial, along, normal
    radius = _radius_m(chief)
    x = radius + radial
    planar = math.hypot(x, along)
    distance = math.hypot(planar, normal)
    if distance <= 1e-12 * radius or planar <= 1e-12 * distance:
        raise ValueError("Undefined curvilinear RIC longitude at the origin or pole")
    return distance - radius, radius * math.atan2(along, x), radius * math.atan2(normal, planar)


def ric_position(clock, index, chief, deputy, convention):
    check_convention(convention)
    state = clock.state(chief, index)
    return _relative_m(state, clock.state(deputy, index).position_km, ric(state), convention)


def ric_trail(clock, index, chief, deputy, convention):
    """Use each sample's own chief frame. Never connect across cuts or the longitude seam."""
    clock.at(index)
    segments = []
    previous = None
    for frame in clock.frames[: index + 1]:
        if frame.hold:
            continue
        point = ric_position(clock, frame.index, chief, deputy, convention)
        longitude = point[1] / _radius_m(clock.state(chief, frame.index)) if convention == "curvilinear" else 0
        if frame.cut or previous is None or abs(longitude - previous) > math.pi:
            segments.append([])
        segments[-1].append(point)
        previous = longitude
    return tuple(tuple(segment) for segment in segments)


def _curvilinear_eye(chief, axes, offset_m, follow=None):
    """Add an offset in the chief's chart, then map the point back to physical ECI km."""
    radius = _radius_m(chief)
    if abs(offset_m[1]) > math.pi * radius:
        raise ValueError("Curvilinear in-track offset cannot exceed half a revolution")
    if follow is not None:
        offset_m = add(_relative_m(chief, follow.position_km, axes, "curvilinear"), offset_m)
    radial, along, normal = offset_m
    r = radius + radial
    if r <= 0 or abs(normal) >= math.pi / 2 * radius or not all(map(math.isfinite, offset_m)):
        raise ValueError("Curvilinear RIC needs positive radius and latitude strictly between the poles")
    # OEL ric_curv_to_rect position map. Up vectors remain local directions.
    lon, lat = along / radius, normal / radius
    planar = r * math.cos(lat)
    rect = planar * math.cos(lon) - radius, planar * math.sin(lon), r * math.sin(lat)
    return add(chief.position_km, scale(transform(axes, rect), 0.001))


def _roll(previous, current):
    # Parallel transport the previous right axis by the shortest gaze rotation.
    # A sign change after transport means more than 90 degrees of roll in one tick.
    old, _, a = previous
    right, _, b = current
    v = cross(a, b)
    if 1 + dot(a, b) < 1e-9:
        raise ValueError("Ambiguous gaze reversal. Declare a camera cut")
    rotated = add(add(old, cross(v, old)), scale(cross(v, cross(v, old)), 1 / (1 + dot(a, b))))
    if dot(rotated, right) < -1e-7:
        raise ValueError("Camera roll flip. Choose another up vector or declare a cut")


def _raw(sample, policy):
    """Return the unsmoothed eye, aim and up in ECI km and a dimensionless up vector."""
    states = {s.object_id: s for s in sample.states}
    mode = policy["mode"]
    if mode == "inertial":
        return policy["position_eci_km"], policy["focus_eci_km"], policy["up_eci"]
    convention = policy.get("ric_convention", "rectangular")
    check_convention(convention)
    if mode == "ric":
        state = states[policy["chief"]]
        axes = ric(state)
        if convention == "curvilinear":
            eye = _curvilinear_eye(state, axes, policy["offset_ric_m"])
        else:
            offset = transform(axes, policy["offset_ric_m"])
            eye = add(state.position_km, scale(offset, 0.001))
        return eye, state.position_km, transform(axes, policy["up_ric"])
    a, b = states[policy["follow"]], states[policy["look_at"]]
    if a.position_km == b.position_km:
        raise ValueError("Coincident follow and target positions")
    offset = policy["offset_m"]
    frame = policy["offset_frame"]
    if convention == "curvilinear":
        if frame not in ("follow_ric", "target_ric"):
            raise ValueError("Curvilinear offsets require follow_ric or target_ric")
        if frame == "target_ric":
            eye = _curvilinear_eye(b, ric(b), offset, follow=a)
        else:
            eye = _curvilinear_eye(a, ric(a), offset)
        return eye, b.position_km, policy["up_eci"]
    if frame != "eci":
        offset = transform(ric(b if frame == "target_ric" else a), offset)
    return add(a.position_km, scale(offset, 0.001)), b.position_km, policy["up_eci"]


def poses(clock, policy):
    """Plan on unique recorded epochs. Smooth chase eyes only, never across cuts."""
    if policy["mode"] == "onboard":
        from mathutils import Quaternion

        axes = geometry.camera_basis(scale(policy["axis_body"], -1), policy["up_body"])
        for frame in clock.frames:
            state = clock.state(policy["vehicle"], frame.index)
            if state.q_bn is None:
                raise ValueError("Onboard view requires recorded attitude")
            rotation = Quaternion(geometry.attitude(state.q_bn)).to_matrix().transposed()
            eye = add(
                geometry.local_m(state.position_km, frame.origin_km), transform(rotation, policy["position_body_m"])
            )
            yield eye, tuple(transform(rotation, axis) for axis in axes)
        return
    unique = [f for f in clock.frames if not f.hold]
    raw = [_raw(clock.evidence.at(f.sample_index), policy) for f in unique]
    radius = policy.get("smooth_radius", 0)
    previous = None
    i = 0
    for frame in clock.frames:
        if not frame.hold:
            eye, aim, up = raw[i]
            if radius:
                window = [
                    raw[j][0]
                    for j in range(max(0, i - radius), min(len(raw), i + radius + 1))
                    if unique[j].segment == frame.segment
                ]
                eye = tuple(math.fsum(c) / len(window) for c in zip(*window, strict=True))
            back = unit(difference(eye, aim))
            if math.hypot(*cross(unit(up), back)) < 1e-7:
                raise ValueError("Undefined up direction")
            basis = geometry.camera_basis(back, up)
            if previous and not frame.cut:
                _roll(previous, basis)
            previous = basis
            pose = geometry.local_m(eye, frame.origin_km), basis
            i += 1
        yield pose


def project(point, eye, basis, optics):
    """Top-left corner origin. Pixel (i,j) has centre (i+.5,j+.5)."""
    x, y, z = (dot(axis, difference(point, eye)) for axis in basis)
    depth = -z
    pixel = None
    if depth <= 0:
        status = "behind"
    else:
        k = depth if optics["type"] == "PERSP" else 1.0
        u = optics["cx"] + optics["fx"] * x / k
        v = optics["cy"] - optics["fy"] * y / k
        pixel = (u, v)
        if depth < optics["near_m"]:
            status = "near_clipped"
        elif depth > optics["far_m"]:
            status = "far_clipped"
        elif not (0 <= u < optics["width"] and 0 <= v < optics["height"]):
            status = "outside"
        else:
            status = "in_frame"
    return dict(pixel=pixel, depth_m=depth, status=status)
