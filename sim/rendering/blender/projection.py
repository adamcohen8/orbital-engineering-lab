"""Inspect the evaluated Blender camera and project local landmarks at exact recorded keys."""

from __future__ import annotations

import math

from . import bake, cameras
from . import camera_geometry as cg


def _optics(camera, graph, render, policy):
    data = camera.data
    width, height = cameras.dimensions(render)
    ax, ay = render.pixel_aspect_x, render.pixel_aspect_y
    result = dict(
        type=data.type,
        width=width,
        height=height,
        pixel_aspect=(ax, ay),
        aspect=cameras.aspect(render),
        sensor_fit=data.sensor_fit,
        sensor_mm=(data.sensor_width, data.sensor_height),
        lens_mm=data.lens,
        shift=(data.shift_x, data.shift_y),
        near_m=data.clip_start,
        far_m=data.clip_end,
        depth_of_field=data.dof.use_dof,
    )
    if policy["mode"] == "onboard" and (
        data.type != "PERSP"
        or data.sensor_fit != "HORIZONTAL"
        or data.sensor_width != 36
        or data.shift_x
        or data.shift_y
        or not math.isclose(data.lens, policy["lens_mm"], rel_tol=1e-6)
    ):
        raise ValueError("Changed declared onboard intrinsics")
    if data.type not in ("PERSP", "ORTHO") or render.use_border or render.use_multiview:
        result["unsupported"] = "Only full-frame mono perspective and orthographic projection are verified"
        return result
    if data.clip_start >= data.clip_end:
        raise ValueError("Inverted camera clipping planes")
    # Check intrinsics independently of the evaluated world transform.
    vertical = data.sensor_fit == "VERTICAL"
    ratio = ay / ax
    fit_y = vertical or (data.sensor_fit == "AUTO" and width < height * ratio)
    span = height * ratio if fit_y else width
    sensor = data.sensor_height if vertical else data.sensor_width
    if data.type == "ORTHO":
        result["ortho_scale_m"] = data.ortho_scale
        fx = span / data.ortho_scale
    else:
        fx = span * data.lens / sensor
    fy = fx / ratio
    cx = width / 2 - span * data.shift_x
    cy = height / 2 + span * data.shift_y / ratio
    projection = camera.calc_matrix_camera(graph, x=width, y=height, scale_x=ax, scale_y=ay)
    offset = 2 if data.type == "PERSP" else 3
    sign = -1 if data.type == "PERSP" else 1
    native = (
        projection[0][0] * width / 2,
        projection[1][1] * height / 2,
        (1 + sign * projection[0][offset]) * width / 2,
        (1 - sign * projection[1][offset]) * height / 2,
    )
    if not all(math.isclose(x, y, rel_tol=2e-5, abs_tol=0.01) for x, y in zip((fx, fy, cx, cy), native, strict=True)):
        raise ValueError("Projection or pixel aspect mismatch")
    result.update(fx=fx, fy=fy, cx=cx, cy=cy)
    if data.type == "PERSP":
        result["fov_deg"] = tuple(
            math.degrees(math.atan2(c, f) + math.atan2(n - c, f)) for c, f, n in ((cx, fx, width), (cy, fy, height))
        )
    return result


def _extrinsics(camera, expected, tolerance):
    transform = camera.matrix_world
    eye = tuple(transform.translation)
    basis = tuple(tuple(transform.col[i][:3]) for i in range(3))
    if (
        not all(math.isfinite(x) for row in transform for x in row)
        or any(abs(math.hypot(*axis) - 1) > 1e-5 for axis in basis)
        or math.dist(cg.cross(*basis[:2]), basis[2]) > 1e-5
        or abs(cg.dot(*basis[:2])) > 1e-5
    ):
        raise ValueError("Camera must have a rigid right-handed basis")
    if expected is not None:
        position, axes = expected
        if math.dist(position, eye) > tolerance or any(
            math.dist(a, b) > 1e-5 for a, b in zip(axes, basis, strict=True)
        ):
            raise ValueError("Camera position, boresight or roll differs from the recorded policy")
    inverse = [(*axis, -cg.dot(eye, axis)) for axis in basis]
    return eye, basis, inverse


def _obstruction(scene, graph, point, eye, basis, optics, depth, owner):
    from mathutils import Vector

    # Trace from the near plane. For orthographic views the origin varies by pixel.
    if optics["type"] == "ORTHO":
        start = cg.add(point, cg.scale(basis[2], depth - optics["near_m"]))
    else:
        start = cg.add(eye, cg.scale(cg.difference(point, eye), optics["near_m"] / depth))
    delta = Vector(cg.difference(point, start))
    if delta.length <= 1e-6:
        return None
    hit, _, _, _, obj, _ = scene.ray_cast(graph, Vector(start), delta.normalized(), distance=delta.length)
    if not hit or obj == owner:
        return None
    return obj.name


def report(shot, landmarks_m, occlusion):
    import bpy

    scene = bpy.context.scene
    cam = scene.camera
    if not cam or cam.type != "CAMERA":
        raise ValueError("An active scene camera is required")
    if not shot.playback:
        raise ValueError("Bake recorded playback before inspecting cameras")
    if type(occlusion) is not bool or not isinstance(landmarks_m, dict):
        raise ValueError("Expected a landmark mapping and boolean occlusion flag")
    if any(not isinstance(k, str) or not k or k in shot._anchors for k in landmarks_m):
        raise ValueError("Use unique landmark names distinct from displayed object IDs")
    extra = {name: cg.vector(point) for name, point in landmarks_m.items()}
    if shot.origin != shot.playback.origin:
        raise ValueError("Shot origin changed since baking")
    bake.verify(shot)
    policy = cameras.check_camera(shot, cam)
    cameras.check_displays(shot, policy)
    frames = shot.playback.frames
    planned = cg.poses(shot.playback, policy) if policy["mode"] != "native" else (None for _ in frames)
    original = scene.frame_current, scene.frame_subframe
    rows = []
    try:
        for frame, expected in zip(frames, planned, strict=True):
            scene.frame_set(frame.number)
            if scene.camera != cam:
                raise ValueError("Camera switched during playback. Inspect one shot at a time")
            if "aspect" in policy and not math.isclose(cameras.aspect(scene.render), policy["aspect"], rel_tol=1e-6):
                raise ValueError("Changed image aspect ratio. Build a camera for the new framing")
            graph = bpy.context.evaluated_depsgraph_get()
            evaluated = cam.evaluated_get(graph)
            eye, basis, inverse = _extrinsics(evaluated, expected, shot.playback.resolution_m)
            optics = _optics(evaluated, graph, scene.render, policy)
            row = dict(
                frame=frame.number,
                sample_index=frame.sample_index,
                time_s=frame.time_s,
                cut=frame.cut,
                hold=frame.hold,
                origin_eci_km=frame.origin_km,
                eye_m=eye,
                world_to_camera=inverse,
                optics=optics,
                points={},
            )
            rows.append(row)
            if "unsupported" in optics:
                continue
            points = dict(extra)
            for oid, anchor in shot._anchors.items():
                if shot._markers[oid].evaluated_get(graph).matrix_world.to_3x3().determinant() <= 0:
                    raise ValueError("Mirrored or singular display geometry")
                points[oid] = tuple(anchor.evaluated_get(graph).matrix_world.translation)
            for name, point in points.items():
                item = cg.project(point, eye, basis, optics)
                item["local_m"] = point
                if occlusion and item["status"] == "in_frame":
                    blocker = _obstruction(
                        scene, graph, point, eye, basis, optics, item["depth_m"], shot._markers.get(name)
                    )
                    if blocker:
                        item.update(status="obscured", blocker=blocker)
                row["points"][name] = item
    finally:
        scene.frame_set(original[0], subframe=original[1])
        scene.camera = cam
    return dict(
        schema="oel.scene.camera.v1",
        manifest_sha256=shot.digest,
        camera=cam.name,
        policy=policy.copy(),
        axes="local ECI m to camera XYZ, +X right, +Y up, -Z forward",
        pixels="top left, right and down, half-integer centers, half-open bounds",
        occlusion="first evaluated geometry hit, no sensor claim" if occlusion else "unchecked",
        frames=rows,
    )
