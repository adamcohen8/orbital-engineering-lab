"""Blender camera policies. Bake the observer separately from the evidence."""

from __future__ import annotations

import json
import math

from . import bake, display, geometry
from . import camera_geometry as cg


def object_id(shot, item):
    if isinstance(item, str) and item in shot._anchors:
        return item
    for oid, anchor in shot._anchors.items():
        if item == anchor or item == shot._markers[oid]:
            return oid
    raise ValueError("Choose an active marker, spacecraft, anchor or displayed object ID")


def onboard(shot, vehicle, mount, up_body, lens_mm):
    oid = object_id(shot, vehicle)
    if not shot.evidence.source.attitude_enabled:
        raise ValueError("Onboard camera requires recorded attitude")
    if mount not in shot._mounts[oid]:
        raise ValueError("Choose a registered body mount")
    row = shot.asset_report()["objects"][oid]
    if row["mode"] != "true_distance" or not display._registered(shot, oid, shot._markers[oid]):
        raise ValueError("Onboard view requires a registered true-scale spacecraft")
    spec = row["asset"]["attachments"][mount]
    return build(
        shot,
        lens_mm,
        dict(
            mode="onboard",
            vehicle=oid,
            mount=mount,
            up_body=cg.vector(up_body),
            registration_sha256=row["registration_sha256"],
            axis_body=tuple(spec["axis_body"]),
            position_body_m=tuple(spec["position_body_m"]),
        ),
    )


def activate(shot, camera):
    import bpy

    scene = bpy.context.scene
    if not camera or camera.type != "CAMERA" or scene.objects.get(camera.name) != camera:
        raise ValueError("Choose a camera in the active scene")
    scene.camera = camera
    shot._camera = camera
    shot.update_labels()
    return camera


def build(shot, lens_mm, policy):
    import bpy
    from mathutils import Matrix, Vector

    if not shot.playback:
        raise ValueError("Bake recorded playback before creating a camera rig")
    if not geometry.finite(lens_mm) or not 5 <= lens_mm <= 250:
        raise ValueError("Declare a camera lens between 5 and 250 mm")
    if policy.get("offset_frame", "eci") not in ("eci", "follow_ric", "target_ric"):
        raise ValueError("Choose eci, follow_ric or target_ric for the offset frame")
    radius = policy.get("smooth_radius", 0)
    if type(radius) is not int or not 0 <= radius <= 60:
        raise ValueError("Choose a smoothing radius from 0 to 60 recorded samples")
    if shot.origin != shot.playback.origin:
        raise ValueError("Shot origin changed since baking")
    if policy["mode"] == "onboard" and shot.playback.resolution_m > 0.001:
        raise ValueError("Onboard cameras require millimetre playback precision. Use a local origin")
    policy = dict(policy, lens_mm=lens_mm, manifest_sha256=shot.digest, aspect=aspect(bpy.context.scene.render))
    poses = list(cg.poses(shot.playback, policy))
    for eye, _ in poses:
        if math.dist(eye, Vector(eye)) > shot.playback.resolution_m:
            raise ValueError("Camera position loses precision. Choose a nearer origin")
    data = bpy.data.cameras.new("OEL | " + policy["mode"])
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.lens = lens_mm
    data.clip_start = 0.01
    data.clip_end = 1e8
    cam = bpy.data.objects.new(data.name, data)
    shot.collection.objects.link(cam)
    cam.rotation_mode = "QUATERNION"
    cam["oel_camera"] = json.dumps(policy, sort_keys=True)
    cam["oel_manifest"] = shot.digest
    scene = bpy.context.scene
    try:
        for frame, (eye, basis) in zip(shot.playback.frames, poses, strict=True):
            cam.location = eye
            cam.rotation_quaternion = Matrix(basis).transposed().to_quaternion()
            for path in ("location", "rotation_quaternion"):
                if not cam.keyframe_insert(data_path=path, frame=frame.number):
                    raise ValueError("Camera key insertion failed")
        for curve in cam.animation_data.action.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "CONSTANT"
            curve.update()
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
        shot._views[cam] = policy
        return activate(shot, cam)
    except Exception:
        shot._views.pop(cam, None)
        bpy.data.objects.remove(cam, do_unlink=True)
        bpy.data.cameras.remove(data)
        raise


def dimensions(render):
    return tuple(max(1, n * render.resolution_percentage // 100) for n in (render.resolution_x, render.resolution_y))


def aspect(render):
    w, h = dimensions(render)
    return w * render.pixel_aspect_x / (h * render.pixel_aspect_y)


def check_camera(shot, cam):
    if cam.get("oel_manifest", shot.digest) != shot.digest:
        raise ValueError("Active camera belongs to different evidence")
    if cam not in shot._views:
        return dict(mode="native")
    policy = shot._views[cam]
    if cam.get("oel_camera") != json.dumps(policy, sort_keys=True) or cam.get("oel_manifest") != shot.digest:
        raise ValueError("Changed camera policy or source")
    if (
        cam.parent
        or cam.constraints
        or not cam.animation_data
        or cam.animation_data.drivers
        or cam.animation_data.nla_tracks
    ):
        raise ValueError("Changed camera rig. Use a separate native camera for custom motion")
    bake.verify_keys(cam, shot.playback.frames, {"location": 3, "rotation_quaternion": 4}, cam.name)
    return policy


def check_displays(shot, policy):
    """Reject mirrored geometry and edits to rigid assets before reporting landmark projections."""
    import bpy

    bpy.context.view_layer.update()
    for oid, obj in shot._markers.items():
        if obj.matrix_world.to_3x3().determinant() <= 0:
            raise ValueError("Mirrored or singular display geometry")
        if oid in shot._registrations and not display._registered(shot, oid, obj):
            raise ValueError("Changed spacecraft registration")
    if policy["mode"] == "onboard":
        oid = policy["vehicle"]
        row = shot.asset_report()["objects"][oid]
        if row.get("registration_sha256") != policy["registration_sha256"] or row["mode"] != "true_distance":
            raise ValueError("Changed onboard spacecraft registration")
        mount = shot.attachment(oid, policy["mount"])
        if (
            mount.parent != shot.anchor(oid)
            or mount.animation_data
            or mount.constraints
            or math.dist(mount.matrix_local.translation, policy["position_body_m"]) > 1e-5
            or math.dist(-mount.matrix_local.col[2].xyz, policy["axis_body"]) > 1e-5
        ):
            raise ValueError("Changed optical centre or mount boresight")
