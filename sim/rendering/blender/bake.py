"""Bake and inspect native constant keys without installing playback handlers."""

from __future__ import annotations

import math
import struct

from . import geometry

ANGLE_LIMIT_RAD = 1e-5


def _check_anchor(anchor, oid, digest, *, fresh):
    animation = anchor.animation_data
    if (
        anchor.get("oel_id") != oid
        or anchor.get("oel_manifest") != digest
        or anchor.get("oel_role") != "anchor"
        or anchor.parent
        or anchor.constraints
        or anchor.rigid_body
        or anchor.rotation_mode != "QUATERNION"
        or (fresh and animation)
        or (animation and (animation.drivers or animation.nla_tracks))
    ):
        raise ValueError(f"Use an unmodified physical anchor for {oid}. Rig the display child instead")


def _poses(mapping, ids):
    previous = {}
    for frame in mapping.frames:
        pose = {}
        seen = {}
        for oid in ids:
            state = mapping.state(oid, frame.index)
            p = geometry.local_m(state.position_km, frame.origin_km)
            rounded = struct.unpack("3f", struct.pack("3f", *p))
            if math.dist(rounded, p) > mapping.resolution_m:
                raise ValueError(
                    f"Blender resolution exceeded for {oid} at sample {frame.sample_index}. Choose a closer origin"
                )
            if rounded in seen and seen[rounded] != p:
                raise ValueError(f"Blender resolution merges distinct positions at sample {frame.sample_index}")
            seen[rounded] = p
            q = geometry.attitude(state.q_bn, previous.get(oid))
            previous[oid] = q
            pose[oid] = (p, q)
        yield pose


def assign(anchor, position, quaternion):
    anchor.location = position
    anchor.rotation_mode = "QUATERNION"
    anchor.rotation_quaternion = quaternion or (1, 0, 0, 0)
    anchor["oel_attitude_valid"] = quaternion is not None


def _clock(scene):
    r = scene.render
    return (
        scene.frame_start,
        scene.frame_end,
        scene.frame_step,
        r.fps,
        r.fps_base,
        r.frame_map_old,
        r.frame_map_new,
        r.use_motion_blur,
        scene.use_preview_range,
    )


def _set_clock(scene, values):
    r = scene.render
    (
        scene.frame_start,
        scene.frame_end,
        scene.frame_step,
        r.fps,
        r.fps_base,
        r.frame_map_old,
        r.frame_map_new,
        r.use_motion_blur,
        scene.use_preview_range,
    ) = values


def _expected_clock(mapping):
    return (1, len(mapping.frames), 1, mapping.at(0).fps, 1.0, 100, 100, False, False)


def _curves(anchor):
    data = anchor.animation_data
    if not data or not data.action:
        raise ValueError("Missing baked action")
    return data.action.fcurves


def verify_keys(anchor, frames, channels, oid):
    curves = _curves(anchor)
    channels = {(path, i) for path, n in channels.items() for i in range(n)}
    if (
        len(curves) != len(channels)
        or {(c.data_path, c.array_index) for c in curves} != channels
        or any(
            c.modifiers
            or c.mute
            or len(c.keyframe_points) != len(frames)
            or any(k.interpolation != "CONSTANT" or k.co.x != i + 1 for i, k in enumerate(c.keyframe_points))
            for c in curves
        )
    ):
        raise ValueError(f"Changed recorded keys or interpolation for {oid}")
    anchor.animation_data.action.update_tag()


def bake(shot, mapping):
    import bpy

    scene = bpy.context.scene
    if mapping.digest != shot.digest:
        raise ValueError("Evidence changed after import")
    if not shot._anchors or shot.playback is not None:
        raise ValueError("Create markers first and bake once per shot")
    if any(c.get("oel_frames") for c in scene.collection.children_recursive):
        raise ValueError("Use a separate Blender scene for another playback clock")
    for oid, anchor in shot._anchors.items():
        _check_anchor(anchor, oid, shot.digest, fresh=True)
    owned = list(shot._anchors.values())
    if shot._earth:
        shot._earth.check_fresh()
        owned.extend(obj for obj, _ in shot._earth.channels())
    poses = list(_poses(mapping, shot._anchors))
    old_clock = _clock(scene)
    old_time = scene.frame_current, scene.frame_subframe
    text = None
    try:
        _set_clock(scene, _expected_clock(mapping))
        for frame, pose in zip(mapping.frames, poses, strict=True):
            for oid, (p, q) in pose.items():
                anchor = shot.anchor(oid)
                assign(anchor, p, q)
                for path in ("location", "rotation_quaternion"):
                    if not anchor.keyframe_insert(data_path=path, frame=frame.number):
                        raise ValueError(f"Could not key {oid} at frame {frame.number}")
        for anchor in shot._anchors.values():
            for curve in _curves(anchor):
                for key in curve.keyframe_points:
                    key.interpolation = "CONSTANT"
                curve.update()
        text = bpy.data.texts.new("OEL frames.json")
        text.write(mapping.to_json())
        text.use_fake_user = True
        shot.collection["oel_frames"] = text.name
        shot.playback = mapping
        if shot._earth:
            shot._earth.bake()
        shot.verify()
    except Exception:
        shot.playback = None
        if text:
            bpy.data.texts.remove(text)
        if "oel_frames" in shot.collection:
            del shot.collection["oel_frames"]
        for anchor in owned:
            data = anchor.animation_data
            action = data.action if data else None
            anchor.animation_data_clear()
            if action and not action.users:
                bpy.data.actions.remove(action)
        _set_clock(scene, old_clock)
        scene.frame_set(old_time[0], subframe=old_time[1])
        shot.seek(shot._sample.sample_index)
        raise
    # Static custom properties would report a stale sample when the user scrubs.
    del shot.collection["oel_sample"]
    del shot.collection["oel_time_s"]
    shot.seek(shot._sample.sample_index)
    return mapping


def verify(shot):
    """Re-evaluate every frame after native edits. Restore the author's current time."""
    import bpy
    from mathutils import Quaternion

    scene = bpy.context.scene
    mapping = shot.playback
    if mapping is None:
        raise ValueError("Bake the shot first")
    if _clock(scene) != _expected_clock(mapping):
        raise ValueError("Playback clock, frame step or motion blur changed")
    text = bpy.data.texts.get(shot.collection.get("oel_frames", ""))
    if (
        not text
        or text.as_string() != mapping.to_json()
        or mapping.evidence.verified_digest() != shot.digest
        or shot.collection.get("oel_manifest") != shot.digest
    ):
        raise ValueError("Changed frame map or evidence identity")
    for oid, anchor in shot._anchors.items():
        _check_anchor(anchor, oid, shot.digest, fresh=False)
        if scene.objects.get(anchor.name) != anchor or shot.collection.objects.get(anchor.name) != anchor:
            raise ValueError(f"Missing physical anchor for {oid}")
        verify_keys(anchor, mapping.frames, {"location": 3, "rotation_quaternion": 4}, oid)
    old_time = scene.frame_current, scene.frame_subframe
    distance = angle = 0.0
    try:
        for frame, pose in zip(mapping.frames, _poses(mapping, shot._anchors), strict=True):
            scene.frame_set(frame.number)
            graph = bpy.context.evaluated_depsgraph_get()
            if scene.frame_current_final != frame.number:
                raise ValueError(f"Remapped time at frame {frame.number}")
            for oid, (p, q) in pose.items():
                anchor = shot.anchor(oid)
                matrix = anchor.evaluated_get(graph).matrix_world
                err = math.dist(matrix.translation, p)
                if not math.isfinite(err) or err > mapping.resolution_m:
                    raise ValueError(
                        f"Position mismatch for {oid} at frame {frame.number} (sample {frame.sample_index})"
                    )
                distance = max(distance, err)
                expected = Quaternion(q or (1, 0, 0, 0)).to_matrix()
                # Unit basis chord length bounds both angular drift and unintended scale/shear.
                chord = max(math.dist(matrix.col[i][:3], expected.col[i]) for i in range(3))
                if (
                    not math.isfinite(chord)
                    or chord > 2 * math.sin(ANGLE_LIMIT_RAD / 2)
                    or bool(anchor.get("oel_attitude_valid")) != (q is not None)
                ):
                    raise ValueError(f"Orientation or scale mismatch for {oid} at frame {frame.number}")
                angle = max(angle, 2 * math.asin(chord / 2))
    finally:
        scene.frame_set(old_time[0], subframe=old_time[1])
    return dict(
        objects=tuple(shot._anchors),
        frames=len(mapping.frames),
        max_position_error_m=distance,
        max_basis_error_rad=angle,
    )
