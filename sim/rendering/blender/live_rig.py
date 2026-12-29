"""Reversible Blender root overrides and local cameras for live observation."""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

from . import bake, geometry
from . import camera_geometry as cg

_MISSING = object()
MODES = ("scene", "free", "cockpit", "chase", "inertial", "ric", "curvilinear")


def _save_root(scene, oid, root):
    if not root.visible_get():
        raise ValueError(f"Hidden live root for {oid}. Select the visible asset in the active view layer")
    animation = root.animation_data
    if (root not in scene.objects[:] or root.parent or root.constraints or root.rigid_body
            or root.library or root.get("oel_id", oid) != oid
            or (animation and (animation.drivers or animation.nla_tracks))
            or any(root.delta_location) or any(root.delta_rotation_euler)
            or tuple(root.delta_rotation_quaternion) != (1., 0., 0., 0.)):
        raise ValueError(f"Choose a local unparented root without constraints, deltas or drivers for {oid}")
    action = animation.action if animation else None
    slot = animation.action_slot if action else None
    return (root, root.location.copy(), root.rotation_mode, root.rotation_quaternion.copy(),
            root.rotation_euler.copy(), tuple(root.rotation_axis_angle),
            root.get("oel_attitude_valid", _MISSING), action, slot)


def _restore(saved):
    root, location, mode, quat, euler, axis_angle, attitude_valid, action, slot = saved
    root.location = location
    root.rotation_mode = mode
    root.rotation_quaternion = quat
    root.rotation_euler = euler
    root.rotation_axis_angle = axis_angle
    # bake.assign marks a live pose valid even on a previously untagged root.
    if attitude_valid is _MISSING:
        if "oel_attitude_valid" in root:
            del root["oel_attitude_valid"]
    else:
        root["oel_attitude_valid"] = attitude_valid
    if action:
        root.animation_data_create().action = action
        if slot:
            root.animation_data.action_slot = slot


class LiveRig:
    """Take temporary ownership of bound root poses. Never key or save objects."""

    def __init__(self, scene, bindings, origin, vehicle, *, mode="scene", offset=None):
        if (origin not in bindings or vehicle not in bindings
                or len(set(bindings.values())) != len(bindings)):
            raise ValueError("Choose unique roots and a bound origin and vehicle")
        self.scene = scene
        self.bindings = dict(bindings)
        self.origin, self.vehicle = origin, vehicle
        self._saved = [_save_root(scene, k, obj) for k, obj in bindings.items()]
        self._original = scene.camera
        self.camera = None
        self._data = None
        self._poses = {}
        self._states = {}
        self._last_camera = None
        self.closed = False
        try:
            for root, *_, action, _slot in self._saved:
                if action:
                    root.animation_data.action = None
            self.set_view(mode, offset=offset)
        except BaseException:
            self.close()
            raise

    def set_view(self, mode, *, offset=None, axis_body=(0, 0, 1), up_body=(0, 1, 0)):
        import bpy

        if self.closed or mode not in MODES:
            raise ValueError("Unknown live camera or closed rig")
        self.mode = mode
        self.offset = cg.vector(offset) if offset is not None else None
        self.axis, self.up = cg.vector(axis_body), cg.vector(up_body)
        self._last_camera = None
        if mode == "scene":
            self.scene.camera = self._original
            return
        if self.camera is None:
            self._data = self._original.data.copy() if self._original else bpy.data.cameras.new("OEL Live")
            self._data.animation_data_clear()
            self.camera = bpy.data.objects.new("OEL Live", self._data)
            self.scene.collection.objects.link(self.camera)
            if self._original:
                self.camera.matrix_world = self._original.matrix_world.copy()
            self.camera.rotation_mode = "QUATERNION"
        # Reassigning even the active camera invalidates Blender's scene
        # dependencies. A tracking offset only needs a new camera pose.
        if self.scene.camera != self.camera:
            self.scene.camera = self.camera
        if self._states:
            self._move_camera()

    def _move_camera(self):
        if self.mode in ("free", "scene"):
            return
        from mathutils import Matrix, Quaternion, Vector

        chief, vehicle = self._states[self.origin], self._states[self.vehicle]
        eye = self.offset
        if self.mode == "cockpit":
            rotation = Quaternion(vehicle.q_bn)
            point = rotation @ Vector(eye or (0, 0, .51))
            position = cg.add(self._poses[self.vehicle][0], point)
            axes = geometry.camera_basis(cg.scale(self.axis, -1), self.up)
            basis = tuple(tuple(rotation @ Vector(axis)) for axis in axes)
        else:
            if self.mode in ("ric", "curvilinear"):
                if chief.velocity_km_s is None:
                    raise ValueError("RIC requires the granted velocity channel")
                policy = dict(mode="ric", chief=self.origin, offset_ric_m=eye or (4.4, -2.4, .55),
                              up_ric=(0, 0, 1), ric_convention="rectangular" if self.mode == "ric" else "curvilinear")
                state = SimpleNamespace(states=self._states.values())
                point, _, up = cg._raw(state, policy)
                position = geometry.local_m(point, chief.position_km)
            elif self.mode == "chase":
                behind = Quaternion(vehicle.q_bn) @ Vector(eye or (1., .5, -1.))
                position = cg.add(self._poses[self.vehicle][0], behind)
                up = (0, 0, 1)
            else:
                position, up = eye or (4.4, -2.4, .55), (0, 0, 1)
            focus = cg.scale(self._poses[self.vehicle][0], .5)
            basis = geometry.camera_basis(cg.difference(position, focus), up)
        pose = position, basis
        if pose != self._last_camera:
            self.camera.location = position
            self.camera.rotation_quaternion = Matrix(basis).transposed().to_quaternion()
            self._last_camera = pose

    def apply(self, update):
        if self.closed:
            raise RuntimeError("Live rig is closed")
        states = {}
        for row in update["objects"]:
            oid = row["id"]
            if oid in states:
                raise ValueError("Duplicate live ID")
            q = geometry.attitude(row["q_bn_wxyz"], self._poses.get(oid, (None, None))[1])
            if q is None or len(q) != 4:
                raise ValueError("Missing live attitude")
            states[oid] = SimpleNamespace(object_id=oid, position_km=cg.vector(row["position_eci_km"]),
                                          q_bn=q, velocity_km_s=cg.vector(row["velocity_eci_km_s"])
                                          if "velocity_eci_km_s" in row else None)
        if states.keys() != self.bindings.keys():
            raise ValueError("Live catalog changed")
        poses = {}
        for oid, state in states.items():
            position = geometry.local_m(state.position_km, states[self.origin].position_km)
            rounded = struct.unpack("3f", struct.pack("3f", *position))
            if math.dist(rounded, position) > .001:
                raise ValueError("Choose a closer origin for millimetre display resolution")
            poses[oid] = position, state.q_bn
        changed = 0
        for oid, pose in poses.items():
            if self._poses.get(oid) != pose:
                bake.assign(self.bindings[oid], *pose)
                changed += 1
        self._poses, self._states = poses, states
        self._move_camera()
        return changed

    def close(self):
        if self.closed:
            return
        import bpy

        self.closed = True
        for saved in self._saved:
            try:
                _restore(saved)
            except ReferenceError:
                continue
        if self.camera is not None:
            try:
                self.scene.camera = self._original
                bpy.data.objects.remove(self.camera, do_unlink=True)
            except ReferenceError:
                pass
        try:
            if self._data is not None and not self._data.users:
                bpy.data.cameras.remove(self._data)
        except ReferenceError:
            pass
        self._saved.clear()
