"""Native Blender bindings for exact engineering samples. No simulation in Blender."""

from __future__ import annotations

import math

from . import geometry


def _vec(v):
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError("Expected a finite vector")
    return tuple(v)


def _select(rows, **fields):
    found = [r.data for r in rows if all(r.data.get(k) == v for k, v in fields.items())]
    if len(found) > 1:
        raise ValueError("Ambiguous replay row")
    return found[0] if found else None


def nozzle(replay, t, object_id, actuator_id):
    """Physical body-frame mount and unit directions. Exhaust length is artistic."""
    mount = replay.context["mounts"].get(object_id, {}).get(actuator_id)
    row = _select(replay.at("actuator_realization", t), object_id=object_id, actuator_id=actuator_id)
    if not mount or not row or row["force_frame"] != "body" or not row["realized_norm_n"]:
        return None
    force = _vec([row[f"realized_force_{i}_n"] for i in "xyz"])
    direction = tuple(x / row["realized_norm_n"] for x in force)
    return dict(
        mount_m=_vec(mount["position_body_m"]),
        direction=direction,
        plume=tuple(-x for x in direction),
        force_n=force,
        device=row["device"],
        saturated=row["saturated"],
    )


def _visible(obj, show):
    obj.hide_render = obj.hide_viewport = not show


class EngineeringRig:
    """Register editable display objects explicitly. Coordinates use the declared local axes."""

    def __init__(self, replay, *, collection=None):
        import bpy

        self.replay = replay
        self.context = replay.context
        self.collection = collection or bpy.context.scene.collection
        self.handles = {}

    def anchor(self, name, *, parent=None):
        import bpy

        if name in self.handles:
            raise ValueError("Duplicate anchor")
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_size = 0.04
        obj.parent = parent
        obj["replay_sha256"] = self.replay.digest
        self.collection.objects.link(obj)
        self.handles[name] = obj
        return obj

    def ports(self):
        """Create one physical body anchor and one port-local child for each participant."""
        from mathutils import Quaternion

        if not self.context.get("attitude_enabled"):
            raise ValueError("Docking registration needs recorded attitude")
        for role, port in self.context["ports"].items():
            body = self.anchor(port["object_id"])
            obj = self.anchor(role, parent=body)
            obj.location = _vec(port["offset_body_m"])
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Quaternion(geometry.attitude(port["quat_port_from_body"])).inverted()
            obj["radius_m"] = port["radius_m"]
        return self.handles

    def pose(self, t, *, origin):
        """Place ECI-aligned bodies in metres relative to an exact reference sample."""
        rows = self.replay.at("object_state", t)

        def pos(row):
            return _vec([row[f"pos_{i}_eci_km"] for i in "xyz"])

        reference = _select(rows, object_id=origin)
        if reference is None:
            raise ValueError("No recorded reference pose at this time")
        for record in rows:
            row = record.data
            if row["object_id"] in self.handles:
                obj = self.handles[row["object_id"]]
                obj.location = geometry.local_m(pos(row), pos(reference))
                if self.context["attitude_enabled"]:
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = geometry.attitude([row["quat_" + i] for i in "wxyz"])

    def device(self, t, object_id, actuator_id, *, plume, axis=None):
        """Use objects parented in body axes with local +Z along their length."""
        from mathutils import Vector

        row = nozzle(self.replay, t, object_id, actuator_id)
        for obj, key in ((plume, "plume"), (axis, "direction")):
            if obj is not None:
                _visible(obj, row is not None)
                if row:
                    obj.location = row["mount_m"]
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = Vector(row[key]).to_track_quat("Z", "Y")
        return row

    def component(self, t, object_id, node_id, *, mesh=None, limits_k):
        """Return the readout with or without an explicitly registered mesh."""
        lo, hi = limits_k
        if not lo < hi:
            raise ValueError("Invalid temperature scale")
        row = _select(self.replay.at("spacecraft_thermal_nodes", t), object_id=object_id, node_id=node_id)
        if mesh is not None:
            if mesh.get("object_id") != object_id or mesh.get("node_id") != node_id:
                raise ValueError("Thermal mesh registration mismatch")
            if row is None or row["temperature_k"] is None:
                mesh.color = (0.35, 0.35, 0.35, 1)
            else:
                x = max(0, min(1, (row["temperature_k"] - lo) / (hi - lo)))
                mesh.color = (x, 0.26, 1 - x, 1)
        return row

    def curve(self, name, points, *, width=0.002, closed=False, material=None):
        import bpy

        pts = [_vec(p) for p in points]
        if len(pts) < 2 or width <= 0 or not math.isfinite(width):
            raise ValueError("Invalid curve")
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        data.bevel_depth = width
        path = data.splines.new("POLY")
        path.points.add(len(pts) - 1)
        for p, v in zip(path.points, pts):
            p.co = (*v, 1.0)
        path.use_cyclic_u = closed
        obj = bpy.data.objects.new(name, data)
        self.collection.objects.link(obj)
        if material is not None:
            data.materials.append(material)
        obj["replay_sha256"] = self.replay.digest
        return obj

    def encounter(self, name, *, sigma=1.0, width_m=0.1):
        """Editable miss vector, combined hard-body circle and covariance in plane metres."""
        row = _select(self.replay.require("encounter_plane"), name=name)
        if row is None or sigma <= 0 or not math.isfinite(sigma):
            raise ValueError("Choose an assessed encounter and positive sigma scale")
        x, y = (v * 1000 for v in row["plane_miss_km"])
        result = {"miss": self.curve("Miss (m)", [(0, 0, 0), (x, y, 0)], width=width_m)}
        for label, axes, center in [
            ("hard body", row.get("radius_km"), (0, 0)),
            ("uncertainty", row.get("ellipse"), (x, y)),
        ]:
            if axes is None:
                continue
            u, v = [[axes, 0], [0, axes]] if label == "hard body" else [[sigma * c for c in a] for a in axes]
            points = [
                (*(c + 1000 * (a * math.cos(t) + b * math.sin(t)) for c, a, b in zip(center, u, v)), 0)
                for t in (math.tau * i / 128 for i in range(128))
            ]
            result[label] = self.curve(label, points, closed=True, width=width_m)
            if label == "uncertainty":
                result[label]["sigma"] = sigma
                result[label]["calibration"] = row["calibration"]
        return result

    def joint(self, t, object_id, actuator_id, *, pivot, axis_body):
        """Rotate a registered, zero-rest pivot from recorded angles only."""
        from mathutils import Quaternion, Vector

        if (
            pivot.get("object_id") != object_id
            or pivot.get("actuator_id") != actuator_id
            or not math.hypot(*_vec(axis_body))
        ):
            raise ValueError("Joint pivot registration mismatch")
        row = _select(self.replay.at("actuator_realization", t), object_id=object_id, actuator_id=actuator_id)
        angle = (row or {}).get("device", {}).get("position")
        if not angle or angle["unit"] != "rad" or not math.isfinite(angle["value"]):
            raise ValueError("No recorded joint angle in radians")
        pivot.rotation_mode = "QUATERNION"
        pivot.rotation_quaternion = Quaternion(Vector(axis_body), angle["value"])
        return row

    def radio(self, t, analysis_id, *, origin_eci_km, units_per_km=1.0):
        """Return the directed line and separate service evidence at an exact link sample."""
        row = _select(self.replay.at("link_samples", t), analysis_id=analysis_id)
        if row is None:
            return None
        ends = self.context["links"][analysis_id]
        points = []
        for kind, name in ends:
            if kind == "station":
                rotation = _select(self.replay.at("earth_orientation", t))
                if rotation is None:
                    raise ValueError("Missing Earth orientation")
                station = self.context["stations"][name]
                # Subtract the local origin before narrowing to Blender precision.
                p = tuple(
                    sum(x * y for x, y in zip(axis, station["position_ecef_km"])) for axis in rotation["ecef_to_eci"]
                )
            else:
                body = _select(self.replay.at("object_state", t), object_id=name)
                if not body:
                    raise ValueError("Missing endpoint state")
                p = [body[f"pos_{i}_eci_km"] for i in "xyz"]
            points.append(tuple((x - y) * units_per_km for x, y in zip(p, _vec(origin_eci_km))))
        if not math.isfinite(units_per_km) or units_per_km <= 0:
            raise ValueError("Invalid link scale")
        line = self.curve(analysis_id, points, width=units_per_km * max(0.001, row["range_km"] * 0.0006))
        line["tx"], line["rx"] = ends[0][1], ends[1][1]
        line["available"] = bool(row["available"])
        return line, row

    def footprint(self, t, *, achieved=True, units_per_km=1.0):
        """Sparse evaluated points, never an interpolated hull across gaps."""
        import bpy

        rows = [r.data for r in self.replay.at("footprint", t)]
        selected = [row for row in rows if row["achieved"] or not achieved]
        if not selected:
            return None
        mesh = bpy.data.meshes.new("Sampled footprint")
        mesh.from_pydata([tuple(x * units_per_km for x in p["target_ecef_km"]) for p in selected], [], [])
        obj = bpy.data.objects.new("Achieved samples" if achieved else "Evaluated targets", mesh)
        self.collection.objects.link(obj)
        obj["replay_sha256"] = self.replay.digest
        for flag in ("qualified", "achieved"):
            mask = mesh.attributes.new(flag, "BOOLEAN", "POINT")
            mask.data.foreach_set("value", [bool(r[flag]) for r in selected])
        return obj, selected

    def look(self, t, observation_id, *, units_per_km=1.0):
        """ECEF line of sight to a supported target at a recorded sensor epoch."""
        sensor = _select(self.replay.at("sensor", t))
        target = _select(self.replay.at("footprint", t), observation_id=observation_id)
        if not sensor or not target or not target["geometry_pass"] or sensor["object_id"] != target["spacecraft_id"]:
            return None
        return self.curve(
            "Target LOS",
            [tuple(x * units_per_km for x in p) for p in (sensor["position_ecef_km"], target["target_ecef_km"])],
            width=0.3 * units_per_km,
        )

    def ellipsoid(self, name, *, sigma=1.0):
        """One ECI covariance ellipsoid in local metres, centered on the relative position."""
        import bpy
        from mathutils import Matrix

        row = _select(self.replay.require("encounter_plane"), name=name)
        if not row or not row.get("ellipsoid_eci"):
            return None
        if not sigma > 0 or not math.isfinite(sigma):
            raise ValueError("Invalid sigma scale")
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
        obj = bpy.context.object
        obj.name = "Position uncertainty"
        transform = Matrix(row["ellipsoid_eci"]).transposed() * (1000 * sigma)
        obj.matrix_world = transform.to_4x4()
        obj.location = tuple(1000 * x for x in row["relative_position_eci_km"])
        obj["sigma"] = sigma
        obj["calibration"] = row["calibration"]
        obj["replay_sha256"] = self.replay.digest
        return obj

    def planetary(self, t, *, center_id, origin_km, units_per_km, resolution_km):
        """Return rebased J2000 poses. Unreleased vehicles and unrecorded epochs are absent."""
        if self.context["axes"] != "J2000" or self.context["clock"] != "TAI_seconds":
            raise ValueError("Requires J2000 and elapsed TAI seconds")
        if not all(math.isfinite(v) and v > 0 for v in (units_per_km, resolution_km)):
            raise ValueError("Invalid scene scale or precision")
        poses = {}
        for name in ("planetary_state", "handoff"):
            for r in self.replay.at(name, t):
                row = r.data
                if row.get("origin_center_id", row.get("destination_center_id")) != center_id:
                    raise ValueError("Missing common center")
                oid = row["object_id"]
                if name == "handoff":
                    p = row["state_km_km_s"][:3]
                    v = row["state_km_km_s"][3:]
                else:
                    p = [row[i + "_inertial_km"] for i in "xyz"]
                    v = [row["v" + i + "_inertial_km_s"] for i in "xyz"]
                q = tuple(x - y for x, y in zip(p, _vec(origin_km)))
                if max(max(map(math.ulp, p)), max(map(math.ulp, origin_km)), max(map(abs, q)) * 2**-23) > resolution_km:
                    raise ValueError("Rebase the shot closer for the requested precision")
                pose = dict(location=tuple(x * units_per_km for x in q), velocity_km_s=v, mass_kg=row["mass_kg"])
                if oid in poses and poses[oid] != pose:
                    raise ValueError("Conflicting planetary states")
                poses[oid] = pose
        return poses

    def zero_velocity(self, t, *, fixed=False, units_per_km=0.001):
        """Return a mesh of the recorded slice with a signed vertex attribute for shading."""
        import bpy

        field = self.replay.coast_slice(t, fixed=fixed)
        plane = self.context["plane"]
        verts = []
        values = []
        faces = []
        size = len(field["u_km"])
        for j, v in enumerate(field["v_km"]):
            for i, u in enumerate(field["u_km"]):
                xy = dict(zip(plane, (u, v)))
                verts.append(tuple(units_per_km * xy.get(k, self.context["slice_km"]) for k in "xyz"))
                n = len(values)
                values.append(field["signed"][j][i])
                face = (n - size - 1, n - size, n, n - 1)
                if i and j and all(values[m] is not None for m in face):
                    faces.append(face)
        mesh = bpy.data.meshes.new("Coast accessibility")
        mesh.from_pydata(verts, [], faces)
        channel = mesh.attributes.new("two_omega_minus_C", "FLOAT", "POINT")
        channel.data.foreach_set("value", [v or 0.0 for v in values])
        obj = bpy.data.objects.new("Fixed slice" if fixed else "Instantaneous coast slice", mesh)
        self.collection.objects.link(obj)
        obj["replay_sha256"] = self.replay.digest
        obj["jacobi"] = field["jacobi"]
        obj["plane"] = plane
        obj["slice_km"] = self.context["slice_km"]
        return obj
