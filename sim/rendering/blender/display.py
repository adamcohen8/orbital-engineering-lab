"""Native display children, unscaled mounts and disclosure labels for a verified shot."""

from __future__ import annotations

import hashlib
import json
import math
from array import array

from . import bake, geometry
from .assets import Asset, checked_twin
from .glb import number


def options(mode, scale):
    scale = number(scale, 1e-6, 1e6)
    if mode == "true_distance" and scale != 1:
        raise ValueError("Use enlarged or explanatory mode to change display scale")
    if mode == "enlarged" and scale <= 1:
        raise ValueError("Enlarged mode requires display_scale above one")
    if mode not in ("true_distance", "enlarged", "explanatory"):
        raise ValueError("Unknown display mode")
    return dict(mode=mode, display_scale=scale)


def _pointed(shot, oid):
    i = shot.evidence.objects.index(oid)
    return shot.evidence.source.attitude_enabled and all(s.states[i].q_bn is not None for s in shot.evidence.samples)


def check_slot(shot, oid, replace):
    if shot.playback is not None and (not replace or oid not in shot._anchors):
        raise ValueError("Add all markers before baking. Use replace=True on an existing anchor")
    if oid not in shot.evidence.objects:
        raise KeyError(oid)
    if type(replace) is not bool or replace != (oid in shot._markers):
        raise ValueError("Marker already exists or replacement target missing. Check replace=True")


def _new(shot, oid, role, data, parent=None):
    import bpy

    obj = bpy.data.objects.new(f"{oid} | {role}", data)
    obj.parent = parent
    obj["oel_id"] = oid
    obj["oel_role"] = role
    obj["oel_manifest"] = shot.digest
    shot.collection.objects.link(obj)
    return obj


def attach(shot, oid, mesh, record, mounts=None):
    from mathutils import Vector

    anchor = shot._anchors.get(oid)
    if anchor is None:
        anchor = _new(shot, oid, "anchor", None)
        state = shot._sample.states[shot.evidence.objects.index(oid)]
        bake.assign(anchor, shot._positions(shot._sample)[oid], geometry.attitude(state.q_bn))
        shot._anchors[oid] = anchor
    role = record["kind"]
    obj = _new(shot, oid, role, mesh, anchor)
    obj["oel_display"] = json.dumps(record, sort_keys=True, allow_nan=False)
    obj["oel_active"] = True
    obj.scale = (record["display_scale"],) * 3
    # Mounts are siblings of the visual mesh. An enlarged mesh never moves a sensor.
    current = {}
    for name, point in (mounts or {}).items():
        mount = _new(shot, oid, "attachment", None, anchor)
        mount["oel_attachment"] = name
        mount.name = f"{oid} | {name}"
        mount.empty_display_type = "ARROWS"
        mount.empty_display_size = 0.08
        mount.location = point["position_body_m"]
        mount.rotation_mode = "QUATERNION"
        mount.rotation_quaternion = Vector(point["axis_body"]).to_track_quat("-Z", "Y")
        current[name] = mount
    if oid in shot._markers:
        for old in (shot._markers[oid], *shot._mounts[oid].values()):
            old["oel_active"] = False
            old.hide_viewport = True
            old.hide_render = True
    shot._markers[oid] = obj
    shot._mounts[oid] = current
    return obj


def _material(name, color, metal=0, roughness=0.4, emission=0):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = color
    inputs = mat.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = color
    inputs["Metallic"].default_value = metal
    inputs["Roughness"].default_value = roughness
    if emission:
        inputs["Emission Color"].default_value = color
        inputs["Emission Strength"].default_value = emission
    return mat


def _shape_digest(obj):
    """Keep material edits independent of rigid mesh and registration checks."""
    mesh = obj.data
    points = array("f", [0]) * (3 * len(mesh.vertices))
    corners = array("i", [0]) * len(mesh.loops)
    mesh.vertices.foreach_get("co", points)
    mesh.loops.foreach_get("vertex_index", corners)
    digest = hashlib.sha256(points)
    digest.update(corners)
    digest.update(obj["oel_display"].encode())
    return digest.hexdigest()


def _registered(shot, oid, obj):
    initial = shot._registrations.get(oid)
    if (
        not initial
        or obj.parent != shot.anchor(oid)
        or obj.constraints
        or obj.modifiers
        or obj.animation_data
        or obj.data.shape_keys
    ):
        return False
    digest, transform = initial
    return digest == _shape_digest(obj) and all(math.dist(a, b) < 1e-6 for a, b in zip(transform, obj.matrix_local))


def spacecraft(shot, oid, asset, mode, display_scale, replace, twin):
    import bpy
    from mathutils import Matrix, Vector

    check_slot(shot, oid, replace)
    if not isinstance(asset, Asset):
        raise ValueError("Use a registered asset or add_marker for a marker-only view")
    record = options(mode, display_scale)
    pointed = _pointed(shot, oid)
    if not pointed and mode != "explanatory":
        raise ValueError("Missing recorded attitude. Use add_marker or explicit explanatory mode")
    data, unit = asset.validated_mesh()
    spec = asset.manifest
    if twin is not None:
        twin = checked_twin(twin)
        if twin["dimensions_m"] is not None:
            size = twin["dimensions_m"]
            if not all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(size, spec["dimensions_m"])):
                raise ValueError("Twin dimensions disagree with asset dimensions")
    record.update(
        kind="spacecraft",
        asset=spec,
        registration_sha256=asset.digest,
        metres_per_unit=unit,
        attitude_recorded=pointed,
        twin=twin,
    )
    mesh = bpy.data.meshes.new(spec["id"])
    mesh.from_pydata(data.points, [], data.triangles)
    for i, (color, metal, roughness) in enumerate(data.materials):
        mesh.materials.append(_material(f"{spec['id']} | {i}", color, metal, roughness))
    mesh.polygons.foreach_set("material_index", data.slots)
    mesh.polygons.foreach_set("use_smooth", [True] * len(data.triangles))
    mesh.normals_split_custom_set_from_vertices(data.normals)
    mesh.update()
    obj = attach(shot, oid, mesh, record, spec["attachments"] if pointed else {})
    obj.name = f"{oid} | {spec['id']}"
    rotation = Matrix(spec["body_from_mesh"])
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rotation.to_quaternion()
    scale = unit * display_scale
    obj.scale = (scale,) * 3
    obj.location = -(rotation @ Vector(spec["pivot"])) * scale
    bpy.context.view_layer.update()
    shot._registrations[oid] = (_shape_digest(obj), obj.matrix_local.copy())
    update_label(shot)
    return obj


def marker(shot, oid, radius_m, color, mode, display_scale, replace):
    import bmesh
    import bpy

    check_slot(shot, oid, replace)
    record = options(mode, display_scale)
    if not (
        type(radius_m) in (int, float)
        and 0 < radius_m <= 1e10
        and len(color) == 3
        and all(type(x) in (int, float) and 0 <= x <= 1 for x in color)
    ):
        raise ValueError("Invalid marker radius or RGB color")
    record.update(kind="marker", radius_m=radius_m, metres_per_unit=1.0)
    mesh = bpy.data.meshes.new(f"{oid} | marker")
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius_m)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.materials.append(_material(f"{oid} | display", (*color, 1.0), emission=1.2))
    obj = attach(shot, oid, mesh, record)
    obj.name = f"{oid} | display"
    update_label(shot)
    return obj


def axes(shot, oid, length_m):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    length = number(length_m, 1e-6, 1e6)
    anchor = shot.anchor(oid)
    if not _pointed(shot, oid):
        raise ValueError("Body axes require recorded attitude")
    if oid in shot._axes:
        raise ValueError("Body axes already exist")
    mesh = bpy.data.meshes.new("OEL | Body axes")
    bm = bmesh.new()
    try:
        for i, color in enumerate(((1, 0.07, 0.04, 1), (0.04, 1, 0.19, 1), (0.05, 0.34, 1, 1))):
            axis = Vector(tuple(float(j == i) for j in range(3)))
            mesh.materials.append(_material("OEL | " + "XYZ"[i], color, emission=1.0))
            for center, depth, r1, r2 in ((0.43, 0.86, 0.009, 0.009), (0.93, 0.14, 0.037, 0)):
                transform = (
                    Matrix.Translation(axis * (center * length)) @ axis.to_track_quat("Z", "Y").to_matrix().to_4x4()
                )
                verts = bmesh.ops.create_cone(
                    bm,
                    cap_ends=True,
                    segments=16,
                    radius1=r1 * length,
                    radius2=r2 * length,
                    depth=depth * length,
                    matrix=transform,
                )["verts"]
                for vert in verts:
                    for face in vert.link_faces:
                        face.material_index = i
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = _new(shot, oid, "body axes", mesh, anchor)
    obj["oel_length_m"] = length
    shot._axes[oid] = obj
    return obj


def report(shot, calibrated):
    if calibrated:
        import bpy

        bpy.context.view_layer.update()
        if not shot._markers:
            raise ValueError("No registered geometry")
    rows = {}
    for oid, obj in shot._markers.items():
        row = json.loads(obj["oel_display"])
        factors = tuple(v / row["metres_per_unit"] for v in obj.scale)
        row["actual_scale"] = factors
        row["object_id"] = oid
        if oid in shot._axes:
            row["axes_length_m"] = shot._axes[oid]["oel_length_m"]
        scaled = any(not math.isclose(v, 1, abs_tol=1e-6) for v in factors)
        labels = []
        if row["mode"] == "explanatory":
            labels.append("illustrative" if row.get("attitude_recorded", True) else "illustrative pose")
        if scaled:
            scale = f"{factors[0]:g}x" if len(set(factors)) == 1 else " x ".join(f"{v:g}" for v in factors)
            labels.append(f"{row['kind']} scale {scale}")
        row["label"] = " | ".join(labels)
        if calibrated and (
            row["kind"] == "marker"
            or row["mode"] != "true_distance"
            or scaled
            or oid in shot._axes
            or not row["attitude_recorded"]
            or not _registered(shot, oid, obj)
        ):
            raise ValueError("Illustrative geometry or changed registration cannot support calibrated visibility")
        rows[oid] = row
    return dict(schema="oel.scene.displays.v1", manifest_sha256=shot.digest, objects=rows)


def update_label(shot):
    """Create a camera-local disclosure without changing the user's render settings."""
    import bpy

    camera = shot._camera or bpy.context.scene.camera
    if camera is None:
        return
    rows = report(shot, False)["objects"]
    lines = [f"{oid}  /  {r['label']}" for oid, r in rows.items() if r["label"]]
    if shot._earth and shot._earth.lighting == "studio":
        lines.append("Studio lighting" if shot._earth.context else "Studio lighting  /  unregistered Earth")
    obj = shot._label
    if not lines:
        if obj:
            obj.hide_viewport = obj.hide_render = True
        return
    if obj is None:
        font = bpy.data.curves.new("OEL | Scale disclosure", "FONT")
        font.materials.append(_material("OEL | Caption", (1, 1, 1, 1), emission=1.5))
        obj = _new(shot, "display", "scale disclosure", font, camera)
        shot._label = obj
        obj.visible_shadow = False
    obj.parent = camera
    obj.hide_viewport = obj.hide_render = False
    obj.data.body = "\n".join(lines)
    obj.data.align_y = "BOTTOM_BASELINE"
    corners = camera.data.view_frame(scene=bpy.context.scene)
    z = camera.data.clip_start * 1.2
    if camera.data.type == "PERSP":
        # At large distances a label centimetres from the camera loses
        # its shape to world-space float rounding. Keep it within the near foreground.
        bpy.context.view_layer.update()
        z = max(z, min(camera.data.clip_end * 0.01, camera.matrix_world.translation.length * 0.01))
    ratio = 1 if camera.data.type == "ORTHO" else z / abs(corners[0].z)
    width = (max(v.x for v in corners) - min(v.x for v in corners)) * ratio
    height = (max(v.y for v in corners) - min(v.y for v in corners)) * ratio
    obj.data.size = min(height * 0.045, width * 0.88 / max(map(len, lines)), height * 0.75 / len(lines))
    obj.location = (
        min(v.x for v in corners) * ratio + 0.035 * width,
        min(v.y for v in corners) * ratio + 0.05 * height,
        -z,
    )
