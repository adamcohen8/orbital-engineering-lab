"""Native Earth surface and optional decorative sky. All distances are metres."""

from __future__ import annotations

import hashlib
import math
from array import array
from pathlib import Path


def load_map(path, credit):
    import bpy

    path = Path(path)
    if not isinstance(credit, str) or not credit.strip() or len(credit) > 1024:
        raise ValueError("Supply a texture credit")
    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise ValueError("Use a trusted local JPEG or PNG")
    with path.open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if not 0 < len(raw) <= 32 * 1024 * 1024:
        raise ValueError("Earth texture exceeds the local image budget")
    image = bpy.data.images.load(str(path.resolve()), check_existing=False)
    try:
        width, height = image.size
        if width != 2 * height or not 2 <= width <= 8192 or image.source != "FILE":
            raise ValueError("Use a north-up, 2:1 equirectangular map up to 8192 pixels wide")
        image.pack()
        if image.packed_file.data != raw:
            raise ValueError("Texture changed during import")
        image.filepath = "//" + path.name
        image["oel_credit"] = credit
        return image, hashlib.sha256(raw).hexdigest()
    except Exception:
        bpy.data.images.remove(image)
        raise


def mesh_digest(mesh):
    digest = hashlib.sha256()
    for group, prop, kind, n in (
        (mesh.vertices, "co", "f", 3),
        (mesh.loops, "vertex_index", "i", 1),
        (mesh.uv_layers["Earth"].data, "uv", "f", 2),
    ):
        values = array(kind, [0]) * (n * len(group))
        group.foreach_get(prop, values)
        digest.update(values)
    return digest.hexdigest()


def sphere(radius):
    """Weld the seam but split its UVs. U=.5 is Greenwich and V=1 is north."""
    import bpy

    rings, steps = 128, 256
    vertices = [(0, 0, -radius)]
    for j in range(1, rings):
        lat = math.pi * (j / rings - 0.5)
        for i in range(steps):
            lon = math.tau * (i / steps - 0.5)
            vertices.append(
                (radius * math.cos(lat) * math.cos(lon), radius * math.cos(lat) * math.sin(lon), radius * math.sin(lat))
            )
    vertices.append((0, 0, radius))
    faces = []
    uv = array("f")
    for j in range(rings):
        for i in range(steps):
            k = (i + 1) % steps
            bottom = 1 + (j - 1) * steps
            top = bottom + steps
            left, right = i / steps, (i + 1) / steps
            low, high = j / rings, (j + 1) / rings
            if j == 0:
                faces.append((0, top + k, top + i))
                uv.extend(((left + right) / 2, 0, right, high, left, high))
            elif j == rings - 1:
                faces.append((bottom + i, bottom + k, len(vertices) - 1))
                uv.extend((left, low, right, low, (left + right) / 2, 1))
            else:
                faces.append((bottom + i, bottom + k, top + k, top + i))
                uv.extend((left, low, right, low, right, high, left, high))
    mesh = bpy.data.meshes.new("OEL | Spherical Earth")
    mesh.from_pydata(vertices, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.uv_layers.new(name="Earth").data.foreach_set("uv", uv)
    mesh.update()
    return mesh


def material(image, limb, atmosphere):
    import bpy

    mat = bpy.data.materials.new("OEL | Earth")
    mat.diffuse_color = (0.018, 0.10, 0.27, 1)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = 0.85
    if image is not None:
        coords = nodes.new("ShaderNodeUVMap")
        coords.uv_map = "Earth"
        coords.location = (-720, 220)
        tex = nodes.new("ShaderNodeTexImage")
        tex.location = (-490, 220)
        tex.name = "OEL surface"
        tex.image = image
        link(coords.outputs["UV"], tex.inputs["Vector"])
        link(tex.outputs["Color"], shader.inputs["Base Color"])
    if limb or atmosphere:
        # A view-dependent surface tint, with no volumetric scattering or occulting shell.
        facing = nodes.new("ShaderNodeLayerWeight")
        facing.location = (-740, -240)
        power = nodes.new("ShaderNodeMath")
        power.operation = "POWER"
        power.inputs[1].default_value = 5 if atmosphere else 16
        power.location = (-530, -240)
        link(facing.outputs["Facing"], power.inputs[0])
        strength = nodes.new("ShaderNodeMath")
        strength.operation = "MULTIPLY"
        strength.location = (-330, -240)
        strength.inputs[1].default_value = (0.65 if limb else 0) + (0.28 if atmosphere else 0)
        link(power.outputs[0], strength.inputs[0])
        shader.inputs["Emission Color"].default_value = (0.05, 0.35, 1, 1)
        link(strength.outputs[0], shader.inputs["Emission Strength"])
    return mat


def verify_map(earth):
    mesh = earth.body.data
    if not mesh.uv_layers.get("Earth") or mesh_digest(mesh) != earth.mesh_sha:
        raise ValueError("Earth surface or longitude landmarks changed")
    if earth.image is None:
        return
    mat = earth.body.active_material
    if mat != earth.material or not mat.use_nodes:
        raise ValueError("Earth material changed")
    nodes = mat.node_tree.nodes
    tex = nodes.get("OEL surface")
    shader = nodes.get("Principled BSDF")
    if not tex or not shader or tex.image != earth.image or not earth.image.packed_file:
        raise ValueError("Earth texture changed")
    coords = tex.inputs["Vector"].links
    colors = shader.inputs["Base Color"].links
    if (
        not coords
        or coords[0].from_node.type != "UVMAP"
        or coords[0].from_node.uv_map != "Earth"
        or tex.projection != "FLAT"
        or tex.mute
        or earth.image.get("oel_credit") != earth.metadata["credit"]
        or not colors
        or colors[0].from_node != tex
        or earth.image.is_dirty
        or hashlib.sha256(earth.image.packed_file.data).hexdigest() != earth.texture_sha
    ):
        raise ValueError("Earth texture mapping or image changed")


def star_world():
    """Procedural distant points visible only to the camera. No catalog or star-light claim."""
    import bpy

    world = bpy.data.worlds.new("OEL | Illustrative stars")
    world.use_nodes = True
    tree = world.node_tree
    coords = tree.nodes.new("ShaderNodeTexCoord")
    coords.location = (-1050, 0)
    stars = tree.nodes.new("ShaderNodeTexVoronoi")
    stars.location = (-840, 0)
    stars.inputs["Scale"].default_value = 135
    tree.links.new(coords.outputs["Normal"], stars.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-580, 0)
    ramp.color_ramp.elements[0].color = (4, 5, 7, 1)
    ramp.color_ramp.elements[1].position = 0.064
    ramp.color_ramp.elements[1].color = (0.0015, 0.003, 0.009, 1)
    tree.links.new(stars.outputs["Distance"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], tree.nodes["Background"].inputs["Color"])
    path = tree.nodes.new("ShaderNodeLightPath")
    path.location = (-550, -290)
    tree.links.new(path.outputs["Is Camera Ray"], tree.nodes["Background"].inputs["Strength"])
    return world
