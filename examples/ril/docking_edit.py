"""Build an editable shot from a verified review, in a new background Blender."""

import argparse
import hashlib
import math
import sys
from pathlib import Path


def material(bpy, name, color, metallic=.6, glow=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF").inputs
    shader["Base Color"].default_value = mat.diffuse_color
    shader["Roughness"].default_value = .31
    shader["Metallic"].default_value = metallic
    shader["Emission Color"].default_value = mat.diffuse_color
    shader["Emission Strength"].default_value = glow
    return mat


def housing(bpy, port, accent, shell, dark, bright):
    """Illustrative fittings sit behind each physical port's local contact plane."""
    radius = port["radius_m"]

    def part(name, fraction, depth, z, finish, x=0, y=0, sides=96):
        bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=fraction * radius, depth=depth * radius)
        obj = bpy.context.object
        obj.name = port.name + " | " + name
        obj.parent = port
        obj.location = (x * radius, y * radius, z * radius)
        obj.data.materials.append(finish)
        bevel = obj.modifiers.new("Edge finish", "BEVEL")
        bevel.width = radius * min(.009, depth / 4)
        bevel.segments = 3
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")

    part("Face", 1, .064, -.032, bright)
    part("Seal", .98, .044, -.086, dark)
    part("Indicator", .984, .021, -.107, accent)
    part("Coupling", .96, .16, -.194, shell)
    part("Collar", 1, .041, -.29, bright)
    part("Insulation", .76, .39, -.50, dark)
    for i in range(5):
        part("Bellows", .81, .038, -.35 - .073 * i, bright)
    part("Base", 1.12, .1, -.74, shell)
    part("Support", 1.05, .88, -1.22, dark, sides=16)
    part("Band", 1.055, .032, -.88, accent, sides=16)
    for i in range(16):
        a = math.tau * i / 16
        x, y = math.cos(a), math.sin(a)
        part("Stud", .034, .048, -.331, bright, x * .913, y * .913, 6)
        part("Tie rod", .023, .35, -.52, shell, x * .913, y * .913, 16)


def studio(bpy, scene):
    from mathutils import Vector

    center = Vector((0., 0., .59))
    scene.world = bpy.data.worlds.new("Midnight")
    scene.world.color = (.012, .022, .046)
    for location, energy, color in [((.9, -.7, 1.4), 30, (.78, .90, 1.)),
                                    ((-.7, .45, .75), 55, (.33, .65, 1.)),
                                    ((-.5, -.6, .1), 15, (1., .74, .47))]:
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.color, lamp.data.size = energy, color, .7
        lamp.rotation_euler = (center - lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add(location=(.35, -1.7, 1.04))
    camera = scene.camera = bpy.context.object
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.14
    camera.data.clip_start = .01
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.render.resolution_x, scene.render.resolution_y = 1200, 900
    scene.render.resolution_percentage = 100


def main():
    import bpy

    parser = argparse.ArgumentParser()
    parser.add_argument("review", type=Path)
    parser.add_argument("library_pin")
    parser.add_argument("scene_pin")
    parser.add_argument("replay_pin")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise ValueError("Run a fresh background instance with auto-execution disabled")
    if args.output.exists() or args.output.is_symlink() or args.output.suffix != ".blend":
        raise ValueError("Choose a fresh .blend output")
    library = args.review / "oel_blender.zip"
    if hashlib.sha256(library.read_bytes()).hexdigest() != args.library_pin:
        raise ValueError("Unexpected Blender library")
    sys.path.insert(0, str(library.resolve(strict=True)))
    import oel_blender as oel

    selection = oel.load(args.review / "scene", expected_sha256=args.scene_pin)
    replay = oel.load_replay(args.review / "engineering.json", args.replay_pin, selection=selection)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    samples = selection.samples
    scene.frame_start, scene.frame_end = 1, len(samples)
    scene.render.fps = round((len(samples) - 1) / (samples[-1].time_s - samples[0].time_s))
    scene["review_sha256"] = args.scene_pin
    scene["replay_sha256"] = args.replay_pin
    scene["geometry"] = "Recorded bodies and port frames. Housings and indicator bands are illustrative."
    rig = oel.EngineeringRig(replay)
    handles = rig.ports()
    origin = replay.context["ports"]["receiver"]["object_id"]
    previous = None
    for frame, sample in enumerate(samples, 1):
        t = sample.time_s
        if abs((frame - 1) / scene.render.fps - t) > 1e-6:
            raise ValueError("Expected a uniform trainer clock")
        rig.pose(t, origin=origin)
        for oid in selection.objects:
            for key in ("location", "rotation_quaternion"):
                handles[oid].keyframe_insert(data_path=key, frame=frame)
        for event in replay.between("contact", previous, t):
            scene.timeline_markers.new(f"{event.data['event']}  {event.epoch_s:.7f} s", frame=frame)
        previous = t
    shell = material(bpy, "Titanium", (.37, .45, .56))
    dark = material(bpy, "Graphite", (.048, .067, .092), .3)
    bright = material(bpy, "Aluminium", (.71, .76, .83))
    for role, color in [("probe", (.95, .27, .03)), ("receiver", (.03, .62, 1.))]:
        housing(bpy, handles[role], material(bpy, role, color, .2, 2), shell, dark, bright)
    studio(bpy, scene)
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"
                area.spaces.active.overlay.show_overlays = False
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output))


if __name__ == "__main__":
    main()
