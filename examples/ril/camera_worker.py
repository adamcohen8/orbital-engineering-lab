"""Private stdin/stdout endpoint for the local RIL optical fixture. Run inside Blender."""

import base64
import hashlib
import json
import math
import os
import sys
import tempfile
import time


def send(**data):
    print("OELCAM " + json.dumps(data, separators=(",", ":")), flush=True)


def build(bpy):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = 320, 240
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = "Raw"
    bpy.ops.object.camera_add(rotation=(math.pi, 0, 0))
    scene.camera = bpy.context.object
    camera = scene.camera.data
    camera.sensor_fit, camera.sensor_width, camera.lens = "HORIZONTAL", 36, 45
    camera.clip_start, camera.clip_end = 0.01, 10
    bpy.ops.object.empty_add()
    board = bpy.context.object
    for i, (x, y) in enumerate(((-0.065, 0), (0.065, 0), (0.02, 0.06), (0, 0))):
        if i == 3:
            bpy.ops.mesh.primitive_plane_add(size=0.5, location=(0, 0, 0.25))
        else:
            bpy.ops.mesh.primitive_circle_add(vertices=96, radius=0.012, fill_type="NGON", location=(x, y, 0))
        obj = bpy.context.object
        if i < 3:
            obj.parent = board
        mat = bpy.data.materials.new(str(i))
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = tuple(float(i == j) for j in range(3)) + (1.0,)
        mat.node_tree.links.new(emission.outputs[0], nodes.get("Material Output").inputs[0])
        obj.data.materials.append(mat)
    return scene, board, obj


def main():
    import bpy
    from mathutils import Matrix

    scene, board, screen = build(bpy)
    with tempfile.TemporaryDirectory(prefix="optics-") as temp:
        path = os.path.join(temp, "sensor.png")
        send(version="oel.camera.v1", blender=bpy.app.version_string, build=bpy.app.build_hash.decode())
        for line in sys.stdin:
            if len(line) > 4096:
                raise ValueError("Request too large")
            req = json.loads(line)
            if (
                req["version"] != "oel.camera.v1"
                or req["sensor"] != "chaser/nose"
                or req["sample_ns"] < 0
                or req["sample_ns"] % 50_000_000
            ):
                raise ValueError("Unknown camera protocol")
            board.matrix_world = Matrix(req["matrix"])
            screen.hide_render = not req["occluded"]
            start = time.monotonic_ns()
            bpy.ops.render.render()
            rendered = time.monotonic_ns()
            bpy.data.images["Render Result"].save_render(path, scene=scene)
            with open(path, "rb") as f:
                data = f.read(300001)
            if len(data) > 300000:
                raise ValueError("Image too large")
            send(
                version=req["version"],
                key=req["key"],
                sensor=req["sensor"],
                sample_ns=req["sample_ns"],
                digest=hashlib.sha256(data).hexdigest(),
                png=base64.b64encode(data).decode(),
                render_ns=rendered - start,
                readback_ns=time.monotonic_ns() - rendered,
            )


if __name__ == "__main__":
    main()
