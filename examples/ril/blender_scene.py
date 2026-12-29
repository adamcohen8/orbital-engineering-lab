"""Blender side of the public docking example. Runs in a fresh factory scene."""

import sys
from pathlib import Path


def main():
    import bpy

    archive, marker = sys.argv[-2:]
    sys.path.insert(0, archive)
    from oel_blender import live

    # Illustrative housings and coloured docking faces for these two configurations.
    bpy.context.preferences.view.show_splash = False
    scene = bpy.context.scene
    scene.objects["Cube"].hide_viewport = True
    roots = {}
    for oid, radius, colour in (("target", .25, (.06, .52, .68, 1)), ("chaser", .20, (1, .45, .06, 1))):
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=.34, depth=.64)
        root = roots[oid] = bpy.context.object
        root.name = root["oel_id"] = oid
        root.color = (.25, .31, .38, 1)
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius, depth=.18)
        face = bpy.context.object
        face.parent = root
        face.location.z = .41
        face.color = colour
    bpy.ops.object.select_all(action="DESELECT")
    live.register()
    view = live.connect(sys.stdin.readline().strip(), bindings=roots, origin="target", vehicle="chaser",
                        mode="curvilinear", offset=(5.3, -3, .7), velocity=True, docking=True,
                        interpolate="--oel-interpolate" in sys.argv)

    def frame_camera():
        if view.closed:
            Path(marker).with_name("failed").touch()
            return None
        if not view.latest:
            return .05
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.overlay.show_overlays = False
                space.shading.color_type = "OBJECT"
                space.region_3d.view_perspective = "CAMERA"
                space.region_3d.view_camera_zoom = 15.
        Path(marker).touch()
        return None

    bpy.app.timers.register(frame_camera)


if __name__ == "__main__":
    main()
