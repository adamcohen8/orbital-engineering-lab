"""Exercise native Earth mapping and measure an independent perspective silhouette."""

import math
import sys
from pathlib import Path


def rejected(operation, reason):
    try:
        operation()
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError(reason)


def main():
    import bpy
    from mathutils import Quaternion, Vector

    root, manifest, digest = sys.argv[-3:]
    root = Path(root)
    sys.path.insert(0, str(root / "oel_blender.zip"))
    import oel_blender as oel

    data = oel.load(root / "bundle", expected_sha256=manifest)
    ctx = oel.load_earth_context(data, root / "earth.json", expected_sha256=digest)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(data)
    shot.add_marker("a")
    image = root / "map.png"
    rejected(lambda: shot.add_earth(lighting="sun"), "qualified")
    rejected(lambda: shot.add_earth(texture=image, credit="fixture"), "epoch")
    rejected(lambda: shot.add_earth(texture=image, context=ctx), "credit")
    rejected(lambda: shot.add_earth(lighting="sun", context=ctx, studio_direction=(1, 0, 0)), "studio")
    body = shot.add_earth(
        context=ctx, texture=image, credit="synthetic test map", lighting="sun", stars=True, limb=True, atmosphere=True
    )
    rejected(lambda: shot.add_earth(), "Already")
    assert body.type == "MESH" and body.location.x == -7000000
    assert shot.verify_earth()["unknown"] == 1
    # Equatorial landmarks should lie at U=.5 and .75, independent of epoch.
    mesh = body.data
    uv = mesh.uv_layers["Earth"].data
    found = set()
    for loop in mesh.loops:
        u, v = uv[loop.index].uv
        if v == 0.5 and u in (0.5, 0.75):
            axis = mesh.vertices[loop.vertex_index].co.normalized()
            expected = (1, 0, 0) if u == 0.5 else (0, 1, 0)
            assert math.dist(axis, expected) < 1e-6
            found.add(u)
    assert len(found) == 2
    for item in uv:
        item.uv.x += 0.25
    rejected(shot.verify_earth, "longitude")
    for item in uv:
        item.uv.x -= 0.25
    light = bpy.data.objects["OEL | Modeled Sun"]
    light.rotation_quaternion = light.rotation_quaternion @ Quaternion((1, 0, 0), math.pi)
    rejected(shot.verify_earth, "light")
    shot.seek(1)
    body.rotation_quaternion = Quaternion((0, 0, 1), 0.25)
    rejected(shot.verify_earth, "landmark")
    shot.seek(0)
    shot.animate(holds={1: 2}, max_gap_s=6)
    report = shot.verify()["earth"]
    assert (report["frames"], report["compared"], report["unknown"]) == (5, 2, 1)
    assert [r["frame"] for r in report["recorded_transitions"]] == [5]
    assert not report["render_transitions"]
    assert report["mismatches"] == [
        dict(object_id="a", sample_index=2, time_s=7, frame=5, sunlit_fraction=0, render_blocked=False)
    ]
    assert ctx.at(2).sunlit == (0.0,)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(data, origin=(0, 0, 0))
    shot.add_marker("a")
    shot.animate(resolution_m=1.0)
    body = shot.add_earth(lighting="studio", studio_direction=(1, 0, 0))
    cam = shot.add_camera()
    assert "Studio lighting" in bpy.data.objects["display | scale disclosure"].data.body
    assert shot.verify_earth()["compared"] == 0
    scene = bpy.context.scene
    scene.camera = cam
    radius = oel.EARTH_RADIUS_KM * 1000
    distance = 2 * radius
    cam.location = Vector((0, 0, distance))
    cam.rotation_euler = (0, 0, 0)
    cam.data.clip_start = 1000
    cam.data.angle = math.pi / 2
    # Isolate only the globe and light. Alpha gives the silhouette even at night.
    for obj in scene.objects:
        if obj.type == "FONT" or (obj.type == "MESH" and obj != body):
            obj.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    side = 384
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = side
    scene.render.filepath = str(root / "limb.png")
    bpy.ops.render.render(write_still=True)
    pixels = list(bpy.data.images.load(scene.render.filepath).pixels)
    row = pixels[4 * side * (side // 2) : 4 * side * (side // 2 + 1)]
    diameter = sum(a > 0.5 for a in row[3::4])
    expected = side * radius / math.sqrt(distance**2 - radius**2)
    print("Measured limb diameter", diameter, "expected", expected)
    assert abs(diameter - expected) < 2
    left, right = side // 2 - 65, side // 2 + 65
    assert row[4 * left + 2] < 0.01 and row[4 * right + 2] > 0.05
    (root / "passed").write_text("ok")


if __name__ == "__main__":
    main()
