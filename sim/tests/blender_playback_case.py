"""Optional standalone Blender exercise launched by test_blender_playback."""

import json
import math
import sys
from pathlib import Path


def rejected(operation, reason):
    try:
        operation()
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected rejection for {reason}")


def main():
    import bpy
    from mathutils import Vector

    root = Path(sys.argv[-1])
    sys.path.insert(0, str(root / "oel_blender.zip"))
    import oel_blender as oel

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(oel.load(root / "axis"))
    shot.add_marker("a")
    mesh = shot.add_marker("b")
    camera = shot.add_camera()
    scene = bpy.context.scene
    scene.render.use_motion_blur = True
    scene.frame_step = 2
    anchor = shot.anchor("b")
    block = anchor.constraints.new("COPY_LOCATION")
    rejected(shot.animate, "unmodified")
    anchor.constraints.remove(block)
    # Trigger a failure after the keys were inserted. The original clock must survive.
    anchor.scale = (2, 1, 1)
    rejected(shot.animate, "scale")
    assert shot.playback is None and not anchor.animation_data and scene.render.use_motion_blur
    assert scene.frame_step == 2 and "oel_frames" not in shot.collection
    anchor.scale = (1, 1, 1)
    shot.seek(1)
    expected = shot.evaluated_positions()
    clock = shot.animate(fps=10, holds={1: 2})
    assert scene.frame_current == 2 and not scene.render.use_motion_blur
    assert scene.frame_step == 1 and scene.frame_end == 5
    assert clock.event("burn").number == 5
    assert json.loads(bpy.data.texts[shot.collection["oel_frames"]].as_string())["frames"][4]["event_ids"] == ["burn"]
    shot.seek_frame(3)
    assert shot.evaluated_positions() == expected
    scene.frame_set(4, subframe=0.999)
    assert shot.evaluated_positions() == expected
    shot.seek_event("burn")
    assert scene.frame_current == 5 and shot.evaluated_positions()["b"] == [0, 1000, 0]
    shot.seek(1)
    assert scene.frame_current == 2
    # The scalar-first OEL quarter turn carries body +X to ECI +Y.
    for f in clock.frames:
        shot.seek_frame(f.index)
        assert (anchor.matrix_world.to_3x3() @ Vector((1, 0, 0)) - Vector((0, 1, 0))).length < 1e-6
        assert anchor.rotation_quaternion.w > 0
        assert (camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))).dot(
            (Vector((0, 1500, 0)) - camera.location).normalized()
        ) > 0.99999
    camera.data.lens = 40
    mesh.scale = (2, 2, 2)
    assert shot.verify()["frames"] == 5
    rejected(shot.animate, "once")
    rejected(lambda: shot.add_marker("a"), "before baking")
    scene.render.fps = 12
    rejected(shot.verify, "clock")
    scene.render.fps = 10
    curve = next(c for c in anchor.animation_data.action.fcurves if c.data_path == "location" and c.array_index == 1)
    key = curve.keyframe_points[1]
    key.interpolation = "BEZIER"
    rejected(shot.verify, "interpolation")
    key.interpolation = "CONSTANT"
    key.co.y += 1
    curve.update()
    rejected(shot.verify, "frame 2")
    assert scene.frame_current == 5
    curve.keyframe_points[1].co.y = 2000
    curve.update()
    shot.verify()
    bpy.data.texts[shot.collection["oel_frames"]].write("changed")
    rejected(shot.verify, "Changed frame map")
    for name, expected_m in [("small", 0.001), ("near", 1), ("far", 1)]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        shot = oel.Scene(oel.load(root / name))
        shot.add_marker("a")
        shot.add_marker("b")
        clock = shot.animate(resolution_m=0.00005)
        for f in clock.frames:
            shot.seek_frame(f.index)
            p = shot.evaluated_positions()
            assert math.isclose(math.dist(p["a"], p["b"]), expected_m, abs_tol=0.00005)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(oel.load(root / "small"), origin=(149_597_870.7 - 64, 0, 0))
    shot.add_marker("a")
    shot.add_marker("b")
    rejected(shot.animate, "resolution")
    assert not shot.anchor("a").animation_data
    (root / "passed").write_text("ok")


if __name__ == "__main__":
    main()
