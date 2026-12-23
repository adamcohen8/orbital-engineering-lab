"""Synthetic landmark, rig and native evaluation checks in standalone Blender."""

import json
import math
import sys
from pathlib import Path


def rejected(fn, reason):
    try:
        fn()
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError(reason)


def main():
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    root = Path(sys.argv[-1])
    sys.path.insert(0, str(root / "oel_blender.zip"))
    import oel_blender as oel

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_percentage = 100
    r.resolution_x, r.resolution_y = 800, 400
    shot = oel.Scene(oel.load(root / "pair"), origin="a")
    a = shot.add_marker("a")
    b = shot.add_marker("b")
    rejected(lambda: shot.ric_position("b", 0, chief="a"), "Bake")
    clock = shot.animate(holds={1: 1})
    prior = shot.verify()
    rejected(lambda: shot.onboard_camera(vehicle="a", mount="sensor", up_body=(0, 0, 1), lens_mm=36), "attitude")
    camera = shot.inertial_camera(
        position_eci_km=(7000, 0, 0.01), focus_eci_km=(7000, 0, 0), up_eci=(0, 1, 0), lens_mm=36
    )
    camera.data.clip_start = 0.1
    camera.data.clip_end = 50
    landmarks = dict(
        left=(-5, 0, 0),
        right=(5, 0, 0),
        top=(0, 2.5, 0),
        off=(2, 1, 0),
        back=(0, 0, 12),
        close=(0, 0, 9.95),
        far=(0, 0, -41),
        hidden=(0, 0, -3),
    )
    shot.seek_frame(2)
    report = shot.camera_report(landmarks_m=landmarks)
    assert scene.frame_current == 3 and len(report["frames"]) == len(clock.frames)
    assert report["frames"][1]["cut"] and report["frames"][2]["hold"]
    points = report["frames"][0]["points"]
    for key, expected in dict(a=(400, 200), off=(560, 120), left=(0, 200), right=(800, 200), top=(400, 0)).items():
        assert math.dist(points[key]["pixel"], expected) < 0.001, points[key]
    for key, status in dict(
        a="in_frame",
        left="in_frame",
        top="in_frame",
        right="outside",
        b="outside",
        back="behind",
        close="near_clipped",
        far="far_clipped",
        hidden="obscured",
    ).items():
        assert points[key]["status"] == status, points[key]
    json.dumps(report, allow_nan=False)
    a.scale.x = -1
    rejected(shot.camera_report, "Mirrored")
    a.scale.x = 1
    r.pixel_aspect_y = 2
    rejected(shot.camera_report, "aspect")
    r.pixel_aspect_y = 1
    camera.scale.x = -1
    rejected(shot.camera_report, "right-handed")
    camera.scale.x = 1
    camera.delta_rotation_euler.z = 1
    camera.rotation_mode = "XYZ"
    rejected(shot.camera_report, "roll")
    camera.rotation_mode = "QUATERNION"
    camera.delta_rotation_euler.z = 0

    chase = shot.chase_camera(follow=b, look_at=a, offset_frame="target_ric", offset_m=(100, 500, 250))
    for frame in shot.camera_report(occlusion=False)["frames"]:
        assert math.dist(frame["points"]["a"]["pixel"], (400, 200)) < 0.001
    ric = shot.ric_camera(chief="a", offset_ric_m=(3000, 0, 0))
    assert shot.camera_report()["policy"]["chief"] == "a"
    ric["oel_camera"] = chase["oel_camera"]
    rejected(shot.camera_report, "policy")
    rejected(lambda: shot.ric_camera(chief="a", offset_ric_m=(0, 0, 5)), "up")

    # A long arc has a visible inward component. The rig keeps the recorded anchors untouched.
    opts = dict(convention="curvilinear")
    rejected(lambda: shot.ric_camera(chief=a, offset_ric_m=(-7e6, 0, 0), **opts), "radius")
    rejected(
        lambda: shot.chase_camera(follow=b, look_at=a, offset_m=(1, 0, 0), offset_frame="eci", **opts), "follow_ric"
    )
    curved = shot.ric_camera(chief=a, offset_ric_m=(0, 10000, 0), **opts)
    report = shot.camera_report()
    assert report["policy"]["ric_convention"] == "curvilinear"
    assert json.loads(curved["oel_camera"])["ric_convention"] == "curvilinear"
    for row in report["frames"]:
        assert math.dist(row["points"]["a"]["pixel"], (400, 200)) < 0.001
        assert abs(row["eye_m"][0] - 7e6 * (math.cos(10000 / 7e6) - 1)) < 0.001
    assert shot.ric_position(b, 0, chief=shot.anchor("a")) == (0, 3000, 0)
    pos = shot.ric_position("b", 0, chief="a", **opts)
    assert abs(pos[0] - (math.hypot(7e6, 3000) - 7e6)) < 1e-7
    assert shot.ric_trail("b", 0, chief="a", **opts) == ((pos,),)
    assert shot.overlay_frame(0)["objects"]["b"]["ric_position"]["position_m"] == pos
    shot.chase_camera(follow=b, look_at=a, offset_m=(100, 500, 250), offset_frame="target_ric", **opts)
    assert shot.camera_report()["policy"]["ric_convention"] == "curvilinear"
    assert shot.verify() == prior

    # Check an arbitrary keyframed camera against Blender's own frame-space projection.
    native = bpy.data.objects.new("Custom", bpy.data.cameras.new("Custom"))
    scene.collection.objects.link(native)
    shot.use_camera(native)
    native.location = (0, 0, 10)
    native.data.shift_x = 0.125
    native.data.shift_y = -0.25
    for n in (1, 4):
        native.data.lens = n * 20
        native.data.keyframe_insert(data_path="lens", frame=n)
        native.location.x = n
        native.keyframe_insert(data_path="location", frame=n)
    r.pixel_aspect_y = 1.5
    r.resolution_x, r.resolution_y = 400, 800
    for kind, fit in (("PERSP", "AUTO"), ("PERSP", "VERTICAL"), ("ORTHO", "HORIZONTAL")):
        native.data.type = kind
        native.data.sensor_fit = fit
        frames = shot.camera_report(landmarks_m={"test": (1, 1, 0)}, occlusion=False)["frames"]
        assert frames[0]["eye_m"][0] == 1 and frames[-1]["eye_m"][0] == 4
        assert frames[-1]["optics"]["lens_mm"] == 80
        for frame in frames:
            scene.frame_set(frame["frame"])
            p = world_to_camera_view(scene, native, Vector((1, 1, 0)))
            assert math.dist(frame["points"]["test"]["pixel"], (400 * p.x, 800 * (1 - p.y))) < 0.002
    native.data.type = "PERSP"
    tracker = native.constraints.new("TRACK_TO")
    tracker.target = shot.anchor("b")
    tracker.track_axis = "TRACK_NEGATIVE_Z"
    tracker.up_axis = "UP_Y"
    for row in shot.camera_report(occlusion=False)["frames"]:
        optics = row["optics"]
        assert math.dist(row["points"]["b"]["pixel"], (optics["cx"], optics["cy"])) < 0.005
    native.data.type = "PANO"
    assert "unsupported" in shot.camera_report()["frames"][0]["optics"]
    assert scene.camera == native and shot.verify() == prior

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(oel.load(root / "pointed"))
    obj = shot.add_spacecraft("a", oel.builtin_asset("panel_bus"))
    shot.add_marker("b")
    shot.animate()
    bpy.context.scene.render.resolution_x = 1920
    bpy.context.scene.render.resolution_y = 1080
    bpy.context.scene.render.resolution_percentage = 100
    onboard = shot.onboard_camera(vehicle=obj, mount="sensor", up_body=(0, 0, 1), lens_mm=45)
    for row in shot.camera_report()["frames"]:
        assert math.dist(row["eye_m"], (0, 0.8, 0)) < 1e-5
        assert math.dist(row["world_to_camera"][2][:3], (0, -1, 0)) < 1e-5
        assert math.dist(row["world_to_camera"][1][:3], (0, 0, 1)) < 1e-5
    # A point on the registered optical axis stays centred through quaternion sign changes.
    rows = shot.camera_report(landmarks_m={"ahead": (0, 10, 0), "right": (1, 10, 0)}, occlusion=False)["frames"]
    for row in rows:
        assert math.dist(row["points"]["ahead"]["pixel"], (960, 540)) < 0.001
        assert row["points"]["right"]["pixel"][0] > 960
    onboard.data.lens = 50
    rejected(shot.camera_report, "intrinsics")
    onboard.data.lens = 45
    mount = shot.attachment("a", "sensor")
    mount.rotation_quaternion = (1, 0, 0, 0)
    rejected(shot.camera_report, "boresight")
    (root / "passed").write_text("ok")


if __name__ == "__main__":
    main()
