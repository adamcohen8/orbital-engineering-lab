"""Native capture, changed projection and saved-project checks for test_blender_delivery."""

import sys
from pathlib import Path


def main():
    import bpy

    root = Path(sys.argv[-2])
    sys.path.insert(0, str(root / "oel_blender.zip"))
    import oel_blender as oel

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    shot = oel.Scene(oel.load(root / "scene", expected_sha256=sys.argv[-1]))
    for name in ("a", "b"):
        shot.add_marker(name, radius_m=75)
    shot.animate(fps=7, holds={1: 1})
    cam = shot.inertial_camera(position_eci_km=(7000, 1, 8), focus_eci_km=(7000, 1, 0), up_eci=(0, 1, 0))
    shot.seek_frame(2)
    before = shot.verify()
    kwargs = dict(script=__file__, budget_bytes=1 << 30, profile="720p")
    try:
        shot.capture_sequence(root / "wrong", script=__file__, budget_bytes=1 << 30)
    except ValueError as exc:
        assert "profile" in str(exc)
    else:
        raise AssertionError("Incorrect resolution accepted")
    pin = shot.capture_sequence(root / "capture", projects=True, **kwargs)
    assert scene.frame_current == 3 and shot.verify() == before
    cam.data.lens += 5
    second = shot.capture_sequence(root / "changed", **kwargs)
    assert second != pin
    assert oel.verify_projects(root / "capture", expected_sha256=pin) == [0, 2, 3]
    (root / "pins").write_text(pin + " " + second)


if __name__ == "__main__":
    main()
