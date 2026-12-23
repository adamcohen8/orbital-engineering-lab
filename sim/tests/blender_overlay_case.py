"""Native plate capture, non-mutation and projection rejection tests."""

import sys
from pathlib import Path


def main():
    import bpy

    root = Path(sys.argv[-2])
    sys.path.insert(0, str(root / "oel_blender.zip"))
    import oel_blender as oel

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 2
    s.cycles.use_denoising = False
    s.render.resolution_percentage = 100
    s.render.resolution_x = 720
    s.render.resolution_y = 480
    s.render.film_transparent = False
    shot = oel.Scene(oel.load(root / "bundle", expected_sha256=sys.argv[-1]))
    a = shot.add_marker("a", radius_m=75)
    a.pass_index = 13
    shot.add_marker("b", radius_m=75)
    shot.animate()
    cam = shot.inertial_camera(position_eci_km=(7000, 1, 8), focus_eci_km=(7000, 1, 0), up_eci=(0, 1, 0))
    shot.seek_frame(2)

    def state():
        layer = bpy.context.view_layer
        return (
            s.frame_current,
            a.pass_index,
            s.render.film_transparent,
            s.render.image_settings.file_format,
            s.render.use_sequencer,
            s.render.use_compositing,
            layer.use_pass_z,
            layer.use_pass_object_index,
            shot.verify(),
        )

    before = state()
    data = shot.overlay_frame(1)
    assert data["frame"]["sample_index"] == 1
    a.hide_render = True
    assert shot.overlay_frame(1)["objects"]["a"]["status"] == "hidden"
    a.hide_render = False
    pin = shot.render_plate(root / "plate", index=1, transparent=True, passes=("depth", "id"))
    assert before == state()
    cam.data.lens = 60
    assert shot.overlay_frame(1)["projection"]["optics"] != data["projection"]["optics"]
    try:
        shot.render_plate(root / "plate", index=1)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Overwrote an existing plate")
    cam.data.type = "PANO"
    try:
        shot.render_plate(root / "unsupported", index=1)
    except ValueError as exc:
        assert "projection" in str(exc)
    else:
        raise AssertionError("Unsupported projection accepted")
    assert before == state()
    (root / "digest").write_text(pin)


if __name__ == "__main__":
    main()
