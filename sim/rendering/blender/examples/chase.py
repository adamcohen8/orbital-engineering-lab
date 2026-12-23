"""Capture an external chase view using the same pinned evidence as wide.py."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bpy
    import studio

    shot, args, plan = studio.setup()
    import oel_blender as oel

    camera = shot.chase_camera(
        follow="chaser",
        look_at="target",
        offset_m=(785, -2600, 1000),
        offset_frame="target_ric",
        up_eci=(0.7, 0.4, 0.55),
        lens_mm=35,
    )
    # Native Blender customization. Try -0.03 here and inspect the new pixel coordinates.
    camera.data.shift_x = 0.03
    bpy.context.scene.render.use_persistent_data = True
    report = studio.inspect_view(shot, camera, args)
    args.output.mkdir(parents=True)
    capture = args.output / "capture"
    pin = shot.capture_sequence(
        capture,
        profile="720p",
        projects=True,
        path_reference="target",
        script=__file__,
        assets=(studio.__file__,),
        budget_bytes=2 << 30,
    )
    poses = oel.verify_projects(capture, expected_sha256=pin)
    studio.receipt(
        args,
        capture_sha256=pin,
        verified_indices=poses,
        plan=plan,
        target_pixel=report["frames"][0]["points"]["target"]["pixel"],
    )


if __name__ == "__main__":
    main()
