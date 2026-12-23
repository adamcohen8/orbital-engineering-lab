"""Shared setup for the installed rendezvous example. Run only inside trusted Blender."""

import argparse
import json
import sys
from pathlib import Path


def setup():
    import bpy

    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnose-panorama", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.output.exists() or args.output.is_symlink() or args.output.resolve().is_relative_to(args.scene.resolve()):
        raise ValueError("Use a fresh output outside the scene")
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise ValueError("Start a disposable background session with --disable-autoexec")
    sys.path.insert(0, str(Path(__file__).with_name("oel_blender.zip").resolve()))
    import oel_blender as oel

    data = oel.load(args.scene, expected_sha256=args.manifest_sha256)
    if data.objects != ("target", "chaser") or data.source.attitude_enabled:
        raise ValueError("Use the rendezvous study with target then chaser and attitude disabled")
    plan = oel.movie_plan(len(data.samples), 6, profile="720p")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y = plan["size"]
    s.render.resolution_percentage = 100
    s.render.filepath = "//frames/"
    s.cycles.device = "CPU"
    s.cycles.samples = 5
    s.cycles.use_denoising = False
    shot = oel.Scene(data, origin="target")
    for name, color in (("target", (0.01, 0.65, 1)), ("chaser", (1, 0.33, 0.015))):
        marker = shot.add_marker(name, color=color, mode="enlarged", display_scale=98.0)
        marker.visible_shadow = False
    shot.add_earth(lighting="studio", studio_direction=(1, -1, 1), limb=True, stars=True, atmosphere=True)
    shot.animate(fps=plan["fps"])
    return shot, args, plan


def inspect_view(shot, camera, args):
    shot.use_camera(camera)
    if args.diagnose_panorama:
        camera.data.type = "PANO"
    view = shot.camera_report()
    for frame in view["frames"]:
        if "unsupported" in frame["optics"]:
            print(
                json.dumps(
                    dict(
                        ok=False,
                        code="unsupported_projection",
                        message=frame["optics"]["unsupported"],
                        action="Remove --diagnose-panorama or choose PERSP or ORTHO",
                    )
                ),
                flush=True,
            )
            raise ValueError("Unsupported projection. No render requested")
        if any(p["status"] != "in_frame" for p in frame["points"].values()):
            raise ValueError("Reframe this selection so both marker centres are visible")
    return view


def receipt(args, **fields):
    raw = json.dumps(dict(ok=True, manifest_sha256=args.manifest_sha256, **fields), allow_nan=False, indent=2)
    (args.output / "result.json").write_text(raw, encoding="utf8")
    print(raw, flush=True)
