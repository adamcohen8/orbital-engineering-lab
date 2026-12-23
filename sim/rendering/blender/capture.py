"""Freeze a complete review sequence in a trusted Blender process. Never reuse a live scene."""

import hashlib
import json
import time
from pathlib import Path

from . import plates
from .budget import check_budget, movie_plan, used


def _key(value):
    return hashlib.sha256(plates._encode(value)).hexdigest()


def _resources(script, assets):
    import bpy

    paths = [Path(p).resolve() for p in assets]
    for name in bpy.utils.blend_paths(absolute=True, packed=False):
        if name and Path(name).resolve() not in paths:
            raise ValueError(f"Declare the external project resource {Path(name).name}")

    def describe(path):
        return dict(name=path.name, bytes=path.stat().st_size, sha256=plates._digest(path))

    return dict(
        script=describe(Path(script)), library=describe(Path(__loader__.archive)), external=[describe(p) for p in paths]
    )


def _pose(names):
    import bpy

    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(graph)

    def matrix(obj):
        return [list(row) for row in obj.matrix_world]

    return dict(
        camera=camera.name,
        lens=camera.data.lens,
        view=matrix(camera),
        anchors={n: matrix(scene.objects[n].evaluated_get(graph)) for n in names},
    )


def capture(shot, destination, script, budget, profile, cameras, projects, assets, passes, reference):
    import bpy

    from .codec import _encode

    root = Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    scene = bpy.context.scene
    render = scene.render
    clock = shot.playback
    if not clock or render.engine != "CYCLES":
        raise ValueError("Bake playback in a Cycles scene before capture")
    total = len(clock.frames)
    fps = clock.at(0).fps
    plan = movie_plan(total, fps, profile=profile, passes=passes)
    if (
        [render.resolution_x, render.resolution_y] != plan["size"]
        or render.resolution_percentage != 100
        or render.use_border
        or render.use_multiview
        or render.pixel_aspect_x != render.pixel_aspect_y
    ):
        raise ValueError("Use full resolution, square pixels and one view matching the selected profile")
    cuts = {0: scene.camera} if cameras is None else dict(cameras)
    if 0 not in cuts or not scene.camera or any(type(k) is not int or k < 0 or k >= total for k in cuts):
        raise ValueError("Supply an active camera and camera cuts starting at zero")
    starts = sorted(cuts)
    assets = tuple(assets)
    resources = _resources(script, assets)
    plan = movie_plan(
        total,
        fps,
        profile=profile,
        passes=passes,
        geometry_bytes=sum(len(m.vertices) * 64 + len(m.loops) * 32 for m in bpy.data.meshes) * len(starts),
        texture_bytes=sum(a["bytes"] for a in resources["external"]) * len(starts),
    )
    check_budget(root, budget, plan["estimated_bytes"])
    original = scene.camera, scene.frame_current, scene.frame_subframe
    started = time.monotonic()
    root.mkdir(parents=True)
    bundle = root / "scene"
    bundle.mkdir()
    try:
        shot.verify()
        for name, raw in _encode(shot.evidence).items():
            (bundle / name).write_bytes(raw)
        frames = root / "frames.json"
        frames.write_text(clock.to_json(), encoding="utf8")
        info = dict(
            schema="oel.scene.capture.v1",
            manifest_sha256=shot.digest,
            frames_sha256=plates._digest(frames),
            plan=plan,
            budget_bytes=budget,
            resources=resources,
            blender=bpy.app.version_string,
            build=bpy.app.build_hash.decode(),
            engine=render.engine,
            path_reference=reference,
            view_transform=scene.view_settings.view_transform,
            displays=shot.asset_report(),
            earth=shot._earth.metadata if shot._earth else None,
            device=scene.cycles.device,
            samples=scene.cycles.samples,
            seed=scene.cycles.seed,
            animated_seed=scene.cycles.use_animated_seed,
            passes=sorted(set(passes)),
            segments=[],
            plates=[],
        )
        running_bytes = used(root)
        for start, end in zip(starts, starts[1:] + [total], strict=True):
            camera = shot.use_camera(cuts[start])
            shot.seek_frame(start)
            report = shot.camera_report()
            segment = dict(start=start, stop=end, camera=camera.name, projection_sha256=_key(report))
            if projects:
                project = shot.save_project(root / f"camera-{start:04}.blend")
                running_bytes += project.stat().st_size
                segment.update(project_sha256=plates._digest(project), poses={})
            info["segments"].append(segment)
            for i in range(start, end):
                t = time.monotonic()
                if projects and i in (start, (start + end) // 2, end - 1):
                    shot.seek_frame(i)
                    segment["poses"][str(i)] = _pose([a.name for a in shot._anchors.values()])
                pin = plates.render(
                    shot, root / f"{i:04}", i, False, passes, dict(path_reference=reference), report=report
                )
                info["plates"].append(dict(index=i, sha256=pin, seconds=time.monotonic() - t))
                running_bytes += used(root / f"{i:04}")
                if running_bytes > budget:
                    raise ValueError("Capture exceeded disk budget")
            if _key(shot.camera_report()) != segment["projection_sha256"]:
                raise ValueError("Camera or geometry changed during sequence")
        shot.verify()
        if _resources(script, assets) != resources:
            raise ValueError("Capture dependencies changed")
        info.update(seconds=time.monotonic() - started, bytes_before_receipt=used(root))
        raw = plates._encode(info)
        if info["bytes_before_receipt"] + len(raw) > budget:
            raise ValueError("Capture exceeded disk budget")
        receipt = root / "capture.tmp"
        receipt.write_bytes(raw)
        receipt.rename(root / "capture.json")
        return hashlib.sha256(raw).hexdigest()
    except BaseException as exc:
        (root / "failure.txt").write_text(str(exc), encoding="utf8")
        raise
    finally:
        shot.use_camera(original[0])
        scene.frame_set(original[1], subframe=original[2])


def verify_projects(folder, *, expected_sha256):
    """In a disposable background session only. Replaces the current scene for each trusted copy."""
    import bpy

    root = Path(folder)
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise ValueError("Use a fresh background process with --disable-autoexec")
    raw = (root / "capture.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Unexpected capture digest")
    checks = []
    for segment in json.loads(raw)["segments"]:
        if "project_sha256" not in segment:
            raise ValueError("Capture has no editable project")
        path = root / f"camera-{segment['start']:04}.blend"
        if path.is_symlink() or plates._digest(path) != segment["project_sha256"]:
            raise ValueError("Project changed")
        if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(path.absolute()), load_ui=False, use_scripts=False):
            raise RuntimeError("Project could not be reopened")
        for index, pose in segment["poses"].items():
            bpy.context.scene.frame_set(int(index) + 1)
            if _pose(pose["anchors"]) != pose:
                raise ValueError("Reopened project pose mismatch")
            checks.append(int(index))
    return checks
