"""Capture one immutable color plate and optional native passes from a trusted Blender session."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _settings(shot, scene, layer, transparent, passes):
    render = scene.render
    fmt = render.image_settings
    fields = [
        (render, "use_compositing"),
        (render, "use_sequencer"),
        (render, "film_transparent"),
        (fmt, "file_format"),
        (fmt, "color_mode"),
        (fmt, "color_depth"),
        (layer, "use_pass_z"),
        (layer, "use_pass_object_index"),
    ]
    bodies = dict(shot._markers)
    if shot._earth:
        if "Earth" in bodies and "id" in passes:
            raise ValueError("Earth pass ID conflicts with a displayed object")
        bodies["Earth"] = shot._earth.body
    if "id" in passes:
        fields.extend((obj, "pass_index") for obj in bodies.values())
    saved = [(owner, name, getattr(owner, name)) for owner, name in fields]
    ids = {}
    try:
        render.use_compositing = render.use_sequencer = False
        render.film_transparent = transparent
        fmt.file_format = "PNG"
        fmt.color_mode = "RGBA"
        fmt.color_depth = "8"
        layer.use_pass_z = "depth" in passes
        layer.use_pass_object_index = "id" in passes
        if "id" in passes:
            used = {obj.pass_index for obj in scene.objects}
            free = (i for i in range(1, 32768) if i not in used)
            for oid, obj in bodies.items():
                obj.pass_index = next(free)
                ids[oid] = obj.pass_index
        layer.update_render_passes()
        yield ids
    finally:
        for owner, name, value in saved:
            setattr(owner, name, value)
        layer.update_render_passes()


def render(shot, destination, index, transparent, passes, options, *, report=None):
    """Render afresh. Only the resulting pinned files can be reused for composition."""
    import bpy

    path = Path(destination).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if type(transparent) is not bool or not isinstance(passes, (tuple, list)) or not set(passes) <= {"depth", "id"}:
        raise ValueError("Use a boolean transparent flag and optional depth and id passes")
    scene = bpy.context.scene
    layer = bpy.context.view_layer
    if scene.render.engine != "CYCLES":
        raise ValueError("Use a Cycles scene for native plate capture")
    if len(scene.view_layers) != 1 or not layer.use:
        raise ValueError("Use one active view layer for a plate")
    if not shot.playback:
        raise ValueError("Bake recorded playback first")
    frame = shot.playback.at(index)
    original = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(frame.number)
        if shot._camera and scene.camera != shot._camera:
            raise ValueError("Call use_camera to align the disclosure labels with the active view")
        shot.update_labels()
        if report is None and shot._earth:
            shot.verify_earth()
        with _settings(shot, scene, layer, transparent, passes) as ids:
            from .overlay import for_shot

            data = for_shot(shot, index, report=report, **options)
            record = dict(
                schema="oel.scene.plate.v1",
                overlay=data,
                ids=ids,
                passes=sorted(set(passes)),
                transparent=transparent,
                engine=scene.render.engine,
                blender=bpy.app.version_string,
                samples=scene.cycles.samples,
                view_transform=scene.view_settings.view_transform,
                displays=shot.asset_report(),
                earth=shot._earth.metadata if shot._earth else None,
            )
            path.mkdir(parents=True)
            if "FINISHED" not in bpy.ops.render.render(write_still=False):
                raise RuntimeError("Plate render failed")
            result = bpy.data.images["Render Result"]
            result.save_render(str(path / "color.png"), scene=scene)
            files = ["color.png"]
            if passes:
                settings = scene.render.image_settings
                settings.file_format = "OPEN_EXR_MULTILAYER"
                settings.color_depth = "32"
                result.save_render(str(path / "passes.exr"), scene=scene)
                files.append("passes.exr")
            if _encode(for_shot(shot, index, report=report, **options)) != _encode(data):
                raise ValueError("Projection or recorded inputs changed during render")
            record["sha256"] = {name: _digest(path / name) for name in files}
            raw = _encode(record)
            with (path / "plate.json").open("xb") as stream:
                stream.write(raw)
            return hashlib.sha256(raw).hexdigest()
    finally:
        scene.frame_set(original[0], subframe=original[1])
