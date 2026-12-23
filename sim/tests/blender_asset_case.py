"""Native B4 checks on two synthetic tracks. Runs in an isolated Blender process."""

import json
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

    panel = oel.builtin_asset("panel_bus")
    survey = oel.builtin_asset("survey_bus")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(oel.load(root / "axis"))
    first = shot.add_spacecraft("a", panel)
    anchor = shot.anchor("a")
    shot.add_spacecraft("b", survey)
    camera = shot.add_camera()
    bpy.context.scene.camera = camera
    clock = shot.animate()
    baseline = shot.verify()
    shot.asset_report(calibrated=True)
    first.location.x += 0.2
    rejected(lambda: shot.asset_report(calibrated=True), "changed registration")
    first.location.x -= 0.2
    first.data.vertices[0].co.x += 0.1
    rejected(lambda: shot.asset_report(calibrated=True), "changed registration")
    rejected(lambda: shot.add_spacecraft("a", survey), "before baking")
    invalid_twin = oel.twin_summary(
        dict(schema="oel.spacecraft_twin.v1", id="x", version="1", metadata=dict(dimensions_m=[1.0, 2.0, 3.0]))
    )
    rejected(lambda: shot.add_spacecraft("a", survey, twin=invalid_twin, replace=True), "dimensions")
    rejected(lambda: shot.add_spacecraft("a", panel, display_scale=3, replace=True), "enlarged")
    rejected(lambda: shot.add_spacecraft("a", None, replace=True), "marker")
    assert not first.hide_render
    first.name = "Edited mesh"
    for asset, mode, factor in [(survey, "true_distance", 1), (panel, "enlarged", 3), (survey, "explanatory", 0.5)]:
        child = shot.add_spacecraft("a", asset, replace=True, mode=mode, display_scale=factor)
        assert shot.anchor("a") == anchor and child.parent == anchor and first.hide_render
        mount = shot.attachment("a", "sensor")
        assert mount.parent == anchor and shot.verify() == baseline
        for frame in clock.frames:
            shot.seek_frame(frame.index)
            target = Vector((0, 1, 0))
            nose = (child.matrix_world.to_3x3() @ Vector(asset.manifest["nose_mesh"])).normalized()
            assert (nose - target).length < 1e-6
            assert (child.matrix_world @ Vector(asset.manifest["pivot"])).length < 1e-6
            assert (mount.matrix_world.translation - 0.8 * target).length < 1e-6
            assert (mount.matrix_world.to_3x3() @ Vector((0, 0, -1)) - target).length < 1e-6
            assert (
                shot.anchor("b").matrix_world.translation - anchor.matrix_world.translation
            ).length == clock.evidence.at(frame.sample_index).range_m
        if mode != "true_distance":
            rejected(lambda: shot.asset_report(calibrated=True), "Illustrative")
            assert str(f"{factor:g}x") in shot._label.data.body
    assert bpy.data.objects.get("Edited mesh") == first
    assert json.loads(first["oel_display"])["registration_sha256"] == panel.digest
    axes = shot.add_axes("a", length_m=2)
    assert axes.parent == anchor and len(axes.data.materials) == 3
    shot.add_marker("a", replace=True, mode="enlarged", display_scale=4)
    assert "marker scale 4x" in shot._label.data.body
    shot.add_marker("a", replace=True)
    assert shot._label.hide_render and shot.verify() == baseline
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shot = oel.Scene(oel.load(root / "unpointed"))
    rejected(lambda: shot.add_spacecraft("a", panel), "attitude")
    assert not shot.collection.objects
    shot.add_marker("a")
    rejected(lambda: shot.add_axes("a"), "attitude")
    shot.add_spacecraft("a", panel, mode="explanatory", replace=True)
    shot.add_camera()
    assert "illustrative pose" in shot._label.data.body
    assert not shot._mounts["a"]
    rejected(lambda: shot.asset_report(calibrated=True), "Illustrative")
    (root / "passed").write_text("ok")


if __name__ == "__main__":
    main()
