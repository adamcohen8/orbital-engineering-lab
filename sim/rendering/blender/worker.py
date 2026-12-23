"""Fixed Blender entry point. The host supplies only a staging directory and a checked operation."""

import hashlib
import json
import sys
from pathlib import Path


def capabilities(bpy):
    prefs = bpy.context.preferences.addons.get("cycles")
    engines = set(bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys())
    gpu = []
    if prefs is not None and bpy.app.build_options.cycles:
        engines.add("CYCLES")
        prefs.preferences.refresh_devices()
        gpu = sorted({device.type for device in prefs.preferences.devices if device.type != "CPU"})
    return dict(
        version=list(bpy.app.version),
        build=bpy.app.build_hash.decode(),
        background=bpy.app.background,
        engines=sorted(engines),
        gpu_devices=gpu,
        ffmpeg=bool(bpy.app.build_options.codec_ffmpeg),
        gltf=hasattr(bpy.ops.import_scene, "gltf"),
        python=list(sys.version_info[:3]),
    )


def main():
    import bpy

    mode, folder = sys.argv[sys.argv.index("--") + 1 :]
    root = Path(folder)
    if mode not in ("probe", "check") or not bpy.app.background:
        raise ValueError("Expected a managed background operation")
    result = capabilities(bpy)
    if mode == "check":
        sys.path.insert(0, str(root / "oel_blender.zip"))
        import oel_blender as oel

        request = json.loads((root / "request.json").read_bytes())
        if set(request) != {"sha256", "sample_index"}:
            raise ValueError("Unexpected request")
        evidence = oel.load(root / "input", expected_sha256=request["sha256"])
        print("OEL_PROGRESS verified", flush=True)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        shot = oel.Scene(evidence, sample_index=request["sample_index"])
        sample = evidence.at(request["sample_index"])
        extent = max(
            1.0,
            max(
                sum(((x - y) * 1000) ** 2 for x, y in zip(state.position_km, sample.states[0].position_km)) ** 0.5
                for state in sample.states
            ),
        )
        for i, oid in enumerate(evidence.objects):
            shot.add_marker(oid, radius_m=0.037 * extent, color=(0.04, 0.76, 1) if i == 0 else (1, 0.32, 0.03))
        scene = bpy.context.scene
        scene.camera = shot.add_camera()
        scene.world = bpy.data.worlds.new("OEL | Background")
        scene.world.color = (0.006, 0.012, 0.024)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 4
        scene.cycles.max_bounces = 1
        scene.cycles.use_denoising = False
        scene.render.resolution_x, scene.render.resolution_y = 640, 360
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        result.update(
            sha256=shot.digest,
            sample_index=sample.sample_index,
            time_s=sample.time_s,
            positions_m=shot.evaluated_positions(),
            camera_matrix=[list(row) for row in scene.camera.matrix_world],
            device=scene.cycles.device,
        )
        print("OEL_PROGRESS evaluated", flush=True)
        scene.render.filepath = str(root / "markers.png")
        bpy.ops.render.render(write_still=True)
        result["image_sha256"] = hashlib.sha256((root / "markers.png").read_bytes()).hexdigest()
        print("OEL_PROGRESS rendered", flush=True)
    (root / "response.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
