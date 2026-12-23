"""The rigid spacecraft asset contract works independently of a Blender installation."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from sim.rendering import blender
from sim.rendering.blender import glb
from sim.review import scene
from sim.review.scene.codec import _encode
from sim.tests.test_blender_playback import impulse
from sim.tests.test_review_scene import run as run


@pytest.fixture(scope="module")
def panel():
    return blender.builtin_asset("panel_bus")


def test_local_registration_and_portable_zip(panel, tmp_path):
    manifest = tmp_path / "panel.json"
    model = tmp_path / "panel.glb"
    manifest.write_bytes(panel.manifest_bytes)
    model.write_bytes(panel.glb_bytes)
    assert blender.register_asset(manifest, model, expected_sha256=panel.digest) == panel
    with pytest.raises(ValueError, match="manifest digest"):
        blender.register_asset(manifest, model, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="regular local"):
        blender.register_asset(manifest, tmp_path / "missing.glb")
    with pytest.raises(ValueError, match="digest"):
        blender.register_asset(manifest, panel.glb_bytes + b"x")
    with pytest.raises(ValueError, match="Oversize"):
        blender.register_asset(b" " * 65537, model)
    archive = blender.build_library(tmp_path / "oel_blender.zip")
    code = """
import sys
sys.path.insert(0,sys.argv[1])
import oel_blender as oel
assert oel.builtin_asset("panel_bus")==oel.register_asset("panel.json","panel.glb",expected_sha256=sys.argv[2])
assert not {"bpy","sim","numpy","jsonschema"} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(archive), panel.digest], cwd=tmp_path, timeout=20, check=True
    )
    assert manifest.read_bytes() == panel.manifest_bytes and model.read_bytes() == panel.glb_bytes


@pytest.mark.parametrize("name", ["panel_bus", "survey_bus"])
def test_model_nose_matches_front_surface(name):
    asset = blender.builtin_asset(name)
    mesh, unit = asset.validated_mesh()
    m = asset.manifest
    pivot = m["pivot"]
    nose = m["nose_mesh"]
    assert tuple(sum(a * b for a, b in zip(row, nose)) for row in m["body_from_mesh"]) == (1, 0, 0)
    assert m["attachments"]["sensor"] == dict(position_body_m=[0.8, 0, 0], axis_body=[1, 0, 0])
    offsets = [sum((v - p) * a for v, p, a in zip(q, pivot, nose)) * unit for q in mesh.points]
    assert max(offsets) == pytest.approx(0.8, abs=1e-6)
    assert len(mesh.triangles) > 100 and len(mesh.materials) == 5
    m["pivot"][0] += 8
    assert m != asset.manifest


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("body_from_mesh", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
        ("body_from_mesh", [[1, 0, 0], [1, 0, 0], [0, 0, 1]]),
        ("dimensions_m", [1, 2, 3]),
        ("pivot", [True, 0, 0]),
        ("units", "km"),
        ("rights", " "),
        ("nose_mesh", [0, 2, 0]),
        ("attachments", {"port": {"axis_body": [0, 0, 0], "position_body_m": [0, 0, 0]}}),
        ("script", "pass"),
        ("materials", ["compressed"]),
        ("revision", ""),
        ("id", "../model"),
    ],
)
def test_invalid_manifest_fails(panel, key, value):
    with pytest.raises(ValueError):
        blender.register_asset(dict(panel.manifest, **{key: value}), panel.glb_bytes)


def test_units_and_hash(panel):
    m = panel.manifest
    m.update(units="cm", dimensions_m=[v * 0.01 for v in m["dimensions_m"]])
    asset = blender.register_asset(m, panel.glb_bytes)
    assert asset.validated_mesh()[1] == 0.01 and asset.digest != panel.digest
    assert asset.manifest["attachments"] == panel.manifest["attachments"]


def pack(header, data):
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, len(text) + len(data) + 28, len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(data), b"BIN\x00")
        + data
    )


@pytest.mark.parametrize(
    "problem",
    [
        "uri",
        "image",
        "compressed",
        "transform",
        "accessor",
        "normal",
        "winding",
        "bounds",
        "degenerate",
        "index",
        "length",
        "version",
        "stride",
        "material",
        "nonfinite",
    ],
)
def test_refuse_unsupported_glb_even_if_rehashed(panel, problem):
    doc, raw = glb._chunks(panel.glb_bytes)
    data = bytearray(raw)
    if problem == "uri":
        doc["buffers"][0]["uri"] = "../other.bin"
    elif problem == "image":
        doc["images"] = [{"uri": "https://example.invalid/image.png"}]
    elif problem == "compressed":
        doc["meshes"][0]["primitives"][0]["extensions"] = {"KHR_draco_mesh_compression": {}}
    elif problem == "transform":
        doc["nodes"][0]["scale"] = [2, 1, 1]
    elif problem == "accessor":
        doc["accessors"][0]["count"] = 1000000000
    elif problem == "normal":
        struct.pack_into("<3f", data, doc["bufferViews"][1]["byteOffset"], 0, 0, 0)
    elif problem == "winding":
        struct.pack_into("<3H", data, doc["bufferViews"][2]["byteOffset"], 2, 1, 0)
    elif problem == "bounds":
        doc["accessors"][0]["min"][0] += 1
    elif problem in ("degenerate", "index"):
        struct.pack_into("<H", data, doc["bufferViews"][2]["byteOffset"], 1 if problem == "degenerate" else 65535)
    elif problem == "length":
        doc["buffers"][0]["byteLength"] -= 10
    elif problem == "version":
        doc["asset"]["version"] = "3.0"
    elif problem == "stride":
        doc["bufferViews"][0]["byteStride"] = 12
    elif problem == "material":
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    elif problem == "nonfinite":
        struct.pack_into("<f", data, 0, float("nan"))
    binary = pack(doc, data)
    with pytest.raises(ValueError):
        blender.register_asset(dict(panel.manifest, sha256=hashlib.sha256(binary).hexdigest()), binary)


def test_twin_summary_is_detached():
    model = dict(
        schema="oel.spacecraft_twin.v1",
        id="bus",
        version="1",
        mass_kg=42,
        center_of_mass_body_m=[0, 0.1, 0],
        inertia_kg_m2=[[1, 0, 0], [0, 2, 0], [0, 0, 3]],
        geometry={"profile_path": "unread", "cd": 2.1, "cr": 1.5},
        metadata={"dimensions_m": [1, 2, 3], "internal": "unrelated"},
    )
    original = copy.deepcopy(model)
    summary = blender.twin_summary(model)
    assert summary == dict(schema=model["schema"], id="bus", version="1", dimensions_m=(1, 2, 3))
    summary["id"] = "changed"
    assert original == model
    package = dict(
        schema="oel.spacecraft_twin.v0", object_id="demo", version="0.2", geometry={"area_profile_path": "unread"}
    )
    assert blender.twin_summary(package)["dimensions_m"] is None


def test_native_swap(run, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to a trusted Blender executable")
    from sim.rendering.blender.process import _environment

    pair = scene.open_run(run).select(objects=("a", "b"))
    for name, data in [("unpointed", pair), ("axis", impulse(pair))]:
        (tmp_path / name).mkdir()
        for filename, raw in _encode(data).items():
            (tmp_path / name / filename).write_bytes(raw)
    blender.build_library(tmp_path / "oel_blender.zip")
    script = Path(__file__).with_name("blender_asset_case.py").resolve()
    subprocess.run(
        [
            exe,
            "-b",
            "-t",
            "2",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        timeout=60,
        check=True,
    )
    assert (tmp_path / "passed").read_text() == "ok"
