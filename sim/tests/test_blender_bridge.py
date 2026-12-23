"""B2 contract and process tests run in ordinary Python, with no Blender installation."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from sim.rendering import blender
from sim.rendering.blender import host, process
from sim.review import scene
from sim.review.scene import portable
from sim.tests.test_review_scene import canonical
from sim.tests.test_review_scene import run as run


@pytest.fixture
def evidence(run, tmp_path):
    selected = scene.open_run(run).select(objects=("a", "b"), include_relative=True)
    path = tmp_path / "source"
    digest = selected.export(path)
    return path, digest, selected


def test_packaged_reader_without_site_packages(evidence, tmp_path):
    path, digest, _ = evidence
    archive = blender.build_library(tmp_path / "first.zip")
    assert archive.read_bytes() == blender.build_library(tmp_path / "second.zip").read_bytes()
    with pytest.raises(FileExistsError):
        blender.build_library(archive)
    script = """
import sys
sys.path.insert(0,sys.argv[1])
import oel_blender as oel
selection=oel.load(sys.argv[2],expected_sha256=sys.argv[3])
assert selection.verified_digest()==sys.argv[3]
assert selection.at(selection.event('e').sample_index).time_s==2
assert selection.minimum_sampled_range().range_m==1000
assert not {'sim','bpy','jsonschema','numpy'} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(archive), str(path), digest],
        cwd=tmp_path,
        timeout=15,
        check=True,
    )


def test_reader_parity_and_selection_guard(evidence):
    path, digest, selected = evidence
    recovered = portable.load(path, expected_sha256=digest)
    assert recovered == selected == scene.load_bundle(path, expected_sha256=digest)
    assert recovered.verified_digest() == scene.load_bundle(path).verified_digest() == digest
    with pytest.raises(ValueError, match="changed"):
        replace(recovered, events=()).verified_digest()
    with pytest.raises(ValueError, match="digest"):
        portable.load(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="original"):
        recovered.export(path / "other")


@pytest.mark.parametrize(
    "problem",
    ["code", "version", "digest", "size", "axes", "epoch", "unordered", "bool", "future", "quaternion", "numeric"],
)
def test_portable_and_host_reject_invalid_evidence(evidence, problem):
    path, _, _ = evidence
    manifest = path / "manifest.json"
    payload = path / "samples.json"
    m = json.loads(manifest.read_bytes())
    table = json.loads(payload.read_bytes())
    if problem == "code":
        m["script"] = "pass"
    elif problem == "version":
        m["version"] = "oel.scene.evidence.v2"
    elif problem == "size":
        m["selection"]["sample_count"] = 10001
    elif problem == "axes":
        m["basis"]["axes"] = "TEME"
    elif problem == "epoch":
        table["samples"][0]["time_s"] = -1
    elif problem == "unordered":
        table["samples"].reverse()
    elif problem == "bool":
        table["samples"][1]["states"][0]["velocity_km_s"][1] = True
    elif problem == "future":
        m["required_features"].append("unknown")
    elif problem == "quaternion":
        table["samples"][0]["states"][0]["q_bn"] = [1, 0, 0, 0]
    elif problem == "numeric":
        table["samples"][1]["time_s"] = float("inf")
    payload.write_bytes(canonical(table))
    m["samples_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    m.pop("content_sha256")
    m["content_sha256"] = hashlib.sha256(canonical(m)).hexdigest()
    manifest.write_bytes(canonical(m))
    if problem == "digest":
        payload.write_bytes(b"{}")
    for read in (scene.load_bundle, portable.load):
        with pytest.raises(ValueError):
            read(path)


def test_digest_checked_before_launch(monkeypatch, tmp_path, evidence):
    path, _, _ = evidence
    monkeypatch.setattr(host, "invoke", lambda *args: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="digest"):
        blender.check(path, tmp_path / "out", expected_sha256="0" * 64, sample_index=1, executable=sys.executable)
    assert not (tmp_path / "out").exists()


def test_missing_executable(tmp_path):
    result = blender.probe(tmp_path / "missing")
    assert result["reason"] == "missing_executable"
    assert not any(result[k] for k in ("installed", "compatible", "device_available", "smoke_tested", "qualified"))


def runtime():
    return dict(
        version=list(blender.SUPPORTED_VERSION),
        build=blender.SUPPORTED_BUILD,
        background=True,
        engines=["CYCLES"],
        gpu_devices=[],
        gltf=True,
        ffmpeg=True,
        python=[3, 11, 0],
    )


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("incompatible", "incompatible_build"),
        ("build", "incompatible_build"),
        ("importer", "missing_importer"),
        ("gpu", "gpu_unavailable"),
        ("engine", "no_cycles"),
        ("blank", "invalid_image"),
        ("missing", "missing_image"),
        ("pose", "precision"),
        ("changed", "identity"),
        ("malformed", "invalid_response"),
        ("success", None),
    ],
)
def test_managed_contract(monkeypatch, tmp_path, evidence, failure, expected):
    path, digest, selected = evidence
    output = tmp_path / "checked"
    calls = []

    def fake(exe, mode, root, deadline, cancel):
        calls.append(mode)
        caps = runtime()
        if mode == "probe":
            if failure == "incompatible":
                caps["version"] = [3, 0, 0]
            if failure == "build":
                caps["build"] = "other"
            if failure == "engine":
                caps["engines"] = []
            if failure == "importer":
                caps["gltf"] = False
            if failure == "malformed":
                del caps["build"]
            return caps, {}
        assert portable.load(root / "input", expected_sha256=digest) == selected
        assert set(json.loads((root / "request.json").read_bytes())) == {"sha256", "sample_index"}
        assert not (root / "input" / "unrelated.py").exists()
        result = dict(
            caps,
            sha256=digest,
            sample_index=1,
            time_s=2,
            device="CPU",
            camera_matrix=[[int(i == j) for j in range(4)] for i in range(4)],
            positions_m={"a": [0, 0, 0], "b": [0, 2000, 0]},
        )
        if failure == "pose":
            result["positions_m"]["a"][0] = 2
        if failure == "changed":
            result["sample_index"] = 0
        if failure != "missing":
            im = Image.new("RGB", (640, 360))
            if failure != "blank":
                im.paste("white", (30, 20, 60, 70))
            im.save(root / "markers.png")
            result["image_sha256"] = hashlib.sha256((root / "markers.png").read_bytes()).hexdigest()
        return result, {"exit_code": 0}

    monkeypatch.setattr(host, "invoke", fake)
    (path / "unrelated.py").write_text("raise AssertionError()")
    kwargs = dict(
        executable=sys.executable,
        expected_sha256=digest,
        sample_index=1,
        device="GPU",
        require_gltf=True,
        allow_cpu_fallback=failure != "gpu",
    )
    if expected:
        with pytest.raises(blender.BlenderError) as exc:
            blender.check(path, output, **kwargs)
        assert exc.value.code == expected
        assert not output.exists()
    else:
        result = blender.check(path, output, **kwargs)
        assert result["smoke_tested"] and not result["qualified"] and result["fallback"]
        assert calls == ["probe", "check"]
        assert set(p.name for p in output.iterdir()) == {"markers.png", "check.json"}


@pytest.mark.parametrize("reason", ["cancelled", "timeout", "budget", "missing_response", "worker_exit"])
def test_owned_subprocess(monkeypatch, tmp_path, reason):
    original = subprocess.Popen
    children = []
    cancel = threading.Event()
    monkeypatch.setenv("PYTHONPATH", "not inherited")
    marker = tmp_path / "start"

    def spawn(args, **kwargs):
        assert "--disable-autoexec" in args and "--factory-startup" in args
        assert not kwargs["shell"] and "PYTHONPATH" not in kwargs["env"]
        code = "import time; print('started',flush=True); time.sleep(20)"
        if reason == "missing_response":
            code = "pass"
        if reason == "worker_exit":
            code = "print('x'*100000); raise SystemExit(8)"
        child = original([sys.executable, "-I", "-S", "-c", code], **kwargs)
        children.append(child)
        if reason == "cancelled":
            cancel.set()
        return child

    monkeypatch.setattr(process.subprocess, "Popen", spawn)
    if reason == "budget":
        monkeypatch.setattr(process, "MAX_SCRATCH", 1)
        marker.write_text("large")
    with pytest.raises(blender.BlenderError) as exc:
        process.invoke(
            Path(sys.executable), "probe", tmp_path, time.monotonic() + (0.2 if reason == "timeout" else 5), cancel
        )
    assert exc.value.code == reason
    assert len(children) == 1 and children[0].poll() is not None
    assert len(exc.value.log) <= process.MAX_LOG
    if reason == "worker_exit":
        assert exc.value.exit_code == 8


def test_native_opt_in(evidence, tmp_path):
    executable = os.environ.get("OEL_TEST_BLENDER")
    if not executable:
        pytest.skip("Set OEL_TEST_BLENDER to an explicitly trusted Blender executable")
    path, digest, _ = evidence
    result = blender.check(path, tmp_path / "native", expected_sha256=digest, sample_index=1, executable=executable)
    assert result["smoke_tested"] and result["max_position_error_m"] < 0.001
    assert result["process"]["progress"] == ["verified", "evaluated", "rendered"]
