"""Local Blender authoring resources must work without a Blender installation."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from jsonschema import Draft202012Validator

from sim.rendering import blender
from sim.rendering.blender import __main__ as cli
from sim.tests.test_review_scene import run as run


def invoke(capsys, *args, ok=True):
    assert cli.main([str(a) for a in args]) == int(not ok)
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is ok
    return data


def test_doctor_and_resources(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "discover", lambda path: None)
    monkeypatch.setattr(cli, "probe", lambda **kwargs: pytest.fail("Discovery launched Blender"))
    doctor = invoke(capsys, "doctor")
    assert doctor["worker"] and doctor["blender"] is None and not doctor["arbitrary_script_runner"]
    kit = tmp_path / "sample kit"
    files = invoke(capsys, "example", kit)["sha256"]
    assert files["oel_blender.zip"] == doctor["library_sha256"]
    for name, pin in files.items():
        assert hashlib.sha256((kit / name).read_bytes()).hexdigest() == pin
    with ZipFile(kit / "oel_blender.zip") as archive:
        assert "oel_blender/capture.py" in archive.namelist()
    assert (kit / "rendezvous.yaml").read_bytes() == (Path(__file__).resolve().parents[2] / cli.STUDY).read_bytes()
    for name in ("wide.py", "chase.py", "studio.py"):
        compile((kit / name).read_bytes(), name, "exec")
    assert invoke(capsys, "example", kit, ok=False)["code"] == "FileExistsError"


def test_read_only_preview_stale_selection_and_verify(run, tmp_path, capsys):
    db = run / "review/run.sqlite"
    original = db.read_bytes()
    assert set(invoke(capsys, "inspect", run)["objects"]) == {"a", "b"}
    args = ("--objects", "a", "b")
    summary = invoke(capsys, "inspect", run, *args)
    assert summary["samples"] == 3 and summary["minimum_sampled_range"]["metres"] == pytest.approx(1000)
    assert "attitude" in summary["limitations"][-1]
    assert db.read_bytes() == original and not (run / "scene").exists()
    pin = ("--expected-sha256", summary["manifest_sha256"])
    path = tmp_path / "scene"
    assert invoke(capsys, "export", run, path, *args, "--window", 0, 2, *pin, ok=False)["code"] == "stale_selection"
    assert not path.exists()
    assert invoke(capsys, "export", run, path, *args, *pin) == summary == invoke(capsys, "verify", path, *pin)
    assert db.read_bytes() == original
    (path / "samples.json").write_bytes(b"{}")
    invoke(capsys, "verify", path, *pin, ok=False)


def test_structural_contracts():
    schemas = blender.record_schemas()
    for spec in schemas.values():
        Draft202012Validator.check_schema(spec)
    asset = blender.builtin_asset("panel_bus").manifest
    validator = Draft202012Validator(schemas["asset.json"])
    validator.validate(asset)
    for changes in (dict(units="km"), dict(credit=" "), dict(pivot=[1, 2]), dict(sha256="unknown"), dict(extra=1)):
        assert not validator.is_valid(dict(asset, **changes))
    for name in ("shot", "capture", "plate", "frames", "quality", "composition", "overlay", "hashes"):
        assert not Draft202012Validator(schemas[name + ".json"]).is_valid({})
