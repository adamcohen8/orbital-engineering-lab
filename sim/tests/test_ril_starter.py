"""Portable RIL source kits, real worker samples and editor evidence requirements."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from examples.ril import docking_sdk as sdk
from examples.ril import pilot, starter


def test_inventory(capsys):
    starter.main(["list"])
    data = json.loads(capsys.readouterr().out)
    assert data["trace_sha256"] == hashlib.sha256(sdk.ASSETS.joinpath("golden.jsonl").read_bytes()).hexdigest()
    assert data["kits"] == ["godot", "unity", "unreal", "web"]
    assert data["paths"]["web"] == ["read_only_loopback"]


@pytest.mark.parametrize("kind", sorted(starter.KITS))
def test_fresh_kit(tmp_path, kind):
    path = starter.create(kind, tmp_path / "New project Δ")
    for destination in starter.KITS[kind].values():
        assert (path / destination).stat().st_size
    if kind == "unity":
        assert (path / "Assets/Editor/OelEditorCheck.cs").exists()
        assert "com.unity.modules.jsonserialize" in json.loads((path / "Packages/manifest.json").read_text())["dependencies"]
    elif kind == "unreal":
        base = path / "Source/RilProbe"
        assert (base / "Private/unreal/../cpp/reference.hpp").exists()
        assert "bEnableExceptions = true" in (base / "RilProbe.Build.cs").read_text()
    elif kind == "web":
        assert b"/*SDK*/" not in (path / "index.html").read_bytes()
    if kind != "web":
        assert (path / "Fixtures/golden.jsonl").read_bytes() == sdk.ASSETS.joinpath("golden.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        starter.create(kind, path)


def test_unreal_cold_start_keeps_a_bounded_editor_check(tmp_path, monkeypatch):
    target = tmp_path / "cold starter"
    executable = Path(sys.executable)
    timeouts = []

    def launch(cmd, **kwargs):
        assert kwargs["check"]
        timeouts.append(kwargs["timeout"])
        if "-WaitMutex" not in cmd:
            assert "-ExecCmds=Automation RunTests OEL.RIL.Docking" in cmd
            assert "-abslog=" + str(target / "editor.log") in cmd
            (target / "editor.log").write_text("OEL_UNREAL_PASS 161")

    monkeypatch.setattr(starter.sys, "platform", "darwin")
    monkeypatch.setattr(starter.subprocess, "run", launch)
    result = starter.check("unreal", target, executable, executable, executable)
    assert result["frames"] == 161
    assert timeouts == [1800, 1800]


def test_editor_exit_without_evidence_fails(tmp_path, monkeypatch):
    def success(cmd, **kwargs):
        assert kwargs["check"] and kwargs["timeout"] == 600
        assert cmd[cmd.index("-executeMethod") + 1] == "OelEditorCheck.Run"
        assert "-quit" not in cmd
        Path(cmd[-1]).write_text("Project opened")
    monkeypatch.setattr(starter.subprocess, "run", success)
    with pytest.raises(RuntimeError, match="completion marker"):
        starter.check("unity", tmp_path / "kit", Path(sys.executable), Path(sys.executable))


@pytest.mark.parametrize("args", [["--headless", "--script", "coast"], ["--profile", "60"], ["--menu"]])
def test_instructor_requires_live_cockpit(args):
    with pytest.raises(SystemExit) as exc:
        pilot.main(["--instructor", *args])
    assert exc.value.code == 2


def test_shared_cockpit_projection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with sdk.Docking() as dock:
        for tick in range(161):
            start = len(dock.attempt.events)
            frame = dock.advance(sdk.request(tick, sdk.action(tick))) if tick else dock.frame
            assert sdk.project(dock.attempt, start) == dict(frame, command="", receipt="")
