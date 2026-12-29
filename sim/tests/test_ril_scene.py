"""Compare the SDK bridge with direct OEL stepping and the independent docking fixture."""

import io
import json
import os
import subprocess
import sys

import jsonschema
import numpy as np
import pytest

from examples.ril import docking_sdk as dock
from examples.ril import scene, starter
from examples.ril.launcher import ROOT
from sim import ril
from sim.api import SimulationConfig
from sim.ril.contracts import MAX_BYTES
from sim.ril.transports.framing import encode

CONTACT = ROOT / "public_ril_contact.yaml"
PILOT = ROOT / "public_docking_pilot.yaml"
BUS = ril.Grant("instructor", ("bus",), velocity=True)
PAIR = ril.Grant("instructor", ("target", "chaser"), docking=True)
ACTIONS = {k: v for k, v in dock.ACTIONS.items() if v}
SCHEMA = json.loads(dock.ASSETS.joinpath("scene.schema.json").read_text())
validate = jsonschema.Draft202012Validator(SCHEMA).validate


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_non_docking_matches_direct_session():
    with ril.Runtime.open(SimulationConfig.from_yaml(CONTACT), seed=123) as direct, scene.Scene(
        SimulationConfig.from_yaml(CONTACT), BUS
    ) as game:
        for tick in range(91):
            snapshot = direct.step() if tick else direct.session.current_snapshot()
            frame = game.advance(scene.request(game.frame)) if tick else game.frame
            validate(frame)
            assert frame["tick"] == str(tick) and frame["time_s"] == snapshot.time_s
            assert not frame["actions"] and not frame["events"] and not frame["phase"]
            body, = frame["objects"]
            assert body["id"] == "bus" and frame["origin"] == ""
            truth = snapshot.truth["bus"]
            np.testing.assert_array_equal(body["m"], truth[:3] * 1000)
            np.testing.assert_array_equal(body["mps"], truth[3:6] * 1000)
            np.testing.assert_array_equal(body["bn"], truth[6:10])
        assert direct.done and frame["status"] == "completed"
        with pytest.raises(ril.Error, match="run_ended"):
            game.advance(scene.request(frame))


def test_granted_flight_matches_docking_v1():
    with scene.Scene(SimulationConfig.from_yaml(PILOT), PAIR, origin="target", pilot="chaser", actions=ACTIONS) as game:
        for tick, raw in enumerate(dock.ASSETS.joinpath("golden.jsonl").read_text().splitlines()):
            key = dock.action(tick)
            packet = scene.request(game.frame, key if key in ACTIONS else "")
            validate(packet)
            frame = game.advance(packet) if tick else game.frame
            validate(frame)
            origin, chaser = frame["objects"]
            assert origin["m"] == [0, 0, 0] and origin["mps"] == chaser["mps"] == []
            expected = json.loads(raw)
            for field in ("origin", "tick", "phase", "events", "command", "receipt"):
                assert frame[field] == expected[field]
            for field in ("m", "bn"):
                np.testing.assert_allclose(chaser[field], expected[field], atol=1e-8, rtol=0)
        assert game.host.done


def test_filtering_authority_and_fail_closed():
    with scene.Scene(SimulationConfig.from_yaml(PILOT), ril.Grant("instructor", ("target",))) as game:
        base = game.frame
        assert [p["id"] for p in base["objects"]] == ["target"]
        assert not base["vehicle"] and not base["phase"] and not base["objects"][0]["mps"]
        packet = scene.request(base)
        for change in (dict(action="arm"), dict(path="/"), dict(tick="2"), dict(tick=1), dict(v=dock.VERSION),
                       dict(session="stale"), dict(generation="0"), dict(action=None)):
            with pytest.raises(ril.Error):
                game.advance(packet | change)
        for line in (b"{}", b"x" * (MAX_BYTES+1) + b"\n", b'{"v":1,"v":2}\n', encode(packet | {"action": "x"})[4:] + b"\n"):
            out = io.BytesIO()
            scene.serve(game, io.BytesIO(line + encode(packet)[4:] + b"\n"), out)
            baseline, error = map(json.loads, out.getvalue().splitlines())
            assert baseline == base and error == {"v": scene.VERSION, "error": "rejected"}
        assert game.advance(packet)["tick"] == "1"
        with pytest.raises(ril.Error):
            game.advance(packet)


def test_denied_origin_and_incompatible_pilot():
    cfg = SimulationConfig.from_yaml(CONTACT)
    with pytest.raises(ril.Error, match="invalid_scene_grant"):
        scene.Scene(cfg, BUS, origin="other")
    with pytest.raises(ril.Error, match="manual_probe_required"):
        scene.Scene(cfg, BUS, pilot="bus", actions={"pulse": {"x": .5}})


@pytest.mark.parametrize("script", [True] if os.name == "nt" else [False, True])
def test_generated_worker_pins_source_and_early_eof(tmp_path, script):
    path = tmp_path / "bus Δ & '1'.yaml"
    path.write_bytes(CONTACT.read_bytes())
    launcher = tmp_path / ("trusted Δ worker.py" if script else "trusted worker")
    cmd = [sys.executable, "-I", "-B", launcher] if script else [launcher]
    args = ["--config", str(path), "--objects", "bus", "--write-worker", str(launcher)]
    scene.main(args)
    with pytest.raises(FileExistsError):
        scene.main(args)
    first = subprocess.run(cmd, input=b"", capture_output=True, check=True, timeout=30)
    assert json.loads(first.stdout)["tick"] == "0"
    path.write_bytes(b"# changed\n" + CONTACT.read_bytes())
    stale = subprocess.run(cmd, input=b"", capture_output=True, timeout=30)
    assert stale.returncode and not stale.stdout and b"Scenario changed" in stale.stderr


def test_source_kits(tmp_path):
    for kind, client in (("unity", "SceneClient.cs"), ("unreal", "OelScene.h"), ("godot", "SceneClient.gd")):
        root = starter.create(kind, tmp_path / kind)
        assert list(root.rglob(client))
        assert (root / "Fixtures/scene.schema.json").is_file()
    assert starter.catalog()["scene"]["version"] == scene.VERSION


def test_custom_action_and_bad_bindings():
    cfg = SimulationConfig.from_yaml(PILOT)
    with scene.Scene(cfg, PAIR, pilot="chaser", actions={"trim": {"x": -.25}}) as game:
        assert game.frame["actions"] == ["trim"]
        with pytest.raises(ril.Error, match="control_denied"):
            game.advance(scene.request(game.frame, "left"))
        frame = game.advance(scene.request(game.frame, "trim"))
        assert frame["command"] == "1" and frame["receipt"] == "released_to_stack"
    for invalid in ({"x": 1.5}, {"arm_capture": True, "hard_mate": True}, {"rotation": True}):
        with pytest.raises(ril.Error):
            scene.Scene(cfg, PAIR, pilot="chaser", actions={"bad": invalid})
