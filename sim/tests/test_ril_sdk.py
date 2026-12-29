"""OEL SDK fixture, launch paths, authority and dated pilot results."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from examples.ril import docking_sdk as sdk
from sim import ril
from sim.ril.recording import DOCKING
from sim.utils.quaternion import quaternion_to_dcm_bn


def test_profile_schema_and_axes():
    schema = json.loads(sdk.ASSETS.joinpath("profile.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validate = jsonschema.Draft202012Validator(schema).validate
    frames = list(map(json.loads, sdk.ASSETS.joinpath("golden.jsonl").read_text().splitlines()))
    assert len(frames) == 161
    for i, frame in enumerate(frames):
        validate(frame)
        assert frame["tick"] == str(i) and frame["time_ns"] == str(i * 50_000_000)
        assert len(sdk._line(frame)) <= sdk.LIMIT + 1
        if i:
            control = sdk.action(i)
            validate(sdk.request(i, control))
            assert frame["command"] == (str(i) if control != "coast" else "")
    assert [e for f in frames for e in f["events"]] == ["1/first_contact", "2/soft_capture", "3/hard_mate"]
    axes = json.loads(sdk.ASSETS.joinpath("axes.json").read_text())
    validate(axes)
    assert int(axes["tick"]) > 2**53 and int(axes["time_ns"]) == 2**64 - 1
    assert np.allclose(quaternion_to_dcm_bn(np.array(axes["bn"])).T[:, 0], [0, 1, 0])
    for invalid in (dict(tick=12), dict(v="next"), dict(secret=0), dict(bn=[1, 0, 0])):
        with pytest.raises(jsonschema.ValidationError):
            validate(axes | invalid)


@pytest.mark.parametrize(
    "worker", [False, pytest.param(True, marks=pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker"))]
)
def test_both_launch_paths(worker, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = sdk.conform(worker)
    assert result["phase"] == "mated" and result["frames"] == 161
    assert result["role"] == "instructor"


@pytest.mark.parametrize("gap", [False, True])
def test_pilot_renewal_must_cover_the_hard_mate_dwell(tmp_path, monkeypatch, gap):
    monkeypatch.chdir(tmp_path)
    with sdk.Docking() as game:
        for tick in range(1, 121):
            action = "coast" if gap and tick == 109 else sdk.action(tick)
            frame = game.advance(sdk.request(tick, action))
            if tick == 110:
                assert frame["phase"] == ("captured" if gap else "mated")
            if gap and 109 <= tick < 112:
                assert frame["phase"] == "captured"
        assert frame["phase"] == "mated"


def test_record_attach_and_reset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    grant = ril.ViewGrant("recorder", ("target", "chaser"), DOCKING)
    root = Path("outputs/profile")
    with sdk.Docking() as game:
        session = game.diagnostics["session"]
        with ril.Recorder(game.attempt.host, root, grant, reproduce=True) as recorder:
            for i in range(1, 161):
                game.advance(sdk.request(i, sdk.action(i)))
            pin = recorder.finish()
        assert game.reset()["tick"] == "0"
        assert game.diagnostics["session"] != session
        with pytest.raises(ril.Error):
            game.advance(sdk.request(2, "left"))
        assert game.frame["tick"] == "0"
    rec = ril.Recording(root, pin)
    replay = rec.seek(rec.manifest["run_id"], 84)["baseline"]
    assert replay["phase"] == "captured"
    assert replay["commands"][-1]["status"] == "released_to_stack"
    assert [e["event"] for e in replay["events"]] == ["first_contact", "soft_capture"]


def test_private_pipe_rejects_before_stepping(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    valid = sdk._line(sdk.request(1, "left"))
    with sdk.Docking() as game:
        for data in (
            valid[:-1],
            b"x" * 2050,
            valid.replace(b"{", b'{"tick":"1",'),
            sdk._line(sdk.request(1, "reset")),
            sdk._line(sdk.request(1, "left") | dict(path="/")),
            sdk._line(sdk.request(2, "coast")),
        ):
            output = io.BytesIO()
            sdk.serve(game, io.BytesIO(data), output)
            initial, error = map(json.loads, output.getvalue().splitlines())
            assert initial["tick"] == "0" and error == dict(v=sdk.VERSION, error="rejected")
            assert game.frame["tick"] == "0"


def test_pipe_launch_and_early_eof(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "examples.ril.docking_sdk", "pipe"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(sdk.__file__).resolve().parents[2])},
        input=sdk._line(sdk.request(1, "right")),
        capture_output=True,
        timeout=30,
        check=True,
    )
    start, frame = map(json.loads, proc.stdout.splitlines())
    assert start["tick"] == "0" and frame["receipt"] == "released_to_stack" and frame["command"] == "1"
    assert not list(tmp_path.iterdir())


def test_instructor_receipts_hidden():
    frame = json.loads(sdk.ASSETS.joinpath("golden.jsonl").read_text().splitlines()[84])
    with sdk.Instructor(frame) as monitor:
        packet = json.loads(monitor._read())
        assert packet == dict(frame, command="", receipt="")
        assert monitor._key.encode() not in monitor._page
        assert b"/*SDK*/" not in monitor._page and b"export function observe" in monitor._page
