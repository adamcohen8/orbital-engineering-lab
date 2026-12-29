"""Live Blender client, wire permissions and optional Blender main-thread checks."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from sim import ril
from sim.api import SimulationConfig
from sim.rendering.blender import build_library
from sim.ril.transports.polling import PollingClient
from sim.ril.worker import Worker
from sim.tests.test_ril_observer import _LOCAL, _PAIR, _input

_GRANT = ril.Grant("instructor", _PAIR, docking=True, velocity=True)


def _read(view):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        result = view.poll()
        if result is not None:
            return result
        time.sleep(.001)
    pytest.fail("No update")


def test_velocity_requires_explicit_grant_and_request(tmp_path):
    from jsonschema import Draft202012Validator

    schema = Path(__file__).resolve().parents[2] / "docs/ril/update.schema.json"
    with pytest.raises(ril.Error, match="truth_denied"):
        ril.Grant("pilot", velocity=True)
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as host:
        default = host.local_client(ril.Grant("instructor", _PAIR))
        assert default.capabilities["channels"] == ["pose"]
        with pytest.raises(ril.Error, match="channel_denied"):
            default.subscribe(objects=_PAIR, channels=("pose", "velocity"))
        view = host.local_client(_GRANT)
        poses = view.subscribe(objects=_PAIR, channels=("pose",))
        assert all("velocity_eci_km_s" not in obj for obj in poses["objects"])
        sample = view.subscribe(objects=_PAIR, channels=("pose", "velocity"))
        Draft202012Validator(json.loads(schema.read_text())).validate(sample)
        while not host.done:
            host.step()
        truth = host.session.run().truth
        for obj in sample["objects"]:
            assert obj["velocity_eci_km_s"] == truth[obj["id"]][0, 3:6].tolist()


@_LOCAL
def test_interactive_observer_rejoin_and_terminal(tmp_path):
    with Worker(_input(tmp_path), _GRANT, seed=123) as worker:
        view = PollingClient(worker.invitation, _PAIR, docking=True, velocity=True)
        assert _read(view)["tick"] == "0"
        assert view._sock is None
        assert "velocity" in view.capabilities["channels"]
        # Leave no read in flight while deliberately skipping intermediate ticks.
        for _ in range(15):
            worker.step()
        sample = _read(view)
        assert sample["skipped"] == 14
        assert [e["event"] for e in sample["events"]] == ["first_contact", "soft_capture"]
        view.close()
        with pytest.raises(ril.Error, match="client_closed"):
            view.poll()
        late = PollingClient(worker.invitation, _PAIR, docking=True, velocity=True)
        baseline = _read(late)
        assert baseline["objects"] == sample["objects"] and baseline["history_excluded"]
        assert baseline["events"] == []
        # A pending request may observe an intermediate tick after resuming.
        assert late.poll() is None
        while not worker.done:
            worker.step()
        updates = [_read(late)]
        while updates[-1]["status"] == "running":
            updates.append(_read(late))
        assert updates[-1]["status"] == "completed" and updates[-1]["tick"] == "50"
        assert sum(row["skipped"] + 1 for row in updates) == 35
        assert [e["event"] for row in updates for e in row["events"]] == ["hard_mate"]
        late.close()


@pytest.mark.skipif(os.name != "posix", reason="raw Unix socket")
def test_stalled_exchange_times_out_without_waiting(monkeypatch):
    from sim.ril.transports import polling

    now = [1.]
    monkeypatch.setattr(polling, "monotonic", lambda: now[0])
    with tempfile.TemporaryDirectory(dir="/tmp") as root, socket.socket(socket.AF_UNIX) as listener:
        path = str(Path(root) / "socket")
        listener.bind(path)
        listener.listen()
        view = PollingClient(path + "|test", _PAIR)
        assert view.poll() is None
        now[0] += 3
        with pytest.raises(ril.Error, match="observer_timeout"):
            view.poll()
        assert view.closed and view._sock is None


def test_tracking_offset_does_not_rebind_active_camera(monkeypatch):
    from unittest.mock import Mock, PropertyMock

    from sim.rendering.blender.live_rig import LiveRig

    monkeypatch.setitem(sys.modules, "bpy", Mock())
    rig = Mock(closed=False)
    active = PropertyMock(return_value=rig.camera)
    monkeypatch.setattr(type(rig.scene), "camera", active, raising=False)

    for offset in ((4, -2, 1), (5, -2, 1)):
        LiveRig.set_view(rig, "curvilinear", offset=offset)
        assert rig.offset == offset
    assert rig._move_camera.call_count == 2
    assert not any(call.args for call in active.call_args_list)

    # If the user switched cameras, an explicit view selection still takes over.
    active.return_value = object()
    LiveRig.set_view(rig, "chase")
    active.assert_called_with(rig.camera)


def test_live_zip_is_standalone(tmp_path):
    archive = build_library(tmp_path / "oel_blender.zip")
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from oel_blender import live
assert not {"sim", "bpy", "numpy"} & sys.modules.keys()
assert live.PollingClient.__module__.startswith("oel_blender.")
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code, archive], check=True, timeout=20)


@_LOCAL
@pytest.mark.skipif(not os.environ.get("OEL_TEST_BLENDER"), reason="Set OEL_TEST_BLENDER for Blender smoke")
def test_real_blender_reversible_roots(tmp_path):
    from sim.rendering.blender.process import _environment

    archive = build_library(tmp_path / "oel_blender.zip")
    script = tmp_path / "check_scene.py"
    script.write_text("""
import bpy, sys, time
sys.path.insert(0, sys.argv[-1])
from oel_blender import live
from oel_blender.live_rig import MODES

scene = bpy.context.scene
camera = scene.camera
roots = {}
for name in ("chaser", "target"):
    root = bpy.data.objects.new(name, None)
    scene.collection.objects.link(root)
    root.location.x = 17
    root.keyframe_insert(data_path="location")
    roots[name] = root
roots["target"]["oel_attitude_valid"] = False
child = scene.objects["Cube"]
child.parent = roots["target"]
child.keyframe_insert(data_path="location")
action = child.animation_data.action
bpy.context.view_layer.update()
invitation = sys.stdin.readline().strip()
hooks = [bpy.app.handlers.load_pre, bpy.app.handlers.save_pre,
         bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre]
saved = list(map(tuple, hooks))
actions = [r.animation_data.action for r in roots.values()]
live.register()
for attempt in range(3):
    view = live.connect(invitation, bindings=roots, origin="target", vehicle="chaser", velocity=True)
    deadline = time.monotonic() + 5
    while not view.latest and time.monotonic() < deadline:
        view.poll()
        time.sleep(.001)
    assert view.latest["tick"] == "0" and view.changed == 2
    assert not view.rig.apply(view.latest)
    assert all(not r.animation_data.action for r in roots.values())
    assert tuple(roots["target"].location) == (0, 0, 0)
    assert child.animation_data.action == action
    for mode in MODES:
        view.set_view(mode)
        assert (scene.camera == camera) == (mode == "scene")
    tracked = scene.camera
    first = tracked.location.copy()
    view.set_view("curvilinear", offset=(8, -3, 2))
    assert tracked == scene.camera and (first - tracked.location).length > 1
    scene.camera = camera
    view.set_view("curvilinear", offset=(6, -3, 2))
    assert tracked == scene.camera
    assert all(root["oel_attitude_valid"] for root in roots.values())
    if attempt == 0:
        live.disconnect()
    elif attempt == 1:
        view.client.close()
        try:
            view.poll()
        except ValueError:
            pass
        else:
            raise AssertionError("Closed connection accepted")
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    assert view.closed and not live.current() and not bpy.app.timers.is_registered(view._tick)
    assert all(live.disconnect not in chain for chain in hooks)
    if attempt < 2:
        assert list(map(tuple, hooks)) == saved
        assert scene.camera == camera and len(bpy.data.cameras) == 1
        assert [r.animation_data.action for r in roots.values()] == actions
        assert all(r.location.x == 17 for r in roots.values())
        assert "oel_attitude_valid" not in roots["chaser"]
        assert roots["target"]["oel_attitude_valid"] is False
live.unregister()
""")
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as host:
        subprocess.run(
            [os.environ["OEL_TEST_BLENDER"], "-b", "--factory-startup", "--disable-autoexec",
             "--python-exit-code", "1", "--python", script, "--", archive],
            input=host.listen(_GRANT) + "\n", text=True, check=True, timeout=45,
            cwd=tmp_path, env=_environment(tmp_path),
        )


@_LOCAL
@pytest.mark.parametrize("defer", [False, True])
def test_one_request_per_redraw_and_delivery_before_prefetch_failure(monkeypatch, defer):
    from sim.ril.transports import polling

    clock = [1.]
    monkeypatch.setattr(polling, "monotonic", lambda: clock[0])
    client = PollingClient("oel-local-v1:9|" + "0" * 64, _PAIR, docking=True, velocity=True)
    identity = dict(session="test", generation="1")
    client.capabilities = dict(identity, version=ril.VERSION)
    client._request.update(identity)
    requests = []

    class Ready:
        def close(self):
            pass

    def begin(now):
        requests.append(client._request["cursor"])
        if len(requests) == 2:
            raise ril.Error("endpoint_unavailable")
        client._sock = Ready()
        client._next = now + .001
        client._deadline = now + 2

    monkeypatch.setattr(client, "_begin", begin)
    monkeypatch.setattr(client, "_flush", lambda: True)
    client._sock = Ready()
    client._deadline = 3.
    rows = [dict(identity, kind="pose", tick=str(i), cursor=str(i), status="running", events=[i]) for i in (1, 2)]
    monkeypatch.setattr(client, "_advance", lambda: dict(result=rows.pop(0)))
    assert client.poll(defer_prefetch=defer)["events"] == [1]
    assert requests == ["1"]
    clock[0] += 1 / 60
    assert client.poll(defer_prefetch=defer)["events"] == [2]
    assert requests == ["1", "2"]
    with pytest.raises(ril.Error, match="endpoint_unavailable"):
        client.poll()
    assert client.closed and client._sock is None


def test_deferred_prefetch_once_with_advanced_cursor_and_timer_fallback(monkeypatch):
    from unittest.mock import Mock

    from sim.ril.transports import polling

    clock = [1.]
    monkeypatch.setattr(polling, "monotonic", lambda: clock[0])
    monkeypatch.setattr(polling.loopback, "address", lambda _: ("unused", "test"))
    client = PollingClient("unused", _PAIR)
    identity = dict(session="test", generation="1")
    client.capabilities = dict(identity, version=ril.VERSION)
    client._request.update(identity)
    client._sock = Mock()
    client._deadline = 3.
    requests = []

    def begin(now):
        requests.append(client._request["cursor"])
        client._sock = Mock()
        client._next = now + .001

    monkeypatch.setattr(client, "_begin", begin)
    monkeypatch.setattr(client, "_flush", lambda: True)
    rows = [dict(identity, kind=kind, tick=str(i), cursor=str(i), events=[i],
                 status="completed" if kind == "terminal" else "running")
            for i, kind in enumerate(("baseline", "pose", "pose", "terminal"))]
    monkeypatch.setattr(client, "_advance", lambda: dict(result=rows.pop(0)))
    for i in range(4):
        clock[0] += .016
        assert client.poll(defer_prefetch=True)["events"] == [i]
        if i != 2:  # no viewport drew tick 2, so the next timer must still poll
            before = len(requests)
            clock[0] += .003  # A real draw spans the 1 ms request throttle.
            client.prefetch()
            client.prefetch()
            assert len(requests) == before + (i == 1)
    assert requests == ["0", "1", "2"]
    client.close()
    client.prefetch()


def test_post_draw_failure_surfaces_on_timer_without_losing_confirmed_events(monkeypatch):
    from unittest.mock import Mock

    from sim.ril.transports import polling

    monkeypatch.setattr(polling.loopback, "address", lambda _: ("unused", "test"))
    client = PollingClient("unused", _PAIR)
    identity = dict(session="test", generation="1")
    client.capabilities = dict(identity, version=ril.VERSION)
    client._request.update(identity)
    client._sock = Mock()
    client._deadline = time.monotonic() + 2
    row = dict(identity, kind="pose", tick="8", cursor="1", status="running", events=[1])
    monkeypatch.setattr(client, "_advance", lambda: dict(result=row))
    begin = Mock(side_effect=ril.Error("endpoint_unavailable"))
    monkeypatch.setattr(client, "_begin", begin)

    assert client.poll(defer_prefetch=True)["events"] == [1]
    begin.assert_not_called()
    client.prefetch()
    client.prefetch()
    begin.assert_called_once()
    with pytest.raises(ril.Error, match="endpoint_unavailable"):
        client.poll()
    assert client.closed and client._sock is None


def test_viewport_phase_requires_repeated_single_skips():
    from sim.rendering.blender.live import Observer

    view = Observer("oel-local-v1:9|" + "0" * 64, None, dict.fromkeys(_PAIR), *_PAIR, "scene", None, True, True)
    view._track_skips(1, .1)
    view._track_skips(1, .2)
    assert not view._defer
    view._draw = object()
    view._track_skips(1, 1.)
    view._track_skips(3, 1.2)
    view._track_skips(1, 3.)
    assert not view._defer
    view._track_skips(1, 3.3)
    assert view._defer
    view._track_skips(1, 3.4)
    view._track_skips(1, 3.5)
    assert view._defer
    view._track_skips(1, 5.)
    view._track_skips(1, 5.1)
    assert not view._defer
