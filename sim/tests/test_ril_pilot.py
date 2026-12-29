"""R3 conformance across the manual stack, pilot endpoint and owner clock."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import yaml

from examples.ril.controls import Interlock, controls, deadzone
from examples.ril.pilot import CONFIG, VIEW, Attempt, replay, scripted
from sim import ril
from sim.api import SimulationConfig
from sim.ril import pilot
from sim.ril.pilot import CONTROLS, PilotClient, PilotGrant, Rejected
from sim.ril.transports.local import connection

LOCAL = pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local attachment")
FULL = PilotGrant("chaser", CONTROLS, 160)


def _fixture(tmp_path, case="pilot"):
    raw = yaml.safe_load(CONFIG.with_name(f"public_docking_{case}.yaml").read_text())
    raw["outputs"]["output_dir"] = str(tmp_path / "results")
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _host(tmp_path, case="pilot"):
    return ril.Runtime.open(SimulationConfig.from_yaml(_fixture(tmp_path, case)), seed=123)


@pytest.mark.parametrize("mode", ["coast", "armed", "corrected"])
@LOCAL
def test_record_replay_and_effect(tmp_path, mode):
    path = _fixture(tmp_path)
    with Attempt(path=path) as game:
        while not game.host.done:
            game.step(scripted(mode, len(game.frames)))
        original = game.report()
        trace = game.save(tmp_path)
        assert "lease" not in json.loads(trace.read_text())
    with Attempt(worker=True, path=path) as game:
        saved = replay(trace, game)
        assert saved == original
        game.host.pause()
        with pytest.raises(ril.Error, match="paused"):
            game.host.step()
        game.host.pause(False)
        for row in saved["frames"][1:]:
            game.step((row["input"] or {}).get("controls", {}))
        assert game.report() == original
    report = original["summary"]
    corrective = mode == "corrected"
    assert report["phase"] == ("mated" if corrective else "separated")
    assert report["first_contact"]["speed_m_s"] == pytest.approx(.05, abs=1e-5)
    assert report["closest_sample"]["port_range_m"] < (.001 if corrective else .03)
    assert [e["event"] for e in report["events"]] == (
        ["first_contact", "soft_capture", "hard_mate"] if corrective else ["first_contact", "rebound"]
    )
    frames = original["frames"]
    if corrective:
        assert report["first_contact"]["lateral_m"] < 1e-5
        assert frames[21]["release"]["onboard_ns"] == "1000000000"
        assert frames[21]["release"]["output"]["x"] == -6.
        assert frames[35]["release"]["output"]["x"] == 6.
        assert frames[21]["applied"]["accel_eci_km_s2"][0] == pytest.approx(-6e-5)
        assert frames[49]["observation"]["current"]["lateral_m"] < 1e-5
    else:
        assert report["first_contact"]["lateral_m"] > .029
        assert "capture_lateral_m" in report["observations"]
        assert frames[21]["applied"]["accel_eci_km_s2"] == [0., 0., 0.]


@pytest.mark.parametrize("attached", [False, pytest.param(True, marks=LOCAL)])
def test_one_writer_and_fail_closed(tmp_path, attached):
    with _host(tmp_path) as host:
        flight = host.enable_pilot(PilotGrant("chaser", ("x",), 12))
        if attached:
            invitation = flight.listen()
            client = PilotClient.connect(invitation)
            with pytest.raises(ril.Error, match="pilot_denied"):
                ril.Client.connect(invitation)
            with pytest.raises(ril.Error, match="invalid_request"):
                PilotClient.connect(host.listen(VIEW))
        else:
            client = flight.local()
        with pytest.raises(ril.Error, match="pilot_unavailable"):
            flight.local()
        with pytest.raises(ril.Error, match="pilot_unavailable"):
            host.enable_pilot(FULL)
        assert "objects" not in client.capabilities
        assert host.local_client(VIEW).capabilities["controls"] == []
        assert client.capabilities["controls"] == ["x"]
        for fields, error in [({"y": 1}, "control_denied"), ({"x": True}, "invalid_axis"),
                              ({"x": float("nan")}, "invalid_axis"), ({"x": 1.1}, "invalid_axis")]:
            with pytest.raises(Rejected, match=error):
                client.submit("0", fields, for_tick=1)
        with pytest.raises(Rejected, match="grant_expired"):
            client.submit("1", {"x": 1}, for_tick=13)
        with pytest.raises(Rejected, match="invalid_duration"):
            client.submit("1", {"x": 1}, for_tick=1, ttl_ticks=5)
        if attached:
            with pytest.raises(ril.Error, match="stale_or_unauthorized"):
                connection(invitation)(dict(client._identity, vehicle="target", op="neutral",
                                            version=ril.VERSION, lease=client._lease))
        command = {"x": .5}
        accepted = client.submit("1", command, for_tick=1)
        assert client.submit("1", command, for_tick=1) == accepted
        with pytest.raises(Rejected, match="duplicate_conflict"):
            client.submit("1", {"x": -1}, for_tick=1)
        with pytest.raises(Rejected, match="tick_reserved"):
            client.submit("2", command, for_tick=1)
        command["x"] = 0
        applied = host.step().applied_thrust["chaser"]
        np.testing.assert_allclose(applied, [3e-5, 0., 0.])
        retry = client.submit("1", {"x": .5}, for_tick=1)
        assert len(retry["releases"]) == 1
        assert retry["status"] == "released_to_stack"
        with pytest.raises(Rejected, match="late_input") as late:
            client.submit("2", {"x": 1}, for_tick=1)
        assert late.value.receipt == {"id": "2", "status": "rejected", "reason": "late_input"}
        assert not np.any(host.step().applied_thrust["chaser"])
        client.submit("3", {"x": -1}, for_tick=3, ttl_ticks=4)
        assert host.step().applied_thrust["chaser"][0] < 0
        client.close()
        for _ in range(3):
            assert not np.any(host.step().applied_thrust["chaser"])


def test_pause_timeout_restart_and_rotation(tmp_path, monkeypatch):
    with _host(tmp_path) as host:
        flight = host.enable_pilot(FULL)
        client = flight.local()
        with pytest.raises(Rejected, match="too_far_ahead"):
            client.submit("1", {"x": 1}, for_tick=33)
        with pytest.raises(Rejected, match="conflicting_actions"):
            client.submit("1", {"arm_capture": True, "hard_mate": True}, for_tick=1)
        client.submit("1", {"pitch": -.5}, for_tick=1, ttl_ticks=3)
        assert host.step().applied_torque["chaser"][1] == pytest.approx(-.5)
        host.pause()
        assert client.receipt("1")["status"] == "paused"
        with pytest.raises(ril.Error, match="paused"):
            host.step()
        with pytest.raises(Rejected, match="pilot_inactive"):
            client.submit("2", {"z": 1}, for_tick=2)
        host.pause(False)
        assert not np.any(host.step().applied_torque["chaser"])
        client.submit("2", {"x": 1}, for_tick=3)
        client.release()
        assert client.receipt("2")["status"] == "released"
        now = [0.]
        monkeypatch.setattr(pilot, "monotonic", lambda: now[0])
        client.submit("3", {"x": 1}, for_tick=3)
        now[0] += .6
        assert not np.any(host.step().applied_thrust["chaser"])
        assert client.receipt("3")["status"] == "expired"
        client.submit("4", {"x": 1}, for_tick=4)
        host.reset(seed=123)
        with pytest.raises(Rejected, match="pilot_denied"):
            client.submit("5", {"x": 1}, for_tick=4)
        renewed = host.enable_pilot(FULL).local()
        assert renewed.capabilities["generation"] != client.capabilities["generation"]
        assert not np.any(host.step().applied_thrust["chaser"])


def test_no_implicit_takeover_of_automatic_or_passive_vehicle(tmp_path):
    with _host(tmp_path, "flight_software") as host:
        with pytest.raises(ril.Error, match="incompatible_manual_stack"):
            host.enable_pilot(FULL)
    with _host(tmp_path, "mate") as host:
        with pytest.raises(ril.Error, match="manual_probe_required"):
            host.enable_pilot(FULL)
    with _host(tmp_path) as host:
        with pytest.raises(ril.Error, match="manual_probe_required"):
            host.enable_pilot(PilotGrant("target", ("z",), 10))


def test_controller_bindings_release_and_dead_zone():
    assert controls({"a", "d", "h", "c"}, [.5]) == {"hard_mate": True}
    assert controls({"d", "w", "q", "l", "i", "o"}) == dict.fromkeys(CONTROLS[:6], 1)
    assert controls(set(), [.14, -1], {0}) == {"y": 1., "arm_capture": True}
    assert deadzone(-.575) == pytest.approx(-.5)
    with pytest.raises(ValueError):
        deadzone(float("inf"))
    gate = Interlock()
    assert gate.sample({}) == {}
    assert gate.sample({"x": 1}) == {"x": 1}
    assert not gate.sample({"x": 1}, inhibit=True)
    assert not gate.sample({"x": 1})
    gate.sample({})
    assert gate.sample({"x": 1}) == {"x": 1}


def test_bounded_queue_schema_and_retries(monkeypatch):
    from jsonschema import Draft202012Validator

    schema = json.loads((CONFIG.parents[2] / "docs/ril/pilot-input.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert set(schema["properties"]["controls"]["properties"]) == set(CONTROLS)
    grant = PilotGrant("chaser", CONTROLS, 1000)
    queue = pilot.PilotQueue(grant, dict(session="example", generation="1"), 0, 1000)
    client = PilotClient(queue.exchange)
    monkeypatch.setattr(pilot, "monotonic", lambda: 0.)
    held = client.submit("0", {"x": -.5}, for_tick=2, ttl_ticks=2)
    validator.validate(held["input"])
    assert held["input"] == {"id": "0", "tick": "2", "ttl": 2, "controls": {"x": -.5}}
    assert queue.take(1) is None
    for tick in (2, 3):
        assert queue.take(tick)["id"] == "0"
        queue.finish("0", {"tick": str(tick)})
    assert len(client.receipt("0")["releases"]) == 2
    for tick in range(4, pilot.HISTORY + 5):
        client.submit(str(tick), {"x": .5}, for_tick=tick)
        assert queue.take(tick)["id"] == str(tick)
        queue.finish(str(tick), {"tick": str(tick)})
    with pytest.raises(ril.Error, match="receipt_unavailable"):
        client.receipt("0")
    with pytest.raises(Rejected, match="old_command"):
        client.submit("0", {"x": -.5}, for_tick=2, ttl_ticks=2)
    assert not validator.is_valid(dict(held["input"], ttl=5))
    assert not validator.is_valid(dict(held["input"], controls={"arm_capture": True, "hard_mate": True}))


def test_expired_hold_releases_all_slots_and_keeps_one_disposition(monkeypatch):
    now = [0.]
    monkeypatch.setattr(pilot, "monotonic", lambda: now[0])
    queue = pilot.PilotQueue(FULL, dict(session="test", generation="1"), 0, 160)
    queue.recording(True)
    with PilotClient(queue.exchange) as client:
        client.submit("1", {"x": 1}, for_tick=1, ttl_ticks=4)
        assert queue.take(1)["id"] == "1"
        queue.finish("1", {"tick": "1"})
        now[0] = .25
        client.submit("2", {"x": .25}, for_tick=5)
        now[0] = .5
        assert queue.take(2) is None
        assert client.receipt("1")["status"] == "expired"
        client.submit("3", {"x": -.5}, for_tick=3)
        assert queue.take(3)["id"] == "3"
        queue.finish("3", {"tick": "3"})
        assert queue.take(4) is None
        assert queue.take(5)["id"] == "2"
        queue.finish("2", {"tick": "5"})
        assert client.receipt("1")["releases"] == [{"tick": "1"}]
        assert [r["id"] for r in queue.drain() if r["status"] == "expired"] == ["1"]


def test_expired_reservation_can_be_replaced_before_next_owner_step(monkeypatch):
    now = [0.]
    monkeypatch.setattr(pilot, "monotonic", lambda: now[0])
    queue = pilot.PilotQueue(FULL, dict(session="test", generation="1"), 0, 160)
    with PilotClient(queue.exchange) as client:
        client.submit("1", {"x": 1}, for_tick=2)
        now[0] = .5
        assert client.receipt("1")["status"] == "expired"
        client.submit("2", {"x": 1}, for_tick=2)
        now[0] = 1.
        client.submit("3", {"x": -1}, for_tick=2)
        assert client.receipt("2")["status"] == "expired"
        assert queue.take(1) is None
        assert queue.take(2)["id"] == "3"


@pytest.mark.parametrize("retire", ["reset", "cancel", "close"])
def test_retired_pilot_cannot_allocate_a_new_listener(tmp_path, monkeypatch, retire):
    from sim.ril.transports import local

    with _host(tmp_path) as host:
        flight = host.enable_pilot(FULL)
        getattr(host, retire)()
        monkeypatch.setattr(local, "Endpoint", lambda *a, **kw: pytest.fail("retired pilot opened a listener"))
        with pytest.raises(ril.Error, match="pilot_unavailable"):
            flight.listen()
