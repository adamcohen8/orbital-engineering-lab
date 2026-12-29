"""Multi-view conformance, information boundaries and independent client lifetimes."""

from __future__ import annotations

import http.client
import json
import os
import socket

import pytest
import yaml

from examples.ril import contact, multiview
from examples.ril.pilot import scripted
from sim import ril
from sim.api import SimulationConfig
from sim.ril.browser import Monitor
from sim.ril.pilot import PilotClient, PilotGrant
from sim.ril.transports.local import connection
from sim.ril.views import MAX_VIEWS
from sim.ril.worker import Worker

LOCAL = pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")


def _path(tmp_path, source=multiview.CONFIG):
    cfg = yaml.safe_load(source.read_text())
    cfg["outputs"]["output_dir"] = str(tmp_path / "run")
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _host(tmp_path, source=multiview.CONFIG, **kwargs):
    return ril.Runtime.open(SimulationConfig.from_yaml(_path(tmp_path, source)), seed=123, **kwargs)


def _baseline(view):
    caps = view.capabilities
    return view.subscribe(objects=[o["id"] for o in caps["catalog"]], channels=caps["channels"])


def _stable(item):
    return {k: v for k, v in item.items() if k not in ("age_s", "session")}


@LOCAL
@pytest.mark.parametrize("worker", [False, True])
def test_handoff_matches_no_observer_on_every_interval(tmp_path, worker):
    path = _path(tmp_path)
    frames = []
    with ril.Runtime.open(SimulationConfig.from_yaml(path), seed=123) as host:
        flight = host.enable_pilot(multiview.PILOT)
        writer = flight.local()
        snap = host.session.current_snapshot()
        while True:
            frames.append((snap, flight.frame))
            if host.done:
                break
            tick = len(frames)
            values = scripted("corrected", tick)
            if values:
                writer.submit(str(tick), values, for_tick=tick)
            snap = host.step()
        _, events = host.session.docking_events_since(0)

    def compare(item, frame):
        snap, expected = frames[int(item["tick"])]
        assert frame == expected
        for o in item["objects"]:
            state = snap.truth[o["id"]]
            assert o["pose"]["position_eci_km"] == state[:3].tolist()
            assert o["velocity"] == state[3:6].tolist()
            assert o["pose"]["q_bn_wxyz"] == state[6:10].tolist()
            if snap.step_index:
                assert o["actuation"]["accel_eci_km_s2"] == snap.applied_thrust[o["id"]].tolist()
                assert o["actuation"]["torque_body_n_m"] == snap.applied_torque[o["id"]].tolist()

    result = multiview.run(path, worker=worker, record=compare)
    assert result["steps"] == 160 and result["phase"] == "mated"
    assert result["handoffs"][0]["after_tick"] == "40" and result["spectator_skipped"] == 159
    assert [(int(r["id"]), r["event"], r["phase"], r["time_s"]) for r in result["events"]] == list(events)


def test_transfer_rejects_old_lease_and_clears_future_commands(tmp_path):
    with _host(tmp_path) as host:
        flight = host.enable_pilot(multiview.PILOT)
        old = flight.local()
        old.submit("1", {"x": 1}, for_tick=1, ttl_ticks=4)
        host.step()
        with pytest.raises(ril.Error, match="invalid_pilot_grant"):
            host.transfer_pilot(PilotGrant("target", ("z",), 20))
        assert old.receipt("1")["status"] == "dispatched"
        host.pause()
        host.transfer_pilot(PilotGrant("chaser", ("y",), 20))
        with pytest.raises(ril.Error, match="pilot_denied"):
            old.release()
        new = flight.local()
        with pytest.raises(ril.Error, match="pilot_inactive"):
            new.submit("1", {"y": 1}, for_tick=2)
        host.pause(False)
        host.step()
        assert flight.frame["input"] is None
        new.submit("1", {"y": 1}, for_tick=3, ttl_ticks=2)
        host.transfer_pilot(multiview.PILOT)
        host.step()
        assert flight.frame["input"] is None and len(flight.transfers) == 2


@LOCAL
def test_worker_revoke_and_explicit_pilot_transfer(tmp_path):
    with Worker(_path(tmp_path), multiview.SPECTATOR, pilot=multiview.PILOT) as worker:
        initial = worker.pilot_invitation
        old = PilotClient.connect(initial)
        old.submit("4", {"x": 1}, for_tick=1)
        worker.transfer_pilot(multiview.PILOT)
        with pytest.raises(OSError):
            PilotClient.connect(initial)
        writer = PilotClient.connect(worker.pilot_invitation)
        writer.submit("1", {"y": 1}, for_tick=1)
        with pytest.raises(ril.Error, match="channel_unavailable"):
            worker.listen(multiview.INSTRUCTOR)
        invitation = worker.listen(multiview.SPECTATOR)
        worker.stop_listening(invitation)
        with pytest.raises(OSError):
            ril.Client.connect(invitation)
        assert worker.step() == 1 and worker.frame["input"]["controls"] == {"y": 1}
        assert _baseline(ril.Client.connect(worker.invitation))["tick"] == "1"


@pytest.mark.skipif(os.name != "posix", reason="raw Unix socket")
def test_slow_peer_isolated_from_controls_and_recorder(tmp_path):
    with _host(tmp_path, telemetry=("actuation",)) as host:
        grant = multiview.RECORDER
        invite = host.listen(multiview.SPECTATOR)
        client = ril.Client.connect(host.listen(grant))
        observer = host.local_client(grant)
        assert _stable(_baseline(client)) == _stable(_baseline(observer))
        writer = host.enable_pilot(multiview.PILOT).local()
        with socket.socket(socket.AF_UNIX) as stalled:
            stalled.connect(invite.split("|")[0])
            stalled.sendall(b"\0")
            for tick in range(1, 16):
                writer.submit(str(tick), {"x": 1}, for_tick=tick)
                host.step()
                assert _stable(client.poll()) == _stable(observer.poll())
                assert writer.receipt(str(tick))["status"] == "released_to_stack"
        host.stop_listening(invite)
        host.step()
        assert client.poll()["tick"] == "16"


def test_independent_selections_cadences_terminal_and_reset(tmp_path):
    with _host(tmp_path) as host:
        grant = ril.ViewGrant("spectator", multiview.PAIR, ("pose", "velocity"), 2)
        a = host.local_client(grant)
        b = a.fork()
        a.subscribe(objects=["target"])
        b.subscribe(objects=["chaser"], channels=["velocity"], every=5)
        with pytest.raises(ril.Error, match="cadence_denied"):
            a.subscribe(objects=["target"], every=1)
        for i in range(1, 8):
            host.step()
            for view, every, key, name in [(a, 2, "target", "pose"), (b, 5, "chaser", "velocity")]:
                x = view.poll()
                if i % every:
                    assert x is None
                else:
                    assert x["skipped"] == every - 1 and x["changes"] == []
                    assert set(x["objects"][0]) == {"id", name} and x["objects"][0]["id"] == key
        host.cancel()
        assert a.poll()["status"] == b.poll()["status"] == "cancelled"
        assert a.poll() is None
        host.reset()
        with pytest.raises(ril.Error, match="stale_generation"):
            b.poll()


def test_rejoin_gap_and_docking_pair_scope(tmp_path):
    with _host(tmp_path, telemetry=("mechanism",), event_limit=2) as host:
        grant = multiview.INSTRUCTOR
        observer = host.local_client(grant)
        with pytest.raises(ril.Error, match="docking_denied"):
            observer.subscribe(objects=["chaser"], channels=["mechanism"])
        base = _baseline(observer)
        assert base["objects"][0]["mechanism"]["phase"] == "approach"
        writer = host.enable_pilot(multiview.PILOT).local()
        for i in range(1, 115):
            values = scripted("corrected", i)
            if values:
                writer.submit(str(i), values, for_tick=i)
            host.step()
        with pytest.raises(ril.Error, match="cursor_expired"):
            observer.poll()
        again = observer.fork()
        with pytest.raises(ril.Error, match="cursor_expired"):
            again.subscribe(objects=grant.objects, channels=grant.channels, cursor=base["cursor"])
        retained = again.subscribe(objects=grant.objects, channels=grant.channels, cursor="1")
        assert [e["id"] for e in retained["events"]] == ["2", "3"]
        assert _baseline(again)["history_excluded"]
        assert _baseline(observer)["objects"][0]["mechanism"]["phase"] == "mated"


@LOCAL
def test_pilot_has_no_truth_in_hello_updates_errors_or_rejoin(tmp_path):
    with _host(tmp_path, contact.CONTACT, telemetry=contact.SOURCES) as host:
        link = host.listen(contact.grant("pilot"))
        cockpit = ril.Client.connect(link)
        instructor = host.local_client(contact.grant("instructor"))
        caps = cockpit.capabilities
        assert caps["channels"] == ["navigation"] and caps["controls"] == []
        assert set(caps) == {"version", "profile", "session", "generation", "role", "transport", "dt_s",
                             "catalog", "channels", "controls", "minimum_ticks", "max_bytes",
                             "frame", "attitude", "time_basis"}
        assert caps["catalog"] == [{"id": "bus", "kind": "satellite"}]
        for channel in contact.CHANNELS:
            if channel != "navigation":
                with pytest.raises(ril.Error, match="^view_denied$"):
                    cockpit.subscribe(objects=["bus"], channels=[channel])
        with pytest.raises(ril.Error, match="invalid_request"):
            connection(link)({"op": "claim", "version": ril.VERSION})
        for i in range(32):
            if i:
                contact.advance(host, i)
            if i == 25:
                cockpit = ril.Client.connect(link)
            x = _baseline(cockpit) if i in (0, 25) else cockpit.poll()
            y = (_baseline(instructor) if i == 0 else instructor.poll())["objects"][0]
            assert set(x["objects"][0]) == {"id", "navigation"}
            assert all(c["channel"] in ("active", "navigation") for c in x["changes"])
            assert "phase" not in x and not x["events"] and x["cursor"] == "0"
            nav = x["objects"][0]["navigation"]
            assert nav == y["navigation"]
            if i in (20, 21):
                assert nav["status"] == "stale" and nav["q_bn_wxyz"] != y["pose"]["q_bn_wxyz"]
            elif 22 <= i < 30:
                assert nav is None and x["revision"] == "22"
            else:
                assert nav["status"] == "fresh"
            if i == 30:
                assert x["changes"] == [dict(channel="navigation", id="bus", available=True, tick="30")]


def test_contact_matches_completed_ground_geometry_and_sensor_cadence(tmp_path):
    with _host(tmp_path, contact.CONTACT, telemetry=contact.SOURCES) as host:
        view = host.local_client(contact.grant("instructor"))
        samples = [_baseline(view)["objects"][0]]
        while not host.done:
            contact.advance(host, len(samples))
            samples.append(view.poll()["objects"][0])
        result = host.session.run()
    access = result.ground_station_access["equator"]["targets"]["bus"]
    assert len(samples) == 91
    for i, row in enumerate(samples):
        point = row["access"][0]
        assert point["visible"] == access["access"][i]
        assert point["range_km"] == pytest.approx(access["range_km"][i], abs=1e-8)
        assert point["elevation_deg"] == pytest.approx(access["elevation_deg"][i], abs=1e-8)
        assert int(row["sensor"]["sample_onboard_ns"]) == (i // 4 * 4) * 10**9
        assert row["sensor"]["validity"] == "valid"
    assert samples[53]["access"][0]["visible"] and not samples[54]["access"][0]["visible"]
    assert samples[0]["resources"]["battery_soc"] == .75 and samples[-1]["resources"]["battery_soc"] > .75
    assert 0 <= samples[1]["environment"]["sunlit_fraction"] <= 1
    assert samples[1]["environment"]["solar_irradiance_w_m2"] > 0
    assert samples[1]["mission"]["mode"] == "nominal" and samples[-1]["mission"]["error_rad"] < .01


def test_unavailable_navigation_never_uses_truth(tmp_path):
    with _host(tmp_path, telemetry=("navigation",)) as host:
        view = host.local_client(ril.ViewGrant("pilot", ("chaser",), ("navigation",)))
        assert _baseline(view)["objects"] == [{"id": "chaser", "navigation": None}]
        host.step()
        assert view.poll()["objects"][0]["navigation"] is None


@pytest.mark.parametrize("role,channel", [("pilot", "pose"), ("pilot", "sensor"), ("pilot", "mechanism"),
                                           ("spectator", "docking"), ("spectator", "navigation"), ("admin", "pose")])
def test_role_denials(role, channel):
    with pytest.raises(ril.Error, match="invalid_view_grant"):
        ril.ViewGrant(role, ("bus",), (channel,))


def test_browser_origin_key_restriction_and_reset(tmp_path):
    with _host(tmp_path, contact.CONTACT, telemetry=contact.SOURCES) as host:
        client = host.local_client(contact.grant("pilot"))
        with Monitor(client) as server:
            key = server.url.split("#")[1]
            def request(path="/sample", token=key, origin=server.origin, method="POST", **headers):
                conn = http.client.HTTPConnection(server.origin[7:], timeout=2)
                try:
                    conn.request(method, path, headers=dict(Authorization="Bearer " + token, Origin=origin, **headers))
                    response = conn.getresponse()
                    return response.status, response.read()
                finally:
                    conn.close()

            assert request("/", method="GET")[0] == 200
            assert request(origin="null")[0] == request(token="wrong")[0] == 403
            assert request(Host="other")[0] == request("/sample?grant=pose")[0] == 403
            code, body = request()
            assert code == 200 and key.encode() not in body
            assert set(json.loads(body)["sample"]["objects"][0]) == {"id", "navigation"}
            host.reset()
            assert request()[0] == 410


@LOCAL
def test_listener_cap(tmp_path, monkeypatch):
    from sim.ril import runtime

    assert MAX_VIEWS == 16
    monkeypatch.setattr(runtime, "MAX_VIEWS", 2)
    with _host(tmp_path) as host:
        for _ in range(2):
            host.listen(multiview.SPECTATOR)
        with pytest.raises(ril.Error, match="view_limit"):
            host.listen(multiview.SPECTATOR)


def test_resume_binds_generation_and_rechecks_selection(tmp_path):
    with _host(tmp_path, telemetry=("actuation",), event_limit=2) as host:
        writer = host.enable_pilot(multiview.PILOT).local()
        reader = host.local_client(multiview.RECORDER)
        _baseline(reader)
        mark = reader.bookmark()
        for tick in range(1, 85):
            values = scripted("corrected", tick)
            if values:
                writer.submit(str(tick), values, for_tick=tick)
            host.step()
        second = reader.fork()
        assert [r["id"] for r in second.resume(mark)["events"]] == ["1", "2"]
        later = second.bookmark()
        assert not reader.resume(later)["events"]
        with pytest.raises(ril.Error, match="view_denied"):
            host.local_client(multiview.SPECTATOR).resume(mark)
        host.reset()
        with pytest.raises(ril.Error, match="stale_generation"):
            host.local_client(multiview.RECORDER).resume(mark)


def test_visible_catalog_changes_do_not_include_unselected_objects(tmp_path):
    from dataclasses import replace

    with _host(tmp_path) as host:
        observer = host.local_client(multiview.SPECTATOR)
        _baseline(observer)
        # Exercise membership at the snapshot boundary without changing engine state.
        snap = host.session.current_snapshot()
        host._emit(replace(snap, step_index=1, truth={"chaser": snap.truth["chaser"]}))
        hidden_change = observer.subscribe(objects=["chaser"], channels=["pose"])
        assert hidden_change["revision"] == "0"
        host._emit(replace(snap, step_index=2, truth={}))
        missing = observer.subscribe(objects=["chaser"])
        assert missing["revision"] == "2" and missing["objects"][0]["pose"] is None
        assert missing["changes"] == [dict(channel="active", id="chaser", available=False, tick="2")]
        host._emit(replace(snap, step_index=3))
        assert observer.subscribe(objects=["chaser"])["revision"] == "3"


@pytest.mark.parametrize("role", ["pilot", "instructor"])
def test_recording_has_only_granted_channels(tmp_path, role):
    path = tmp_path / "station.html"
    with _host(tmp_path, contact.CONTACT, telemetry=contact.SOURCES) as host:
        contact.record(host, role, path)
    text = path.read_text()
    frames, _ = json.JSONDecoder().raw_decode(text.split("const recording=", 1)[1])
    assert len(frames) == 91
    for f in frames:
        assert f["role"] == role
        assert set(f["sample"]["objects"][0]) == {"id", *contact.grant(role).channels}
    assert frames[25]["sample"]["objects"][0]["navigation"] is None
    assert frames[30]["sample"]["objects"][0]["navigation"]["status"] == "fresh"


def test_browser_same_tick_stop_and_separate_navigation_gaps():
    import shutil
    import subprocess
    from importlib.resources import files

    node = shutil.which("node")
    if not node:
        pytest.skip("Node required for telemetry page logic")
    page = files("examples.ril").joinpath("telemetry.html").read_text(encoding="utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    # Run the shipped JavaScript with an inert network and a recording canvas.
    harness = """
const assert=require("node:assert/strict"), labels={}, gaps=[];
const context=new Proxy({fillText(s){if(/loss|gap/i.test(s))gaps.push(s)}},
  {get:(obj,k)=>obj[k]||(()=>{})});
const document={getElementById:id=>labels[id]??={},querySelector:()=>({
  getContext:()=>context,clientWidth:700,clientHeight:200})};
const devicePixelRatio=1,location={hash:"",pathname:"/"},history={replaceState(){}};
const addEventListener=()=>{},fetch=()=>new Promise(()=>{});
"""
    verify = """
const packet=(i,status,available)=>({role:"pilot",sample:{
  tick:String(i),status,session:"s",generation:"1",profile:"oel.ril.view.v1",time_s:i,
  objects:[{id:"bus",navigation:available?{q_bn_wxyz:[1,0,0,0],status:"fresh",generated_onboard_ns:"0"}:null}]
}});
for(const state of ["cancelled","failed"]){
  series.length=0;
  for(let i=0;i<5;i++)assert.equal(accept(packet(i,"running",i%2===0)),true);
  gaps.length=0;
  assert.equal(accept(packet(4,state,true)),false);
  assert.equal(labels.status.textContent,state);
  assert.equal(series.length,5);
  assert.equal(gaps.length,2);
}
"""
    subprocess.run([node, "-"], input=harness + script + verify, text=True, check=True, timeout=10)


def test_navigation_hold_includes_second_decimal_interval(tmp_path):
    from types import SimpleNamespace

    with _host(tmp_path, contact.CONTACT, telemetry=("navigation",)) as host:
        view = host.local_client(contact.grant("pilot"))
        initial = _baseline(view)["objects"][0]
        assert initial["navigation"] is not None
        tap = host._telemetry
        host.navigation_link("bus", False)
        tap.cfg = SimpleNamespace(simulator=SimpleNamespace(dt_s=.1))
        tap._seen.clear()
        for t in (.1, .2, .1 + .2, .4):
            row = {"navigation": None}
            tap._flight("bus", row, initial, t)
            assert (row["navigation"] is not None) == (t < .4)


def test_velocity_availability_changes_while_pose_remains_active():
    from sim.ril.stream import Sample, Stream, pose
    from sim.ril.views import revisions

    stream = Stream(dict(session="s", generation="1", dt_s=1.), {"bus": "satellite"}, set(), 1)

    def publish(tick, vx):
        poses = {"bus": pose((7000., 0., 0., vx, 7., 0., 1., 0., 0., 0.))}
        changes = revisions(stream.latest, {}, poses, stream.catalog, tick)
        stream.replace(Sample(tick, float(tick), "running", 0., poses, 0, (), None, revisions=changes))

    publish(0, 0.)
    grant = ril.ViewGrant("spectator", ("bus",), ("velocity", "pose"))
    with ril.Client(stream.reader(grant, "embedded")) as viewer, viewer.fork() as pose_only:
        viewer.subscribe(objects=grant.objects, channels=("velocity",))
        pose_only.subscribe(objects=grant.objects)
        for tick, vx, available in ((1, float("nan"), False), (2, 1., True)):
            publish(tick, vx)
            row = viewer.poll()
            assert (row["objects"][0]["velocity"] is not None) == available
            assert row["revision"] == str(tick)
            assert row["changes"] == [dict(id="bus", channel="velocity", available=available, tick=str(tick))]
            assert pose_only.poll()["revision"] == "0"
        publish(3, 2.)
        assert viewer.poll()["changes"] == []


@pytest.mark.parametrize("source", ["rocket_deployment", "rocket_insertion"])
def test_pending_rocket_payload_has_no_pose_until_activation(source):
    from types import SimpleNamespace

    import numpy as np

    from sim.ril.runtime import Publisher
    from sim.ril.stream import Stream

    payload = SimpleNamespace(kind="satellite", active=False, deploy_source=source)
    host = object.__new__(Publisher)
    host.session = SimpleNamespace(done=False, _engine=SimpleNamespace(agents={"payload": payload}))
    host._stream = Stream({}, {"rocket": "rocket", "payload": "satellite"}, set(), 64)
    host._recorders = []
    host._telemetry = SimpleNamespace(capture=lambda *_: {})
    rocket = np.zeros(14)
    rocket[6] = 1.0
    snap = SimpleNamespace(step_index=0, time_s=0.0, truth={"rocket": rocket, "payload": np.full(14, np.nan)})
    host._emit(snap)
    assert set(host._stream.latest.poses) == {"rocket"}

    snap.step_index = 1
    snap.time_s = 1.0
    payload.active = True
    with pytest.raises(ril.Error, match="invalid_pose"):
        host._emit(snap)
    snap.truth["payload"] = rocket.copy()
    snap.truth["payload"][0] = np.nan
    with pytest.raises(ril.Error, match="invalid_pose"):
        host._emit(snap)
    snap.truth["payload"][0] = 7000.0
    host._emit(snap)
    current = host._stream.latest
    assert set(current.poses) == {"rocket", "payload"}
    assert current.revisions["payload", "active"] == 1
    assert current.revisions["rocket", "active"] == 0
