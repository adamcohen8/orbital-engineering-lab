"""Harness parity, failure isolation, bounded history and local display."""

import http.client
import json
from contextlib import closing, nullcontext
from pathlib import Path
from time import monotonic_ns

import numpy as np
import pytest
import yaml

from examples.ril.bench import CONTACT, observe
from sim import ril
from sim.api import SimulationConfig, SimulationSession
from sim.fsw_authoring.native_transport import NativeBridgeFailure
from sim.ril.bench import BenchObserver, BenchReading
from sim.ril.browser import BenchMonitor


def _config(tmp_path):
    raw = yaml.safe_load(CONTACT.read_text())
    raw["outputs"]["output_dir"] = str(tmp_path / "out")
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(raw))
    return SimulationConfig.from_yaml(path)


def _step(session, tap, **kwargs):
    t = monotonic_ns()
    session.step()
    return tap.capture(t, scheduled_ns=t, **kwargs)


def test_attached_history_matches_every_control_and_step(tmp_path):
    config = _config(tmp_path)

    def run(on):
        with closing(SimulationSession.from_config(config)) as owner:
            owner.reset(seed=123)
            with BenchObserver(owner, "bus") if on else nullcontext() as tap:
                while not owner.done:
                    if on:
                        assert _step(owner, tap)
                    else:
                        owner.step()
                if tap:
                    rows = tap.trace()["rows"]
                    assert tap.window()["status"] == "completed"
                    assert [r["time_s"] for r in rows if r["measured_deg"] is not None] == list(range(0, 91, 4))
                    assert rows[0]["model_deg"] == pytest.approx(50)
                    assert [r["release"]["batches"] for r in rows] == list(range(1, 92))
                result = owner.run().payload
                evidence = result["flight_software_evidence_by_object"]["bus"]
                for release in evidence["invocations"]:
                    for task in release["task_releases"]:
                        task.pop("host_execution_duration_ns")
                return (evidence, result["truth_by_object"], result["applied_torque_by_object"],
                        result["time_s"], result["applied_thrust_by_object"])

    control, observed = run(False), run(True)
    assert control[0] == observed[0]
    for a, b in zip(control[1:], observed[1:], strict=True):
        # Applied values at the initial sample are deliberately undefined.
        np.testing.assert_equal(a, b)


@pytest.fixture
def session(tmp_path):
    with closing(SimulationSession.from_config(_config(tmp_path))) as owner:
        owner.reset()
        yield owner


def test_reading_gaps_do_not_change_the_plant(session):
    with BenchObserver(session, "bus", source="loopback", period_s=.2) as tap:
        assert _step(session, tap, reading=BenchReading(6, 10, (0., 1., 0., 0.), True))
        assert _step(session, tap)
        assert _step(session, tap, reading=BenchReading(9, 22))
        first, a, b, c = tap.trace()["rows"]
        assert first["measured_deg"] is b["measured_deg"] is c["vehicle_fault"] is None
        assert a["vehicle_fault"] and a["measured_deg"] == 180 and a["model_deg"] < 50
        assert c["lost"] == 2
        assert not _step(session, tap, reading=BenchReading(9, 22))
        assert tap.window()["status"] == "observer_error"
        assert session.step().step_index == 5


@pytest.mark.parametrize("reading", [BenchReading(-1, 0), BenchReading(1, 2, (1., 0., 0., float("nan"))),
                                     BenchReading(1, 1, vehicle_fault=1)])
def test_invalid_reading_stops_only_the_tap(session, reading):
    with BenchObserver(session, "bus", source="external") as tap:
        assert not _step(session, tap, reading=reading)
        assert tap.trace()["status"] == "observer_error"
    assert session.step().step_index == 2


def test_limits_grants_and_lifetime(session, monkeypatch):
    for role in ("pilot", "spectator"):
        with pytest.raises(ril.Error, match="invalid_view_grant"):
            ril.ViewGrant(role, ("bus",), ("bench",))
    with pytest.raises(ril.Error, match="invalid_period"):
        BenchObserver(session, "bus", period_s=float("nan"))
    with BenchObserver(session, "bus", limit=2) as tap:
        assert _step(session, tap)
        assert not _step(session, tap)
        assert len(tap.trace()["rows"]) == 2 and tap.window()["status"] == "truncated"
    with BenchObserver(session, "bus") as tap:
        tap.window()["rows"][0]["release"].clear()
        assert tap.window()["rows"][0]["release"]["invocation"] == "3"
        session.reset()
        assert not _step(session, tap)
        assert tap.trace()["status"] == "observer_error"
    with BenchObserver(session, "bus") as tap:
        monkeypatch.setattr(session, "flight_software_progress", lambda key: 1 / 0)
        assert not _step(session, tap)
        assert tap.window()["status"] == "observer_error"
    assert session.step().step_index == 3


def test_detached_bench_trace_and_window_copies(session, monkeypatch):
    from copy import deepcopy

    with BenchObserver(session, "bus") as tap:
        assert _step(session, tap)
        monkeypatch.setattr(session, "flight_software_progress", lambda key: None)
        assert _step(session, tap)
        tap.failed(RuntimeError("owner error"))
        expected = deepcopy(tap._packet)
        assert expected["rows"][0]["release"] is not None
        assert expected["rows"][-1]["release"] is None
        for packet in (tap.trace(), tap.window()):
            packet.pop("age_ms", None)
            assert packet == expected
            packet["failure"].clear()
            packet["rows"][0]["release"].clear()
            packet["rows"][-1].clear()
            packet["rows"].clear()
            assert tap.trace() == expected

    detail = [1, 2]
    monkeypatch.setattr(session, "flight_software_progress", lambda key: {"a": detail, "b": detail})
    with BenchObserver(session, "bus") as tap:
        release = tap.trace()["rows"][0]["release"]
        assert release["a"] is release["b"]
        release["a"].clear()
        assert tap.trace()["rows"][0]["release"]["a"] == [1, 2]


def test_bridge_failure_is_separate_and_sanitized(session):
    exc = RuntimeError("sensitive")
    exc.bridge_failure_evidence = dict(satellite_id="bus", bridge_transport=[
        dict(status="bridge_failure", sequence=111, failure_type="TimeoutError", request="sensitive")])
    with BenchObserver(session, "bus") as tap:
        tap.failed(exc)
        data = tap.trace()
        assert data["failure"] == dict(kind="timeout", sequence="111")
        assert data["rows"][-1]["vehicle_fault"] is None
        assert "sensitive" not in json.dumps(data)
    exc.bridge_failure_evidence["satellite_id"] = "other"
    with BenchObserver(session, "bus") as tap:
        tap.failed(exc)
        assert tap.trace()["failure"] == dict(kind="owner_error", sequence=None)
    with BenchObserver(session, "bus") as tap:
        tap.failed(NativeBridgeFailure("sensitive"))
        assert tap.trace()["failure"] == dict(kind="native_bridge", sequence=None)


def test_browser_and_recording_are_one_read_only_projection(session, tmp_path):
    with BenchObserver(session, "bus") as tap, BenchMonitor(tap) as server:
        def request(path, auth, origin):
            with closing(http.client.HTTPConnection(server.origin[7:], timeout=3)) as conn:
                conn.request("POST", path, headers=dict(Authorization="Bearer " + auth, Origin=origin))
                response = conn.getresponse()
                return response.status, response.read()

        key = server.url.split("#")[1]
        for args in [("/command", key, server.origin), ("/sample", "", server.origin),
                     ("/sample", key, "null")]:
            assert request(*args)[0] == 403
        assert _step(session, tap)
        status, body = request("/sample", key, server.origin)
        data = json.loads(body)
        assert status == 200 and data.pop("age_ms") >= 0
        path = tmp_path / "view.html"
        tap.render(path)
        page = path.read_text()
        assert key not in page
        assert json.JSONDecoder().raw_decode(page.split("const recording=")[1])[0] == tap.trace() == data
    assert tap.trace()["status"] == "detached"
    assert session.step().step_index == 2


def test_record_example(session, tmp_path):
    assert observe(session, "bus", tmp_path / "bench.html") == "completed"
    assert session.done


@pytest.mark.parametrize("timeout", [False, True])
def test_cfs_mock_wire_and_timeout_parity(tmp_path, timeout):
    import socket
    from threading import Event, Thread

    from integrations.cfs_sil.mock_cfs_v2_endpoint import MockCfsV2Endpoint
    from integrations.cfs_sil.v2_codec import CfsBridgeFailure, decode_v2_packet

    source = Path(__file__).parents[2] / "configs/cfs_sil_single_sat.yaml"
    raw = yaml.safe_load(source.read_text())
    raw["simulator"]["duration_s"] = .4
    raw["outputs"]["output_dir"] = str(tmp_path / "out")

    def run(on, history="full"):
        packets = []
        states = []
        mock = MockCfsV2Endpoint(kp=.1, kd=.05, max_torque_n_m=.05)
        stop = Event()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            udp.bind(("127.0.0.1", 0))
            udp.settimeout(.05)
            params = raw["objects"]["target"]["flight_software"]["params"]
            params.update(bind_port=0, cfs_port=udp.getsockname()[1], timeout_s=.5)
            path = tmp_path / "loop.yaml"
            path.write_text(yaml.safe_dump(raw))
            config = SimulationConfig.from_yaml(path)

            def serve():
                while not stop.is_set():
                    try:
                        request, peer = udp.recvfrom(65536)
                    except TimeoutError:
                        continue
                    if timeout and decode_v2_packet(request).sequence == 23:
                        packets.append((request, None))
                        continue
                    reply = mock.handle(request)
                    packets.append((request, reply))
                    udp.sendto(reply, peer)

            thread = Thread(target=serve, daemon=True)
            thread.start()
            try:
                session = SimulationSession.from_config(config, history_mode=history, max_history_samples=2)
                with closing(session) as owner:
                    owner.reset()
                    with BenchObserver(owner, "target") if on else nullcontext() as tap:
                        try:
                            while not owner.done:
                                start = monotonic_ns()
                                snap = owner.step()
                                if tap:
                                    assert tap.capture(start)
                                states.append(snap.truth["target"].tolist())
                        except CfsBridgeFailure as exc:
                            assert timeout
                            failure = exc.bridge_failure_evidence["bridge_transport"][-1]
                            assert failure["sequence"] == 23 and failure["failure_type"] == "TimeoutError"
                            if tap:
                                tap.failed(exc)
                                assert tap.trace()["failure"] == dict(kind="timeout", sequence="23")
                        else:
                            assert not timeout
                            if tap:
                                assert tap.trace()["rows"][-1]["release"]["batches"] == 41
            finally:
                stop.set()
                thread.join(timeout=2)
            assert not thread.is_alive()
        return states, packets

    assert run(False) == run(True) == run(True, "live")


def test_bench_window_uses_timestamp_from_the_copied_publication(monkeypatch):
    from sim.ril import bench

    observer = object.__new__(bench.BenchObserver)
    observer._source, observer._key, observer._period = "simulated", "bus", 0.2
    observer._rows = [{"tick": 0, "release": None}]
    times = iter([0, 1_000_000_000, 1_001_000_000, 1_002_000_000])
    monkeypatch.setattr(bench, "monotonic_ns", lambda: next(times))
    observer._publish("running")
    copy_packet = bench._copy_packet

    def publish_during_copy(packet):
        monkeypatch.setattr(bench, "_copy_packet", copy_packet)
        observer._rows.append({"tick": 1, "release": None})
        observer._publish("running")
        return copy_packet(packet)

    monkeypatch.setattr(bench, "_copy_packet", publish_during_copy)
    first = observer.window()
    second = observer.window()
    assert first["rows"][-1]["tick"] == 0 and first["age_ms"] == 1001.0
    assert second["rows"][-1]["tick"] == 1 and second["age_ms"] == 2.0
