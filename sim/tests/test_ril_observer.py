"""Conformance tests for owner-driven local RIL 1.0 observation."""

from __future__ import annotations

import json
import os
import socket
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from sim import ril
from sim.api import SimulationConfig, SimulationSession
from sim.ril.transports.framing import receive, send
from sim.ril.worker import Worker

_PAIR = ("target", "chaser")
_GRANT = ril.Grant("instructor", _PAIR, docking=True)
_CHANNELS = ("pose", "docking")
_LOCAL = pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")


def _input(tmp_path, case="mate"):
    src = Path(__file__).resolve().parents[2] / "examples/configs" / f"public_docking_{case}.yaml"
    data = yaml.safe_load(src.read_text())
    data["outputs"]["output_dir"] = str(tmp_path / "run")
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _baseline(view, cursor=None):
    return view.subscribe(objects=_PAIR, channels=_CHANNELS, cursor=cursor)


def _trace(run, view):
    item = _baseline(view)
    rows = []
    while True:
        assert item["tick"] == str(len(rows))
        assert item["skipped"] == 0
        assert [o["id"] for o in item["objects"]] == list(_PAIR)
        rows.append({k: v for k, v in item.items() if k not in ("session", "age_s")})
        if run.done:
            break
        run.step()
        item = view.poll()
    assert view.poll() is None
    assert rows[0]["kind"] == "baseline"
    assert rows[-1]["kind"] == "terminal" and rows[-1]["status"] == "completed"
    return rows


@_LOCAL
def test_worker_and_embedded_trace_match_completed_evidence(tmp_path):
    path = _input(tmp_path)
    cfg = SimulationConfig.from_yaml(path)
    with ril.Runtime.open(cfg, seed=123) as host:
        direct = _trace(host, host.local_client(_GRANT))
        result = host.session.run()
    with Worker(path, _GRANT, seed=123) as worker:
        view = ril.Client.connect(worker.invitation)
        assert _trace(worker, view) == direct
    assert worker.process.returncode == 0
    with pytest.raises(OSError):
        ril.Client.connect(worker.invitation)
    assert len(direct) == result.num_steps
    for index, row in enumerate(direct):
        assert row["time_s"] == result.time_s[index]
        for obj in row["objects"]:
            state = result.truth[obj["id"]][index]
            np.testing.assert_array_equal(obj["position_eci_km"], state[:3])
            np.testing.assert_array_equal(obj["q_bn_wxyz"], state[6:10])
    events = [event for row in direct for event in row["events"]]
    assert [e["id"] for e in events] == ["1", "2", "3"]
    assert [(e["event"], e["time_s"], e["phase"]) for e in events] == [
        (e["event"], e["time_s"], e["phase"]) for e in result.payload["docking"]["events"]
    ]


@pytest.mark.parametrize("attached", [False, pytest.param(True, marks=_LOCAL)])
def test_drop_poses_keep_events_and_rejoin(tmp_path, attached):
    cfg = SimulationConfig.from_yaml(_input(tmp_path))
    with ril.Runtime.open(cfg) as host:
        invite = host.listen(_GRANT) if attached else None

        def connect():
            return ril.Client.connect(invite) if attached else host.local_client(_GRANT)

        with connect() as view:
            assert _baseline(view)["cursor"] == "0"
            for _ in range(15):
                host.step()
            sample = view.poll()
            assert sample["skipped"] == 14 and sample["cursor"] == "2"
            assert [e["event"] for e in sample["events"]] == ["first_contact", "soft_capture"]
        with connect() as late:
            first = _baseline(late)
            assert first["tick"] == "15" and first["cursor"] == "2"
            assert first["history_excluded"] and first["events"] == []
            assert first["objects"] == sample["objects"]
            first["objects"][0]["position_eci_km"].clear()
            assert len(_baseline(late)["objects"][0]["position_eci_km"]) == 3
            while not host.done:
                host.step()
            terminal = late.poll()
            assert terminal["status"] == "completed" and terminal["skipped"] == 34
            assert [e["event"] for e in terminal["events"]] == ["hard_mate"]
            assert _baseline(late, "2")["events"] == terminal["events"]
            assert host.session.run().summary["docking"]["phase"] == "mated"


def test_bounded_cursor_overflow_requires_explicit_resync(tmp_path):
    cfg = SimulationConfig.from_yaml(_input(tmp_path))
    with ril.Runtime.open(cfg, event_limit=1) as host:
        view = host.local_client(_GRANT)
        _baseline(view)
        for _ in range(11):
            host.step()
        with pytest.raises(ril.Error, match="cursor_expired"):
            view.poll()
        assert _baseline(view)["cursor"] == "2"
        with pytest.raises(ril.Error, match="invalid_cursor"):
            _baseline(view, "3")
        with pytest.raises(ValueError):
            host.session.docking_events_since(-1)
        end, page = host.session.docking_events_since(0, limit=1)
        assert end == 2 and page[0][:3] == (1, "first_contact", "contact")


def test_filter_and_disallow_navigation_or_pilot_truth(tmp_path):
    cfg = SimulationConfig.from_yaml(_input(tmp_path))
    with patch("socket.socket", side_effect=AssertionError("embedded socket")), ril.Runtime.open(cfg) as host:
        pilot = host.local_client(ril.Grant("pilot"))
        assert pilot.capabilities["catalog"] == pilot.capabilities["controls"] == []
        with pytest.raises(ril.Error, match="truth_denied"):
            _baseline(pilot)
        view = host.local_client(ril.Grant("instructor", ("target",)))
        assert "chaser" not in json.dumps(view.capabilities)
        assert str(tmp_path) not in json.dumps(view.capabilities)
        with pytest.raises(ril.Error, match="truth_denied"):
            _baseline(view)
        with pytest.raises(ril.Error, match="navigation_unavailable"):
            view.subscribe(objects=["target"], channels=["navigation"])
        with pytest.raises(ril.Error, match="channel_denied"):
            view.subscribe(objects=["target"], channels=_CHANNELS)
        with pytest.raises(ril.Error, match="docking_denied"):
            host.local_client(ril.Grant("instructor", ("target",), True))
        assert "chaser" not in json.dumps(view.subscribe(objects=["target"]))
        host.step()
        assert view.poll()["tick"] == "1"


def test_existing_owner_remains_in_control(tmp_path):
    session = SimulationSession.from_yaml(_input(tmp_path))
    session.reset()
    session.step()
    with ril.Publisher(session) as publisher:
        view = publisher.local_client(_GRANT)
        assert _baseline(view)["tick"] == "1"
        session.step()
        publisher.capture()
        assert view.poll()["tick"] == "2"
    assert session.step().step_index == 3
    session.close()
    session.close()
    assert session.result is None and session.done
    with pytest.raises(RuntimeError, match="closed"):
        session.step()


def test_reset_invalidates_previous_view_and_cancel_is_terminal(tmp_path):
    cfg = SimulationConfig.from_yaml(_input(tmp_path, "flight_software"))
    with ril.Runtime.open(cfg) as host:
        for generation in range(1, 4):
            view = host.local_client(_GRANT)
            assert _baseline(view)["generation"] == str(generation)
            host.step()
            engine = host.session._engine
            with patch.object(engine.object_step_executor, "shutdown") as shutdown:
                host.cancel()
                host.cancel()
                shutdown.assert_called_once_with()
            assert all(agent.flight_software_runtime._shutdown for agent in engine.agents.values())
            assert view.poll()["status"] == "cancelled"
            assert view.poll() is None
            host.reset(seed=123)
            with pytest.raises(ril.Error, match="stale_generation"):
                view.poll()


@pytest.mark.skipif(os.name != "posix", reason="raw Unix socket")
def test_local_faults_and_shutdown(tmp_path):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as run:
        invitation = run.listen(_GRANT)
        endpoint = invitation.split("|")[0]
        with pytest.raises(ril.Error, match="incompatible_version"):
            ril.Client.connect(invitation, version="2.0")
        with pytest.raises(ril.Error, match="unauthorized"):
            ril.Client.connect(invitation + "0")
        with socket.socket(socket.AF_UNIX) as peer:
            peer.connect(endpoint)
            peer.sendall(struct.pack("!I", 2**31))
            assert receive(peer) == {"error": "invalid_length"}
        with socket.socket(socket.AF_UNIX) as peer:
            peer.connect(endpoint)
            send(peer, dict(op="step", token=invitation.split("|")[1], version=ril.VERSION))
            assert receive(peer) == {"error": "invalid_request"}
        assert _baseline(ril.Client.connect(invitation))["tick"] == "0"
        run.reset()
        assert not Path(endpoint).exists()


@pytest.mark.parametrize("payload", [b'{"i":1,"i":2}', b'{"x":NaN}', b'{"x":1e400}', b'[]'])
def test_reject_invalid_wire_values(payload):
    a, b = socket.socketpair()
    with a, b, pytest.raises(ril.Error):
        a.sendall(struct.pack("!I", len(payload)) + payload)
        receive(b)


@_LOCAL
def test_worker_startup_and_cancellation(tmp_path):
    path = _input(tmp_path)
    with pytest.raises(ril.Error, match="worker_version_mismatch"):
        Worker(path, _GRANT, expected_engine="incompatible")
    with Worker(path, _GRANT) as worker:
        view = ril.Client.connect(worker.invitation)
        _baseline(view)
        worker.step()
        worker.cancel()
        assert view.poll()["status"] == "cancelled"
    assert worker.process.returncode == 0


@_LOCAL
def test_worker_death_reaps_process_and_private_endpoint(tmp_path):
    path = _input(tmp_path)
    with Worker(path, _GRANT) as worker:
        endpoint = Path(worker.invitation.split("|")[0])
        assert worker.usage()["peak_rss_bytes"] > 0
        worker.process.kill()
        worker.process.wait(timeout=5)
        with pytest.raises((OSError, EOFError)):
            worker.step()
    if os.name == "posix":
        assert not endpoint.parent.exists()
    with pytest.raises(OSError):
        ril.Client.connect(worker.invitation)


@pytest.mark.skipif(os.name != "posix", reason="raw Unix socket")
def test_stalled_partial_request_cannot_advance_or_stop_owner(tmp_path):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as host:
        invite = host.listen(_GRANT)
        view = ril.Client.connect(invite)
        _baseline(view)
        with socket.socket(socket.AF_UNIX) as slow:
            slow.connect(invite.split("|")[0])
            slow.sendall(b"\x00")
            while not host.done:
                host.step()
            terminal = view.poll()
        assert terminal["skipped"] == 49
        assert terminal["phase"] == "mated"
        assert [e["id"] for e in terminal["events"]] == ["1", "2", "3"]


def test_failed_owner_reports_last_valid_pose_and_requires_reset(tmp_path):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as host:
        view = host.local_client(_GRANT)
        first = _baseline(view)
        with patch.object(host.session, "step", side_effect=RuntimeError("sensitive details")):
            with pytest.raises(RuntimeError, match="sensitive details"):
                host.step()
        terminal = view.poll()
        assert terminal["status"] == "failed" and terminal["objects"] == first["objects"]
        assert "sensitive" not in json.dumps(terminal)
        with pytest.raises(ril.Error, match="run_ended"):
            host.step()
        host.reset()
        assert host.step().step_index == 1


def test_observer_rejects_rotating_truth_before_publication():
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "examples/configs/public_sgp4_passive_propagation.yaml").read_text())
    raw["simulator"]["dynamics"]["orbit"]["model"] = "cr3bp"
    # The general object has canonical ECI history despite its TEME product.
    with patch.object(SimulationSession, "reset", side_effect=RuntimeError("reset reached")):
        with pytest.raises(RuntimeError, match="reset reached"):
            ril.Runtime.open(SimulationConfig.from_dict(raw))

        # Adding even one rotating object invalidates the shared frame.
        rotating = yaml.safe_load((root / "configs/cr3bp_research.yaml").read_text())
        raw["objects"]["vehicle"] = rotating["objects"]["vehicle"]
        cfg = SimulationConfig.from_dict(raw)
        with pytest.raises(ril.Error, match="unsupported_frame"):
            ril.Runtime.open(cfg)
        with pytest.raises(ril.Error, match="unsupported_frame"):
            ril.Publisher(SimulationSession.from_config(cfg))


def test_closed_or_reset_external_owner_and_missed_capture(tmp_path):
    session = SimulationSession.from_yaml(_input(tmp_path))
    with pytest.raises(RuntimeError, match="live single-run"):
        ril.Publisher(session)
    session.reset()
    try:
        with ril.Publisher(session) as publisher:
            view = publisher.local_client(_GRANT)
            _baseline(view)
            session.step()
            session.step()
            with pytest.raises(ril.Error, match="missed_owner_tick"):
                publisher.capture()
            assert view.poll()["status"] == "failed"
        with ril.Publisher(session) as publisher:
            session.reset()
            with pytest.raises(ril.Error, match="stale_generation"):
                publisher.capture()
    finally:
        session.close()


def test_step_failure_does_not_expose_partial_docking_events(tmp_path):
    session = SimulationSession.from_yaml(_input(tmp_path))
    session.reset()
    with patch.object(session._engine, "step", side_effect=RuntimeError("fault")):
        with pytest.raises(RuntimeError, match="fault"):
            session.step()
    with pytest.raises(RuntimeError, match="Reset"):
        session.docking_events_since(0)
    session.close()


def test_published_schema_and_baseline_match_the_live_contract(tmp_path):
    from jsonschema import Draft202012Validator

    folder = Path(__file__).resolve().parents[2] / "docs/ril"
    schema = json.loads((folder / "update.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    baseline = json.loads((folder / "baseline.json").read_text())
    assert set(schema["required"]) == set(ril.Update.__annotations__)
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as host:
        view = host.local_client(_GRANT)
        first = _baseline(view)
        validator.validate(first)
        assert dict(first, session=baseline["session"], age_s=0.0) == baseline
        while not host.done:
            host.step()
            validator.validate(view.poll())
