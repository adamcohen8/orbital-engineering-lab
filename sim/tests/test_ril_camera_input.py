"""A real session exercises image acquisition, input delivery and evidence together."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from examples.ril.camera_input import BeaconReader, configuration, run
from sim import ril
from sim.flight_software import (
    CameraFrame,
    CameraFrameDigest,
    ClockScale,
    ClockTag,
    DataValidity,
    FlightSoftwareInputBatch,
    FrameId,
    InputEvent,
    InputKind,
    MeasurementEvent,
    PacketId,
    Quality,
)
from sim.flight_software.schemas import canonical_json_bytes, canonical_loads


def _event():
    tag = ClockTag("observer/onboard", 0, 1, ClockScale.ONBOARD)
    payload = CameraFrame(2, 1, b"abcdef")
    sensor = "observer/nose"
    m = MeasurementEvent(sensor, payload.schema, tag, FrameId("OEL/CAMERA/" + sensor, "frames-v1"), payload)
    return InputEvent(
        PacketId(sensor, "boot", 0), InputKind.MEASUREMENT, tag, replace(tag, ticks=250_000_000), Quality(), m
    )


def test_contract_and_clock_guards():
    event = _event()
    batch = FlightSoftwareInputBatch("observer", 2, event.delivery_time, (event,))
    assert canonical_loads(canonical_json_bytes(batch)) == batch
    frame = batch.camera("nose")
    assert frame.captured_at == event.source_time and frame.delivered_at == batch.invocation_time
    assert frame.rgb.shape == (1, 2, 3) and frame.rgb.readonly and frame.rgb[0, 1, 2] == 102
    with pytest.raises(ValueError):
        np.asarray(frame.rgb)[0, 0, 0] = 0
    assert batch.camera("side") is None
    assert replace(batch, events=()).camera("nose") is None
    bad = replace(event, quality=Quality(DataValidity.SUSPECT))
    assert replace(batch, events=(bad,)).camera("nose") is None
    for corrupted in (
        replace(event, packet_id=PacketId("other", "boot", 1)),
        replace(event, source_time=event.delivery_time),
        replace(event, delivery_time=event.source_time),
        replace(event, delivery_time=replace(event.delivery_time, clock_id="other")),
        replace(event, delivery_time=replace(event.delivery_time, ticks=250_000_001)),
        replace(event, payload=replace(event.payload, frame=FrameId("ECI", "v1"))),
    ):
        with pytest.raises(ValueError):
            replace(batch, events=(corrupted,)).camera("nose")
    with pytest.raises(ValueError):
        CameraFrame(2, 1, bytearray(b"abcdef"))
    with pytest.raises(ValueError):
        CameraFrame(4096, 2161, b"")
    with pytest.raises(ValueError):
        CameraFrame(1, 1, b"bad-size")
    with pytest.raises(ValueError):
        CameraFrameDigest(1, 1, "x" * 64)


def test_raw_images_are_owned_dated_and_not_in_review(tmp_path, monkeypatch):
    batches = []
    step = BeaconReader.step

    def watch(self, batch):
        batches.append(batch)
        return step(self, batch)

    monkeypatch.setattr(BeaconReader, "step", watch)
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        nose = host.camera_input("observer", "nose", width=2, height=1, latency_ticks=2)
        side = host.camera_input("observer", "side", width=2, height=1)
        rgb = np.array([[[255, 0, 0], [0, 1, 2]]], dtype=np.uint8)
        pixels = rgb.tobytes()
        ticket = nose.capture()
        with pytest.raises(ril.Error, match="foreign"):
            side.submit(ticket, rgb)
        side.submit(side.capture(), rgb[:, ::-1, :])
        nose.submit(ticket, rgb)
        rgb.fill(0)
        with pytest.raises(ril.Error, match="duplicate"):
            nose.submit(ticket, rgb)
        while not host.done:
            host.step()
        records = host.session.run().payload["flight_software_evidence_by_object"]["observer"]["input_events"]
        with pytest.raises(ril.Error, match="unavailable"):
            side.capture()
    assert [b.invocation_time.ticks for b in batches] == [0, 250_000_000, 500_000_000, 750_000_000, 1_000_000_000]
    assert [b.camera("nose") is not None for b in batches] == [False, False, True, False, False]
    assert batches[1].camera("side").image.pixels == pixels[3:] + pixels[:3]
    assert batches[2].camera("nose").image.pixels == pixels
    assert batches[2].camera("nose").captured_at.ticks == 0
    measurements = [r for r in records if r["kind"] == InputKind.MEASUREMENT]
    assert [m["payload"]["sensor_id"] for m in measurements] == ["observer/side", "observer/nose"]
    assert measurements[1]["payload"]["payload"] == dict(
        schema="camera_rgb8_digest.v1", width=2, height=1, sha256=sha256(pixels).hexdigest()
    )
    assert "$bytes_base64" not in json.dumps(records)


def test_reset_pause_foreign_and_stale(tmp_path):
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        port = host.camera_input("observer", "nose", width=2, height=1)
        early = port.capture()
        host.pause()
        with pytest.raises(ril.Error, match="unavailable"):
            port.submit(early, b"abcdef")
        host.pause(False)
        host.step()
        with pytest.raises(ril.Error, match="stale"):
            port.submit(early, b"abcdef")
        port.submit(port.capture(), b"abcdef")
        host.reset()
        with pytest.raises(ril.Error, match="stale"):
            port.capture()
        new = host.camera_input("observer", "nose", width=2, height=1)
        with pytest.raises(ril.Error, match="foreign"):
            new.submit(early, b"abcdef")
        while not host.done:
            host.step()
        evidence = host.session.run().payload["flight_software_evidence_by_object"]["observer"]
        assert not any(o["telemetry"] for o in evidence["outputs"])
    with pytest.raises(ril.Error, match="closed"):
        new.capture()


def test_bad_inputs_do_not_consume_tick_or_create_recordings(tmp_path):
    dest = tmp_path / "record"
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        for kwargs in (
            dict(width=True),
            dict(height=0),
            dict(latency_ticks=0),
            dict(latency_ticks=65),
            dict(width=4096, height=2160, latency_ticks=3),
        ):
            with pytest.raises(ril.Error):
                host.camera_input("observer", "nose", **(dict(width=1, height=1) | kwargs))
        with pytest.raises(ril.Error):
            host.camera_input("other", "nose", width=1, height=1)
        with pytest.raises(ril.Error):
            host.camera_input("observer", "../bad", width=1, height=1)
        with pytest.raises(FileExistsError):
            host.camera_input("observer", "nose", width=2, height=1, record_to=tmp_path)
        port = host.camera_input("observer", "nose", width=2, height=1, record_to=dest)
        with pytest.raises(ril.Error, match="duplicate_camera"):
            host.camera_input("observer", "nose", width=2, height=1)
        for bad in (np.zeros((1, 2, 3), float), np.zeros((2, 1, 3), np.uint8), b"truncated"):
            with pytest.raises(ValueError):
                port.submit(port.capture(), bad)
        assert not list(dest.iterdir())
        port.submit(port.capture(), b"abcdef")
        unknown = host.camera_input("observer", "other", width=1, height=1, record_to=tmp_path / "unknown")
        with pytest.raises(ValueError, match="opted-in"):
            unknown.submit(unknown.capture(), b"abc")
        assert not list((tmp_path / "unknown").iterdir())


def test_replay_binding_and_corruption(tmp_path):
    dest = tmp_path / "record"
    expected = [((i + 1) * 250_000_000, i + 0.5) for i in range(4)]
    assert run(tmp_path / "live", dest, replay=False) == expected
    assert run(tmp_path / "check", dest, replay=True) == expected
    path = dest / "0.rgb8"
    original = path.read_bytes()
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        port = host.camera_input("observer", "nose", width=8, height=6)
        other = host.camera_input("observer", "side", width=8, height=6)
        with pytest.raises(ril.Error):
            other.replay(dest)
        for data in (original[:-1], original + b"x", original[:-1] + b"x", (dest / "1.rgb8").read_bytes()):
            path.write_bytes(data)
            with pytest.raises(ril.Error, match="invalid_camera_recording"):
                port.replay(dest)
        path.unlink()
        with pytest.raises(FileNotFoundError):
            port.replay(dest)


def test_public_session_cannot_bypass_camera_checks(tmp_path, monkeypatch):
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        event = _event()

        def publish(e):
            host.session.publish_fsw_input("observer", e)

        with monkeypatch.context() as m:
            m.setattr(BeaconReader, "external_measurements_only", False)
            with pytest.raises(ValueError, match="opted-in"):
                publish(event)
        with monkeypatch.context() as m:
            m.setattr(BeaconReader, "identity", replace(BeaconReader.identity, checkpointable=True))
            with pytest.raises(ValueError, match="opted-in"):
                publish(event)
        with pytest.raises(ValueError):
            publish(replace(event, quality=Quality(DataValidity.INVALID)))
        publish(event)
        with pytest.raises(ValueError, match="duplicate"):
            publish(event)
        with pytest.raises(ValueError, match="cross-generation"):
            publish(replace(event, packet_id=PacketId("observer/nose", "another", 1)))


@pytest.mark.parametrize("change", [{"tick": False}, {"capture_ns": 0.0}, {"delivery_ns": 250_000_000.0}])
def test_exposure_requires_integer_clock_fields(tmp_path, change):
    with ril.Runtime.open(configuration(tmp_path / "out")) as host:
        port = host.camera_input("observer", "nose", width=2, height=1)
        ticket = port.capture()
        with pytest.raises(ril.Error, match="stale_or_foreign_exposure"):
            port.submit(replace(ticket, **change), b"abcdef")
        port.submit(ticket, b"abcdef")
