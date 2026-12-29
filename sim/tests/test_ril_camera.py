"""Closed-loop optical docking, image integrity and strict sample dating."""

import base64
import io
import os
import time
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from examples.ril.camera import FAULT_TICK, run
from examples.ril.optics import check
from sim.flight_software.contracts import FlightSoftwareInputBatch, FrameId
from sim.flight_software.optical_docking import OpticalDockingStack, observation
from sim.ril.camera import (
    MAX_PNG,
    PERIOD_NS,
    SENSOR,
    VERSION,
    BlenderCamera,
    Capture,
    features,
    locate,
    validate,
)


def test_pinhole_and_pixel_convention():
    rgb = np.zeros((240, 320, 3), np.uint8)
    for i, (x, y) in enumerate(((108, 120), (212, 120), (176, 72))):
        rgb[y - 6 : y + 6, x - 6 : x + 6, i] = 255
    centers = features(rgb)
    assert np.array_equal(centers, [[108, 120], [212, 120], [176, 72]])
    assert np.allclose(locate(centers), [0, 0, 0.5])
    assert locate(centers[::-1]) is None
    assert locate(centers * [1, -1] + [0, 240]) is None
    rgb[:, :, 2] = 0
    assert features(rgb) is None


def test_channel_identity_and_corruption():
    for ns, exposure in ((1, 0), (0, 1), (0, False), (0, 0.0), (PERIOD_NS, 0)):
        with pytest.raises(ValueError):
            Capture("a", "1", 0, ns, exposure)
    cap = Capture("a", "1", 0, 0)
    assert validate(cap, None)[0] == "missing"
    buf = io.BytesIO()
    Image.new("RGB", (320, 240)).save(buf, "PNG")
    png = buf.getvalue()
    reply = dict(
        sensor=SENSOR,
        version=VERSION,
        sample_ns=0,
        key=cap.key,
        readback_ns=4,
        render_ns=9,
        digest=sha256(png).hexdigest(),
        png=base64.b64encode(png).decode(),
    )
    assert validate(cap, reply)[0] == "valid"
    for status, changes in (
        ("wrong_camera", dict(sensor="target")),
        ("stale", dict(sample_ns=1)),
        ("stale", dict(sample_ns=False)),
        ("stale", dict(sample_ns=0.0)),
        ("stale", dict(key=replace(cap, generation="2").key)),
        ("corrupt", dict(digest="bad")),
        ("corrupt", dict(png="x" * (MAX_PNG * 2))),
        ("corrupt", dict(version="v2")),
        ("corrupt", dict(png="", digest=sha256(b"").hexdigest())),
        ("corrupt", dict(render_ns=-1)),
    ):
        assert validate(cap, reply | changes) == (status, None)


def test_channel_rejects_non_rgb8_and_incomplete_png_even_with_matching_digest():
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    def png(depth, *, truncate=False, extra=0, interlace=0):
        header = struct.pack(">IIBBBBB", 320, 240, depth, 2, 0, 0, interlace)
        pixels = bytes(240 * 320 * 3 * (depth // 8) + (450 if interlace else 240) + extra)
        stream = zlib.compress(pixels)
        # Split off the zlib checksum into a separate, independently valid chunk.
        trailer = b"" if truncate else chunk(b"IDAT", stream[-4:])
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", stream[:-4]) + trailer + chunk(b"IEND", b""))

    cap = Capture("a", "1", 0, 0)
    valid = png(8)

    def check(data):
        reply = dict(sensor=SENSOR, version=VERSION, sample_ns=0, key=cap.key,
                     readback_ns=4, render_ns=9, digest=sha256(data).hexdigest(),
                     png=base64.b64encode(data).decode())
        return validate(cap, reply)

    for data in (valid, png(8, interlace=1)):
        status, rgb = check(data)
        assert status == "valid" and rgb.shape == (240, 320, 3)
    for data in (png(16), valid[:-12], valid[:-13] + bytes([valid[-13] ^ 1]) + valid[-12:],
                 png(8, truncate=True), png(8, extra=1)):
        assert check(data) == ("corrupt", None)


def test_deadline_retires_late_image_before_reuse():
    channel = BlenderCamera.__new__(BlenderCamera)
    channel.process = SimpleNamespace(stdin=io.BytesIO())
    channel.pending = channel.previous = channel.last_reply = None
    channel.inbox = Queue(2)
    first, second = Capture("a", "1", 0, 0), Capture("a", "1", 2, 2 * PERIOD_NS)
    pose = np.eye(4)
    assert channel.request(first, pose, deadline_ns=0) == "late"
    assert channel.request(first, pose, deadline_ns=time.monotonic_ns() + 10**9) == "pending"
    assert channel.request(first, pose) == "duplicate"
    assert channel.request(second, pose) == "busy"
    channel.deadline = 0
    assert channel.receive() == ("late", None, {})
    assert channel.request(second, pose) == "busy"
    channel.inbox.put((time.monotonic_ns(), {"key": first.key}))
    assert channel.request(second, pose) == "pending"
    assert channel.inbox.empty()
    channel.inbox.put((time.monotonic_ns(), None))
    assert channel.receive()[:2] == ("missing", None)
    assert channel.request(second, pose) == "duplicate"
    assert channel.request(first, pose) == "stale"
    channel.last_reply = first.key
    assert channel.request(Capture("a", "1", 4, 4 * PERIOD_NS), pose) == "pending"
    channel.inbox.put((time.monotonic_ns(), {"key": first.key}))
    assert channel.receive()[0] == "duplicate"


def test_estimator_rejects_same_tick_stale_replayed_and_misframed_inputs():
    stack = OpticalDockingStack()
    stack.boot(SimpleNamespace(boot_id="test"))
    fix = observation("1", 2, [0.01, 0.0, 0.7])
    for delay in (0, 4):
        with pytest.raises(ValueError):
            observation("1", 2, [0.01, 0.0, 0.7], delay)

    def step(tick, *inputs):
        now = replace(fix.delivery_time, ticks=tick * PERIOD_NS)
        return stack.step(FlightSoftwareInputBatch("chaser", tick + 1, now, inputs))

    assert not step(2, replace(fix, delivery_time=fix.source_time)).commands[0].payload.force_n[0]
    for wrong in (replace(fix.payload, frame=FrameId("ECI", "frames-v1")), replace(fix.payload, sensor_id="bad")):
        assert not step(3, replace(fix, payload=wrong)).commands[0].payload.force_n[0]
    assert step(3, fix).commands[0].payload.force_n[0] > 0
    assert (
        not step(4, replace(fix, delivery_time=replace(fix.delivery_time, ticks=4 * PERIOD_NS)))
        .telemetry[0]
        .fields[1]
        .value
    )
    expired = step(7, replace(fix, delivery_time=replace(fix.delivery_time, ticks=7 * PERIOD_NS)))
    assert expired.commands[0].payload.force_n == (0.0, 0.0, 0.0)
    assert not expired.commands[1].payload.arm_capture


def test_optical_stack_processes_all_captures_due_at_one_release():
    from sim.flight_software.delivery import InputDeliveryQueue

    stack = OpticalDockingStack()
    stack.boot(SimpleNamespace(boot_id="test"))
    queue = InputDeliveryQueue()
    early = observation("1", 0, [-0.001, 0.0, 0.700], delay_ticks=3)
    late = observation("1", 2, [0.001, 0.0, 0.695], delay_ticks=1)
    queue.enqueue(early)
    queue.enqueue(late)
    now = late.delivery_time
    events = queue.deliver_due(now.ticks)
    assert events == (early, late)
    result = stack.step(FlightSoftwareInputBatch("chaser", 4, now, events))
    fields = {field.name: field.value for field in result.telemetry[0].fields}
    assert fields["updated"] and fields["capture_tick"] == 2
    assert fields["x"] > 0.001  # Prediction uses the filtered velocity from both fixes.
    assert result.commands[0].payload.force_n[0] > 0


def test_reference_and_missing_sensor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ref = run("outputs/ref", "ideal", delay=2)
    assert ref["summary"]["phase"] == "mated"
    assert ref["decisions"][1]["capture_tick"] == -1
    assert ref["decisions"][2]["capture_tick"] == 0
    camera = SimpleNamespace(identity={}, request=lambda *args, **kwargs: "late")
    missed = run("outputs/missing", "image", camera)
    assert missed["summary"]["status"] == {"late": 80}
    assert missed["summary"]["phase"] == "separated"
    assert all(d["capture_tick"] == -1 and not any(d["force_n"]) for d in missed["decisions"])


@pytest.mark.skipif(not os.getenv("OEL_TEST_BLENDER"), reason="Set OEL_TEST_BLENDER for real Cycles exposures")
def test_blender_image_to_actuator(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with closing(BlenderCamera(os.environ["OEL_TEST_BLENDER"])) as camera:
        assert check(camera)["points"] == 18
        image, shift, drop, bias = (run(f"outputs/{mode}", mode, camera) for mode in ("image", "shift", "drop", "bias"))
    assert image["summary"]["phase"] == drop["summary"]["phase"] == "mated"
    assert image["summary"]["pixel_error_px"]["max"] < 0.8
    assert image["summary"]["measurement_error_mm"]["rms"] < 2
    assert image["summary"]["navigation_error_mm"]["rms"] < 3
    index = FAULT_TICK // 2
    assert image["captures"][index]["measurement_m"] != shift["captures"][index]["measurement_m"]
    release = FAULT_TICK + 1
    assert image["decisions"][:release] == shift["decisions"][:release]
    a, b = image["decisions"][release], shift["decisions"][release]
    assert a["capture_tick"] == b["capture_tick"] == FAULT_TICK
    assert a["estimate_m"] != b["estimate_m"]
    assert a["realized_force_n"][0] < 0 < b["realized_force_n"][0]
    assert drop["captures"][index]["status"] == "dropped"
    assert drop["decisions"][release]["capture_tick"] == FAULT_TICK - 2
    assert not drop["decisions"][release]["updated"]
    assert bias["summary"]["phase"] == "separated"
