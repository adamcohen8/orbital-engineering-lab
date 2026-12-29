"""Provider boundary, causal camera delivery and geometry-bound replay."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import pytest

from examples.ril.camera_input import configuration
from examples.ril.instrument_check import loop
from sim import ril
from sim.ril.instrument import VERSION, Instrument, Mailbox, Optics


def sensor(owner, **kwargs):
    port = owner.camera_input("observer", "nose", width=2, height=1, **kwargs)
    return Instrument(port, "observer", scene="bench")


def negotiate(path, **changes):
    link = Mailbox(path, provider="test", scene="bench")
    info = dict(provider="test", v=VERSION, max_pixels=2, scenes=["bench"], encoding="rgb8")
    (path / "hello").write_text(json.dumps({**info, **changes}))
    link.negotiate()
    return link


@pytest.mark.parametrize("bad", [{"v": "old"}, {"scenes": ["else"]}, {"provider": "unknown"},
                                 {"max_pixels": True}, {"encoding": "rgba"}])
def test_capability_mismatch(tmp_path, bad):
    with pytest.raises(ril.Error, match="incompatible_camera"):
        negotiate(tmp_path / "box", **bad)


@pytest.mark.parametrize("fault", ["stale", "corrupt", "extra", "short", "valid"])
def test_owned_slot_and_identity(tmp_path, fault):
    folder = tmp_path / "box"
    link = negotiate(folder)

    def renderer():
        request = folder / "request"
        deadline = time.monotonic() + 3
        while not request.exists():
            assert time.monotonic() < deadline
            time.sleep(0.001)
        row = json.loads(request.read_bytes())
        request.unlink()
        rgb = b"abcdef"
        key = row["key"].encode()
        if fault == "stale":
            key = b"x" * 64
        wire = key + sha256(rgb).hexdigest().encode() + rgb
        wire = {"corrupt": wire[:-1] + b"z", "extra": wire + b"a", "short": wire[:-1]}.get(fault, wire)
        tmp = folder / "partial"
        tmp.write_bytes(wire)
        tmp.rename(folder / "response")
        return row

    with ril.Runtime.open(configuration(tmp_path / "run")) as owner, ThreadPoolExecutor(1) as pool:
        cam = sensor(owner)
        pending = pool.submit(renderer)
        if fault == "valid":
            assert cam.render(link) == b"abcdef"
            with pytest.raises(ril.Error, match="duplicate_exposure"):
                cam.capture()
        else:
            with pytest.raises(ril.Error, match="invalid_camera_reply|corrupt_camera_image|stale_or_foreign"):
                cam.render(link)
            with pytest.raises(ril.Error, match="camera_unavailable"):
                cam.render(link)
            assert cam.capture().exposure.tick == 0
        row = pending.result()
        assert row["sensor"] == "observer/nose" and row["tick"] == row["capture_ns"] == "0"
        assert row["delivery_ns"] == "250000000" and row["exposure_ns"] == "0"
        assert row["matrix"] == [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
        assert "truth" not in row
        link.close()


def test_timeout_and_size_negotiation(tmp_path):
    with ril.Runtime.open(configuration(tmp_path / "run")) as owner:
        cam = sensor(owner)
        with pytest.raises(ril.Error, match="incompatible_camera"):
            cam.render(negotiate(tmp_path / "small", max_pixels=1))
        link = negotiate(tmp_path / "normal")
        with pytest.raises(ril.Error, match="camera_timeout"):
            cam.render(link, timeout_s=0.005)
        assert (link.directory / "stop").exists()
        assert owner.step().step_index == 1


def test_binding_and_new_generation(tmp_path):
    tape = tmp_path / "tape"
    with ril.Runtime.open(configuration(tmp_path / "run"), seed=123) as owner:
        old = sensor(owner, record_to=tape)
        before = old.capture()
        old.submit(before, b"abcdef")
        owner.step()
        with pytest.raises(ril.Error, match="stale_or_foreign"):
            old.submit(before, b"abcdef")
        owner.reset(seed=123)
        cam = sensor(owner)
        with pytest.raises(ril.Error, match="stale_or_foreign"):
            cam.submit(before, b"abcdef")
        for mismatch in (Instrument(cam.port, "observer", scene="other"),
                         Instrument(cam.port, "observer", scene="bench", optics=Optics(focal_px=405))):
            with pytest.raises(ril.Error, match="invalid_camera_recording"):
                mismatch.replay(tape)
        with pytest.raises(ril.Error, match="invalid_camera_recording"):
            cam.port.replay(tape)
        cam.replay(tape)
        owner.reset(seed=124)
        with pytest.raises(ril.Error, match="invalid_camera_recording"):
            sensor(owner).replay(tape)


def test_recording_rejects_different_trajectory(tmp_path):
    from sim.api import SimulationConfig

    cfg = configuration(tmp_path / "run")
    with ril.Runtime.open(cfg) as owner:
        cam = sensor(owner, record_to=tmp_path / "tape")
        cam.submit(cam.capture(), b"abcdef")
    altered = cfg.to_dict()
    altered["objects"]["observer"]["initial_state"]["position_eci_km"][0] += 1
    with ril.Runtime.open(SimulationConfig.from_dict(altered)) as changed:
        with pytest.raises(ril.Error, match="invalid_camera_recording"):
            sensor(changed).replay(tmp_path / "tape")


def test_four_real_releases_and_replay(tmp_path):
    class Pattern:
        def exchange(self, ticket, **kwargs):
            assert len(json.loads(ticket.binding)["matrix"]) == 12
            return (b"\0\0\0" * 107 + b"\xff\0\0" * 2 + b"\0\0\0" * 211) * 240

    assert loop(Pattern(), tmp_path, replay=False) == loop(None, tmp_path, replay=True)


def test_exit_during_capture(tmp_path):
    class Child:
        code = None

        def poll(self):
            return self.code

    child = Child()
    path = tmp_path / "box"
    link = Mailbox(path, provider="test", scene="bench")
    (path / "hello").write_text(json.dumps(dict(provider="test", v=VERSION, max_pixels=2,
                                                scenes=["bench"], encoding="rgb8")))
    link.negotiate(process=child)
    child.code = 1
    with ril.Runtime.open(configuration(tmp_path / "owner"), seed=123) as owner:
        with pytest.raises(ril.Error, match="camera_provider_exited"):
            sensor(owner).render(link)
    assert (path / "stop").exists()
