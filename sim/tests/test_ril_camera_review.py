"""Camera provenance across a five-second outage and a later valid but dark exposure."""

import json
from hashlib import sha256

import pytest

from examples.ril.camera_input import configuration
from sim import ril
from sim.api import SimulationConfig
from sim.review import ReviewWorkspace
from sim.ril.instrument import Instrument

_PERIOD_NS = 250_000_000
_RED = b"\xff\x00\x00"
_BLACK = bytes(3)
_IMAGES = {0: _RED + _BLACK, 21: _BLACK * 2, 22: _BLACK + _RED}


def _run(root, tape, mode, detail):
    cfg = configuration(root).to_dict()
    cfg["simulator"]["duration_s"] = 5.75
    cfg["outputs"]["review"]["detail"] = detail
    with ril.Runtime.open(SimulationConfig.from_dict(cfg), seed=123) as host:
        port = host.camera_input("observer", "nose", width=2, height=1, record_to=tape if mode == "stale" else None)
        sensor = Instrument(port, "observer", scene="bench")
        previous = None
        for tick in range(23):
            ticket = sensor.capture()
            assert ticket.exposure.tick == tick
            if tick in _IMAGES:
                if mode == "replay":
                    sensor.replay(tape)
                else:
                    sensor.submit(ticket, _IMAGES[tick])
            elif mode == "stale":
                with pytest.raises(ril.Error, match="stale_or_foreign_exposure"):
                    sensor.submit(previous, _IMAGES[0])
            elif mode == "replay":
                with pytest.raises(FileNotFoundError):
                    sensor.replay(tape)
            previous = ticket
            host.step()
        assert host.done
        outputs = host.session.run().payload["flight_software_evidence_by_object"]["observer"]["outputs"]
    # No invocation during the gap can recycle the old observation. A dark frame still reaches the stack.
    assert len(outputs) == 24
    assert [
        (row["generated_at"]["ticks"], {field["name"]: field["value"] for field in row["fields"]})
        for output in outputs
        for row in output["telemetry"]
    ] == [
        (_PERIOD_NS, {"capture_tick": 0, "centroid_px": 0.5}),
        (22 * _PERIOD_NS, {"capture_tick": 21, "centroid_px": None}),
        (23 * _PERIOD_NS, {"capture_tick": 22, "centroid_px": 1.5}),
    ]
    with ReviewWorkspace.open(root) as review:
        return review.query(
            "SELECT packet_sequence, source_time_ns, delivery_time_ns, detail_json "
            "FROM fsw_input_events WHERE packet_source_id = 'observer/nose' ORDER BY packet_sequence"
        ).rows


@pytest.mark.parametrize("detail", ["standard", "full"])
def test_rejected_and_missing_exposures_leave_identical_replay_evidence(tmp_path, detail):
    tape = tmp_path / "tape"
    rows = _run(tmp_path / "live", tape, "stale", detail)
    assert {path.name for path in tape.iterdir()} == {f"{tick}.rgb8" for tick in _IMAGES}
    assert rows == _run(tmp_path / "dropped", tape, "drop", detail)
    assert rows == _run(tmp_path / "replay", tape, "replay", detail)
    for row, (tick, pixels) in zip(rows, _IMAGES.items(), strict=True):
        assert row["packet_sequence"] == tick
        assert row["source_time_ns"] == tick * _PERIOD_NS
        assert row["delivery_time_ns"] == (tick + 1) * _PERIOD_NS
        assert row["detail_json"] is not None
        evidence = json.loads(row["detail_json"])
        digest = dict(schema="camera_rgb8_digest.v1", width=2, height=1, sha256=sha256(pixels).hexdigest())
        assert evidence["payload"]["payload"] == digest
        if detail == "standard":
            assert evidence == {"payload": {"payload": digest}}
        else:
            assert evidence["packet_id"]["sequence"] == tick
            assert "$bytes_base64" not in row["detail_json"]
