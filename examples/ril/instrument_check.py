"""Exercise a trusted local camera provider with the RIL pinhole fixture."""

import argparse
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from sim.ril.camera import MARKS_M, PERIOD_NS
from sim.ril.camera_input import Exposure
from sim.ril.instrument import VERSION, Instrument, Mailbox, Optics, Ticket

from . import optics, starter


@contextmanager
def provider(kind, editor, root, scene, model, *, project=None):
    """Create a new local channel. Caller owns the temporary root."""
    link = Mailbox(root / "camera", provider=kind, scene=scene)
    if kind == "unity":
        model = dict(radius=model["radius"], values=[v for row in model["marks"] for v in row])
    (link.directory / "model.json").write_text(json.dumps(model, allow_nan=False))
    kit = project or starter.create(kind, root / "kit")
    env = dict(os.environ, OEL_INSTRUMENT=str(link.directory), OEL_SCENE=scene)
    if kind == "godot":
        args = ["--path", kit, "--resolution", "64x64", "--disable-vsync", "--script", "res://Instrument.gd"]
    elif kind == "unity":
        args = ["-batchmode", "-projectPath", kit, "-executeMethod", "OelInstrument.Run",
                "-logFile", root / "unity.log"]
    else:
        raise ValueError("Expected godot or unity")
    with subprocess.Popen([editor, *args], env=env) as child:
        try:
            info = link.negotiate(timeout_s=120, process=child)
            yield link, info
        finally:
            link.close()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
        if child.returncode:
            raise RuntimeError(f"Camera process exited {child.returncode}")


class Fixture:
    def __init__(self, link):
        self.link = link

    def request(self, capture, matrix, *, occluded=False):
        exp = Exposure(capture.session, capture.generation, "chaser/nose", capture.tick,
                       capture.sample_ns, capture.sample_ns + PERIOD_NS)
        self.ticket = Ticket(exp, json.dumps(dict(
            v=VERSION, scene="triad", target="target", encoding="rgb8", width=320, height=240,
            focal_px=400.0, near_m=0.01, far_m=10.0, matrix=matrix[:3].ravel().tolist(), occluded=occluded,
            axes="right-down-forward", exposure_ns="0",
        )).encode())
        return "pending"

    def receive(self):
        data = self.link.exchange(self.ticket, timeout_s=10)
        return "valid", np.frombuffer(data, np.uint8).reshape(240, 320, 3), {}


def _check_review(output, receipt, events):
    """Verify the saved camera deliveries even when the flight input makes the run nonportable."""
    from sim.review import ReviewWorkspace

    if receipt.get("review_status") != "available":
        raise RuntimeError("Camera review unavailable")
    with ReviewWorkspace.open(output) as review, review.frozen_query_batch():
        if review.has_live_wal() or review.evidence_identity()["sha256"] != receipt.get("observed_sha256"):
            raise RuntimeError("Camera review identity mismatch")
        saved = review.query(
            "SELECT packet_sequence, source_time_ns, delivery_time_ns, detail_json FROM fsw_input_events "
            "WHERE object_id = 'observer' AND packet_source_id = 'observer/nose' ORDER BY packet_sequence"
        )
        review.assert_source_unchanged()
    frames = [event["payload"]["payload"] for event in events if event["packet_id"]["source_id"] == "observer/nose"]
    if saved.truncated or len(saved.rows) != 4 or len(frames) != 4:
        raise RuntimeError("Camera review delivery mismatch")
    for i, row in enumerate(saved.rows):
        detail = json.loads(row["detail_json"] or "{}")
        if (row["packet_sequence"] != i or row["source_time_ns"] != i * 250_000_000
                or row["delivery_time_ns"] != (i + 1) * 250_000_000
                or frames[i].get("schema") != "camera_rgb8_digest.v1"
                or detail.get("payload", {}).get("payload") != frames[i]):
            raise RuntimeError("Camera review delivery mismatch")


def loop(link, root, *, replay):
    """Read a body-mounted calibration target through the actual FSW queue."""
    from sim import ril

    from .camera_input import configuration

    tape = root / "frames"
    output = root / ("replay" if replay else "acquire")
    with ril.Runtime.open(configuration(output), seed=123) as owner:
        port = owner.camera_input("observer", "nose", width=320, height=240, record_to=None if replay else tape)
        sensor = Instrument(port, "observer", scene="triad", optics=Optics(offset_m=(0.0, 0.0, -0.5)))
        while not owner.done:
            if replay:
                sensor.replay(tape)
            else:
                sensor.render(link)
            owner.step()
        result = owner.session.run()
        evidence = result.payload["flight_software_evidence_by_object"]["observer"]
    status = result.summary.get("review_store_status")
    if status != "complete":
        raise RuntimeError(f"Camera review unavailable ({status})")
    _check_review(output, result.payload.get("receipt_verification") or {}, evidence["input_events"])
    if replay:
        # Another valid tape can produce the same centroid. Bind every replayed
        # frame to the original receipt and ordered acquisition digests too.
        original = root / "acquire"
        receipt = json.loads((original / "receipt_verification.json").read_bytes())
        _check_review(original, receipt, evidence["input_events"])
    rows = [(t["generated_at"]["ticks"], t["fields"][0]["value"], t["fields"][1]["value"])
            for out in evidence["outputs"] for t in out["telemetry"]]
    if len(rows) != 4 or any(ns != (i + 1) * 250_000_000 or tick != i or x is None or abs(x - 108) > 0.8
                            for i, (ns, tick, x) in enumerate(rows)):
        raise RuntimeError("Camera release or image centroid mismatch")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("godot", "unity"))
    parser.add_argument("editor", type=Path)
    args = parser.parse_args()
    marks = np.column_stack((MARKS_M, np.eye(3))).tolist()
    with tempfile.TemporaryDirectory() as temp:
        with provider(args.kind, args.editor, Path(temp), "triad", dict(radius=0.012, marks=marks)) as (link, info):
            geometry = optics.check(Fixture(link))
            releases = loop(link, Path(temp), replay=False)
        if releases != loop(None, Path(temp), replay=True):
            raise RuntimeError("Camera replay mismatch")
        print(json.dumps(dict(hello=info, geometry=geometry, verified_releases=releases), allow_nan=False))


if __name__ == "__main__":
    main()
