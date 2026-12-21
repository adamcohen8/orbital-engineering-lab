"""Discover actions, index a public pass and inspect one pinned range row."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.data_io.common import digest
from sim.orbint.interface import capabilities, execute
from sim.orbint.investigation_contract import SCHEMA


def prepare(directory: Path) -> Path:
    raw = Path(__file__).with_name("public_reduced_geometric_azel_range.tdm").read_bytes()
    (directory / "pass.tdm").write_bytes(raw)
    source = dict(
        id="pass",
        file="pass.tdm",
        format="tdm",
        sha256=digest(raw),
        frame="AZEL",
        instrument="OEL-STATION",
        parents=[],
        available_s=900,
        group="pass",
        role="fit",
        errors="unknown",
        corrections="see source",
    )
    manifest = directory / "sources.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema="oel.orbint.sources.v1",
                object_id="OEL-SAT",
                epoch_utc="2000-01-01T12:00:00Z",
                gap_s=60,
                sources=[source],
            )
        )
    )
    return manifest


def run(directory: Path) -> dict:
    installed = {o["operation"] for o in capabilities()["operations"] if o["available"]}

    def call(name, **inputs):
        if name not in installed:
            raise RuntimeError(f"Missing operation {name}")
        response = execute(name, inputs=inputs, full=True)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response["result"]

    source = str(prepare(directory))
    discovery = call("inspect_observations", source=source, cutoff_s=900)
    history = call("reconstruct_history", source=source, cutoff_s=900)
    brief = dict(
        schema=SCHEMA,
        question="Which ranges have arrived?",
        decision="Inspect only",
        scope="One synthetic pass",
        author="Example",
        budget="One pass, no fits",
        open_questions=["Station calibration"],
        next_test="Check an independent pass.",
    )
    root = str(directory / "record")
    pin = call("save_investigation", root=root, brief=brief, reconstruction=history, expected_sha256=history["sha256"])
    page = call("read_product", root=root, pin=pin, product="history", signal="RANGE", limit=1)
    return dict(readiness=discovery["readiness"], pin=pin, page=page)


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        print(json.dumps(run(Path(scratch)), indent=2))
