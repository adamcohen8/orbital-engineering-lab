"""Link validated, completed satellite phases for local confidence studies.

A consumer may change its task and software. Its translational initial conditions,
mass and UTC epoch must agree with the selected producer review rows.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from sim.analysis.study_lifecycle import _semantic_sha256
from sim.config import scenario_config_from_dict
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_continuity import (
    compare_states,
    consume_filtered_estimate_bundle,
    make_filtered_estimate_bundle,
    make_state_bundle,
    negotiate_state,
    validate_filtered_estimate_bundle,
    validate_state_bundle,
)
from sim.interchange.completed_runs import build_completed_run_state_product
from sim.interchange.materialization import inspect_state_materialization
from sim.review import ReviewWorkspace

COLUMNS = [f"pos_{a}_eci_km" for a in "xyz"] + [f"vel_{a}_eci_km_s" for a in "xyz"]

# These aliases keep the established phase module as the navigation point for
# linked studies while the continuity contract has its own focused owner.
build_continuity_state = make_state_bundle
check_continuity_state = validate_state_bundle
negotiate_continuity_state = negotiate_state
compare_continuity_states = compare_states
# Estimate products are exposed through the phase façade as well as their
# focused owner so linked studies do not grow a second handoff contract.
build_filtered_estimate = make_filtered_estimate_bundle
check_filtered_estimate = validate_filtered_estimate_bundle
consume_filtered_estimate = consume_filtered_estimate_bundle


class PhaseError(RuntimeError):
    """Retain an unsuccessful solver invocation separately from a physical failure."""


@dataclass(frozen=True)
class Phase:
    directory: Path
    config: dict
    receipt: dict

    def rows(self, sql):
        with ReviewWorkspace.open(self.directory) as ws:
            return ws.query(sql, max_rows=10000).rows


def phase(root, scenario, *, run):
    """Run a trusted study scenario or reopen its exact completed evidence."""
    path = root / "scenario.yaml"
    directory = root / "run"
    data = {**scenario, "outputs": {**scenario["outputs"], "output_dir": str(directory)}}
    receipt = root / "execution.json"
    if run:
        root.mkdir(parents=True, exist_ok=False)
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        with (root / "solver.log").open("w") as log:
            for flags in (["--safe-validate"], ["--validate-only"], []):
                result = subprocess.run(
                    [sys.executable, "run_simulation.py", "--config", str(path), *flags],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                if result.returncode:
                    break
        receipt.write_text(
            json.dumps(dict(code=result.returncode, stage=flags or ["simulation"], input_sha256=_semantic_sha256(data)))
        )
    status = json.loads(receipt.read_text())
    if status["input_sha256"] != _semantic_sha256(data) or yaml.safe_load(path.read_text()) != data:
        raise ValueError("Phase inputs changed")
    if status["code"]:
        raise PhaseError(f"{root.name} {status['stage']} failed with code {status['code']}")
    expected = scenario_config_from_dict(data).to_dict()
    with ReviewWorkspace.open(directory) as ws:
        (metadata,) = ws.query("SELECT config_json FROM run_metadata").rows
    if _semantic_sha256(json.loads(metadata["config_json"])) != _semantic_sha256(expected):
        raise ValueError("Phase review does not match its planned configuration")
    return Phase(
        directory,
        expected,
        dict(config_sha256=_semantic_sha256(expected), review_sha256=file_digest(directory / "review/run.sqlite")),
    )


def select_states(producer, objects, sample_index, *, epoch_jd_utc=None):
    """Select simultaneous state products, enforcing existing interchange blockers."""
    if not objects or len(set(objects)) != len(objects):
        raise ValueError("Expected distinct source objects")
    states = {}
    for obj in objects:
        path = producer.directory / "selection.json"
        product = build_completed_run_state_product(
            producer.directory,
            output_path=path,
            object_id=obj,
            selector="sample_index",
            sample_index=sample_index,
            epoch_jd_utc=epoch_jd_utc,
        )
        report = inspect_state_materialization(product, source_path=path)
        if not report["promotable"]:
            raise ValueError(f"Blocked phase input: {report['blockers']}")
        payload = product["payload"]
        if payload["source_run"]["review_db_sha256"] != producer.receipt["review_sha256"]:
            raise ValueError("Producer changed during selection")
        states[obj] = dict(
            state=payload["state"],
            specs=report["object_specs"],
            selection=payload["selection"],
            producer_sha256=producer.receipt["review_sha256"],
            object_id=obj,
        )
    return states


def initialize(scenario, states, mapping):
    """Install exact ECI states without resampling position and velocity separately."""
    if set(mapping) != set(states) or not states or len(set(mapping.values())) != len(mapping):
        raise ValueError("Expected a one-to-one phase mapping")
    scenario = deepcopy(scenario)
    epochs = set()
    for source, dest in mapping.items():
        product = states[source]
        obj = scenario["objects"][dest]
        state = product["state"]
        epoch = state["epoch"]
        if (
            product["object_id"] != source
            or not math.isfinite(epoch["value"])
            or state["frame"] != "ECI"
            or state["units"] != ["km"] * 3 + ["km/s"] * 3
            or state["component_order"] != ["x", "y", "z", "vx", "vy", "vz"]
            or epoch["format"] != "jd"
            or epoch["time_system"] != "UTC"
            or len(state["values"]) != 6
            or not all(map(math.isfinite, state["values"]))
        ):
            raise ValueError("Expected a finite Earth ECI state at a UTC epoch")
        epochs.add(
            (
                epoch["value"],
                product["producer_sha256"],
                product["selection"]["sample_index"],
                product["selection"]["time_s"],
            )
        )
        obj["initial_state"] = dict(position_eci_km=state["values"][:3], velocity_eci_km_s=state["values"][3:])
        obj["specs"] = deepcopy(product["specs"])
    if len(epochs) != 1:
        raise ValueError("Unsynchronized phase inputs")
    scenario["simulator"]["initial_jd_utc"] = epochs.pop()[0]
    return scenario


def verify_link(consumer, states, mapping):
    """Check the realized first sample as well as the requested continuation."""
    if not states or set(states) != set(mapping) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Expected a one-to-one phase mapping")
    rows = consumer.rows("SELECT * FROM object_state WHERE sample_index=0")
    for source, dest in mapping.items():
        (row,) = [r for r in rows if r["object_id"] == dest]
        state = states[source]["state"]
        if (
            consumer.config["simulator"]["initial_jd_utc"] != state["epoch"]["value"]
            or row["time_s"] != 0
            or [row[k] for k in COLUMNS] != state["values"]
            or row["mass_kg"] != states[source]["specs"]["mass_kg"]
        ):
            raise ValueError("Consumer state, epoch or mass differs from selected sample")
