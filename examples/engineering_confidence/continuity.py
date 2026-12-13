"""Run a public-config phase handoff and check its initial-state parity.

This example uses the checked-in public orbital-delivery configuration. It
does not claim that restarting translation-only flight software is equivalent
to continuing every spacecraft subsystem. Fields that are not in the public
state product remain explicit resets or unavailable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sim.execution.confidence_continuity import compare_states, make_state_bundle, state_field
from sim.execution.confidence_phases import initialize, phase, select_states, verify_link

PUBLIC_CONFIG = Path("examples/configs/public_orbital_delivery.yaml")
OBJECT = "payload"
SAMPLE_INDEX = 600
INITIAL_EPOCH_JD_UTC = 2460310.75


def public_scenario() -> dict:
    """Load and minimally adapt a checked-in public scenario."""
    data = yaml.safe_load(PUBLIC_CONFIG.read_text(encoding="utf-8"))
    data["scenario_name"] = "public_continuity_consumer"
    data["scenario_description"] = "Public phase-continuity consumer"
    data["objects"]["rocket"]["enabled"] = False
    data["analysis"] = {"enabled": False}
    data["simulator"]["duration_s"] = 60.0
    data["outputs"]["review"] = {"enabled": True, "detail": "standard"}
    return data


def _bundle(producer, states):
    state = states[OBJECT]["state"]
    return make_state_bundle(
        producer_id="public_orbital_delivery/run",
        producer_sha256=states[OBJECT]["producer_sha256"],
        object_id=OBJECT,
        event_id="continuation_sample",
        epoch_s=states[OBJECT]["selection"]["time_s"],
        epoch_jd_utc=state["epoch"]["value"],
        fields={
            "position": state_field(state["values"][:3], units="km", frame="ECI"),
            "velocity": state_field(state["values"][3:], units="km/s", frame="ECI"),
            "mass": state_field(states[OBJECT]["specs"]["mass_kg"], units="kg"),
            "battery": state_field(None, units="Wh", required=False, status="unavailable"),
            "thermal": state_field(None, units="K", frame="thermal_nodes", required=False, status="unavailable"),
        },
        metadata={"reset_fields": {"flight_software": "public consumer restarts passive stack"}},
    )


def run(root: Path, *, sample_index: int = SAMPLE_INDEX) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    producer_data = yaml.safe_load(PUBLIC_CONFIG.read_text())
    producer_data["outputs"]["review"] = {"enabled": True, "detail": "standard"}
    producer = phase(root / "producer", producer_data, run=True)
    states = select_states(producer, [OBJECT], sample_index, epoch_jd_utc=INITIAL_EPOCH_JD_UTC)
    expected = _bundle(producer, states)
    consumer_data = initialize(public_scenario(), states, {OBJECT: OBJECT})
    consumer = phase(root / "consumer", consumer_data, run=True)
    verify_link(consumer, states, {OBJECT: OBJECT})
    row = consumer.rows("SELECT * FROM object_state WHERE object_id='payload' AND sample_index=0")[0]
    actual = make_state_bundle(
        producer_id="public_continuity_consumer/run",
        producer_sha256=consumer.receipt["review_sha256"],
        object_id=OBJECT,
        event_id="consumer_start",
        epoch_s=0.0,
        epoch_jd_utc=expected["handoff"]["epoch_jd_utc"],
        fields={
            "position": state_field([row[k] for k in ("pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km")], units="km", frame="ECI"),
            "velocity": state_field([row[k] for k in ("vel_x_eci_km_s", "vel_y_eci_km_s", "vel_z_eci_km_s")], units="km/s", frame="ECI"),
            "mass": state_field(row["mass_kg"], units="kg"),
        },
    )
    parity = compare_states(expected, actual, {"position": 1e-12, "velocity": 1e-12, "mass": 1e-12})
    report = dict(schema="oel.public.continuity.example.v1", expected=expected, actual=actual, parity=parity)
    (root / "continuity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def verify(root: Path) -> dict:
    report = json.loads((root / "continuity.json").read_text(encoding="utf-8"))
    if report["parity"]["status"] != "passed":
        raise ValueError("continuity parity failed")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = run(args.root) if args.action == "run" else verify(args.root)
    print(report["parity"])


if __name__ == "__main__":
    main()
