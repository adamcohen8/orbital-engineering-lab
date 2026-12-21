"""An open two-station challenge with a schedule fixed before revealing ranges."""

from __future__ import annotations

import runpy
from pathlib import Path

from sim.orbint.change_forecast import issue_changes
from sim.orbint.delivery import delivery_packet, select_snapshot


def study(fault="quiet"):
    fixture = runpy.run_path(str(Path(__file__).with_name("maneuver_tracking.py")))
    p = fixture["maneuver_problem"](fault=fault)
    p.pop("maneuver_control")
    p.update(analysis_mode="continuous", fit_through_s=360.0)
    archive = delivery_packet(
        p,
        available_s={r["measurement_id"]: r["time_s"] for r in p["measurements"]},
        model_available_s=0.0,
        independent_epochs=True,
    )
    design = dict(
        schedule=[dict(measurement_id=f"{s}-{t}", station_id=s, time_s=t) for t in range(150, 346, 15) for s in "AB"],
        stations=[dict(station_id=s, group=s, shared_sigma_km=0.0003) for s in "AB"],
        hypotheses=[
            dict(id="passive", kind="passive"),
            dict(id="change", kind="impulse", at_s=180.0, delta_v_km_s=[-0.002, 0.001, 0.001]),
            dict(id="timing", kind="clock", station_id="A", at_s=180.0, offset_s=0.008),
            dict(id="bias", kind="calibration", station_id="A", at_s=180.0, offset_km=0.08),
        ],
        min_margin_nats=5.0,
        min_upper_tail=0.001,
    )
    return select_snapshot(archive, cutoff_s=75.0), design, select_snapshot(archive, cutoff_s=360.0)


def generate(fault="quiet"):
    from sim.orbint.change_analysis import assess_changes

    early, design, later = study(fault)
    issued = issue_changes(early, design, expected_sha256=early["sha256"])
    return assess_changes(issued, later, expected_sha256=issued["sha256"], later_sha256=later["sha256"])
