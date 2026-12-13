"""Bounded matched design-reversal examples.

The atmospheric command runs the real coupled OEL atmospheric solver.  The
imaging helper consumes already retained delivery records so it never invents
an observation or reruns a producer while comparing policies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.analysis.aero_mission import run_case, validate_case
from sim.analysis.confidence_reversal import explore, reversal_plan, verify_reversal

ATMOSPHERIC_REQUIREMENTS = [
    dict(id="plane", metric="plane_error_deg", operator="less_than_or_equal", limit=0.01, units="deg"),
]


def atmospheric_plan():
    return reversal_plan(
        axes=[
            dict(parameter_path="mass_kg", units="kg", values=[210.0, 211.0], width=0.5),
            dict(parameter_path="target_deg", units="deg", values=[0.2, 0.3, 0.4], width=0.05),
        ],
        alternatives=[
            dict(id="direct", description="direct propulsion baseline"),
            dict(id="hybrid", description="atmospheric hybrid"),
        ],
        requirements=ATMOSPHERIC_REQUIREMENTS,
        objective=dict(metric="fuel_kg", units="kg", sense="minimize"),
        source=dict(study="atmospheric-flight-reversal", vehicle="coupled-engineering-entry-case", fidelity="full"),
        max_calls=20,
        max_depth=0,
        practical_tie=0.05,
        holdouts=[{"mass_kg": 210.5, "target_deg": 0.35}],
        numerical=dict(
            levels=[
                dict(label="base", value=1.0),
                dict(label="half", value=0.5),
                dict(label="quarter", value=0.25),
            ],
            objective_tolerance=0.05,
        ),
    )


def _atmospheric_case(name, point, *, step_scale=1.0):
    from examples.coupled_engineering.atmospheric_flight import _case_config

    config = validate_case(
        _case_config(
            name,
            "full",
            mass_kg=point["mass_kg"],
            target_deg=point["target_deg"],
            step_scale=step_scale,
        )
    )
    result = run_case(config)
    summary = result["summary"]
    return dict(
        status="completed" if summary.get("status") == "completed" else "uncertain",
        reason=summary.get("decision", summary.get("status")),
        regime="full-atmospheric",
        evidence={
            "plane_error_deg": {"value": summary.get("plane_error_deg"), "units": "deg"},
            "fuel_kg": {"value": summary.get("fuel_kg"), "units": "kg"},
        },
        config_hash=summary.get("config_sha256"),
    )


def atmospheric_runner(name, point):
    return _atmospheric_case(name, point)


def atmospheric_numerical_runner(name, point, level):
    """Run the matched atmospheric case at a declared step scale."""

    return _atmospheric_case(name, point, step_scale=level["value"])


def imaging_plan():
    """Compare two policies from retained delivery evidence.

    A caller supplies the runner below with records from a completed scheduled
    resources study.  The engine does not treat an absent delivery as zero.
    """
    return reversal_plan(
        axes=[dict(parameter_path="deadline_s", units="s", values=[90.0, 100.0], width=0.5)],
        alternatives=[
            dict(id="nominal", description="nominal schedule"),
            dict(id="power_save", description="power-limited schedule"),
        ],
        requirements=[
            dict(
                id="delivery",
                metric="delivered_bytes",
                operator="greater_than_or_equal",
                limit=90_000_000,
                units="bytes",
            )
        ],
        objective=dict(metric="residual_bytes", units="bytes", sense="minimize"),
        source=dict(study="imaging-policy-reversal", evidence="retained-scheduled-resources"),
        max_calls=16,
        max_depth=5,
        practical_tie=1.0,
        holdouts=[{"deadline_s": 95.0}],
    )


def retained_imaging_runner(records):
    """Return a bound runner over a mapping keyed by (alternative, deadline)."""

    def runner(name, point):
        try:
            row = records[(name, float(point["deadline_s"]))]
        except KeyError as exc:
            return dict(status="uncertain", reason=f"missing retained row: {exc}")
        if not isinstance(row, dict) or row.get("status") != "completed":
            return dict(status="uncertain", reason=str(row.get("reason", "retained row unavailable")))
        return dict(
            status="completed",
            regime="retained-imaging",
            evidence={
                "delivered_bytes": {"value": row["delivered_bytes"], "units": "bytes"},
                "residual_bytes": {"value": row["residual_bytes"], "units": "bytes"},
            },
            config_hash=row.get("config_hash"),
        )

    return runner


def run_atmospheric(output: Path):
    plan = atmospheric_plan()
    packet = explore(plan, atmospheric_runner, atmospheric_numerical_runner)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output / "reversal.json").write_text(json.dumps(packet, indent=2) + "\n")
    assert verify_reversal(packet, expected_plan_sha256=plan["plan_sha256"]) == packet
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packet = run_atmospheric(args.output)
    print(json.dumps(packet["coverage"], sort_keys=True))


if __name__ == "__main__":
    main()
