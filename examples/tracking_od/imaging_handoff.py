"""Carry a filtered OEL orbit estimate into a simulated EO decision.

The fixture uses an OEL numerical truth trajectory, OEL sequential EKF
updates, a declared maneuver and outage, and OEL imaging geometry.  It is a
deterministic engineering control; the target, noise and FOV are illustrative
and do not establish operational image or orbit accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.execution.imaging_handoff import run_imaging_handoff_study, verify_imaging_handoff_report


def run(output_dir: str | Path) -> dict:
    """Run the public study and write its portable report."""

    return run_imaging_handoff_study(output_dir)


def verify(output_dir: str | Path) -> dict:
    """Verify an existing report without invoking a solver."""

    root = Path(output_dir).expanduser().resolve()
    return verify_imaging_handoff_report(root / "imaging_handoff_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    report = run(args.output_dir) if args.action == "run" else verify(args.output_dir)
    decisions = {row["case_id"]: row for row in report["decisions"]}
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "perfect_knowledge": decisions["perfect_knowledge"]["passed"],
                "estimated_knowledge": decisions["estimated_knowledge"]["passed"],
                "estimated_knowledge_extra_pass": decisions["estimated_knowledge_extra_pass"]["passed"],
                "continuous_vs_split": report["verification"]["continuous_vs_split_status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
