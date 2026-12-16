"""Run the public held-out optical recovery exercise.

Usage::

    python examples/tracking_od/optical_recovery_exercise.py /tmp/oel-optical

The output contains two fresh synthetic cases and labels Juice, TESS, and
Orion as historical regression references only.  No restricted mission data is
read by this example.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.estimation.optical_recovery_exercise import run_public_exercise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="outputs/tracking_od/optical_recovery_exercise",
        help="directory for the exercise evidence",
    )
    args = parser.parse_args()
    result = run_public_exercise(Path(args.output_dir))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
