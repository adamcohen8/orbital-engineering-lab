"""Run the public six-phase Earth--Sun--Mars OD continuity control.

The default replay is deliberately short.  Pass ``--long`` for the 30-day
origin-switch consistency pilot; it is not a full-duration flight transfer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.estimation.earth_mars_transfer import (
    build_transfer_fixture,
    run_earth_mars_transfer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="run the 30-day consistency pilot")
    parser.add_argument("--mode", choices=("uninterrupted", "checkpointed", "revised"), default="uninterrupted")
    parser.add_argument("--output", type=Path, help="write the portable JSON evidence packet")
    args = parser.parse_args()
    result = run_earth_mars_transfer(build_transfer_fixture(full_duration=args.long), mode=args.mode)
    packet = result.to_dict()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(packet, indent=2) + "\n")
    print(
        json.dumps(
            {
                "schema": packet["schema"],
                "mode": packet["mode"],
                "duration_s": packet["spec"]["duration_s"],
                "phases": len(packet["phases"]),
                "withheld_final_observation": packet["validation"]["withheld_final_observation"],
                "validation": packet["validation"]["status"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
