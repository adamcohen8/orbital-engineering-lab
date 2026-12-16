"""Run the physically connected Earth escape, Mars transfer and insertion control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.estimation.earth_mars_physical_transfer import run_physical_transfer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the portable physical-transfer evidence packet")
    args = parser.parse_args()
    packet = run_physical_transfer()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(packet, indent=2) + "\n")
    summary = {
        "schema": packet["schema"],
        "arrival_position_error_km": packet["validation"]["arrival_position_error_km"],
        "post_insertion_radius_km": packet["validation"]["post_insertion_radius_km"],
        "post_insertion_specific_energy_km2_s2": packet["validation"]["post_insertion_specific_energy_km2_s2"],
        "bound_mars_orbit": packet["validation"]["bound_mars_orbit"],
        "status": packet["validation"]["status"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
