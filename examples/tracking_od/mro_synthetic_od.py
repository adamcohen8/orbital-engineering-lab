"""Run the public Mars-centered OD model-closure control."""

from __future__ import annotations

import argparse
import json

from sim.estimation.mro_study import synthetic_mars_cartesian_od


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=240.0)
    parser.add_argument("--fit-end-s", type=float, default=120.0)
    parser.add_argument("--sample-step-s", type=float, default=30.0)
    args = parser.parse_args()
    result = synthetic_mars_cartesian_od(
        duration_s=args.duration_s,
        fit_end_s=args.fit_end_s,
        sample_step_s=args.sample_step_s,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
