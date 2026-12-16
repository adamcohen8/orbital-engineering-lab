"""Reproduce the bounded synthetic Mars portion of study 4.

This example uses the native planetary ONP and a declared synthetic remote
Earth-station endpoint.  It is a development control, not an MRO archive
reconstruction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.estimation.mars_od import synthetic_study4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", choices=("point_mass", "gmm2b_static"), default="gmm2b_static")
    parser.add_argument("--duration", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=160001)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = synthetic_study4(gravity_model=args.gravity, duration_s=args.duration, seed=args.seed)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
