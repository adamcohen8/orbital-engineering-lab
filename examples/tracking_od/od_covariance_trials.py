"""Run the reproducible v1.6 Earth covariance trial protocol.

The default is five physically propagated Earth-orbit regimes and 100
independent seeded members per regime.  Use a new output directory and retain
the JSON packet for solver-free review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.estimation.od_covariance_trials import run_trials


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--members", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=160000)
    args = parser.parse_args(argv)
    packet = run_trials(output_dir=args.output_dir, member_count=args.members, base_seed=args.base_seed)
    print(
        json.dumps(
            {
                "packet": str(args.output_dir / "od_covariance_trials.json"),
                "regimes": [row["regime"]["id"] for row in packet["regimes"]],
                "members_per_regime": args.members,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
