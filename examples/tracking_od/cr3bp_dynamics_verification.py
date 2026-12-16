"""Run the public Earth--Moon CR3BP dynamics verification packet.

This example uses only checked-in synthetic controls.  It prints a JSON report
that a second analyst can inspect without any private validation asset.  A
JPL periodic-orbit record can be checked separately with
``compare_system_constants`` and the same independent variational helper.
"""

from __future__ import annotations

import argparse
import json

from sim.dynamics.orbit.cr3bp_verification import verify_cr3bp_dynamics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        default="l1_northern_large",
        choices=("l1_northern_large", "l2_nrho_southern", "l1_northern"),
        help="public rotating-barycentric control seed",
    )
    parser.add_argument(
        "--variational-duration-s",
        type=float,
        default=1800.0,
        help="duration for composition and independent variational checks",
    )
    parser.add_argument(
        "--stability-periods",
        type=float,
        default=2.0,
        help="number of fixture periods for the finite-state stability stress (0 disables it)",
    )
    parser.add_argument(
        "--no-closure",
        action="store_true",
        help="skip the corrected-seed one-period closure and Floquet calculation",
    )
    args = parser.parse_args()
    report = verify_cr3bp_dynamics(
        args.seed,
        variational_duration_s=args.variational_duration_s,
        closure=not args.no_closure,
        stability_periods=args.stability_periods,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
