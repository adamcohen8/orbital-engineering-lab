"""Run local periodic-orbit correction and independent verification.

This example intentionally uses only OEL's public synthetic Earth--Moon
controls. It does not fetch or embed a JPL catalog response. A caller with a
permissioned, frozen response can use ``ingest_jpl_catalog`` directly and keep
its request, source digest, row identity, and rights metadata alongside the
result.
"""

from __future__ import annotations

import argparse
import json

from sim.estimation.periodic_orbits import (
    check_multiple_shooting,
    continue_family,
    correct_member,
    pseudo_arclength_continue,
    verify_member,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("L1_N", "L1_S", "L2_N", "L2_S"), default="L2_S")
    parser.add_argument("--offset-km", type=float, default=0.0)
    parser.add_argument("--continue-km", type=float, default=0.0, help="optional continuation target from the seed")
    args = parser.parse_args()

    member = correct_member(args.branch, z_offset_km=args.offset_km)
    verification = verify_member(member)
    result = {
        "member": {
            "branch": member["data"]["branch"],
            "z_offset_km": member["data"]["z_offset_km"],
            "period_s": member["data"]["period_s"],
            "closure_km": member["data"]["closure_km"],
            "closure_km_s": member["data"]["closure_km_s"],
        },
        "verification": verification,
        "multiple_shooting": check_multiple_shooting(member),
    }
    if args.continue_km:
        result["continuation"] = continue_family(args.branch, [args.offset_km, args.continue_km])
        result["pseudo_arclength"] = pseudo_arclength_continue(
            args.branch, step_km=min(abs(args.continue_km), 125.0), steps=2, direction=1 if args.continue_km > 0 else -1
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if verification["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
