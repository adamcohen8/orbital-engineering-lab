"""Run the public v1.7 J1--J5 integrated ORBINT teaching fixtures.

The default ``prepare`` command emits an analyst packet containing only the
as-of history and frozen plan.  ``run`` is an evaluator-side qualification
convenience; it does not turn the public J5 teaching replica into a live blind
score.  Packets and run bundles can be replayed from their sealed receipts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sim.orbint.integrated_investigations import (
    STUDY_IDS,
    list_studies,
    prepare,
    replay,
    run,
    submit_blind,
    unlock_blind,
)


def _read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="list J1--J5 public fixtures")
    for action in ("prepare", "run"):
        command = sub.add_parser(action, help=f"{action} one public fixture")
        command.add_argument("study_id", choices=STUDY_IDS)
        command.add_argument("--mode", choices=("targeted", "brute_force"), default="targeted")
        command.add_argument("--seed", type=int, default=170)
        command.add_argument("--controls", action="store_true", help="also execute the declared matched control")
    replay_command = sub.add_parser("replay", help="replay a packet or run JSON document")
    replay_command.add_argument("document", type=Path)
    submit_command = sub.add_parser("submit-blind", help="bind a J5 submission without unlocking evidence")
    submit_command.add_argument("packet", type=Path)
    submit_command.add_argument("submission", type=Path)
    unlock_command = sub.add_parser("unlock-blind", help="unlock a receipt-bound J5 submission")
    unlock_command.add_argument("packet", type=Path)
    unlock_command.add_argument("submission", type=Path)
    args = parser.parse_args(argv)
    if args.action == "list":
        result = list_studies()
    elif args.action == "prepare":
        result = prepare(args.study_id, mode=args.mode, seed=args.seed)
    elif args.action == "run":
        result = run(args.study_id, mode=args.mode, seed=args.seed, controls=args.controls)
    elif args.action == "replay":
        result = replay(_read(args.document))
    elif args.action == "submit-blind":
        result = submit_blind(_read(args.packet), _read(args.submission))
    else:
        result = unlock_blind(_read(args.packet), _read(args.submission))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
