"""CLI for a durable single-spacecraft OD operations ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import OperationError, OperationLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    issue = commands.add_parser("issue", help="ingest observations and issue a gated orbit product")
    issue.add_argument("problem", type=Path)
    issue.add_argument("--ledger", type=Path, required=True)
    issue.add_argument("--policy", type=Path, required=True, help="JSON quality policy")
    issue.add_argument("--forecast-times-s", type=float, nargs="*", default=None)
    issue.add_argument("--issued-at-s", type=float)
    issue.add_argument("--append", action="store_true")
    issue.add_argument("--label", default="scheduled_update")
    revise = commands.add_parser("revise", help="publish a late-data revision")
    revise.add_argument("problem", type=Path)
    revise.add_argument("--ledger", type=Path, required=True)
    revise.add_argument("--parent-sha256", required=True)
    revise.add_argument("--reason", required=True)
    revise.add_argument("--policy", type=Path, required=True, help="JSON quality policy")
    revise.add_argument("--forecast-times-s", type=float, nargs="*", default=None)
    revise.add_argument("--issued-at-s", type=float)
    resume = commands.add_parser("resume", help="resume one interrupted operation")
    resume.add_argument("--ledger", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="inspect the current operation and disposition")
    inspect.add_argument("--ledger", type=Path, required=True)
    verify = commands.add_parser("verify", help="verify operation ancestry and receipts")
    verify.add_argument("--ledger", type=Path, required=True)
    replay = commands.add_parser("replay", help="replay the numerical current vintage")
    replay.add_argument("--ledger", type=Path, required=True)
    replay.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        ledger = OperationLedger(args.ledger)
        if args.command == "issue":
            payload = ledger.issue(
                json.loads(args.problem.read_text()),
                append=args.append,
                policy=json.loads(args.policy.read_text()),
                forecast_times_s=args.forecast_times_s,
                issued_at_s=args.issued_at_s,
                label=args.label,
            )
        elif args.command == "revise":
            payload = ledger.revise(
                json.loads(args.problem.read_text()),
                parent_sha256=args.parent_sha256,
                reason=args.reason,
                policy=json.loads(args.policy.read_text()),
                forecast_times_s=args.forecast_times_s,
                issued_at_s=args.issued_at_s,
            )
        elif args.command == "resume":
            payload = ledger.resume()
        elif args.command == "inspect":
            payload = ledger.inspect()
        elif args.command == "verify":
            payload = ledger.verify()
        else:
            payload = ledger.replay(args.output_dir)
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, OperationError, ValueError) as exc:
        print(f"od-operations: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
