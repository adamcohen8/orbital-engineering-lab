"""Inspect orbital evidence and compare conditional forecasts. All times are elapsed seconds."""

import argparse
import json

from . import (
    change_commands,
    comparison_commands,
    forecast_commands,
    history,
    interface_cli,
    inventory,
    investigation,
    policy_commands,
    property_commands,
    reconstruct,
    residual_samples,
)
from .delivery import read_document, select_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pair = commands.add_parser("pair", help="What happened between two satellites? Compare two catalog manifests.")
    pair.add_argument("first", help="First object's sources.v1 manifest")
    pair.add_argument("second", help="Reference object's sources.v1 manifest")
    pair.add_argument("--start-s", type=float, required=True, help="Inclusive start in elapsed SI seconds")
    pair.add_argument("--end-s", type=float, required=True, help="Exclusive end, up to 10 days")
    pair.add_argument("--cutoff-s", type=float, required=True, help="Archive availability cutoff at or after end")
    pair.add_argument("--clock", choices=("collection", "publication", "receipt"), default="collection")
    pair.add_argument("--max-age-s", type=float, default=86400, help="Maximum absolute fit age, default 24 hours")
    pair.add_argument(
        "--screen-age-s",
        type=float,
        help="Also screen fast passes. Set explicit maximum absolute fit age in seconds (up to 96 h for sensitivity only).",
    )
    pair.add_argument(
        "--within-km",
        type=float,
        help="Count consecutive hourly samples within this distance across all three fit choices",
    )
    pair.add_argument("--full", action="store_true", help="Include hourly rows, fit IDs and support times")
    interface_cli.add_commands(commands)
    investigation.add_commands(commands)
    change_commands.add_commands(commands)
    comparison_commands.add_commands(commands)
    forecast_commands.add_commands(commands)
    property_commands.add_commands(commands)
    policy_commands.add_commands(commands)
    ledger = commands.add_parser("reconstruct", help="Reconcile pinned native files and their ancestry")
    ledger.add_argument("source")
    ledger.add_argument("--cutoff-s", type=float)
    ledger.add_argument("--sha256", dest="expected_sha256", help="Require this reconstruction digest")
    ledger.add_argument("--summary", action="store_true")
    search = commands.add_parser(
        "discover", help="Search a trusted Cartesian snapshot and freeze both forecast windows"
    )
    search.add_argument("snapshot")
    search.add_argument("plan")
    search.add_argument("--sha256", help="Pin the discovery snapshot")
    for name, description in (
        ("rank", "Score selection before confirmation arrives"),
        ("confirm", "Check the pinned ranking against reserved observations"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("discovered")
        if name == "confirm":
            command.add_argument("ranking")
            command.add_argument("--summary", action="store_true")
        command.add_argument("later")
        command.add_argument(
            "--sha256", required=True, help="Original discovery digest" if name == "rank" else "Original ranking digest"
        )
    issue_parser = commands.add_parser("issue", help="Run ONP on a trusted discovery snapshot and freeze predictions")
    issue_parser.add_argument("snapshot")
    issue_parser.add_argument("design")
    issue_parser.add_argument("--sha256", help="Pin the discovery snapshot")
    score_parser = commands.add_parser("score", help="Score pinned forecasts on a later snapshot without refitting")
    score_parser.add_argument("issued")
    score_parser.add_argument("later")
    score_parser.add_argument("--sha256", required=True, help="Original issue digest")
    score_parser.add_argument("--later-sha256")
    score_parser.add_argument("--summary", action="store_true")
    select = commands.add_parser("select", help="Select a tracking snapshot before fitting")
    select.add_argument("source")
    select.add_argument("--cutoff-s", type=float, required=True)
    select.add_argument("--sha256", dest="expected_sha256", help="Require this evaluator archive digest")
    select.add_argument("--problem-only", action="store_true", help="Emit only the continuous OD problem")
    for name, help_text in [
        ("inventory", "Index regular files without executing inputs"),
        ("inspect", "Summarize a verified OD ledger or review packet"),
        ("query", "Include states, covariance, observations and decisions"),
        ("samples", "Export one residual component for visualization"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("source")
        command.add_argument("--gap-s", type=float, required=True, help="Split gaps longer than this threshold")
        if name == "inventory":
            continue
        command.add_argument("--solution", choices=["filtered", "smoothed", "forecast", "batch"])
        command.add_argument("--snapshot-sha256", help="Pin the delivery clock separately from the ledger")
        command.add_argument("--snapshot", help="Verify a delivery snapshot against the complete revision")
        command.add_argument("--original", help="Verify and link rows in the complete tracking input JSON")
        command.add_argument("--index", type=int, help="Pin a continuous OD revision")
        command.add_argument("--sha256", dest="expected_sha256", help="Require this manifest or review packet digest")
        command.add_argument("--start-s", type=float)
        command.add_argument("--end-s", type=float)
        command.add_argument("--station", help="Select observations only, leaving orbital estimates unchanged")
        if name == "samples":
            command.add_argument("--component", required=True)
    options = vars(parser.parse_args(argv))
    action = options.pop("action")
    if action in ("call", "capabilities"):
        return interface_cli.command(action, **options)
    try:
        if action == "pair":
            from .catalog_pair import catalog_pair

            full = options.pop("full")
            packet = catalog_pair(**options)
            print(
                json.dumps(
                    packet if full else dict(packet["data"]["summary"], full_sha256=packet["sha256"]), allow_nan=False
                )
            )
            return 0
        if action.startswith("investigation-"):
            value = investigation.command(action, **options)
        elif action in ("features", "changes", "score-changes", "issue-changes", "assess-changes"):
            value = change_commands.command(action, **options)
        elif action in forecast_commands.COMMANDS:
            value = forecast_commands.command(action, **options)
        elif action in comparison_commands.COMMANDS:
            value = comparison_commands.command(action, **options)
        elif action in policy_commands.COMMANDS:
            value = policy_commands.command(action, **options)
        elif action in ("properties", "verify-properties"):
            value = property_commands.command(action, **options)
        elif action == "reconstruct":
            value = reconstruct(**options)
        elif action == "discover":
            from .discovery import discover

            value = discover(
                read_document(options["snapshot"]), read_document(options["plan"]), expected_sha256=options["sha256"]
            )
        elif action == "rank":
            from .discovery import rank

            value = rank(
                read_document(options["discovered"]), read_document(options["later"]), expected_sha256=options["sha256"]
            )
        elif action == "confirm":
            from .discovery import confirm

            value = confirm(
                read_document(options["discovered"]),
                read_document(options["ranking"]),
                read_document(options["later"]),
                expected_sha256=options["sha256"],
            )
            if options["summary"]:
                value = value["summary"]
        elif action == "issue":
            from .competition import issue

            value = issue(
                read_document(options["snapshot"]), read_document(options["design"]), expected_sha256=options["sha256"]
            )
        elif action == "score":
            from .competition import score

            value = score(
                read_document(options["issued"]),
                read_document(options["later"]),
                expected_sha256=options["sha256"],
                later_sha256=options["later_sha256"],
            )
            if options["summary"]:
                value = value["summary"]
        elif action == "select":
            packet = select_snapshot(
                read_document(options["source"]),
                cutoff_s=options["cutoff_s"],
                expected_sha256=options["expected_sha256"],
            )
            value = packet["data"]["problem"] if options["problem_only"] else packet
        elif action == "inventory":
            value = inventory(options["source"], gap_s=options["gap_s"])
        elif action == "samples":
            value = residual_samples(**options)
        else:
            value = history(**options, detail=action == "query")
        print(json.dumps(value, allow_nan=False, indent=2))
    except (ValueError, TypeError, OSError, KeyError, IndexError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
