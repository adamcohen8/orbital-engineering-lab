"""Read-only JSON interfaces for native prediction and holdout receipts."""

from .delivery import read_document

COMMANDS = {
    "issue-comparison": ("plan", "candidates", "calibration"),
    "compare-observations": ("issue", "observations"),
    "verify-comparison": ("issue", "observations", "result"),
    "challenge-comparison": ("reference", "trials"),
}


def add_commands(commands):
    for action, fields in COMMANDS.items():
        parser = commands.add_parser(
            action, help=action.replace("-", " ").capitalize() + " for a native observation arc"
        )
        for field in fields:
            parser.add_argument(field)
        if action == "issue-comparison":
            parser.add_argument("--calibration-sha256", required=True)
        else:
            parser.add_argument(
                "--sha256", dest="expected_sha256", required=True, help="Trusted digest of the first document"
            )
        if "observations" in fields:
            parser.add_argument("--observations-sha256", required=True)
        if "result" in fields:
            parser.add_argument("--result-sha256", required=True)


def command(action, **options):
    from .comparison import challenge_comparison, compare_observations, issue_comparison, verify_comparison

    for name in COMMANDS[action]:
        options[name] = read_document(options[name])
    return {
        "issue-comparison": issue_comparison,
        "compare-observations": compare_observations,
        "verify-comparison": verify_comparison,
        "challenge-comparison": challenge_comparison,
    }[action](**options)
