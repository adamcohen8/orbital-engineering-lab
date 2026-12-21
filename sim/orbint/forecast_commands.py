"""Read-only JSON interfaces for forecast revision records."""

from .delivery import read_document

COMMANDS = {
    "issue-forecast": ("vintage", "selection", "observed", "confirmation", "plan", "pins"),
    "assess-forecast": ("issued", "delivery"),
    "correct-forecast": ("issued", "assessment", "delivery"),
    "verify-forecast": ("issued", "assessment"),
    "revise-forecast": ("parent", "assessment", "vintage", "confirmation", "plan", "pins"),
}


def add_commands(commands):
    for action, fields in COMMANDS.items():
        parser = commands.add_parser(action, help=action.replace("-", " ").capitalize() + " for a held-out arc")
        for field in fields:
            parser.add_argument(field)
        if "pins" not in fields:
            parser.add_argument("--sha256", dest="expected_sha256", required=True)
            for field in fields[1:]:
                parser.add_argument("--" + field + "-sha256", required=True)


def command(action, **options):
    from .forecast import assess_forecast, correct_forecast, issue_forecast, revise_forecast, verify_forecast

    for name in COMMANDS[action]:
        options[name] = read_document(options[name])
    return {
        "issue-forecast": issue_forecast,
        "assess-forecast": assess_forecast,
        "verify-forecast": verify_forecast,
        "correct-forecast": correct_forecast,
        "revise-forecast": revise_forecast,
    }[action](**options)
