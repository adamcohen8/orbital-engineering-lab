"""Read-only JSON contract for issue, replay, selection and confirmation."""

from .delivery import read_document

COMMANDS = {
    "inspect-models": ("snapshot", "request"),
    "issue-models": ("snapshot", "request"),
    "verify-models": ("snapshot", "request", "issue"),
    "rank-models": ("issue", "selection"),
    "confirm-models": ("issue", "ranking", "later"),
}


def add_commands(commands):
    for action, fields in COMMANDS.items():
        parser = commands.add_parser(
            action, help=f"{action.replace('-', ' ').capitalize()} for a Cartesian policy study"
        )
        for field in fields:
            parser.add_argument(field)
        if action != "inspect-models":
            parser.add_argument("--sha256", required=True)
        if action == "rank-models":
            parser.add_argument("--selection-sha256", required=True, help="Trusted selection snapshot digest")
        if action == "confirm-models":
            parser.add_argument("--later-sha256", required=True, help="Trusted confirmation snapshot digest")


def command(action, **options):
    from .hypotheses import confirm_models, inspect_models, issue_models, rank_models, verify_models

    handlers = {
        "inspect-models": inspect_models,
        "issue-models": issue_models,
        "rank-models": rank_models,
        "confirm-models": confirm_models,
        "verify-models": verify_models,
    }
    args = {name: read_document(options[name]) for name in COMMANDS[action]}
    if "sha256" in options:
        args["expected_sha256"] = options["sha256"]
    for pin in ("selection_sha256", "later_sha256"):
        if pin in options:
            args[pin] = options[pin]
    result = handlers[action](**args)
    if action == "verify-models":
        return dict(verified=result, sha256=options["sha256"])
    return result
