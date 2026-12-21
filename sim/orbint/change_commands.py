"""CLI dispatch for orbital feature and change evidence."""

from .delivery import read_document


def add_commands(commands):
    for name, desc in (
        ("features", "Derive orbital features on a supplied EME2000 history"),
        ("changes", "Find supported residual changes on a discovery arc"),
        ("score-changes", "Match frozen detections against independent event windows"),
    ):
        commands.add_parser(name, help=desc).add_argument("request")
    issue = commands.add_parser("issue-changes", help="Freeze alternatives on a trusted early tracking snapshot")
    issue.add_argument("snapshot")
    issue.add_argument("design")
    issue.add_argument("--sha256", required=True)
    assess = commands.add_parser("assess-changes", help="Compare frozen range forecasts on later data")
    assess.add_argument("issued")
    assess.add_argument("later")
    assess.add_argument("--sha256", required=True)
    assess.add_argument("--later-sha256", required=True)


def command(action, **options):
    if action == "issue-changes":
        from .change_forecast import issue_changes

        return issue_changes(
            read_document(options["snapshot"]), read_document(options["design"]), expected_sha256=options["sha256"]
        )
    if action == "assess-changes":
        from .change_analysis import assess_changes

        return assess_changes(
            read_document(options["issued"]),
            read_document(options["later"]),
            expected_sha256=options["sha256"],
            later_sha256=options["later_sha256"],
        )
    request = read_document(options["request"])
    if action == "features":
        from .orbital_features import orbital_features

        if not isinstance(request, dict) or "frame_context" in request:
            raise ValueError("Use embedded features with default Earth frames at the CLI")
        return orbital_features(request)
    from .change_timeline import detect_changes, score_changes

    return {"changes": detect_changes, "score-changes": score_changes}[action](request)
