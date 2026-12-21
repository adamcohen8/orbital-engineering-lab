"""Command-line access to physical property fits and their pinned replay."""

from .delivery import read_document

KINDS = ("forces", "burns", "propulsion", "resources")


def add_commands(commands):
    for action, purpose in (
        ("properties", "Fit conditional physical properties"),
        ("verify-properties", "Replay a pinned physical property fit"),
    ):
        command = commands.add_parser(action, help=purpose)
        command.add_argument("kind", choices=KINDS)
        command.add_argument("request")
        if action == "verify-properties":
            command.add_argument("receipt")
            command.add_argument("--sha256", required=True)


def command(action, kind, request, receipt=None, sha256=None):
    if kind == "forces":
        from .force_properties import infer_forces as infer
        from .force_properties import verify_forces as verify
    elif kind == "burns":
        from .burn_histories import infer_burns as infer
        from .burn_histories import verify_burns as verify
    elif kind == "propulsion":
        from .propulsion_properties import infer_propulsion as infer
        from .propulsion_properties import verify_propulsion as verify
    elif kind == "resources":
        from .resource_properties import infer_resources as infer
        from .resource_properties import verify_resources as verify
    else:
        raise ValueError("Unknown property type")
    inputs = read_document(request)
    if action == "properties":
        return infer(inputs)
    valid = verify(inputs, read_document(receipt), expected_sha256=sha256)
    return dict(verified=valid, sha256=sha256, kind=kind)
