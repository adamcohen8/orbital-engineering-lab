"""Small launcher adapter. Keep existing orbint subcommands and raw products intact."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sim.data_io.common import json_bytes, publish, strict_json
from sim.data_io.contracts import MAX_BYTES

from .delivery import read_document


def add_commands(commands):
    catalog = commands.add_parser("capabilities", help="Discover installed investigation operations and inputs")
    catalog.add_argument("operation", nargs="?")
    call = commands.add_parser("call", help="Run one explicit, versioned investigation action")
    call.add_argument("request", help="JSON request path or - for stdin")
    call.add_argument("--full", action="store_true", help="Include the complete result in stdout")
    call.add_argument("--save", type=Path, help="Publish a new owner document and a receipt")
    for parser in (catalog, call):
        parser.add_argument("--read-only", action="store_true", help="Disallow computation, writes and publication")


def _request(path):
    if path != "-":
        return read_document(path)
    raw = sys.stdin.read(MAX_BYTES + 1)
    if len(raw.encode()) > MAX_BYTES:
        raise ValueError("Request too large")
    return strict_json(raw)


def command(action, *, read_only, operation=None, request=None, full=False, save=None):
    from .interface import _failure, _summary, capabilities, invoke

    try:
        if action == "capabilities":
            response = capabilities(operation, read_only=read_only)
        elif save is not None and read_only:
            response = _failure(None, "read_only", "Cannot publish results under the read-only profile")
        else:
            if save is not None:
                for dest in (save, save.with_name(save.name + ".receipt.json")):
                    if dest.exists() or dest.is_symlink():
                        raise ValueError("Choose an unused output and receipt path")
            response = invoke(_request(request), read_only=read_only, full=full or save is not None)
            if save is not None and response["ok"]:
                result = response["result"]
                try:
                    publish(
                        save,
                        json_bytes(result),
                        receipt=dict(
                            operation=response["operation"],
                            request_sha256=response["request_sha256"],
                            document_sha256=response["evidence"]["sha256"],
                            simulation_executed=None,
                            mode=response["mode"],
                        ),
                    )
                    response["evidence"]["path"] = str(save)
                except (ValueError, OSError) as exc:
                    # Keep the handle visible even if publication lost a race.
                    response.update(
                        ok=False,
                        publication_error=str(exc),
                        correction="Reconcile the operation before retrying publication.",
                    )
                if not full:
                    response["result"] = _summary(result)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        response = _failure(operation, "invalid_input", exc)
    print(json.dumps(response, allow_nan=False, sort_keys=True))
    return 0 if response.get("ok", True) else 2
