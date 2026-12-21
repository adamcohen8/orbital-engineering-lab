"""Portable analyst investigations. Only explicit issue and replay can execute science."""

from __future__ import annotations

from sim.analysis.study_lifecycle import _clone, _semantic_sha256

from . import investigation_store as store
from .investigation_contract import ANNOTATIONS, SCHEMA
from .investigation_history import history_products


def _analysis(history, requests):
    from .investigation_replay import issue

    return issue(history, requests)


def save_investigation(
    root, brief, *, reconstruction=None, expected_sha256=None, parent=None, branch=None, annotations=None, analysis=None
):
    """Publish one immutable revision. The previous receipt is required for updates and forks."""
    updates = {}
    if reconstruction is not None:
        updates = history_products(reconstruction, expected_sha256=expected_sha256)
    elif expected_sha256 is not None:
        raise ValueError("A reconstruction is required for a source pin")
    if annotations is not None:
        if not isinstance(annotations, dict) or set(annotations) - ANNOTATIONS:
            raise ValueError("Unsupported analyst annotation")
        updates.update(annotations)
    if analysis is not None:
        history = updates.get("history")
        if history is None:
            history = store.load(root, parent)["products"]["history"]
        updates.update(_analysis(history, analysis))
    if branch is None:
        branch = parent["branch"] if parent is not None else "main"
    return store.publish(root, branch, parent, _clone(brief), _clone(updates))


def _verified(root, branch="main", revision=None, expected_sha256=None):
    pin = store.locate(root, branch, revision, expected_sha256)
    return store.load(root, pin)


def inspect_investigation(root, *, branch="main", revision=None, expected_sha256=None):
    """Verify all ancestor receipts and recover the assessment without re-running analysis."""
    state = _verified(root, branch, revision, expected_sha256)
    entries = state["products"]
    h = entries["history"]
    return dict(
        schema=SCHEMA,
        pin=state["pin"],
        brief=state["brief"],
        inventory=state["inventory"],
        assessment=state["assessment"],
        object_id=h["object_id"],
        cutoff_s=h["cutoff_s"],
        counts=h["counts"],
        sources=h["source_ids"],
        claims=entries.get("claims", []),
        unfinished=[r for n in ("experiments", "trials") for r in entries.get(n, []) if r["state"] != "complete"],
        forecast=entries.get("forecast"),
        verification="integrity_only",
    )


def read_product(root, pin, product, *, offset=0, limit=100, source=None, signal=None, arc=None, run=None):
    """Retrieve selected source/segment, observable or trial rows with a stable denominator."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Invalid page bounds")
    state = store.load(root, pin)
    if product not in state["products"]:
        raise ValueError("Unknown, unavailable or stale product")
    value = state["products"][product]
    paging = dict(source=source, stream=signal, segment=arc, id=run)
    active = {k: v for k, v in paging.items() if v is not None}
    if product == "history":
        if run is not None:
            raise ValueError("Select a trial or experiment for a run ID")
        rows = value["rows"]
    elif isinstance(value, list):
        if set(active) - {"id"}:
            raise ValueError("Select history for arc, source or signal")
        rows = value
    else:
        if active or offset:
            raise ValueError("This product has no row selector")
        return value
    selected = [r for r in rows if all(r.get(k) == v for k, v in active.items())]
    return dict(
        product=product,
        sha256=state["inventory"][product]["sha256"],
        offset=offset,
        total=len(rows),
        matching=len(selected),
        rows=selected[offset : offset + limit],
    )


def compare_investigations(root, left, right):
    a, b = (store.load(root, pin) for pin in (left, right))
    return dict(
        left=left,
        right=right,
        brief_changed=a["brief"] != b["brief"],
        changes={
            k: dict(before=old, after=b["inventory"][k])
            for k, old in a["inventory"].items()
            if old != b["inventory"][k]
        },
    )


def export_investigation(root, destination, pin):
    return store.relocate(root, destination, pin)


def replay_investigation(root, pin):
    """Recompute the published physical predictions and uncertainty from the portable inputs."""
    state = store.load(root, pin)
    values = state["products"]
    if "forecast" not in values:
        raise ValueError("No current forecast to recompute")
    request = dict(
        models=values["models"]["request"], uncertainty=values["uncertainty"]["request"], forecast=values["forecast"]
    )
    result = _analysis(values["history"], request)
    for name, value in result.items():
        if _semantic_sha256(value) != state["inventory"][name]["sha256"]:
            raise ValueError(f"Scientific replay mismatch: {name}")
    return dict(pin=pin, verified=sorted(result), verification="recomputed", physical_accuracy_established=False)


def add_commands(commands):
    for name in ("save", "inspect", "read", "export", "replay", "compare"):
        parser = commands.add_parser("investigation-" + name, help=name.capitalize() + " a versioned investigation")
        parser.add_argument("root")
        if name == "save":
            parser.add_argument("request", help="Trusted local JSON brief with optional issue inputs")
            continue
        parser.add_argument("--branch", default="main")
        parser.add_argument("--revision", type=int)
        parser.add_argument("--sha256", dest="expected_sha256", required=name != "inspect")
        if name == "read":
            parser.add_argument("product")
            parser.add_argument("--limit", type=int, default=100)
            parser.add_argument("--offset", type=int, default=0)
            parser.add_argument("--arc", type=int)
            for field in ("source", "signal", "run"):
                parser.add_argument("--" + field)
        elif name == "export":
            parser.add_argument("destination")
        elif name == "compare":
            parser.add_argument("other", help="JSON file with second revision pin")


def command(action, root, **options):
    from .delivery import read_document

    if action == "investigation-save":
        request = read_document(options["request"])
        if (
            not isinstance(request, dict)
            or "brief" not in request
            or set(request)
            - {"brief", "reconstruction", "expected_sha256", "parent", "branch", "annotations", "analysis"}
        ):
            raise ValueError("Expected an investigation save request")
        return save_investigation(root, **request)
    if action == "investigation-inspect":
        return inspect_investigation(root, **options)
    pin = store.locate(root, options.pop("branch"), options.pop("revision"), options.pop("expected_sha256"))
    if action == "investigation-read":
        return read_product(root, pin, **options)
    if action == "investigation-export":
        return export_investigation(root, options["destination"], pin)
    if action == "investigation-compare":
        return compare_investigations(root, pin, read_document(options["other"]))
    if action == "investigation-replay":
        return replay_investigation(root, pin)
    raise ValueError("Unknown investigation action")
