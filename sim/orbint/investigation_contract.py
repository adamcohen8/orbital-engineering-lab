"""Analyst-visible products and their scientific dependencies, in topological order."""

from __future__ import annotations

from sim.analysis.study_lifecycle import _identifier, _required_text, _resolve_json_pointer, _semantic_sha256

from .intake import seconds
from .investigation_history import validate_projection

SCHEMA = "oel.orbint.investigation.v1"
# A new producer requires both a projection and replay tests before admission.
DEPS = {
    "sources": (),
    "history": ("sources",),
    "design": (),
    "knowledge": (),
    "arcs": (),
    "models": ("history",),
    "calibration": (),
    "uncertainty": ("models", "calibration"),
    "forecast": ("models", "uncertainty", "design"),
    "opportunities": ("forecast",),
    "search": ("design",),
    "concepts": ("design",),
    "trials": ("search", "concepts", "history"),
    "experiments": ("design", "history"),
    "visualizations": ("history",),
    "claims": (),
}
PRODUCTS = tuple(DEPS)
ANNOTATIONS = {"calibration", "design", "search", "concepts", "trials", "experiments", "visualizations", "claims"}
FUTURE = {"knowledge", "arcs", "opportunities"}


def _exact(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise ValueError(f"Expected fields {fields}")


def _text(value):
    if len(_required_text(value, "analyst text")) > 4096 or not value.isprintable():
        raise ValueError("Expected printable, bounded analyst text")


def _strings(values):
    if not isinstance(values, list):
        raise ValueError("Expected a list")
    for value in values:
        _text(value)


def _brief(brief):
    _exact(brief, "schema question decision scope author budget open_questions next_test")
    if brief["schema"] != SCHEMA:
        raise ValueError("Unexpected investigation schema")
    for key in ("question", "decision", "scope", "author", "budget", "next_test"):
        _text(brief[key])
    _strings(brief["open_questions"])


def _ids(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected at least one record")
    ids = set()
    for row in rows:
        key = _identifier(row["id"], "record", step=True)
        if key in ids or key != row["id"]:
            raise ValueError("Duplicate or invalid record ID")
        ids.add(key)
    return ids


def _citations(rows):
    for row in rows:
        yield from row["evidence"]
        yield from row["counterevidence"]


def _citation(citation, products):
    _exact(citation, "product pointer")
    name = citation["product"]
    ptr = citation["pointer"]
    if name not in products or name == "claims" or not isinstance(ptr, str) or not ptr.startswith("/"):
        raise ValueError("Missing or cyclic claim reference")
    _resolve_json_pointer(products[name], ptr, "citation")


def _validate(name, value, products):
    if name == "design":
        _exact(value, "hypotheses assumptions bounds split stopping rejection")
        _strings(value["hypotheses"])
        _strings(value["assumptions"])
        for key in ("bounds", "split", "stopping", "rejection"):
            _text(value[key])
    elif name == "calibration":
        _exact(value, "id available_s scope")
        _text(value["id"])
        _text(value["scope"])
        if seconds(value["available_s"]) > products["history"]["cutoff_s"]:
            raise ValueError("Calibration unavailable at issue")
    elif name == "search":
        _exact(value, "mode registry budget reserve")
        if value["mode"] not in ("targeted", "brute_force"):
            raise ValueError("Unknown search mode")
        for text in value.values():
            _text(text)
    elif name == "concepts":
        _ids(value)
        for r in value:
            _exact(r, "id mechanism disposition reason")
            for x in r.values():
                _text(x)
    elif name in ("trials", "experiments"):
        _ids(value)
        concept_ids = None
        for r in value:
            fields = "id state seed cost reason"
            if name == "trials":
                fields += " concept"
                concept = r["concept"]
                # Every trial in this product refers to the same revision of the concepts.
                if concept_ids is None:
                    concept_ids = _ids(products["concepts"])
                if concept not in concept_ids:
                    raise ValueError("Unknown concept")
            _exact(r, fields)
            if r["state"] not in ("planned", "failed", "abandoned", "complete", "interrupted"):
                raise ValueError("Unknown run state")
            if type(r["seed"]) is not int or r["seed"] < 0:
                raise ValueError("Expected a nonnegative seed")
            _text(r["cost"])
            _text(r["reason"])
    elif name == "visualizations":
        _ids(value)
        for r in value:
            _exact(r, "id selection reason")
            _text(r["reason"])
            if not isinstance(r["selection"], list) or not r["selection"]:
                raise ValueError("Empty history selection")
            for pointer in r["selection"]:
                _citation(dict(product="history", pointer=pointer), products)
    elif name == "claims":
        current = _ids(value)
        for r in value:
            _exact(r, "id level statement evidence counterevidence limitations disposition supersedes")
            for key in ("level", "statement", "limitations", "disposition"):
                _text(r[key])
            if not isinstance(r["evidence"], list) or not r["evidence"] or not isinstance(r["counterevidence"], list):
                raise ValueError("Cite evidence and declare contrary evidence")
            _strings(r["supersedes"])
            if current.intersection(r["supersedes"]):
                raise ValueError("Claims can only supersede earlier claim IDs")
            for cite in _citations([r]):
                _citation(cite, products)
    elif name == "forecast":
        _exact(value, "cutoff_s horizon_s falsifier limits")
        seconds(value["horizon_s"], positive=True)
        seconds(value["cutoff_s"])
        _text(value["falsifier"])
        _text(value["limits"])
    elif name in ("models", "uncertainty"):
        _exact(value, "request result")
        if not isinstance(value["request"], dict) or not isinstance(value["result"], dict):
            raise ValueError("Expected a request and its computed result")
    elif name in FUTURE:
        raise ValueError("Product lacks an analyst projection")


def _assessment(brief, products, invalidated):
    lines = ["# " + brief["question"], "", brief["decision"], "", brief["scope"], ""]
    if "forecast" in products:
        f = products["forecast"]
        summary = products["models"]["result"]["summary"]
        lines.extend(
            [
                "## Issued forecast",
                "",
                f"Issued at {f['cutoff_s']} s for {f['horizon_s']} s.",
                f"{summary['predicted']} of {summary['requested']} requested epochs predicted.",
                "Intervals remain unqualified.",
                f["limits"],
                f["falsifier"],
                "",
            ]
        )
    for r in products.get("claims", []):
        lines.extend(["## " + r["id"], "", r["statement"], "", r["disposition"], "", r["limitations"], ""])
        for label, cites in (("Evidence", r["evidence"]), ("Counterevidence", r["counterevidence"])):
            lines.extend(
                [label, "", *(["- " + c["product"] + "#" + c["pointer"] for c in cites] or ["- None recorded"]), ""]
            )
    lines.extend(["## Unfinished work", "", *["- " + x for x in brief["open_questions"]]])
    for key in ("experiments", "trials"):
        lines.extend(
            f"- {r['id']} ({r['state']}) {r['reason']}" for r in products.get(key, []) if r["state"] != "complete"
        )
    for name in invalidated:
        lines.append("- Recompute " + name)
    lines.extend(
        [
            "",
            "## Next test",
            "",
            brief["next_test"],
            "",
            "Run python -m sim.orbint investigation-replay ROOT --branch BRANCH --revision N --sha256 RECEIPT_DIGEST for a current forecast.",
            "",
            "Receipt verification checks integrity. Physical accuracy and independence require separate evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def transition(previous, brief, updates):
    _brief(brief)
    if set(updates) - set(PRODUCTS):
        raise ValueError("Unsupported investigation product")
    old = previous["products"] if previous else {}
    inventory = {}
    values = {}
    changed = set()
    invalidated = []
    for name, requires in DEPS.items():
        value = updates.get(name, old.get(name))
        if name == "uncertainty" and "calibration" not in values:
            requires = ("models",)
        if name == "claims" and value is not None:
            requires = tuple(sorted({c["product"] for c in _citations(value)}))
        if name not in updates and name in old and changed.intersection(requires):
            invalidated.append(name)
            value = None
        if value is None:
            if name in updates:
                raise ValueError("A revision cannot erase an earlier product")
            status = "withheld" if name == "knowledge" else "inapplicable" if name in FUTURE else "unavailable"
            if name in invalidated or (previous and previous["inventory"][name]["status"] == "stale"):
                status = "stale"
            inventory[name] = dict(status=status)
        else:
            if set(requires) - values.keys():
                raise ValueError(f"Missing required products for {name}")
            _validate(name, value, values)
            values[name] = value
            inventory[name] = dict(
                status="available",
                sha256=_semantic_sha256(value),
                dependencies={k: inventory[k]["sha256"] for k in requires},
            )
        if not previous or inventory[name] != previous["inventory"][name]:
            changed.add(name)
    if "history" not in values or "sources" not in values:
        raise ValueError("Require an admitted reconstruction")
    if {"history", "sources"}.intersection(changed):
        validate_projection(values["sources"], values["history"])
    if previous and (
        any(old["history"][key] != values["history"][key] for key in ("object_id", "epoch_utc", "time_basis"))
        or old["history"]["cutoff_s"] > values["history"]["cutoff_s"]
    ):
        raise ValueError("Incompatible investigation identity or earlier cutoff")
    if previous and not changed and brief == previous["brief"]:
        raise ValueError("Duplicate completion")
    return dict(
        brief=brief,
        products=values,
        inventory=inventory,
        assessment=_assessment(brief, values, [k for k in inventory if inventory[k]["status"] == "stale"]),
    )
