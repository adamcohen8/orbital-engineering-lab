"""Render a portable offline explorer from a trusted read-only index."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path


def compare(current, previous):
    for key in ("schema", "audience"):
        if current["manifest"][key] != previous["manifest"][key]:
            raise ValueError("Compare snapshots from the same schema and audience")
    before = previous["nodes"]
    after = current["nodes"]
    changed = {key for key in after.keys() & before.keys() if before[key] != after[key]}

    def links(snapshot):
        return {json.dumps(e, sort_keys=True) for e in snapshot["edges"]}

    for raw in links(current) ^ links(previous):
        edge = json.loads(raw)
        changed.update({edge["start"], edge["end"]} & before.keys() & after.keys())
    # Old links matter when a source or one of its checks disappeared.
    affected = changed | (before.keys() - after.keys())
    recheck = set()
    for snapshot in (previous, current):
        for edge in snapshot["edges"]:
            if edge["start"] in affected and edge["relation"] in {"tested_by", "checked_by"}:
                recheck.add(edge["end"])
    return dict(
        recheck=sorted(recheck),
        revision=previous["manifest"]["revision"],
        added=sorted(after.keys() - before.keys()),
        removed=sorted(before.keys() - after.keys()),
        changed=sorted(changed),
    )


def write(index, output, comparison=None):
    path = Path(output).expanduser()
    if path.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file")
    graph = index.snapshot()
    delta = compare(graph, json.loads(Path(comparison).read_bytes())) if comparison else None
    info = graph["manifest"]
    private = info["audience"] == "private-development"
    # Restrict source links to the exact manifest, with no user-entered paths.
    sources = {}
    if private:
        root = Path(__file__).resolve().parents[2]
        for name in info["inputs"]:
            candidate = (root / name).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                sources[name] = candidate.as_uri()
    # The details panel joins lists. ORBINT declares space-separated parameter names.
    for node in graph["nodes"].values():
        if node["kind"] == "orbint" and isinstance(node.get("required"), str):
            node["required"] = node["required"].split()
    data = dict(
        revision=info["revision"],
        audience=info["audience"],
        digest=index.digest,
        delta=delta,
        coverage=graph["coverage"],
        nodes=graph["nodes"],
        edges=graph["edges"],
        sources=sources,
    )
    raw = (
        json.dumps(data, separators=(",", ":"), ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    template = files("sim.knowledge_graph").joinpath("explorer.html").read_text(encoding="utf-8")
    with path.open("x", encoding="utf-8") as out:
        out.write(template.replace("<!--DATA-->", raw))
    return {"file": str(path), "scope": info["audience"], "offline": True}
