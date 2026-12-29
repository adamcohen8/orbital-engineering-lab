"""Portable query API. Only the caller chooses a trusted snapshot."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict, deque


def digest(data):
    return hashlib.sha256(data).hexdigest()


STOP = set(
    "a an and are as at be by can do does for from get how i in is it me my of on or that the this to use what when where which who will with without".split()
)


def tokens(value):
    return set(re.findall("[a-z0-9]+", value.lower())) - STOP


def populate(connection, payload):
    snapshot = json.loads(payload)
    identity = snapshot["manifest"]
    connection.executescript("""
        CREATE TABLE metadata (identity TEXT, digest TEXT, coverage TEXT, findings TEXT);
        CREATE TABLE nodes (id TEXT PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE edges (source TEXT REFERENCES nodes, target TEXT REFERENCES nodes, relation TEXT, data TEXT);
        CREATE INDEX outgoing ON edges(source,relation);
        CREATE INDEX incoming ON edges(target,relation);
    """)
    connection.execute(
        "INSERT INTO metadata VALUES (?,?,?,?)",
        (
            json.dumps(identity),
            digest(payload),
            json.dumps(snapshot["coverage"]),
            json.dumps(snapshot["findings"]),
        ),
    )
    connection.executemany(
        "INSERT INTO nodes VALUES (?,?)", ((key, json.dumps(row)) for key, row in snapshot["nodes"].items())
    )
    connection.executemany(
        "INSERT INTO edges VALUES (?,?,?,?)",
        ((edge["start"], edge["end"], edge["relation"], json.dumps(edge)) for edge in snapshot["edges"]),
    )
    if connection.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Unresolved graph edge")
    connection.commit()


class Reader:
    def __init__(self, db):
        self.db = db
        self._searched = False
        self._search_index = None
        raw, self.digest, coverage, findings = db.execute("SELECT * FROM metadata").fetchone()
        self.identity = json.loads(raw)
        self.coverage = json.loads(coverage)
        self.findings = json.loads(findings)

    @classmethod
    def memory(cls, payload):
        connection = sqlite3.connect(":memory:")
        populate(connection, payload)
        connection.execute("PRAGMA query_only=ON")
        return cls(connection)

    def snapshot(self):
        return {
            "manifest": self.identity,
            "nodes": {k: json.loads(data) for k, data in self.db.execute("SELECT id,data FROM nodes")},
            "edges": [json.loads(d) for (d,) in self.db.execute("SELECT data FROM edges")],
            "coverage": self.coverage,
            "findings": self.findings,
        }

    def with_active_tools(self, tools):
        """Narrow discovery to the client's tool list. This never grants authority."""
        graph = self.snapshot()
        active = {"mcp:" + tool for tool in tools}
        hidden = {key for key in graph["nodes"] if key.startswith("mcp:") and key not in active}
        for key in hidden:
            del graph["nodes"][key]
        graph["edges"] = [e for e in graph["edges"] if e["start"] not in hidden and e["end"] not in hidden]
        graph["coverage"] = graph["coverage"].copy()
        graph["coverage"].pop("profiles", None)
        graph["coverage"].update(nodes=len(graph["nodes"]), edges=len(graph["edges"]), filtered_tools=True)
        return Reader.memory(json.dumps(graph, sort_keys=True).encode())

    def compose(self, keys):
        from .discovery import compose

        return compose(self, keys)

    def preflight(self, query, limit=5):
        from .discovery import preflight

        return preflight(self, query, limit)

    def impact(self, key, depth=3):
        """Return static leads, separating direct from transitive consumers."""
        if not 1 <= depth <= 6:
            raise ValueError("Impact depth must be between one and six")
        if ":" not in key:
            for prefix in ("module:", "py:"):
                if self.db.execute("SELECT 1 FROM nodes WHERE id=?", (prefix + key,)).fetchone():
                    key = prefix + key
                    break
        self.node(key)
        queue = deque([(key, 0)])
        seen = {key}
        direct = set()
        tests = set()
        evidence = set()
        while queue:
            here, level = queue.popleft()
            for edge in self.edges(here):
                rel = edge["relation"]
                if rel == "tested_by":
                    tests.add(edge["end"])
                if rel == "checked_by":
                    evidence.add(edge["end"])
                if level == 0 and rel in ("implemented_by", "defined_in", "produces"):
                    owner = edge["end"]
                    if owner not in seen:
                        seen.add(owner)
                        queue.append((owner, level))
            if level >= depth:
                continue
            for edge in self.edges(here, reverse=True):
                if edge["relation"] not in {
                    "imports",
                    "defined_in",
                    "depends_on",
                    "consumes",
                    "uses",
                    "delegates_to",
                    "implemented_by",
                    "requires",
                    "exposed_through",
                }:
                    continue
                dep = edge["start"]
                if dep not in seen:
                    if level == 0:
                        direct.add(dep)
                    seen.add(dep)
                    queue.append((dep, level + 1))
        indirect = seen - direct - {key}
        return dict(
            subject=key,
            direct=sorted(direct),
            related=sorted(indirect),
            test_candidates=sorted(tests),
            review_evidence=sorted(evidence),
            depth=depth,
            limits="Static leads only. Recheck linked evidence before relying on it.",
        )

    def node(self, key):
        row = self.db.execute("SELECT data FROM nodes WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError(f"Unknown in this snapshot: {key}")
        return json.loads(row[0])

    def search(self, query, limit=5):
        terms = tokens(query)
        query_lower = query.lower()
        scored = []
        # Recheck the actual rows in scan order, including temporary views and
        # uncommitted writes. SQLite version counters cannot detect every change.
        cached = self._search_index
        if cached is not None and cached[0] == STOP:
            _, rows, postings, identifiers = cached
            candidates = set(identifiers.get(query_lower, ()))
            for term in terms:
                candidates.update(postings.get(term, ()))
        else:
            cached = None
        # Avoid building an index for a one-shot CLI invocation.
        build = self._searched and cached is None
        self._searched = True
        if build:
            rows, postings, identifiers = [], defaultdict(list), defaultdict(list)
        for i, row in enumerate(self.db.execute("SELECT id,data FROM nodes")):
            key, raw = row
            # Custom row factories or converters can return mutable objects.
            if type(row) is not tuple or type(key) is not str or type(raw) is not str:
                build = False
                cached = None
            if cached is not None:
                if i >= len(rows) or rows[i] != row:
                    self._search_index = cached = None
                elif i not in candidates:
                    continue
            if build:
                rows.append(row)
            node = json.loads(raw)
            if node.get("state") == "retired":
                continue
            title = node.get("title", "")
            names = key.partition(":")[2].replace("_", " ") + " " + title
            aliases = " ".join(node.get("aliases", []))
            summary = node.get("summary", "")
            name_terms = tokens(names + " " + aliases)
            contract = node.get("contract", {})
            inputs = " ".join(contract.get("input_product_kinds", [])) if isinstance(contract, dict) else ""
            details = tokens(summary + " " + inputs)
            if build:
                identifiers[key.lower()].append(i)
                identifiers[key.partition(":")[2].lower()].append(i)
                for term in name_terms | details:
                    postings[term].append(i)
            strong = terms & name_terms
            weak = (terms & details) - strong
            exact = query_lower in (key.lower(), key.partition(":")[2].lower())
            if not (exact or strong or weak):
                continue
            score = 1000 * exact + 6 * len(strong) + 2 * len(weak)
            if node["kind"] in {"cap", "decision"}:
                score += 5
                # Prefer vocabulary supported by a capability over incidental file tokens.
                score += 3 * len(strong)
                if node["kind"] == "decision" and terms & {"primary", "optional", "retired", "policy", "license"}:
                    score += 8
            if key.startswith("cap:") and tokens(key[4:]) <= terms:
                score += 4
            if strong and any(len(tokens(a)) >= 2 and tokens(a) <= terms for a in node.get("aliases", [])):
                score += 6
            if " ".join(query.lower().split()) in [a.lower() for a in node.get("aliases", [])]:
                score += 40
            scored.append(
                (
                    -score,
                    key,
                    dict(
                        id=key,
                        title=title,
                        summary=summary,
                        matched=sorted(strong | weak),
                        sources=node["sources"][:2] + node["sources"][2:][-1:],
                    ),
                )
            )
        if build:
            self._search_index = frozenset(STOP), rows, postings, identifiers
        return [hit for _, _, hit in sorted(scored)[: max(1, min(20, limit))]]

    def edges(self, key, *, reverse=False):
        sql = (
            "SELECT data FROM edges WHERE " + ("target" if reverse else "source") + "=? ORDER BY relation,source,target"
        )
        return [json.loads(r[0]) for r in self.db.execute(sql, (key,))]

    def explain(self, key, offset=0):
        row = self.node(key)
        links = self.edges(key) + self.edges(key, reverse=True)
        return dict(
            node=row, links=links[offset : offset + 24], next_offset=offset + 24 if len(links) > offset + 24 else None
        )

    def consumers(self, key):
        self.node(key)
        return [e for e in self.edges(key, reverse=True) if e["relation"] == "consumes"]

    def why(self, key, prop):
        row = self.node(key)
        owners = (
            [row]
            if row["kind"] == "decision"
            else [self.node(e["end"]) for e in self.edges(key) if e["relation"] == "governed_by"]
        )
        for decision in owners:
            if decision.get("state") == "active" and prop in decision["facts"]:
                return dict(subject=key, property=prop, value=decision["facts"][prop], authority=decision)
        raise ValueError("No applicable decision recorded for this property")

    def path(self, start, end):
        self.node(start)
        self.node(end)
        numerical = end.startswith(("stage:", "binding:", "native:"))
        queue = deque([(start, [])])
        visited = {start}
        while queue:
            here, steps = queue.popleft()
            if here == end:
                return dict(
                    status="candidate",
                    steps=steps,
                    limits="Check all additional inputs, identity bindings, installation and preflight before use.",
                )
            if len(steps) >= 6:
                continue
            # Traverse consumes in reverse for product-to-workflow discovery.
            for edge in self.edges(here) + self.edges(here, reverse=True):
                if edge["relation"] == "consumes" and edge["end"] == here:
                    dest = edge["start"]
                elif numerical and edge["start"] == here and edge["relation"] in {
                    "uses", "implemented_by", "defined_in", "depends_on"
                }:
                    dest = edge["end"]
                elif edge["relation"] == "produces" and edge["start"] == here:
                    dest = edge["end"]
                else:
                    continue
                if dest not in visited:
                    visited.add(dest)
                    queue.append((dest, steps + [edge]))
        return dict(status="unknown", reason="No declared path within six hops in indexed coverage")
