"""Read-only contract comparison and implementation discovery. No planner or runner."""

from __future__ import annotations

from collections import defaultdict


def _compare(producer, consumer):
    """Compare declared dimensions conservatively. Never infer a conversion."""
    output, required = producer.get("dimensions", {}), consumer.get("dimensions", {})
    unknown = {"unknown", "varies", "unspecified", "context dependent", ""}
    missing, different = [], {}
    for name in ("unit", "frame", "time"):
        given, needed = output.get(name, ""), required.get(name, "")
        if given.lower() in unknown or needed.lower() in unknown:
            missing.append(name)
        elif given != needed:
            different[name] = {"output": given, "input": needed}
    return dict(
        producer=producer["start"],
        consumer=consumer["start"],
        product=consumer["end"],
        status="mismatch" if different else "unknown" if missing else "candidate",
        differences=different,
        unspecified=missing,
        conditions=list(producer.get("conditions", [])) + list(consumer.get("conditions", [])),
        sources=[producer["source"], consumer["source"]],
    )


def compose(index, keys):
    """Compare the caller's unordered set, exposing all alternatives and open requirements."""
    if isinstance(keys, str):
        raise ValueError("Supply a collection of capability IDs")
    chosen = sorted(set(keys))
    if not 1 <= len(chosen) <= 32:
        raise ValueError("Choose between one and 32 distinct capabilities")
    operations, outputs, inputs, dependencies, related = {}, defaultdict(list), [], [], []
    registry_products = []
    conflicts = []
    for key in chosen:
        node = index.node(key)
        if node["kind"] != "cap":
            raise ValueError(f"Expected a capability ID, got {key}")
        operations[key] = {k: node.get(k, []) for k in ("requires", "limits", "sources")}
        for edge in index.edges(key):
            if edge["relation"] in {"consumes", "produces"} and "dimensions" not in edge and node.get("atomic"):
                registry_products.append(edge)
            elif edge["relation"] == "produces":
                outputs[edge["end"]].append(edge)
            elif edge["relation"] == "consumes":
                inputs.append(edge)
            elif edge["relation"] == "incompatible_with" and edge["end"] in chosen:
                conflicts.append(edge)
            elif edge["relation"] in {"composes_with", "uses"} and edge["end"].startswith("cap:"):
                related.append(edge | {"selected": edge["end"] in chosen})
            elif edge["relation"] in {"requires", "depends_on"}:
                dependencies.append(edge | {"selected": edge["end"] in chosen})
    links, open_inputs = [], []
    for port in inputs:
        candidates = [_compare(edge, port) for edge in outputs[port["end"]] if edge["start"] != port["start"]]
        links.extend(candidates)
        if not any(c["status"] == "candidate" for c in candidates):
            alternatives = sorted(
                {
                    e["start"]
                    for e in index.edges(port["end"], reverse=True)
                    if e["relation"] == "produces" and e["start"] not in chosen
                }
            )
            open_inputs.append(dict(input=port, other_producers=alternatives))
    return dict(
        capabilities=operations,
        connections=links,
        open_inputs=open_inputs,
        outputs=dict(outputs),
        prerequisites=dependencies,
        related_capabilities=related,
        registry_products=registry_products,
        conflicts=conflicts,
        limits="Candidates compare product IDs and literal dimensions only. Resolve conditional inputs, identity "
        "bindings, time alignment and coupled state with the owning interfaces. No execution order or "
        "feasibility is inferred.",
    )


def _brief(index, key):
    row = index.node(key)
    edges = index.edges(key)
    owners, tests, evidence, stages, reviews = set(), set(), set(), {}, set()
    leads = {key}
    for edge in edges:
        target, rel = edge["end"], edge["relation"]
        if rel == "implemented_by" or (rel == "uses" and target.startswith(("py:", "module:"))):
            owners.add(target)
            leads.add(target)
        if target.startswith("binding:"):
            owners.add(target)
        if target.startswith("stage:"):
            stages[target] = index.node(target)
        if rel == "tested_by":
            tests.add(target)
        if rel == "checked_by":
            evidence.add(target)
    for owner in sorted(owners):
        for edge in index.edges(owner):
            if edge["relation"] == "defined_in":
                leads.add(edge["end"])
    for subject in leads:
        for edge in index.edges(subject, reverse=True):
            if edge["start"].startswith(("function:", "template:", "route:")):
                reviews.add(edge["start"])
    for stage in stages.values():
        for edge in index.edges(stage["id"]):
            if edge["relation"] in {"reviewed_owner", "reference_owner"}:
                reviews.add(edge["end"])
        spec = stage["contract"]
        tests.update(t for t in spec["tests"] if t.startswith("sim/tests/"))
        evidence.update(t for t in spec["tests"] if t.startswith("validation/"))
    impact = index.impact(key, 1)
    tests.update(impact["test_candidates"])
    evidence.update(impact["review_evidence"])
    consumers = set(impact["direct"])
    for lead in leads - {key}:
        consumers.update(e["start"] for e in index.edges(lead, reverse=True) if e["relation"] == "imports")
    return dict(
        id=key,
        summary=row.get("summary", ""),
        sources=row["sources"],
        owners=sorted(owners),
        interfaces=[e for e in edges if e["relation"] in {"exposed_through", "inspected_by", "configured_by"}],
        owner_conditions=[e for e in edges if e.get("conditions") and e["relation"] in {"uses", "implemented_by"}],
        requires=row.get("requires", []),
        limits=row.get("limits", []),
        inputs=[e["end"] for e in edges if e["relation"] == "consumes" and "dimensions" in e],
        outputs=[e["end"] for e in edges if e["relation"] == "produces" and "dimensions" in e],
        stages={
            name: {
                k: stage["contract"][k]
                for k in ("rust_source", "wrapper", "binding", "reference", "admission", "fallback")
            }
            for name, stage in stages.items()
        },
        observed="unknown",
        related_owner_reviews=sorted(reviews)[:12],
        owner_review_count=len(reviews),
        consumers=sorted(consumers)[:20],
        consumer_count=len(consumers),
        test_candidates=sorted(tests)[:20],
        test_count=len(tests),
        evidence_to_recheck=sorted(evidence)[:12],
    )


def preflight(index, query, limit=5):
    """Show reuse candidates and constraints before edits, without choosing an implementation."""
    hits = index.search(query, 20)
    matches = [h["id"] for h in hits if h["id"].startswith("cap:")]
    if query in matches:
        matches = [query]
    for hit in hits[:3]:
        if hit["id"] == query and hit["id"] not in matches:
            # Keep declared users of an exact stage, owner or product ahead of incidental text hits.
            linked = {e["start"] for e in index.edges(query, reverse=True) if e["start"].startswith("cap:")}
            matches.extend(sorted(linked.difference(matches)))
            matches.sort(key=lambda key: key not in linked)
    matches = list(dict.fromkeys(matches))[: min(10, max(1, limit))]
    policies = {e["end"] for key in matches for e in index.edges(key) if e["relation"] == "governed_by"}
    policies.update(h["id"] for h in hits[:3] if h["id"].startswith("decision:"))
    return dict(
        query=query,
        candidates=[_brief(index, key) for key in matches],
        other_matches=[h["id"] for h in hits if h["id"] not in matches][:5],
        decisions=[
            {field: node[field] for field in ("id", "summary", "sources")}
            for node in map(index.node, sorted(policies))
            if node["state"] == "active"
        ],
        limits="Review existing owners and their consumers before adding code. Source declarations cannot prove "
        "execution. Check matching numerical stage receipts, source, input and binary identity, then run "
        "affected tests and validation. A search miss is inconclusive.",
    )
