"""Compile reviewed policy graphs and matched Cartesian reporting-error draws."""

from __future__ import annotations

from collections import defaultdict
from itertools import zip_longest

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_contract import digest
from .competition import MAX_VARIANTS, _cartesian
from .delivery import _seal
from .policy_contract import _vector, compile_study
from .proposals import grid_size

DESIGN = "oel.orbint.survey.v1"


def _concept(m):
    nav = m["navigation"]
    graph = dict(
        mechanism=m["mechanism"],
        vehicle_constraint=m["vehicle"] is not None,
        estimator=nav["estimator"] if nav else None,
        phase_order=[],
    )
    for phase in m["parameters"].get("phases", []):
        if not graph["phase_order"] or graph["phase_order"][-1] != phase["mode"]:
            graph["phase_order"].append(phase["mode"])
    return canonical_digest(graph)


def _balanced(groups):
    for row in zip_longest(*(sorted(group) for _, group in sorted(groups.items()))):
        yield from (item for item in row if item is not None)


def compile_survey(snapshot, request, expected_sha256, offsets_km_km_s, mode, budget_pairs, *, parent_sha256=None):
    """Model IDs name physical variants. Draws are joint additive sensor errors, never forces."""
    data = _cartesian(snapshot, digest(expected_sha256))
    if parent_sha256 is not None:
        digest(parent_sha256)
    if (
        mode not in ("targeted", "exhaustive", "balanced")
        or type(budget_pairs) is not int
        or not 1 <= budget_pairs <= 4000000
    ):
        raise ValueError("Declare a search mode and 1 to 4000000 permitted pairs")
    if not isinstance(offsets_km_km_s, list) or not 1 <= len(offsets_km_km_s) <= 10000:
        raise ValueError("Declare 1 to 10000 joint Cartesian offsets")
    draws = sorted(set(tuple(v or 0.0 for v in _vector(row)) for row in offsets_km_km_s))
    models = request["models"]
    if not isinstance(models, list) or not 2 <= len(models) <= 10000:
        raise ValueError("Declare 2 to 10000 F policy proposals")
    if len({m["id"] for m in models}) != len(models):
        raise ValueError("Repeated proposal identifier")
    registry = {}
    rejected = []
    for i in range(0, len(models), 32):
        chunk = models[i : i + 32]
        if len(chunk) == 1:
            chunk = chunk + [models[0]]
        study = compile_study(dict(request, models=chunk), data)
        for issue in study["issues"]:
            if issue not in rejected:
                rejected.append(issue)
        for m in study["models"]:
            if m["id"] in registry:
                old = registry[m["id"]]["aliases"]
                old.extend(a for a in m["aliases"] if a not in old)
            else:
                registry[m["id"]] = m
    plan = request["plan"]
    # Keep the survey's execution method separate from the F discovery method:
    # a targeted survey can compare a reviewed policy library without claiming
    # that the underlying continuous change grid was exhaustively searched.
    sequence = plan.get("sequence")
    slots, _ = grid_size(data["problem"], sequence)
    if plan["method"] == "exhaustive" and slots > MAX_VARIANTS:
        rejected.append(dict(status="discovery_grid_limit", slots=slots))
    mechanisms = {m["mechanism"] for m in registry.values()}
    for control in ("unknown", "passive_drift"):
        if control not in mechanisms:
            rejected.append(dict(status="missing_control", mechanism=control))
    groups = defaultdict(list)
    for m in registry.values():
        if m["mechanism"] != "unknown":
            groups[_concept(m)].append(m["id"])
    balanced = list(_balanced(groups))
    if mode == "targeted":
        # A targeted round has an explicit first-pass order: the passive
        # control, then one representative from each causal family, followed
        # by the remaining variants.  This is deterministic and leaves a
        # challengeable alternative before any surplus draw is spent.
        representatives = {min(group) for group in groups.values()}
        ordered = sorted(balanced, key=lambda k: (k not in representatives, k))
    elif mode == "exhaustive":
        ordered = sorted(balanced)
    else:
        ordered = balanced
    ordered.sort(key=lambda k: registry[k]["mechanism"] != "passive_drift")
    total = len(ordered) * len(draws)
    if len(groups) < 2:
        rejected.append(dict(status="insufficient_concepts"))
    permitted = min(budget_pairs, total)
    if permitted < len(ordered) or (mode == "exhaustive" and permitted < total):
        rejected.append(dict(status="budget_exhausted", required=total if mode == "exhaustive" else len(ordered)))
    return _seal(
        dict(
            schema=DESIGN,
            status="blocked" if rejected else "planned",
            issues=rejected,
            inputs=dict(
                snapshot=snapshot,
                request=request,
                expected_sha256=expected_sha256,
                offsets_km_km_s=offsets_km_km_s,
                mode=mode,
                budget_pairs=budget_pairs,
                parent_sha256=parent_sha256,
            ),
            counts=dict(
                proposals=len(models),
                valid_declarations=len(registry),
                unique_physical_policies=len(registry),
                aliases=sum(max(0, len(m["aliases"]) - 1) for m in registry.values()),
                rejected=len(rejected),
                concepts=len(groups),
                policies=len(ordered),
                draws=len(draws),
                pairs=total,
                scheduled=permitted,
                deferred=total - permitted,
                discovery_slots=slots,
            ),
            models=registry,
            groups=dict(groups),
            order=ordered,
            draws=[list(r) for r in draws],
            strategy=dict(
                mode=mode,
                first_pass=ordered,
                challenge="Re-test the leading concept against its strongest alternative on fresh data; do not treat a recommendation as a new trial.",
                adaptive_rounds=0,
            ),
            scope="Equal mass per distinct policy within a concept and per distinct joint sensor offset. Conditional model scores only.",
        )
    )


def pairs(plan, start=0, stop=None):
    if type(start) is not int or start < 0:
        raise ValueError("Pair offset must be a nonnegative integer")
    if stop is not None and (type(stop) is not int or stop < start):
        raise ValueError("Pair stop must be an integer at or after the offset")
    order = plan["order"]
    if not order:
        return
    end = plan["counts"]["scheduled"]
    for i in range(start, min(stop, end) if stop is not None else end):
        index, j = divmod(i, len(order))
        yield order[j], index
