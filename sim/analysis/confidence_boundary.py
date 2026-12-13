"""Deterministic exploration of a frozen one- or two-axis sensitivity design.

Only evaluated points carry a decision. Subdivision never infers the status of
an unobserved interior or turns an execution failure into a physical failure.
"""

from __future__ import annotations

from collections import Counter, deque
from itertools import pairwise, product
from math import isfinite, prod

from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _canonical_bytes, _clone, _semantic_sha256

SCHEMA = "oel.confidence.boundary.v1"


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


def boundary_plan(
    *,
    axes,
    requirements,
    source,
    max_calls,
    max_depth,
    holdouts=(),
    exploration_fraction=0.2,
    max_storage_bytes=16_777_216,
    case_bytes=16384,
):
    """Freeze physical axes, spacing, resource reservations and independent check points."""
    if not isinstance(source, dict) or not source or not isinstance(axes, list) or len(axes) not in (1, 2):
        raise ValueError("Declare the fixed source and one or two axes.")
    if any(type(n) is not int or n <= 0 for n in (max_calls, max_storage_bytes, case_bytes)) or max_calls > 100000:
        raise ValueError("Expected positive integer budgets and at most 100000 calls.")
    if (
        type(max_depth) is not int
        or not 0 <= max_depth <= 48
        or not _finite(exploration_fraction)
        or not 0 <= exploration_fraction <= 1
    ):
        raise ValueError("Invalid depth or exploration fraction.")
    paths = []
    for axis in axes:
        if not isinstance(axis, dict) or set(axis) != {"parameter_path", "units", "values", "width"}:
            raise ValueError("Expected parameter_path, units, values and width on each axis.")
        path = axis["parameter_path"]
        if any(not isinstance(s, str) or not s.strip() for s in (path, axis["units"])) or path in paths:
            raise ValueError("Axes need distinct paths and physical units.")
        paths.append(path)
        levels = axis["values"]
        if (
            not isinstance(levels, list)
            or len(levels) < 2
            or not all(map(_finite, levels))
            or any(a >= b for a, b in pairwise(levels))
            or not isfinite(levels[-1] - levels[0])
            or not _finite(axis["width"])
            or axis["width"] <= 0
        ):
            raise ValueError("Expected strictly increasing finite levels and positive width.")
    holdouts = list(holdouts)
    seen = set()
    for point in holdouts:
        if not isinstance(point, dict) or set(point) != set(paths):
            raise ValueError("Holdouts must specify every axis.")
        coords = tuple(point[p] for p in paths)
        if (
            not all(map(_finite, coords))
            or coords in seen
            or any(not a["values"][0] <= x <= a["values"][-1] for x, a in zip(coords, axes, strict=True))
            or all(x in a["values"] for x, a in zip(coords, axes, strict=True))
        ):
            raise ValueError("Holdouts must be distinct in-domain points outside the initial grid.")
        seen.add(coords)
    minimum = prod(len(a["values"]) for a in axes) + len(holdouts)
    if min(max_calls, max_storage_bytes // case_bytes) < minimum:
        raise ValueError("Reserve the initial grid and holdouts before exploration.")
    normalized = evaluate_margin_matrix(requirements, {})["requirements"]
    if "audit" in source:
        from sim.analysis.confidence_audit import validate_policy

        ranking = validate_policy(source["audit"], normalized)["ranking"]
        if ranking and "axis" in ranking and ranking["axis"] not in paths:
            raise ValueError("Ranking axis must belong to this design.")
    fields = dict(
        axes=axes,
        requirements=normalized,
        source=source,
        max_calls=max_calls,
        max_depth=max_depth,
        holdouts=holdouts,
        exploration_fraction=exploration_fraction,
        max_storage_bytes=max_storage_bytes,
        case_bytes=case_bytes,
    )
    return _clone(dict(schema_version=SCHEMA, **fields, plan_sha256=_semantic_sha256(fields)))


def _outcome(plan, point, raw):
    if not isinstance(raw, dict) or raw.get("status") not in ("completed", "uncertain", "out_of_domain", "error"):
        raise ValueError("Expected an explicit execution status.")
    status = raw["status"]
    rows = []
    if status == "completed" and raw.get("noisy", False) is not False:
        raise ValueError("A noisy classification needs separate confirmation or an uncertain status.")
    if status == "completed":
        if (
            not isinstance(raw.get("evidence"), dict)
            or not isinstance(raw.get("regime"), str)
            or not raw["regime"].strip()
        ):
            raise ValueError("Completed points require metric evidence and a regime.")
        rows = evaluate_margin_matrix(plan["requirements"], raw["evidence"])["results"]
        status = (
            "failed"
            if any(r["status"] == "violated" for r in rows)
            else "passed"
            if all(r["status"] == "passed" for r in rows)
            else "uncertain"
        )
    elif not raw.get("reason"):
        raise ValueError("An unresolved point needs a reason.")
    return dict(
        case_id=_semantic_sha256([plan["plan_sha256"], point]),
        point=point,
        observation=raw,
        status=status,
        findings=rows,
        violations=[r["requirement_id"] for r in rows if r["status"] == "violated"],
    )


def _classify(rows):
    states = {row["status"] for row in rows}
    for invalid in ("error", "out_of_domain", "uncertain"):
        if invalid in states:
            return invalid
    if len({row["observation"]["regime"] for row in rows}) > 1:
        return "discontinuous"
    return "mixed" if len(states) > 1 else "uniform"


def _center(box):
    return tuple(a + (b - a) / 2 for a, b in box)


def explore(plan, runner):
    """Run an ordered grid then refine transitions. A runner consumes one path/value mapping."""
    plan = _clone(plan)
    rebuilt = boundary_plan(**{k: v for k, v in plan.items() if k not in ("schema_version", "plan_sha256")})
    if _semantic_sha256(rebuilt) != _semantic_sha256(plan):
        raise ValueError("Boundary plan changed.")
    axes = plan["axes"]
    paths = [a["parameter_path"] for a in axes]
    widths = [a["width"] for a in axes]
    reserved = {tuple(p[k] for k in paths) for p in plan["holdouts"]}
    storage = plan["max_storage_bytes"] // plan["case_bytes"]
    limit = min(plan["max_calls"], storage) - len(reserved)
    budget_stop = "storage_limit" if storage < plan["max_calls"] else "call_limit"
    cache = {}
    cells = []
    candidates = deque()
    uniform = deque()
    probes = 0

    def evaluate(coords):
        point = dict(zip(paths, coords, strict=True))
        try:
            raw = runner(_clone(point))
        except Exception as exc:
            raw = dict(status="error", reason=f"{type(exc).__name__}: {exc}")
        row = _outcome(plan, point, _clone(raw))
        row["role"] = "holdout" if coords in reserved else "discovery"
        if len(_canonical_bytes(row)) > plan["case_bytes"]:
            raise ValueError("Point evidence exceeds the declared storage reservation.")
        return row

    def sample(coords):
        if coords not in cache:
            cache[coords] = evaluate(coords)
        return cache[coords]

    def finish(box, depth, rows, state, stop):
        cells.append(
            dict(
                bounds=box,
                depth=depth,
                widths=[b - a for a, b in box],
                witnesses=[r["case_id"] for r in rows],
                status=state,
                stop=stop,
                limiting_requirements=sorted({k for r in rows for k in r["violations"]}),
                transition={"passed", "failed"}.issubset({r["status"] for r in rows}),
            )
        )

    def inspect(box, depth):
        rows = [cache[c] for c in product(*box)]
        state = _classify(rows)
        center = _center(box)
        if len(axes) == 2 and state not in ("error", "uncertain", "out_of_domain"):
            if center in reserved or (center not in cache and len(cache) >= limit):
                finish(box, depth, rows, state, "reserved_holdout" if center in reserved else budget_stop)
                return
            rows.append(sample(center))
            state = _classify(rows)
        if state in ("error", "out_of_domain", "uncertain"):
            finish(box, depth, rows, state, "unresolved")
        elif all(b - a <= w for (a, b), w in zip(box, widths, strict=True)):
            finish(box, depth, rows, state, "width")
        elif depth >= plan["max_depth"]:
            finish(box, depth, rows, state, "depth_limit")
        elif state == "uniform":
            uniform.append((box, depth, rows, state))
        else:
            candidates.append((box, depth, rows, state))

    levels = [a["values"] for a in axes]
    for coords in product(*levels):
        sample(coords)
    for box in product(*(pairwise(v) for v in levels)):
        inspect(box, 0)
    coarse_calls = len(cache)
    allowance = int((limit - coarse_calls) * plan["exploration_fraction"])
    # Spend the reserved fraction on apparently uniform cells first. Never
    # use a holdout to guide which child is expanded next.
    while candidates or uniform:
        exploratory = bool(uniform and probes < allowance)
        if not exploratory and not candidates:
            break
        box, depth, rows, state = (uniform if exploratory else candidates).popleft()
        mid = _center(box)
        partitions = []
        # Split both axes so every probed center remains a child corner,
        # even when one width has already reached its requested tolerance.
        for (a, b), m in zip(box, mid, strict=True):
            if not a < m < b:
                finish(box, depth, rows, state, "precision_limit")
                break
            partitions.append(((a, m), (m, b)))
        else:
            children = list(product(*partitions))
            needed = {p for child in children for p in product(*child)} - cache.keys()
            if needed & reserved or len(cache) + len(needed) > limit:
                finish(box, depth, rows, state, "reserved_holdout" if needed & reserved else budget_stop)
                continue
            if exploratory and probes + len(needed) + (len(children) if len(axes) == 2 else 0) > allowance:
                finish(box, depth, rows, state, "exploration_limit")
                continue
            before = len(cache)
            for coords in sorted(needed):
                sample(coords)
            for child in children:
                inspect(child, depth + 1)
            if exploratory:
                probes += len(cache) - before
    for item in uniform:
        finish(*item, "exploration_limit")

    worst = {}
    for row in cache.values():
        for finding in row["findings"]:
            key = finding["requirement_id"]
            if "margin" in finding and (key not in worst or finding["margin"] < worst[key]["margin"]):
                worst[key] = dict(case_id=row["case_id"], margin=finding["margin"], units=finding["units"])
    holdouts = [evaluate(tuple(p[k] for k in paths)) for p in plan["holdouts"]]
    packet = dict(
        schema_version=SCHEMA,
        plan=plan,
        cases=list(cache.values()),
        holdouts=holdouts,
        cells=cells,
        worst_by_requirement=worst,
        coverage=dict(
            initial_calls=coarse_calls,
            exploration_calls=probes,
            search_calls=len(cache),
            holdout_calls=len(holdouts),
            stop_counts=dict(Counter(c["stop"] for c in cells)),
            statuses=dict(Counter(c["status"] for c in cells)),
            unobserved_interiors="untested",
            disconnected_islands_possible=True,
        ),
        confirmation_trials=0,
    )
    return _clone(packet | dict(result_sha256=_semantic_sha256(packet)))


def verify_boundary(packet, *, expected_plan_sha256):
    """Replay every branch of the search from observed points without calling a solver."""
    if packet["plan"]["plan_sha256"] != expected_plan_sha256:
        raise ValueError("Unexpected boundary plan.")
    recorded = {_semantic_sha256(r["point"]): r["observation"] for r in packet["cases"] + packet["holdouts"]}
    replay = explore(packet["plan"], lambda point: recorded[_semantic_sha256(point)])
    if _semantic_sha256(replay) != _semantic_sha256(packet):
        raise ValueError("Boundary evidence does not reproduce the search.")
    return replay
