"""Matched, bounded design-reversal analysis.

The runner is called once per alternative at each shared point.  The module
records only evaluated points and leaves interiors, unresolved outcomes and
disconnected regions explicit.  It does not interpolate a frontier or make a
global-optimum claim.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise, product
from math import isfinite
from typing import Any, Callable, Mapping

from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _canonical_bytes, _clone, _semantic_sha256

SCHEMA = "oel.confidence.reversal.v1"
STATUSES = {
    "a_preferred",
    "b_preferred",
    "equivalent",
    "a_only_feasible",
    "b_only_feasible",
    "neither_feasible",
    "unresolved",
}


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def reversal_plan(
    *,
    axes,
    alternatives,
    requirements,
    objective,
    source,
    max_calls,
    max_depth,
    holdouts=(),
    practical_tie=0.0,
    max_storage_bytes=16_777_216,
    case_bytes=32768,
    numerical=None,
):
    """Freeze a one- or two-axis matched comparison and its stopping rules."""
    if (
        not isinstance(axes, list)
        or len(axes) not in (1, 2)
        or not isinstance(alternatives, list)
        or len(alternatives) != 2
    ):
        raise ValueError("Declare one or two axes and exactly two alternatives.")
    if not isinstance(source, dict) or not source:
        raise ValueError("Declare a non-empty source identity.")
    if type(max_calls) is not int or max_calls <= 0 or max_calls > 100000:
        raise ValueError("Invalid call budget.")
    if type(max_depth) is not int or not 0 <= max_depth <= 48:
        raise ValueError("Invalid refinement depth.")
    names = [_text(a.get("id"), "alternative id") for a in alternatives]
    if len(set(names)) != 2:
        raise ValueError("Alternative ids must be distinct.")
    paths = []
    normalized_axes = []
    for axis in axes:
        if not isinstance(axis, dict) or set(axis) != {"parameter_path", "units", "values", "width"}:
            raise ValueError("Axes require parameter_path, units, values and width.")
        path = _text(axis["parameter_path"], "parameter_path")
        if path in paths or not _text(axis["units"], "units"):
            raise ValueError("Axes need distinct paths and units.")
        values = axis["values"]
        if (
            not isinstance(values, list)
            or len(values) < 2
            or any(not _finite(v) for v in values)
            or any(a >= b for a, b in pairwise(values))
        ):
            raise ValueError("Axis values must be finite and strictly increasing.")
        if not _finite(axis["width"]) or axis["width"] <= 0:
            raise ValueError("Axis width must be positive.")
        paths.append(path)
        normalized_axes.append(dict(axis))
    if not _finite(practical_tie) or practical_tie < 0:
        raise ValueError("practical_tie must be non-negative.")
    if not isinstance(objective, dict) or set(objective) != {"metric", "units", "sense"}:
        raise ValueError("Objective requires metric, units and sense.")
    if objective["sense"] not in ("minimize", "maximize"):
        raise ValueError("Objective sense must be minimize or maximize.")
    if not _text(objective["metric"], "objective metric") or not _text(objective["units"], "objective units"):
        raise ValueError("Objective metric and units are required.")
    if numerical is not None:
        if not isinstance(numerical, dict) or set(numerical) != {"levels", "objective_tolerance"}:
            raise ValueError("Numerical audit requires levels and objective_tolerance.")
        levels = numerical["levels"]
        if (
            not isinstance(levels, list)
            or len(levels) < 2
            or any(
                not isinstance(level, dict)
                or set(level) != {"label", "value"}
                or not isinstance(level["label"], str)
                or not level["label"].strip()
                or not _finite(level["value"])
                or level["value"] <= 0
                for level in levels
            )
            or len({level["label"] for level in levels}) != len(levels)
        ):
            raise ValueError("Numerical levels need distinct labels and positive values.")
        if not _finite(numerical["objective_tolerance"]) or numerical["objective_tolerance"] < 0:
            raise ValueError("Numerical objective tolerance must be non-negative.")
        numerical = dict(levels=[dict(level) for level in levels], objective_tolerance=numerical["objective_tolerance"])
    holdouts = [dict(p) for p in holdouts]
    seen = set()
    for point in holdouts:
        if set(point) != set(paths):
            raise ValueError("Every holdout must specify every axis.")
        coords = tuple(point[p] for p in paths)
        if (
            coords in seen
            or any(not _finite(v) for v in coords)
            or any(not a["values"][0] <= v <= a["values"][-1] for v, a in zip(coords, normalized_axes, strict=True))
        ):
            raise ValueError("Holdouts must be distinct finite in-domain points.")
        seen.add(coords)
    minimum = len(holdouts) + 1
    for axis in normalized_axes:
        minimum *= len(axis["values"])
    if min(max_calls, max_storage_bytes // case_bytes) < minimum:
        raise ValueError("Reserve the initial grid and holdouts before refinement.")
    fields = dict(
        axes=normalized_axes,
        alternatives=[dict(a) for a in alternatives],
        requirements=requirements,
        objective=dict(objective),
        source=dict(source),
        max_calls=max_calls,
        max_depth=max_depth,
        holdouts=holdouts,
        practical_tie=practical_tie,
        max_storage_bytes=max_storage_bytes,
        case_bytes=case_bytes,
        numerical=numerical,
    )
    return _clone(dict(schema_version=SCHEMA, **fields, plan_sha256=_semantic_sha256(fields)))


def _value(evidence: Mapping[str, Any], metric: str, units: str):
    raw = evidence.get(metric)
    if isinstance(raw, Mapping):
        if raw.get("available", raw.get("availability", "evaluated")) not in (True, "evaluated", "available"):
            return None
        raw = raw.get("value", raw.get("observed"))
    return float(raw) if _finite(raw) else None


def _outcome(plan, name, point, raw):
    if not isinstance(raw, dict) or raw.get("status") not in ("completed", "error", "out_of_domain", "uncertain"):
        raise ValueError("Runner must return an explicit status.")
    if raw["status"] != "completed":
        if not raw.get("reason"):
            raise ValueError("Unresolved runner results need a reason.")
        return dict(status="unresolved", reason=str(raw["reason"]), findings=[], objective=None)
    if not isinstance(raw.get("evidence"), dict) or not isinstance(raw.get("regime"), str) or not raw["regime"].strip():
        raise ValueError("Completed outcomes require evidence and regime.")
    findings = evaluate_margin_matrix(plan["requirements"], raw["evidence"])["results"]
    feasible = all(r["status"] == "passed" for r in findings)
    value = _value(raw["evidence"], plan["objective"]["metric"], plan["objective"]["units"])
    return dict(
        status="completed",
        feasible=feasible,
        regime=raw["regime"],
        evidence=raw["evidence"],
        findings=findings,
        objective=value,
        config_hash=raw.get("config_hash"),
    )


def _classify(plan, alternatives, numerical_status="not_evaluated"):
    a, b = alternatives
    if (
        a["status"] != "completed"
        or b["status"] != "completed"
        or a.get("objective") is None
        or b.get("objective") is None
    ):
        return "unresolved", None
    if numerical_status == "blocked":
        return "unresolved", b["objective"] - a["objective"]
    if not a["feasible"] and not b["feasible"]:
        return "neither_feasible", b["objective"] - a["objective"]
    if a["feasible"] and not b["feasible"]:
        return "a_only_feasible", b["objective"] - a["objective"]
    if b["feasible"] and not a["feasible"]:
        return "b_only_feasible", b["objective"] - a["objective"]
    delta = b["objective"] - a["objective"]
    if abs(delta) <= plan["practical_tie"]:
        return "equivalent", delta
    prefer_a = delta > 0 if plan["objective"]["sense"] == "minimize" else delta < 0
    return ("a_preferred" if prefer_a else "b_preferred"), delta


def _numerical_review(plan, baseline, numerical_rows):
    """Check each alternative at every declared level against its baseline."""
    if not plan["numerical"]:
        return "not_evaluated"
    tolerance = plan["numerical"]["objective_tolerance"]
    for alternative, rows in numerical_rows.items():
        if len(rows) != len(plan["numerical"]["levels"]):
            return "blocked"
        prior = None
        base = next(item for item in baseline if item["alternative"] == alternative)
        for row in rows:
            if (
                row["status"] != "completed"
                or row.get("objective") is None
                or row.get("feasible") != base.get("feasible")
            ):
                return "blocked"
            if prior is not None and abs(row["objective"] - prior) > tolerance:
                return "blocked"
            prior = row["objective"]
    return "stable"


def explore(
    plan, runner: Callable[[str, dict], dict], numerical_runner: Callable[[str, dict, dict], dict] | None = None
):
    """Evaluate matched points and refine cells where the decision changes."""
    rebuilt = reversal_plan(**{k: v for k, v in plan.items() if k not in ("schema_version", "plan_sha256")})
    if _semantic_sha256(rebuilt) != _semantic_sha256(plan):
        raise ValueError("Reversal plan changed.")
    paths = [a["parameter_path"] for a in plan["axes"]]
    reserved = {tuple(p[k] for k in paths) for p in plan["holdouts"]}
    limit = min(plan["max_calls"], plan["max_storage_bytes"] // plan["case_bytes"])
    cache, cells = {}, []

    def sample(coords, role="discovery"):
        if coords in cache:
            return cache[coords]
        point = dict(zip(paths, coords, strict=True))
        outcomes = []
        for alt in plan["alternatives"]:
            name = alt["id"]
            try:
                raw = runner(name, _clone(point))
                outcomes.append(dict(alternative=name, **_outcome(plan, name, point, _clone(raw))))
            except Exception as exc:
                outcomes.append(
                    dict(
                        alternative=name,
                        status="unresolved",
                        reason=f"{type(exc).__name__}: {exc}",
                        findings=[],
                        objective=None,
                    )
                )
        numerical_rows = {}
        if plan["numerical"]:
            if numerical_runner is None:
                raise ValueError("A numerical_runner is required by this reversal plan.")
            for alt in plan["alternatives"]:
                rows = []
                for level in plan["numerical"]["levels"]:
                    try:
                        raw = numerical_runner(alt["id"], _clone(point), _clone(level))
                        rows.append(dict(level=level["label"], **_outcome(plan, alt["id"], point, _clone(raw))))
                    except Exception as exc:
                        rows.append(
                            dict(
                                level=level["label"],
                                status="unresolved",
                                reason=f"{type(exc).__name__}: {exc}",
                                findings=[],
                                objective=None,
                            )
                        )
                numerical_rows[alt["id"]] = rows
        numerical_status = _numerical_review(plan, outcomes, numerical_rows)
        category, delta = _classify(plan, outcomes, numerical_status)
        row = dict(
            case_id=_semantic_sha256([plan["plan_sha256"], point]),
            point=point,
            role=role,
            alternatives=outcomes,
            classification=category,
            objective_delta=delta,
            nominal_classification=_classify(plan, outcomes)[0],
            numerical_status=numerical_status,
            numerical=numerical_rows,
        )
        if len(_canonical_bytes(row)) > plan["case_bytes"]:
            raise ValueError("Point evidence exceeds storage reservation.")
        cache[coords] = row
        return row

    levels = [a["values"] for a in plan["axes"]]
    for coords in product(*levels):
        sample(coords)

    def inspect(box, depth):
        rows = [cache[c] for c in product(*box)]
        states = {r["classification"] for r in rows}
        if len(states) == 1 and all(
            b - a <= w for (a, b), w in zip(box, [x["width"] for x in plan["axes"]], strict=True)
        ):
            stop = "width"
        elif depth >= plan["max_depth"]:
            stop = "depth_limit"
        else:
            mid = tuple(a + (b - a) / 2 for a, b in box)
            if mid in reserved or mid in cache or len(cache) >= limit:
                stop = "reserved_holdout" if mid in reserved else "call_limit"
            else:
                sample(mid)
                children = [((a, m), (m, b)) for (a, b), m in zip(box, mid, strict=True)]
                for child in product(*children):
                    corners = {p for p in product(*child)}
                    missing = corners - cache.keys()
                    if missing and len(cache) + len(missing) > limit:
                        stop = "call_limit"
                        break
                    for p in sorted(missing):
                        sample(p)
                    inspect(child, depth + 1)
                else:
                    stop = "refined"
        cells.append(
            dict(
                bounds=box,
                depth=depth,
                statuses=sorted(states),
                stop=stop,
                transition=len(states) > 1,
                witnesses=[r["case_id"] for r in rows],
            )
        )

    for box in product(*(pairwise(v) for v in levels)):
        inspect(box, 0)
    holdouts = []
    for p in plan["holdouts"]:
        row = sample(tuple(p[k] for k in paths), "holdout")
        if row["role"] != "holdout":
            row = _clone(row)
            row["role"] = "holdout"
        holdouts.append(row)
    discovery = [row for row in cache.values() if row["role"] == "discovery"]
    packet = dict(
        schema_version=SCHEMA,
        plan=plan,
        cases=discovery,
        holdouts=holdouts,
        cells=cells,
        coverage=dict(
            search_calls=len(cache),
            holdout_calls=len(holdouts),
            statuses=dict(Counter(r["classification"] for r in discovery)),
            unobserved_interiors="untested",
            disconnected_regions_possible=True,
        ),
    )
    return _clone(packet | dict(result_sha256=_semantic_sha256(packet)))


def verify_reversal(packet, *, expected_plan_sha256):
    if packet["plan"]["plan_sha256"] != expected_plan_sha256:
        raise ValueError("Unexpected reversal plan.")
    recorded = {}
    for row in packet["cases"] + packet["holdouts"]:
        recorded[_semantic_sha256(row["point"])] = row
    plan = packet["plan"]

    def replay(name, point):
        row = recorded[_semantic_sha256(point)]
        alt = next(x for x in row["alternatives"] if x["alternative"] == name)
        return (
            dict(status="completed", evidence=alt["evidence"], regime=alt["regime"], config_hash=alt.get("config_hash"))
            if alt["status"] == "completed"
            else dict(status="uncertain", reason=alt.get("reason", "recorded unresolved"))
        )

    def replay_numerical(name, point, level):
        row = recorded[_semantic_sha256(point)]
        numerical = next(x for x in row.get("numerical", {}).get(name, ()) if x["level"] == level["label"])
        return (
            dict(
                status="completed",
                evidence=numerical["evidence"],
                regime=numerical["regime"],
                config_hash=numerical.get("config_hash"),
            )
            if numerical["status"] == "completed"
            else dict(status="uncertain", reason=numerical.get("reason", "recorded unresolved"))
        )

    rebuilt = explore(plan, replay, replay_numerical if plan.get("numerical") else None)
    if _semantic_sha256(rebuilt) != _semantic_sha256(packet):
        raise ValueError("Reversal evidence does not reproduce the search.")
    return rebuilt
