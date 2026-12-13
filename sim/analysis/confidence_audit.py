"""Prespecified numerical audits. Refinements are side evidence, never new trials."""

from __future__ import annotations

from math import isfinite

from sim.analysis.confidence import verify_assessment
from sim.analysis.confidence_boundary import SCHEMA, verify_boundary
from sim.analysis.convergence import ConvergencePlan, run_convergence, verify_convergence_evidence
from sim.analysis.study_lifecycle import _clone, _domain_digest, _semantic_sha256

AUDIT = "oel.confidence.audit.v1"
PARAMETERS = {"simulator.dynamics.orbit.orbit_substep_s", "step_scale", "retained_history_spacing_s"}


def _nonnegative(v):
    return type(v) in (int, float) and isfinite(v) and v >= 0


def audit_policy(*, refinement, max_cases, max_calls, near, seed, random_cases, event_tolerance_s, ranking=None):
    """Reserve the maximum number of level executions before seeing outcomes."""
    plan = ConvergencePlan.from_mapping(refinement)
    parts = plan.parameter.split(".")
    thermal = len(parts) == 5 and parts[0] == "objects" and parts[2:] == ["specs", "thermal", "max_step_s"]
    if plan.parameter not in PARAMETERS and not thermal:
        raise ValueError("Unsupported refinement axis. Output cadence cannot stand in for solver resolution.")
    if (
        plan.direction != "decreasing"
        or len(plan.levels) < 3
        or plan.minimum_successive_pairs < 2
        or not plan.require_event_sequence
        or not plan.decision_fields
        or not any(m.required for m in plan.metrics)
        or any(level.controls for level in plan.levels)
        or plan.base_problem
    ):
        raise ValueError(
            "Require one axis, three or more levels, metrics, decisions, events and two successive passes."
        )
    if (
        any(type(n) is not int or n < 0 for n in (max_cases, max_calls, random_cases, seed))
        or not 1 <= max_cases <= 10000
        or random_cases > max_cases
        or max_cases * len(plan.levels) > max_calls
    ):
        raise ValueError("Audit reservation exceeds the declared budget.")
    if not isinstance(near, dict) or not all(map(_nonnegative, near.values())) or not _nonnegative(event_tolerance_s):
        raise ValueError("Invalid proximity or event tolerance.")
    if ranking is not None and (
        not isinstance(ranking, dict)
        or set(ranking) not in ({"requirement", "sense", "gap"}, {"axis", "sense", "gap"})
        or not isinstance(ranking.get("axis", ranking.get("requirement")), str)
        or ranking["sense"] not in ("minimize", "maximize")
        or not _nonnegative(ranking["gap"])
    ):
        raise ValueError("Expected ranking requirement, sense and absolute gap.")
    return _clone(
        dict(
            refinement=plan.to_mapping(),
            max_cases=max_cases,
            max_calls=max_calls,
            near=near,
            seed=seed,
            random_cases=random_cases,
            event_tolerance_s=event_tolerance_s,
            ranking=ranking,
        )
    )


def validate_policy(raw, requirements):
    if not isinstance(raw, dict):
        raise ValueError("An audit policy must be declared before execution.")
    policy = audit_policy(**raw)
    ids = {r.get("requirement_id", r.get("id")) for r in requirements}
    ranking = policy["ranking"]
    if set(policy["near"]) - ids or (ranking and "requirement" in ranking and ranking["requirement"] not in ids):
        raise ValueError("Unknown audit requirement.")
    return policy


def _population(source, expected):
    if source["schema_version"] == SCHEMA:
        verified = verify_boundary(source, expected_plan_sha256=expected)
        endpoints = {
            w for cell in verified["cells"] if cell["status"] in ("mixed", "discontinuous") for w in cell["witnesses"]
        }
        rows = [
            dict(
                case_id=r["case_id"],
                config_hash=r["observation"].get("config_hash"),
                point=r["point"],
                status=r["status"],
                findings=r["findings"],
                endpoint=r["case_id"] in endpoints,
            )
            for r in verified["cases"]
        ]
        return rows, verified["result_sha256"], verified["plan"]["source"].get("audit")
    verified = verify_assessment(source, expected_plan_sha256=expected)
    plan = verified["plan"]
    origin = plan["source"]
    effective = origin.get("effective_sha256")
    if isinstance(effective, list) and len(effective) != len(plan["trials"]):
        raise ValueError("Incomplete effective trial identities.")
    rows = [
        dict(
            case_id=_semantic_sha256(t),
            config_hash=t["config_hash"],
            point=t["sampled_parameters"],
            effective_sha256=effective[t["iteration"]] if isinstance(effective, list) else None,
            seed=t["seed"],
            iteration=t["iteration"],
            status=f["status"],
            findings=f["results"],
            endpoint=False,
        )
        for t, f in zip(plan["trials"], verified["findings"], strict=True)
    ]
    study = origin.get("study")
    policy = origin.get("audit", study.get("audit") if isinstance(study, dict) else None)
    return rows, verified["assessment_sha256"], policy


def select_audit(source, *, expected_plan_sha256):
    """Select from the verified population. Holdouts are deliberately excluded."""
    rows, digest, policy = _population(source, expected_plan_sha256)
    policy = validate_policy(policy, source["plan"]["requirements"])
    ids = {r["requirement_id"] for r in source["plan"]["requirements"]}
    ranking = policy["ranking"]
    reasons = {r["case_id"]: [] for r in rows}
    eligible = {}
    for row in rows:
        if row["status"] not in ("passed", "failed"):
            continue
        key = row["case_id"]
        _domain_digest(row["config_hash"], "auditable configuration")
        eligible[key] = row
        if row["endpoint"]:
            reasons[key].append("boundary")
        if row["status"] == "failed":
            reasons[key].append("failure")
        for finding in row["findings"]:
            rid = finding["requirement_id"]
            if rid in policy["near"] and "margin" in finding and abs(finding["margin"]) <= policy["near"][rid]:
                reasons[key].append("near:" + rid)
    objective = []
    for rid in sorted(ids):
        values = sorted(
            (f["observed"], k)
            for k, r in eligible.items()
            for f in r["findings"]
            if f["requirement_id"] == rid and "observed" in f
        )
        if not values:
            continue
        reasons[values[0][1]].append("minimum:" + rid)
        reasons[values[-1][1]].append("maximum:" + rid)
        if ranking and ranking.get("requirement") == rid:
            objective = values
    if ranking:
        if "axis" in ranking:
            if source["schema_version"] != SCHEMA:
                raise ValueError("Only boundary points can be ranked by design axis.")
            objective = sorted((r["point"][ranking["axis"]], k) for k, r in eligible.items())
        feasible = [(x, k) for x, k in objective if eligible[k]["status"] == "passed"]
        if feasible:
            best, key = feasible[0 if ranking["sense"] == "minimize" else -1]
            reasons[key].append("winner")
            for x, k in feasible:
                if k != key and abs(x - best) <= ranking["gap"]:
                    reasons[k].append("close_alternative")
    # Random priorities depend only on frozen identities and the independent
    # audit seed. A near-threshold outcome cannot improve that priority.
    draw = sorted(eligible, key=lambda k: _semantic_sha256([policy["seed"], k]))[: policy["random_cases"]]
    for k in draw:
        reasons[k].append("random")

    def priority(k):
        tags = reasons[k]
        return (
            "random" not in tags,
            "winner" not in tags,
            "boundary" not in tags,
            not any(t.startswith("near:") for t in tags),
            "close_alternative" not in tags,
            "failure" not in tags,
            -len(tags),
            k,
        )

    selected = sorted((k for k in eligible if reasons[k]), key=priority)[: policy["max_cases"]]
    selection = dict(
        schema_version=AUDIT,
        source_sha256=digest,
        plan_sha256=expected_plan_sha256,
        population=len(rows),
        policy=policy,
        reasons=reasons,
        selected=[eligible[k] for k in selected],
        unexamined=sorted(set(reasons) - set(selected)),
        ineligible=sorted(set(reasons) - set(eligible)),
        calls=len(selected) * len(policy["refinement"]["levels"]),
    )
    return _clone(selection | dict(selection_sha256=_semantic_sha256(selection)))


def _plan(selection, case):
    return ConvergencePlan.from_mapping(
        dict(
            selection["policy"]["refinement"],
            base_problem={
                "config_hash": case["config_hash"],
                "case_id": case["case_id"],
                "selection_sha256": selection["selection_sha256"],
                "original_decisions": {
                    r["requirement_id"]: r["status"]
                    for r in case["findings"]
                    if r["requirement_id"] in selection["policy"]["refinement"]["decision_fields"]
                },
                "realization_sha256": _semantic_sha256([case.get("seed"), case["point"]]),
            },
        )
    )


def _review(plan, packet, tolerance):
    verified = verify_convergence_evidence(packet)
    if packet["plan_semantic_sha256"] != plan.semantic_sha256:
        raise ValueError("Refinement belongs to a different selection or case.")
    reasons = set()
    for row in packet["records"]:
        meta = row["metadata"]
        if row["status"] != "completed":
            reasons.add("level_incomplete")
            continue
        _domain_digest(meta.get("physical_base_sha256"), "physical problem")
        if meta.get("realization_sha256") != plan.base_problem["realization_sha256"]:
            reasons.add("unmatched_realization")
        if meta.get("source_config_hash") != plan.base_problem["config_hash"]:
            reasons.add("source_mismatch")
        if not isinstance(row["decision"], dict) or any(
            row["decision"].get(k) != v for k, v in plan.base_problem["original_decisions"].items()
        ):
            reasons.add("source_decision_changed")
        if not meta.get("solver_owner"):
            reasons.add("missing_owner")
    for pair in packet["pairs"]:
        if not pair["passed"]:
            reasons.add(pair["reason"])
        if any(abs(event["delta_s"]) > tolerance for event in pair.get("event_time_changes", [])):
            reasons.add("event_time_changed")
    if any("time_s" not in event for row in packet["records"] for event in row["events"]):
        reasons.add("event_time_unavailable")
    return dict(
        status="stable" if verified["passed"] and not reasons else "blocked",
        disposition=verified["disposition"],
        reasons=sorted(reasons),
        evidence=packet,
    )


def _report(selection, packets):
    if set(packets) != {r["case_id"] for r in selection["selected"]}:
        raise ValueError("Every selected case requires its own refinement.")
    results = {
        r["case_id"]: _review(_plan(selection, r), packets[r["case_id"]], selection["policy"]["event_tolerance_s"])
        for r in selection["selected"]
    }
    blocked = sorted(k for k, v in results.items() if v["status"] == "blocked")
    status = "blocked" if blocked else "stable_on_selected_cases" if results else "inconclusive"
    report = dict(
        selection=selection,
        results=results,
        status=status,
        blocked=blocked,
        added_trials=0,
        follow_up="Resolve discrepancies and repeat the affected population under a new fixed policy."
        if blocked
        else None,
    )
    return _clone(report | dict(audit_sha256=_semantic_sha256(report)))


def run_audit(source, build_runner, *, expected_plan_sha256):
    """Build all owner runners (including preflights) before the first level."""
    selection = select_audit(source, expected_plan_sha256=expected_plan_sha256)
    prepared = {}
    for case in selection["selected"]:
        plan = _plan(selection, case)
        prepared[case["case_id"]] = (plan, build_runner(plan, _clone(case)))
    packets = {key: run_convergence(plan, runner).to_mapping() for key, (plan, runner) in prepared.items()}
    return _report(selection, packets)


def verify_audit(source, report, *, expected_plan_sha256):
    selection = select_audit(source, expected_plan_sha256=expected_plan_sha256)
    replay = _report(selection, {k: r["evidence"] for k, r in report["results"].items()})
    if _semantic_sha256(replay) != _semantic_sha256(report):
        raise ValueError("Audit evidence or selection changed.")
    return replay
