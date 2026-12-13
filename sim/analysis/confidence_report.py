"""Deterministic engineering findings from verified trial or boundary ledgers."""

from __future__ import annotations

from collections import Counter
from statistics import median

from sim.analysis.confidence import IID
from sim.analysis.confidence_boundary import SCHEMA as BOUNDARY
from sim.analysis.confidence_statistics import minimum_trials
from sim.analysis.study_lifecycle import _semantic_sha256

REPORT = "oel.confidence.report.v1"


def _rows(packet):
    plan = packet["plan"]
    if plan["schema_version"] == BOUNDARY:
        for group in ("cases", "holdouts"):
            for i, row in enumerate(packet[group]):
                yield dict(
                    id=row["case_id"],
                    role=row["role"],
                    inputs=row["point"],
                    status=row["status"],
                    config_hash=row["observation"].get("config_hash"),
                    pointer=f"ledger.json#/{group}/{i}",
                    results=row["findings"],
                    reason=row["observation"].get("reason"),
                )
        return
    labels = plan["source"].get("labels")
    if labels is not None and (
        not isinstance(labels, list)
        or len(labels) != len(plan["trials"])
        or not all(isinstance(x, str) and x for x in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Expected one unique label for each trial")
    positions = {r["iteration"]: j for j, r in enumerate(packet["cases"])}
    for trial, finding in zip(plan["trials"], packet["findings"], strict=True):
        i = trial["iteration"]
        index = positions.get(i)
        label = labels[i] if labels else str(i)
        role = "confirmation" if plan["sampling"]["method"] == IID else "retained"
        if role == "retained" and labels:
            if label.startswith("holdout-"):
                role = "holdout"
            elif label == "baseline" or label.startswith("nominal-"):
                role = "nominal"
        yield dict(
            id=_semantic_sha256(trial),
            label=label,
            input_pointer=f"plan.json#/trials/{i}",
            role=role,
            iteration=i,
            seed=trial["seed"],
            inputs=trial["sampled_parameters"],
            config_hash=trial["config_hash"],
            status=finding["status"],
            results=finding["results"],
            applicability=finding.get("applicability"),
            case_sha256=finding["case_sha256"],
            reason=packet["cases"][index]["error"] if index is not None else "unattempted",
            pointer=f"ledger.json#/cases/{index}" if index is not None else f"plan.json#/trials/{i}",
        )


def _limits(req, rows):
    key = req["requirement_id"]
    measured = []
    by_status = Counter()
    for row in rows:
        result = next((r for r in row["results"] if r["requirement_id"] == key), None)
        if result is None:
            by_status["unavailable"] += 1
            continue
        by_status[result["status"]] += 1
        if "margin" in result:
            measured.append(
                dict(
                    case_id=row["id"],
                    label=row.get("label"),
                    pointer=row["pointer"],
                    observed=result["observed"],
                    status=result["status"],
                    margin=result["margin"],
                    units=result["margin_units"],
                )
            )
    values = [r["observed"] for r in measured]
    return dict(
        requirement=req,
        statuses=dict(by_status),
        eligible=len(values),
        distribution=dict(minimum=min(values), median=median(values), maximum=max(values)) if values else None,
        limiting=min(measured, key=lambda r: (r["margin"], r["case_id"])) if values else None,
    )


def _contrasts(plan, rows):
    """Fixed-coordinate contrasts on the initial design only. Never pool adaptive draws or holdouts."""
    out = dict(
        method="matched_endpoint_differences",
        effects=[],
        interactions=[],
        interpretation="Descriptive contrasts only. No causal attribution.",
    )
    if "axes" not in plan:
        return out
    axes = plan["axes"]
    names = [a["parameter_path"] for a in axes]
    grid = {tuple(r["inputs"][k] for k in names): r for r in rows if r["role"] == "discovery"}
    for req in plan["requirements"]:
        key = req["requirement_id"]

        def values(points, key=key):
            ids = []
            observed = []
            for point in points:
                row = grid.get(tuple(point))
                if not row:
                    return None
                result = next((r for r in row["results"] if r["requirement_id"] == key), None)
                if not result or "observed" not in result:
                    return None
                observed.append(result["observed"])
                ids.append(row["id"])
            return ids, observed

        for i, axis in enumerate(axes):
            contrasts = []
            for other in axes[1 - i]["values"] if len(axes) == 2 else [None]:
                pair = [
                    [v] if other is None else ([v, other] if i == 0 else [other, v])
                    for v in (axis["values"][0], axis["values"][-1])
                ]
                if data := values(pair):
                    ids, obs = data
                    contrasts.append(dict(case_ids=ids, delta=obs[1] - obs[0]))
            if contrasts:
                out["effects"].append(
                    dict(
                        requirement=key,
                        units=req["units"],
                        axis=names[i],
                        **max(contrasts, key=lambda c: abs(c["delta"])),
                    )
                )
        if len(axes) == 2:
            points = [[axes[0]["values"][x], axes[1]["values"][y]] for x, y in ((0, 0), (-1, 0), (0, -1), (-1, -1))]
            if data := values(points):
                ids, obs = data
                out["interactions"].append(
                    dict(
                        requirement=key,
                        units=req["units"],
                        axes=names,
                        case_ids=ids,
                        difference_of_differences=(obs[3] - obs[2]) - (obs[1] - obs[0]),
                    )
                )
    return out


def _next(report, plan):
    actions = []

    def add(priority, requirement, gap, action, work, information, change):
        actions.append(
            dict(
                priority=priority,
                requirement=requirement,
                gap=gap,
                action=action,
                estimated_work=work,
                expected_information=information,
                decision_change=change,
            )
        )

    for req in report["requirements"]:
        key = req["requirement"]["requirement_id"]
        if req["eligible"] < len(report["cases"]):
            add(
                0,
                key,
                "unresolved_evidence",
                "Inspect unavailable inputs, missing observations and failed cases.",
                "One retained evidence review",
                "Which cases remain eligible",
                "Restore traceable observations or keep this claim inconclusive.",
            )
    for check in report["robustness"]["checks"]:
        if check.get("reason") == "incomplete_pair":
            add(
                0,
                check["id"],
                "missing_pair",
                "Recover the absent member using the original paired inputs.",
                "One pair review",
                "Both observations on the same draw",
                "Recompute the comparison with all declared pairs.",
            )
        elif check["status"] == "violated":
            add(
                3,
                check["id"],
                "violated_check",
                "Review the failed check and its declared trial scope.",
                "One check review",
                "Which observations determine the violation",
                "A revised design requires a new fixed comparison.",
            )
    for key in report["coverage"]["blocked_requirements"]:
        add(
            1,
            key,
            "model_scope",
            "Check the first excursion and obtain an applicable comparison, change model or narrow scope.",
            "One model and reference review",
            "Coverage and validity of the comparison",
            "Reassess only after all dependent models qualify.",
        )
    if report["numerics"]["status"] == "blocked":
        add(
            2,
            "joint",
            "resolution",
            "Resolve the recorded metric, event or decision differences before requalifying the affected population.",
            f"{report['numerics']['calls']} level evaluations for the same audit",
            "Sensitivity to integration resolution",
            "All successive level checks must pass.",
        )
    if report["numerics"]["status"] == "not_evaluated":
        add(
            2,
            "joint",
            "numerical_stability",
            "Specify a solver axis, event tolerance and numerical audit budget.",
            "One audit plan",
            "Whether refinement can reverse a decision",
            "A stable audit can support numerical consistency only.",
        )
    for cell in report["robustness"].get("transitions", []):
        if any(w > a["width"] for a, w in zip(plan["axes"], cell["widths"], strict=True)):
            add(
                3,
                ", ".join(cell["limiting_requirements"]) or "joint",
                "wide_bracket",
                f"Refine the interval {cell['bounds']} under a new bounded plan.",
                "One subdivision",
                "Narrower failure bracket",
                "Confirm a crossing within the requested width.",
            )
            break
    inputs = plan["source"].get("inputs", [])
    if not isinstance(inputs, list):
        inputs = []
    inputs = [item for item in inputs if isinstance(item, dict)]
    for key in (r["requirement_id"] for r in plan["requirements"]):
        effects = [e for e in report["sensitivity"]["effects"] if e["requirement"] == key]
        if not effects:
            continue
        top = max(effects, key=lambda e: abs(e["delta"]))
        if (
            top["delta"]
            and any(x.get("parameter_path") == top["axis"] for x in inputs)
            and not any(
                x.get("parameter_path") == top["axis"] and x.get("source") and x.get("source_quality") == "independent"
                for x in inputs
            )
        ):
            add(
                3,
                key,
                "input_support",
                f"Independently measure or calibrate {top['axis']} before changing its assumed range.",
                "One independent comparison",
                "Support for the largest measured contrast",
                "Reassess if independent data change the declared range.",
            )
    stats = report["statistics"]
    if stats.get("minimum_all_success_trials", 0) > len(report["cases"]):
        add(
            4,
            "joint",
            "insufficient_budget",
            "Review model and workload assumptions, then freeze a new independent confirmation.",
            f"At least {stats['minimum_all_success_trials']} fresh trials even with zero failures",
            "Attainable lower bound",
            "The complete independent bound must reach the target.",
        )
    elif stats["decision"] == "not_demonstrated" or report["counterexample"]:
        add(
            3,
            "joint",
            "observed_failure",
            "Review the limiting case against its frozen inputs before proposing a new design.",
            "One case review",
            "Which limits failed together",
            "A revised design needs a separate frozen assessment.",
        )
    if not actions:
        add(
            3,
            "joint",
            "scope",
            "Review assumptions before extending the conclusion.",
            "One scope review",
            "Untested conditions",
            "New conditions require new evidence.",
        )
    return sorted(actions, key=lambda x: (x["priority"], x["requirement"], x["gap"]))


def summarize(packet, audit, artifacts, *, limits=None):
    plan = packet["plan"]
    boundary = plan["schema_version"] == BOUNDARY
    rows = list(_rows(packet))
    requirements = plan["requirements"]
    if limits is not None:
        from sim.analysis.engineering_margins import evaluate_margin_matrix

        if (
            not isinstance(limits, dict)
            or not limits
            or not limits.keys() <= {r["requirement_id"] for r in requirements}
        ):
            raise ValueError("Expected new limits keyed by existing requirement IDs")
        requirements = [dict(r, limit=limits.get(r["requirement_id"], r["limit"])) for r in requirements]
        requirements = evaluate_margin_matrix(requirements, {})["requirements"]
        for row in rows:
            if not row["results"]:
                continue
            original = {r["requirement_id"]: r for r in row["results"]}
            if boundary:
                _, group, index = row["pointer"].split("/")
                evidence = packet[group][int(index)]["observation"]["evidence"]
            else:
                evidence = packet["cases"][int(row["pointer"].split("/")[-1])]["evidence"]
            row["results"] = [
                r
                if "observed" in original[r["requirement_id"]]
                else dict(
                    requirement_id=r["requirement_id"],
                    metric=r["metric"],
                    limit=r["limit"],
                    units=r["units"],
                    status="not_evaluated",
                    reason=original[r["requirement_id"]].get("reason", "unavailable"),
                )
                for r in evaluate_margin_matrix(requirements, evidence)["results"]
            ]
            statuses = {r["status"] for r in row["results"]}
            row["status"] = "failed" if "violated" in statuses else "passed" if statuses == {"passed"} else "unknown"
    summaries = [_limits(req, rows) for req in requirements]
    counts = Counter(r["status"] for r in rows)
    joint = dict(
        planned=len(rows),
        passed=counts["passed"],
        failed=counts["failed"],
        unresolved=len(rows) - counts["passed"] - counts["failed"],
        statuses=dict(counts),
    )
    stats = dict(
        decision="exploratory" if limits is not None or boundary else packet["decision"],
        sampling=plan.get("sampling", dict(method="adaptive_boundary", axes=plan.get("axes"))),
    )
    if stats["sampling"]["method"] == IID and limits is None:
        stats.update(
            target=plan["target"],
            confidence=plan["confidence"],
            lower_bound=packet["lower_bound"],
            minimum_all_success_trials=minimum_trials(plan["target"], plan["confidence"]),
            method="one_sided_exact_binomial",
            possible_successes=packet["possible_successes"],
        )
    # Use the most frequent failing requirement, then its worst signed margin.
    # Never order a temperature against a mass, charge or time.
    failing = [r for r in summaries if r["statuses"].get("violated")]
    witness = None
    if failing:
        dominant = max(failing, key=lambda r: r["statuses"]["violated"])
        witness = dict(requirement=dominant["requirement"]["requirement_id"], **dominant["limiting"])
    models = Counter()
    references = Counter()
    blocked = Counter()
    for row in rows:
        coverage = row.get("applicability") or {}
        blocked.update(coverage.get("blocked", {}).keys())
        for model in coverage.get("models", {}).values():
            models[model["coverage"]] += 1
            references.update(model["comparisons"].values())
    numerical = dict(status="not_evaluated", calls=0)
    if audit and limits is None:
        numerical = dict(
            status=audit["status"],
            calls=audit["selection"]["calls"],
            audit_sha256=audit["audit_sha256"],
            cases=[
                dict(
                    case_id=r["case_id"],
                    pointer="audit.json#/results/" + r["case_id"],
                    levels=[
                        dict(label=level["label"], metrics=level["metrics"])
                        for level in audit["results"][r["case_id"]]["evidence"]["records"]
                    ],
                    config_hash=r["config_hash"],
                    status=audit["results"][r["case_id"]]["status"],
                    reasons=audit["results"][r["case_id"]]["reasons"],
                )
                for r in audit["selection"]["selected"]
            ],
        )
    robustness = dict(checks=packet.get("checks", []) if limits is None else [])
    if boundary and limits is None:
        robustness.update(coverage=packet["coverage"], transitions=[c for c in packet["cells"] if c["transition"]])
    source = plan["source"]
    design = source.get("study", source.get("response", "boundary" if boundary else "retained"))
    if isinstance(design, dict):
        design = design.get("scope", design.get("variant_sha256", "frozen study"))
    blockers = []
    if blocked:
        blockers.append("model_or_reference_gap")
    if joint["unresolved"]:
        blockers.append("unresolved_cases")
    if numerical["status"] == "blocked":
        blockers.append("numerical_discrepancy")
    check_statuses = {check["status"] for check in robustness["checks"]}
    if "violated" in check_statuses:
        blockers.append("violated_checks")
    if check_statuses - {"passed", "demonstrated", "violated", "not_demonstrated"}:
        blockers.append("unresolved_checks")
    if stats["decision"] in ("inconclusive", "not_demonstrated"):
        blockers.append(stats["decision"])
    if limits:
        blockers.append("post_hoc_thresholds")
    limitations = [
        "Only the declared inputs and modeled conditions are covered.",
        "No hardware or operational qualification.",
    ]
    if not any(r["role"] == "nominal" for r in rows):
        limitations.append("No separate nominal case was identified.")
    if not references:
        limitations.append("No linked validation comparisons.")
    if numerical["status"] == "not_evaluated":
        limitations.append("Numerical stability was not assessed for these limits.")
    if limits:
        limitations.append(
            "Revised thresholds are exploratory. Original checks and numerical decisions do not carry over."
        )
    if boundary:
        limitations.append("Unobserved interiors and disconnected regions remain untested.")
    if "lower_bound" not in stats:
        limitations.append("No independent reliability demonstration.")
    conclusion = stats["decision"]
    if joint["unresolved"] or blocked or "unresolved_checks" in blockers:
        conclusion = "inconclusive"
    if "violated_checks" in blockers:
        conclusion = "checks_failed"
    if limits:
        conclusion = "exploratory"
    if numerical["status"] == "blocked":
        conclusion = "blocked"
    report = dict(
        schema_version=REPORT,
        question=plan.get(
            "question", source.get("question", "Where do the declared requirements change across the tested domain?")
        ),
        design=design,
        source_sha256=_semantic_sha256(source),
        comparison_scope=dict(
            model_declarations=_semantic_sha256(plan.get("applicability")),
            checks=_semantic_sha256(plan.get("checks")),
            inputs=_semantic_sha256(plan.get("trials", plan.get("axes"))),
            implementation=source.get("implementation_sha256", source.get("implementation")),
        ),
        plan_sha256=plan["plan_sha256"],
        ledger_sha256=packet["result_sha256" if boundary else "assessment_sha256"],
        threshold_overrides=limits,
        conclusion=conclusion,
        blockers=blockers,
        limitations=limitations,
        joint=joint,
        statistics=stats,
        requirements=summaries,
        counterexample=witness,
        cases=rows,
        robustness=robustness,
        numerics=numerical,
        sensitivity=_contrasts(plan, rows),
        coverage=dict(
            models=dict(models),
            comparisons=dict(references),
            blocked_requirements=dict(blocked),
            as_of=plan.get("applicability", {}).get("as_of"),
            references=plan.get("applicability", {}).get("references", {}),
        ),
        artifacts=artifacts,
    )
    report["next_steps"] = _next(report, plan)
    return report | dict(report_sha256=_semantic_sha256(report))


def compare_reports(left, right):
    reasons = []
    for name, value in left["comparison_scope"].items():
        if value != right["comparison_scope"][name]:
            reasons.append(f"different_{name}")
    for field in ("question", "source_sha256", "threshold_overrides"):
        if left[field] != right[field]:
            reasons.append(f"different_{field}")
    if [r["requirement"] for r in left["requirements"]] != [r["requirement"] for r in right["requirements"]]:
        reasons.append("different_requirements_or_units")
    for key in ("sampling", "target", "confidence"):
        if left["statistics"].get(key) != right["statistics"].get(key):
            reasons.append(f"different_{key}")
    if left["plan_sha256"] != right["plan_sha256"]:
        reasons.append("different_frozen_inputs_or_policy")
    if left["blockers"] or right["blockers"]:
        reasons.append("unresolved_or_failed_gates")
    if left["statistics"]["decision"] in ("exploratory", "descriptive") or right["statistics"]["decision"] in (
        "exploratory",
        "descriptive",
    ):
        reasons.append("no_confirmation_design")
    if left["ledger_sha256"] != right["ledger_sha256"] and left["plan_sha256"] == right["plan_sha256"]:
        reasons.append("different_evidence_for_same_design")

    def side(r):
        return {k: r[k] for k in ("conclusion", "joint", "report_sha256", "counterexample", "statistics")}

    return dict(
        schema_version="oel.confidence.comparison.v1",
        same_report=left["report_sha256"] == right["report_sha256"],
        comparable=not reasons,
        incompatibilities=reasons,
        left=side(left),
        right=side(right),
    )
