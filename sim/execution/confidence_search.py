"""Bounded, common-case screening using the existing mission search owner."""

from copy import deepcopy

from sim.analysis import aero_search
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_designs import _number, _packet, _text, stress_design
from sim.execution.parameter_paths import validate_parameter_path_claims


def _validate_holdouts(problem, stress):
    paths = {i["parameter_path"]: i for i in stress["inputs"]}
    if any("." in p or "[" in p for p in paths):
        raise ValueError("Mission holdouts support top-level scalar overrides only.")
    if not problem.require_runner_feasible or not problem.holdout_cases or not problem.holdout_top_k:
        raise ValueError("Require full feasibility and separate holdouts.")
    names = {c["case_id"] for c in stress["cases"]}
    points = {tuple(c["values"][p] for p in paths) for c in stress["cases"]}
    for case in problem.holdout_cases:
        values = case.get("overrides")
        name = _text(case.get("name"))
        if set(case) != {"name", "overrides"} or not isinstance(values, dict) or set(values) != set(paths):
            raise ValueError("Every holdout must set exactly the uncertain inputs.")
        point = tuple(_number(values[p]) for p in paths)
        if name in names or point in points or any(not i["low"] <= values[p] <= i["high"] for p, i in paths.items()):
            raise ValueError("Holdouts must be distinct and within the declared support.")
        points.add(point)
        names.add(name)


def run_robust_search(problem, inputs, runner, *, budget):
    """Select on worst objective among fully feasible screens. Keep holdouts out of selection."""
    if not isinstance(problem, aero_search.AeroMissionSearchProblem):
        problem = aero_search.AeroMissionSearchProblem.from_mapping(problem)
    base = problem.candidate_base
    stress = stress_design(base, inputs)
    claims = [(v.name, v.path, False) for v in problem.variables]
    claims.extend((i["id"], i["parameter_path"], False) for i in stress["inputs"])
    validate_parameter_path_claims(base, claims)
    _validate_holdouts(problem, stress)
    n = len(aero_search._candidate_grid(problem))
    cost = n * len(stress["cases"]) + min(n, problem.holdout_top_k) * len(problem.holdout_cases)
    if type(budget) is not int or not cost <= budget <= 100000:
        raise ValueError("Budget must cover all screens and reserved holdouts within 100000 calls.")

    def evaluate(config):
        output = runner(deepcopy(config))
        summary, _ = aero_search._runner_result(output)
        aero_search._vehicle_identity(config, output, summary)
        if type(summary.get("feasible")) is not bool:
            raise ValueError("An explicit mission feasibility result is required.")
        return output, summary

    def screen(candidate):
        records = []
        for case in stress["cases"]:
            config = {**candidate, **case["values"]}
            record = dict(case_id=case["case_id"], config_sha256=_semantic_sha256(config), feasible=False)
            try:
                _, summary = evaluate(config)
                _, violations = aero_search._assess_feasibility(problem, summary, candidate=config)
                state, value, reason = aero_search._metric_state(summary, problem.objective_quantity, candidate=config)
                if state != "evaluated" or value is None:
                    violations.append(reason or "objective unavailable")
                record.update(summary=summary, objective=value, violations=violations, feasible=not violations)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
        failures = [r for r in records if not r["feasible"]]
        if failures:
            return {"summary": dict(feasible=False, violations="failed stress cases", stress_cases=records)}
        worst = max if problem.objective_sense == "minimize" else min
        witness = worst(records, key=lambda r: r["objective"])
        return {"summary": {**witness["summary"], "stress_cases": records, "worst_case": witness["case_id"]}}

    result = aero_search.run_search(problem, screen, holdout_runner=lambda c, o: evaluate({**c, **o})[0])
    return _packet(
        "robust_search",
        base,
        stress["inputs"],
        dict(
            stress=stress,
            maximum_calls=cost,
            budget=budget,
            result=result,
            scope="Screening corners only. Holdouts are reported separately.",
        ),
    )
