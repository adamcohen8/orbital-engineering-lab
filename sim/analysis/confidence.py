"""Frozen trial ledgers and reproducible joint engineering requirement assessments.

The campaign adapter owns draw generation. This layer operates only on finite
retained observations and never invokes a simulator or guesses a sampling method.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sim.analysis.confidence_applicability import inspect_case, preflight
from sim.analysis.confidence_requirements import evaluate_checks, validate_checks
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _clone, _domain_digest, _semantic_sha256

Record = dict[str, Any]
PLAN = "oel.confidence.plan.v1"
CASE = "oel.confidence.case.v1"
ASSESSMENT = "oel.confidence.assessment.v1"
IID = "fixed_iid_monte_carlo"


def _checked_index(value: Any, count: int) -> int:
    if type(value) is not int or not 0 <= value < count:
        raise ValueError("Trial iteration must be an integer within the frozen plan.")
    return value


def _validate_trial(trial: Record, index: int, total: int) -> None:
    if not isinstance(trial, dict) or set(trial) != {"iteration", "config_hash", "seed", "sampled_parameters"}:
        raise ValueError("Expected a trial identity with iteration, config_hash, seed and sampled_parameters.")
    if _checked_index(trial["iteration"], total) != index:
        raise ValueError("Expected contiguous, ordered trial IDs starting at zero.")
    _domain_digest(trial["config_hash"], "config_hash")
    if trial["seed"] is not None and (type(trial["seed"]) is not int or trial["seed"] < 0):
        raise ValueError("Invalid trial seed.")
    if not isinstance(trial["sampled_parameters"], dict):
        raise ValueError("Invalid sampled_parameters.")


def _check_sampling(sampling: Record, trials: list[Record]) -> None:
    if sampling == {"method": "retained"}:
        return
    if not isinstance(sampling, dict) or set(sampling) != {
        "method",
        "base_seed",
        "iterations",
        "variations",
        "independent_unit",
        "stopping_rule",
    }:
        raise ValueError("Unsupported sampling design.")
    if (
        sampling["method"] != IID
        or sampling["independent_unit"] != "trial"
        or sampling["stopping_rule"] != "fixed_n"
        or type(sampling["iterations"]) is not int
        or sampling["iterations"] != len(trials)
        or type(sampling["base_seed"]) is not int
    ):
        raise ValueError("Only fixed independent Monte Carlo trials support a bound.")
    variations = sampling["variations"]
    if not isinstance(variations, list) or not variations:
        raise ValueError("Missing independent variations.")
    paths = set()
    for v in variations:
        if (
            not isinstance(v, dict)
            or set(v) != {"parameter_path", "mode", "low", "high"}
            or v["mode"] != "uniform"
            or not isinstance(v["parameter_path"], str)
            or not v["parameter_path"]
            or v["parameter_path"] in paths
            or v["parameter_path"] == "metadata.seed"
            or type(v["low"]) not in (float, int)
            or type(v["high"]) not in (float, int)
            or v["low"] >= v["high"]
        ):
            raise ValueError("Expected distinct independent uniform variations.")
        paths.add(v["parameter_path"])
    if len({trial["config_hash"] for trial in trials}) != len(trials):
        raise ValueError("Repeated configuration identity in fixed trial plan.")
    for i, trial in enumerate(trials):
        samples = trial["sampled_parameters"]
        if trial["seed"] != sampling["base_seed"] + i or set(samples) != paths:
            raise ValueError("Trial seed or sampled inputs disagree with fixed design.")
        for v in variations:
            value = samples[v["parameter_path"]]
            if type(value) not in (float, int) or not v["low"] <= value <= v["high"]:
                raise ValueError("Realized input outside declared support.")


def make_plan(
    *,
    question: str,
    requirements: list[Record],
    trials: list[Record],
    source: Record,
    sampling: Record | None = None,
    target: float = 0.99,
    confidence: float = 0.95,
    checks: list[Record] | None = None,
    applicability: Record | None = None,
) -> Record:
    """Freeze a design before observation. Retrospective inputs are descriptive only."""
    if not isinstance(question, str) or not question.strip() or not isinstance(source, dict) or not source:
        raise ValueError("A question and source identity are required.")
    if not isinstance(trials, list) or not trials:
        raise ValueError("Plan requires at least one trial.")
    for index, trial in enumerate(trials):
        _validate_trial(trial, index, len(trials))
    if sampling is None:
        sampling = {"method": "retained"}
    _check_sampling(sampling, trials)
    for value in (target, confidence):
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError("Target and confidence must be probabilities strictly between zero and one.")
    normalized = evaluate_margin_matrix(requirements, {})["requirements"]
    plan = _clone(
        dict(
            schema_version=PLAN,
            question=question,
            requirements=normalized,
            trials=trials,
            source=source,
            sampling=sampling,
            target=target,
            confidence=confidence,
        )
    )
    if applicability is not None:
        preflight(applicability, normalized, trials)
        plan["applicability"] = _clone(applicability)
    if checks is not None:
        validate_checks(checks, normalized, trials)
        plan["checks"] = _clone(checks)
    plan["plan_sha256"] = _semantic_sha256(plan)
    return plan


def validate_plan(plan: Record) -> None:
    fields = {"question", "requirements", "trials", "source", "sampling", "target", "confidence"}
    if isinstance(plan, dict):
        fields.update({"checks", "applicability"}.intersection(plan))
    if not isinstance(plan, dict) or set(plan) != fields | {"schema_version", "plan_sha256"}:
        raise ValueError("Invalid plan fields.")
    expected = make_plan(**{k: plan[k] for k in fields})
    if _semantic_sha256(plan) != _semantic_sha256(expected):
        raise ValueError("Frozen plan changed.")


def record_case(
    plan: Record, iteration: int, *, config_hash: str, evidence: Record | None = None, error: str | None = None
) -> Record:
    """Bind a completed observation or an execution error to one planned configuration."""
    trial = plan["trials"][_checked_index(iteration, len(plan["trials"]))]
    if config_hash != trial["config_hash"]:
        raise ValueError("Case configuration differs from the planned trial.")
    if (evidence is None) == (error is None):
        raise ValueError("Supply either evidence or an execution error.")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError("An execution error requires a diagnostic.")
    if evidence is not None and not isinstance(evidence, dict):
        raise ValueError("Evidence must be a mapping.")
    case = _clone(
        dict(
            schema_version=CASE,
            iteration=iteration,
            plan_sha256=plan["plan_sha256"],
            config_hash=config_hash,
            execution="error" if error else "completed",
            evidence=evidence,
            error=error,
        )
    )
    case["case_sha256"] = _semantic_sha256(case)
    return case


def _observations(plan: Record, cases: list[Record]) -> dict[int, Record]:
    indexed = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Expected case object.")
        idx = _checked_index(case.get("iteration"), len(plan["trials"]))
        if idx in indexed:
            raise ValueError("Duplicate trial iteration. Resolve retries before assessment.")
        expected = record_case(
            plan, idx, config_hash=case.get("config_hash"), evidence=case.get("evidence"), error=case.get("error")
        )
        if _semantic_sha256(case) != _semantic_sha256(expected):
            raise ValueError("Case identity or evidence changed.")
        indexed[idx] = expected
    return indexed


def assess(plan: Record, cases: list[Record]) -> Record:
    """Account for every planned trial, including known failures with missing secondary metrics."""
    validate_plan(plan)
    indexed = _observations(plan, cases)
    findings = []
    violations = Counter()
    for i in range(len(plan["trials"])):
        case = indexed.get(i)
        results = []
        extra = {}
        if case is None:
            status = "unattempted"
        elif case["execution"] == "error":
            status = "error"
        else:
            results = evaluate_margin_matrix(plan["requirements"], case["evidence"])["results"]
            if "applicability" in plan:
                report = inspect_case(
                    plan["applicability"],
                    plan["trials"][i]["config_hash"],
                    plan["requirements"],
                    case["evidence"].get("model_histories", {}),
                )
                extra["applicability"] = report
                for result in results:
                    if result["requirement_id"] in report["blocked"]:
                        # Preserve the original margin for exploration. Only qualified
                        # observations may reach downstream ranks and paired checks.
                        original = result.copy()
                        result.clear()
                        result.update(
                            requirement_id=original["requirement_id"],
                            metric=original["metric"],
                            status="not_evaluated",
                            reason="model_applicability",
                            exploratory=original,
                        )
            bad = [r["requirement_id"] for r in results if r["status"] == "violated"]
            violations.update(bad)
            status = "failed" if bad else "passed" if all(r["status"] == "passed" for r in results) else "unknown"
        findings.append(
            dict(
                iteration=i, status=status, results=results, case_sha256=case["case_sha256"] if case else None, **extra
            )
        )
    tally = Counter(f["status"] for f in findings)
    n, s, f = len(findings), tally["passed"], tally["failed"]
    counts = dict(
        planned=n,
        attempted=len(indexed),
        completed=len(indexed) - tally["error"],
        eligible=s + f,
        passed=s,
        failed=f,
        unknown=tally["unknown"],
        errored=tally["error"],
        unattempted=tally["unattempted"],
    )
    bound = None
    decision = "descriptive"
    if plan["sampling"]["method"] == IID:
        if s + f < n:
            decision = "inconclusive"
        else:
            from sim.analysis.confidence_statistics import lower_bound

            bound = lower_bound(s, n, plan["confidence"])
            decision = "demonstrated" if bound >= plan["target"] else "not_demonstrated"
    packet = dict(
        schema_version=ASSESSMENT,
        plan=_clone(plan),
        cases=[indexed[i] for i in sorted(indexed)],
        findings=findings,
        counts=counts,
        violations=dict(sorted(violations.items())),
        possible_successes=[s, n - f],
        observed_fraction=s / n if s + f == n else None,
        lower_bound=bound,
        decision=decision,
    )
    if "checks" in plan:
        packet["checks"] = evaluate_checks(packet, indexed)
    packet["assessment_sha256"] = _semantic_sha256(packet)
    return packet


def verify_assessment(packet: Record, *, expected_plan_sha256: str) -> Record:
    """Recompute from the scalar ledger against a separately retained plan identity."""
    if not isinstance(packet, dict) or not isinstance(packet.get("cases"), list):
        raise ValueError("Invalid assessment.")
    plan = packet.get("plan")
    if not isinstance(plan, dict) or plan.get("plan_sha256") != expected_plan_sha256:
        raise ValueError("Unexpected plan identity.")
    rebuilt = assess(plan, packet["cases"])
    if _semantic_sha256(rebuilt) != _semantic_sha256(packet):
        raise ValueError("Assessment failed replay.")
    return rebuilt
